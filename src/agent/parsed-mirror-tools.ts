import { spawn } from "node:child_process";
import { type Dirent, existsSync, readdirSync, readFileSync, realpathSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { basename, extname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { createInterface } from "node:readline";
import type {
	ExtensionAPI,
	ExtensionFactory,
	GrepToolDetails,
	ReadToolDetails,
	ToolDefinition,
} from "@earendil-works/pi-coding-agent";
import {
	createGrepToolDefinition,
	createReadToolDefinition,
	DEFAULT_MAX_BYTES,
	formatSize,
	getAgentDir,
	truncateHead,
	truncateLine,
} from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { formatDatasourceGrepOutput, grepDatasourceSkills, resolveDatasourceGrepTarget } from "../datasource/grep.ts";
import type { DatasourceSkill } from "../datasource/types.ts";
import { type CloudRoot, canonicalPath, isPathInside } from "../filesystem/cloud-placeholder.ts";
import { factorCommonRoot } from "../filesystem/common-root.ts";
import { planSourceRoots, type SourceRoot, sourceIdentifier } from "../filesystem/source-paths.ts";
import { ffmpegAvailable } from "../minsync/media-support.ts";
import {
	MINSYNC_VISUAL_SUFFIX,
	minSyncDocumentPath,
	minSyncVisualDocumentPath,
	minSyncWorkspaceRoot,
} from "../minsync/paths.ts";
import type { ChangedSourceReader, CurrentSourceText } from "../mirror/changed-source.ts";
import { loadMirrorIndex, type ParsedMirrorEntry } from "../mirror/index-store.ts";
import { readPagesSidecar } from "../mirror/pages-sidecar.ts";
import { parsedOutputPath, parsedVisualOutputPath } from "../mirror/paths.ts";
import { type ParsedPages, pageRange } from "../parser/pages.ts";
import { pathEnvValue } from "../process/path-env.ts";
import { describeLocation, locateLines } from "../retrieval/chunk-location.ts";
import type { EvidenceLedger } from "./evidence-ledger.ts";
import type { SearchDocumentRetrievalTraceResult } from "./search-documents.ts";
import {
	DEFAULT_VIDEO_FRAMES,
	DEFAULT_VIDEO_SECONDS,
	extractVideoFrames,
	FINE_FRAME_GAP_SECONDS,
	formatVideoTime,
	isAudioPath,
	isVideoPath,
	MAX_VIDEO_FRAMES,
	MAX_VIDEO_SECONDS,
	parseTimeSpec,
	planFrameTimes,
	probeVideoDuration,
} from "./video-frames.ts";

const PARSED_DOCUMENT_READ_EXTENSIONS = new Set([
	".pdf",
	".hwp",
	".hwpx",
	".hml",
	".hwpml",
	".docx",
	".doc",
	".xlsx",
	".xlsm",
	".xlsb",
	".xls",
	".ods",
	".pptx",
	".eml",
]);

const ARTICLE_LINE = /^제\s*\d+(?:의\d+)?\s*[조장절관](?:\s|\(|$)/u;
const MARKDOWN_HEADING = /^#{1,6}\s+(.+?)\s*#*$/u;
const MAX_SECTION_CHARS = 80;
const DEFAULT_GREP_LIMIT = 100;
const DEFAULT_PER_FILE_MATCH_CAP = 20;
const GREP_MAX_LINE_LENGTH = 500;

export interface ParsedMirrorMapperOptions {
	readonly workspaceRoot: string;
	readonly searchPaths: readonly string[];
	readonly cloudRoots?: () => Promise<readonly CloudRoot[]>;
}

export interface MirrorFileMapping {
	readonly sourcePath: string;
	readonly virtualPath: string;
	readonly mirrorPath: string;
	readonly pagesMirrorPath: string;
	readonly visualMirrorPath?: string;
	readonly stale: boolean;
}

export interface MirrorSourceResolution {
	readonly sourcePath: string;
	readonly virtualPath: string;
	readonly pagesMirrorPath: string;
	readonly mirrorKind?: "text" | "visual";
}

export type MirrorTarget =
	| {
			readonly kind: "file";
			readonly mapping: MirrorFileMapping;
			readonly mirrorPath: string;
	  }
	| {
			readonly kind: "directory";
			readonly mirrorPath: string;
			readonly sourceRootPath: string;
	  }
	| {
			readonly kind: "corpus";
			readonly mirrorPath: string;
	  };

export interface MirrorLineLocation {
	readonly pageStart?: number;
	readonly pageEnd?: number;
	readonly section?: string;
}

export interface ParsedMirrorMapper {
	readonly filesRoot: string;
	readonly sourceRoots: readonly SourceRoot[];
	toMirrorFile(sourceFile: string): MirrorFileMapping | undefined;
	toMirrorTarget(requestedPath: string | undefined, cwd?: string): MirrorTarget | undefined;
	toSourcePath(mirrorFilePath: string): MirrorSourceResolution | undefined;
	locateLine(mirrorFilePath: string, lineNumber: number, lineEnd?: number): MirrorLineLocation | undefined;
	isUnderCloudRoot(sourcePath: string): Promise<boolean>;
}

interface RootBinding {
	readonly root: SourceRoot;
	readonly resolvedRoot: string;
	readonly realRoot: string;
	readonly prefixSegment: string;
}

function safeRealpath(path: string): string {
	try {
		return realpathSync(path);
	} catch {
		return resolve(path);
	}
}

function isInsideDir(target: string, dir: string): boolean {
	const rel = relative(dir, target);
	return rel === "" || (!rel.startsWith("..") && !isAbsolute(rel));
}

function expandUserPath(rawPath: string): string {
	const stripped = rawPath.trim().replace(/^@/, "");
	if (stripped === "~") return homedir();
	if (stripped.startsWith("~/") || stripped.startsWith("~\\")) {
		return join(homedir(), stripped.slice(2));
	}
	return stripped;
}

function resolveUserPath(rawPath: string, cwd: string): string {
	const expanded = expandUserPath(rawPath);
	return isAbsolute(expanded) ? resolve(expanded) : resolve(cwd, expanded);
}

function isRegularFile(path: string): boolean {
	try {
		return statSync(path).isFile();
	} catch {
		return false;
	}
}

function isDirectoryPath(path: string): boolean {
	try {
		return statSync(path).isDirectory();
	} catch {
		return false;
	}
}

function sectionLabel(line: string): string | undefined {
	const text = line.trim();
	const heading = MARKDOWN_HEADING.exec(text);
	if (heading?.[1] !== undefined) return heading[1].slice(0, MAX_SECTION_CHARS);
	return ARTICLE_LINE.test(text) ? text.slice(0, MAX_SECTION_CHARS) : undefined;
}

function isMirrorStale(sourcePath: string, mirrorPath: string): boolean {
	try {
		const sourceStat = statSync(sourcePath);
		const mirrorStat = statSync(mirrorPath);
		return sourceStat.mtimeMs > mirrorStat.mtimeMs + 1;
	} catch {
		return false;
	}
}

export interface ChangedSourceLookup {
	readonly reader: ChangedSourceReader;
	entries(): readonly ParsedMirrorEntry[];
	forVirtualPath(virtualPath: string): ParsedMirrorEntry | undefined;
	unavailable(): string | undefined;
	reload(): void;
	release(): void;
}

export interface ChangedSourceLookupOptions {
	readonly workspaceRoot: string;
	readonly reader: ChangedSourceReader;
	readonly minSyncBinaryPath?: string;
}

export function createChangedSourceLookup(options: ChangedSourceLookupOptions): ChangedSourceLookup {
	let loaded:
		| {
				readonly list: readonly ParsedMirrorEntry[];
				readonly byPath: Map<string, ParsedMirrorEntry>;
				readonly error?: string;
		  }
		| undefined;
	const load = () => {
		if (loaded !== undefined) return loaded;
		try {
			const list = Object.values(
				loadMirrorIndex(options.workspaceRoot, {
					...(options.minSyncBinaryPath === undefined ? {} : { minSyncBinaryPath: options.minSyncBinaryPath }),
				}).entries,
			);
			loaded = { list, byPath: new Map(list.map((entry) => [entry.virtualPath, entry])) };
		} catch (error) {
			loaded = { list: [], byPath: new Map(), error: error instanceof Error ? error.message : String(error) };
		}
		return loaded;
	};
	return {
		reader: options.reader,
		entries: () => load().list,
		forVirtualPath: (virtualPath) => load().byPath.get(virtualPath),
		unavailable: () => load().error,
		reload: () => {
			loaded = undefined;
		},
		release: () => {
			loaded = undefined;
			options.reader.release();
		},
	};
}

function sliceCurrentLines(
	lines: readonly string[],
	offset: number | undefined,
	limit: number | undefined,
): { readonly body: string; readonly text: string; readonly startLine: number; readonly endLine: number } {
	const startLine = offset ? Math.max(1, Math.floor(offset)) : 1;
	const wanted =
		limit !== undefined && limit > 0
			? lines.slice(startLine - 1, startLine - 1 + Math.floor(limit))
			: lines.slice(startLine - 1);
	const body = truncateHead(wanted.join("\n")).content;
	const endLine = startLine + Math.max(0, body.split("\n").length - 1);
	const remaining = lines.length - endLine;
	const text =
		remaining > 0 ? `${body}\n\n[${remaining} more lines in file. Use offset=${endLine + 1} to continue.]` : body;
	return { body, text, startLine, endLine };
}

export async function readChangedSource(
	lookup: ChangedSourceLookup | undefined,
	virtualPath: string,
	signal?: AbortSignal,
): Promise<CurrentSourceText | undefined> {
	const entry = lookup?.forVirtualPath(virtualPath);
	if (lookup === undefined || entry === undefined || !lookup.reader.changed(entry)) return undefined;
	const current = await lookup.reader.current(entry, signal);
	return current.state === "current" ? current : undefined;
}

function grepCurrentLines(
	file: { readonly mirrorPath: string; readonly sourcePath: string },
	lines: readonly string[],
	matcher: RegExp,
	contextValue: number,
	maxMatches: number,
): MirrorGrepHit[] {
	const matched: number[] = [];
	for (let index = 0; index < lines.length && matched.length < maxMatches; index += 1) {
		if (matcher.test(lines[index] ?? "")) matched.push(index);
	}
	const matchSet = new Set(matched);
	const included = new Set<number>();
	for (const index of matched) {
		const low = Math.max(0, index - contextValue);
		const high = Math.min(lines.length - 1, index + contextValue);
		for (let lineIndex = low; lineIndex <= high; lineIndex += 1) included.add(lineIndex);
	}
	return [...included]
		.sort((a, b) => a - b)
		.map((index) => ({
			mirrorPath: file.mirrorPath,
			sourcePath: file.sourcePath,
			lineNumber: index + 1,
			text: lines[index] ?? "",
			isMatch: matchSet.has(index),
		}));
}

interface RereadGrepRows {
	readonly rows: MirrorGrepHit[];
	readonly current: ReadonlyMap<string, CurrentSourceText>;
	readonly kept: ReadonlyMap<string, string>;
}

function escapeRegExp(literal: string): string {
	return literal.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function compileRegExp(source: string, flags: string): RegExp | undefined {
	try {
		return new RegExp(source, flags);
	} catch {
		return undefined;
	}
}

function capMatches(
	rows: readonly MirrorGrepHit[],
	limit: number,
): { readonly rows: MirrorGrepHit[]; readonly matchCount: number; readonly limited: boolean } {
	const kept: MirrorGrepHit[] = [];
	let matchCount = 0;
	let lastMatched: string | undefined;
	let limited = false;
	for (const row of rows) {
		if (row.isMatch && matchCount === limit) {
			limited = true;
			break;
		}
		if (row.isMatch) {
			matchCount += 1;
			lastMatched = row.mirrorPath;
		}
		kept.push(row);
	}
	while (limited && kept.length > 0 && kept[kept.length - 1]?.mirrorPath !== lastMatched) kept.pop();
	return { rows: kept, matchCount, limited };
}

async function rereadChangedSources(
	rows: readonly MirrorGrepHit[],
	options: RunMirrorGrepOptions,
	contextValue: number,
	maxMatches: number,
): Promise<RereadGrepRows> {
	const current = new Map<string, CurrentSourceText>();
	const kept = new Map<string, string>();
	const lookup = options.changedSources;
	if (lookup === undefined) return { rows: [...rows], current, kept };
	const caseFlag = options.ignoreCase ? "i" : "";
	const expression = options.literal ? escapeRegExp(options.pattern) : options.pattern;
	const matcher = compileRegExp(expression, `${caseFlag}u`) ?? compileRegExp(expression, caseFlag);
	if (matcher === undefined) return { rows: [...rows], current, kept };
	const target = options.target;
	const globSpec = options.glob?.trim();
	const globMatcher =
		globSpec !== undefined && globSpec.length > 0 ? compileSimpleGlob(rewriteMirrorGlob(globSpec)) : undefined;
	const inScope: { readonly entry: ParsedMirrorEntry; readonly mirrorPath: string }[] = [];
	if (target.kind === "file") {
		const entry = lookup.forVirtualPath(target.mapping.virtualPath);
		if (entry !== undefined) inScope.push({ entry, mirrorPath: target.mirrorPath });
	} else {
		for (const entry of lookup.entries()) {
			const mirrorPath = join(options.mapper.filesRoot, `${entry.virtualPath.replace(/^\/+/, "")}.md`);
			if (!isInsideDir(mirrorPath, target.mirrorPath)) continue;
			if (globMatcher !== undefined) {
				const relPosix = relative(target.mirrorPath, mirrorPath).split(sep).join("/");
				if (!globMatcher(relPosix, basename(mirrorPath))) continue;
			}
			inScope.push({ entry, mirrorPath });
		}
	}
	const reread = new Map<string, MirrorGrepHit[]>();
	for (const { entry, mirrorPath } of inScope) {
		if (options.signal?.aborted) throw new Error("Operation aborted");
		if (!lookup.reader.changed(entry)) continue;
		const source = await lookup.reader.current(entry, options.signal);
		if (source.state === "kept") {
			kept.set(mirrorPath, source.error === undefined ? source.reason : `${source.reason}: ${source.error}`);
		}
		if (source.state !== "current") continue;
		const sourcePath = options.mapper.toSourcePath(mirrorPath)?.sourcePath ?? entry.sourcePath;
		current.set(mirrorPath, source);
		reread.set(
			mirrorPath,
			grepCurrentLines({ mirrorPath, sourcePath }, source.lines, matcher, contextValue, maxMatches),
		);
	}
	if (reread.size === 0) return { rows: [...rows], current, kept };
	const emitted = new Set<string>();
	const merged: MirrorGrepHit[] = [];
	for (const row of rows) {
		const fresh = reread.get(row.mirrorPath);
		if (fresh === undefined) {
			merged.push(row);
		} else if (!emitted.has(row.mirrorPath)) {
			emitted.add(row.mirrorPath);
			merged.push(...fresh);
		}
	}
	for (const [mirrorPath, fresh] of reread) {
		if (!emitted.has(mirrorPath)) merged.push(...fresh);
	}
	return { rows: merged, current, kept };
}

export function shouldPreferMirrorForRead(filePath: string): boolean {
	return PARSED_DOCUMENT_READ_EXTENSIONS.has(extname(filePath).toLowerCase());
}

export function rewriteMirrorGlob(glob: string): string {
	const cleaned = glob.replace(/^(!?)(?:\.\/)+/, "$1");
	if (cleaned.length === 0) return cleaned;
	const negated = cleaned.startsWith("!");
	const body = negated ? cleaned.slice(1) : cleaned;
	if (body.endsWith("*") || body.endsWith("/")) return cleaned;
	return `${negated ? "!" : ""}${body}.md`;
}

export function rewriteVisualMirrorGlob(glob: string): string {
	const cleaned = glob.replace(/^(!?)(?:\.\/)+/, "$1");
	if (cleaned.length === 0) return cleaned;
	const negated = cleaned.startsWith("!");
	const body = negated ? cleaned.slice(1) : cleaned;
	if (body.endsWith("*") || body.endsWith("/")) return cleaned;
	return `${negated ? "!" : ""}${body}${MINSYNC_VISUAL_SUFFIX}`;
}

export function createParsedMirrorMapper(options: ParsedMirrorMapperOptions): ParsedMirrorMapper {
	const workspaceRoot = resolve(options.workspaceRoot);
	const filesRoot = join(minSyncWorkspaceRoot(workspaceRoot), "files");
	const sourceRoots = planSourceRoots(options.searchPaths);
	const bindings: RootBinding[] = sourceRoots.map((root) => ({
		root,
		resolvedRoot: resolve(root.rootPath),
		realRoot: safeRealpath(root.rootPath),
		prefixSegment: root.prefix.replace(/^\/+/, ""),
	}));
	const bySpecificity = [...bindings].sort((a, b) => b.resolvedRoot.length - a.resolvedRoot.length);
	const byPrefix = new Map(bindings.map((binding) => [binding.prefixSegment, binding]));

	interface CachedMirrorDoc {
		readonly mtimeMs: number;
		readonly lines: readonly string[];
		readonly pages: ParsedPages | undefined;
	}
	const docCache = new Map<string, CachedMirrorDoc>();
	let cachedCloudRoots: Promise<readonly string[]> | undefined;

	const findOwner = (candidate: string): { readonly binding: RootBinding; readonly resolved: string } | undefined => {
		const abs = resolve(candidate);
		for (const binding of bySpecificity) {
			if (isInsideDir(abs, binding.resolvedRoot)) return { binding, resolved: abs };
		}
		const real = safeRealpath(abs);
		if (real !== abs) {
			for (const binding of bySpecificity) {
				if (isInsideDir(real, binding.realRoot)) {
					const rel = relative(binding.realRoot, real);
					return { binding, resolved: rel === "" ? binding.resolvedRoot : join(binding.resolvedRoot, rel) };
				}
			}
		}
		return undefined;
	};

	const toMirrorFile = (sourceFile: string): MirrorFileMapping | undefined => {
		const owner = findOwner(sourceFile);
		if (owner === undefined) return undefined;
		const virtualPath = sourceIdentifier(owner.binding.root, owner.resolved);
		const wsRoot = minSyncWorkspaceRoot(workspaceRoot);
		const mirrorPath = minSyncDocumentPath(wsRoot, virtualPath);
		if (!isRegularFile(mirrorPath)) return undefined;
		const candidateVisual = minSyncVisualDocumentPath(wsRoot, virtualPath);
		return {
			sourcePath: owner.resolved,
			virtualPath,
			mirrorPath,
			pagesMirrorPath: parsedOutputPath(workspaceRoot, virtualPath),
			...(isRegularFile(candidateVisual) ? { visualMirrorPath: candidateVisual } : {}),
			stale: isMirrorStale(owner.resolved, mirrorPath),
		};
	};

	const toMirrorTarget = (requestedPath: string | undefined, cwd?: string): MirrorTarget | undefined => {
		if (!isDirectoryPath(filesRoot)) return undefined;
		const trimmed = requestedPath?.trim();
		if (trimmed === undefined || trimmed === "" || trimmed === ".") {
			if (cwd !== undefined) {
				const cwdOwner = findOwner(cwd);
				if (cwdOwner !== undefined) {
					const rel = relative(cwdOwner.binding.resolvedRoot, cwdOwner.resolved);
					const mirrorDir =
						rel === ""
							? join(filesRoot, cwdOwner.binding.prefixSegment)
							: join(filesRoot, cwdOwner.binding.prefixSegment, rel);
					if (isDirectoryPath(mirrorDir)) {
						return { kind: "directory", mirrorPath: mirrorDir, sourceRootPath: cwdOwner.resolved };
					}
				}
			}
			return { kind: "corpus", mirrorPath: filesRoot };
		}

		const abs = resolveUserPath(trimmed, cwd ?? workspaceRoot);
		if (abs === workspaceRoot || safeRealpath(abs) === safeRealpath(workspaceRoot)) {
			const wsOwner = findOwner(abs);
			if (wsOwner === undefined) {
				return { kind: "corpus", mirrorPath: filesRoot };
			}
		}

		const owner = findOwner(abs);
		if (owner === undefined) return undefined;

		const rel = relative(owner.binding.resolvedRoot, owner.resolved);
		const mirrorDir =
			rel === "" ? join(filesRoot, owner.binding.prefixSegment) : join(filesRoot, owner.binding.prefixSegment, rel);
		if (isDirectoryPath(owner.resolved) || (!isRegularFile(owner.resolved) && isDirectoryPath(mirrorDir))) {
			if (isDirectoryPath(mirrorDir)) {
				return { kind: "directory", mirrorPath: mirrorDir, sourceRootPath: owner.resolved };
			}
			return undefined;
		}

		const mapping = toMirrorFile(owner.resolved);
		if (mapping === undefined) return undefined;
		return { kind: "file", mapping, mirrorPath: mapping.mirrorPath };
	};

	const toSourcePath = (mirrorFilePath: string): MirrorSourceResolution | undefined => {
		const resolvedFilesRoot = safeRealpath(filesRoot);
		const candidate = safeRealpath(mirrorFilePath);
		const rel = relative(resolvedFilesRoot, candidate);
		if (rel === "" || rel.startsWith("..") || isAbsolute(rel)) return undefined;
		const posixRel = rel.split(sep).join("/");
		const isVisual = posixRel.endsWith(MINSYNC_VISUAL_SUFFIX);
		if (!isVisual && !posixRel.endsWith(".md")) return undefined;
		const withoutSuffix = posixRel.slice(0, -(isVisual ? MINSYNC_VISUAL_SUFFIX.length : ".md".length));
		const slash = withoutSuffix.indexOf("/");
		if (slash === -1) return undefined;
		const prefixSegment = withoutSuffix.slice(0, slash);
		const rest = withoutSuffix.slice(slash + 1);
		const binding = byPrefix.get(prefixSegment);
		if (binding === undefined || rest.length === 0) return undefined;
		const sourcePath = resolve(binding.resolvedRoot, ...rest.split("/"));
		const virtualPath = `/${prefixSegment}/${rest}`;
		return {
			sourcePath,
			virtualPath,
			pagesMirrorPath: isVisual
				? parsedVisualOutputPath(workspaceRoot, virtualPath)
				: parsedOutputPath(workspaceRoot, virtualPath),
			mirrorKind: isVisual ? "visual" : "text",
		};
	};

	const loadMirrorDoc = (mirrorFilePath: string): CachedMirrorDoc | undefined => {
		let mtimeMs: number;
		try {
			mtimeMs = statSync(mirrorFilePath).mtimeMs;
		} catch {
			return undefined;
		}
		const cached = docCache.get(mirrorFilePath);
		if (cached !== undefined && cached.mtimeMs === mtimeMs) return cached;
		let markdown: string;
		try {
			markdown = readFileSync(mirrorFilePath, "utf8");
		} catch {
			return undefined;
		}
		const resolved = toSourcePath(mirrorFilePath);
		const pages = resolved !== undefined ? readPagesSidecar(resolved.pagesMirrorPath, markdown) : undefined;
		const entry: CachedMirrorDoc = { mtimeMs, lines: markdown.split("\n"), pages };
		if (docCache.size > 256) docCache.clear();
		docCache.set(mirrorFilePath, entry);
		return entry;
	};

	const locateLine = (
		mirrorFilePath: string,
		lineNumber: number,
		lineEnd: number = lineNumber,
	): MirrorLineLocation | undefined => {
		const doc = loadMirrorDoc(mirrorFilePath);
		if (doc === undefined || lineNumber < 1 || lineNumber > doc.lines.length) return undefined;
		let section: string | undefined;
		for (let index = lineNumber - 1; index >= 0 && section === undefined; index -= 1) {
			section = sectionLabel(doc.lines[index] ?? "");
		}
		let contentStart = lineNumber;
		let contentEnd = Math.min(lineEnd, doc.lines.length);
		while (contentStart < contentEnd && (doc.lines[contentStart - 1]?.trim() ?? "") === "") contentStart += 1;
		while (contentEnd > contentStart && (doc.lines[contentEnd - 1]?.trim() ?? "") === "") contentEnd -= 1;
		const range = doc.pages?.mode === "layout" ? pageRange(doc.pages, contentStart, contentEnd) : undefined;
		if (range === undefined && section === undefined) return undefined;
		return {
			...(range ?? {}),
			...(section !== undefined ? { section } : {}),
		};
	};

	const isUnderCloudRoot = async (sourcePath: string): Promise<boolean> => {
		if (options.cloudRoots === undefined) return false;
		cachedCloudRoots ??= options
			.cloudRoots()
			.then((roots) => roots.map((root) => canonicalPath(root.path)))
			.catch(() => []);
		const roots = await cachedCloudRoots;
		if (roots.length === 0) return false;
		const canonical = canonicalPath(sourcePath);
		return roots.some((root) => isPathInside(canonical, root));
	};

	return {
		filesRoot,
		sourceRoots,
		toMirrorFile,
		toMirrorTarget,
		toSourcePath,
		locateLine,
		isUnderCloudRoot,
	};
}

interface RgTextField {
	readonly text?: string;
	readonly bytes?: string;
}

function decodeRgText(data: RgTextField | undefined): string {
	if (typeof data?.text === "string") return data.text;
	if (typeof data?.bytes === "string") return Buffer.from(data.bytes, "base64").toString("utf8");
	return "";
}

function resolveRipgrepBinary(override?: string): string | undefined {
	if (override !== undefined) return existsSync(override) ? override : undefined;
	const names = process.platform === "win32" ? ["rg.exe", "rg"] : ["rg"];
	const pathEntries = (pathEnvValue(process.env) ?? "")
		.split(process.platform === "win32" ? ";" : ":")
		.filter(Boolean);
	for (const dir of pathEntries) {
		for (const name of names) {
			const candidate = join(dir, name);
			if (isRegularFile(candidate)) return candidate;
		}
	}
	try {
		const piBinDir = join(getAgentDir(), "bin");
		for (const name of names) {
			const candidate = join(piBinDir, name);
			if (isRegularFile(candidate)) return candidate;
		}
	} catch {}
	return undefined;
}

function runJsMirrorGrep(options: {
	readonly mapper: ParsedMirrorMapper;
	readonly target: MirrorTarget;
	readonly pattern: string;
	readonly glob?: string;
	readonly ignoreCase?: boolean;
	readonly literal?: boolean;
	readonly contextValue: number;
	readonly effectiveLimit: number;
	readonly maxPerFile: number;
	readonly signal?: AbortSignal;
}): {
	readonly rows: MirrorGrepHit[];
	readonly matchCount: number;
	readonly matchLimitReached: boolean;
	readonly perFileCapped: boolean;
} {
	const flags = options.ignoreCase ? "i" : "";
	const matcher = options.literal
		? new RegExp(escapeRegExp(options.pattern), flags)
		: new RegExp(options.pattern, flags);

	const globSpec = options.glob?.trim();
	const mirrorGlob = globSpec && globSpec.length > 0 ? rewriteMirrorGlob(globSpec) : undefined;
	const visualMirrorGlob = globSpec && globSpec.length > 0 ? rewriteVisualMirrorGlob(globSpec) : undefined;
	const globMatcher = mirrorGlob ? compileSimpleGlob(mirrorGlob) : undefined;
	const visualGlobMatcher =
		visualMirrorGlob && visualMirrorGlob !== mirrorGlob ? compileSimpleGlob(visualMirrorGlob) : undefined;

	const files: string[] = [];
	if (options.target.kind === "file") {
		files.push(options.target.mirrorPath);
		if (options.target.mapping.visualMirrorPath !== undefined) {
			files.push(options.target.mapping.visualMirrorPath);
		}
	} else {
		const rootDir = options.target.mirrorPath;
		const walk = (dir: string): void => {
			if (options.signal?.aborted) throw new Error("Operation aborted");
			let entries: Dirent[];
			try {
				entries = readdirSync(dir, { withFileTypes: true });
			} catch {
				return;
			}
			entries.sort((a, b) => a.name.localeCompare(b.name));
			for (const entry of entries) {
				const full = join(dir, entry.name);
				if (entry.isDirectory()) {
					walk(full);
				} else if (entry.isFile() && entry.name.endsWith(".md")) {
					if (globMatcher !== undefined) {
						const relPosix = relative(rootDir, full).split(sep).join("/");
						const matched =
							globMatcher(relPosix, entry.name) || visualGlobMatcher?.(relPosix, entry.name) === true;
						if (!matched) continue;
					}
					files.push(full);
				}
			}
		};
		walk(rootDir);
	}

	const rows: MirrorGrepHit[] = [];
	let matchCount = 0;
	let matchLimitReached = false;
	let perFileCapped = false;

	for (const mirrorPath of files) {
		if (options.signal?.aborted) throw new Error("Operation aborted");
		const mapped = options.target.kind === "file" ? options.target.mapping : options.mapper.toSourcePath(mirrorPath);
		if (mapped === undefined) continue;
		let text: string;
		try {
			text = readFileSync(mirrorPath, "utf8");
		} catch {
			continue;
		}
		const lines = text.split(/\r?\n/);
		const matchedIndices: number[] = [];
		for (let idx = 0; idx < lines.length; idx += 1) {
			if (!matcher.test(lines[idx] ?? "")) continue;
			if (matchedIndices.length >= options.maxPerFile) {
				perFileCapped = true;
				break;
			}
			if (matchCount + matchedIndices.length >= options.effectiveLimit) {
				matchLimitReached = true;
				break;
			}
			matchedIndices.push(idx);
		}
		if (matchedIndices.length === 0) {
			if (matchLimitReached) break;
			continue;
		}
		const matchSet = new Set(matchedIndices);
		const included = new Set<number>();
		for (const idx of matchedIndices) {
			const lo = Math.max(0, idx - options.contextValue);
			const hi = Math.min(lines.length - 1, idx + options.contextValue);
			for (let lineIdx = lo; lineIdx <= hi; lineIdx += 1) included.add(lineIdx);
		}
		const sortedIndices = [...included].sort((a, b) => a - b);
		for (const idx of sortedIndices) {
			rows.push({
				mirrorPath,
				sourcePath: mapped.sourcePath,
				lineNumber: idx + 1,
				text: lines[idx] ?? "",
				isMatch: matchSet.has(idx),
			});
		}
		matchCount += matchedIndices.length;
		if (matchLimitReached) break;
	}

	return { rows, matchCount, matchLimitReached, perFileCapped };
}

function compileSimpleGlob(glob: string): (relPosix: string, fileName: string) => boolean {
	const negated = glob.startsWith("!");
	const pattern = negated ? glob.slice(1) : glob;
	const hasSlash = pattern.includes("/");
	let regexStr = "^";
	for (let i = 0; i < pattern.length; i += 1) {
		const ch = pattern[i] as string;
		if (ch === "*" && pattern[i + 1] === "*") {
			regexStr += ".*";
			i += 1;
			if (pattern[i + 1] === "/") i += 1;
		} else if (ch === "*") {
			regexStr += "[^/]*";
		} else if (ch === "?") {
			regexStr += "[^/]";
		} else if (ch === "{") {
			const end = pattern.indexOf("}", i);
			if (end !== -1) {
				const alts = pattern
					.slice(i + 1, end)
					.split(",")
					.map((alt) => alt.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
				regexStr += `(?:${alts.join("|")})`;
				i = end;
			} else {
				regexStr += "\\{";
			}
		} else {
			regexStr += ch.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
		}
	}
	regexStr += "$";
	const re = new RegExp(regexStr);
	return (relPosix: string, fileName: string) => {
		const matched = hasSlash ? re.test(relPosix) : re.test(fileName);
		return negated ? !matched : matched;
	};
}

interface MirrorGrepHit {
	readonly mirrorPath: string;
	readonly sourcePath: string;
	readonly lineNumber: number;
	readonly text: string;
	readonly isMatch: boolean;
}

export interface MirrorGrepExecutionResult {
	readonly output: string;
	readonly matchCount: number;
	readonly matchedSources: readonly string[];
	readonly details: GrepToolDetails & {
		readonly method: "grep";
		readonly source: "parsed-mirror";
		readonly resultCount: number;
		readonly matchCount: number;
		readonly sources: readonly string[];
		readonly results: readonly SearchDocumentRetrievalTraceResult[];
		readonly perFileCapped?: boolean;
	};
}

export interface RunMirrorGrepOptions {
	readonly mapper: ParsedMirrorMapper;
	readonly target: MirrorTarget;
	readonly pattern: string;
	readonly glob?: string;
	readonly ignoreCase?: boolean;
	readonly literal?: boolean;
	readonly context?: number;
	readonly limit?: number;
	readonly maxMatchesPerFile?: number;
	readonly ledger?: EvidenceLedger;
	readonly rgPath?: string;
	readonly signal?: AbortSignal;
	readonly changedSources?: ChangedSourceLookup;
}

export async function runMirrorGrep(options: RunMirrorGrepOptions): Promise<MirrorGrepExecutionResult> {
	if (options.signal?.aborted) throw new Error("Operation aborted");
	const rgPath = resolveRipgrepBinary(options.rgPath);

	const isDir = options.target.kind !== "file";
	const contextValue =
		options.context !== undefined && options.context > 0 ? Math.min(Math.floor(options.context), 20) : 0;
	const effectiveLimit = Math.max(1, Math.floor(options.limit ?? DEFAULT_GREP_LIMIT));
	const maxPerFile = Math.max(1, Math.floor(options.maxMatchesPerFile ?? DEFAULT_PER_FILE_MATCH_CAP));

	const found =
		rgPath === undefined
			? runJsMirrorGrep({
					mapper: options.mapper,
					target: options.target,
					pattern: options.pattern,
					glob: options.glob,
					ignoreCase: options.ignoreCase,
					literal: options.literal,
					contextValue,
					effectiveLimit,
					maxPerFile,
					signal: options.signal,
				})
			: await new Promise<{
					readonly rows: MirrorGrepHit[];
					readonly matchCount: number;
					readonly matchLimitReached: boolean;
					readonly perFileCapped: boolean;
				}>((resolvePromise, rejectPromise) => {
					const args: string[] = [
						"--no-config",
						"--json",
						"--line-number",
						"--color=never",
						"--no-ignore",
						"--hidden",
						"--max-count",
						String(maxPerFile),
					];
					if (options.ignoreCase) args.push("--ignore-case");
					if (options.literal) args.push("--fixed-strings");
					if (options.glob !== undefined && options.glob.trim() !== "") {
						const trimmedGlob = options.glob.trim();
						const baseGlob = rewriteMirrorGlob(trimmedGlob);
						const visualGlob = rewriteVisualMirrorGlob(trimmedGlob);
						args.push("--glob", baseGlob);
						if (visualGlob !== baseGlob) args.push("--glob", visualGlob);
					}
					if (contextValue > 0) args.push("--context", String(contextValue));
					if (isDir) {
						args.push("--", options.pattern, ".");
					} else {
						args.push("--", options.pattern, options.target.mirrorPath);
						if (options.target.mapping.visualMirrorPath !== undefined) {
							args.push(options.target.mapping.visualMirrorPath);
						}
					}

					const child = spawn(rgPath, args, {
						cwd: isDir ? options.target.mirrorPath : undefined,
						stdio: ["ignore", "pipe", "pipe"],
					});
					const rl = createInterface({ input: child.stdout });
					let stderr = "";
					let matchCount = 0;
					let matchLimitReached = false;
					let perFileCapped = false;
					let aborted = false;
					let killedDueToLimit = false;
					let done = false;
					let limitHit = false;
					let lastFile: string | undefined;
					let trailingContextEnd = 0;
					const perFileCount = new Map<string, number>();
					const rows: MirrorGrepHit[] = [];

					const stopChild = (dueToLimit = false): void => {
						if (!child.killed) {
							killedDueToLimit = dueToLimit;
							child.kill();
						}
					};
					const onAbort = (): void => {
						aborted = true;
						stopChild();
					};
					options.signal?.addEventListener("abort", onAbort, { once: true });
					child.stderr?.on("data", (chunk: Buffer) => {
						stderr += chunk.toString("utf8");
					});
					const cleanup = (): void => {
						rl.close();
						options.signal?.removeEventListener("abort", onAbort);
					};

					rl.on("line", (line) => {
						if (done || line.trim().length === 0) return;
						let event: {
							type?: string;
							data?: {
								path?: RgTextField;
								line_number?: number;
								lines?: RgTextField;
							};
						};
						try {
							event = JSON.parse(line);
						} catch {
							return;
						}
						const isMatch = event.type === "match";
						if (!isMatch && event.type !== "context") return;
						const rawPath = decodeRgText(event.data?.path);
						const lineNumber = event.data?.line_number;
						if (!rawPath || typeof lineNumber !== "number") return;
						const mirrorPath = isDir ? resolve(options.target.mirrorPath, rawPath) : resolve(rawPath);
						const mapped =
							options.target.kind === "file" ? options.target.mapping : options.mapper.toSourcePath(mirrorPath);
						if (mapped === undefined) return;
						const lineText = decodeRgText(event.data?.lines).replace(/\r?\n?$/, "");

						if (!limitHit) {
							lastFile = mirrorPath;
							rows.push({
								mirrorPath,
								sourcePath: mapped.sourcePath,
								lineNumber,
								text: lineText,
								isMatch,
							});
							if (!isMatch) return;
							matchCount += 1;
							const fileCount = (perFileCount.get(mirrorPath) ?? 0) + 1;
							perFileCount.set(mirrorPath, fileCount);
							if (fileCount >= maxPerFile) perFileCapped = true;
							if (matchCount >= effectiveLimit) {
								limitHit = true;
								trailingContextEnd = lineNumber + contextValue;
							}
							return;
						}

						const inWindow = mirrorPath === lastFile && lineNumber <= trailingContextEnd;
						if (inWindow) {
							rows.push({
								mirrorPath,
								sourcePath: mapped.sourcePath,
								lineNumber,
								text: lineText,
								isMatch: false,
							});
						}
						if (isMatch) matchLimitReached = true;
						if (matchLimitReached && !(inWindow && lineNumber < trailingContextEnd)) {
							done = true;
							stopChild(true);
						}
					});

					child.on("error", (error) => {
						cleanup();
						rejectPromise(new Error(`Failed to run ripgrep: ${error.message}`));
					});
					child.on("close", (code) => {
						cleanup();
						if (aborted) {
							rejectPromise(new Error("Operation aborted"));
							return;
						}
						if (!killedDueToLimit && code !== 0 && code !== 1) {
							rejectPromise(new Error(stderr.trim() || `ripgrep exited with code ${code}`));
							return;
						}
						resolvePromise({ rows, matchCount, matchLimitReached, perFileCapped });
					});
				});

	const current = await rereadChangedSources(found.rows, options, contextValue, Math.min(maxPerFile, effectiveLimit));
	const capped = capMatches(current.rows, effectiveLimit);
	const hits = {
		...found,
		rows: capped.rows,
		matchCount: capped.matchCount,
		matchLimitReached: found.matchLimitReached || capped.limited,
	};

	if (hits.matchCount === 0) {
		return {
			output: "No matches found in parsed document mirrors.",
			matchCount: 0,
			matchedSources: [],
			details: {
				method: "grep",
				source: "parsed-mirror",
				resultCount: 0,
				matchCount: 0,
				sources: [],
				results: [],
			},
		};
	}

	const blocks: {
		readonly mirrorPath: string;
		readonly sourcePath: string;
		readonly rows: MirrorGrepHit[];
	}[] = [];
	for (const row of hits.rows) {
		const prev = blocks[blocks.length - 1];
		const lastRow = prev?.rows[prev.rows.length - 1];
		if (
			prev !== undefined &&
			lastRow !== undefined &&
			prev.mirrorPath === row.mirrorPath &&
			row.lineNumber <= lastRow.lineNumber + 1
		) {
			prev.rows.push(row);
		} else {
			blocks.push({ mirrorPath: row.mirrorPath, sourcePath: row.sourcePath, rows: [row] });
		}
	}

	const outputLines: string[] = [];
	const matchedSources = new Set<string>();
	const staleSources = new Set<string>();
	const currentSources = new Set<string>();
	const traceResults: SearchDocumentRetrievalTraceResult[] = [];
	let linesTruncated = false;

	const groupedBySource = new Map<string, typeof blocks>();
	for (const block of blocks) {
		const list = groupedBySource.get(block.sourcePath);
		if (list !== undefined) list.push(block);
		else groupedBySource.set(block.sourcePath, [block]);
	}

	const { commonRoot, relativePaths } = factorCommonRoot([...groupedBySource.keys()]);
	if (commonRoot !== undefined) outputLines.push(`Root: ${commonRoot}`);

	let globalBlockIndex = 0;
	for (const [sourcePath, fileBlocks] of groupedBySource) {
		if (!matchedSources.has(sourcePath)) {
			matchedSources.add(sourcePath);
			const firstMirrorPath = fileBlocks[0]?.mirrorPath;
			if (firstMirrorPath !== undefined && current.current.has(firstMirrorPath)) {
				currentSources.add(sourcePath);
			} else if (firstMirrorPath !== undefined && isMirrorStale(sourcePath, firstMirrorPath)) {
				const reason = current.kept.get(firstMirrorPath);
				staleSources.add(reason === undefined ? sourcePath : `${sourcePath} (${reason})`);
			}
		}

		const displayPath = relativePaths.get(sourcePath) ?? sourcePath;
		const isGroupedFile = fileBlocks.length > 1;
		if (isGroupedFile) outputLines.push(displayPath);
		let prevLocLabel: string | undefined;

		for (const block of fileBlocks) {
			const blockIndex = globalBlockIndex++;
			const firstLine = block.rows[0]?.lineNumber ?? 1;
			const lastLine = block.rows[block.rows.length - 1]?.lineNumber ?? firstLine;
			const matchedRows = block.rows.filter((row) => row.isMatch);
			const matchStart = matchedRows[0]?.lineNumber ?? firstLine;
			const matchEnd = matchedRows[matchedRows.length - 1]?.lineNumber ?? lastLine;
			const blockSource = current.current.get(block.mirrorPath);
			const loc =
				blockSource === undefined
					? options.mapper.locateLine(block.mirrorPath, matchStart, matchEnd)
					: locateLines(blockSource.lines, matchStart, matchEnd, blockSource.pages);
			const snippet = block.rows.map((row) => row.text).join("\n");
			const evidenceId = options.ledger?.register({
				method: "grep",
				source: block.sourcePath,
				content: snippet,
				lineNumber: firstLine,
				lineEnd: lastLine,
				...(loc?.pageStart !== undefined && loc?.pageEnd !== undefined
					? { pageStart: loc.pageStart, pageEnd: loc.pageEnd }
					: {}),
				...(loc?.section !== undefined ? { section: loc.section } : {}),
			});
			traceResults.push({
				source: block.sourcePath,
				excerpt: snippet.slice(0, 400),
				score: 1 / (blockIndex + 1),
			});
			const locLabel = describeLocation({
				...(loc?.pageStart !== undefined ? { pageStart: loc.pageStart, pageEnd: loc.pageEnd } : {}),
				...(loc?.section !== undefined ? { section: loc.section } : {}),
			});
			if (isGroupedFile) {
				const showLoc = locLabel !== undefined && locLabel !== prevLocLabel;
				const subHeaderParts = [
					...(evidenceId !== undefined ? [`[${evidenceId}]`] : []),
					...(showLoc ? [`(${locLabel})`] : []),
				];
				if (subHeaderParts.length > 0) outputLines.push(`  ${subHeaderParts.join(" ")}`);
				prevLocLabel = locLabel;
			} else {
				const headerParts = [
					...(evidenceId !== undefined ? [`[${evidenceId}]`] : []),
					displayPath,
					...(locLabel !== undefined ? [`(${locLabel})`] : []),
				];
				outputLines.push(headerParts.join(" "));
			}
			const lineIndent = isGroupedFile ? "    " : "  ";
			for (const row of block.rows) {
				const { text, wasTruncated } = truncateLine(row.text, GREP_MAX_LINE_LENGTH);
				if (wasTruncated) linesTruncated = true;
				const sepChar = row.isMatch ? ":" : "-";
				outputLines.push(`${lineIndent}L${row.lineNumber}${sepChar} ${text}`);
			}
		}
	}

	const rawOutput = outputLines.join("\n");
	const truncation = truncateHead(rawOutput, { maxLines: Number.MAX_SAFE_INTEGER });
	let output = truncation.content;
	const notices: string[] = [
		"Searched parsed markdown mirrors (includes PDF/HWP/DOCX/XLSX/PPTX); line numbers (L#) are parsed-markdown lines — pass offset=L# to `read` on the original path to inspect surrounding context.",
	];
	if (staleSources.size > 0) {
		const listed = [...staleSources].slice(0, 5).join(", ");
		const extra = staleSources.size > 5 ? ` (+${staleSources.size - 5} more)` : "";
		notices.push(`Mirror may be stale (source changed since the last refresh): ${listed}${extra}.`);
		const unavailable = options.changedSources?.unavailable();
		if (unavailable !== undefined) {
			notices.push(`Changed sources were not re-read because the mirror index did not load: ${unavailable}`);
		}
	}
	if (currentSources.size > 0) {
		const listed = [...currentSources].slice(0, 5).join(", ");
		const extra = currentSources.size > 5 ? ` (+${currentSources.size - 5} more)` : "";
		notices.push(
			`Files modified after the last refresh were read from the current file, so their lines are current: ${listed}${extra}.`,
		);
	}
	if (hits.perFileCapped) {
		notices.push(`Capped at ${maxPerFile} matches per file.`);
	}
	if (hits.matchLimitReached) {
		notices.push(`${effectiveLimit} matches limit reached. Use limit=${effectiveLimit * 2} or narrow pattern/path.`);
	}
	if (truncation.truncated) {
		notices.push(`${formatSize(DEFAULT_MAX_BYTES)} output limit reached.`);
	}
	if (linesTruncated) {
		notices.push(`Some lines truncated to ${GREP_MAX_LINE_LENGTH} chars. Use read tool to see full lines.`);
	}
	output += `\n\n[${notices.join(" ")}]`;

	const details: MirrorGrepExecutionResult["details"] = {
		method: "grep",
		source: "parsed-mirror",
		resultCount: traceResults.length,
		matchCount: hits.matchCount,
		sources: [...matchedSources],
		results: traceResults,
		...(hits.matchLimitReached ? { matchLimitReached: effectiveLimit } : {}),
		...(truncation.truncated ? { truncation } : {}),
		...(linesTruncated ? { linesTruncated: true } : {}),
		...(hits.perFileCapped ? { perFileCapped: true } : {}),
	};

	return {
		output,
		matchCount: hits.matchCount,
		matchedSources: [...matchedSources],
		details,
	};
}

const grepSchema = Type.Object({
	pattern: Type.String({ description: "Search pattern (regex or literal string)" }),
	path: Type.Optional(
		Type.String({
			description:
				"Directory, file, or virtual datasource path to search. Omit to search across all indexed local document mirrors; pass a folder or file inside search folders to narrow; or pass '/<datasourceId>' (e.g. '/wombat', '/mailcrawl', '/telegram', '/slack', '/discord', '/kakao', '/obsidian', '/notion') or '/datasources' to run exact-match grep directly on parsed datasource mirrors/archives.",
		}),
	),
	glob: Type.Optional(
		Type.String({
			description:
				"Filter files by glob pattern relative to path, e.g. '*.pdf', '*.hwp', 'contracts/**/*.docx'. Automatically matches parsed markdown mirrors.",
		}),
	),
	ignoreCase: Type.Optional(Type.Boolean({ description: "Case-insensitive search (default: false)" })),
	literal: Type.Optional(
		Type.Boolean({ description: "Treat pattern as literal string instead of regex (default: false)" }),
	),
	context: Type.Optional(
		Type.Number({ description: "Number of lines to show before and after each match (default: 0)" }),
	),
	limit: Type.Optional(Type.Number({ description: "Maximum number of matches to return (default: 100)" })),
});

const readSchema = Type.Object({
	path: Type.String({ description: "Path to the file to read (relative or absolute)" }),
	offset: Type.Optional(Type.Number({ description: "Line number to start reading from (1-indexed)" })),
	limit: Type.Optional(Type.Number({ description: "Maximum number of lines to read" })),
	start: Type.Optional(
		Type.Union([Type.Number(), Type.String()], {
			description:
				'Video files only: where to start looking, in seconds or as m:ss / h:mm:ss (default 0). A search hit such as "Video file: a.mp4, 1:15–1:45" gives the range to open.',
		}),
	),
	duration: Type.Optional(
		Type.Number({
			description: `Video files only: how many seconds to look at from start (default ${DEFAULT_VIDEO_SECONDS}, at most ${MAX_VIDEO_SECONDS}).`,
		}),
	),
	frames: Type.Optional(
		Type.Number({
			description: `Video files only: how many still frames to take, evenly spread over the range (default ${DEFAULT_VIDEO_FRAMES}, at most ${MAX_VIDEO_FRAMES}). Use fewer for a quick look, more to catch a short event.`,
		}),
	),
});

export interface ParsedMirrorToolsExtensionOptions {
	readonly workspaceRoot: string;
	readonly searchPaths: readonly string[];
	readonly ledger?: EvidenceLedger;
	readonly cloudRoots?: () => Promise<readonly CloudRoot[]>;
	readonly rgPath?: string;
	readonly datasourceSkills?: readonly DatasourceSkill[];
	readonly changedSources?: ChangedSourceLookup;
}

const textResult = (text: string): { content: [{ type: "text"; text: string }]; details: undefined } => ({
	content: [{ type: "text", text }],
	details: undefined,
});

const clock = (seconds: number): string => formatVideoTime(seconds);

const given = (value: unknown): unknown => (value === null || value === "" ? undefined : value);

function modelAcceptsImages(ctx: unknown): boolean {
	const input = (ctx as { model?: { input?: readonly string[] } } | undefined)?.model?.input;
	return input === undefined || input.includes("image");
}

async function readAudioNote(
	abs: string,
	params: { readonly start?: unknown; readonly duration?: unknown },
	ledger: EvidenceLedger | undefined,
	signal: AbortSignal | undefined,
): Promise<{ content: Array<{ type: "text"; text: string }>; details: undefined }> {
	const name = basename(abs);
	let total: number | undefined;
	if (ffmpegAvailable()) {
		try {
			total = await probeVideoDuration(abs, signal);
		} catch {
			total = undefined;
		}
	}
	const requestedStart = given(params.start);
	const requestedDuration = given(params.duration);
	const start = requestedStart === undefined ? undefined : parseTimeSpec(requestedStart);
	const duration =
		typeof requestedDuration === "number" && Number.isFinite(requestedDuration) && requestedDuration > 0
			? requestedDuration
			: DEFAULT_VIDEO_SECONDS;
	const asked = start !== undefined || requestedDuration !== undefined;
	const from = start ?? 0;
	const to = total === undefined ? from + duration : Math.min(total, from + duration);
	const range = asked && (total === undefined || from < total) ? `${clock(from)}–${clock(to)}` : undefined;
	const length = total === undefined ? "" : `, ${clock(total)} long`;
	const summary = `Audio file: ${name}${range === undefined ? "" : `, ${range}`}${total === undefined ? "" : ` of ${clock(total)}`}`;
	const evidenceId = ledger?.register({
		method: "read",
		source: abs,
		content: summary,
		mediaKind: "audio",
		...(range === undefined ? {} : { startSec: from, endSec: to }),
	});
	return textResult(
		`[${evidenceId !== undefined ? `${evidenceId} | ` : ""}Audio file: ${name}${length}. You cannot hear or play audio here and there is no transcript of it, so what is said or played in it is not available. A search hit names the time range where it matched (for example 1:10–1:40): give that range as the evidence, and say the words or sounds were not verified instead of guessing them.]`,
	);
}

async function readVideoRange(
	abs: string,
	params: { readonly start?: unknown; readonly duration?: unknown; readonly frames?: unknown },
	ledger: EvidenceLedger | undefined,
	ctx: unknown,
	signal: AbortSignal | undefined,
): Promise<{
	content: Array<{ type: "text"; text: string } | { type: "image"; data: string; mimeType: string }>;
	details: undefined;
}> {
	const name = basename(abs);
	if (!modelAcceptsImages(ctx))
		return textResult(
			`[The current model does not support images, so no frames of ${name} can be shown. Find it by search hits (file and time range) or by text in other files.]`,
		);
	let start = 0;
	const requestedStart = given(params.start);
	if (requestedStart !== undefined) {
		const parsed = parseTimeSpec(requestedStart);
		if (parsed === undefined)
			return textResult(
				`Invalid start ${JSON.stringify(requestedStart)}: use seconds (90) or m:ss / h:mm:ss (1:30).`,
			);
		start = parsed;
	}
	const requestedDuration = given(params.duration);
	const requestedFrames = given(params.frames);
	const duration =
		typeof requestedDuration === "number" && Number.isFinite(requestedDuration) ? requestedDuration : undefined;
	const frames = typeof requestedFrames === "number" && Number.isFinite(requestedFrames) ? requestedFrames : undefined;
	if (!ffmpegAvailable())
		return textResult(`Cannot show ${name}: ffmpeg and ffprobe are not installed or not on PATH.`);
	let total: number;
	try {
		total = await probeVideoDuration(abs, signal);
	} catch {
		return textResult(
			`Could not read ${name} as a video, so no frames can be shown. The file may be damaged or not a video.`,
		);
	}
	const plan = planFrameTimes({ start, duration, frames, total });
	if (plan === undefined)
		return textResult(
			`start ${clock(start)} is past the end of ${name}, which is only ${clock(total)} long. Pick a start before ${clock(total)}.`,
		);
	let shots: Awaited<ReturnType<typeof extractVideoFrames>>;
	try {
		shots = await extractVideoFrames(abs, plan.times, signal);
	} catch {
		return textResult(`Could not decode frames of ${name} between ${clock(plan.start)} and ${clock(plan.end)}.`);
	}
	const fine = (plan.end - plan.start) / plan.times.length < FINE_FRAME_GAP_SECONDS;
	const at = (seconds: number): string => formatVideoTime(seconds, fine);
	const span = `${at(plan.start)}–${at(plan.end)}`;
	const times = shots.map((shot) => at(shot.time)).join(", ");
	const summary = `Video file: ${name}, ${span} of ${clock(total)}: ${shots.length} frame${shots.length === 1 ? "" : "s"} viewed at ${times}`;
	const evidenceId = ledger?.register({
		method: "read",
		source: abs,
		content: summary,
		mediaKind: "video",
		startSec: plan.start,
		endSec: plan.end,
	});
	const gap = (plan.end - plan.start) / shots.length;
	const gapLabel = String(gap >= 10 ? Math.round(gap) : Math.round(gap * 10) / 10);
	const header = `[${evidenceId !== undefined ? `${evidenceId} | ` : ""}${summary}. Still frames only, about ${gapLabel} s apart: motion between them and any sound are not shown, and an event shorter than the gap can be missed, so these frames alone do not show that something is absent. Use start/duration/frames to look at another range or more closely.]`;
	const content: Array<{ type: "text"; text: string } | { type: "image"; data: string; mimeType: string }> = [
		{ type: "text", text: header },
	];
	for (const shot of shots) {
		content.push({ type: "text", text: `Frame of ${name} at ${at(shot.time)}:` });
		content.push({ type: "image", data: shot.jpeg.toString("base64"), mimeType: "image/jpeg" });
	}
	return { content, details: undefined };
}

export function createParsedMirrorToolsExtension(options: ParsedMirrorToolsExtensionOptions): ExtensionFactory {
	const mapper = createParsedMirrorMapper({
		workspaceRoot: options.workspaceRoot,
		searchPaths: options.searchPaths,
		cloudRoots: options.cloudRoots,
	});

	return (pi: ExtensionAPI): void => {
		if (typeof pi.registerTool !== "function") return;

		const baseGrep = createGrepToolDefinition(options.workspaceRoot);
		const baseRead = createReadToolDefinition(options.workspaceRoot);
		const configuredGrepPaths = [
			...new Set(
				(options.datasourceSkills ?? [])
					.filter((skill) => typeof skill.grep === "function")
					.map((skill) => `/${skill.describe().datasourceId ?? skill.describe().name}`),
			),
		];
		const configuredGrepHint =
			configuredGrepPaths.length > 0
				? ` Configured datasource virtual paths: ${configuredGrepPaths.map((p) => `'${p}'`).join(", ")}, or '/datasources' for all.`
				: " For configured datasource virtual paths ('/<datasourceId>' or '/datasources' for all), runs exact-match grep directly over each datasource's parsed mirror or read-only SQLite archive.";
		const dynamicGrepSchema =
			configuredGrepPaths.length > 0
				? Type.Object({
						...grepSchema.properties,
						path: Type.Optional(
							Type.String({
								description: `Directory, file, or virtual datasource path to search. Omit to search across all indexed local document mirrors; pass a folder or file inside search folders to narrow; or pass one of the configured datasource virtual paths (${configuredGrepPaths.map((p) => `'${p}'`).join(", ")}, or '/datasources' for all) to run exact-match grep directly on parsed datasource mirrors/archives.`,
							}),
						),
					})
				: grepSchema;

		const mirrorGrepTool: ToolDefinition<typeof grepSchema, GrepToolDetails | undefined> = {
			...baseGrep,
			name: "grep",
			label: "grep",
			description: `Search file or datasource contents for an exact string or regex pattern. For configured search folders (or when path is omitted), searches AutoRAG's local parsed markdown mirrors with ripgrep — covering PDF, HWP/HWPX, DOCX, XLSX, PPTX, EML, and text files rapidly without downloading cloud placeholders, and returns original file paths with [eN] citation ids, parsed line numbers (L#), and page/section locations. For configured datasource virtual paths, runs exact-match grep directly over each datasource's parsed mirror or read-only SQLite archive without invoking embedding/ranking models.${configuredGrepHint} Falls back to raw filesystem grep for paths outside search folders or unmirrored files. Output is truncated to ${DEFAULT_GREP_LIMIT} matches or ${DEFAULT_MAX_BYTES / 1024}KB.`,
			parameters: dynamicGrepSchema,
			async execute(toolCallId, params, signal, onUpdate, ctx) {
				const dsTarget = resolveDatasourceGrepTarget(params.path, options.datasourceSkills ?? []);
				if (dsTarget !== undefined) {
					const effectiveLimit = Math.max(1, Math.floor(params.limit ?? DEFAULT_GREP_LIMIT));
					const skills = dsTarget.kind === "all" ? dsTarget.skills : [dsTarget.skill];
					const { hits, limitReached, searchedDatasources } = await grepDatasourceSkills(skills, params.pattern, {
						literal: params.literal,
						ignoreCase: params.ignoreCase,
						context: params.context,
						limit: effectiveLimit,
						...(dsTarget.kind === "single" ? { scope: dsTarget.scope } : {}),
						signal,
					});
					const formatted = formatDatasourceGrepOutput(hits, options.ledger, {
						limit: effectiveLimit,
						limitReached,
						searchedDatasources,
					});
					return {
						content: [{ type: "text", text: formatted.output }],
						details: {
							method: "grep",
							source: "datasource-parsed-mirror",
							resultCount: formatted.results.length,
							matchCount: formatted.matchCount,
							sources: formatted.sources,
							results: formatted.results,
							...(limitReached ? { matchLimitReached: effectiveLimit } : {}),
						} as unknown as GrepToolDetails,
					};
				}
				const cwd = ctx?.cwd || options.workspaceRoot;
				const target = mapper.toMirrorTarget(params.path, cwd);
				if (target !== undefined) {
					if (
						target.kind === "file" &&
						!shouldPreferMirrorForRead(target.mapping.sourcePath) &&
						target.mapping.stale &&
						!(await mapper.isUnderCloudRoot(target.mapping.sourcePath)) &&
						(await readChangedSource(options.changedSources, target.mapping.virtualPath, signal)) === undefined
					) {
						return baseGrep.execute(toolCallId, params, signal, onUpdate, ctx);
					}
					const result = await runMirrorGrep({
						mapper,
						target,
						pattern: params.pattern,
						glob: params.glob,
						ignoreCase: params.ignoreCase,
						literal: params.literal,
						context: params.context,
						limit: params.limit,
						ledger: options.ledger,
						rgPath: options.rgPath,
						signal,
						...(options.changedSources === undefined ? {} : { changedSources: options.changedSources }),
					});
					return {
						content: [{ type: "text", text: result.output }],
						details: result.details,
					};
				}
				return baseGrep.execute(toolCallId, params, signal, onUpdate, ctx);
			},
		};

		const mirrorReadTool: ToolDefinition<typeof readSchema, ReadToolDetails | undefined> = {
			...baseRead,
			name: "read",
			label: "read",
			description:
				'Read the contents of a file. For parsed documents (PDF, HWP/HWPX, DOCX, XLSX, PPTX, EML) and cloud-hosted indexed files, reads AutoRAG\'s parsed markdown mirror directly with page/section context and an [eN] citation id — matching line numbers returned by `grep`. Supports plain text, code, and images (jpg, png, gif, webp, bmp) directly from disk. Use offset/limit for large files. For video files (mp4, m4v, mov, mkv, webm) it returns still frames of one time range as images: pass start (seconds or m:ss), duration and frames to look at the range a search hit names (e.g. "Video file: a.mp4, 1:15–1:45") or to scan another part; the audio track is not included. An audio file (mp3, m4a, wav, flac, ogg, opus, aac) cannot be played: read returns its length and a note, not sound.',
			parameters: readSchema,
			async execute(toolCallId, params, signal, onUpdate, ctx) {
				const dsReadTarget = resolveDatasourceGrepTarget(params.path, options.datasourceSkills ?? []);
				if (dsReadTarget !== undefined) {
					const targetPath = dsReadTarget.kind === "single" ? dsReadTarget.scope : "/datasources";
					return {
						content: [
							{
								type: "text",
								text: `${targetPath} is a virtual datasource identifier, not a local OS file path. Use \`grep(pattern, path="${targetPath}", context=3)\` for surrounding lines or the datasource's \`search_datasource_*\` tool.`,
							},
						],
						details: undefined,
					};
				}
				const cwd = ctx?.cwd || options.workspaceRoot;
				const abs = resolveUserPath(params.path, cwd);
				if (isVideoPath(abs) && isRegularFile(abs)) return readVideoRange(abs, params, options.ledger, ctx, signal);
				if (isAudioPath(abs) && isRegularFile(abs)) return readAudioNote(abs, params, options.ledger, signal);
				const mapping = mapper.toMirrorFile(abs);
				if (mapping !== undefined) {
					const preferMirror =
						shouldPreferMirrorForRead(mapping.sourcePath) || (await mapper.isUnderCloudRoot(mapping.sourcePath));
					if (preferMirror) {
						const currentSource = await readChangedSource(options.changedSources, mapping.virtualPath, signal);
						if (currentSource !== undefined) {
							const shown = sliceCurrentLines(currentSource.lines, params.offset, params.limit);
							const loc = locateLines(currentSource.lines, shown.startLine, shown.endLine, currentSource.pages);
							const evidenceId = options.ledger?.register({
								method: "read",
								source: mapping.sourcePath,
								content: shown.body,
								lineNumber: shown.startLine,
								lineEnd: shown.endLine,
								...(loc.pageStart !== undefined && loc.pageEnd !== undefined
									? { pageStart: loc.pageStart, pageEnd: loc.pageEnd }
									: {}),
								...(loc.section !== undefined ? { section: loc.section } : {}),
							});
							const locLabel = describeLocation(loc);
							const visualNote =
								mapping.visualMirrorPath !== undefined
									? ` · visual extraction mirror available: ${mapping.visualMirrorPath}`
									: "";
							const header = `[${evidenceId !== undefined ? `${evidenceId} | ` : ""}Parsed from the current ${mapping.sourcePath}${locLabel !== undefined ? ` (${locLabel})` : ""} — modified after the last refresh, read as it is now${visualNote}]`;
							const combinedText = `${header}\n${shown.text}`;
							return {
								content: [{ type: "text", text: combinedText }],
								details: undefined,
								structuredContent: combinedText,
							};
						}
						const mirrorResult = await baseRead.execute(
							toolCallId,
							{ ...params, path: mapping.mirrorPath },
							signal,
							onUpdate,
							ctx,
						);
						const textBlock = mirrorResult.content.find((item) => item.type === "text");
						if (textBlock !== undefined && textBlock.type === "text") {
							const startLine = params.offset ? Math.max(1, Math.floor(params.offset)) : 1;
							const contentBody = textBlock.text.replace(
								/\n\n\[(?:Showing lines|(?:\d+) more lines)[^\]]*\]$/u,
								"",
							);
							const shownLines = contentBody.split("\n").length;
							const endLine = startLine + Math.max(0, shownLines - 1);
							const loc = mapper.locateLine(mapping.mirrorPath, startLine, endLine);
							const evidenceId = options.ledger?.register({
								method: "read",
								source: mapping.sourcePath,
								content: contentBody,
								lineNumber: startLine,
								lineEnd: endLine,
								...(loc?.pageStart !== undefined && loc?.pageEnd !== undefined
									? { pageStart: loc.pageStart, pageEnd: loc.pageEnd }
									: {}),
								...(loc?.section !== undefined ? { section: loc.section } : {}),
							});
							const locLabel = describeLocation({
								lineStart: startLine,
								lineEnd: endLine,
								...(loc?.pageStart !== undefined ? { pageStart: loc.pageStart, pageEnd: loc.pageEnd } : {}),
								...(loc?.section !== undefined ? { section: loc.section } : {}),
							});
							const staleNote = mapping.stale ? " — warning: source modified after last refresh" : "";
							const visualNote =
								mapping.visualMirrorPath !== undefined
									? ` · visual extraction mirror available: ${mapping.visualMirrorPath}`
									: "";
							const header = `[${evidenceId !== undefined ? `${evidenceId} | ` : ""}Parsed mirror of ${mapping.sourcePath}${locLabel !== undefined ? ` (${locLabel})` : ""}${staleNote}${visualNote}]`;
							const combinedText = `${header}\n${textBlock.text}`;
							return {
								...mirrorResult,
								content: [{ type: "text", text: combinedText }],
								structuredContent: combinedText,
							};
						}
						return mirrorResult;
					}
					if (mapping.visualMirrorPath !== undefined && isRegularFile(mapping.visualMirrorPath)) {
						const imageResult = await baseRead.execute(toolCallId, params, signal, onUpdate, ctx);
						try {
							const visualText = readFileSync(mapping.visualMirrorPath, "utf8").trim();
							if (visualText.length > 0) {
								const excerpt = visualText.slice(0, 8_000);
								const evidenceId = options.ledger?.register({
									method: "read",
									source: mapping.sourcePath,
									content: excerpt,
									lineNumber: 1,
									lineEnd: excerpt.split("\n").length,
								});
								const header = `[${evidenceId !== undefined ? `${evidenceId} | ` : ""}Visual/OCR extraction of ${mapping.sourcePath}]`;
								return {
									...imageResult,
									content: [...imageResult.content, { type: "text" as const, text: `${header}\n${excerpt}` }],
								};
							}
						} catch {}
						return imageResult;
					}
				}
				return baseRead.execute(toolCallId, params, signal, onUpdate, ctx);
			},
		};

		pi.registerTool(mirrorGrepTool);
		pi.registerTool(mirrorReadTool);
	};
}

export function displaySourceName(sourcePath: string): string {
	return basename(sourcePath);
}
