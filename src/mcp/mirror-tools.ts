import { type Dirent, existsSync, readdirSync, readFileSync, realpathSync, type Stats, statSync } from "node:fs";
import { basename, isAbsolute, join, relative, resolve } from "node:path";
import {
	createParsedMirrorMapper,
	type MirrorFileMapping,
	runMirrorGrep,
	shouldPreferMirrorForRead,
} from "../agent/parsed-mirror-tools.ts";
import type { AutoRAGLite } from "../core.ts";
import { isPathInside } from "../filesystem/cloud-placeholder.ts";
import { MINSYNC_VISUAL_SUFFIX, minSyncWorkspaceRoot } from "../minsync/paths.ts";
import { buildRetrievalScopeBindings, resolveRetrievalScope } from "../retrieval/scope.ts";
import type { RetrievalResult } from "../retrieval/types.ts";

export const DEFAULT_MCP_SEARCH_TOP_K = 8;
export const DEFAULT_MCP_SNIPPET_CHARS = 300;
export const DEFAULT_MCP_GREP_LIMIT = 40;
export const DEFAULT_MCP_GREP_MAX_PER_FILE = 10;
export const DEFAULT_MCP_READ_LIMIT = 150;
export const MAX_MCP_READ_LIMIT = 600;
export const MAX_MCP_READ_BYTES = 32_768;

/** Internal MinSync plumbing keys omitted from MCP search results to cut response token waste. */
const INTERNAL_SEARCH_METADATA_KEYS = new Set([
	"minsyncChunkId",
	"minsyncPath",
	"virtualPath",
	"retrievalMethods",
	"sourceChunkCount",
	"sourceMtimeMs",
]);

export function sanitizeSearchMetadata(metadata: Record<string, unknown> | undefined): Record<string, unknown> {
	if (metadata === undefined) return {};
	const out: Record<string, unknown> = {};
	for (const [key, value] of Object.entries(metadata)) {
		if (!INTERNAL_SEARCH_METADATA_KEYS.has(key) && value !== undefined) {
			out[key] = value;
		}
	}
	return out;
}

export interface CandidateFileSummary {
	readonly source: string;
	readonly score: number;
	readonly hits: number;
	readonly pages?: readonly number[];
	readonly lines?: readonly number[];
	readonly sections?: readonly string[];
}

export interface SnippetResult {
	readonly text: string;
	readonly truncated: boolean;
}

export function truncateSnippet(text: string, maxChars: number): SnippetResult {
	if (text.length <= maxChars) return { text, truncated: false };
	const clipped = text.slice(0, Math.max(1, maxChars - 1)).trimEnd();
	return { text: `${clipped}…`, truncated: true };
}

function extractPages(metadata: Record<string, unknown>): number[] {
	const pages: number[] = [];
	const pushPage = (value: unknown): void => {
		if (typeof value === "number" && Number.isInteger(value) && value > 0) pages.push(value);
	};
	pushPage(metadata.page);
	const start = metadata.pageStart;
	const end = metadata.pageEnd;
	if (typeof start === "number" && Number.isInteger(start) && start > 0) {
		pushPage(start);
		if (typeof end === "number" && Number.isInteger(end) && end > start && end - start <= 5) {
			for (let p = start + 1; p <= end; p++) pages.push(p);
		} else if (typeof end === "number" && Number.isInteger(end) && end > start) {
			pushPage(end);
		}
	}
	return pages;
}

function extractStartLine(metadata: Record<string, unknown>): number | undefined {
	const value = metadata.lineNumber ?? metadata.lineStart;
	return typeof value === "number" && Number.isInteger(value) && value > 0 ? value : undefined;
}

/**
 * Aggregate ranked retrieval chunks into a compact, deduplicated file-level candidate list
 * (with hit pages, starting `L#` lines for direct `autorag.read` jumps, and sections).
 */
export function buildCandidateFiles(results: readonly RetrievalResult[]): CandidateFileSummary[] {
	interface Acc {
		source: string;
		score: number;
		hits: number;
		pages: Set<number>;
		lines: Set<number>;
		sections: Set<string>;
	}
	const bySource = new Map<string, Acc>();
	for (const result of results) {
		const meta = result.metadata ?? {};
		const pages = extractPages(meta);
		const line = extractStartLine(meta);
		const section = typeof meta.section === "string" && meta.section.trim() !== "" ? meta.section.trim() : undefined;
		const existing = bySource.get(result.source);
		if (existing === undefined) {
			const pageSet = new Set<number>(pages);
			const lineSet = new Set<number>();
			if (line !== undefined) lineSet.add(line);
			const sectionSet = new Set<string>();
			if (section !== undefined) sectionSet.add(section);
			bySource.set(result.source, {
				source: result.source,
				score: result.score,
				hits: 1,
				pages: pageSet,
				lines: lineSet,
				sections: sectionSet,
			});
		} else {
			existing.hits += 1;
			if (result.score > existing.score) existing.score = result.score;
			for (const p of pages) existing.pages.add(p);
			if (line !== undefined && existing.lines.size < 6) existing.lines.add(line);
			if (section !== undefined && existing.sections.size < 4) existing.sections.add(section);
		}
	}

	return [...bySource.values()]
		.sort((a, b) => b.score - a.score || b.hits - a.hits)
		.map((acc) => {
			const sortedPages = [...acc.pages].sort((a, b) => a - b);
			const sortedLines = [...acc.lines].sort((a, b) => a - b);
			const sections = [...acc.sections];
			return {
				source: acc.source,
				score: acc.score,
				hits: acc.hits,
				...(sortedPages.length > 0 ? { pages: sortedPages } : {}),
				...(sortedLines.length > 0 ? { lines: sortedLines } : {}),
				...(sections.length > 0 ? { sections } : {}),
			};
		});
}

function safeRealpath(target: string): string {
	try {
		return realpathSync(target);
	} catch {
		return resolve(target);
	}
}

function isExcludedPath(candidate: string, excludePaths: readonly string[]): boolean {
	if (excludePaths.length === 0) return false;
	const resolvedCandidate = resolve(candidate);
	const realCandidate = safeRealpath(resolvedCandidate);
	for (const excl of excludePaths) {
		const resolvedExcl = resolve(excl);
		const realExcl = safeRealpath(resolvedExcl);
		if (isPathInside(resolvedCandidate, resolvedExcl) || isPathInside(realCandidate, realExcl)) {
			return true;
		}
	}
	return false;
}

function isInsideAnyRoot(candidate: string, searchPaths: readonly string[]): boolean {
	const resolvedCandidate = resolve(candidate);
	const realCandidate = safeRealpath(resolvedCandidate);
	for (const root of searchPaths) {
		const resolvedRoot = resolve(root);
		const realRoot = safeRealpath(resolvedRoot);
		// Both lexical and realpath must stay inside a configured root (blocks symlink escapes).
		if (isPathInside(resolvedCandidate, resolvedRoot) && isPathInside(realCandidate, realRoot)) {
			return true;
		}
		// Allow symlinked root paths (e.g. /Volumes/SSD1/... -> /Volumes/SSD2/...) when target realpath is inside root realpath.
		if (isPathInside(realCandidate, realRoot) && !existsSync(resolvedCandidate)) {
			return true;
		}
	}
	// If the search root itself is a symlink, lexical candidate may use realRoot while root uses symlink (or vice versa).
	for (const root of searchPaths) {
		const realRoot = safeRealpath(root);
		if (isPathInside(realCandidate, realRoot)) {
			return true;
		}
	}
	return false;
}

function isLexicallyContained(candidate: string, root: string): boolean {
	const rel = relative(resolve(root), resolve(candidate));
	return rel === "" || (!rel.startsWith("..") && !isAbsolute(rel));
}

/**
 * Find a unique original source path whose basename matches `fileName` inside the staged mirror tree.
 * Returns undefined when zero or multiple files share that basename.
 */
function findUniqueBasenameInMirrors(
	workspacePath: string,
	searchPaths: readonly string[],
	fileName: string,
): string | undefined {
	const filesRoot = join(minSyncWorkspaceRoot(resolve(workspacePath)), "files");
	if (!existsSync(filesRoot)) return undefined;
	const mapper = createParsedMirrorMapper({ workspaceRoot: workspacePath, searchPaths });
	const targetMd = `${fileName.toLowerCase()}.md`;
	const matches = new Set<string>();
	const stack = [filesRoot];
	let visited = 0;
	const MAX_WALK_NODES = 25_000;
	while (stack.length > 0 && visited < MAX_WALK_NODES) {
		const dir = stack.pop()!;
		let entries: Dirent[];
		try {
			entries = readdirSync(dir, { withFileTypes: true });
		} catch {
			continue;
		}
		for (const entry of entries) {
			visited++;
			const full = join(dir, entry.name);
			if (entry.isDirectory()) {
				stack.push(full);
			} else if (
				entry.isFile() &&
				!entry.name.endsWith(MINSYNC_VISUAL_SUFFIX) &&
				entry.name.toLowerCase() === targetMd
			) {
				const mapped = mapper.toSourcePath(full);
				if (mapped !== undefined) matches.add(mapped.sourcePath);
				if (matches.size > 1) return undefined;
			}
		}
	}
	return matches.size === 1 ? [...matches][0] : undefined;
}

export type ResolvedConfiguredPath =
	| { readonly ok: true; readonly path: string }
	| { readonly ok: false; readonly errorCode: "path-out-of-scope" | "file-not-found"; readonly message: string };

/**
 * Resolve an MCP caller-supplied path (absolute, search-root-relative, or unique bare filename)
 * strictly within `searchPaths` and outside `excludePaths`.
 */
export function resolveConfiguredSourcePath(
	requestedPath: string,
	workspacePath: string,
	searchPaths: readonly string[],
	excludePaths: readonly string[] = [],
): ResolvedConfiguredPath {
	const trimmed = requestedPath.trim();
	if (trimmed.length === 0) {
		return { ok: false, errorCode: "path-out-of-scope", message: "Path must not be empty." };
	}

	if (isAbsolute(trimmed)) {
		const resolved = resolve(trimmed);
		if (!isInsideAnyRoot(resolved, searchPaths) || isExcludedPath(resolved, excludePaths)) {
			return {
				ok: false,
				errorCode: "path-out-of-scope",
				message: `Path "${trimmed}" is outside the configured AutoRAG search roots.`,
			};
		}
		return { ok: true, path: resolved };
	}

	// Relative path: reject any root-escaping traversal immediately.
	const existingMatches: string[] = [];
	const mapper = createParsedMirrorMapper({ workspaceRoot: workspacePath, searchPaths });
	for (const root of searchPaths) {
		const candidate = resolve(root, trimmed);
		if (!isLexicallyContained(candidate, root)) continue;
		if (existsSync(candidate)) {
			if (!isInsideAnyRoot(candidate, searchPaths) || isExcludedPath(candidate, excludePaths)) {
				return {
					ok: false,
					errorCode: "path-out-of-scope",
					message: `Path "${trimmed}" escapes the configured AutoRAG search roots.`,
				};
			}
			existingMatches.push(candidate);
			continue;
		}
		// Support cloud-placeholder / mirror-only files that exist in the staged mirror.
		if (mapper.toMirrorFile(candidate) !== undefined || mapper.toMirrorTarget(candidate) !== undefined) {
			if (!isExcludedPath(candidate, excludePaths)) existingMatches.push(candidate);
		}
	}

	if (existingMatches.length > 0) {
		return { ok: true, path: existingMatches[0]! };
	}

	// Explicit traversal attempt (e.g. "../secret") must always fail as out-of-scope, not file-not-found.
	const normalizedSegments = trimmed.replace(/\\/g, "/").split("/");
	if (normalizedSegments.includes("..")) {
		return {
			ok: false,
			errorCode: "path-out-of-scope",
			message: `Path "${trimmed}" escapes the configured AutoRAG search roots.`,
		};
	}

	// Bare filename fallback (no slash): match uniquely across staged mirrors.
	if (!trimmed.includes("/") && !trimmed.includes("\\")) {
		const unique = findUniqueBasenameInMirrors(workspacePath, searchPaths, trimmed);
		if (unique !== undefined && isInsideAnyRoot(unique, searchPaths) && !isExcludedPath(unique, excludePaths)) {
			return { ok: true, path: unique };
		}
	}

	// Single-root unresolved relative path stays bounded inside that root so callers get a crisp not-found error.
	if (searchPaths.length === 1) {
		const candidate = resolve(searchPaths[0]!, trimmed);
		if (isLexicallyContained(candidate, searchPaths[0]!)) {
			return { ok: true, path: candidate };
		}
	}

	return {
		ok: false,
		errorCode: "file-not-found",
		message: `Could not locate "${trimmed}" under configured AutoRAG search roots.`,
	};
}

/**
 * Normalize a caller's `scope` for `autorag.search` into the virtual path form expected by
 * `MinSyncRetrievalMethod` (`matchesVirtualPathScope`):
 * - Virtual datasource/local scopes starting with `/` that do not map to a physical search root
 *   pass through verbatim (e.g. `"/kakao/default"`).
 * - Physical absolute paths, search-root-relative subpaths (`"financebench/3M_2022_10K.pdf"`),
 *   and unique bare filenames (`"3M_2022_10K.pdf"`) map to their virtual path
 *   (`"/docs/financebench/3M_2022_10K.pdf"`).
 */
export function resolveSearchScope(
	scope: string | undefined,
	workspacePath: string,
	searchPaths: readonly string[],
	excludePaths: readonly string[] = [],
	passthroughVirtualPrefixes: readonly string[] = [],
): string | undefined {
	if (scope === undefined) return undefined;
	const trimmed = scope.trim();
	if (trimmed.length === 0) return undefined;
	if (searchPaths.length === 0) return trimmed;

	const bindings = buildRetrievalScopeBindings(workspacePath, searchPaths);
	const mapPhysicalToVirtual = (candidate: string): string | undefined => {
		try {
			return resolveRetrievalScope(candidate, bindings, process.platform, passthroughVirtualPrefixes);
		} catch {
			return undefined;
		}
	};

	if (isAbsolute(trimmed)) {
		if (
			bindings.some((b) => trimmed === b.virtualPrefix || trimmed.startsWith(`${b.virtualPrefix}/`)) ||
			passthroughVirtualPrefixes.some((p) => trimmed === p || trimmed.startsWith(`${p}/`))
		) {
			return trimmed;
		}
		if (isInsideAnyRoot(trimmed, searchPaths)) {
			return mapPhysicalToVirtual(trimmed) ?? trimmed;
		}
		return trimmed;
	}

	if (trimmed.includes("*")) return trimmed;

	const resolved = resolveConfiguredSourcePath(trimmed, workspacePath, searchPaths, excludePaths);
	if (resolved.ok) {
		const mapper = createParsedMirrorMapper({ workspaceRoot: workspacePath, searchPaths });
		if (
			existsSync(resolved.path) ||
			mapper.toMirrorFile(resolved.path) !== undefined ||
			mapper.toMirrorTarget(resolved.path) !== undefined
		) {
			return mapPhysicalToVirtual(resolved.path) ?? resolved.path;
		}
	}
	return trimmed;
}

export interface McpGrepParams {
	readonly pattern: string;
	readonly path?: string;
	readonly glob?: string;
	readonly ignoreCase?: boolean;
	readonly literal?: boolean;
	readonly context?: number;
	readonly limit?: number;
	readonly maxMatchesPerFile?: number;
	readonly filesOnly?: boolean;
}

export type McpGrepResponse =
	| {
			readonly ok: true;
			readonly pattern: string;
			readonly stale: boolean;
			readonly matchCount: number;
			readonly matchedSources: readonly string[];
			readonly truncated: boolean;
			readonly output: string;
			readonly diagnostics: readonly unknown[];
	  }
	| {
			readonly ok: false;
			readonly errorCode: string;
			readonly message: string;
			readonly extra?: Record<string, unknown>;
	  };

export async function executeMcpGrep(
	lite: AutoRAGLite,
	params: McpGrepParams,
	stale: boolean,
	diagnostics: readonly unknown[],
	signal?: AbortSignal,
): Promise<McpGrepResponse> {
	const searchPaths = lite.config.searchPaths;
	const excludePaths = lite.config.excludePaths ?? [];
	const mapper = createParsedMirrorMapper({
		workspaceRoot: lite.config.workspacePath,
		searchPaths,
	});

	let resolvedPath: string | undefined;
	if (params.path !== undefined) {
		const check = resolveConfiguredSourcePath(params.path, lite.config.workspacePath, searchPaths, excludePaths);
		if (!check.ok) {
			return { ok: false, errorCode: check.errorCode, message: check.message };
		}
		resolvedPath = check.path;
	}

	const target = mapper.toMirrorTarget(resolvedPath);
	if (target === undefined) {
		const displayPath = resolvedPath ?? lite.config.workspacePath;
		return {
			ok: false,
			errorCode: "mirror-not-found",
			message:
				`No parsed markdown mirror exists for "${displayPath}" (it may be an image, oversized binary, or not yet indexed). ` +
				"Use native Read/Grep/Bash on the original file or run autorag.refresh.",
			extra: { path: displayPath },
		};
	}

	const filesOnly = params.filesOnly === true;
	const result = await runMirrorGrep({
		mapper,
		target,
		pattern: params.pattern,
		...(params.glob !== undefined ? { glob: params.glob } : {}),
		...(params.ignoreCase !== undefined ? { ignoreCase: params.ignoreCase } : {}),
		...(params.literal !== undefined ? { literal: params.literal } : {}),
		...(filesOnly ? {} : params.context !== undefined ? { context: params.context } : {}),
		limit: params.limit ?? (filesOnly ? 200 : DEFAULT_MCP_GREP_LIMIT),
		maxMatchesPerFile: filesOnly ? 1 : (params.maxMatchesPerFile ?? DEFAULT_MCP_GREP_MAX_PER_FILE),
		...(signal !== undefined ? { signal } : {}),
	});

	const filteredSources =
		excludePaths.length === 0
			? [...result.matchedSources]
			: result.matchedSources.filter((src) => !isExcludedPath(src, excludePaths));

	const truncated = Boolean(
		result.details.truncation?.truncated ||
			result.details.matchLimitReached !== undefined ||
			(!filesOnly && result.details.perFileCapped),
	);

	// Strip the repeated parsed-mirror usage footer (already stated once in MCP server instructions).
	const strippedOutput = result.output.replace(/\n\n\[Searched parsed markdown mirrors[^\]]*\]$/u, "").trimEnd();
	const output = filesOnly ? filteredSources.join("\n") : strippedOutput;

	return {
		ok: true,
		pattern: params.pattern,
		stale,
		matchCount: result.matchCount,
		matchedSources: filteredSources,
		truncated,
		output,
		diagnostics,
	};
}

function isLikelyBinaryFile(filePath: string): boolean {
	let buf: Buffer;
	try {
		const raw = readFileSync(filePath);
		buf = raw.subarray(0, Math.min(raw.length, 8192));
	} catch {
		return true;
	}
	for (let i = 0; i < buf.length; i++) {
		if (buf[i] === 0) return true;
	}
	return false;
}

export interface McpReadParams {
	readonly path: string;
	readonly offset?: number;
	readonly limit?: number;
	readonly visual?: boolean;
}

export type McpReadResponse =
	| {
			readonly ok: true;
			readonly source: string;
			readonly mirrorKind: "text" | "visual" | "plain";
			readonly lineStart: number;
			readonly lineEnd: number;
			readonly totalLines: number;
			readonly hasMore: boolean;
			readonly nextOffset?: number;
			readonly truncated: boolean;
			readonly pageStart?: number;
			readonly pageEnd?: number;
			readonly section?: string;
			readonly stale: boolean;
			readonly hasVisualMirror: boolean;
			readonly content: string;
	  }
	| {
			readonly ok: false;
			readonly errorCode: string;
			readonly message: string;
			readonly extra?: Record<string, unknown>;
	  };

function sliceNumberedLines(
	allLines: readonly string[],
	offset: number,
	limit: number,
): {
	readonly lineStart: number;
	readonly lineEnd: number;
	readonly hasMore: boolean;
	readonly nextOffset?: number;
	readonly truncated: boolean;
	readonly content: string;
} {
	const totalLines = allLines.length;
	const startIdx = Math.min(Math.max(0, offset - 1), totalLines);
	const maxEndIdx = Math.min(totalLines, startIdx + limit);
	const out: string[] = [];
	let bytes = 0;
	let truncated = false;
	let actualEndIdx = startIdx;

	for (let i = startIdx; i < maxEndIdx; i++) {
		const lineText = `L${i + 1}| ${allLines[i] ?? ""}`;
		const lineBytes = Buffer.byteLength(lineText, "utf8") + (out.length > 0 ? 1 : 0);
		if (out.length > 0 && bytes + lineBytes > MAX_MCP_READ_BYTES) {
			truncated = true;
			break;
		}
		if (out.length === 0 && lineBytes > MAX_MCP_READ_BYTES) {
			// Single line exceeds byte budget: clip it cleanly so we still return useful content.
			const clipped = `${lineText.slice(0, Math.floor(MAX_MCP_READ_BYTES / 2))}… [line truncated]`;
			out.push(clipped);
			actualEndIdx = i + 1;
			truncated = true;
			break;
		}
		out.push(lineText);
		bytes += lineBytes;
		actualEndIdx = i + 1;
	}

	const lineStart = totalLines === 0 ? 0 : startIdx + 1;
	const lineEnd = actualEndIdx;
	const hasMore = actualEndIdx < totalLines;
	return {
		lineStart,
		lineEnd,
		hasMore,
		...(hasMore ? { nextOffset: actualEndIdx + 1 } : {}),
		truncated,
		content: out.join("\n"),
	};
}

export function executeMcpRead(lite: AutoRAGLite, params: McpReadParams): McpReadResponse {
	const searchPaths = lite.config.searchPaths;
	const excludePaths = lite.config.excludePaths ?? [];
	const resolved = resolveConfiguredSourcePath(params.path, lite.config.workspacePath, searchPaths, excludePaths);
	if (!resolved.ok) {
		return { ok: false, errorCode: resolved.errorCode, message: resolved.message };
	}

	const mapper = createParsedMirrorMapper({
		workspaceRoot: lite.config.workspacePath,
		searchPaths,
	});
	const mapping: MirrorFileMapping | undefined = mapper.toMirrorFile(resolved.path);
	const offset = params.offset ?? 1;
	const limit = params.limit ?? DEFAULT_MCP_READ_LIMIT;

	if (params.visual === true) {
		if (mapping?.visualMirrorPath === undefined) {
			return {
				ok: false,
				errorCode: "visual-mirror-not-found",
				message: `No Stage-2 visual/OCR mirror exists for "${resolved.path}". Use native Read on the original file or read the text mirror without visual=true.`,
				extra: { path: resolved.path },
			};
		}
		const text = readFileSync(mapping.visualMirrorPath, "utf8");
		const allLines = text.length === 0 ? [] : text.split(/\r?\n/);
		const sliced = sliceNumberedLines(allLines, offset, limit);
		return {
			ok: true,
			source: mapping.sourcePath,
			mirrorKind: "visual",
			lineStart: sliced.lineStart,
			lineEnd: sliced.lineEnd,
			totalLines: allLines.length,
			hasMore: sliced.hasMore,
			...(sliced.nextOffset !== undefined ? { nextOffset: sliced.nextOffset } : {}),
			truncated: sliced.truncated,
			stale: mapping.stale,
			hasVisualMirror: true,
			content: sliced.content,
		};
	}

	// Prefer the parsed mirror when one exists (required for PDF/Office/HWP/EML, and safe for cloud placeholders).
	if (mapping !== undefined) {
		const text = readFileSync(mapping.mirrorPath, "utf8");
		const allLines = text.length === 0 ? [] : text.split(/\r?\n/);
		const sliced = sliceNumberedLines(allLines, offset, limit);
		const loc =
			sliced.lineStart > 0 ? mapper.locateLine(mapping.mirrorPath, sliced.lineStart, sliced.lineEnd) : undefined;
		return {
			ok: true,
			source: mapping.sourcePath,
			mirrorKind: "text",
			lineStart: sliced.lineStart,
			lineEnd: sliced.lineEnd,
			totalLines: allLines.length,
			hasMore: sliced.hasMore,
			...(sliced.nextOffset !== undefined ? { nextOffset: sliced.nextOffset } : {}),
			truncated: sliced.truncated,
			...(loc?.pageStart !== undefined ? { pageStart: loc.pageStart } : {}),
			...(loc?.pageEnd !== undefined ? { pageEnd: loc.pageEnd } : {}),
			...(loc?.section !== undefined ? { section: loc.section } : {}),
			stale: mapping.stale,
			hasVisualMirror: mapping.visualMirrorPath !== undefined,
			content: sliced.content,
		};
	}

	// No parsed mirror: fall back to direct plain-text read if the file exists inside searchPaths and is UTF-8 text.
	if (!existsSync(resolved.path)) {
		return {
			ok: false,
			errorCode: "file-not-found",
			message: `File not found: "${resolved.path}".`,
			extra: { path: resolved.path },
		};
	}
	let st: Stats;
	try {
		st = statSync(resolved.path);
	} catch {
		return {
			ok: false,
			errorCode: "file-not-found",
			message: `Cannot stat file: "${resolved.path}".`,
			extra: { path: resolved.path },
		};
	}
	if (!st.isFile()) {
		return {
			ok: false,
			errorCode: "not-a-file",
			message: `"${resolved.path}" is a directory, not a file. Use autorag.grep or autorag.search.files to inspect it.`,
			extra: { path: resolved.path },
		};
	}
	if (shouldPreferMirrorForRead(resolved.path) || isLikelyBinaryFile(resolved.path)) {
		return {
			ok: false,
			errorCode: "mirror-not-found",
			message:
				`No parsed markdown mirror exists for binary file "${basename(resolved.path)}" (${resolved.path}). ` +
				"Use native Read/Bash on the original file or run autorag.refresh.",
			extra: { path: resolved.path },
		};
	}

	const text = readFileSync(resolved.path, "utf8");
	const allLines = text.length === 0 ? [] : text.split(/\r?\n/);
	const sliced = sliceNumberedLines(allLines, offset, limit);
	return {
		ok: true,
		source: resolved.path,
		mirrorKind: "plain",
		lineStart: sliced.lineStart,
		lineEnd: sliced.lineEnd,
		totalLines: allLines.length,
		hasMore: sliced.hasMore,
		...(sliced.nextOffset !== undefined ? { nextOffset: sliced.nextOffset } : {}),
		truncated: sliced.truncated,
		stale: false,
		hasVisualMirror: false,
		content: sliced.content,
	};
}

export interface McpInstructionsFlags {
	readonly hasSearch: boolean;
	readonly hasSearchFiles: boolean;
	readonly hasGrep: boolean;
	readonly hasRead: boolean;
}

/**
 * Build concise MCP server instructions injected into the host agent's prompt so it uses
 * AutoRAG's fast parsed-mirror grep/read and lean candidate-file search efficiently.
 */
export function buildMcpInstructions(flags: McpInstructionsFlags): string | undefined {
	const bullets: string[] = [];
	if (flags.hasSearch) {
		const files = flags.hasSearchFiles ? " (or `autorag.search.files` by filename)" : "";
		bullets.push(
			`- Unknown file/wording → \`autorag.search\`${files}; pick target file(s) from \`candidateFiles\` (check \`lines\`/\`pages\`). Omit \`datasourceIds\` to search all.`,
		);
	} else if (flags.hasSearchFiles) {
		bullets.push("- Locate files by name → `autorag.search.files`.");
	}
	if (flags.hasGrep) {
		bullets.push(
			"- Exact term/number/clause → `autorag.grep` over pre-parsed markdown mirrors (`filesOnly: true` for broad scans; returns `L#` lines).",
		);
	}
	if (flags.hasRead) {
		const ref = flags.hasGrep ? " (`offset: L#`)" : "";
		bullets.push(`- Full table/section → \`autorag.read\`${ref}; verify numbers/signs before answering.`);
	}
	if (bullets.length === 0) return undefined;
	bullets.push(
		"- Colors, unindexed images, or missing mirrors → fall back to native Read/Glob/Bash on the original file.",
	);
	return `AutoRAG pre-parses local documents (PDF/Office/HWP/EML/text) into markdown mirrors and hybrid indexes:\n${bullets.join("\n")}`;
}
