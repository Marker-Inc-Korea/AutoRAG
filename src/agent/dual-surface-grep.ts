import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import {
	type Dirent,
	existsSync,
	readdirSync,
	readFileSync,
	realpathSync,
	rmSync,
	statSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { basename, extname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { createInterface } from "node:readline";
import {
	canonicalizeExclusionPath,
	createCanonicalDirectoryExclusionMatcher,
	createCanonicalPathExclusionMatcher,
	createPathExclusionMatcher,
	isGlobExclusion,
} from "../filesystem/path-exclusions.ts";

export interface RawGrepHit {
	readonly sourcePath: string;
	readonly lineNumber: number;
	readonly text: string;
	readonly isMatch: boolean;
}

export interface UnmirroredRawGrepResult {
	readonly rows: readonly RawGrepHit[];
	readonly matchCount: number;
	readonly matchLimitReached: boolean;
	readonly perFileCapped: boolean;
}

export interface UnmirroredRawGrepOptions {
	readonly sourceRoots: readonly string[];
	readonly mirroredPathsForRoot: (sourceRoot: string) => {
		readonly relativePosixPaths: readonly string[];
		readonly absolutePaths: ReadonlySet<string>;
	};
	readonly isUnderCloudRoot: (sourceRoot: string) => Promise<boolean>;
	readonly pattern: string;
	readonly glob?: string;
	readonly ignoreCase?: boolean;
	readonly literal?: boolean;
	readonly contextValue: number;
	readonly effectiveLimit: number;
	readonly maxPerFile: number;
	readonly excludePaths?: readonly string[];
	readonly rgPath?: string;
	readonly signal?: AbortSignal;
}

const SKIP_RAW_DIR_NAMES = new Set([
	".autorag",
	".git",
	".jikji",
	".cache",
	".venv",
	"__pycache__",
	"node_modules",
	"dist",
	"build",
	"target",
	".Trash",
	".Spotlight-V100",
	".DocumentRevisions-V100",
	".fseventsd",
]);

const SKIP_RAW_BINARY_EXTENSIONS = new Set([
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
	".ppt",
	".eml",
	".png",
	".jpg",
	".jpeg",
	".gif",
	".webp",
	".bmp",
	".heic",
	".tiff",
	".ico",
	".mp4",
	".m4v",
	".mov",
	".mkv",
	".webm",
	".avi",
	".mp3",
	".m4a",
	".wav",
	".flac",
	".ogg",
	".opus",
	".aac",
	".zip",
	".tar",
	".gz",
	".7z",
	".rar",
	".dmg",
	".exe",
	".dll",
	".so",
	".dylib",
	".wasm",
]);

const MAX_JS_RAW_FILE_BYTES = 2 * 1024 * 1024;

type RgTextField = { readonly text?: string; readonly bytes?: string } | undefined;

function decodeRgText(field: RgTextField): string {
	if (field === undefined) return "";
	if (typeof field.text === "string") return field.text;
	if (typeof field.bytes === "string") return Buffer.from(field.bytes, "base64").toString("utf8");
	return "";
}

function escapeGitignoreLine(relPosix: string): string {
	const escaped = relPosix
		.replaceAll("\\", "\\\\")
		.replaceAll("#", "\\#")
		.replaceAll("!", "\\!")
		.replaceAll("*", "\\*")
		.replaceAll("?", "\\?")
		.replaceAll("[", "\\[")
		.replaceAll("]", "\\]");
	return `/${escaped}`;
}

export function globTargetsOnlyBinaryDocuments(glob: string | undefined): boolean {
	if (glob === undefined) return false;
	const trimmed = glob.trim();
	if (trimmed.length === 0 || trimmed.startsWith("!")) return false;
	const braceMatch = /\.(\{[^}]+\})$/iu.exec(trimmed);
	if (braceMatch?.[1] !== undefined) {
		const alts = braceMatch[1]
			.slice(1, -1)
			.split(",")
			.map((alt) => `.${alt.trim().toLowerCase()}`);
		return alts.length > 0 && alts.every((ext) => SKIP_RAW_BINARY_EXTENSIONS.has(ext));
	}
	const extMatch = /(\.[a-z0-9]+)$/iu.exec(trimmed);
	if (extMatch?.[1] === undefined) return false;
	return SKIP_RAW_BINARY_EXTENSIONS.has(extMatch[1].toLowerCase());
}

function buildTempIgnoreFileContent(
	sourceRoot: string,
	mirroredRelPosix: readonly string[],
	excludePaths: readonly string[],
): string {
	const lines: string[] = [];
	for (const dir of SKIP_RAW_DIR_NAMES) {
		lines.push(`${dir}/`);
	}
	for (const ext of SKIP_RAW_BINARY_EXTENSIONS) {
		lines.push(`*${ext}`);
		lines.push(`*${ext.toUpperCase()}`);
	}
	for (const rel of mirroredRelPosix) {
		if (rel.length > 0) lines.push(escapeGitignoreLine(rel));
	}
	const resolvedRoot = resolve(sourceRoot);
	for (const entry of excludePaths) {
		if (isGlobExclusion(entry)) continue;
		const rel = relative(resolvedRoot, resolve(entry));
		if (rel === "" || rel.startsWith("..") || isAbsolute(rel)) continue;
		const relPosix = rel.split(sep).join("/");
		lines.push(escapeGitignoreLine(relPosix));
		lines.push(`${escapeGitignoreLine(relPosix)}/`);
	}
	return `${lines.join("\n")}\n`;
}

function compileRawGlob(glob: string): (relPosix: string, fileName: string) => boolean {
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
					.map((alt) => alt.replace(/[.*+?^${}()|[\]\\]/gu, "\\$&"));
				regexStr += `(?:${alts.join("|")})`;
				i = end;
			} else {
				regexStr += "\\{";
			}
		} else {
			regexStr += ch.replace(/[.*+?^${}()|[\]\\]/gu, "\\$&");
		}
	}
	regexStr += "$";
	const re = new RegExp(regexStr);
	return (relPosix: string, fileName: string) => {
		const matched = hasSlash ? re.test(relPosix) : re.test(fileName);
		return negated ? !matched : matched;
	};
}

function runJsRawRootGrep(options: {
	readonly sourceRoot: string;
	readonly mirroredAbsolutePaths: ReadonlySet<string>;
	readonly isExcludedDir: (dirPath: string) => boolean;
	readonly isExcludedFile: (filePath: string, isSymlink?: boolean) => boolean;
	readonly pattern: string;
	readonly glob?: string;
	readonly ignoreCase?: boolean;
	readonly literal?: boolean;
	readonly contextValue: number;
	readonly remainingLimit: number;
	readonly maxPerFile: number;
	readonly signal?: AbortSignal;
}): UnmirroredRawGrepResult {
	const escaped = options.literal ? options.pattern.replace(/[.*+?^${}()|[\]\\]/gu, "\\$&") : options.pattern;
	const matcher = new RegExp(escaped, options.ignoreCase ? "i" : "");
	const globMatcher =
		options.glob !== undefined && options.glob.trim() !== "" ? compileRawGlob(options.glob.trim()) : undefined;

	const files: string[] = [];
	const walk = (dir: string): void => {
		if (options.signal?.aborted) throw new Error("Operation aborted");
		if (options.isExcludedDir(dir)) return;
		let entries: Dirent[];
		try {
			entries = readdirSync(dir, { withFileTypes: true });
		} catch {
			return;
		}
		entries.sort((a, b) => a.name.localeCompare(b.name));
		for (const entry of entries) {
			if (entry.isDirectory()) {
				if (SKIP_RAW_DIR_NAMES.has(entry.name)) continue;
				const childDir = join(dir, entry.name);
				if (options.isExcludedDir(childDir)) continue;
				walk(childDir);
				continue;
			}
			if (!entry.isFile() && !entry.isSymbolicLink()) continue;
			const full = resolve(dir, entry.name);
			if (options.isExcludedFile(full, entry.isSymbolicLink())) continue;
			if (entry.isSymbolicLink()) {
				try {
					if (!statSync(full).isFile()) continue;
				} catch {
					continue;
				}
			}
			if (options.mirroredAbsolutePaths.has(full)) continue;
			if (SKIP_RAW_BINARY_EXTENSIONS.has(extname(entry.name).toLowerCase())) continue;
			if (globMatcher !== undefined) {
				const relPosix = relative(options.sourceRoot, full).split(sep).join("/");
				if (!globMatcher(relPosix, basename(full))) continue;
			}
			files.push(full);
		}
	};
	walk(options.sourceRoot);

	const rows: RawGrepHit[] = [];
	let matchCount = 0;
	let matchLimitReached = false;
	let perFileCapped = false;

	for (const filePath of files) {
		if (options.signal?.aborted) throw new Error("Operation aborted");
		let size: number;
		try {
			size = statSync(filePath).size;
		} catch {
			continue;
		}
		if (size > MAX_JS_RAW_FILE_BYTES) continue;
		let text: string;
		try {
			text = readFileSync(filePath, "utf8");
		} catch {
			continue;
		}
		if (text.includes("\u0000")) continue;
		const lines = text.split(/\r?\n/u);
		const matchedIndices: number[] = [];
		for (let idx = 0; idx < lines.length; idx += 1) {
			if (!matcher.test(lines[idx] ?? "")) continue;
			if (matchedIndices.length >= options.maxPerFile) {
				perFileCapped = true;
				break;
			}
			if (matchCount + matchedIndices.length >= options.remainingLimit) {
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
				sourcePath: filePath,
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

async function runRgRawRootGrep(options: {
	readonly rgPath: string;
	readonly sourceRoot: string;
	readonly mirroredRelPosix: readonly string[];
	readonly mirroredAbsolutePaths: ReadonlySet<string>;
	readonly excludePaths: readonly string[];
	readonly isExcludedFile: (filePath: string) => boolean;
	readonly pattern: string;
	readonly glob?: string;
	readonly ignoreCase?: boolean;
	readonly literal?: boolean;
	readonly contextValue: number;
	readonly remainingLimit: number;
	readonly maxPerFile: number;
	readonly signal?: AbortSignal;
}): Promise<UnmirroredRawGrepResult> {
	const ignoreFilePath = join(tmpdir(), `autorag-grep-skip-${process.pid}-${randomUUID()}.ignore`);
	writeFileSync(
		ignoreFilePath,
		buildTempIgnoreFileContent(options.sourceRoot, options.mirroredRelPosix, options.excludePaths),
		"utf8",
	);
	try {
		return await new Promise<UnmirroredRawGrepResult>((resolvePromise, rejectPromise) => {
			const args: string[] = [
				"--no-config",
				"--json",
				"--line-number",
				"--color=never",
				"--no-ignore-vcs",
				"--no-ignore-dot",
				"--no-ignore-parent",
				"--no-ignore-global",
				"--hidden",
				"--ignore-file",
				ignoreFilePath,
				"--max-count",
				String(options.maxPerFile),
			];
			if (options.ignoreCase) args.push("--ignore-case");
			if (options.literal) args.push("--fixed-strings");
			if (options.glob !== undefined && options.glob.trim() !== "") {
				args.push("--glob", options.glob.trim());
			}
			if (options.contextValue > 0) args.push("--context", String(options.contextValue));
			args.push("--", options.pattern, ".");

			const child = spawn(options.rgPath, args, {
				cwd: options.sourceRoot,
				stdio: ["ignore", "pipe", "pipe"],
				windowsHide: true,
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
			const rows: RawGrepHit[] = [];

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
				const sourcePath = isAbsolute(rawPath) ? resolve(rawPath) : resolve(options.sourceRoot, rawPath);
				if (options.mirroredAbsolutePaths.has(sourcePath)) return;
				if (options.isExcludedFile(sourcePath)) return;
				const lineText = decodeRgText(event.data?.lines).replace(/\r?\n?$/u, "");

				if (!limitHit) {
					lastFile = sourcePath;
					rows.push({ sourcePath, lineNumber, text: lineText, isMatch });
					if (!isMatch) return;
					matchCount += 1;
					const fileCount = (perFileCount.get(sourcePath) ?? 0) + 1;
					perFileCount.set(sourcePath, fileCount);
					if (fileCount >= options.maxPerFile) perFileCapped = true;
					if (matchCount >= options.remainingLimit) {
						limitHit = true;
						trailingContextEnd = lineNumber + options.contextValue;
					}
					return;
				}

				const inWindow = sourcePath === lastFile && lineNumber <= trailingContextEnd;
				if (inWindow) {
					rows.push({ sourcePath, lineNumber, text: lineText, isMatch: false });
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
	} finally {
		rmSync(ignoreFilePath, { force: true });
	}
}

export async function runUnmirroredRawGrep(options: UnmirroredRawGrepOptions): Promise<UnmirroredRawGrepResult> {
	if (options.effectiveLimit <= 0 || globTargetsOnlyBinaryDocuments(options.glob)) {
		return { rows: [], matchCount: 0, matchLimitReached: false, perFileCapped: false };
	}
	const allRows: RawGrepHit[] = [];
	let totalMatches = 0;
	let anyLimitReached = false;
	let anyPerFileCapped = false;

	const excludePaths = options.excludePaths ?? [];
	const dirMatch = createCanonicalDirectoryExclusionMatcher(excludePaths);
	const fileMatch = createCanonicalPathExclusionMatcher(excludePaths);
	const fastFileMatch =
		excludePaths.length > 0
			? createPathExclusionMatcher([...new Set(excludePaths.flatMap(canonicalizeExclusionPath))])
			: () => false;
	const dirCache = new Map<string, boolean>();
	const isExcludedDir = (dirPath: string): boolean => {
		const hit = dirCache.get(dirPath);
		if (hit !== undefined) return hit;
		const excluded = dirMatch(dirPath);
		dirCache.set(dirPath, excluded);
		return excluded;
	};
	const rootRealCache = new Map<string, string>();
	const isExcludedFile = (filePath: string, isSymlink = true): boolean => {
		if (excludePaths.length === 0) return false;
		const resolved = resolve(filePath);
		if (fastFileMatch(resolved)) return true;
		for (const [root, realRoot] of rootRealCache) {
			const rel = relative(root, resolved);
			if (rel !== "" && !rel.startsWith("..") && !isAbsolute(rel)) {
				if (fastFileMatch(join(realRoot, rel))) return true;
				if (!isSymlink) return false;
			}
		}
		return fileMatch(resolved);
	};

	for (const sourceRoot of options.sourceRoots) {
		if (options.signal?.aborted) throw new Error("Operation aborted");
		if (!existsSync(sourceRoot)) continue;
		const resolvedSourceRoot = resolve(sourceRoot);
		try {
			rootRealCache.set(resolvedSourceRoot, realpathSync(resolvedSourceRoot));
		} catch {}
		if (isExcludedDir(sourceRoot)) continue;
		if (await options.isUnderCloudRoot(sourceRoot)) continue;
		const remainingLimit = options.effectiveLimit - totalMatches;
		if (remainingLimit <= 0) {
			anyLimitReached = true;
			break;
		}
		const { relativePosixPaths, absolutePaths } = options.mirroredPathsForRoot(sourceRoot);
		const partial =
			options.rgPath === undefined
				? runJsRawRootGrep({
						sourceRoot,
						mirroredAbsolutePaths: absolutePaths,
						isExcludedDir,
						isExcludedFile,
						pattern: options.pattern,
						glob: options.glob,
						ignoreCase: options.ignoreCase,
						literal: options.literal,
						contextValue: options.contextValue,
						remainingLimit,
						maxPerFile: options.maxPerFile,
						signal: options.signal,
					})
				: await runRgRawRootGrep({
						rgPath: options.rgPath,
						sourceRoot,
						mirroredRelPosix: relativePosixPaths,
						mirroredAbsolutePaths: absolutePaths,
						excludePaths,
						isExcludedFile,
						pattern: options.pattern,
						glob: options.glob,
						ignoreCase: options.ignoreCase,
						literal: options.literal,
						contextValue: options.contextValue,
						remainingLimit,
						maxPerFile: options.maxPerFile,
						signal: options.signal,
					});
		allRows.push(...partial.rows);
		totalMatches += partial.matchCount;
		if (partial.matchLimitReached) anyLimitReached = true;
		if (partial.perFileCapped) anyPerFileCapped = true;
		if (anyLimitReached) break;
	}

	return {
		rows: allRows,
		matchCount: totalMatches,
		matchLimitReached: anyLimitReached,
		perFileCapped: anyPerFileCapped,
	};
}
