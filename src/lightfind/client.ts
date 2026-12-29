import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { cpus, homedir, constants as osConstants, setPriority, totalmem } from "node:os";
import { basename, dirname, join, posix, resolve, sep, win32 } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { createPathExclusionMatcher } from "../filesystem/path-exclusions.ts";
import { SharedExclusiveQueue } from "../filesystem/shared-exclusive-queue.ts";
import {
	DEFAULT_LIGHTFIND_IDF_MAX_DF_RATIO,
	DEFAULT_LIGHTFIND_PREFETCH_TOP_K,
	fusePerTermLightFindHits,
	type LightFindIdfHit,
	type PerTermLightFindResult,
} from "./idf.ts";
import { normalizeExtensions, osNativeFileSearch } from "./os-search.ts";
import { walkFileSearch } from "./walk.ts";

export interface LightFindEntry {
	readonly path: string;
	readonly name: string;
	readonly type: "file" | "folder";
	readonly size: number | undefined;
	readonly dateModified: string | undefined;
}

export type LightFindSort =
	| "name-ascending"
	| "name-descending"
	| "path-ascending"
	| "path-descending"
	| "size-ascending"
	| "size-descending"
	| "date-modified-ascending"
	| "date-modified-descending";

export interface LightFindSearchRequest {
	readonly query: string;
	readonly extensions?: readonly string[];
	readonly regex?: boolean;
	readonly matchCase?: boolean;
	readonly matchPath?: boolean;
	readonly kind?: "files" | "folders";
	readonly path?: string;
	readonly sort?: LightFindSort;
	readonly offset?: number;
	readonly maxResults?: number;
}

export type LightFindFailureReason = "unsupported-platform" | "binary-missing" | "index-failed" | "search-failed";

export interface LightFindFailure {
	readonly ok: false;
	readonly reason: LightFindFailureReason;
	readonly message: string;
}

export type LightFindBackend = "lightfind" | "spotlight" | "windows-search" | "walk";

export type LightFindSearchResult =
	| {
			readonly ok: true;
			readonly backend: LightFindBackend;
			readonly results: readonly LightFindEntry[];
			readonly total?: number;
			readonly truncated?: boolean;
			readonly note?: string;
	  }
	| LightFindFailure;

export interface LightFindIdfRequest {
	readonly terms: readonly string[];
	readonly kind?: "files" | "folders";
	readonly matchPath?: boolean;
	readonly path?: string;
	readonly maxResults?: number;
	readonly maxDfRatio?: number;
}

export type LightFindIdfBackend = "lightfind-idf" | "lightfind-fallback";

export type LightFindIdfResult =
	| {
			readonly ok: true;
			readonly backend: LightFindIdfBackend;
			readonly results: readonly LightFindIdfHit[];
			readonly total?: number;
			readonly corpusFiles?: number;
			readonly termDf?: Readonly<Record<string, number>>;
	  }
	| LightFindFailure;

export type LightFindIndexResult =
	| {
			readonly ok: true;
			readonly indexedFolders: readonly string[];
			readonly indexedItems: number;
			readonly watchLive?: boolean;
	  }
	| LightFindFailure;

export interface LightFindRunResult {
	readonly code: number | null;
	readonly stdout: string;
	readonly stderr: string;
}

export type LightFindRunner = (
	command: string,
	args: readonly string[],
	timeoutMs: number | undefined,
) => Promise<LightFindRunResult>;
export type LightFindLauncher = (command: string, args: readonly string[]) => number | undefined;

export interface LightFindOptions {
	readonly enabled?: boolean;
	readonly binaryPath?: string;
	readonly timeoutMs?: number;
	readonly startupTimeoutMs?: number;
	readonly indexTimeoutMs?: number;
	readonly watch?: boolean;
}

export interface LightFindClientOptions extends LightFindOptions {
	readonly root: string;
	readonly folders: readonly string[];
	readonly excludeFolders?: readonly string[];
	readonly platform?: NodeJS.Platform;
	readonly run?: LightFindRunner;
	readonly launch?: LightFindLauncher;
	readonly isProcessAlive?: (pid: number) => boolean;
	readonly killProcess?: (pid: number) => void;
	readonly pollIntervalMs?: number;
	readonly walkMaxVisited?: number;
	readonly walkDeadlineMs?: number;
	readonly parentPid?: number | false;
}

const DEFAULT_TIMEOUT_MS = 30_000;
const DEFAULT_STARTUP_TIMEOUT_MS = 10_000;
const STOP_TIMEOUT_MS = 2_000;
const DEFAULT_POLL_INTERVAL_MS = 250;
const DEFAULT_MAX_RESULTS = 100;
const MAX_RESULTS_CAP = 1000;
const MAX_OUTPUT_BYTES = 8 * 1024 * 1024;
const MAX_INDEX_ARGV_BYTES = 256 * 1024;
const MIB = 1024 * 1024;

export function adaptiveLightFindConcurrency(
	logicalCores: number = cpus().length,
	totalMemoryBytes: number = totalmem(),
): number {
	const cores = Math.max(1, Math.floor(logicalCores));
	const memMb = Math.floor(totalMemoryBytes / MIB);
	if (cores <= 4 || memMb <= 10_240) {
		return Math.max(1, Math.min(cores, 2));
	}
	if (cores <= 8 || memMb <= 20_480) {
		return Math.max(2, Math.min(4, Math.floor(cores / 2)));
	}
	if (cores <= 14 || memMb <= 40_960) {
		return Math.max(4, Math.min(6, Math.floor(cores / 2)));
	}
	return Math.max(6, Math.min(12, Math.floor(cores / 2)));
}

export function adaptiveLightFindPriority(
	logicalCores: number = cpus().length,
	totalMemoryBytes: number = totalmem(),
): number {
	const cores = Math.max(1, Math.floor(logicalCores));
	const memMb = Math.floor(totalMemoryBytes / MIB);
	if (cores <= 8 || memMb <= 20_480) {
		return osConstants.priority.PRIORITY_LOW;
	}
	return osConstants.priority.PRIORITY_BELOW_NORMAL;
}

const SORT_KEYS: Record<LightFindSort, readonly [key: string, descending: boolean]> = {
	"name-ascending": ["name", false],
	"name-descending": ["name", true],
	"path-ascending": ["path", false],
	"path-descending": ["path", true],
	"size-ascending": ["size", false],
	"size-descending": ["size", true],
	"date-modified-ascending": ["mtime", false],
	"date-modified-descending": ["mtime", true],
};

export function lightfindSocketPath(dbPath: string, platform: NodeJS.Platform = process.platform): string {
	if (platform === "win32") return join(dirname(dbPath), "lightfind.sock");
	let canonical: string;
	try {
		canonical = realpathSync(dbPath);
	} catch {
		canonical = resolve(dbPath);
	}
	const hash = createHash("sha256").update(canonical).digest("hex").slice(0, 12);
	return `/tmp/autorag-lightfind-${process.getuid?.() ?? 0}-${hash}.sock`;
}

export function lightfindBinaryCandidates(
	binaryPath?: string,
	platform: NodeJS.Platform = process.platform,
	envBin: string | undefined = process.env.AUTORAG_LIGHTFIND_BIN,
	homeDir: string = homedir(),
): string[] {
	if (binaryPath !== undefined && binaryPath.trim().length > 0) return [binaryPath.trim()];
	const candidates = [
		envBin?.trim(),
		"lightfind",
		"/opt/homebrew/bin/lightfind",
		"/usr/local/bin/lightfind",
		"/usr/bin/lightfind",
		join(homeDir, ".cargo", "bin", platform === "win32" ? "lightfind.exe" : "lightfind"),
	].filter((item): item is string => typeof item === "string" && item.length > 0);
	return [...new Set(candidates)];
}

export function buildLightFindSearchArgs(
	dbPath: string,
	socketPath: string,
	request: LightFindSearchRequest,
): string[] {
	const args = ["search", "--db", dbPath, "--socket", socketPath, "--json"];
	if (request.regex) args.push("-r");
	if (request.matchCase) args.push("-c");
	if (request.matchPath) args.push("-p");
	if (request.kind === "files") args.push("-f");
	if (request.kind === "folders") args.push("-F");
	if (request.sort !== undefined) {
		const [key, descending] = SORT_KEYS[request.sort];
		args.push("--sort", key);
		if (descending) args.push("--desc");
	}
	if (request.path !== undefined) args.push("--scope", request.path);
	const limit =
		request.path !== undefined
			? MAX_RESULTS_CAP
			: Math.min((request.offset ?? 0) + (request.maxResults ?? DEFAULT_MAX_RESULTS), MAX_RESULTS_CAP);
	const extensions = normalizeExtensions(request.extensions);
	const trimmedQuery = request.query.trim();
	const effectiveQuery =
		extensions.length > 0 && !request.regex
			? trimmedQuery.length > 0
				? `${trimmedQuery} ext:${extensions.join(";")}`
				: `ext:${extensions.join(";")}`
			: request.query;
	args.push("--limit", String(limit), "--", effectiveQuery);
	return args;
}

export function buildLightFindIdfArgs(dbPath: string, socketPath: string, request: LightFindIdfRequest): string[] {
	const args = ["idf", "--db", dbPath, "--socket", socketPath, "--json"];
	if (request.matchPath) args.push("-p");
	if (request.kind === "files") args.push("-f");
	if (request.kind === "folders") args.push("-F");
	if (request.path !== undefined) args.push("--scope", request.path);
	if (request.maxDfRatio !== undefined) args.push("--max-df-ratio", String(request.maxDfRatio));
	const limit = Math.min(request.maxResults ?? DEFAULT_LIGHTFIND_PREFETCH_TOP_K, MAX_RESULTS_CAP);
	args.push("-n", String(limit));
	args.push("--", ...request.terms);
	return args;
}

export const DEFAULT_LIGHTFIND_EXCLUDE_NAMES: readonly string[] = [
	".git",
	"node_modules",
	".venv",
	"venv",
	"__pycache__",
	"target",
	".next",
	".nuxt",
	".turbo",
	".parcel-cache",
	".gradle",
	".m2",
	"Pods",
	"DerivedData",
	".pnpm-store",
	".npm",
	".yarn",
	".bun",
	".cargo",
	".rustup",
	".pytest_cache",
	".mypy_cache",
	".ruff_cache",
	".tox",
	".conda",
	".pyenv",
	".nvm",
	".rbenv",
	".cache",
	".autorag",
	".wombat",
	"Caches",
	"Cache",
	"GPUCache",
	"Code Cache",
	"CachedData",
	"Crashpad",
	"ShaderCache",
	".Spotlight-V100",
	".fseventsd",
	".DocumentRevisions-V100",
	".TemporaryItems",
	".Trashes",
	".Trash",
	"Backups.backupdb",
	".AppleDouble",
	"$RECYCLE.BIN",
	"$Recycle.Bin",
	"System Volume Information",
	"$SysReset",
	"$WinREAgent",
	"WindowsApps",
	"WpSystem",
	"WUDownloadCache",
	"MSOCache",
	"PerfLogs",
	"Recovery",
];

const MACOS_USER_LIBRARY_KEEP = new Set(["CloudStorage", "Mobile Documents"]);

const MACOS_USER_LIBRARY_FALLBACK_EXCLUDES: readonly string[] = [
	"Application Support",
	"Biome",
	"Caches",
	"Containers",
	"Cookies",
	"Daemon Containers",
	"Developer",
	"Group Containers",
	"HTTPStorages",
	"Logs",
	"Mail",
	"Messages",
	"Metadata",
	"Preferences",
	"Safari",
	"Saved Application State",
	"WebKit",
];

function macosUserLibraryExcludes(home: string): string[] {
	const libraryRoot = posix.join(home, "Library");
	const entries = new Set<string>(MACOS_USER_LIBRARY_FALLBACK_EXCLUDES);
	try {
		for (const name of readdirSync(libraryRoot)) {
			if (!MACOS_USER_LIBRARY_KEEP.has(name)) {
				entries.add(name);
			}
		}
	} catch {}
	return [...entries].sort().map((name) => posix.join(libraryRoot, name));
}

export function defaultLightFindExcludes(
	platform: NodeJS.Platform = process.platform,
	home: string = homedir(),
	env: NodeJS.ProcessEnv = process.env,
): { readonly names: readonly string[]; readonly paths: readonly string[] } {
	if (platform === "darwin") {
		return {
			names: DEFAULT_LIGHTFIND_EXCLUDE_NAMES,
			paths: [
				"/System",
				"/Library",
				"/Applications",
				"/opt",
				"/usr",
				"/bin",
				"/sbin",
				"/cores",
				"/private/var",
				"/private/tmp",
				posix.join(home, "Applications"),
				posix.join(home, ".local"),
				posix.join(home, ".gemini"),
				...macosUserLibraryExcludes(home),
			],
		};
	}
	if (platform === "win32") {
		const rawDrive = env.SystemDrive?.trim() || "C:";
		let end = rawDrive.length;
		while (end > 0 && (rawDrive[end - 1] === "/" || rawDrive[end - 1] === "\\")) {
			end -= 1;
		}
		const systemDrive = rawDrive.slice(0, end) || "C:";
		return {
			names: DEFAULT_LIGHTFIND_EXCLUDE_NAMES,
			paths: [
				`${systemDrive}\\Windows`,
				`${systemDrive}\\Program Files`,
				`${systemDrive}\\Program Files (x86)`,
				`${systemDrive}\\ProgramData`,
				`${systemDrive}\\Recovery`,
				`${systemDrive}\\PerfLogs`,
				`${systemDrive}\\MSOCache`,
				`${systemDrive}\\$Recycle.Bin`,
				`${systemDrive}\\System Volume Information`,
				win32.join(home, "AppData"),
				win32.join(home, ".local"),
				win32.join(home, ".gemini"),
			],
		};
	}
	return {
		names: DEFAULT_LIGHTFIND_EXCLUDE_NAMES,
		paths: [
			"/usr",
			"/bin",
			"/sbin",
			"/lib",
			"/lib64",
			"/opt",
			"/proc",
			"/sys",
			"/dev",
			"/run",
			"/snap",
			"/var/cache",
			"/var/log",
			"/var/tmp",
			"/var/lib/flatpak",
			"/tmp",
			join(home, ".local", "share", "Trash"),
			join(home, ".local", "share", "flatpak"),
			join(home, ".snap"),
			join(home, ".gemini"),
		],
	};
}

export function buildLightFindIndexArgs(
	dbPath: string,
	folders: readonly string[],
	excludeFolders: readonly string[],
	options?: {
		readonly excludeFromFile?: string;
		readonly excludeNames?: readonly string[];
		readonly concurrency?: number;
	},
): string[] {
	const concurrency = options?.concurrency ?? adaptiveLightFindConcurrency();
	const args = ["index", "--db", dbPath, "--concurrency", String(concurrency)];
	for (const folder of folders) args.push("--include", folder);
	if (options?.excludeFromFile !== undefined) {
		args.push("--exclude-from", options.excludeFromFile);
		return args;
	}
	let argvBytes = args.reduce((sum, arg) => sum + Buffer.byteLength(arg, "utf8") + 1, 0);
	const flagBytes = Buffer.byteLength("--exclude-path", "utf8") + 1;
	for (const folder of excludeFolders) {
		const entryBytes = flagBytes + Buffer.byteLength(folder, "utf8") + 1;
		if (argvBytes + entryBytes > MAX_INDEX_ARGV_BYTES) break;
		args.push("--exclude-path", folder);
		argvBytes += entryBytes;
	}
	const nameFlagBytes = Buffer.byteLength("--exclude-name", "utf8") + 1;
	for (const name of options?.excludeNames ?? []) {
		const entryBytes = nameFlagBytes + Buffer.byteLength(name, "utf8") + 1;
		if (argvBytes + entryBytes > MAX_INDEX_ARGV_BYTES) break;
		args.push("--exclude-name", name);
		argvBytes += entryBytes;
	}
	return args;
}

export function buildLightFindRefreshArgs(
	dbPath: string,
	excludeFolders: readonly string[],
	options?: {
		readonly excludeFromFile?: string;
		readonly excludeNames?: readonly string[];
		readonly includeFolders?: readonly string[];
		readonly concurrency?: number;
	},
): string[] {
	const concurrency = options?.concurrency ?? adaptiveLightFindConcurrency();
	const args = ["refresh", "--db", dbPath, "--concurrency", String(concurrency)];
	if (options?.includeFolders !== undefined) {
		for (const folder of options.includeFolders) args.push("--include", folder);
	}
	if (options?.excludeFromFile !== undefined) {
		args.push("--exclude-from", options.excludeFromFile, "--json");
		return args;
	}
	let argvBytes =
		args.reduce((sum, arg) => sum + Buffer.byteLength(arg, "utf8") + 1, 0) + Buffer.byteLength("--json", "utf8") + 1;
	const flagBytes = Buffer.byteLength("--exclude-path", "utf8") + 1;
	for (const folder of excludeFolders) {
		const entryBytes = flagBytes + Buffer.byteLength(folder, "utf8") + 1;
		if (argvBytes + entryBytes > MAX_INDEX_ARGV_BYTES) break;
		args.push("--exclude-path", folder);
		argvBytes += entryBytes;
	}
	const nameFlagBytes = Buffer.byteLength("--exclude-name", "utf8") + 1;
	for (const name of options?.excludeNames ?? []) {
		const entryBytes = nameFlagBytes + Buffer.byteLength(name, "utf8") + 1;
		if (argvBytes + entryBytes > MAX_INDEX_ARGV_BYTES) break;
		args.push("--exclude-name", name);
		argvBytes += entryBytes;
	}
	args.push("--json");
	return args;
}

export function buildLightFindWatchArgs(
	dbPath: string,
	socketPath: string,
	options?: { readonly excludeFromFile?: string; readonly parentPid?: number },
): string[] {
	const args = ["watch", "--db", dbPath, "--socket", socketPath];
	if (options?.excludeFromFile !== undefined) {
		args.push("--exclude-from", options.excludeFromFile);
	}
	if (options?.parentPid !== undefined && Number.isInteger(options.parentPid) && options.parentPid > 0) {
		args.push("--parent-pid", String(options.parentPid));
	}
	args.push("--quiet");
	return args;
}

const watchParentPidSupportCache = new Map<string, boolean>();

function excludeArgsExceedBudget(
	dbPath: string,
	folders: readonly string[],
	excludeFolders: readonly string[],
	excludeNames: readonly string[] = [],
): boolean {
	let argvBytes =
		Buffer.byteLength("index", "utf8") +
		1 +
		Buffer.byteLength("--db", "utf8") +
		1 +
		Buffer.byteLength(dbPath, "utf8") +
		1;
	const includeFlagBytes = Buffer.byteLength("--include", "utf8") + 1;
	for (const folder of folders) argvBytes += includeFlagBytes + Buffer.byteLength(folder, "utf8") + 1;
	const excludeFlagBytes = Buffer.byteLength("--exclude-path", "utf8") + 1;
	for (const folder of excludeFolders) {
		argvBytes += excludeFlagBytes + Buffer.byteLength(folder, "utf8") + 1;
		if (argvBytes > MAX_INDEX_ARGV_BYTES) return true;
	}
	const nameFlagBytes = Buffer.byteLength("--exclude-name", "utf8") + 1;
	for (const name of excludeNames) {
		argvBytes += nameFlagBytes + Buffer.byteLength(name, "utf8") + 1;
		if (argvBytes > MAX_INDEX_ARGV_BYTES) return true;
	}
	return false;
}

function isUnknownExcludeFromOption(result: LightFindRunResult): boolean {
	if (result.code === 0 || result.code === null) return false;
	const output = `${result.stderr}\n${result.stdout}`;
	return /--exclude-from/i.test(output) && /(unknown|unrecognized|invalid)\s+(option|argument)/i.test(output);
}

function isUnsupportedRefreshSubcommand(result: LightFindRunResult): boolean {
	if (result.code === 0 || result.code === null) return false;
	const output = `${result.stderr}\n${result.stdout}`;
	return /unrecognized\s+subcommand\s+['"]?refresh['"]?/i.test(output);
}

function isUnsupportedRefreshIncludeOption(result: LightFindRunResult): boolean {
	if (result.code === 0 || result.code === null) return false;
	const output = `${result.stderr}\n${result.stdout}`;
	return /--include/i.test(output) && /(unexpected|unknown|unrecognized|invalid)\s+(argument|option)/i.test(output);
}

function withDiskFormScope<T extends { readonly path?: string }>(request: T): T {
	if (request.path === undefined) return request;
	try {
		const onDisk = realpathSync.native(request.path);
		if (onDisk === request.path || onDisk.normalize("NFC") !== resolve(request.path).normalize("NFC")) return request;
		return { ...request, path: onDisk };
	} catch {
		return request;
	}
}

function canonicalFolderKey(folder: string, platform: NodeJS.Platform): string {
	let resolved: string;
	try {
		resolved = realpathSync(folder);
	} catch {
		resolved = resolve(folder);
	}
	const cleaned = platform === "win32" ? resolved.replaceAll("/", "\\") : resolved;
	const trimmed =
		cleaned === "/" || (platform === "win32" && /^[A-Za-z]:\\$/u.test(cleaned))
			? cleaned
			: cleaned.replace(/[\\/]+$/u, "");
	return platform === "win32" ? trimmed.toLowerCase() : trimmed;
}

function folderCovers(indexedRoot: string, wantedFolder: string, platform: NodeJS.Platform): boolean {
	const parent = canonicalFolderKey(indexedRoot, platform);
	const child = canonicalFolderKey(wantedFolder, platform);
	if (child === parent) return true;
	if (parent === "/") return child.startsWith("/");
	if (platform === "win32" && /^[a-z]:\\$/u.test(parent)) return child.startsWith(parent);
	const divider = platform === "win32" ? "\\" : "/";
	return child.startsWith(`${parent}${divider}`);
}

function includesCoverAll(
	indexedIncludes: readonly string[],
	wantedFolders: readonly string[],
	platform: NodeJS.Platform,
): boolean {
	if (indexedIncludes.length === 0 || wantedFolders.length === 0) return false;
	return wantedFolders.every((wanted) => indexedIncludes.some((indexed) => folderCovers(indexed, wanted, platform)));
}

function sameFolderSet(
	indexedIncludes: readonly string[],
	wantedFolders: readonly string[],
	platform: NodeJS.Platform,
): boolean {
	if (indexedIncludes.length === 0 || wantedFolders.length === 0) return false;
	const indexedSet = new Set(indexedIncludes.map((folder) => canonicalFolderKey(folder, platform)));
	const wantedSet = new Set(wantedFolders.map((folder) => canonicalFolderKey(folder, platform)));
	if (indexedSet.size !== wantedSet.size) return false;
	for (const item of indexedSet) {
		if (!wantedSet.has(item)) return false;
	}
	return true;
}

export function parseLightFindJsonLines(stdout: string): { entries: LightFindEntry[]; total: number | undefined } {
	const entries: LightFindEntry[] = [];
	let total: number | undefined;
	for (const line of stdout.split("\n")) {
		const text = line.trim();
		if (text.length === 0) continue;
		let record: {
			done?: unknown;
			total?: unknown;
			num_results?: unknown;
			path?: unknown;
			name?: unknown;
			type?: unknown;
			size?: unknown;
			mtime?: unknown;
		};
		try {
			record = JSON.parse(text);
		} catch {
			throw new Error(`lightfind did not return JSON lines: ${text.slice(0, 2000)}`);
		}
		if (record.done === true) {
			if (typeof record.total === "number") total = record.total;
			else if (typeof record.num_results === "number") total = record.num_results;
			continue;
		}
		const path = String(record.path ?? "");
		const name = typeof record.name === "string" && record.name.length > 0 ? record.name : basename(path);
		entries.push({
			path,
			name,
			type: record.type === "folder" ? "folder" : "file",
			size: typeof record.size === "number" ? record.size : undefined,
			dateModified: typeof record.mtime === "number" ? new Date(record.mtime * 1000).toISOString() : undefined,
		});
	}
	return { entries, total };
}

export function parseLightFindIdfJsonLines(stdout: string): {
	entries: LightFindIdfHit[];
	total: number | undefined;
	corpusFiles: number | undefined;
	termDf: Record<string, number> | undefined;
} {
	const entries: LightFindIdfHit[] = [];
	let total: number | undefined;
	let corpusFiles: number | undefined;
	let termDf: Record<string, number> | undefined;
	for (const line of stdout.split("\n")) {
		const text = line.trim();
		if (text.length === 0) continue;
		let record: {
			done?: unknown;
			total?: unknown;
			corpus_files?: unknown;
			term_df?: unknown;
			path?: unknown;
			name?: unknown;
			type?: unknown;
			size?: unknown;
			mtime?: unknown;
			score?: unknown;
			matched?: unknown;
		};
		try {
			record = JSON.parse(text);
		} catch {
			throw new Error(`lightfind idf did not return JSON lines: ${text.slice(0, 2000)}`);
		}
		if (record.done === true) {
			if (typeof record.total === "number") total = record.total;
			if (typeof record.corpus_files === "number") corpusFiles = record.corpus_files;
			if (typeof record.term_df === "object" && record.term_df !== null && !Array.isArray(record.term_df)) {
				const map: Record<string, number> = {};
				for (const [key, value] of Object.entries(record.term_df)) {
					if (typeof value === "number") map[key] = value;
				}
				termDf = map;
			}
			continue;
		}
		const path = String(record.path ?? "");
		const name = typeof record.name === "string" && record.name.length > 0 ? record.name : basename(path);
		entries.push({
			path,
			name,
			type: record.type === "folder" ? "folder" : "file",
			size: typeof record.size === "number" ? record.size : undefined,
			dateModified: typeof record.mtime === "number" ? new Date(record.mtime * 1000).toISOString() : undefined,
			score: typeof record.score === "number" ? record.score : 0,
			matched: Array.isArray(record.matched)
				? record.matched.filter((item): item is string => typeof item === "string")
				: [],
		});
	}
	return { entries, total, corpusFiles, termDf };
}

export function parseLightFindStats(stdout: string): {
	files: number;
	folders: number;
	live: boolean;
	delta: number;
	includes: string[];
} {
	let record: {
		files?: unknown;
		folders?: unknown;
		live?: unknown;
		delta?: unknown;
		includes?: unknown;
	};
	try {
		record = JSON.parse(stdout.trim());
	} catch {
		throw new Error(`lightfind stats did not return JSON: ${stdout.trim().slice(0, 2000)}`);
	}
	return {
		files: typeof record.files === "number" ? record.files : 0,
		folders: typeof record.folders === "number" ? record.folders : 0,
		live: record.live === true,
		delta: typeof record.delta === "number" ? record.delta : 0,
		includes: Array.isArray(record.includes)
			? record.includes.filter((item): item is string => typeof item === "string")
			: [],
	};
}

export class LightFindClient {
	private readonly options: LightFindClientOptions;
	private readonly platform: NodeJS.Platform;
	private readonly run: LightFindRunner;
	private readonly launch: LightFindLauncher;
	private readonly isAlive: (pid: number) => boolean;
	private readonly kill: (pid: number) => void;
	private readonly isExcludedPath: (path: string) => boolean;
	private readonly stateDir: string;
	private readonly dbPath: string;
	private readonly pidPath: string;
	private readonly watchExcludesPath: string;
	private binary: Promise<{ readonly ok: true; readonly path: string } | LightFindFailure> | undefined;
	private idfSubcommandSupported: boolean | undefined;
	private watchParentPidSupported: boolean | undefined;
	private readonly queue = new SharedExclusiveQueue();

	constructor(options: LightFindClientOptions) {
		this.options = options;
		this.platform = options.platform ?? process.platform;
		this.run = options.run ?? runProcess;
		this.launch = options.launch ?? launchDetached;
		this.isAlive = options.isProcessAlive ?? defaultIsProcessAlive;
		this.kill = options.killProcess ?? ((pid) => process.kill(pid, "SIGTERM"));
		this.isExcludedPath = createPathExclusionMatcher(options.excludeFolders ?? []);
		this.stateDir = join(options.root, ".autorag", "lightfind");
		this.dbPath = join(this.stateDir, "lightfind.lfdb");
		this.pidPath = join(this.stateDir, "watch.pid");
		this.watchExcludesPath = join(this.stateDir, "watch-excludes.txt");
	}

	isSupported(): boolean {
		return (
			this.options.enabled !== false &&
			(this.platform === "darwin" || this.platform === "linux" || this.platform === "win32")
		);
	}

	search(input: LightFindSearchRequest): Promise<LightFindSearchResult> {
		const request = withDiskFormScope(input);
		return this.queue.shared(async () => {
			const unsupported = this.unsupportedFailure();
			if (unsupported !== undefined) return unsupported;
			const binary = await this.resolveBinary();
			const unavailable = !binary.ok
				? `lightfind is unavailable (${binary.message})`
				: !existsSync(this.dbPath)
					? "the lightfind database has not been built yet (run `autorag refresh`)"
					: undefined;
			if (unavailable !== undefined || !binary.ok) {
				try {
					const osMatch = await osNativeFileSearch(this.options.folders, request, {
						platform: this.platform,
						excludeFolders: this.options.excludeFolders,
						run: this.run,
						timeoutMs: this.options.timeoutMs,
					});
					if (osMatch !== undefined) {
						const osLabel = osMatch.backend === "spotlight" ? "macOS Spotlight" : "Windows Search";
						return {
							ok: true,
							backend: osMatch.backend,
							results: osMatch.entries,
							truncated: osMatch.truncated || undefined,
							note: `${unavailable}; answered with ${osLabel}${osMatch.truncated ? " (truncated)" : ""}.`,
						};
					}
					const walked = await walkFileSearch(this.options.folders, request, {
						excludeFolders: this.options.excludeFolders,
						maxVisited: this.options.walkMaxVisited,
						deadlineMs: this.options.walkDeadlineMs,
					});
					return {
						ok: true,
						backend: "walk",
						results: walked.entries,
						truncated: walked.truncated || undefined,
						note: `${unavailable}; answered with a slow filesystem walk over the configured search folders${walked.truncated ? " (truncated)" : ""}.`,
					};
				} catch (error) {
					return { ok: false, reason: "search-failed", message: (error as Error).message };
				}
			}
			const hasExclusions = (this.options.excludeFolders?.length ?? 0) > 0;
			const nativeRequest = hasExclusions ? { ...request, offset: 0, maxResults: MAX_RESULTS_CAP } : request;
			const args = buildLightFindSearchArgs(this.dbPath, this.socketPath(), nativeRequest);
			const result = await this.run(binary.path, args, this.options.timeoutMs ?? DEFAULT_TIMEOUT_MS);
			if (result.code !== 0) return this.failure("search-failed", binary.path, args, result);
			let parsed: { entries: LightFindEntry[]; total: number | undefined };
			try {
				parsed = parseLightFindJsonLines(result.stdout);
			} catch (error) {
				return { ok: false, reason: "search-failed", message: (error as Error).message };
			}
			let entries = parsed.entries;
			if (hasExclusions) {
				const isExcluded = this.isExcludedPath;
				entries = entries.filter((entry) => !isExcluded(entry.path));
			}
			if (request.path !== undefined) {
				const prefix = request.path.endsWith(sep) ? request.path : `${request.path}${sep}`;
				entries = entries.filter((entry) => entry.path === request.path || entry.path.startsWith(prefix));
			}
			if (request.offset !== undefined && request.offset > 0) entries = entries.slice(request.offset);
			const maxResults = Math.min(request.maxResults ?? DEFAULT_MAX_RESULTS, MAX_RESULTS_CAP);
			if (entries.length > maxResults) entries = entries.slice(0, maxResults);
			return {
				ok: true,
				backend: "lightfind",
				results: entries,
				total: parsed.total,
				...(hasExclusions &&
				parsed.total !== undefined &&
				parsed.total > parsed.entries.length &&
				entries.length < maxResults
					? {
							truncated: true,
							note: `LightFind checked ${parsed.entries.length} of ${parsed.total} native matches before exclusions (candidate limit ${MAX_RESULTS_CAP}); results may be incomplete. Narrow the query.`,
						}
					: {}),
			};
		});
	}

	searchIdf(input: LightFindIdfRequest): Promise<LightFindIdfResult> {
		const terms = input.terms.map((t) => t.trim()).filter((t) => t.length > 0);
		if (terms.length === 0) {
			return Promise.resolve({ ok: true, backend: "lightfind-idf", results: [], total: 0 });
		}
		const scoped = withDiskFormScope(input);
		return this.queue.shared(async () => {
			const unsupported = this.unsupportedFailure();
			if (unsupported !== undefined) return unsupported;
			const binary = await this.resolveBinary();
			if (!binary.ok) return binary;
			if (!existsSync(this.dbPath)) {
				return {
					ok: false,
					reason: "search-failed",
					message: "the lightfind database has not been built yet",
				};
			}
			const maxResults = Math.min(scoped.maxResults ?? DEFAULT_LIGHTFIND_PREFETCH_TOP_K, MAX_RESULTS_CAP);
			const hasExclusions = (this.options.excludeFolders?.length ?? 0) > 0;
			const oversample = hasExclusions ? Math.min(Math.max(maxResults * 3, 50), MAX_RESULTS_CAP) : maxResults;
			const timeoutMs = this.options.timeoutMs ?? DEFAULT_TIMEOUT_MS;

			if (this.idfSubcommandSupported !== false) {
				const args = buildLightFindIdfArgs(this.dbPath, this.socketPath(), {
					...scoped,
					terms,
					maxResults: oversample,
					maxDfRatio: scoped.maxDfRatio ?? DEFAULT_LIGHTFIND_IDF_MAX_DF_RATIO,
				});
				const result = await this.run(binary.path, args, timeoutMs);
				if (result.code === 0) {
					this.idfSubcommandSupported = true;
					try {
						const parsed = parseLightFindIdfJsonLines(result.stdout);
						let entries = parsed.entries;
						if (hasExclusions) {
							const isExcluded = this.isExcludedPath;
							entries = entries.filter((entry) => !isExcluded(entry.path));
						}
						if (scoped.path !== undefined) {
							const prefix = scoped.path.endsWith(sep) ? scoped.path : `${scoped.path}${sep}`;
							entries = entries.filter((entry) => entry.path === scoped.path || entry.path.startsWith(prefix));
						}
						if (entries.length > maxResults) entries = entries.slice(0, maxResults);
						return {
							ok: true,
							backend: "lightfind-idf",
							results: entries,
							total: parsed.total,
							corpusFiles: parsed.corpusFiles,
							termDf: parsed.termDf,
						};
					} catch (error) {
						return { ok: false, reason: "search-failed", message: (error as Error).message };
					}
				}
				const stderr = result.stderr || result.stdout;
				if (!/unrecognized subcommand|unknown subcommand|unexpected argument/iu.test(stderr)) {
					return this.failure("search-failed", binary.path, args, result);
				}
				this.idfSubcommandSupported = false;
			}

			const perTermLimit = Math.min(Math.max(maxResults * 2, 25), 100);
			const perTerm: PerTermLightFindResult[] = await Promise.all(
				terms.map(async (term): Promise<PerTermLightFindResult> => {
					const args = buildLightFindSearchArgs(this.dbPath, this.socketPath(), {
						query: term,
						kind: scoped.kind,
						matchPath: scoped.matchPath,
						path: scoped.path,
						maxResults: hasExclusions ? Math.min(perTermLimit * 2, MAX_RESULTS_CAP) : perTermLimit,
					});
					const res = await this.run(binary.path, args, timeoutMs);
					if (res.code !== 0) return { term, entries: [], total: 0 };
					try {
						const parsed = parseLightFindJsonLines(res.stdout);
						let entries = parsed.entries;
						if (hasExclusions) {
							const isExcluded = this.isExcludedPath;
							entries = entries.filter((entry) => !isExcluded(entry.path));
						}
						if (scoped.path !== undefined) {
							const prefix = scoped.path.endsWith(sep) ? scoped.path : `${scoped.path}${sep}`;
							entries = entries.filter((entry) => entry.path === scoped.path || entry.path.startsWith(prefix));
						}
						return { term, entries: entries.slice(0, perTermLimit), total: parsed.total };
					} catch {
						return { term, entries: [], total: 0 };
					}
				}),
			);

			const fused = fusePerTermLightFindHits(perTerm, {
				limit: maxResults,
				maxDfRatio: scoped.maxDfRatio ?? DEFAULT_LIGHTFIND_IDF_MAX_DF_RATIO,
			});
			const termDf: Record<string, number> = {};
			for (const item of perTerm) {
				termDf[item.term] = item.total ?? item.entries.length;
			}
			return {
				ok: true,
				backend: "lightfind-fallback",
				results: fused,
				total: fused.length,
				termDf,
			};
		});
	}

	index(): Promise<LightFindIndexResult> {
		return this.queue.exclusive(async () => {
			const unsupported = this.unsupportedFailure();
			if (unsupported !== undefined) return unsupported;
			const binary = await this.resolveBinary();
			if (!binary.ok) return binary;
			return this.indexLocked(binary.path);
		});
	}

	stop(): Promise<void> {
		return this.queue.exclusive(async () => {
			const pid = this.readWatchPid();
			if (pid !== undefined && this.isAlive(pid)) this.kill(pid);
			rmSync(this.pidPath, { force: true });
		});
	}

	private async inspectExistingDb(binaryPath: string): Promise<
		| {
				readonly exists: true;
				readonly coversAll: boolean;
				readonly isSuperset: boolean;
				readonly live: boolean;
				readonly files: number;
				readonly folders: number;
		  }
		| { readonly exists: false }
	> {
		if (!existsSync(this.dbPath)) return { exists: false };
		const stats = await this.run(
			binaryPath,
			["stats", "--db", this.dbPath, "--socket", this.socketPath()],
			this.options.timeoutMs ?? DEFAULT_TIMEOUT_MS,
		);
		if (stats.code !== 0) return { exists: false };
		try {
			const parsed = parseLightFindStats(stats.stdout);
			const coversAll = includesCoverAll(parsed.includes, this.options.folders, this.platform);
			return {
				exists: true,
				coversAll,
				isSuperset: coversAll && !sameFolderSet(parsed.includes, this.options.folders, this.platform),
				live: parsed.live,
				files: parsed.files,
				folders: parsed.folders,
			};
		} catch {
			return { exists: false };
		}
	}

	private async runWithExcludes(
		binaryPath: string,
		allExcludePaths: readonly string[],
		allExcludeNames: readonly string[],
		timeoutMs: number | undefined,
		buildArgs: (excludeFromFile?: string) => string[],
	): Promise<{ readonly args: string[]; readonly result: LightFindRunResult }> {
		if (excludeArgsExceedBudget(this.dbPath, this.options.folders, allExcludePaths, allExcludeNames)) {
			const excludeFilePath = join(this.stateDir, "excludes.txt");
			const lineSafeExcludes = [...new Set([...allExcludePaths, ...allExcludeNames])].filter(
				(entry) => entry.length > 0 && !entry.includes("\n") && !entry.includes("\r"),
			);
			writeFileSync(excludeFilePath, `${lineSafeExcludes.join("\n")}\n`, "utf8");
			let args: string[];
			let result: LightFindRunResult;
			try {
				args = buildArgs(excludeFilePath);
				result = await this.run(binaryPath, args, timeoutMs);
			} finally {
				rmSync(excludeFilePath, { force: true });
			}
			if (isUnknownExcludeFromOption(result)) {
				args = buildArgs(undefined);
				result = await this.run(binaryPath, args, timeoutMs);
			}
			return { args, result };
		}
		const args = buildArgs(undefined);
		const result = await this.run(binaryPath, args, timeoutMs);
		return { args, result };
	}

	private resolveDefaultExcludes(): { readonly paths: readonly string[]; readonly names: readonly string[] } {
		const defaults = defaultLightFindExcludes(this.platform);
		const safePaths = defaults.paths.filter(
			(excludedPath) => !this.options.folders.some((folder) => folderCovers(excludedPath, folder, this.platform)),
		);
		return { paths: safePaths, names: defaults.names };
	}

	private async indexLocked(binaryPath: string): Promise<LightFindIndexResult> {
		mkdirSync(this.stateDir, { recursive: true });
		const defaults = this.resolveDefaultExcludes();
		const allExcludePaths = [
			...new Set([
				join(this.options.root, ".autorag"),
				...this.options.folders.map((folder) => join(folder, ".autorag")),
				...defaults.paths,
				...(this.options.excludeFolders ?? []),
			]),
		];
		const allExcludeNames = defaults.names;
		const allWatchExcludes = [...new Set([...allExcludePaths, ...allExcludeNames])];
		const timeoutMs = this.options.indexTimeoutMs;
		let indexArgs: string[];
		let indexed: LightFindRunResult;
		const existing = await this.inspectExistingDb(binaryPath);
		const desiredWatchExcludes = this.formatWatchExcludes(allWatchExcludes);
		const currentWatchExcludes = this.readWatchExcludesFile();
		if (existing.exists && existing.coversAll && this.options.watch !== false) {
			if (existing.live && currentWatchExcludes === desiredWatchExcludes) {
				return {
					ok: true,
					indexedFolders: [...this.options.folders],
					indexedItems: existing.files + existing.folders,
					watchLive: true,
				};
			}
			if (existing.live || (existing.isSuperset && existing.files + existing.folders > 0)) {
				const watchExcludeFile = this.writeWatchExcludesFile(allWatchExcludes);
				const watchLive = await this.ensureWatch(binaryPath, watchExcludeFile);
				return {
					ok: true,
					indexedFolders: [...this.options.folders],
					indexedItems: existing.files + existing.folders,
					watchLive,
				};
			}
		}
		if (existing.exists) {
			const includeFolders = existing.coversAll ? undefined : this.options.folders;
			const refreshed = await this.runWithExcludes(
				binaryPath,
				allExcludePaths,
				allExcludeNames,
				timeoutMs,
				(excludeFromFile) =>
					buildLightFindRefreshArgs(this.dbPath, allExcludePaths, {
						...(excludeFromFile !== undefined ? { excludeFromFile } : { excludeNames: allExcludeNames }),
						...(includeFolders !== undefined ? { includeFolders } : {}),
					}),
			);
			if (
				isUnsupportedRefreshSubcommand(refreshed.result) ||
				(includeFolders !== undefined && isUnsupportedRefreshIncludeOption(refreshed.result))
			) {
				const full = await this.runWithExcludes(
					binaryPath,
					allExcludePaths,
					allExcludeNames,
					timeoutMs,
					(excludeFromFile) =>
						buildLightFindIndexArgs(
							this.dbPath,
							this.options.folders,
							allExcludePaths,
							excludeFromFile !== undefined ? { excludeFromFile } : { excludeNames: allExcludeNames },
						),
				);
				indexArgs = full.args;
				indexed = full.result;
			} else {
				indexArgs = refreshed.args;
				indexed = refreshed.result;
			}
		} else {
			const full = await this.runWithExcludes(
				binaryPath,
				allExcludePaths,
				allExcludeNames,
				timeoutMs,
				(excludeFromFile) =>
					buildLightFindIndexArgs(
						this.dbPath,
						this.options.folders,
						allExcludePaths,
						excludeFromFile !== undefined ? { excludeFromFile } : { excludeNames: allExcludeNames },
					),
			);
			indexArgs = full.args;
			indexed = full.result;
		}
		if (indexed.code !== 0) return this.failure("index-failed", binaryPath, indexArgs, indexed);
		const statsArgs = ["stats", "--db", this.dbPath, "--socket", this.socketPath()];
		const stats = await this.run(binaryPath, statsArgs, this.options.timeoutMs ?? DEFAULT_TIMEOUT_MS);
		if (stats.code !== 0) return this.failure("index-failed", binaryPath, statsArgs, stats);
		let counts: { files: number; folders: number; live: boolean };
		try {
			counts = parseLightFindStats(stats.stdout);
		} catch (error) {
			return { ok: false, reason: "index-failed", message: (error as Error).message };
		}
		const watchExcludeFile = this.writeWatchExcludesFile(allWatchExcludes);
		const watchLive = this.options.watch === false ? undefined : await this.ensureWatch(binaryPath, watchExcludeFile);
		return {
			ok: true,
			indexedFolders: [...this.options.folders],
			indexedItems: counts.files + counts.folders,
			watchLive,
		};
	}

	private formatWatchExcludes(allExcludes: readonly string[]): string | undefined {
		const lineSafeExcludes = allExcludes.filter(
			(path) => path.length > 0 && !path.includes("\n") && !path.includes("\r"),
		);
		return lineSafeExcludes.length === 0 ? undefined : `${lineSafeExcludes.join("\n")}\n`;
	}

	private readWatchExcludesFile(): string | undefined {
		if (!existsSync(this.watchExcludesPath)) return undefined;
		try {
			return readFileSync(this.watchExcludesPath, "utf8");
		} catch {
			return undefined;
		}
	}

	private writeWatchExcludesFile(allExcludes: readonly string[]): string | undefined {
		const content = this.formatWatchExcludes(allExcludes);
		if (content === undefined) {
			rmSync(this.watchExcludesPath, { force: true });
			return undefined;
		}
		writeFileSync(this.watchExcludesPath, content, "utf8");
		return this.watchExcludesPath;
	}

	private async resolveWatchParentPid(binaryPath: string): Promise<number | undefined> {
		if (this.options.parentPid === false) return undefined;
		if (typeof this.options.parentPid === "number") {
			return Number.isInteger(this.options.parentPid) && this.options.parentPid > 0
				? this.options.parentPid
				: undefined;
		}
		if (this.watchParentPidSupported === undefined) {
			const useSharedCache = this.options.run === undefined;
			const cached = useSharedCache ? watchParentPidSupportCache.get(binaryPath) : undefined;
			if (cached !== undefined) {
				this.watchParentPidSupported = cached;
			} else {
				const probe = await this.run(binaryPath, ["watch", "--help"], this.options.timeoutMs ?? DEFAULT_TIMEOUT_MS);
				const supported = probe.code === 0 && /--parent-pid\b/u.test(`${probe.stdout}\n${probe.stderr}`);
				this.watchParentPidSupported = supported;
				if (useSharedCache) watchParentPidSupportCache.set(binaryPath, supported);
			}
		}
		return this.watchParentPidSupported ? process.pid : undefined;
	}

	private async ensureWatch(binaryPath: string, excludeFromFile?: string): Promise<boolean> {
		const pollMs = this.options.pollIntervalMs ?? DEFAULT_POLL_INTERVAL_MS;
		const tracked = this.readWatchPid();
		if (tracked !== undefined) {
			if (this.isAlive(tracked)) this.kill(tracked);
			rmSync(this.pidPath, { force: true });
			const stopDeadline = Date.now() + STOP_TIMEOUT_MS;
			while ((await this.serving(binaryPath)) && Date.now() < stopDeadline) await sleep(pollMs);
		}
		if (await this.serving(binaryPath)) return true;
		rmSync(this.socketPath(), { force: true });
		const parentPid = await this.resolveWatchParentPid(binaryPath);
		const watchArgs = buildLightFindWatchArgs(this.dbPath, this.socketPath(), {
			...(excludeFromFile !== undefined ? { excludeFromFile } : {}),
			...(parentPid !== undefined ? { parentPid } : {}),
		});
		const pid = this.launch(binaryPath, watchArgs);
		if (pid === undefined) return false;
		writeFileSync(this.pidPath, String(pid));
		const deadline = Date.now() + (this.options.startupTimeoutMs ?? DEFAULT_STARTUP_TIMEOUT_MS);
		for (;;) {
			if (await this.serving(binaryPath)) return true;
			if (Date.now() >= deadline) {
				if (!this.isAlive(pid)) rmSync(this.pidPath, { force: true });
				return false;
			}
			await sleep(pollMs);
		}
	}

	private async serving(binaryPath: string): Promise<boolean> {
		const stats = await this.run(
			binaryPath,
			["stats", "--db", this.dbPath, "--socket", this.socketPath()],
			this.options.timeoutMs ?? DEFAULT_TIMEOUT_MS,
		);
		if (stats.code !== 0) return false;
		try {
			return parseLightFindStats(stats.stdout).live;
		} catch {
			return false;
		}
	}

	private socketPath(): string {
		return lightfindSocketPath(this.dbPath, this.platform);
	}

	private readWatchPid(): number | undefined {
		let raw: string;
		try {
			raw = readFileSync(this.pidPath, "utf8");
		} catch {
			return undefined;
		}
		const pid = Number.parseInt(raw.trim(), 10);
		return Number.isInteger(pid) && pid > 0 ? pid : undefined;
	}

	private unsupportedFailure(): LightFindFailure | undefined {
		return this.isSupported()
			? undefined
			: {
					ok: false,
					reason: "unsupported-platform",
					message:
						this.options.enabled === false
							? "LightFind is disabled."
							: `LightFind is not supported on ${this.platform}.`,
				};
	}

	private resolveBinary(): Promise<{ readonly ok: true; readonly path: string } | LightFindFailure> {
		this.binary ??= this.probeBinary();
		return this.binary;
	}

	private async probeBinary(): Promise<{ readonly ok: true; readonly path: string } | LightFindFailure> {
		const candidates = lightfindBinaryCandidates(this.options.binaryPath, this.platform);
		let lastMessage = "lightfind binary not found";
		for (const candidate of candidates) {
			const probe = await this.run(candidate, ["--version"], this.options.timeoutMs ?? DEFAULT_TIMEOUT_MS);
			if (probe.code === 0) return { ok: true, path: candidate };
			lastMessage = `${candidate} --version exit ${probe.code}: ${(probe.stderr || probe.stdout).trim()}`;
		}
		return {
			ok: false,
			reason: "binary-missing",
			message: lastMessage,
		};
	}

	private failure(
		reason: LightFindFailureReason,
		binaryPath: string,
		args: readonly string[],
		result: LightFindRunResult,
	): LightFindFailure {
		const previewArgs =
			args.length <= 12 ? args.join(" ") : `${args.slice(0, 12).join(" ")} … (${args.length} args total)`;
		return {
			ok: false,
			reason,
			message: `${binaryPath} ${previewArgs} exit ${result.code}: ${(result.stderr || result.stdout).trim()}`,
		};
	}
}

function runProcess(
	command: string,
	args: readonly string[],
	timeoutMs: number | undefined,
): Promise<LightFindRunResult> {
	let resolvePromise!: (result: LightFindRunResult) => void;
	const promise = new Promise<LightFindRunResult>((resolve) => {
		resolvePromise = resolve;
	});
	let child: ReturnType<typeof spawn>;
	try {
		child = spawn(command, args, { windowsHide: true, stdio: ["ignore", "pipe", "pipe"] });
	} catch (error) {
		resolvePromise({
			code: null,
			stdout: "",
			stderr: `${command}: ${error instanceof Error ? error.message : String(error)}`,
		});
		return promise;
	}
	if (child.pid !== undefined && (args[0] === "index" || args[0] === "refresh")) {
		try {
			setPriority(child.pid, adaptiveLightFindPriority());
		} catch {}
	}
	const stdout: Buffer[] = [];
	const stderr: Buffer[] = [];
	let bytes = 0;
	let overflow = false;
	const collect = (target: Buffer[]) => (chunk: Buffer) => {
		bytes += chunk.length;
		if (bytes > MAX_OUTPUT_BYTES) {
			overflow = true;
			child.kill();
			return;
		}
		target.push(chunk);
	};
	child.stdout?.on("data", collect(stdout));
	child.stderr?.on("data", collect(stderr));
	const hasTimeout = timeoutMs !== undefined && timeoutMs > 0;
	const timer = hasTimeout ? setTimeout(() => child.kill(), timeoutMs) : undefined;
	child.on("error", (error) => {
		if (timer !== undefined) clearTimeout(timer);
		resolvePromise({ code: null, stdout: "", stderr: `${command}: ${error.message}` });
	});
	child.on("close", (code, signal) => {
		if (timer !== undefined) clearTimeout(timer);
		const err = Buffer.concat(stderr).toString("utf8");
		resolvePromise({
			code,
			stdout: Buffer.concat(stdout).toString("utf8"),
			stderr: overflow
				? `${err}\noutput exceeded ${MAX_OUTPUT_BYTES} bytes`
				: signal !== null
					? hasTimeout
						? `${err}\nkilled by ${signal} after ${timeoutMs}ms`
						: `${err}\nkilled by ${signal}`
					: err,
		});
	});
	return promise;
}

function launchDetached(command: string, args: readonly string[]): number | undefined {
	let child: ReturnType<typeof spawn>;
	try {
		child = spawn(command, args, { detached: true, stdio: "ignore", windowsHide: true });
	} catch {
		return undefined;
	}
	if (child.pid !== undefined) {
		try {
			setPriority(child.pid, adaptiveLightFindPriority());
		} catch {}
	}
	child.on("error", () => {});
	child.unref();
	return child.pid;
}

function defaultIsProcessAlive(pid: number): boolean {
	try {
		process.kill(pid, 0);
		return true;
	} catch {
		return false;
	}
}
