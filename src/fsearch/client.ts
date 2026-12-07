import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { basename, join, resolve, sep } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { createPathExclusionMatcher } from "../filesystem/path-exclusions.ts";
import { SharedExclusiveQueue } from "../filesystem/shared-exclusive-queue.ts";
import { walkFileSearch } from "./walk.ts";

export interface FSearchEntry {
	readonly path: string;
	readonly name: string;
	readonly type: "file" | "folder";
	readonly size: number | undefined;
	readonly dateModified: string | undefined;
}

export type FSearchSort =
	| "name-ascending"
	| "name-descending"
	| "path-ascending"
	| "path-descending"
	| "size-ascending"
	| "size-descending"
	| "date-modified-ascending"
	| "date-modified-descending";

export interface FSearchSearchRequest {
	readonly query: string;
	readonly regex?: boolean;
	readonly matchCase?: boolean;
	readonly matchPath?: boolean;
	readonly kind?: "files" | "folders";
	readonly path?: string;
	readonly sort?: FSearchSort;
	readonly offset?: number;
	readonly maxResults?: number;
}

export type FSearchFailureReason = "unsupported-platform" | "binary-missing" | "index-failed" | "search-failed";

export interface FSearchFailure {
	readonly ok: false;
	readonly reason: FSearchFailureReason;
	readonly message: string;
}

export type FSearchBackend = "fsearch-cli" | "walk";

export type FSearchSearchResult =
	| {
			readonly ok: true;
			readonly backend: FSearchBackend;
			readonly results: readonly FSearchEntry[];
			readonly total?: number;
			readonly truncated?: boolean;
			readonly note?: string;
	  }
	| FSearchFailure;

export type FSearchIndexResult =
	| {
			readonly ok: true;
			readonly indexedFolders: readonly string[];
			readonly indexedItems: number;
			readonly watchLive?: boolean;
	  }
	| FSearchFailure;

export interface FSearchRunResult {
	readonly code: number | null;
	readonly stdout: string;
	readonly stderr: string;
}

export type FSearchRunner = (command: string, args: readonly string[], timeoutMs: number) => Promise<FSearchRunResult>;
export type FSearchLauncher = (command: string, args: readonly string[]) => number | undefined;

export interface FSearchOptions {
	readonly enabled?: boolean;
	readonly binaryPath?: string;
	readonly timeoutMs?: number;
	readonly startupTimeoutMs?: number;
	readonly indexTimeoutMs?: number;
	readonly watch?: boolean;
}

export interface FSearchClientOptions extends FSearchOptions {
	readonly root: string;
	readonly folders: readonly string[];
	readonly excludeFolders?: readonly string[];
	readonly platform?: NodeJS.Platform;
	readonly run?: FSearchRunner;
	readonly launch?: FSearchLauncher;
	readonly isProcessAlive?: (pid: number) => boolean;
	readonly killProcess?: (pid: number) => void;
	readonly pollIntervalMs?: number;
	readonly walkMaxVisited?: number;
	readonly walkDeadlineMs?: number;
}

const DEFAULT_TIMEOUT_MS = 30_000;
const DEFAULT_STARTUP_TIMEOUT_MS = 10_000;
const STOP_TIMEOUT_MS = 2_000;
const DEFAULT_INDEX_TIMEOUT_MS = 10 * 60_000;
const DEFAULT_POLL_INTERVAL_MS = 250;
const DEFAULT_MAX_RESULTS = 100;
const MAX_RESULTS_CAP = 1000;
const MAX_OUTPUT_BYTES = 8 * 1024 * 1024;
const MAX_INDEX_ARGV_BYTES = 256 * 1024;

const SORT_KEYS: Record<FSearchSort, readonly [key: string, descending: boolean]> = {
	"name-ascending": ["name", false],
	"name-descending": ["name", true],
	"path-ascending": ["path", false],
	"path-descending": ["path", true],
	"size-ascending": ["size", false],
	"size-descending": ["size", true],
	"date-modified-ascending": ["mtime", false],
	"date-modified-descending": ["mtime", true],
};

export function fsearchSocketPath(dbPath: string): string {
	let canonical: string;
	try {
		canonical = realpathSync(dbPath);
	} catch {
		canonical = resolve(dbPath);
	}
	const hash = createHash("sha256").update(canonical).digest("hex").slice(0, 12);
	return `/tmp/autorag-fsearch-${process.getuid?.() ?? 0}-${hash}.sock`;
}

export function buildFSearchSearchArgs(dbPath: string, socketPath: string, request: FSearchSearchRequest): string[] {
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
	const limit =
		request.path !== undefined
			? MAX_RESULTS_CAP
			: Math.min((request.offset ?? 0) + (request.maxResults ?? DEFAULT_MAX_RESULTS), MAX_RESULTS_CAP);
	args.push("--limit", String(limit), "--", request.query);
	return args;
}

export function buildFSearchIndexArgs(
	dbPath: string,
	folders: readonly string[],
	excludeFolders: readonly string[],
	options?: { readonly excludeFromFile?: string },
): string[] {
	const args = ["index", "--db", dbPath];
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
	return args;
}

function excludeArgsExceedBudget(
	dbPath: string,
	folders: readonly string[],
	excludeFolders: readonly string[],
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
	return false;
}

function isUnknownExcludeFromOption(result: FSearchRunResult): boolean {
	if (result.code === 0 || result.code === null) return false;
	const output = `${result.stderr}\n${result.stdout}`;
	return /--exclude-from/i.test(output) && /(unknown|unrecognized|invalid)\s+option/i.test(output);
}

export function parseFSearchJsonLines(stdout: string): { entries: FSearchEntry[]; total: number | undefined } {
	const entries: FSearchEntry[] = [];
	let total: number | undefined;
	for (const line of stdout.split("\n")) {
		const text = line.trim();
		if (text.length === 0) continue;
		let record: {
			done?: unknown;
			num_results?: unknown;
			path?: unknown;
			type?: unknown;
			size?: unknown;
			mtime?: unknown;
		};
		try {
			record = JSON.parse(text);
		} catch {
			throw new Error(`fsearch-cli did not return JSON lines: ${text.slice(0, 2000)}`);
		}
		if (record.done === true) {
			if (typeof record.num_results === "number") total = record.num_results;
			continue;
		}
		const path = String(record.path ?? "");
		entries.push({
			path,
			name: basename(path),
			type: record.type === "folder" ? "folder" : "file",
			size: typeof record.size === "number" ? record.size : undefined,
			dateModified: typeof record.mtime === "number" ? new Date(record.mtime * 1000).toISOString() : undefined,
		});
	}
	return { entries, total };
}

export function parseFSearchStats(stdout: string): { files: number; folders: number; live: boolean } {
	let record: { files?: unknown; folders?: unknown; live?: unknown };
	try {
		record = JSON.parse(stdout.trim());
	} catch {
		throw new Error(`fsearch-cli stats did not return JSON: ${stdout.trim().slice(0, 2000)}`);
	}
	return {
		files: typeof record.files === "number" ? record.files : 0,
		folders: typeof record.folders === "number" ? record.folders : 0,
		live: record.live === true,
	};
}

export class FSearchClient {
	private readonly options: FSearchClientOptions;
	private readonly platform: NodeJS.Platform;
	private readonly run: FSearchRunner;
	private readonly launch: FSearchLauncher;
	private readonly isAlive: (pid: number) => boolean;
	private readonly kill: (pid: number) => void;
	private readonly isExcludedPath: (path: string) => boolean;
	private readonly stateDir: string;
	private readonly dbPath: string;
	private readonly pidPath: string;
	private binary: Promise<{ readonly ok: true; readonly path: string } | FSearchFailure> | undefined;
	private readonly queue = new SharedExclusiveQueue();

	constructor(options: FSearchClientOptions) {
		this.options = options;
		this.platform = options.platform ?? process.platform;
		this.run = options.run ?? runProcess;
		this.launch = options.launch ?? launchDetached;
		this.isAlive = options.isProcessAlive ?? defaultIsProcessAlive;
		this.kill = options.killProcess ?? ((pid) => process.kill(pid, "SIGTERM"));
		this.isExcludedPath = createPathExclusionMatcher(options.excludeFolders ?? []);
		this.stateDir = join(options.root, ".autorag", "fsearch");
		this.dbPath = join(this.stateDir, "fsearch.db");
		this.pidPath = join(this.stateDir, "watch.pid");
	}

	isSupported(): boolean {
		return this.platform === "darwin" || this.platform === "linux";
	}

	search(request: FSearchSearchRequest): Promise<FSearchSearchResult> {
		return this.queue.shared(async () => {
			const unsupported = this.unsupportedFailure();
			if (unsupported !== undefined) return unsupported;
			const binary = await this.resolveBinary();
			const unavailable = !binary.ok
				? `fsearch-cli is unavailable (${binary.message})`
				: !existsSync(this.dbPath)
					? "the fsearch database has not been built yet (run `autorag refresh`)"
					: undefined;
			if (unavailable !== undefined || !binary.ok) {
				try {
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
			const args = buildFSearchSearchArgs(this.dbPath, this.socketPath(), nativeRequest);
			const result = await this.run(binary.path, args, this.options.timeoutMs ?? DEFAULT_TIMEOUT_MS);
			if (result.code !== 0) return this.failure("search-failed", binary.path, args, result);
			let parsed: { entries: FSearchEntry[]; total: number | undefined };
			try {
				parsed = parseFSearchJsonLines(result.stdout);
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
				backend: "fsearch-cli",
				results: entries,
				total: parsed.total,
				...(hasExclusions &&
				parsed.total !== undefined &&
				parsed.total > parsed.entries.length &&
				entries.length < maxResults
					? {
							truncated: true,
							note: `FSearch checked ${parsed.entries.length} of ${parsed.total} native matches before exclusions (candidate limit ${MAX_RESULTS_CAP}); results may be incomplete. Narrow the query.`,
						}
					: {}),
			};
		});
	}

	index(): Promise<FSearchIndexResult> {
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

	private async indexLocked(binaryPath: string): Promise<FSearchIndexResult> {
		mkdirSync(this.stateDir, { recursive: true });
		const allExcludes = [
			...new Set([
				join(this.options.root, ".autorag"),
				...this.options.folders.map((folder) => join(folder, ".autorag")),
				...(this.options.excludeFolders ?? []),
			]),
		];
		const timeoutMs = this.options.indexTimeoutMs ?? DEFAULT_INDEX_TIMEOUT_MS;
		let indexArgs: string[];
		let indexed: FSearchRunResult;
		if (excludeArgsExceedBudget(this.dbPath, this.options.folders, allExcludes)) {
			const excludeFilePath = join(this.stateDir, "excludes.txt");
			const lineSafeExcludes = allExcludes.filter((path) => !path.includes("\n") && !path.includes("\r"));
			writeFileSync(excludeFilePath, `${lineSafeExcludes.join("\n")}\n`, "utf8");
			try {
				indexArgs = buildFSearchIndexArgs(this.dbPath, this.options.folders, allExcludes, {
					excludeFromFile: excludeFilePath,
				});
				indexed = await this.run(binaryPath, indexArgs, timeoutMs);
			} finally {
				rmSync(excludeFilePath, { force: true });
			}
			if (isUnknownExcludeFromOption(indexed)) {
				indexArgs = buildFSearchIndexArgs(this.dbPath, this.options.folders, allExcludes);
				indexed = await this.run(binaryPath, indexArgs, timeoutMs);
			}
		} else {
			indexArgs = buildFSearchIndexArgs(this.dbPath, this.options.folders, allExcludes);
			indexed = await this.run(binaryPath, indexArgs, timeoutMs);
		}
		if (indexed.code !== 0) return this.failure("index-failed", binaryPath, indexArgs, indexed);
		const statsArgs = ["stats", "--db", this.dbPath, "--socket", this.socketPath()];
		const stats = await this.run(binaryPath, statsArgs, this.options.timeoutMs ?? DEFAULT_TIMEOUT_MS);
		if (stats.code !== 0) return this.failure("index-failed", binaryPath, statsArgs, stats);
		let counts: { files: number; folders: number; live: boolean };
		try {
			counts = parseFSearchStats(stats.stdout);
		} catch (error) {
			return { ok: false, reason: "index-failed", message: (error as Error).message };
		}
		const watchLive = this.options.watch === false ? undefined : await this.ensureWatch(binaryPath);
		return {
			ok: true,
			indexedFolders: [...this.options.folders],
			indexedItems: counts.files + counts.folders,
			watchLive,
		};
	}

	private async ensureWatch(binaryPath: string): Promise<boolean> {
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
		const pid = this.launch(binaryPath, ["watch", "--db", this.dbPath, "--socket", this.socketPath(), "--quiet"]);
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
			return parseFSearchStats(stats.stdout).live;
		} catch {
			return false;
		}
	}

	private socketPath(): string {
		return fsearchSocketPath(this.dbPath);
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

	private unsupportedFailure(): FSearchFailure | undefined {
		return this.isSupported()
			? undefined
			: {
					ok: false,
					reason: "unsupported-platform",
					message: `FSearch is macOS/Linux-only; this host is ${this.platform}.`,
				};
	}

	private resolveBinary(): Promise<{ readonly ok: true; readonly path: string } | FSearchFailure> {
		this.binary ??= this.probeBinary();
		return this.binary;
	}

	private async probeBinary(): Promise<{ readonly ok: true; readonly path: string } | FSearchFailure> {
		const path = this.options.binaryPath ?? "fsearch-cli";
		const probe = await this.run(path, ["--version"], this.options.timeoutMs ?? DEFAULT_TIMEOUT_MS);
		return probe.code === 0
			? { ok: true, path }
			: {
					ok: false,
					reason: "binary-missing",
					message: `${path} --version exit ${probe.code}: ${(probe.stderr || probe.stdout).trim()}`,
				};
	}

	private failure(
		reason: FSearchFailureReason,
		binaryPath: string,
		args: readonly string[],
		result: FSearchRunResult,
	): FSearchFailure {
		const previewArgs =
			args.length <= 12 ? args.join(" ") : `${args.slice(0, 12).join(" ")} … (${args.length} args total)`;
		return {
			ok: false,
			reason,
			message: `${binaryPath} ${previewArgs} exit ${result.code}: ${(result.stderr || result.stdout).trim()}`,
		};
	}
}

function runProcess(command: string, args: readonly string[], timeoutMs: number): Promise<FSearchRunResult> {
	let resolvePromise!: (result: FSearchRunResult) => void;
	const promise = new Promise<FSearchRunResult>((resolve) => {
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
	const timer = setTimeout(() => child.kill(), timeoutMs);
	child.on("error", (error) => {
		clearTimeout(timer);
		resolvePromise({ code: null, stdout: "", stderr: `${command}: ${error.message}` });
	});
	child.on("close", (code, signal) => {
		clearTimeout(timer);
		const err = Buffer.concat(stderr).toString("utf8");
		resolvePromise({
			code,
			stdout: Buffer.concat(stdout).toString("utf8"),
			stderr: overflow
				? `${err}\noutput exceeded ${MAX_OUTPUT_BYTES} bytes`
				: signal !== null
					? `${err}\nkilled by ${signal} after ${timeoutMs}ms`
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
