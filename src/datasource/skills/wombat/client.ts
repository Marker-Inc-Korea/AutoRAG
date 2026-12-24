import { spawn } from "node:child_process";
import { portableSpawnCommand } from "../../../process/portable-spawn.ts";
import { TREE_KILL_GRACE_MS, terminateProcessTree } from "../../../process/terminate-tree.ts";
import { boundDiagnosticText } from "../../connector.ts";
import { DEFAULT_CONNECTOR_SYNC_TIMEOUT_MS } from "../../connector-timeouts.ts";
import type {
	WombatAgentsResult,
	WombatDoctorResult,
	WombatFailure,
	WombatFailureReason,
	WombatOk,
	WombatOptions,
	WombatSearchHit,
	WombatSearchMode,
	WombatSearchOptions,
	WombatSearchResult,
	WombatSessionDetail,
	WombatSessionTurn,
	WombatShowOptions,
	WombatShowResult,
	WombatSyncResult,
} from "./types.ts";

type ProcessResult = {
	readonly ok: boolean;
	readonly reason?: WombatFailureReason;
	readonly stdout: string;
	readonly stderr: string;
	readonly code: number | null;
};
type BoundedOutput = {
	readonly text: string;
	readonly bytes: number;
	readonly exceeded: boolean;
};

const DEFAULT_BINARY = "wombat";
const DEFAULT_SEARCH_TIMEOUT_MS = 60_000;
const DEFAULT_INDEX_TIMEOUT_MS = DEFAULT_CONNECTOR_SYNC_TIMEOUT_MS;
const DEFAULT_MAX_BUFFER_BYTES = 8 * 1_048_576;
const DEFAULT_BUSY_RETRY_DELAYS_MS: readonly number[] = [200, 500, 1_000];
const SQLITE_BUSY_PATTERN = /database is locked|Error code 5\b|SQLITE_BUSY/iu;
const SAFE_ENV_KEYS: Readonly<Record<string, true>> = {
	HOME: true,
	USERPROFILE: true,
	LANG: true,
	LC_ALL: true,
	PATH: true,
	TMPDIR: true,
	TMP: true,
	TEMP: true,
	NO_COLOR: true,
};
const SAFE_WOMBAT_ENV_KEYS: Readonly<Record<string, true>> = {
	WOMBAT_DATA_DIR: true,
	WOMBAT_CONFIG: true,
	WOMBAT_MINSYNC_BIN: true,
	WOMBAT_EMBEDDER: true,
	WOMBAT_CHUNKER: true,
	CODEX_HOME: true,
	CLAUDE_CONFIG_DIR: true,
	XDG_DATA_HOME: true,
	HERMES_HOME: true,
	GEMINI_CLI_HOME: true,
	QWEN_HOME: true,
	COPILOT_HOME: true,
	CONTINUE_GLOBAL_DIR: true,
	CODEBUDDY_CONFIG_DIR: true,
	VIBE_HOME: true,
	GOOSE_PATH_ROOT: true,
	FACTORY_HOME: true,
	KIRO_HOME: true,
	ANTIGRAVITY_HOME: true,
	DAZZI_SESSIONS_DIR: true,
	DAZZI_HOME: true,
	APPDATA: true,
	XDG_CONFIG_HOME: true,
	HF_HOME: true,
	HF_ENDPOINT: true,
	INL_CACHE_DIR: true,
	MINSYNC_SERVER: true,
};
const REMOTE_EMBEDDER_PREFIXES = ["openai:", "tei:"];

const AGENT_ID = /^[a-z0-9][a-z0-9_-]{0,63}$/u;
const AGENT_LIST_MAX_BYTES = 64 * 1_048_576;
const MULTI_AGENT_OVERFETCH = 12;
const MAX_SEARCH_LIMIT = 300;

export interface WombatSearchClient {
	search(mode: WombatSearchMode, query: string, options?: WombatSearchOptions): Promise<WombatSearchResult>;
}

export interface WombatSyncClient extends WombatSearchClient {
	indexedAgents?(signal?: AbortSignal): Promise<WombatAgentsResult>;
	doctor(signal?: AbortSignal): Promise<WombatDoctorResult>;
	sync(signal?: AbortSignal): Promise<WombatSyncResult>;
}

export class WombatClient implements WombatSyncClient {
	private readonly options: WombatOptions;

	constructor(options: WombatOptions = {}) {
		this.options = options;
	}

	async doctor(signal?: AbortSignal): Promise<WombatDoctorResult> {
		const result = await this.run(
			["doctor", "--json"],
			signal,
			this.options.timeoutMs ?? DEFAULT_SEARCH_TIMEOUT_MS,
			true,
		);
		if (!result.ok) return failure(result);
		const parsed = parseObject(result.stdout);
		if (parsed === undefined || typeof parsed.ready !== "boolean") {
			return failure({ ...result, ok: false, reason: "invalid-output" });
		}
		const freshness = parsed.freshness !== null && typeof parsed.freshness === "object" ? parsed.freshness : {};
		const fresh = freshness as Record<string, unknown>;
		return ok(
			{
				ready: parsed.ready,
				version: string(parsed, "version"),
				minsyncVersion: string(parsed, "minsync_version"),
				indexedSessions: number(fresh, "indexed_sessions") ?? 0,
				indexedTurns: number(fresh, "indexed_turns") ?? 0,
			},
			result,
		);
	}

	async sync(signal?: AbortSignal): Promise<WombatSyncResult> {
		const args = ["sync", "--index", "--json"];
		for (const agent of this.options.agents ?? []) args.push("--agent", agent);
		const result = await this.run(
			args,
			signal,
			this.options.indexTimeoutMs ?? this.options.timeoutMs ?? DEFAULT_INDEX_TIMEOUT_MS,
			true,
		);
		if (!result.ok) return failure(result);
		const parsed = parseObject(result.stdout);
		if (parsed === undefined || number(parsed, "total_sessions") === undefined) {
			return failure({ ...result, ok: false, reason: "invalid-output" });
		}
		const indexed =
			parsed.indexed !== null && typeof parsed.indexed === "object"
				? (parsed.indexed as Record<string, unknown>)
				: undefined;
		return ok(
			{
				discovered: number(parsed, "discovered"),
				processed: number(parsed, "processed"),
				written: number(parsed, "written"),
				skipped: number(parsed, "skipped"),
				deleted: number(parsed, "deleted"),
				failed: number(parsed, "failed"),
				totalSessions: number(parsed, "total_sessions") ?? 0,
				totalMessages: number(parsed, "total_messages") ?? 0,
				...(indexed === undefined ? {} : { chunkCount: number(indexed, "chunkCount") }),
				indexOk: indexed === undefined ? true : indexed.ok !== false,
			},
			result,
		);
	}

	async indexedAgents(signal?: AbortSignal): Promise<WombatAgentsResult> {
		const result = await this.run(
			["sessions", "--json", "--limit", "1000000"],
			signal,
			this.options.timeoutMs ?? DEFAULT_SEARCH_TIMEOUT_MS,
			false,
			AGENT_LIST_MAX_BYTES,
		);
		if (!result.ok) return failure(result);
		const parsed = parseJson(result.stdout);
		if (!Array.isArray(parsed)) return failure({ ...result, ok: false, reason: "invalid-output" });
		const counts = new Map<string, number>();
		for (const row of parsed) {
			const agent = row !== null && typeof row === "object" ? (row as Record<string, unknown>).agent : undefined;
			if (typeof agent !== "string" || !AGENT_ID.test(agent)) continue;
			counts.set(agent, (counts.get(agent) ?? 0) + 1);
		}
		const agents = [...counts].map(([id, sessions]) => ({ id, sessions })).sort((a, b) => b.sessions - a.sessions);
		return { ok: true, agents };
	}

	async grep(
		pattern: string,
		options?: {
			readonly literal?: boolean;
			readonly ignoreCase?: boolean;
			readonly context?: number;
			readonly limit?: number;
			readonly agents?: readonly string[];
			readonly project?: string;
			readonly signal?: AbortSignal;
		},
	): Promise<WombatSearchResult> {
		if (pattern.length === 0) return { ok: true, hits: [], stdout: "", stderr: "", code: 0 };
		const topK = options?.limit ?? 50;
		const agents = options?.agents ?? this.options.agents;
		const wanted = agents !== undefined && agents.length > 1 ? new Set(agents) : undefined;
		const args = [
			"grep",
			"--limit",
			String(wanted === undefined ? topK : Math.min(topK * MULTI_AGENT_OVERFETCH, MAX_SEARCH_LIMIT)),
			...(options?.literal ? ["--literal"] : []),
			...(options?.ignoreCase ? ["--ignore-case"] : []),
			...(options?.context !== undefined && options.context > 0 ? ["--context", String(options.context)] : []),
			...(agents?.length === 1 ? ["--agent", agents[0] as string] : []),
			...(options?.project !== undefined && options.project.length > 0 ? ["--project", options.project] : []),
			"--json",
			"--",
			pattern,
		];
		const result = await this.run(args, options?.signal, this.options.timeoutMs ?? DEFAULT_SEARCH_TIMEOUT_MS);
		if (!result.ok) return failure(result);
		const parsed = parseJson(result.stdout);
		if (!Array.isArray(parsed)) return failure({ ...result, ok: false, reason: "invalid-output" });
		const hits = parsed.map((row, index) => normalizeHit(row, "keyword", index));
		if (hits.some((hit) => hit === undefined)) return failure({ ...result, ok: false, reason: "invalid-output" });
		const kept = (hits as WombatSearchHit[]).filter((hit) => wanted === undefined || wanted.has(hit.agent));
		return {
			ok: true,
			hits: wanted === undefined ? kept : kept.slice(0, topK),
			stdout: result.stdout,
			stderr: result.stderr,
			code: result.code ?? 0,
		};
	}

	async search(mode: WombatSearchMode, query: string, options?: WombatSearchOptions): Promise<WombatSearchResult> {
		if (query.trim().length === 0) return { ok: true, hits: [], stdout: "", stderr: "", code: 0 };
		const topK = options?.topK ?? 20;
		const agents = options?.agents ?? this.options.agents;
		const wanted = agents !== undefined && agents.length > 1 ? new Set(agents) : undefined;
		const args = [
			"search",
			"--mode",
			mode,
			"--limit",
			String(wanted === undefined ? topK : Math.min(topK * MULTI_AGENT_OVERFETCH, MAX_SEARCH_LIMIT)),
			...(agents?.length === 1 ? ["--agent", agents[0] as string] : []),
			"--json",
			query.trim(),
		];
		const result = await this.run(args, options?.signal, this.options.timeoutMs ?? DEFAULT_SEARCH_TIMEOUT_MS);
		if (!result.ok) return failure(result);
		const parsed = parseJson(result.stdout);
		if (!Array.isArray(parsed)) return failure({ ...result, ok: false, reason: "invalid-output" });
		const hits = parsed.map((row, index) => normalizeHit(row, mode, index));
		if (hits.some((hit) => hit === undefined)) return failure({ ...result, ok: false, reason: "invalid-output" });
		const kept = (hits as WombatSearchHit[]).filter((hit) => wanted === undefined || wanted.has(hit.agent));
		return {
			ok: true,
			hits: wanted === undefined ? kept : kept.slice(0, topK),
			stdout: result.stdout,
			stderr: result.stderr,
			code: result.code ?? 0,
		};
	}

	async show(selector: string, options?: WombatShowOptions): Promise<WombatShowResult> {
		const target = selector.trim();
		if (target.length === 0) {
			return failure({ ok: false, reason: "nonzero-exit", stdout: "", stderr: "empty session selector", code: 2 });
		}
		const args = [
			"show",
			...(options?.turn !== undefined && Number.isInteger(options.turn) && options.turn >= 1
				? ["--turn", String(options.turn)]
				: []),
			"--json",
			"--",
			target,
		];
		const result = await this.run(args, options?.signal, this.options.timeoutMs ?? DEFAULT_SEARCH_TIMEOUT_MS);
		if (!result.ok) return failure(result);
		const parsed = parseObject(result.stdout);
		const detail = normalizeSessionDetail(parsed);
		if (detail === undefined) return failure({ ...result, ok: false, reason: "invalid-output" });
		return ok(detail, result);
	}

	private async run(
		args: readonly string[],
		signal: AbortSignal | undefined,
		timeoutMs: number,
		install = false,
		maxBufferBytes?: number,
	): Promise<ProcessResult> {
		const env: NodeJS.ProcessEnv = {};
		for (const [key, value] of Object.entries(process.env)) {
			if (value !== undefined && (Object.hasOwn(SAFE_ENV_KEYS, key) || Object.hasOwn(SAFE_WOMBAT_ENV_KEYS, key)))
				env[key] = value;
		}
		for (const [key, value] of Object.entries(this.options.env ?? {})) {
			if (value === undefined) delete env[key];
			else if (Object.hasOwn(SAFE_ENV_KEYS, key) || Object.hasOwn(SAFE_WOMBAT_ENV_KEYS, key)) env[key] = value;
		}
		for (const embedder of [env.WOMBAT_EMBEDDER, this.options.embedder]) {
			if (embedder !== undefined && REMOTE_EMBEDDER_PREFIXES.some((prefix) => embedder.startsWith(prefix))) {
				return { ok: false, reason: "remote-embedding-rejected", stdout: "", stderr: "", code: null };
			}
		}
		let minSyncArgs: string[] = [];
		if (this.options.minSyncBinary !== undefined) {
			try {
				minSyncArgs = ["--minsync-bin", await this.options.minSyncBinary(install)];
			} catch (error) {
				if (install) {
					return {
						ok: false,
						reason: "minsync-unavailable",
						stdout: "",
						stderr: error instanceof Error ? error.message : String(error),
						code: null,
					};
				}
			}
		}
		const globals = [
			...minSyncArgs,
			...(this.options.embedder === undefined ? [] : ["--embedder", this.options.embedder]),
			...Object.entries(this.options.sources ?? {}).flatMap(([agent, roots]) =>
				roots.flatMap((root) => ["--source", `${agent}=${root}`]),
			),
			...(this.options.dataDir === undefined ? [] : ["--data-dir", this.options.dataDir]),
			...(this.options.configPath === undefined ? [] : ["--config", this.options.configPath]),
			...(this.options.includeSubagents === true ? ["--include-subagents"] : []),
			...(this.options.includeEphemeral === true ? ["--include-ephemeral"] : []),
		];
		const binary = this.options.binaryPath ?? DEFAULT_BINARY;
		const fullArgs = [...globals, ...args];
		const runOptions = maxBufferBytes === undefined ? this.options : { ...this.options, maxBufferBytes };
		const retryDelays = this.options.busyRetryDelaysMs ?? DEFAULT_BUSY_RETRY_DELAYS_MS;
		const deadline = Date.now() + timeoutMs;
		for (let attempt = 0; ; attempt += 1) {
			const remainingMs = Math.max(1, deadline - Date.now());
			const result = await spawnWombat(binary, fullArgs, env, runOptions, signal, remainingMs);
			const delayMs = retryDelays[attempt];
			if (delayMs === undefined || !isSqliteBusyFailure(result) || signal?.aborted === true) {
				return result;
			}
			const leftMs = deadline - Date.now();
			if (leftMs <= 0) return result;
			const waited = await sleepAbortable(Math.min(delayMs, leftMs), signal);
			if (!waited) {
				return { ok: false, reason: "aborted", stdout: result.stdout, stderr: result.stderr, code: null };
			}
		}
	}
}

function isSqliteBusyFailure(result: ProcessResult): boolean {
	return !result.ok && result.reason === "nonzero-exit" && SQLITE_BUSY_PATTERN.test(result.stderr);
}

function sleepAbortable(ms: number, signal: AbortSignal | undefined): Promise<boolean> {
	if (signal?.aborted === true) return Promise.resolve(false);
	if (ms <= 0) return Promise.resolve(true);
	return new Promise((resolve) => {
		const onAbort = (): void => {
			clearTimeout(timer);
			resolve(false);
		};
		const timer = setTimeout(() => {
			signal?.removeEventListener("abort", onAbort);
			resolve(true);
		}, ms);
		signal?.addEventListener("abort", onAbort, { once: true });
	});
}

function spawnWombat(
	binary: string,
	args: readonly string[],
	env: NodeJS.ProcessEnv,
	options: WombatOptions,
	signal: AbortSignal | undefined,
	timeoutMs: number,
): Promise<ProcessResult> {
	return new Promise((resolveResult) => {
		const portable = portableSpawnCommand(binary, args);
		const child = spawn(portable.command, portable.args, {
			env,
			detached: process.platform !== "win32",
			stdio: ["ignore", "pipe", "pipe"],
		});
		let stdout: BoundedOutput = { text: "", bytes: 0, exceeded: false },
			stderr: BoundedOutput = { text: "", bytes: 0, exceeded: false },
			settled = false,
			reason: WombatFailureReason | undefined,
			pipeGuard: ReturnType<typeof setTimeout> | undefined;
		const max = options.maxBufferBytes ?? DEFAULT_MAX_BUFFER_BYTES;
		const finish = (code: number | null): void => {
			if (settled) return;
			settled = true;
			clearTimeout(timer);
			clearTimeout(pipeGuard);
			signal?.removeEventListener("abort", abort);
			resolveResult({
				ok: code === 0 && reason === undefined,
				...(reason === undefined ? (code === 0 ? {} : { reason: "nonzero-exit" as const }) : { reason }),
				stdout: stdout.text,
				stderr: stderr.text,
				code,
			});
		};
		const timer = setTimeout(() => {
			reason = "timeout";
			terminateProcessTree(child, "SIGKILL");
		}, timeoutMs);
		const abort = () => {
			reason ??= "aborted";
			terminateProcessTree(child, "SIGKILL");
		};
		if (signal?.aborted) abort();
		signal?.addEventListener("abort", abort, { once: true });
		child.stdout.setEncoding("utf8");
		child.stderr.setEncoding("utf8");
		child.stdout.on("data", (chunk: string) => {
			stdout = appendOutput(stdout, chunk, max);
			if (stdout.exceeded && reason === undefined) {
				reason = "stdout-too-large";
				terminateProcessTree(child, "SIGKILL");
			}
		});
		child.stderr.on("data", (chunk: string) => {
			stderr = appendOutput(stderr, chunk, max);
			if (stderr.exceeded && reason === undefined) {
				reason = "stderr-too-large";
				terminateProcessTree(child, "SIGKILL");
			}
		});
		child.on("error", (error: NodeJS.ErrnoException) => {
			if (settled) return;
			settled = true;
			clearTimeout(timer);
			clearTimeout(pipeGuard);
			signal?.removeEventListener("abort", abort);
			resolveResult({
				ok: false,
				reason: error.code === "ENOENT" ? "binary-missing" : "spawn-error",
				stdout: stdout.text,
				stderr: "",
				code: null,
			});
		});
		child.on("exit", () => {
			if (settled) return;
			terminateProcessTree(child, "SIGKILL");
			pipeGuard = setTimeout(() => finish(child.exitCode), TREE_KILL_GRACE_MS);
		});
		child.on("close", (code) => finish(code));
	});
}

function parseJson(text: string): unknown {
	try {
		return JSON.parse(text.trim());
	} catch {
		return undefined;
	}
}

function parseObject(text: string): Record<string, unknown> | undefined {
	const value = parseJson(text);
	return value !== null && typeof value === "object" && !Array.isArray(value)
		? (value as Record<string, unknown>)
		: undefined;
}

function normalizeHit(value: unknown, mode: WombatSearchMode, index: number): WombatSearchHit | undefined {
	if (value === null || typeof value !== "object" || Array.isArray(value)) return undefined;
	const row = value as Record<string, unknown>;
	const text = (key: string): string => (typeof row[key] === "string" ? (row[key] as string) : "");
	const chunkId = text("chunk_id") || text("chunkId");
	const snippet = text("snippet") || text("content");
	const sessionId = text("session_id") || text("sessionId");
	const agent = text("agent");
	if (!isSafeOpaqueId(chunkId) || !isSafeOpaqueId(sessionId) || !isSafeOpaqueId(agent) || snippet.length === 0) {
		return undefined;
	}
	const optional = (key: string): string | undefined => {
		const found = text(key);
		return found.length === 0 ? undefined : found;
	};
	return {
		chunkId,
		snippet,
		score: typeof row.score === "number" && Number.isFinite(row.score) ? row.score : 1 / (index + 1),
		mode,
		agent,
		sessionId,
		catalogKey: text("catalog_key") || `${agent}:${sessionId}`,
		title: text("title"),
		cwd: optional("cwd"),
		sourcePath: optional("source_path"),
		startTurn: typeof row.start_turn === "number" ? row.start_turn : undefined,
		endTurn: typeof row.end_turn === "number" ? row.end_turn : undefined,
		startedAt: optional("started_at"),
		endedAt: optional("ended_at"),
	};
}

function normalizeSessionDetail(parsed: Record<string, unknown> | undefined): WombatSessionDetail | undefined {
	if (parsed === undefined) return undefined;
	const rawSession = parsed.session;
	if (rawSession === null || typeof rawSession !== "object" || Array.isArray(rawSession)) return undefined;
	const session = rawSession as Record<string, unknown>;
	const rawTurns = parsed.turns;
	if (!Array.isArray(rawTurns)) return undefined;
	const agent = string(session, "agent") ?? "";
	const sessionId = string(session, "session_id") ?? string(session, "sessionId") ?? "";
	const catalogKey =
		string(session, "catalog_key") ??
		string(session, "catalogKey") ??
		(agent && sessionId ? `${agent}:${sessionId}` : "");
	if (catalogKey.length === 0 || sessionId.length === 0) return undefined;
	const turns: WombatSessionTurn[] = [];
	for (const row of rawTurns) {
		if (row === null || typeof row !== "object" || Array.isArray(row)) continue;
		const turn = row as Record<string, unknown>;
		const turnIndex = number(turn, "turn_index") ?? number(turn, "turnIndex");
		const role = string(turn, "role");
		const text = string(turn, "text");
		if (turnIndex === undefined || role === undefined || text === undefined) continue;
		const timestamp = string(turn, "timestamp");
		turns.push({
			turnIndex,
			role,
			text,
			...(timestamp !== undefined && timestamp.length > 0 ? { timestamp } : {}),
		});
	}
	const cwd = string(session, "cwd");
	const sourcePath = string(session, "source_path") ?? string(session, "sourcePath");
	const startedAt = string(session, "started_at") ?? string(session, "startedAt");
	const endedAt = string(session, "ended_at") ?? string(session, "endedAt");
	return {
		catalogKey,
		agent,
		sessionId,
		title: string(session, "title") ?? "",
		...(cwd !== undefined && cwd.length > 0 ? { cwd } : {}),
		...(sourcePath !== undefined && sourcePath.length > 0 ? { sourcePath } : {}),
		...(startedAt !== undefined && startedAt.length > 0 ? { startedAt } : {}),
		...(endedAt !== undefined && endedAt.length > 0 ? { endedAt } : {}),
		turnCount: number(session, "turn_count") ?? number(session, "turnCount") ?? turns.length,
		turns,
	};
}

function number(value: Record<string, unknown>, key: string): number | undefined {
	return typeof value[key] === "number" && Number.isFinite(value[key]) ? (value[key] as number) : undefined;
}

function string(value: Record<string, unknown>, key: string): string | undefined {
	return typeof value[key] === "string" ? (value[key] as string) : undefined;
}

function ok<T>(data: T, result: ProcessResult): WombatOk<T> {
	return { ok: true, data, stdout: result.stdout, stderr: result.stderr, code: result.code ?? 0 };
}

function failure(result: ProcessResult): WombatFailure {
	return {
		ok: false,
		reason: result.reason ?? "nonzero-exit",
		stdout: result.stdout,
		stderr: boundDiagnosticText(result.stderr),
		code: result.code,
	};
}

function appendOutput(current: BoundedOutput, chunk: string, maxBytes: number): BoundedOutput {
	if (current.exceeded) return current;
	const bytes = Buffer.from(chunk, "utf8");
	const remaining = Math.max(0, maxBytes - current.bytes);
	const prefix = truncateUtf8(chunk, remaining);
	const total = current.bytes + bytes.byteLength;
	return {
		text: current.text + prefix,
		bytes: Math.min(total, maxBytes),
		exceeded: total > maxBytes,
	};
}

function isSafeOpaqueId(value: string): boolean {
	return value.length > 0 && value !== "." && value !== ".." && !/[\\/#\u0000-\u001f\u007f]/u.test(value);
}

function truncateUtf8(value: string, maxBytes: number): string {
	if (Buffer.byteLength(value) <= maxBytes) return value;
	const decoder = new TextDecoder("utf-8", { fatal: true });
	const bytes = Buffer.from(value, "utf8");
	for (let end = Math.min(maxBytes, bytes.length); end >= 0; end -= 1) {
		try {
			return decoder.decode(bytes.subarray(0, end));
		} catch {}
	}
	return "";
}
