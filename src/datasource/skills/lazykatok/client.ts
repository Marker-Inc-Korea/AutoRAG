import { spawn } from "node:child_process";
import { buildControlledEnv, setEnvEntry } from "../../../process/controlled-env.ts";
import { portableSpawnCommand } from "../../../process/portable-spawn.ts";
import { TREE_KILL_GRACE_MS, terminateProcessTree } from "../../../process/terminate-tree.ts";
import { lazykatokEmbeddingEnv } from "../../embedding-env.ts";
import type {
	LazykatokChunk,
	LazykatokChunkResult,
	LazykatokContext,
	LazykatokContextResult,
	LazykatokDoctorInfo,
	LazykatokDoctorResult,
	LazykatokFailure,
	LazykatokGrepHit,
	LazykatokGrepOptions,
	LazykatokGrepResult,
	LazykatokIndexInfo,
	LazykatokIndexResult,
	LazykatokOk,
	LazykatokOptions,
	LazykatokParentResult,
	LazykatokSearchHit,
	LazykatokSearchMode,
	LazykatokSearchOptions,
	LazykatokSearchResult,
	LazykatokSyncInfo,
	LazykatokSyncResult,
} from "./types.ts";
import {
	DEFAULT_LAZYKATOK_BINARY,
	DEFAULT_LAZYKATOK_MAX_BUFFER_BYTES,
	DEFAULT_LAZYKATOK_SOURCE,
	DEFAULT_LAZYKATOK_TIMEOUT_MS,
} from "./types.ts";

const SAFE_CLI_ENV_PREFIXES = ["KATOK_", "LAZYKATOK_"] as const;

type ProcessResult = {
	readonly ok: boolean;
	readonly reason?: LazykatokFailure["reason"];
	readonly stdout: string;
	readonly stderr: string;
	readonly code: number | null;
};

type BufferState = {
	readonly text: string;
	readonly bytes: number;
	readonly capped: boolean;
};

type SpawnRequest = {
	readonly options: LazykatokOptions;
	readonly args: readonly string[];
	readonly env: NodeJS.ProcessEnv;
	readonly timeoutMs?: number;
	readonly signal?: AbortSignal;
	readonly cwd?: string;
};

export class LazykatokClient {
	private readonly options: LazykatokOptions;

	constructor(options: LazykatokOptions = {}) {
		this.options = options;
	}

	async doctor(signal?: AbortSignal): Promise<LazykatokDoctorResult> {
		const result = await this.run(["doctor", "--json"], signal, this.interactiveTimeoutMs());
		if (!result.ok) return toFailure(result);
		const parsed = parseJsonObject(result.stdout);
		if (parsed === undefined) return toFailure(result, "invalid-json");
		const data = normalizeDoctor(parsed);
		return data === undefined ? toFailure(result, "invalid-shape") : ok(data, result);
	}

	async sync(signal?: AbortSignal): Promise<LazykatokSyncResult> {
		const result = await this.run(syncArgs(this.options, process.platform), signal, this.syncTimeoutMs());
		if (!result.ok) return toFailure(result);
		const parsed = parseJsonObject(result.stdout);
		if (parsed === undefined) return toFailure(result, "invalid-json");
		const data = normalizeSync(parsed);
		return data === undefined ? toFailure(result, "invalid-shape") : ok(data, result);
	}

	async index(signal?: AbortSignal): Promise<LazykatokIndexResult> {
		const result = await this.run(["index", "--json"], signal, this.syncTimeoutMs(), true);
		if (!result.ok) return toFailure(result);
		const parsed = parseJsonObject(result.stdout);
		if (parsed === undefined) return toFailure(result, "invalid-json");
		const data = normalizeIndex(parsed);
		return data === undefined ? toFailure(result, "invalid-shape") : ok(data, result);
	}

	async search(
		mode: LazykatokSearchMode,
		query: string,
		options?: LazykatokSearchOptions,
	): Promise<LazykatokSearchResult> {
		const args = ["search", mode, query, "--json"];
		if (options?.topK !== undefined) args.push("--limit", String(options.topK));
		const result = await this.run(
			args,
			options?.signal,
			this.interactiveTimeoutMs(),
			mode === "semantic" || mode === "hybrid",
		);
		if (!result.ok) return toFailure(result);
		const parsed = parseJsonValue(result.stdout);
		if (parsed === undefined) return toFailure(result, "invalid-json");
		const hits = normalizeHits(parsed);
		return hits === undefined ? toFailure(result, "invalid-shape") : searchOk(hits, result);
	}

	async grep(pattern: string, options?: LazykatokGrepOptions): Promise<LazykatokGrepResult> {
		const args = ["grep", pattern, "--json"];
		if (options?.literal) args.push("--literal");
		if (options?.ignoreCase) args.push("--ignore-case");
		if (options?.context !== undefined) args.push("--context", String(options.context));
		if (options?.limit !== undefined) args.push("--limit", String(options.limit));
		if (options?.maxPerChunk !== undefined) args.push("--max-per-chunk", String(options.maxPerChunk));
		if (options?.chat) args.push("--chat", options.chat);
		if (options?.chatName) args.push("--chat-name", options.chatName);
		if (options?.sender) args.push("--sender", options.sender);
		if (options?.since) args.push("--since", options.since);
		if (options?.until) args.push("--until", options.until);
		const result = await this.run(args, options?.signal, this.interactiveTimeoutMs());
		if (!result.ok) return toFailure(result);
		const parsed = parseJsonValue(result.stdout);
		if (parsed === undefined) return toFailure(result, "invalid-json");
		const hits = normalizeGrepHits(parsed);
		return hits === undefined ? toFailure(result, "invalid-shape") : ok(hits, result);
	}

	async chunkGet(chunkId: string, signal?: AbortSignal): Promise<LazykatokChunkResult> {
		const result = await this.run(["chunk", "get", chunkId, "--json"], signal, this.interactiveTimeoutMs());
		if (!result.ok) return toFailure(result);
		const parsed = parseJsonObject(result.stdout);
		if (parsed === undefined) return toFailure(result, "invalid-json");
		const data = normalizeChunk(parsed);
		return data === undefined ? toFailure(result, "invalid-shape") : ok(data, result);
	}

	async context(chunkId: string, signal?: AbortSignal): Promise<LazykatokContextResult> {
		const result = await this.run(["chunk", "context", chunkId, "--json"], signal, this.interactiveTimeoutMs());
		if (!result.ok) return toFailure(result);
		const parsed = parseJsonObject(result.stdout);
		if (parsed === undefined) return toFailure(result, "invalid-json");
		const data = normalizeContext(parsed);
		return data === undefined ? toFailure(result, "invalid-shape") : ok(data, result);
	}

	async parent(chunkId: string, signal?: AbortSignal): Promise<LazykatokParentResult> {
		const result = await this.run(["chunk", "parent", chunkId, "--json"], signal, this.interactiveTimeoutMs());
		if (!result.ok) return toFailure(result);
		const parsed = parseJsonValue(result.stdout);
		if (parsed === undefined) return toFailure(result, "invalid-json");
		const data = normalizeParentWindows(parsed);
		return data === undefined ? toFailure(result, "invalid-shape") : ok(data, result);
	}

	private interactiveTimeoutMs(): number {
		return this.options.timeoutMs ?? DEFAULT_LAZYKATOK_TIMEOUT_MS;
	}

	private syncTimeoutMs(): number | undefined {
		return this.options.indexTimeoutMs ?? this.options.timeoutMs;
	}

	private async run(
		args: readonly string[],
		signal: AbortSignal | undefined,
		timeoutMs: number | undefined,
		embeds = false,
	): Promise<ProcessResult> {
		const env = buildControlledEnv({
			configuredEnv: this.options.env,
			allowedPrefixes: SAFE_CLI_ENV_PREFIXES,
		});
		if (embeds && this.options.embeddingEndpoint !== undefined) {
			const unavailable = (stderr: string): ProcessResult => ({
				ok: false,
				reason: "embedding-unavailable",
				stdout: "",
				stderr,
				code: null,
			});
			try {
				const endpoint = await this.options.embeddingEndpoint();
				if (endpoint === undefined) {
					return unavailable(
						"no embedding endpoint is available: start `inl serve` (docs/indexing/embedding-backends.md) or set minSync.embedder to a remote endpoint",
					);
				}
				const shared = lazykatokEmbeddingEnv(endpoint);
				if (shared === undefined) {
					return unavailable(
						"lazykatok embeds through an OpenAI-compatible endpoint only; the configured embedding endpoint speaks TEI",
					);
				}
				for (const key of Object.keys(env)) {
					if (/^(KATOK|LAZYKATOK)_EMBED/iu.test(key)) delete env[key];
				}
				for (const [key, value] of Object.entries(shared)) {
					if (value !== undefined) setEnvEntry(env, key, value);
				}
			} catch (error) {
				return unavailable(error instanceof Error ? error.message : String(error));
			}
		}
		return spawnLazykatok({
			options: this.options,
			args: [...commonArgs(this.options), ...args],
			env,
			timeoutMs,
			signal,
		});
	}
}

function spawnLazykatok(request: SpawnRequest): Promise<ProcessResult> {
	return new Promise((resolve) => {
		const { options, args, env, signal } = request;
		const portable = portableSpawnCommand(
			options.binaryPath ?? DEFAULT_LAZYKATOK_BINARY,
			args,
			process.platform,
			env,
		);
		const child = spawn(portable.command, [...portable.args], {
			env,
			...(request.cwd === undefined ? {} : { cwd: request.cwd }),
			...(portable.windowsVerbatimArguments ? { windowsVerbatimArguments: true } : {}),
			detached: process.platform !== "win32",
			windowsHide: true,
			stdio: ["ignore", "pipe", "pipe"],
		});
		let stdout: BufferState = { text: "", bytes: 0, capped: false };
		let stderr: BufferState = { text: "", bytes: 0, capped: false };
		let settled = false;
		let finalReason: LazykatokFailure["reason"] | undefined;
		let pipeGuard: ReturnType<typeof setTimeout> | undefined;
		const maxBuffer = options.maxBufferBytes ?? DEFAULT_LAZYKATOK_MAX_BUFFER_BYTES;
		const settleWith = (result: ProcessResult): void => {
			if (settled) return;
			settled = true;
			if (timeout !== undefined) clearTimeout(timeout);
			if (pipeGuard !== undefined) clearTimeout(pipeGuard);
			signal?.removeEventListener("abort", abortHandler);
			resolve(result);
		};
		const finish = (code: number | null): void => {
			if (finalReason !== undefined) {
				settleWith({ ok: false, reason: finalReason, stdout: stdout.text, stderr: stderr.text, code });
				return;
			}
			settleWith({
				ok: code === 0,
				reason: code === 0 ? undefined : "nonzero-exit",
				stdout: stdout.text,
				stderr: stderr.text,
				code,
			});
		};
		const timeout =
			request.timeoutMs !== undefined && request.timeoutMs > 0
				? setTimeout(() => {
						finalReason = "timeout";
						terminateProcessTree(child, "SIGKILL");
					}, request.timeoutMs)
				: undefined;
		const abortHandler = (): void => {
			finalReason = "aborted";
			terminateProcessTree(child, "SIGKILL");
		};
		if (signal?.aborted) abortHandler();
		signal?.addEventListener("abort", abortHandler, { once: true });
		child.stdout.setEncoding("utf8");
		child.stderr.setEncoding("utf8");
		child.stdout.on("data", (chunk: string) => {
			stdout = appendBounded(stdout, chunk, maxBuffer);
			if (stdout.capped) {
				finalReason = "stdout-too-large";
				terminateProcessTree(child, "SIGKILL");
			}
		});
		child.stderr.on("data", (chunk: string) => {
			stderr = appendBounded(stderr, chunk, maxBuffer);
			if (stderr.capped) {
				finalReason = "stderr-too-large";
				terminateProcessTree(child, "SIGKILL");
			}
		});
		child.on("error", (error: NodeJS.ErrnoException) => {
			const reason = error.code === "ENOENT" ? "binary-missing" : "spawn-error";
			settleWith({ ok: false, reason, stdout: stdout.text, stderr: describeSpawnFailure(reason), code: null });
		});
		child.on("exit", () => {
			if (settled) return;
			terminateProcessTree(child, "SIGKILL");
			pipeGuard = setTimeout(() => finish(child.exitCode), TREE_KILL_GRACE_MS);
		});
		child.on("close", (code) => {
			finish(code);
		});
	});
}

export function syncArgs(options: LazykatokOptions, platform: NodeJS.Platform = process.platform): readonly string[] {
	const source = options.source ?? (platform === "darwin" ? DEFAULT_LAZYKATOK_SOURCE : undefined);
	return ["sync", ...(source === undefined ? [] : ["--source", source]), "--json"];
}

function commonArgs(options: LazykatokOptions): readonly string[] {
	const args: string[] = [];
	if (options.workspacePath !== undefined) args.push("--data-dir", options.workspacePath);
	if (options.configPath !== undefined) args.push("--config", options.configPath);
	return args;
}

function searchOk(hits: readonly LazykatokSearchHit[], result: ProcessResult): LazykatokSearchResult {
	return { ok: true, hits, data: { hits }, stdout: result.stdout, stderr: result.stderr, code: result.code ?? 0 };
}

function describeSpawnFailure(reason: "binary-missing" | "spawn-error"): string {
	return reason === "binary-missing"
		? "the lazykatok binary could not be found"
		: "the lazykatok binary could not be started";
}

function appendBounded(state: BufferState, chunk: string, maxBytes: number): BufferState {
	const chunkBytes = Buffer.byteLength(chunk);
	const nextBytes = state.bytes + chunkBytes;
	if (nextBytes <= maxBytes) return { text: state.text + chunk, bytes: nextBytes, capped: false };
	const remainingBytes = Math.max(maxBytes - state.bytes, 0);
	return { text: state.text + chunk.slice(0, remainingBytes), bytes: maxBytes, capped: true };
}

function parseJsonValue(stdout: string): unknown {
	const trimmed = stdout.trim();
	if (trimmed.length === 0) return undefined;
	try {
		return JSON.parse(trimmed);
	} catch {
		return undefined;
	}
}

function parseJsonObject(stdout: string): Record<string, unknown> | undefined {
	const parsed = parseJsonValue(stdout);
	if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) return undefined;
	return parsed as Record<string, unknown>;
}

function asRecord(value: unknown): Record<string, unknown> | undefined {
	if (value === null || typeof value !== "object" || Array.isArray(value)) return undefined;
	return value as Record<string, unknown>;
}

function asString(value: unknown): string | undefined {
	return typeof value === "string" ? value : undefined;
}

function asNumber(value: unknown): number | undefined {
	return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function asBoolean(value: unknown): boolean | undefined {
	return typeof value === "boolean" ? value : undefined;
}

function normalizeDoctor(raw: Record<string, unknown>): LazykatokDoctorInfo | undefined {
	const version = asString(raw.version);
	const ready = asBoolean(raw.ready) ?? (asRecord(raw.freshness) === undefined ? undefined : true);
	if (ready === undefined) return undefined;
	const metadata = stripKnown(raw, new Set(["version", "ready"]));
	return { ...(version !== undefined ? { version } : {}), ready, metadata };
}

function normalizeSync(raw: Record<string, unknown>): LazykatokSyncInfo | undefined {
	const synced = asBoolean(raw.synced) ?? (asNumber(raw.total_messages) === undefined ? undefined : true);
	if (synced === undefined || raw.ok === false) return undefined;
	const messageCount = asNumber(raw.messageCount) ?? asNumber(raw.total_messages);
	const metadata = stripKnown(raw, new Set(["synced", "messageCount"]));
	return { synced, ...(messageCount !== undefined ? { messageCount } : {}), metadata };
}

function normalizeIndex(raw: Record<string, unknown>): LazykatokIndexInfo | undefined {
	const chunkCount = asNumber(raw.chunkCount) ?? asNumber(raw.candidate_chunks);
	if (chunkCount === undefined) return undefined;
	const metadata = stripKnown(raw, new Set(["chunkCount", "candidate_chunks", "documents"]));
	return { chunkCount, metadata };
}

function normalizeGrepHits(raw: unknown): readonly LazykatokGrepHit[] | undefined {
	if (!Array.isArray(raw)) return undefined;
	const out: LazykatokGrepHit[] = [];
	for (const entry of raw) {
		const record = asRecord(entry);
		if (record === undefined) return undefined;
		const chunkId = asString(record.chunk_id) ?? asString(record.chunkId);
		const chatId = asString(record.chat_id) ?? asString(record.chatId) ?? "";
		const chatName = asString(record.chat_name) ?? asString(record.chatName) ?? "";
		const senderNickname = asString(record.sender_nickname) ?? asString(record.senderNickname) ?? "";
		const startedAt = asString(record.started_at) ?? asString(record.startedAt) ?? "";
		const endedAt = asString(record.ended_at) ?? asString(record.endedAt) ?? "";
		const lineNumber = asNumber(record.line_number) ?? asNumber(record.lineNumber);
		const lineEnd = asNumber(record.line_end) ?? asNumber(record.lineEnd) ?? lineNumber;
		const matchedLine = asString(record.matched_line) ?? asString(record.matchedLine);
		const snippet = asString(record.snippet);
		if (
			chunkId === undefined ||
			chunkId.length === 0 ||
			lineNumber === undefined ||
			lineEnd === undefined ||
			matchedLine === undefined ||
			snippet === undefined
		) {
			return undefined;
		}
		const contextBefore = Array.isArray(record.context_before)
			? record.context_before.filter((v): v is string => typeof v === "string")
			: [];
		const contextAfter = Array.isArray(record.context_after)
			? record.context_after.filter((v): v is string => typeof v === "string")
			: [];
		const parentChunkIds = Array.isArray(record.parent_chunk_ids)
			? record.parent_chunk_ids.filter((v): v is string => typeof v === "string")
			: [];
		out.push({
			chunkId,
			chatId,
			chatName,
			senderNickname,
			startedAt,
			endedAt,
			lineNumber,
			lineEnd,
			matchedLine,
			snippet,
			contextBefore,
			contextAfter,
			parentChunkIds,
		});
	}
	return out;
}

function normalizeHits(raw: unknown): readonly LazykatokSearchHit[] | undefined {
	const hits = Array.isArray(raw) ? raw : asRecord(raw)?.hits;
	if (!Array.isArray(hits)) return undefined;
	const normalized: LazykatokSearchHit[] = [];
	for (const entry of hits) {
		const record = asRecord(entry);
		if (record === undefined) return undefined;
		const hit = normalizeHit(record);
		if (hit === undefined) return undefined;
		normalized.push(hit);
	}
	return normalized;
}

function chatIdentityMetadata(record: Record<string, unknown>): Readonly<Record<string, unknown>> {
	const chatName = asString(record.chat_name);
	const senderNickname = asString(record.sender_nickname);
	const startedAt = asString(record.started_at);
	const endedAt = asString(record.ended_at);
	return {
		...(chatName !== undefined ? { chatName } : {}),
		...(senderNickname !== undefined ? { senderNickname } : {}),
		...(startedAt !== undefined ? { startedAt } : {}),
		...(endedAt !== undefined ? { endedAt } : {}),
	};
}

function normalizeHit(record: Record<string, unknown>): LazykatokSearchHit | undefined {
	const chunkId = asString(record.chunkId) ?? asString(record.chunk_id);
	const score = asNumber(record.score);
	const content = asString(record.content) ?? asString(record.snippet);
	if (chunkId === undefined || chunkId.length === 0 || score === undefined || content === undefined) return undefined;
	const metadata = stripKnown(record, new Set(["chunkId", "chunk_id", "score", "content", "snippet"]));
	return { chunkId, score, content, metadata: { ...metadata, ...chatIdentityMetadata(record) } };
}

function normalizeChunk(raw: Record<string, unknown>): LazykatokChunk | undefined {
	const chunkId = asString(raw.chunkId) ?? asString(raw.chunk_id) ?? asString(raw.parent_id);
	const content = asString(raw.content) ?? asString(raw.text);
	if (chunkId === undefined || chunkId.length === 0 || content === undefined) return undefined;
	const metadata = stripKnown(raw, new Set(["chunkId", "chunk_id", "parent_id", "content", "text"]));
	return { chunkId, content, metadata: { ...metadata, ...chatIdentityMetadata(raw) } };
}

function normalizeContext(raw: Record<string, unknown>): LazykatokContext | undefined {
	const legacyChunks = raw.chunks;
	if (Array.isArray(legacyChunks)) {
		const chunks = normalizeChunkList(legacyChunks);
		return chunks === undefined ? undefined : { chunks, metadata: stripKnown(raw, new Set(["chunks"])) };
	}
	const target = asRecord(raw.chunk);
	if (target === undefined) return undefined;
	const chunk = normalizeChunk(target);
	if (chunk === undefined) return undefined;
	const before = normalizeChunkList(raw.previous) ?? [];
	const after = normalizeChunkList(raw.next) ?? [];
	return {
		chunks: [...before, chunk, ...after],
		metadata: stripKnown(raw, new Set(["chunk"])),
	};
}

function normalizeChunkList(value: unknown): LazykatokChunk[] | undefined {
	if (!Array.isArray(value)) return undefined;
	const chunks: LazykatokChunk[] = [];
	for (const entry of value) {
		const record = asRecord(entry);
		if (record === undefined) continue;
		const chunk = normalizeChunk(record);
		if (chunk !== undefined) chunks.push(chunk);
	}
	return chunks;
}

function normalizeParentWindows(raw: unknown): readonly LazykatokChunk[] | undefined {
	const windows = normalizeChunkList(raw);
	if (windows !== undefined) return windows;
	const nested = asRecord(raw)?.parent_windows;
	return normalizeChunkList(nested);
}

function stripKnown(raw: Record<string, unknown>, known: ReadonlySet<string>): Readonly<Record<string, unknown>> {
	const metadata: Record<string, unknown> = {};
	for (const [key, value] of Object.entries(raw)) {
		if (!known.has(key)) metadata[key] = value;
	}
	return metadata;
}

function toFailure(result: ProcessResult, reason?: LazykatokFailure["reason"]): LazykatokFailure {
	return {
		ok: false,
		reason: reason ?? result.reason ?? "nonzero-exit",
		stdout: result.stdout,
		stderr: boundDiagnosticText(result.stderr),
		code: result.code,
	};
}

function boundDiagnosticText(value: string): string {
	if (value.length === 0) return "";
	return value.trim().slice(0, 4000);
}

function ok<T>(data: T, result: ProcessResult): LazykatokOk<T> {
	return { ok: true, data, stdout: result.stdout, stderr: result.stderr, code: result.code ?? 0 };
}
