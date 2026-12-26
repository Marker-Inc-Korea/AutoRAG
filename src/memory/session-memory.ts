import { existsSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { previewWombatArchive } from "../datasource/preview.ts";
import { WombatClient } from "../datasource/skills/wombat/client.ts";
import type {
	WombatSearchHit,
	WombatSearchMode,
	WombatSessionDetail,
	WombatSessionTurn,
} from "../datasource/skills/wombat/types.ts";
import type { DatasourcePreview, DatasourcePreviewOptions } from "../datasource/types.ts";
import { FallbackRetrievalMethod } from "../retrieval/fallback.ts";
import type {
	RetrievalMethod,
	RetrievalMethodDescriptor,
	RetrievalOptions,
	RetrievalResult,
} from "../retrieval/types.ts";

export const PAST_CHATS_SOURCE_PREFIX = "/past_chats";
export const PAST_CHATS_METHOD_PREFIX = "past_chats";
const DEFAULT_AGENT = "dazzi";
const DEFAULT_READ_MAX_CHARS = 24_000;
const DEFAULT_SYNC_DEBOUNCE_MS = 1_500;
const TAGS = ["past-chats", "memory", "sessions"] as const;

export interface SessionMemorySyncOutcome {
	readonly ok: boolean;
	readonly skipped: boolean;
	readonly reason?: string;
	readonly error?: string;
	readonly totalSessions?: number;
	readonly totalMessages?: number;
	readonly chunkCount?: number;
}

export interface SessionMemorySearchOptions {
	readonly mode?: "hybrid" | "keyword";
	readonly topK?: number;
	readonly since?: number;
	readonly until?: number;
	readonly signal?: AbortSignal;
}

export interface SessionMemoryGrepOptions {
	readonly literal?: boolean;
	readonly ignoreCase?: boolean;
	readonly context?: number;
	readonly limit?: number;
	readonly since?: number;
	readonly until?: number;
	readonly signal?: AbortSignal;
}

export interface SessionMemoryReadOptions {
	readonly startTurn?: number;
	readonly endTurn?: number;
	readonly maxChars?: number;
	readonly signal?: AbortSignal;
}

export interface SessionMemoryReadResult {
	readonly ok: boolean;
	readonly session?: WombatSessionDetail;
	readonly turns?: readonly WombatSessionTurn[];
	readonly truncated?: boolean;
	readonly reason?: string;
	readonly error?: string;
}

export interface SessionMemoryService {
	readonly dataDir: string;
	readonly sessionDir: string;
	readonly agent: string;
	syncNow(signal?: AbortSignal): Promise<SessionMemorySyncOutcome>;
	scheduleSync(): void;
	search(query: string, options?: SessionMemorySearchOptions): Promise<RetrievalResult[]>;
	grep(pattern: string, options?: SessionMemoryGrepOptions): Promise<RetrievalResult[]>;
	readSession(selector: string, options?: SessionMemoryReadOptions): Promise<SessionMemoryReadResult>;
	preview?(source: string, options?: DatasourcePreviewOptions): Promise<DatasourcePreview | null>;
	createRetrievalMethods(options?: { readonly semanticSearch?: boolean }): readonly RetrievalMethod[];
}

export interface SessionMemoryServiceDeps {
	readonly sessionDir: string;
	readonly dataDir: string;
	readonly env?: Readonly<Record<string, string | undefined>>;
	readonly semanticSearch?: boolean | (() => boolean);
	readonly agent?: string;
	readonly binaryPath?: string;
	readonly minSyncBinary?: (install: boolean) => Promise<string>;
	readonly syncDebounceMs?: number;
}

export interface SessionMemoryAgentConfig {
	readonly sessionDir?: string;
	readonly dataDir?: string;
	readonly env?: Readonly<Record<string, string | undefined>>;
	readonly semanticSearch?: boolean | (() => boolean);
	readonly agent?: string;
	readonly binaryPath?: string;
	readonly minSyncBinary?: (install: boolean) => Promise<string>;
}

export function isSessionMemoryService(value: unknown): value is SessionMemoryService {
	if (value === null || typeof value !== "object") return false;
	const candidate = value as Partial<SessionMemoryService>;
	return (
		typeof candidate.syncNow === "function" &&
		typeof candidate.scheduleSync === "function" &&
		typeof candidate.search === "function" &&
		typeof candidate.grep === "function" &&
		typeof candidate.readSession === "function" &&
		typeof candidate.createRetrievalMethods === "function"
	);
}

function hasSessionJsonl(dir: string, depth = 0): boolean {
	if (!existsSync(dir)) return false;
	try {
		const entries = readdirSync(dir, { withFileTypes: true });
		for (const entry of entries) {
			if (entry.isFile() && entry.name.endsWith(".jsonl")) return true;
			if (depth < 2 && entry.isDirectory() && hasSessionJsonl(join(dir, entry.name), depth + 1)) return true;
		}
		return false;
	} catch {
		return false;
	}
}

function oneLine(value: string): string {
	return value.replace(/\s+/gu, " ").trim();
}

function parseTimestampMs(raw: string | undefined): number | undefined {
	if (raw === undefined || raw.trim().length === 0) return undefined;
	const parsed = Date.parse(raw);
	return Number.isFinite(parsed) ? parsed : undefined;
}

function matchesTimeWindow(hit: WombatSearchHit, since: number | undefined, until: number | undefined): boolean {
	if (since === undefined && until === undefined) return true;
	const ts = parseTimestampMs(hit.endedAt) ?? parseTimestampMs(hit.startedAt);
	if (ts === undefined) return false;
	if (since !== undefined && ts < since) return false;
	if (until !== undefined && ts > until) return false;
	return true;
}

function formatSessionLabel(hit: WombatSearchHit): string {
	const turns =
		hit.startTurn === undefined
			? undefined
			: hit.endTurn === undefined || hit.endTurn === hit.startTurn
				? `turn ${hit.startTurn}`
				: `turns ${hit.startTurn}-${hit.endTurn}`;
	const parts = [
		oneLine(hit.catalogKey),
		turns,
		hit.startedAt === undefined ? undefined : hit.startedAt.slice(0, 10),
		hit.title.length === 0 ? undefined : oneLine(hit.title),
	].filter((part): part is string => part !== undefined && part.length > 0);
	return `[${parts.join(" | ")}]`;
}

function pastChatChunkSource(chunkId: string): string {
	return `${PAST_CHATS_SOURCE_PREFIX}/chunks/${chunkId}`;
}

export function pastChatSessionSource(catalogKey: string): string {
	return `${PAST_CHATS_SOURCE_PREFIX}/sessions/${catalogKey}`;
}

function mapSearchHit(hit: WombatSearchHit, mode: WombatSearchMode | "grep"): RetrievalResult {
	const publishedAt = parseTimestampMs(hit.startedAt);
	return {
		id: `${PAST_CHATS_METHOD_PREFIX}:${hit.chunkId}`,
		content: `${formatSessionLabel(hit)}\n${hit.snippet}`,
		source: pastChatChunkSource(hit.chunkId),
		score: hit.score,
		metadata: {
			method: `${PAST_CHATS_METHOD_PREFIX}-${mode}`,
			internalMemory: true,
			mode,
			chunkId: hit.chunkId,
			agent: hit.agent,
			sessionId: hit.sessionId,
			sessionKey: hit.catalogKey,
			title: hit.title,
			...(hit.cwd === undefined ? {} : { cwd: hit.cwd }),
			...(hit.sourcePath === undefined ? {} : { sessionPath: hit.sourcePath }),
			...(hit.startTurn === undefined ? {} : { startTurn: hit.startTurn }),
			...(hit.endTurn === undefined ? {} : { endTurn: hit.endTurn }),
			...(hit.startedAt === undefined ? {} : { startedAt: hit.startedAt }),
			...(hit.endedAt === undefined ? {} : { endedAt: hit.endedAt }),
			...(publishedAt === undefined ? {} : { publishedAt }),
		},
	};
}

function matchesPastChatScope(scope: string | undefined): boolean {
	if (scope === undefined || scope.trim().length === 0) return true;
	let normalized = scope.trim().replaceAll("\\", "/");
	while (normalized.endsWith("/")) normalized = normalized.slice(0, -1);
	return normalized === PAST_CHATS_SOURCE_PREFIX || normalized.startsWith(`${PAST_CHATS_SOURCE_PREFIX}/`);
}

class PastChatsRetrievalMethod implements RetrievalMethod {
	private readonly client: WombatClient;
	private readonly dataDir: string;
	private readonly agent: string;
	private readonly mode: WombatSearchMode;
	private readonly throwOnFailure: boolean;

	constructor(client: WombatClient, dataDir: string, agent: string, mode: WombatSearchMode, throwOnFailure: boolean) {
		this.client = client;
		this.dataDir = dataDir;
		this.agent = agent;
		this.mode = mode;
		this.throwOnFailure = throwOnFailure;
	}

	describe(): RetrievalMethodDescriptor {
		return {
			name: `${PAST_CHATS_METHOD_PREFIX}-${this.mode}`,
			type: this.mode === "keyword" ? "bm25" : this.mode === "semantic" ? "vector" : "hybrid",
			description: `${this.mode} retrieval over the user's past conversation memory`,
			status: "active",
			capabilities: ["internal-memory", this.mode, "external-cli", "path-opaque-sources"],
			tags: TAGS,
		};
	}

	async retrieve(query: string, options: RetrievalOptions): Promise<RetrievalResult[]> {
		if (!query.trim()) return [];
		if (!matchesPastChatScope(options.scope)) return [];
		if (!existsSync(join(this.dataDir, "catalog.sqlite3"))) return [];
		const topK = options.topK ?? 10;
		const result = await this.client.search(this.mode, query, {
			topK,
			agents: [this.agent],
			...(options.signal === undefined ? {} : { signal: options.signal }),
		});
		if (!result.ok) {
			if (this.throwOnFailure) {
				throw new Error(result.stderr || `wombat search (${this.mode}) failed: ${result.reason}`);
			}
			return [];
		}
		return result.hits
			.filter((hit) => hit.agent === this.agent && matchesTimeWindow(hit, options.since, options.until))
			.map((hit) => mapSearchHit(hit, this.mode))
			.slice(0, topK);
	}
}

export function createSessionMemoryService(deps: SessionMemoryServiceDeps): SessionMemoryService {
	const agent = deps.agent ?? DEFAULT_AGENT;
	const syncDebounceMs = Math.max(0, deps.syncDebounceMs ?? DEFAULT_SYNC_DEBOUNCE_MS);
	const resolveSemantic = (): boolean =>
		typeof deps.semanticSearch === "function" ? deps.semanticSearch() : (deps.semanticSearch ?? true);
	let inflight: Promise<SessionMemorySyncOutcome> | null = null;
	let pendingResync = false;
	let debounceTimer: ReturnType<typeof setTimeout> | null = null;

	const makeClient = (semantic: boolean): WombatClient =>
		new WombatClient({
			dataDir: deps.dataDir,
			sources: { [agent]: [deps.sessionDir] },
			agents: [agent],
			embedder: semantic ? undefined : "none",
			...(deps.env === undefined ? {} : { env: deps.env }),
			...(deps.binaryPath === undefined ? {} : { binaryPath: deps.binaryPath }),
			...(deps.minSyncBinary === undefined ? {} : { minSyncBinary: deps.minSyncBinary }),
		});

	const runSync = async (signal?: AbortSignal): Promise<SessionMemorySyncOutcome> => {
		if (!hasSessionJsonl(deps.sessionDir)) {
			return { ok: true, skipped: true, reason: "no-sessions" };
		}
		const client = makeClient(resolveSemantic());
		const result = await client.sync(signal);
		if (!result.ok) {
			return {
				ok: false,
				skipped: false,
				reason: result.reason,
				error: result.stderr || result.reason,
			};
		}
		return {
			ok: true,
			skipped: false,
			totalSessions: result.data.totalSessions,
			totalMessages: result.data.totalMessages,
			...(result.data.chunkCount === undefined ? {} : { chunkCount: result.data.chunkCount }),
		};
	};

	const syncNow = (signal?: AbortSignal): Promise<SessionMemorySyncOutcome> => {
		if (debounceTimer !== null) {
			clearTimeout(debounceTimer);
			debounceTimer = null;
		}
		if (inflight !== null) {
			pendingResync = true;
			return inflight;
		}
		const task = runSync(signal).finally(() => {
			inflight = null;
			if (pendingResync) {
				pendingResync = false;
				scheduleSync();
			}
		});
		inflight = task;
		return task;
	};

	const scheduleSync = (): void => {
		if (inflight !== null) {
			pendingResync = true;
			return;
		}
		if (debounceTimer !== null) return;
		if (syncDebounceMs === 0) {
			void syncNow().catch(() => undefined);
			return;
		}
		const timer = setTimeout(() => {
			debounceTimer = null;
			void syncNow().catch(() => undefined);
		}, syncDebounceMs);
		timer.unref?.();
		debounceTimer = timer;
	};

	const search = async (query: string, options: SessionMemorySearchOptions = {}): Promise<RetrievalResult[]> => {
		if (!query.trim()) return [];
		if (!existsSync(join(deps.dataDir, "catalog.sqlite3"))) return [];
		const topK = options.topK ?? 10;
		const semantic = resolveSemantic();
		const requestedMode = options.mode ?? (semantic ? "hybrid" : "keyword");
		const client = makeClient(semantic);
		const runMode = async (mode: WombatSearchMode) =>
			client.search(mode, query, {
				topK,
				agents: [agent],
				...(options.signal === undefined ? {} : { signal: options.signal }),
			});
		let result = await runMode(requestedMode);
		if (!result.ok && requestedMode !== "keyword") {
			result = await runMode("keyword");
		}
		if (!result.ok) return [];
		return result.hits
			.filter((hit) => hit.agent === agent && matchesTimeWindow(hit, options.since, options.until))
			.map((hit) => mapSearchHit(hit, requestedMode))
			.slice(0, topK);
	};

	const grep = async (pattern: string, options: SessionMemoryGrepOptions = {}): Promise<RetrievalResult[]> => {
		if (pattern.length === 0) return [];
		if (!existsSync(join(deps.dataDir, "mirror"))) return [];
		const client = makeClient(false);
		const limit = options.limit ?? 20;
		const result = await client.grep(pattern, {
			...(options.literal === undefined ? {} : { literal: options.literal }),
			...(options.ignoreCase === undefined ? {} : { ignoreCase: options.ignoreCase }),
			...(options.context === undefined ? {} : { context: options.context }),
			limit,
			agents: [agent],
			...(options.signal === undefined ? {} : { signal: options.signal }),
		});
		if (!result.ok) return [];
		return result.hits
			.filter((hit) => hit.agent === agent && matchesTimeWindow(hit, options.since, options.until))
			.map((hit) => mapSearchHit(hit, "grep"))
			.slice(0, limit);
	};

	const readSession = async (
		selector: string,
		options: SessionMemoryReadOptions = {},
	): Promise<SessionMemoryReadResult> => {
		const trimmed = selector.trim();
		if (trimmed.length === 0) return { ok: false, reason: "empty-selector", error: "Session selector is required." };
		if (!existsSync(join(deps.dataDir, "catalog.sqlite3"))) {
			return { ok: false, reason: "not-indexed", error: "No past conversation sessions are indexed yet." };
		}
		const client = makeClient(false);
		const singleTurn =
			options.startTurn !== undefined && options.endTurn !== undefined && options.startTurn === options.endTurn
				? options.startTurn
				: undefined;
		const result = await client.show(trimmed, {
			...(singleTurn === undefined ? {} : { turn: singleTurn }),
			...(options.signal === undefined ? {} : { signal: options.signal }),
		});
		if (!result.ok) {
			return {
				ok: false,
				reason: result.reason,
				error: result.stderr || `Failed to read session "${trimmed}".`,
			};
		}
		const filtered = result.data.turns.filter((turn) => {
			if (options.startTurn !== undefined && turn.turnIndex < options.startTurn) return false;
			if (options.endTurn !== undefined && turn.turnIndex > options.endTurn) return false;
			return true;
		});
		const maxChars = options.maxChars ?? DEFAULT_READ_MAX_CHARS;
		const turns: WombatSessionTurn[] = [];
		let used = 0;
		let truncated = false;
		for (const turn of filtered) {
			const remaining = maxChars - used;
			if (remaining <= 0) {
				truncated = true;
				break;
			}
			if (turn.text.length > remaining) {
				turns.push({ ...turn, text: `${turn.text.slice(0, Math.max(0, remaining - 3))}...` });
				truncated = true;
				break;
			}
			turns.push(turn);
			used += turn.text.length;
		}
		return { ok: true, session: result.data, turns, truncated };
	};

	const preview = async (source: string, options?: DatasourcePreviewOptions): Promise<DatasourcePreview | null> =>
		previewWombatArchive(join(deps.dataDir, "catalog.sqlite3"), source, {
			...options,
			platform: "past_chats",
			platformLabel: "Past Chat",
		});

	const createRetrievalMethods = (options?: { readonly semanticSearch?: boolean }): readonly RetrievalMethod[] => {
		const semantic = options?.semanticSearch ?? resolveSemantic();
		const client = makeClient(semantic);
		const keyword = new PastChatsRetrievalMethod(client, deps.dataDir, agent, "keyword", false);
		if (!semantic) return [keyword];
		const hybrid = new PastChatsRetrievalMethod(client, deps.dataDir, agent, "hybrid", true);
		return [new FallbackRetrievalMethod(hybrid, [keyword])];
	};

	return {
		dataDir: deps.dataDir,
		sessionDir: deps.sessionDir,
		agent,
		syncNow,
		scheduleSync,
		search,
		grep,
		readSession,
		preview,
		createRetrievalMethods,
	};
}
