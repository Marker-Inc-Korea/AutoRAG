import type { RetrievalOptions } from "../../../retrieval/types.ts";
import { DEFAULT_CONNECTOR_SYNC_TIMEOUT_MS } from "../../connector-timeouts.ts";
import type { EmbeddingEndpointSource } from "../../embedding-env.ts";

export type LazykatokSearchMode = "semantic" | "keyword" | "hybrid";

export interface LazykatokOptions {
	readonly binaryPath?: string;
	readonly timeoutMs?: number;
	readonly indexTimeoutMs?: number;
	readonly maxBufferBytes?: number;
	readonly workspacePath?: string;
	readonly configPath?: string;
	readonly source?: string;
	readonly env?: Readonly<Record<string, string | undefined>>;
	readonly embeddingEndpoint?: EmbeddingEndpointSource;
}

export const DEFAULT_LAZYKATOK_BINARY = "lazykatok";
export const DEFAULT_LAZYKATOK_TIMEOUT_MS = 60_000;
export const DEFAULT_LAZYKATOK_INDEX_TIMEOUT_MS = DEFAULT_CONNECTOR_SYNC_TIMEOUT_MS;
export const DEFAULT_LAZYKATOK_SOURCE = "macos";
export const DEFAULT_LAZYKATOK_MAX_BUFFER_BYTES = 16 * 1_048_576;
export const DEFAULT_LAZYKATOK_OPTIONS = {
	binaryPath: DEFAULT_LAZYKATOK_BINARY,
	timeoutMs: DEFAULT_LAZYKATOK_TIMEOUT_MS,
	maxBufferBytes: DEFAULT_LAZYKATOK_MAX_BUFFER_BYTES,
} as const;

export type LazykatokFailureReason =
	| "binary-missing"
	| "nonzero-exit"
	| "spawn-error"
	| "timeout"
	| "aborted"
	| "stdout-too-large"
	| "stderr-too-large"
	| "invalid-json"
	| "invalid-shape"
	| "embedding-unavailable";

export interface LazykatokFailure {
	readonly ok: false;
	readonly reason: LazykatokFailureReason;
	readonly stdout: string;
	readonly stderr: string;
	readonly code: number | null;
	readonly hits?: readonly unknown[];
}

export interface LazykatokChunk {
	readonly chunkId: string;
	readonly content: string;
	readonly metadata?: Readonly<Record<string, unknown>>;
}

export interface LazykatokSearchHit {
	readonly chunkId: string;
	readonly score: number;
	readonly content: string;
	readonly metadata?: Readonly<Record<string, unknown>>;
	readonly source?: string;
}
export type LazykatokHit = LazykatokSearchHit;

export interface LazykatokDoctorInfo {
	readonly version?: string;
	readonly ready: boolean;
	readonly metadata?: Readonly<Record<string, unknown>>;
}

export interface LazykatokSyncInfo {
	readonly synced: boolean;
	readonly messageCount?: number;
	readonly metadata?: Readonly<Record<string, unknown>>;
}

export interface LazykatokIndexInfo {
	readonly chunkCount: number;
	readonly metadata?: Readonly<Record<string, unknown>>;
}

export interface LazykatokContext {
	readonly chunks: readonly LazykatokChunk[];
	readonly metadata?: Readonly<Record<string, unknown>>;
}

export interface LazykatokOk<T> {
	readonly ok: true;
	readonly data: T;
	readonly stdout: string;
	readonly stderr: string;
	readonly code: number;
}
export interface LazykatokSearchOk {
	readonly ok: true;
	readonly hits: readonly LazykatokSearchHit[];
	readonly stdout: string;
	readonly stderr: string;
	readonly code: number;
	readonly data: { readonly hits: readonly LazykatokSearchHit[] };
}

export interface LazykatokGrepOptions {
	readonly literal?: boolean;
	readonly ignoreCase?: boolean;
	readonly context?: number;
	readonly limit?: number;
	readonly maxPerChunk?: number;
	readonly chat?: string;
	readonly chatName?: string;
	readonly sender?: string;
	readonly since?: string;
	readonly until?: string;
	readonly signal?: AbortSignal;
}

export interface LazykatokGrepHit {
	readonly chunkId: string;
	readonly chatId: string;
	readonly chatName: string;
	readonly senderNickname: string;
	readonly startedAt: string;
	readonly endedAt: string;
	readonly lineNumber: number;
	readonly lineEnd: number;
	readonly matchedLine: string;
	readonly snippet: string;
	readonly contextBefore: readonly string[];
	readonly contextAfter: readonly string[];
	readonly parentChunkIds: readonly string[];
}

export type LazykatokGrepResult = LazykatokOk<readonly LazykatokGrepHit[]> | LazykatokFailure;

export type LazykatokDoctorResult = LazykatokOk<LazykatokDoctorInfo> | LazykatokFailure;
export type LazykatokSyncResult = LazykatokOk<LazykatokSyncInfo> | LazykatokFailure;
export type LazykatokIndexResult = LazykatokOk<LazykatokIndexInfo> | LazykatokFailure;
export type LazykatokSearchResult = LazykatokSearchOk | LazykatokFailure;
export type LazykatokChunkResult = LazykatokOk<LazykatokChunk> | LazykatokFailure;
export type LazykatokContextResult = LazykatokOk<LazykatokContext> | LazykatokFailure;
export type LazykatokParentResult = LazykatokOk<readonly LazykatokChunk[]> | LazykatokFailure;

export type LazykatokSearchOptions = RetrievalOptions;
