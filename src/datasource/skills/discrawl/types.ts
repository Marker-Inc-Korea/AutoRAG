import type { RetrievalOptions } from "../../../retrieval/types.ts";

export type DiscrawlSearchMode = "fts" | "semantic" | "hybrid";

export const ENGLISH_ONLY_EMBEDDING_MODELS: ReadonlySet<string> = new Set([
	"nomic-embed-text",
	"nomic-embed-text:latest",
	"nomic-embed-text-v1",
	"nomic-embed-text-v1.5",
	"all-minilm",
	"all-minilm:latest",
	"mxbai-embed-large",
	"mxbai-embed-large:latest",
]);

export const DEFAULT_DISCRAWL_EMBEDDING_MODEL = "embeddinggemma";
export const DEFAULT_DISCRAWL_EMBEDDING_PROVIDER = "ollama";

export interface DiscrawlEmbeddingRuntime {
	readonly provider: string;
	readonly model: string;
	readonly baseUrl: string;
	readonly dimensions?: number;
	readonly apiKeyEnv?: string;
	readonly apiKeyValue?: string;
	readonly identity?: string;
}

export interface DiscrawlEmbeddingConfigResult {
	readonly configured: boolean;
	readonly rebuildRequired: boolean;
	readonly diagnostic?: string;
}

export interface DiscrawlMetadataInfo {
	readonly embeddingProvider?: string;
	readonly embeddingModel?: string;
	readonly embeddingDimensions?: number;
	readonly embeddingIdentity?: string;
	readonly metadata?: Readonly<Record<string, unknown>>;
}

export interface DiscrawlOptions {
	readonly binaryPath?: string;
	readonly timeoutMs?: number;
	readonly maxBufferBytes?: number;
	readonly configPath?: string;
	readonly root?: string;
	readonly workspacePath?: string;
	readonly guildId?: string;
	readonly embeddingProvider?: string;
	readonly embeddingRuntime?: DiscrawlEmbeddingRuntime | (() => Promise<DiscrawlEmbeddingRuntime | undefined>);
	readonly embeddingModel?: string;
	readonly defaultMode?: DiscrawlSearchMode;
	readonly fullCache?: boolean;
	readonly attachmentTimeoutMs?: number;
	readonly env?: Readonly<Record<string, string | undefined>>;
}

export const DEFAULT_DISCRAWL_BINARY = "discrawl";
export const DEFAULT_DISCRAWL_TIMEOUT_MS = 30_000;
export const DEFAULT_DISCRAWL_MAX_BUFFER_BYTES = 1_048_576;
export const DEFAULT_DISCRAWL_MODE: DiscrawlSearchMode = "hybrid";

export type DiscrawlFailureReason =
	| "binary-missing"
	| "user-token-rejected"
	| "nonzero-exit"
	| "spawn-error"
	| "timeout"
	| "aborted"
	| "stdout-too-large"
	| "stderr-too-large"
	| "invalid-json"
	| "invalid-shape";

export interface DiscrawlFailure {
	readonly ok: false;
	readonly reason: DiscrawlFailureReason;
	readonly stdout: string;
	readonly stderr: string;
	readonly code: number | null;
	readonly violatingKey?: string;
	readonly hits?: readonly unknown[];
}

export interface DiscrawlMessage {
	readonly messageId: string;
	readonly content: string;
	readonly channelId?: string;
	readonly channelName?: string;
	readonly guildId?: string;
	readonly guildName?: string;
	readonly authorName?: string;
	readonly timestamp?: string;
	readonly metadata?: Readonly<Record<string, unknown>>;
}

export interface DiscrawlSearchHit extends DiscrawlMessage {
	readonly score: number;
}

export interface DiscrawlStatusInfo {
	readonly messages: number;
	readonly channels: number;
	readonly guilds: number;
	readonly databasePath?: string;
	readonly metadata?: Readonly<Record<string, unknown>>;
}

export interface DiscrawlDoctorInfo {
	readonly ready: boolean;
	readonly configOk: boolean;
	readonly databaseOk: boolean;
	readonly ftsOk: boolean;
	readonly embeddingsOk: boolean;
	readonly embeddingModel?: string;
	readonly embeddingProvider?: string;
	readonly metadata?: Readonly<Record<string, unknown>>;
}

export interface DiscrawlSyncInfo {
	readonly messages: number;
	readonly guilds?: number;
	readonly channels?: number;
	readonly metadata?: Readonly<Record<string, unknown>>;
}

export interface DiscrawlEmbedInfo {
	readonly processed: number;
	readonly succeeded: number;
	readonly failed: number;
	readonly remainingBacklog: number;
	readonly model?: string;
	readonly provider?: string;
	readonly metadata?: Readonly<Record<string, unknown>>;
}

export interface DiscrawlOk<T> {
	readonly ok: true;
	readonly data: T;
	readonly stdout: string;
	readonly stderr: string;
	readonly code: number;
}

export interface DiscrawlSearchOk {
	readonly ok: true;
	readonly hits: readonly DiscrawlSearchHit[];
	readonly stdout: string;
	readonly stderr: string;
	readonly code: number;
	readonly data: { readonly hits: readonly DiscrawlSearchHit[] };
}

export type DiscrawlDoctorResult = DiscrawlOk<DiscrawlDoctorInfo> | DiscrawlFailure;
export type DiscrawlStatusResult = DiscrawlOk<DiscrawlStatusInfo> | DiscrawlFailure;
export type DiscrawlMetadataResult = DiscrawlOk<DiscrawlMetadataInfo> | DiscrawlFailure;
export type DiscrawlSyncResult = DiscrawlOk<DiscrawlSyncInfo> | DiscrawlFailure;
export type DiscrawlEmbedResult = DiscrawlOk<DiscrawlEmbedInfo> | DiscrawlFailure;
export type DiscrawlSearchResult = DiscrawlSearchOk | DiscrawlFailure;

export interface DiscrawlAttachmentRow {
	readonly attachmentId: string;
	readonly messageId: string;
	readonly guildId: string;
	readonly guildName?: string;
	readonly channelId: string;
	readonly channelName?: string;
	readonly authorName?: string;
	readonly filename: string;
	readonly contentType?: string;
	readonly size: number;
	readonly url?: string;
	readonly proxyUrl?: string;
	readonly mediaPath?: string;
	readonly contentSha256?: string;
	readonly contentSize?: number;
	readonly fetchStatus?: string;
	readonly fetchError?: string;
	readonly fetchedAt?: string;
	readonly createdAt?: string;
}

export interface DiscrawlAttachmentFetchStats {
	readonly attachments: number;
	readonly fetched: number;
	readonly reused: number;
	readonly skipped: number;
	readonly failed: number;
	readonly bytes: number;
}

export type DiscrawlAttachmentListResult = DiscrawlOk<readonly DiscrawlAttachmentRow[]> | DiscrawlFailure;
export type DiscrawlAttachmentFetchResult = DiscrawlOk<DiscrawlAttachmentFetchStats> | DiscrawlFailure;

export type DiscrawlSearchOptions = RetrievalOptions;
