export interface MinSyncEmbedderConfig {
	readonly id?: string;
	readonly baseUrl?: string;
	readonly apiKeyEnv?: string;
	readonly dimension?: number;
	readonly queryPrefix?: string;
	readonly passagePrefix?: string;
	readonly timeoutMs?: number;
	readonly batchSize?: number;
	readonly maxRetries?: number;
	readonly maxConcurrent?: number;
}

export interface MinSyncSparseConfig {
	readonly id?: string;
	readonly baseUrl?: string;
	readonly batchSize?: number;
	readonly timeoutMs?: number;
	readonly maxRetries?: number;
}

export interface MinSyncBm25Config {
	readonly enabled?: boolean;
	readonly language?: string;
}

export interface MinSyncRetrievers {
	readonly vector?: boolean;
	readonly sparse?: boolean;
	readonly bm25?: boolean;
}

export interface MinSyncChunkerConfig {
	readonly maxChunkSize?: number;
}

export interface MinSyncOptions {
	readonly root: string;
	readonly binaryPath?: string;
	readonly workspacePath?: string;
	readonly autoInstall?: boolean;
	readonly embedder?: MinSyncEmbedderConfig;
	readonly sparse?: MinSyncSparseConfig;
	readonly bm25?: MinSyncBm25Config;
	readonly maxChunkSize?: number;
}

export interface MinSyncSyncProgress {
	readonly processed: number;
	readonly total: number;
}

export interface MinSyncSyncResult {
	readonly ok: boolean;
	readonly synced: number;
	readonly workspacePath: string;
	readonly reason?: string;
	readonly diagnostic?: MinSyncDiagnostic;
	readonly stagingExcluded?: readonly string[];
	readonly stagingFailed?: readonly string[];
	readonly filesFailed?: readonly MinSyncFileFailure[];
}

export interface MinSyncFileFailure {
	readonly path: string;
	readonly stage: string;
	readonly error: string;
}

export type MinSyncDiagnosticCode =
	| "embedder-unavailable"
	| "sync-failed"
	| "minsync-lock-held"
	| "no-hit"
	| "embedding-identity-mismatch"
	| "migration-required";

export interface MinSyncDiagnostic {
	readonly code: MinSyncDiagnosticCode;
	readonly message: string;
	readonly retryable?: boolean;
}

export interface MinSyncQueryHit {
	readonly path: string;
	readonly headingPath?: string;
	readonly score: number;
	readonly text: string;
	readonly docId?: string;
	readonly vectorRank?: number;
	readonly sparseRank?: number;
	readonly bm25Rank?: number;
	readonly vectorScore?: number;
	readonly sparseScore?: number;
	readonly bm25Score?: number;
}
