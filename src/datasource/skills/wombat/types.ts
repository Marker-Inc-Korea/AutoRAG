export type WombatSearchMode = "keyword" | "semantic" | "hybrid";

export interface WombatSearchOptions {
	readonly topK?: number;
	readonly agents?: readonly string[];
	readonly signal?: AbortSignal;
}

export interface WombatOptions {
	readonly binaryPath?: string;
	readonly instanceId?: string;
	readonly dataDir?: string;
	readonly configPath?: string;
	readonly agents?: readonly string[];
	readonly sources?: Readonly<Record<string, readonly string[]>>;
	readonly minSyncBinary?: (install: boolean) => Promise<string>;
	readonly embedder?: string;
	readonly includeSubagents?: boolean;
	readonly includeEphemeral?: boolean;
	readonly timeoutMs?: number;
	readonly indexTimeoutMs?: number;
	readonly maxBufferBytes?: number;
	readonly busyRetryDelaysMs?: readonly number[];
	readonly env?: Readonly<Record<string, string | undefined>>;
}

export type WombatFailureReason =
	| "binary-missing"
	| "nonzero-exit"
	| "spawn-error"
	| "timeout"
	| "aborted"
	| "stdout-too-large"
	| "stderr-too-large"
	| "invalid-output"
	| "minsync-unavailable"
	| "remote-embedding-rejected";

export interface WombatFailure {
	readonly ok: false;
	readonly reason: WombatFailureReason;
	readonly stdout: string;
	readonly stderr: string;
	readonly code: number | null;
}

export interface WombatDoctorInfo {
	readonly ready: boolean;
	readonly version?: string;
	readonly minsyncVersion?: string;
	readonly indexedSessions: number;
	readonly indexedTurns: number;
}

export interface WombatSyncInfo {
	readonly discovered?: number;
	readonly processed?: number;
	readonly written?: number;
	readonly skipped?: number;
	readonly deleted?: number;
	readonly failed?: number;
	readonly totalSessions: number;
	readonly totalMessages: number;
	readonly chunkCount?: number;
	readonly indexOk: boolean;
}

export interface WombatSearchHit {
	readonly chunkId: string;
	readonly snippet: string;
	readonly score: number;
	readonly mode: WombatSearchMode;
	readonly agent: string;
	readonly sessionId: string;
	readonly catalogKey: string;
	readonly title: string;
	readonly cwd?: string;
	readonly sourcePath?: string;
	readonly startTurn?: number;
	readonly endTurn?: number;
	readonly startedAt?: string;
	readonly endedAt?: string;
}

export interface WombatOk<T> {
	readonly ok: true;
	readonly data: T;
	readonly stdout: string;
	readonly stderr: string;
	readonly code: number;
}

export interface WombatSearchOk {
	readonly ok: true;
	readonly hits: readonly WombatSearchHit[];
	readonly stdout: string;
	readonly stderr: string;
	readonly code: number;
}

export interface WombatIndexedAgent {
	readonly id: string;
	readonly sessions: number;
}

export interface WombatSessionTurn {
	readonly turnIndex: number;
	readonly role: string;
	readonly text: string;
	readonly timestamp?: string;
}

export interface WombatSessionDetail {
	readonly catalogKey: string;
	readonly agent: string;
	readonly sessionId: string;
	readonly title: string;
	readonly cwd?: string;
	readonly sourcePath?: string;
	readonly startedAt?: string;
	readonly endedAt?: string;
	readonly turnCount: number;
	readonly turns: readonly WombatSessionTurn[];
}

export interface WombatShowOptions {
	readonly turn?: number;
	readonly signal?: AbortSignal;
}

export interface WombatAgentsOk {
	readonly ok: true;
	readonly agents: readonly WombatIndexedAgent[];
}

export type WombatAgentsResult = WombatAgentsOk | WombatFailure;
export type WombatDoctorResult = WombatOk<WombatDoctorInfo> | WombatFailure;
export type WombatSyncResult = WombatOk<WombatSyncInfo> | WombatFailure;
export type WombatSearchResult = WombatSearchOk | WombatFailure;
export type WombatShowResult = WombatOk<WombatSessionDetail> | WombatFailure;
