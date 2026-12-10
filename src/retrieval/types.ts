import type { ChangedSourceKeptReason } from "../mirror/changed-source.ts";
export interface RetrievalResult {
	id: string;
	content: string;
	source: string;
	score: number;
	metadata: Record<string, unknown>;
}

export interface RetrievalMethodDescriptor {
	name: string;
	type: "posix" | "vector" | "bm25" | "sparse" | "hybrid" | "visual" | "remote";
	description: string;
	status: "active" | "stub";
	capabilities: string[];
	datasourceId?: string;
	tags?: readonly string[];
}

export interface RetrievalFallbackEvent {
	method: string;
	fallback: string;
	reason: string;
}

export interface RetrievalMissingSource {
	virtualPath: string;
	sourcePath: string;
	code: string;
}

export interface RetrievalSourceMissingEvent {
	method: string;
	missing: readonly RetrievalMissingSource[];
}

export type RetrievalSourceChangeOutcome = "reread" | "unchanged" | "removed" | "kept";

/** Why a changed source kept its mirror text: the reader's reason, or the passage could not be placed. */
export type RetrievalSourceKeptReason = ChangedSourceKeptReason | "unlocated";

export interface RetrievalChangedSource {
	virtualPath: string;
	sourcePath: string;
	outcome: RetrievalSourceChangeOutcome;
	reason?: RetrievalSourceKeptReason;
	error?: string;
}

export interface RetrievalSourceChangedEvent {
	method: string;
	changed: readonly RetrievalChangedSource[];
}

export interface RetrievalOptions {
	topK?: number;
	scope?: string;
	since?: number;
	until?: number;
	filters?: Readonly<Record<string, readonly string[]>>;
	routeOverride?: "local" | "organize" | "extra" | "config";
	rerank?: boolean;
	forRerank?: boolean;
	signal?: AbortSignal;
	onFallback?: (event: RetrievalFallbackEvent) => void;
	onSourceMissing?: (event: RetrievalSourceMissingEvent) => void;
	onSourceChanged?: (event: RetrievalSourceChangedEvent) => void;
}

export interface RetrievalMethod {
	describe(): RetrievalMethodDescriptor;
	retrieve(query: string, options: RetrievalOptions): Promise<RetrievalResult[]>;
}

export type RetrievalDiagnosticCode =
	| "retrieval-method-failed"
	| "retrieval-source-missing"
	| "retrieval-source-changed"
	| "rerank-failed"
	| "time-window-untimed"
	| "time-window-ceiling";

export interface RetrievalUnsearchedSurface {
	surface: string;
	methods: string[];
	reason: string;
}

export interface RetrievalDiagnostic {
	code: RetrievalDiagnosticCode;
	severity: "info" | "warning" | "error";
	message: string;
	source?: string;
	reason?: string;
}

export interface RetrievalWindowReport {
	readonly since?: number;
	readonly until?: number;
	readonly examined: number;
	readonly matched: number;
	readonly untimed: number;
	readonly ceilingHit: boolean;
	readonly fetchDepth: number;
}

export interface RetrievalWithDiagnostics {
	results: Map<string, RetrievalResult[]>;
	diagnostics: RetrievalDiagnostic[];
	window?: RetrievalWindowReport;
	unsearched: RetrievalUnsearchedSurface[];
}
