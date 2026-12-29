import type { ExtensionFactory, SettingsManager } from "@earendil-works/pi-coding-agent";
import type { AutoRAGRefreshOptions, AutoRAGRefreshResult, AutoRAGRefreshStatus } from "../agent/agent.ts";
import type { ScanDuplicateDocumentsDetails } from "../agent/dupey-tool.ts";
import type { PermissionController } from "../agent/permission-gate.ts";
import type { PersistedRefreshProgress } from "../agent/refresh-progress.ts";
import type { RouteModeController } from "../agent/route-mode.ts";
import type { RuntimeStateSnapshot } from "../agent/runtime-status-tool.ts";
import type { SearchProgressTracker } from "../agent/search-progress.ts";
import type { DatasourcePreview } from "../datasource/types.ts";
import type { EmbedderHealth } from "../embedding/embedder.ts";
import type { DatasourceCatalogEntry } from "../retrieval/selection.ts";
import type { RetrievalResult } from "../retrieval/types.ts";

export const TURN_CONTEXT_TYPE = "autorag.turn-context";
export const ERROR_TYPE = "autorag.error";
export const UPDATE_TYPE = "autorag.update";
export const RERANK_FAILED_TYPE = "autorag.rerank-failed";
export const INTERRUPTED_ENTRY = "autorag.interrupted";
export const SOURCES_ENTRY = "autorag.sources";

export interface FolderState {
	readonly path: string;
	readonly available: boolean;
}

export type IndexState =
	| { readonly kind: "never" }
	| { readonly kind: "engine-missing" }
	| { readonly kind: "running"; readonly done?: number; readonly total?: number }
	| { readonly kind: "ready"; readonly files?: number; readonly finishedAt?: number }
	| { readonly kind: "interrupted" }
	| { readonly kind: "failed"; readonly reason?: string };

export interface IndexReading {
	readonly progress: PersistedRefreshProgress | undefined;
	readonly ownerAlive: boolean;
	readonly indexBuilt: boolean;
	readonly engineMissing: boolean;
}

export type Tone = "text" | "muted" | "dim" | "accent" | "success" | "warning" | "error";

export interface IndexLine {
	readonly tone: Tone;
	readonly glyph: string;
	readonly text: string;
	readonly action?: string;
}

export interface SourceLocation {
	readonly lineStart?: number;
	readonly lineEnd?: number;
	readonly pageStart?: number;
	readonly pageEnd?: number;
	readonly startSec?: number;
	readonly endSec?: number;
	readonly section?: string;
	readonly excerpt: string;
}

export interface CitedSourceItem {
	readonly number: number;
	readonly source: string;
	readonly locations: readonly SourceLocation[];
}

export interface AnswerSources {
	readonly question: string;
	readonly cited: readonly CitedSourceItem[];
	readonly checked: readonly string[];
	readonly removed: number;
	readonly unresolved?: number;
	readonly rejected?: readonly string[];
	readonly elapsedMs: number;
}

export interface NoticeDetails {
	readonly title: string;
	readonly reason?: string;
	readonly action?: string;
	readonly raw: string;
	readonly question?: string;
}

export interface InterruptedData {
	readonly question?: string;
}

export interface CitationNumberView {
	peek(source: string): number | undefined;
	readonly nextNumber: number;
}

export interface FindResult {
	readonly results: readonly RetrievalResult[];
	readonly problems: readonly string[];
}

export interface TerminalHost {
	readonly version: string;
	readonly cwd: string;
	readonly configured: boolean;
	readonly configPath?: string;
	readonly settings: SettingsManager;
	readonly progress: SearchProgressTracker;
	readonly routeModes: RouteModeController;
	readonly permissions: PermissionController;
	readonly numbers: CitationNumberView;
	folders(): readonly FolderState[];
	datasources(): readonly DatasourceCatalogEntry[];
	runtimeState(): Promise<RuntimeStateSnapshot>;
	evidenceSource(id: string): string | undefined;
	isCitableFile(path: string): boolean;
	readIndex(): IndexReading;
	embeddingHealth(): Promise<EmbedderHealth>;
	refreshStatus(): Promise<AutoRAGRefreshStatus>;
	refresh(options: AutoRAGRefreshOptions): Promise<AutoRAGRefreshResult>;
	find(query: string, signal: AbortSignal): Promise<FindResult>;
	duplicates(): Promise<ScanDuplicateDocumentsDetails | undefined>;
	previewSource(source: string): Promise<DatasourcePreview | null>;
	openTarget(url: string): void;
	searchRunning(): boolean;
	interrupt(): void;
	queuedQuestions(): readonly string[];
	takeQueuedQuestions(): readonly string[];
	whenIdle(): Promise<void>;
}

export type SelectDialog = (
	title: string,
	options: readonly string[],
	behaviour?: { readonly leaveOnTyping?: boolean },
) => Promise<string | undefined>;

export interface TerminalUi {
	readonly extensions: readonly ExtensionFactory[];
	readonly select: SelectDialog;
	acceptsGlobalKeys(): boolean;
	describeFailure(error: unknown, undeliveredQuestion: string | undefined): NoticeDetails;
	showSources(sources: AnswerSources): void;
	showInterrupted(undeliveredQuestion: string | undefined): void;
	requestWriteAccess(reason: string): Promise<boolean>;
	refreshTitle(): void;
}

export type TerminalUiFactory = (host: TerminalHost) => TerminalUi;
