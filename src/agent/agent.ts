import { randomUUID } from "node:crypto";
import { type Dirent, existsSync, watch as fsWatch, mkdirSync, readdirSync, realpathSync, statSync } from "node:fs";
import { basename, dirname, isAbsolute, join, resolve, sep } from "node:path";
import type { Agent, AgentEvent, AgentMessage, AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import type { Api, ImageContent, Model, TextContent, UserMessage } from "@earendil-works/pi-ai";
import { clampThinkingLevel } from "@earendil-works/pi-ai/compat";
import type { ExtensionAPI, ExtensionFactory } from "@earendil-works/pi-coding-agent";
import { getAgentDir, keyText, SettingsManager } from "@earendil-works/pi-coding-agent";
import { resolveAutoRAGHome } from "../config/home.ts";
import {
	convertAndRelate,
	type FileeCliOptions,
	type FileeConvertRequest,
	listFileeFormats,
	resolveFileeOptions,
} from "../convert/index.ts";
import { mapDatasourceDiagnostics } from "../datasource/diagnostics.ts";
import { type DatasourceRetryOptions, indexWithRetry } from "../datasource/retry.ts";
import { matchesDatasourceScope } from "../datasource/scope.ts";
import type {
	DatasourceIndexResult,
	DatasourcePreview,
	DatasourcePreviewOptions,
	DatasourceSkill,
	SearchFilterSpec,
} from "../datasource/types.ts";
import {
	convertDupeyScanToStoredFamilies,
	DupeyCliError,
	type DupeyCliOptions,
	type DupeyScanFamily,
	type DupeyScanResult,
	lookupVersionFamilyInPayload,
	type RefreshVersionFamiliesResult,
	readWorkspaceVersionFamilies,
	refreshWorkspaceVersionFamilies,
	scanWithDupey,
	selectExactDuplicateExclusions,
	type VersionFamilyLookup,
	WorkspaceVersionFamilyCache,
} from "../dupey/index.ts";
import {
	createEmbedderFromConfig,
	type Embedder,
	type ManagedEmbedder,
	remoteEmbedderFromMinSync,
} from "../embedding/index.ts";
import {
	type CloudFileProbe,
	type CloudRoot,
	cloudScope,
	defaultCloudProbe,
	isPathInside,
} from "../filesystem/cloud-placeholder.ts";
import {
	createCanonicalPathExclusionMatcher,
	isGlobExclusion,
	resolveAllowExcludedToolAccess,
} from "../filesystem/path-exclusions.ts";
import { planSourceRoots, virtualRootMatches } from "../filesystem/source-paths.ts";
import { createFinderTagsClient, type FinderTagsProvider } from "../finder-tags/index.ts";
import {
	createHtMemBackedVectorMethod,
	getHtMemStatus,
	type HtMemConfig,
	HtMemRetrievalMethod,
} from "../htmem/index.ts";
import { DEFAULT_LANGUAGES, type LanguageTag } from "../language.ts";
import {
	DEFAULT_LIGHTFIND_PREFETCH_TOP_K,
	extractLightFindIdfTerms,
	formatLightFindPrefetchSection,
	LightFindClient,
	type LightFindClientOptions,
	type LightFindFailureReason,
	type LightFindIdfHit,
	type LightFindSearchRequest,
	type LightFindSearchResult,
} from "../lightfind/index.ts";
import { applyLtrPatch, type LtrSettings, runAutoTrain } from "../ltr/manager.ts";
import { createLtrScorer } from "../ltr/scorer.ts";
import { trainLtrModel } from "../ltr/trainer.ts";
import { createCheckMemoryTool } from "../memory/check-memory-tool.ts";
import { loadMemoryContext, type MemoryContext, type MemoryContextOptions } from "../memory/context.ts";
import { EVIDENCE_SUPPORT_THRESHOLD, type JudgedEvidenceRecord } from "../memory/judged-evidence.ts";
import { RetrievalMemory } from "../memory/memory.ts";
import { RankingLogStore, RankingRunRecorder, rankingLogPath } from "../memory/ranking-log.ts";
import {
	createSessionMemoryService,
	isSessionMemoryService,
	PAST_CHATS_SOURCE_PREFIX,
	type SessionMemoryAgentConfig,
	type SessionMemoryService,
	type SessionMemorySyncOutcome,
} from "../memory/session-memory.ts";
import { memoryVectorStorePath } from "../memory/similar-queries.ts";
import {
	buildChannels,
	createSendMessageTool,
	type MessagingConfig,
	SEND_MESSAGE_TOOL_NAME,
	type SendApprover,
} from "../messaging/index.ts";
import type { SecretStore } from "../messaging/types.ts";
import { resolveMinSyncBinary } from "../minsync/binary.ts";
import { type MinSyncChannelEntry, retrieveMinSyncChannelUnion } from "../minsync/channel-union.ts";
import { MinSyncRequiredError, minSyncBinaryMissingError } from "../minsync/errors.ts";
import {
	isBm25Enabled,
	isBm25OnlyConfig,
	isSparseDisabled,
	isSparseOnlyEmbedder,
	type MinSyncDiagnostic,
	type MinSyncEmbedderConfig,
	type MinSyncFileFailure,
	MinSyncHybridMethod,
	type MinSyncIndexingTier,
	type MinSyncSyncProgress,
	type MinSyncSyncResult,
	MinSyncVectorMethod,
	type MinSyncVectorMethodOptions,
	minSyncWorkspaceRoot,
	resolveMinSyncRetrieverPlan,
} from "../minsync/index.ts";
import { MinSyncStageError } from "../minsync/stage.ts";
import type { FirstBuildSession } from "../minsync/workspace-lock.ts";
import { cloudFingerprintExclusions, loadCloudFingerprints } from "../mirror/cloud-fingerprints.ts";
import {
	PARSED_MIRROR_SUBDIR,
	type PersistedDuplicateScanWarning,
	type PersistedNeedsOcrWarning,
	readPersistedDuplicateScanWarnings,
	readPersistedNeedsOcrWarnings,
	refreshReadinessPath,
	writeParsedRefreshReadiness,
} from "../mirror/paths.ts";
import { inspectLocalIndexReadiness } from "../mirror/readiness.ts";
import {
	detectMirrorStaleness,
	isPathExcluded,
	MirrorWorkspaceError,
	type ParsedMirrorBatch,
	type ParsedMirrorBatchOutcome,
	type ParsedMirrorDiagnostic,
	type ParsedMirrorSyncOptions,
	type ParsedMirrorSyncResult,
	syncParsedMirrors,
} from "../mirror/sync.ts";
import { AutoRAGRunLogger } from "../observability/run-log.ts";
import { type DefaultParserRegistryOptions, resolveParserOptions } from "../parser/index.ts";
import { resultContextSuffix } from "../retrieval/chunk-location.ts";
import { RetrievalEngine } from "../retrieval/engine.ts";
import { type RecordCut, type RecordCutOptions, recordCutFromOptions } from "../retrieval/record-cut.ts";
import { RetrievalMethodRegistry } from "../retrieval/registry.ts";
import {
	createReranker,
	DECISION_RERANK_PROVIDER,
	DEFAULT_RERANK_TOP_N,
	type Reranker,
	rerankCandidates,
} from "../retrieval/rerank.ts";
import {
	buildRetrievalScopeBindings,
	normalizeVirtualPath,
	type RetrievalScopeBinding,
	resolveRetrievalScope,
} from "../retrieval/scope.ts";
import { type DatasourceCatalogEntry, derivedDatasourceIds } from "../retrieval/selection.ts";
import { describeRetrievalError } from "../retrieval/skip.ts";
import { parseTimeWindow, type TimeWindow } from "../retrieval/time-window.ts";
import type {
	RetrievalDiagnostic,
	RetrievalOptions,
	RetrievalResult,
	RetrievalWindowReport,
} from "../retrieval/types.ts";
import {
	RERANK_FAILED_TYPE,
	type SourceLocation,
	type TerminalHost,
	type TerminalUi,
	type TerminalUiFactory,
	TURN_CONTEXT_TYPE,
} from "../tui/contract.ts";
import { splitSearchPaths } from "../tui/startup.ts";
import { PendingTurn, steerKey, terminalContext, userMessageText } from "../tui/turn-context.ts";
import { executeWebSearch } from "../web/search/index.ts";
import { type ModelNativeSearchAuth, modelNativeAuthFromAgentModel } from "../web/search/model-auth.ts";
import { citedChunkKey, citedChunks, deriveResultsFromAnswer, MAX_EXCERPT_CHARS } from "./answer-citations.ts";
import { ASK_USER_TOOL_NAME, resolveAskUserExtensionPath } from "./ask-user.ts";
import { type AudioParseAgentOptions, resolveAudioParserOptions } from "./audio-parse-runtime.ts";
import { createManageAutomationsTool, MANAGE_AUTOMATIONS_TOOL_NAME } from "./automation-tool.ts";
import { CitationNumbers } from "./citation-numbers.ts";
import { CITATION_RELEVANCE_FLOOR, judgeCitationRelevance } from "./citation-relevance.ts";
import { answerMarkers } from "./citations.ts";
import { createCloudReleaseExtension } from "./cloud-release-extension.ts";
import { ConversationQueries } from "./conversation-queries.ts";
import {
	CONVERT_FILES_TOOL_NAME,
	type ConvertFilesDetails,
	createConvertFilesTool,
	createListFileConversionsTool,
	LIST_FILE_CONVERSIONS_TOOL_NAME,
} from "./convert-tool.ts";
import {
	createLoadDatasourceSkillTool,
	type DatasourceAgentSkill,
	LOAD_DATASOURCE_SKILL_TOOL_NAME,
	toDatasourceAgentSkill,
} from "./datasource-skill.ts";
import {
	createDecisionModels,
	type DecisionModelStatus,
	type DecisionModels,
	DecisionModelUnavailableError,
} from "./decision-model-check.ts";
import { createDiscordRemoteExtension, DISCORD_REMOTE_TOOL_NAMES } from "./discord-remote.ts";
import {
	createScanDuplicateDocumentsTool,
	SCAN_DUPLICATE_DOCUMENTS_TOOL_NAME,
	type ScanDuplicateDocumentsDetails,
	type ScanDuplicateDocumentsOptions,
} from "./dupey-tool.ts";
import { createEmbeddingControls } from "./embedding-controls.ts";
import {
	createWorkspaceMirrorSourceResolver,
	type EvidenceBoardCandidate,
	type EvidenceBoardSnapshot,
	EvidenceBoardTracker,
	type ReadingFocusUpdate,
} from "./evidence-board.ts";
import { type EvidenceJudgment, type EvidenceJudgmentUnit, judgeEvidence } from "./evidence-judgment.ts";
import {
	createLocalFileCitationGuard,
	EvidenceLedger,
	type LedgerEvidenceInput,
	type LookupEvidenceOptions,
} from "./evidence-ledger.ts";
import { EvidenceOriginIndex } from "./evidence-origins.ts";
import { createEvidencePersistence } from "./evidence-persistence.ts";
import { probeExtraLocalHints } from "./extra-local-hint.ts";
import {
	createFinderTagsAssignTool,
	createFinderTagsListTool,
	createFinderTagsSearchTool,
	FINDER_TAGS_ASSIGN_TOOL_NAME,
	FINDER_TAGS_LIST_TOOL_NAME,
	FINDER_TAGS_SEARCH_TOOL_NAME,
} from "./finder-tags-tool.ts";
import {
	createGenerateImageTool,
	GENERATE_IMAGE_TOOL_NAME,
	type ImageGenerationConfig,
	type ImageGenerationProgressEvent,
} from "./image-generation-tool.ts";
import {
	detectPowerSource,
	evaluateIndexSchedule,
	type IndexSchedule,
	type PowerSource,
	type ScheduleDecision,
	validateIndexSchedule,
} from "./index-schedule.ts";
import { createManageIndexingTool, type IndexingScope, MANAGE_INDEXING_TOOL_NAME } from "./indexing-tool.ts";
import { intentOfMessage } from "./intent-tracing.ts";
import { createJevExtension, JEV_TOOL_NAME, type JevJudge, type JevToolOptions } from "./jev-extension.ts";
import { createLightFindSearchTool, LIGHTFIND_SEARCH_TOOL_NAME } from "./lightfind-search-tool.ts";
import { loadLocalAutoRAGModel } from "./local-model.ts";
import { createManageLtrTool, MANAGE_LTR_TOOL_NAME } from "./ltr-tool.ts";
import { loadPackagedSkill, ORGANIZE_SKILL_NAME, type PackagedAgentSkill, SETUP_SKILL_NAME } from "./packaged-skill.ts";
import { createParsedMirrorToolsExtension } from "./parsed-mirror-tools.ts";
import { withAutoIncludedMedia } from "./parser-auto-options.ts";
import {
	createReadPastChatTool,
	createSearchPastChatsTool,
	READ_PAST_CHAT_TOOL_NAME,
	SEARCH_PAST_CHATS_TOOL_NAME,
} from "./past-chats-tool.ts";
import {
	createPermissionGate,
	PermissionController,
	type PermissionGateOptions,
	type PermissionMode,
	WriteApprovals,
} from "./permission-gate.ts";
import {
	ALL_PI_BUILTIN_TOOL_NAMES,
	type AutoRAGInputDisposition,
	type AutoRAGInteractiveInput,
	type AutoRAGInteractiveKey,
	type AutoRAGPiInteractiveRuntime,
	type AutoRAGPiSession,
	createAutoRAGPiInteractiveRuntime,
	createAutoRAGPiSession,
	PI_BUILTIN_TOOL_NAMES,
	resolveSessionPath,
	sendInteractiveFailure,
	toToolDefinition,
} from "./pi-session.ts";
import { PipelinedSync } from "./pipelined-sync.ts";
import {
	createProgressivePrefetchExtension,
	formatLatePrefetchBlocks,
	ProgressivePrefetchQueue,
} from "./progressive-prefetch.ts";
import { createModelDecompositionCompleter, type DecompositionModel, decomposeQuery } from "./query-decomposition.ts";
import {
	type DatasourceCandidate,
	FALLBACK_QUERY_ROUTE,
	type PastSearchHint,
	type QueryRoute,
	routeQuery,
	selectDatasources,
	shouldDecomposeQuery,
	WEB_DATASOURCE_ID,
} from "./query-routing.ts";
import {
	isRefreshOwnerAlive,
	type PersistedRefreshProgress,
	REFRESH_PROGRESS_EVERY,
	type RefreshProgressCounts,
	type RefreshProgressPhase,
	readRefreshProgress,
	updateRefreshProgress,
	writeRefreshProgress,
} from "./refresh-progress.ts";
import type { AutoRAGEvidenceRef, AutoRAGResultsDetails } from "./results.ts";
import { createRouteModeControls, DEFAULT_ROUTE_MODE, type RouteMode, RouteModeController } from "./route-mode.ts";
import {
	createInspectRuntimeStateTool,
	INSPECT_RUNTIME_STATE_TOOL_NAME,
	type RuntimeStateSnapshot,
} from "./runtime-status-tool.ts";
import { type HostContext, resolveHostAppName } from "./runtime-surface.ts";
import { createSearchAllDocumentsTool, SEARCH_ALL_DOCUMENTS_TOOL_NAME } from "./search-all-tool.ts";
import {
	createEmptySearchDocumentsResponse,
	normalizeEntryEvidenceRefs,
	recordStructuredResultsSession,
	type SearchDocumentDiagnostic,
	type SearchDocumentDiagnosticCode,
	type SearchDocumentRetrievalTraceEntry,
	type SearchDocumentRetrievalTraceResult,
	type SearchDocumentsResponse,
	type SearchDocumentsStreamEvent,
} from "./search-documents.ts";
import { createSearchMinSyncDocumentsTool, SEARCH_MINSYNC_DOCUMENTS_TOOL_NAME } from "./search-minsync-tool.ts";
import { createSearchProgressExtension, SearchProgressTracker } from "./search-progress.ts";
import {
	createSingleDatasourceSearchTools,
	type SingleDatasourceToolSpec,
	singleDatasourceToolName,
} from "./search-single-datasource-tool.ts";
import { buildSelfConfigPrompt, rollbackIfBroken, type SelfConfigOptions, snapshotConfigFile } from "./self-config.ts";
import { formatSkillInvocation } from "./skill-invocation.ts";
import {
	buildSubagentsPrompt,
	createSubagentExtension,
	createSubagentTool,
	mutatingSubagentNames,
	normalizeSubagents,
	SUBAGENT_TOOL_NAME,
	type SubagentDefinition,
} from "./subagents.ts";
import { buildSystemPrompt, type SystemPromptConfig } from "./system-prompt.ts";
import { ToolBurstGuard, type ToolBurstGuardOptions } from "./tool-burst-guard.ts";
import { createUserRequestPersistence, UserRequestLog } from "./user-requests.ts";
import { createInspectDocumentVersionsTool, INSPECT_DOCUMENT_VERSIONS_TOOL_NAME } from "./version-history-tool.ts";
import { resolveVisualParseSyncOptions, type VisualParseAgentOptions } from "./visual-parse-runtime.ts";
import {
	createWatchRefresh,
	type WatcherFactory,
	type WatchRefreshHandle,
	type WatchWatcher,
} from "./watch-refresh.ts";
import { createWebFetchTool, WEB_FETCH_TOOL_NAME, type WebFetchToolOptions } from "./web-fetch-tool.ts";
import { createWebSearchTool, WEB_SEARCH_TOOL_NAME, type WebSearchToolOptions } from "./web-search-tool.ts";
import { createManageWombatTool, MANAGE_WOMBAT_TOOL_NAME, type WombatConnectionSnapshot } from "./wombat-tool.ts";
import { createWorkspaceTreeTool, WORKSPACE_TREE_TOOL_NAME } from "./workspace-tree-tool.ts";

const MINSYNC_SYSTEMIC_FAILURE_THRESHOLD = 3;
const MINSYNC_BATCH_FAILURE_LIMIT = 100;
const EMPTY_EXCLUSIONS: readonly string[] = [];

/**
 * Retrieval datasource tools whose executions count toward the per-search
 * tool budget and the run's evidence origins. `bash` is a source-inspection
 * tool, not a search datasource, so it is deliberately excluded from this list.
 */
const SEARCH_TOOLS = [
	SEARCH_MINSYNC_DOCUMENTS_TOOL_NAME,
	SEARCH_ALL_DOCUMENTS_TOOL_NAME,
	LIGHTFIND_SEARCH_TOOL_NAME,
] as const;

/**
 * Safety ceiling on merged evidence when the caller names no `topK`.
 *
 * The merged fan-out is bounded by what the methods themselves returned (each
 * method caps its own fetch), so this only exists to stop a pathological
 * registry from producing an unbounded list. It is deliberately far above a
 * realistic fan-out: a live 16-method run over a personal corpus returned ~112
 * chunks (~26k tokens), which every current model holds comfortably, and
 * truncating below that silently hid evidence the librarian had already paid to
 * retrieve.
 */
const MERGED_EVIDENCE_CEILING = 500;

/** Session key of runs that own no TUI session: the agent instance is the session. */
const UNBOUND_DECISION_SESSION = "unbound";

/** `backend / model` of the decision model that answered a session check. */
function describeDecisionModel(status: DecisionModelStatus): string {
	return [status.backend, status.model].filter((part) => part !== undefined).join(" / ");
}

/** Similar past questions shown to the Jev datasource check; enough for a pattern, small enough for one batch. */
const SIMILAR_PAST_SEARCH_LIMIT = 5;
/** Results listed per similar past question; the best-judged evidence carries its answer. */
const SIMILAR_PAST_RESULT_LIMIT = 4;
/** Evidence cited by one answer is truncated to this many characters when stored in memory. */
const MEMORY_EXCERPT_CHARACTERS = 1_500;

type MemoryEvidenceUnit = EvidenceJudgmentUnit & {
	readonly chunkKey: string;
	readonly record: Omit<JudgedEvidenceRecord, "probability" | "createdAt">;
};

interface PendingEvidenceJudgment {
	readonly judgment: EvidenceJudgment;
	readonly units: readonly MemoryEvidenceUnit[];
}

/**
 * Safety limits for the parsed-mirror refresh. Every field is optional; an
 * omitted field keeps the shipped default.
 */
export interface AutoRAGRefreshLimits {
	/**
	 * Largest share (0–1) of indexed documents one refresh may delete because
	 * their source disappeared; a bigger deletion above 100 documents is
	 * suppressed unless the refresh is forced. Default 0.3.
	 */
	readonly maxDeleteRatio?: number;
	/** Directory entries examined per search root before the walk stops. Default 2,000,000. */
	readonly maxScannedEntries?: number;
	/** Deepest directory level walked below a search root. Default 64. */
	readonly maxDepth?: number;
	/** Retries for a transient per-file I/O error (EMFILE/EBUSY/EIO/ETIMEDOUT) before the file is skipped. Default 3. */
	readonly transientRetries?: number;
	/**
	 * Most cloud-file placeholders (files whose data is not on disk) one refresh batch may download.
	 * Reading a placeholder downloads it; the next one over the budget starts a new batch, so every
	 * placeholder is still read in the same refresh. Default 200.
	 */
	readonly cloudMaxFiles?: number;
	/** Most placeholder bytes one refresh batch may download; a batch's first file is always allowed. Default 536870912 (512 MiB). */
	readonly cloudMaxBytes?: number;
	/** Release a downloaded cloud file again once it is parsed and indexed. Default true. */
	readonly cloudEvictAfterParse?: boolean;
	/**
	 * Retries after a failed release of a downloaded cloud file (`evictUbiquitousItem` can be refused while the
	 * provider still holds the file), waiting 500 ms then 1 s then 2 s. After the last retry the file is left on
	 * disk and `cloud-evict-failed` is reported. `0` tries once. Default 3.
	 */
	readonly cloudEvictRetries?: number;
	/**
	 * When background indexing (auto-refresh, fs watch, `autorag watch`) may run: power (`any`/`ac`),
	 * local-time `windows` (`HH:MM-HH:MM`) and weekdays. Omitted = always.
	 * An explicit `refresh()` call is never gated. See {@link IndexSchedule}.
	 */
	readonly schedule?: IndexSchedule;
}

/**
 * Hard caps on retrieval, baseline prefetch, and the candidate lists handed to
 * the model. Every field is optional: an omitted field keeps the shipped
 * default below, so this only exists to let an operator tighten or widen a
 * specific cap without rebuilding. Values must be positive integers.
 */
export interface AutoRAGRetrievalLimits {
	/** `search_all_documents` merge ceiling when the model omits `topK`. Default 500. */
	readonly mergedEvidenceCeiling?: number;
	/** `search_datasource_*` merge default when the model omits `topK`. Default 20. */
	readonly singleDatasourceTopK?: number;
	/** MinSync semantic retrieval default `topK`. Default 50. */
	readonly minSyncTopK?: number;
	/** MinSync fetch cap when a scope narrows the query. Default 100. */
	readonly minSyncScopedQueryTopK?: number;
	/** Instance scopes listed in one datasource tool description. Default 8. */
	readonly toolDescriptionInstanceScopes?: number;
	/**
	 * Baseline evidence prefetched for the fast answer. Each field's default depends on reranking: with a named rerank
	 * model the pool is wide (the reranker picks the best); without one every source contributes its own top 10.
	 */
	readonly prefetch?: {
		/** MinSync retrieve candidate count. Default 100 with a reranker, else 10. */
		readonly minSyncTopK?: number;
		/** Hits requested from each selected datasource. Default `singleDatasourceTopK` (20) with a reranker, else 10. */
		readonly datasourceTopK?: number;
		/** Max results rendered per baseline section. Default 100. */
		readonly sectionLimit?: number;
	};
	/**
	 * Spread each search's hits across documents instead of cutting by chunk, so one long document cannot take
	 * every slot (PipesHub's FUSION_RECORD_CUT). Off unless `enabled` is true: when on, MinSync and the merger ask
	 * for `depth` x the requested count, a chunk shown earlier in the run is not resent, and each search result
	 * is held to `resultChars` with the budget split fairly across its chunks.
	 */
	readonly recordCut?: RecordCutOptions;
}

/** Ship defaults for every {@link AutoRAGRetrievalLimits} field. */
const DEFAULT_RETRIEVAL_LIMITS = {
	mergedEvidenceCeiling: MERGED_EVIDENCE_CEILING,
	singleDatasourceTopK: 20,
	minSyncTopK: 50,
	minSyncScopedQueryTopK: 100,
	toolDescriptionInstanceScopes: 8,
	sectionLimit: 100,
} as const;

/**
 * Per-source fetch counts for the fast-answer baseline. A reranker picks the best of a wide pool; without one the pool
 * is the answer, so each source (MinSync, every selected datasource) contributes its own top 10 and the prompt
 * stays small. An operator can still widen either side through `limits.prefetch`.
 */
const PREFETCH_TOP_K = {
	reranked: { minSyncTopK: 100, datasourceTopK: DEFAULT_RETRIEVAL_LIMITS.singleDatasourceTopK },
	unranked: { minSyncTopK: 10, datasourceTopK: 10 },
} as const;

type ResolvedRetrievalLimits = {
	readonly mergedEvidenceCeiling: number;
	readonly singleDatasourceTopK: number;
	readonly minSyncTopK: number;
	readonly minSyncScopedQueryTopK: number;
	readonly toolDescriptionInstanceScopes: number;
	readonly prefetch: {
		readonly minSyncTopK: number;
		readonly datasourceTopK: number;
		readonly sectionLimit: number;
	};
	readonly recordCut: RecordCut | undefined;
};

/** What the local branch searches alongside MinSync: Jev's datasource ids and, when selected, the web. */
interface SearchDatasourceChoice {
	readonly datasources: readonly string[];
	readonly web: boolean;
}

/**
 * The datasource check's verdict and the diagnostics that explain it. The check starts before the route is known, so
 * it records nothing itself: the run adds the diagnostics only when it takes the local plan.
 */
interface SearchDatasourcePlan {
	readonly choice: SearchDatasourceChoice;
	readonly diagnostics: readonly SearchDocumentDiagnostic[];
}

/** One prefetched web search: its candidate hits, or the reason it contributed none. */
interface PrefetchedWebSearch {
	readonly results: readonly RetrievalResult[];
	readonly error?: string;
}

function positiveLimit(value: number | undefined, fallback: number, path: string): number {
	if (value === undefined) return fallback;
	if (!Number.isInteger(value) || value <= 0) throw new Error(`${path} must be a positive integer`);
	return value;
}

function validateRefreshLimits(limits: AutoRAGRefreshLimits | undefined): AutoRAGRefreshLimits {
	if (limits === undefined) return {};
	const {
		maxDeleteRatio,
		maxScannedEntries,
		maxDepth,
		transientRetries,
		cloudMaxFiles,
		cloudMaxBytes,
		cloudEvictAfterParse,
		cloudEvictRetries,
		schedule,
	} = limits;
	if (
		maxDeleteRatio !== undefined &&
		!(Number.isFinite(maxDeleteRatio) && maxDeleteRatio >= 0 && maxDeleteRatio <= 1)
	) {
		throw new Error("refresh.maxDeleteRatio must be a number between 0 and 1");
	}
	if (maxScannedEntries !== undefined) positiveLimit(maxScannedEntries, 0, "refresh.maxScannedEntries");
	if (maxDepth !== undefined && (!Number.isInteger(maxDepth) || maxDepth < 0)) {
		throw new Error("refresh.maxDepth must be a non-negative integer");
	}
	if (transientRetries !== undefined && (!Number.isInteger(transientRetries) || transientRetries < 0)) {
		throw new Error("refresh.transientRetries must be a non-negative integer");
	}
	if (cloudMaxFiles !== undefined) positiveLimit(cloudMaxFiles, 0, "refresh.cloudMaxFiles");
	if (cloudMaxBytes !== undefined) positiveLimit(cloudMaxBytes, 0, "refresh.cloudMaxBytes");
	if (cloudEvictAfterParse !== undefined && typeof cloudEvictAfterParse !== "boolean") {
		throw new Error("refresh.cloudEvictAfterParse must be a boolean");
	}
	if (cloudEvictRetries !== undefined && (!Number.isInteger(cloudEvictRetries) || cloudEvictRetries < 0)) {
		throw new Error("refresh.cloudEvictRetries must be a non-negative integer");
	}
	const validatedSchedule = schedule === undefined ? undefined : validateIndexSchedule(schedule);
	return {
		...(validatedSchedule !== undefined ? { schedule: validatedSchedule } : {}),
		...(maxDeleteRatio !== undefined ? { maxDeleteRatio } : {}),
		...(maxScannedEntries !== undefined ? { maxScannedEntries } : {}),
		...(maxDepth !== undefined ? { maxDepth } : {}),
		...(transientRetries !== undefined ? { transientRetries } : {}),
		...(cloudMaxFiles !== undefined ? { cloudMaxFiles } : {}),
		...(cloudMaxBytes !== undefined ? { cloudMaxBytes } : {}),
		...(cloudEvictAfterParse !== undefined ? { cloudEvictAfterParse } : {}),
		...(cloudEvictRetries !== undefined ? { cloudEvictRetries } : {}),
	};
}

function resolveRetrievalLimits(
	limits: AutoRAGRetrievalLimits | undefined,
	reranking: boolean,
): ResolvedRetrievalLimits {
	const prefetch = limits?.prefetch;
	const perSource = reranking ? PREFETCH_TOP_K.reranked : PREFETCH_TOP_K.unranked;
	return {
		mergedEvidenceCeiling: positiveLimit(
			limits?.mergedEvidenceCeiling,
			DEFAULT_RETRIEVAL_LIMITS.mergedEvidenceCeiling,
			"limits.mergedEvidenceCeiling",
		),
		singleDatasourceTopK: positiveLimit(
			limits?.singleDatasourceTopK,
			DEFAULT_RETRIEVAL_LIMITS.singleDatasourceTopK,
			"limits.singleDatasourceTopK",
		),
		minSyncTopK: positiveLimit(limits?.minSyncTopK, DEFAULT_RETRIEVAL_LIMITS.minSyncTopK, "limits.minSyncTopK"),
		minSyncScopedQueryTopK: positiveLimit(
			limits?.minSyncScopedQueryTopK,
			DEFAULT_RETRIEVAL_LIMITS.minSyncScopedQueryTopK,
			"limits.minSyncScopedQueryTopK",
		),
		toolDescriptionInstanceScopes: positiveLimit(
			limits?.toolDescriptionInstanceScopes,
			DEFAULT_RETRIEVAL_LIMITS.toolDescriptionInstanceScopes,
			"limits.toolDescriptionInstanceScopes",
		),
		prefetch: {
			minSyncTopK: positiveLimit(prefetch?.minSyncTopK, perSource.minSyncTopK, "limits.prefetch.minSyncTopK"),
			datasourceTopK: positiveLimit(
				prefetch?.datasourceTopK,
				// A wide pool follows the operator's single-datasource cap; the unranked top 10 does not.
				reranking ? (limits?.singleDatasourceTopK ?? perSource.datasourceTopK) : perSource.datasourceTopK,
				"limits.prefetch.datasourceTopK",
			),
			sectionLimit: positiveLimit(
				prefetch?.sectionLimit,
				DEFAULT_RETRIEVAL_LIMITS.sectionLimit,
				"limits.prefetch.sectionLimit",
			),
		},
		recordCut: recordCutFromOptions(limits?.recordCut),
	};
}

export interface AutoRefreshOptions {
	readonly intervalMs: number;
	readonly immediate?: boolean;
}

/**
 * Methods that `refresh` can selectively run.
 * - Stage 1 (default fast parsing): `parsed` + `minsync` (+ datasources/everything/fsearch).
 * - Stage 2 (opt-in advanced VLM/OCR parsing): `visual` runs on top of the base parsed mirrors, enriching
 *   visually-rich pages (VLM) and scanned/missing-text pages (OCR) into supplementary mirrors and syncing MinSync.
 *   `visual` only runs when explicitly included in `methods` or when `visualParse.enabled` is configured and
 *   `skipVisual` is not set (onboarding passes `methods: ["parsed", "minsync"]` without `"visual"`, or `skipVisual: true`).
 */
export type RefreshMethod = "parsed" | "visual" | "audio" | "minsync" | "datasources" | "lightfind" | "dupey";

/**
 * Progress of a refresh phase that can count its work. `parsed` counts source files
 * (`currentVirtualPath` is the opaque virtual path of the file about to be processed);
 * `minsync` counts files processed by MinSync; `datasources` counts configured datasource skills.
 */
export interface AutoRAGRefreshProgress {
	readonly phase: "parsed" | "minsync" | "datasources";
	/** Items finished so far. Advances by one per item and ends equal to `total`. */
	readonly processed: number;
	readonly total: number;
	readonly currentVirtualPath?: string;
}

export interface AutoRAGRefreshStage1Info {
	readonly stage1Tier: "bm25-only";
	readonly targetTier: MinSyncIndexingTier;
	readonly scanned: number;
	readonly written: number;
	readonly synced: number;
}

export interface AutoRAGRefreshOptions {
	/** Restrict refresh to specific methods. Defaults to all when undefined. */
	readonly methods?: readonly RefreshMethod[];
	/**
	 * Retry sources previously skipped as parser-failed or source-unreadable once, ignoring their
	 * skip records. Unlike `force`, healthy unchanged mirrors are not re-parsed.
	 */
	readonly retrySkipped?: boolean;
	/**
	 * Cancels the refresh. It is checked between files and between phases, and it kills an in-flight parse
	 * worker and the MinSync and datasource child processes. `refresh` then rejects with the signal's
	 * reason and records the run as failed; mirror entries written before the abort are kept.
	 */
	readonly signal?: AbortSignal;
	/** Called while the parse, MinSync and datasource phases run. A throwing callback is ignored; it never fails the refresh. */
	readonly onProgress?: (progress: AutoRAGRefreshProgress) => void;
	/**
	 * Skip Stage 2 (advanced VLM/OCR visual mirror enrichment) for this refresh even when `visualParse` is enabled
	 * in config — used by initial onboarding / fast refresh so Stage 1 finishes quickly before optional Stage 2 runs.
	 */
	readonly skipVisual?: boolean;
	readonly skipAudio?: boolean;
	readonly progressive?: boolean;
	readonly tierOverride?: MinSyncIndexingTier;
	readonly stage1Only?: boolean;
	readonly onStage1Ready?: (info: AutoRAGRefreshStage1Info) => void;
}

export interface AutoRAGMinSyncRefreshResult {
	readonly ok: boolean;
	readonly synced: number;
	readonly reason?: string;
	/** Count of parsed documents excluded from the MinSync index by file name. */
	readonly stagingExcludedCount?: number;
	/** Count of files MinSync skipped in a partial sync; per-file details remain in diagnostics. */
	readonly filesSkippedCount?: number;
	readonly diagnostics?: readonly SearchDocumentDiagnostic[];
}

export interface AutoRAGRefreshResult extends Omit<ParsedMirrorSyncResult, "diagnostics"> {
	readonly diagnostics: readonly SearchDocumentDiagnostic[];
	readonly minsync?: AutoRAGMinSyncRefreshResult;
	readonly datasources?: readonly DatasourceIndexResult[];
	readonly lightfind?: AutoRAGLightFindRefreshResult;
	readonly dupey?: RefreshVersionFamiliesResult;
	readonly tier?: MinSyncIndexingTier;
	readonly staged?: boolean;
	readonly pendingUpgradeTier?: MinSyncIndexingTier;
}

export interface AutoRAGLightFindRefreshResult {
	readonly ok: boolean;
	readonly indexedItems?: number;
	readonly reason?: LightFindFailureReason;
	readonly message?: string;
}

export interface AutoRAGRefreshComponentStatus {
	readonly minsync?: string;
	readonly datasources?: string;
	readonly lightfind?: string;
}

/** Path-opaque snapshot of corpus freshness and the last refresh outcome. */
export interface AutoRAGRefreshStatus {
	readonly state: "idle" | "indexing" | "success" | "failed";
	readonly inFlight: boolean;
	readonly lastStartedAt?: string;
	readonly lastFinishedAt?: string;
	readonly counts?: {
		readonly scanned: number;
		readonly written: number;
		readonly deleted: number;
		readonly skipped: number;
	};
	readonly stale: boolean;
	readonly diagnostics: readonly SearchDocumentDiagnostic[];
	readonly components: AutoRAGRefreshComponentStatus;
	readonly progress?: {
		readonly phase: RefreshProgressPhase;
		readonly sourceFiles?: { readonly total: number };
		readonly parsedCounts?: RefreshProgressCounts;
		readonly minsync?: { readonly synced?: number; readonly total?: number; readonly filesSkipped?: number };
		readonly ownerAlive?: boolean;
	};
	/** Path-free failure summary of the last refresh, if it failed. */
	readonly lastError?: string;
}

export interface AutoRAGWatchRefreshOptions {
	readonly debounceMs?: number;
	readonly force?: boolean;
	readonly maxWatchers?: number;
	/** Replaces the configured `refresh.schedule` for this watcher. */
	readonly schedule?: IndexSchedule;
	/** How often a watcher with a closed schedule re-checks it (default 60000). */
	readonly scheduleRecheckMs?: number;
	/** Injectable watcher factory (defaults to a recursive fs.watch). Primarily for tests. */
	readonly watcherFactory?: WatcherFactory;
}

export type AutoRAGWatchRefreshHandle = WatchRefreshHandle;

interface RefreshState {
	inFlight: boolean;
	lastStartedAt?: string;
	lastFinishedAt?: string;
	lastOutcome: "never" | "success" | "failed";
	counts?: { scanned: number; written: number; deleted: number; skipped: number };
	mirrorDiagnostics: readonly ParsedMirrorDiagnostic[];
	minsync?: MinSyncSyncResult;
	datasources: readonly DatasourceIndexResult[];
	lightfind?: AutoRAGLightFindRefreshResult;
	lastError?: string;
	watchLimited: boolean;
	watchFailed: boolean;
}

/** Thinking level applied per search phase. "off" requests no reasoning. */
export type AutoRAGThinkingLevel = "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max";

/**
 * Per-phase thinking for AutoRAG's two-phase search: the fast phase delivers
 * an immediate first answer with {@link AutoRAGThinkingOptions.fast} thinking
 * (default "minimal"), then the verification phase re-checks and finalizes with
 * {@link AutoRAGThinkingOptions.final} thinking (default "high").
 */
export interface AutoRAGThinkingOptions {
	/** Thinking level for the immediate first answer. Default "minimal": some hosted models reject "off". */
	readonly fast?: AutoRAGThinkingLevel;
	/** Thinking level for the verification/finalization phase. Default "high". */
	readonly final?: AutoRAGThinkingLevel;
}

export interface AutoRAGAgentOptions {
	model?: Model<Api>;
	apiKey?: string;
	providerApiKeys?: Readonly<Record<string, string>>;
	searchPaths: string[];
	languages?: readonly LanguageTag[];
	memoryPath?: string;
	workspacePath?: string;
	tools?: AgentTool[];
	minSync?: Omit<MinSyncVectorMethodOptions, "root">;
	htmem?: HtMemConfig;
	lightfind?: Omit<LightFindClientOptions, "root" | "folders"> | false;
	/**
	 * Internet web tools (`web_search` + `web_fetch`), ported from oh-my-pi's
	 * provider-chain web module. Default enabled and credential-free: the
	 * chain leads with providers that need no user-issued key — model-native
	 * search reusing the agent's own model credentials (Gemini grounding,
	 * Anthropic/OpenAI/xAI web_search), Parallel's keyless MCP, and the
	 * DuckDuckGo HTML form — then the anonymous Perplexity ask endpoint and
	 * the other scraped engines with headless-browser escalation for bot
	 * challenges. A self-hosted
	 * SEARXNG_ENDPOINT is the only env-gated option. `false` disables both
	 * tools. The `fetch` sub-option tunes or disables `web_fetch` alone.
	 */
	webSearch?: (WebSearchToolOptions & { fetch?: WebFetchToolOptions | false }) | false;
	/**
	 * Outbound channels for the `send_message` tool (chats, channels, email). Absent or without channels leaves the
	 * tool out. Secrets are read from the named environment variables at send time; the user approves each send
	 * unless the permission mode is `full`.
	 */
	messaging?: MessagingConfig;
	/** Where `send_message` channels keep their logins (the Gmail login). Absent means the OS's protected store. */
	messagingSecrets?: SecretStore;
	/**
	 * How the host puts a `send_message` draft to the person where the terminal dialog is not the way: a prompt in
	 * `autorag search`, an elicitation through an MCP client, a card in the desktop app. Used instead of the dialog, and
	 * the only way a session with no terminal UI can send at all. It must show the whole text. Without it and without a
	 * terminal UI nobody can be asked, so the send is refused.
	 */
	approveSend?: SendApprover;
	/**
	 * Post-merge reranking, opt-in: it runs only when a rerank `model` is named. A block without a model is treated as
	 * off and reported once as a `rerank-disabled` diagnostic; absent or `false` is off. With reranking off the fast
	 * answer's baseline keeps each source's own top 10 (see {@link AutoRAGRetrievalLimits.prefetch}). A configured
	 * but unavailable reranker is reported as a diagnostic and the merged order is preserved.
	 */
	rerank?: RerankAgentOptions | false;
	autoRefresh?: AutoRefreshOptions;
	parserOptions?: DefaultParserRegistryOptions;
	/**
	 * Opt-in visual-rich page gating (Bivia/Jev vision decision model) + VLM/OCR supplementary mirror extraction.
	 * Absent or `false` leaves parsing text-only.
	 */
	visualParse?: VisualParseAgentOptions | false;
	audioParse?: AudioParseAgentOptions | false;
	imageGeneration?: ImageGenerationConfig | false;
	dupey?: DupeyCliOptions | false;
	/**
	 * Cloud placeholder probe. Omitted, the platform probe is used (macOS and Windows). A programmatic seam for
	 * hosts and tests that need to stand in for this machine's cloud and network roots.
	 */
	cloudProbe?: CloudFileProbe;
	/**
	 * Filee command line behind `convert_files` and `list_file_conversions`.
	 * `false` leaves both tools out. The duplicate-family check on converted
	 * copies follows `dupey`.
	 */
	filee?: FileeCliOptions | false;
	/**
	 * Jev, the decision model (typed questions in, calibrated probabilities
	 * out). It is required: before the fast answer the two-phase search asks
	 * it which branch handles the question (local search, file organization,
	 * an extra task, or — in a local host — its own configuration) and whether
	 * to decompose it; after the fast answer, whether verification is needed.
	 * It also judges citations and evidence, drives the `auto` permission
	 * gate, and backs the `jev` tool.
	 *
	 * The first question of every session probes it and fails with
	 * `DecisionModelUnavailableError` (code `decision-model-unavailable`) when
	 * it cannot answer. Omitted, the backend is resolved from the environment
	 * (the first credential present); `false` is rejected.
	 */
	jev?: JevToolOptions;
	/**
	 * The embedder shared by memory and the datasources. Omitted, it is built from `minSync.embedder`: a
	 * configured remote endpoint, else the `inl serve` daemon, else MinSync's in-process engine.
	 * `refresh` brings it up (starting the daemon when none runs); a search only reads from it.
	 */
	embedder?: ManagedEmbedder;
	/**
	 * Embedder used to find similar past questions in memory (semantic half of
	 * the hybrid search). Defaults to the shared {@link AutoRAGAgentOptions.embedder}; `false` keeps
	 * memory search keyword-only.
	 */
	memoryEmbedder?: Embedder | false;
	/**
	 * Learning-to-rank training log beside the memory file (`<memoryPath>.ranking.db`): every finished search run's
	 * candidate pool, serve-time per-channel ranks and scores, what the model was shown, and the outcome labels.
	 * Local only; chunk text is never stored. Default on; `false` stops logging. See docs/retrieval/learning-to-rank.md.
	 */
	rankingLog?: boolean;
	/**
	 * Opt-in learning-to-rank reorder of the baseline: after the baseline reranker, a trained XGBoost model picks the
	 * order the model reads the candidates in. `enabled` defaults to false; `model` is a model id or `latest` (the
	 * newest model that passed its holdout gate). Needs the ranking log. See docs/retrieval/learning-to-rank.md.
	 */
	ltr?: {
		readonly enabled?: boolean;
		readonly model?: string;
		/** Retrain by itself once the log has grown; see `autorag ltr auto-train`. */
		readonly autoTrain?: { readonly enabled?: boolean; readonly minNewRuns?: number };
		/**
		 * Saves a settings change made through the `manage_ltr` tool (the CLI writes the `ltr` block of the config
		 * file). Without it the tool can train and report but cannot change settings.
		 */
		readonly persist?: (settings: LtrSettings) => void;
	};
	/**
	 * Agent self-configuration. When set, Jev gains a `config` branch for
	 * questions about AutoRAG's own settings: the turn skips the fast answer,
	 * receives the full `autorag-setup` skill, edits `configPath` with the pi
	 * tools, and reports what it changed as its final message.
	 */
	selfConfig?: SelfConfigOptions;
	hostContext?: HostContext;
	hostStateProvider?: () =>
		| Promise<Readonly<Record<string, unknown>> | undefined>
		| Readonly<Record<string, unknown>>
		| undefined;
	/**
	 * Override for the packaged `organize` skill file that the Jev `organize`
	 * branch loads into its turn; defaults to the packaged skill. Present for a
	 * host that ships its own organize rules, and for tests.
	 */
	organizeSkillPath?: string;
	/**
	 * Question decomposition used by the Jev query pipeline. `model` (with its
	 * `apiKey`) is the LLM that splits one question into at most five search
	 * queries; omitted, the search session's own model decomposes. The CLI
	 * resolves its configured or default model (`openrouter/qwen/qwen3.7-flash`).
	 */
	queryDecomposition?: { readonly model?: Model<Api>; readonly apiKey?: string };
	excludeExactDuplicates?: boolean;
	exactDuplicateMode?: "dupey" | "single-parse";
	excludePaths?: readonly string[];
	allowExcludedToolAccess?: boolean;
	indexing?: {
		readonly persist?: (scope: IndexingScope) => void;
		readonly reservedExclusions?: readonly string[];
	};
	wombatConfig?: {
		readonly connections?: readonly WombatConnectionSnapshot[];
		readonly read?: () => readonly WombatConnectionSnapshot[];
		readonly persist?: (next: WombatConnectionSnapshot) => WombatConnectionSnapshot;
	};
	/**
	 * Hard caps on retrieval, baseline prefetch, and model-facing candidate
	 * lists. Omitted fields keep their shipped defaults — see
	 * {@link AutoRAGRetrievalLimits}. Values must be positive integers.
	 */
	limits?: AutoRAGRetrievalLimits;
	/** Parsed-mirror refresh limits and retry tuning. See {@link AutoRAGRefreshLimits}. */
	refresh?: AutoRAGRefreshLimits;
	datasourceSkills?: readonly DatasourceSkill[];
	pastChatsMemory?: SessionMemoryService | SessionMemoryAgentConfig | false;
	/**
	 * Retry/backoff for datasource `index()` during refresh: 2 retries with
	 * jittered exponential backoff by default, applied only to failures the
	 * skill marks retryable. `maxRetries: 0` disables retrying.
	 */
	datasourceRetry?: DatasourceRetryOptions;
	/** Non-fatal diagnostics from config/agent construction (e.g. skipped unknown datasources). */
	startupDiagnostics?: readonly SearchDocumentDiagnostic[];
	/**
	 * Runaway-loop guard: the run is aborted when one tool is called `maxCalls`
	 * times within `windowMs` (default 60 calls in 60 s). `false` disables it.
	 * There is no limit on a run's duration or its total number of tool calls.
	 */
	toolCallBurstGuard?: ToolBurstGuardOptions | false;
	/**
	 * Control the interactive (TUI) session from Discord through the
	 * `pi-discord-remote` extension: a session channel is created on launch, and
	 * allowed users' messages run as questions; the final answer is posted back. Needs `~/.pi/agent/pi-discord-remote/config.json` (or
	 * `DISCORD_TOKEN` + `DISCORD_GUILD_ID`).
	 * Default false.
	 */
	discordRemote?: boolean;
	/** Per-phase thinking levels for the two-phase (fast → verification) search. */
	thinking?: AutoRAGThinkingOptions;
	/** pi agent directory for auth/models/extensions. Defaults to ~/.pi/agent. */
	piAgentDir?: string;
	/** Optional persistent pi session directory. */
	piSessionDir?: string;
	/** Persist one pi session transcript per AutoRAG search. Defaults true. */
	persistPiSessions?: boolean;
	/**
	 * Best-effort provider for an interactive-only startup notice (e.g. a newer
	 * AutoRAG release). Resolves to the notice text or `undefined`; never fails
	 * a launch.
	 */
	updateNotice?: () => Promise<string | undefined>;
	welcomeVersion?: string;
	unavailableSearchPaths?: readonly string[];
	/** Extension entry files (installed pi packages) loaded into the interactive session. */
	piExtensionPaths?: readonly string[];
	/** Flag values for the flags those extensions register. */
	piExtensionFlags?: Readonly<Record<string, string | boolean>>;
	/**
	 * Load the `@llblab/pi-telegram` bridge into the interactive session so a
	 * paired Telegram chat can start, steer, and read answers from it. The
	 * bridge adds `/telegram-setup` and `/telegram-connect`; its bot token and
	 * owner pairing live in pi's `telegram.json`, never in AutoRAG config.
	 */
	telegram?: boolean;
	/**
	 * Disk permission mode for the agent. `readonly` enforces OS-level read-only disk access for `bash`
	 * (outside a dedicated session scratch directory) and blocks write/edit/mutating tools; `full` (the
	 * programmatic default) allows unrestricted reads and writes. No decision model (Jev) is consulted.
	 * See {@link PermissionMode}.
	 */
	permissionMode?: PermissionMode;
	/** Share one controller (mode) with a host that switches modes itself. Wins over `permissionMode`. */
	permissionController?: PermissionController;
	finderTagsProvider?: FinderTagsProvider;
	/**
	 * Specialists the host runs in its own process (a PDF editor, a spreadsheet builder, …). They are offered to
	 * the model through one `subagent` tool (pi's subagent contract: single / parallel `tasks` / `chain`) and a
	 * `## Subagents` prompt section, both stable across turns. Subagents with `mutatesFiles` are blocked in
	 * `readonly` mode. None by default: the prompt and tools stay as they are. See {@link SubagentDefinition}.
	 */
	subagents?: readonly SubagentDefinition[];
	/**
	 * Initial route mode for the agent: `auto` (default, Jev chooses the route) or an explicit
	 * branch (`local`, `organize`, `extra`, `config`) that skips Jev's Turn-1 branch classification.
	 * In interactive TUI sessions, `Ctrl+P` and `/mode` switch this live.
	 */
	routeMode?: RouteMode;
	routeModeController?: RouteModeController;
	parallelFastPhase?: { readonly toolCap?: number } | boolean;
	remotePrefetchGraceMs?: number;
}

/** Post-merge reranking options. Mirrors the CLI `RerankConfig` (secrets via env). */
export interface RerankAgentOptions {
	/** Provider id. @default "openrouter" */
	provider?: string;
	/** Wire model id. Required: reranking runs only when a model is named; there is no default. */
	model?: string;
	/** API key. Prefer `apiKeyEnv`; this is a programmatic seam. Not used by the `dazzi` provider. */
	apiKey?: string;
	/** Environment variable holding the provider API key. Not used by the `dazzi` provider, which uses the `/login` credential. */
	apiKeyEnv?: string;
	/** Override the provider base URL. */
	baseUrl?: string;
	/** Return only the top N merged results. */
	topN?: number;
	/** Per-request timeout in milliseconds. */
	timeoutMs?: number;
}

export interface AutoRAGSearchSession {
	readonly agent: Agent;
	readonly piSession?: AutoRAGPiSession["session"];
	prompt(text: string, display?: { readonly question?: string }): Promise<void>;
	abort(): Promise<void> | void;
	dispose(): void | Promise<void>;
}

export interface AutoRAGInteractiveOptions {
	readonly terminal?: TerminalUiFactory;
	readonly sessionPath?: string;
	readonly continueRecent?: boolean;
	readonly openTarget?: (url: string) => void;
}

interface TerminalTurn {
	readonly question: string;
	readonly checked: Map<string, string>;
	readonly reads: Map<string, string>;
	readonly left: AbortController;
	asked: boolean;
	delivered: boolean;
	answered: boolean;
	stoppedWhileStreaming: boolean;
	writeAccess?: Promise<boolean>;
}

const DISCARDED_EVIDENCE_ID = "e0";
const TERMINAL_FIND_LIMIT = 20;
const WORKSPACE_STATE_DIRS: readonly string[] = [".autorag", ".minsync"];

class ObservedEvidenceLedger extends EvidenceLedger {
	private readonly onSource: (source: string) => boolean;

	constructor(onSource: (source: string) => boolean) {
		super();
		this.onSource = onSource;
	}

	override register(input: LedgerEvidenceInput): string {
		if (!this.onSource(input.source)) return DISCARDED_EVIDENCE_ID;
		return super.register(input);
	}
}

export class AutoRAGAgent {
	private readonly innerAgent: {
		readonly state: {
			systemPrompt: string;
			tools: readonly { name: string }[];
			messages: AgentMessage[];
		};
		readonly transformContext: (messages: AgentMessage[]) => Promise<AgentMessage[]>;
	};
	private readonly tools: readonly AgentTool[];
	/** Static SEARCH_TOOLS plus the generated per-datasource tool names. */
	private readonly searchToolNames: ReadonlySet<string>;
	private readonly configuredModel: Model<Api> | undefined;
	private readonly apiKey: string | undefined;
	private readonly providerApiKeys: Readonly<Record<string, string>> | undefined;
	private readonly listeners = new Set<Parameters<Agent["subscribe"]>[0]>();
	private activeSession: AutoRAGSearchSession | undefined;
	private readonly memory: RetrievalMemory;
	private readonly pastChatsMemory: SessionMemoryService | undefined;
	private readonly runLogger: AutoRAGRunLogger;
	private lastQuery: string | undefined;
	/** What the user has said in this conversation; Jev's permission gate judges file changes against it. */
	private readonly userRequests = new UserRequestLog();
	private lastSessionId: string | undefined;
	private activeRun = false;
	/**
	 * Steering state of the running search. A TUI query runs detached from pi's
	 * input loop (pi reads the next input only after its input handler returns),
	 * so input typed meanwhile steers this run (Enter) or waits behind it
	 * (Alt+Enter), the way pi steers its own turns. {@link steer} feeds the same
	 * state for `searchDocuments()` / `searchDocumentsStream()` callers.
	 */
	private readonly interactive: {
		/** The detached TUI search in flight, if any. */
		run: Promise<void> | undefined;
		/** Queries asked in order once the running search answers: Alt+Enter follow-ups, unanswered steers. */
		readonly followUps: string[];
		/** Steers this run received; any steer forces verification and is restated to it. */
		readonly steers: string[];
		/**
		 * Steers queued on the session agent's steering queue that no model request has
		 * taken yet; the next request drains them. A TUI turns any left when the search
		 * ends into follow-up queries instead of letting them leak into the next prompt.
		 */
		readonly queuedSteers: string[];
		/** Steers that arrived before the run's pi session existed; queued on it once it does. */
		readonly preSessionSteers: AgentMessage[];
		/** The run still takes steers: false once its last model request settled. */
		acceptingSteers: boolean;
		/** AutoRAG itself aborted the turn (tool-call limit, timeout): not the user stopping the search. */
		harnessAbort: boolean;
		/** The user stopped the search (Esc, {@link abort}): no later phase runs. */
		userAborted: boolean;
		/**
		 * Aborted when a steer arrives and replaced once the steer reaches the model:
		 * in-flight retrieval tools watch it, so a steer cuts a slow search short
		 * instead of waiting for it, like an interruptible wait in pi.
		 */
		steerInterrupt: AbortController;
		/**
		 * Alt+Enter was pressed while no turn streamed. pi then submits the editor
		 * like Enter, with no streaming behavior; this marks that one submit as a
		 * follow-up question.
		 */
		nextSubmitIsFollowUp: boolean;
		/**
		 * Every steer text this agent queued. The transcript and pi's queue keep the
		 * user's words; the model context frames these as corrections.
		 */
		readonly steerTexts: Set<string>;
	} = {
		run: undefined,
		followUps: [],
		steers: [],
		queuedSteers: [],
		preSessionSteers: [],
		acceptingSteers: false,
		harnessAbort: false,
		userAborted: false,
		steerInterrupt: new AbortController(),
		nextSubmitIsFollowUp: false,
		steerTexts: new Set(),
	};
	/** What the running search is doing, shown as a live widget in the TUI. */
	private readonly searchProgress = new SearchProgressTracker();
	/** Aborted by {@link abort} and by the run's timeout: gates publishing and the run's own requests. */
	private activeRunAbort: AbortController | undefined;
	private modelNativeSearchAuth: ModelNativeSearchAuth | undefined;
	private retrievalTrace: SearchDocumentRetrievalTraceEntry[] = [];
	/**
	 * Evidence the retrieval tools returned; the answer's inline `[eN]` citations resolve against it. A bound
	 * interactive session keeps it for the whole conversation and persists it with the transcript; any other
	 * run starts from an empty ledger.
	 */
	private readonly evidenceLedger = new ObservedEvidenceLedger((source) => {
		if (this.leftSession()) return false;
		this.noteCheckedSource(source);
		return true;
	});
	/** The result numbers (`[n]`) this conversation has shown, kept next to the ledger's `e<N>` ordinals. */
	private readonly citationNumbers = new CitationNumbers();
	/** Everything the user typed in this conversation; Jev reads it to judge whether a citation relates to what was asked. */
	private readonly conversationQueries = new ConversationQueries();
	private evidenceBoardCallback: ((board: EvidenceBoardSnapshot) => void) | undefined;
	private readingFocusCallback: ((focus: ReadingFocusUpdate) => void) | undefined;
	private imageGenerationCallback: ((event: ImageGenerationProgressEvent) => void) | undefined;
	private activeEvidenceBoard: EvidenceBoardTracker | undefined;
	private readonly finalThinkingLevel: AutoRAGThinkingLevel;
	private readonly remotePrefetchGraceMs: number;
	private autoRefreshTimer: NodeJS.Timeout | undefined;
	private refreshing = false;
	private refreshState: RefreshState = {
		inFlight: false,
		lastOutcome: "never",
		mirrorDiagnostics: [],
		datasources: [],
		watchLimited: false,
		watchFailed: false,
	};

	private searchPaths: string[];
	private configuredSearchPaths: readonly string[];
	readonly languages: readonly LanguageTag[];
	private retrievalScopeBindings: readonly RetrievalScopeBinding[];
	private readonly datasourceVirtualScopePrefixes: readonly string[];
	private readonly workspaceProjectRoot: string;
	private readonly methodRegistry = new RetrievalMethodRegistry();
	private readonly reranker: Reranker | undefined;
	private readonly rerankTopN: number | undefined;

	private readonly minSyncMethod: MinSyncVectorMethod;
	/** SPLADE channel of the fast-answer baseline; absent when SPLADE is disabled or already the primary channel. */
	private readonly minSyncSparseMethod: MinSyncVectorMethod | undefined;
	/** BM25 channel of the fast-answer baseline; absent when BM25 is disabled or already the primary channel. */
	private readonly minSyncBm25Method: MinSyncVectorMethod | undefined;
	private readonly htMemMethod: HtMemRetrievalMethod | undefined;
	private readonly minSyncEmbedderConfig: MinSyncEmbedderConfig | undefined;
	private readonly minSyncBinaryPath: string | undefined;
	private readonly lightfindOptions: Omit<LightFindClientOptions, "root" | "folders"> | false | undefined;
	private lightfindClient: LightFindClient | undefined;
	private readonly datasourceSkills: readonly DatasourceSkill[];
	/** Filters each connection offered the last time they were read, for the tool descriptions. */
	private readonly searchFilterCache = new Map<string, readonly SearchFilterSpec[]>();
	private readonly datasourceRetry: DatasourceRetryOptions;
	private readonly startupDiagnostics: readonly SearchDocumentDiagnostic[];
	private readonly datasourceAgentSkills: readonly DatasourceAgentSkill[];
	private readonly parserOptions: DefaultParserRegistryOptions | undefined;
	private readonly visualParseOptions: VisualParseAgentOptions | false | undefined;
	private readonly audioParseOptions: AudioParseAgentOptions | false | undefined;
	private readonly jevOptions: JevToolOptions | undefined;
	private readonly dupeyOptions: DupeyCliOptions | false;
	private readonly versionFamilyCache: WorkspaceVersionFamilyCache | undefined;
	private readonly fileeOptions: FileeCliOptions | false;
	/** Platform cloud probe; `undefined` where AutoRAG has no cloud handling. */
	private readonly cloudProbe: CloudFileProbe | undefined;
	/** Resolved once: the machine's non-physical roots, or `[]` when they cannot be listed. */
	private cloudRootsPromise: Promise<readonly CloudRoot[]> | undefined;
	/** pi extension registering the `jev` tool. */
	private readonly jevExtension: ExtensionFactory;
	/** pi extension releasing the cloud files the agent opened during a run. */
	private readonly cloudRelease: ExtensionFactory;
	/** pi extension routing `grep` and `read` through parsed markdown mirrors for configured search folders. */
	private readonly parsedMirrorTools: ExtensionFactory;
	private readonly progressivePrefetchExtension: ExtensionFactory;
	private activeProgressivePrefetch: ProgressivePrefetchQueue | undefined;
	/** Jev and its sLLM fallback: the session check picks which one {@link jevJudge} asks. */
	private readonly decisionModels: DecisionModels;
	/** Jev judge shared by the `jev` tool, the query router, the judgments, and the permission gate. */
	private readonly jevJudge: JevJudge;
	/**
	 * Session whose first question already confirmed that the decision model answers: the bound pi
	 * session's id, or {@link UNBOUND_DECISION_SESSION} for runs without a TUI session. Undefined until a
	 * check passed; a failed check leaves it unchanged, so the next question checks again.
	 */
	private decisionModelCheckedSession: string | undefined;
	/** Mode and grants of the file-change approval gate; shared by every pi session this agent creates. */
	private readonly permissions: PermissionController;
	private readonly permissionGate: ExtensionFactory;
	/** Host subagents, sorted by name; empty when the host registers none. */
	private readonly subagents: readonly SubagentDefinition[];
	private readonly subagentExtension: ExtensionFactory;
	/** Route mode (`auto` or explicit branch); shared by interactive TUI controls and queries. */
	private readonly routeModes: RouteModeController;
	private readonly routeModeControls: ExtensionFactory;
	/** Self-configuration, enabled only on a local session. */
	private readonly selfConfig: SelfConfigOptions | undefined;
	private readonly hostContext: HostContext | undefined;
	private readonly hostStateProvider: AutoRAGAgentOptions["hostStateProvider"];
	/** Override for the packaged organize skill the `organize` branch loads; undefined keeps the packaged one. */
	private readonly organizeSkillPath: string | undefined;
	private readonly queryDecompositionModel: DecompositionModel | undefined;
	/** Web search options for the agent's `web_search` / `web_fetch` tools; undefined when web tools are off. */
	private readonly webSearchOptions: WebSearchToolOptions | undefined;
	/** Routing diagnostics for the in-flight search; reset per run. */
	private routingDiagnostics: SearchDocumentDiagnostic[] = [];
	private readonly excludeExactDuplicates: boolean;
	private readonly exactDuplicateMode: "dupey" | "single-parse";
	private userExcludePaths: readonly string[];
	private readonly reservedExcludePaths: readonly string[];
	private excludePaths: readonly string[];
	private readonly allowExcludedToolAccess: boolean;
	private readonly indexingPersist: ((scope: IndexingScope) => void) | undefined;
	private wombatConnections: readonly WombatConnectionSnapshot[];
	private readonly wombatConfigRead: (() => readonly WombatConnectionSnapshot[]) | undefined;
	private readonly wombatConfigPersist: ((next: WombatConnectionSnapshot) => WombatConnectionSnapshot) | undefined;
	private readonly baseSystemPromptConfig: SystemPromptConfig;
	private readonly droppedCallerToolNames: readonly string[];
	private readonly piAgentDir: string | undefined;
	private readonly piSessionDir: string | undefined;
	private readonly persistPiSessions: boolean;
	private readonly updateNotice: (() => Promise<string | undefined>) | undefined;
	private readonly welcomeVersion: string | undefined;
	private readonly piExtensionPaths: readonly string[] | undefined;
	private readonly piExtensionFlags: Readonly<Record<string, string | boolean>> | undefined;
	private readonly telegram: boolean;
	private boundPiRuntime: AutoRAGPiInteractiveRuntime["runtime"] | undefined;
	private terminal: TerminalUi | undefined;
	private terminalTurn: TerminalTurn | undefined;
	private readonly deliveredSteers = new Set<string>();
	private inputPi: ExtensionAPI | undefined;
	private readonly pendingTurn = new PendingTurn();
	private ownPrompt: string | undefined;
	private unavailableSearchPaths: readonly string[];
	private readonly permissionGateOptions: PermissionGateOptions;
	private readonly runtimeState: () => Promise<RuntimeStateSnapshot>;
	/** Embeds past questions for similar-question search; undefined keeps memory search keyword-only. */
	private readonly embedder: ManagedEmbedder;
	private readonly memoryEmbedder: Embedder | undefined;
	private readonly memoryVectorPath: string;
	/** Where finished runs are logged for learning to rank; undefined when `rankingLog: false`. */
	private readonly rankingLogPath: string | undefined;
	/** The learning-to-rank settings in effect; `manage_ltr` replaces them in place so the next search sees the change. */
	private ltrSettings: LtrSettings;
	private readonly ltrPersist: ((settings: LtrSettings) => void) | undefined;
	private ltrTraining: Promise<unknown> | undefined;
	private readonly memoryFilePath: string;
	/** Collects the in-flight run's ranking candidates and labels; undefined between runs. */
	private rankingRun: RankingRunRecorder | undefined;
	/** Every retrieval result of the in-flight run with the query/method that surfaced it. */
	private readonly evidenceOrigins = new EvidenceOriginIndex();
	/** Search-tool queries by tool call id, read back when the call ends. */
	private readonly searchToolQueries = new Map<string, string>();
	/** The window each in-flight search tool call asked for, by tool-call id, so the trace can show it. */
	private readonly searchToolWindows = new Map<string, { since?: string; until?: string }>();
	/** Identifies this agent's conversation: everything judged in it is "current" memory. */
	private readonly conversationId = randomUUID();
	/** The memory context loaded for the in-flight run; cleared whenever a run starts. */
	private memoryContextCache: { readonly query: string; readonly context: Promise<MemoryContext> } | undefined;
	/**
	 * Each run's `<memory_context>` message with the user message it sits in front of. The message is built once, on
	 * the run's first model request, and every later request of the conversation replays it in the same place, so a
	 * request always starts with the previous request's messages and a provider's prompt cache keeps covering them.
	 */
	private memoryMessages: MemoryMessageRecord[] = [];
	/** Set when a run starts; the run's first model request takes it and decides where the run's memory message goes. */
	private memoryRunStart = false;
	private readonly discordRemote: boolean;
	/** Whether the bound interactive session offers `ask_user`; the phase prompts name it only then. */
	private askUserOffered = false;
	private activeRetrievalOptions: RetrievalOptions | undefined;
	private readonly toolBurstGuard: ToolBurstGuard;
	private readonly limits: ResolvedRetrievalLimits;
	private readonly refreshLimits: AutoRAGRefreshLimits;

	constructor(options: AutoRAGAgentOptions) {
		const { memoryPath } = options;
		this.configuredModel = options.model;
		this.discordRemote = options.discordRemote ?? false;
		this.toolBurstGuard = new ToolBurstGuard(options.toolCallBurstGuard);
		this.finalThinkingLevel = options.thinking?.final ?? "high";
		this.remotePrefetchGraceMs =
			typeof options.remotePrefetchGraceMs === "number" &&
			Number.isFinite(options.remotePrefetchGraceMs) &&
			options.remotePrefetchGraceMs >= 0
				? options.remotePrefetchGraceMs
				: 2_500;
		this.apiKey = options.apiKey;
		this.providerApiKeys = options.providerApiKeys;
		this.piAgentDir = options.piAgentDir;
		this.piSessionDir = options.piSessionDir;
		this.persistPiSessions = options.persistPiSessions ?? true;
		this.updateNotice = options.updateNotice;
		this.welcomeVersion = options.welcomeVersion;
		this.piExtensionPaths = options.piExtensionPaths;
		this.piExtensionFlags = options.piExtensionFlags;
		this.telegram = options.telegram === true;
		this.unavailableSearchPaths = (options.unavailableSearchPaths ?? []).map((searchPath) => resolve(searchPath));
		this.datasourceSkills = options.datasourceSkills ?? [];
		this.datasourceRetry = options.datasourceRetry ?? {};
		this.datasourceVirtualScopePrefixes = this.datasourceSkills.map((skill) =>
			normalizeVirtualPath(`/${skill.describe().name}`),
		);
		const rerankBlock = options.rerank === false ? undefined : options.rerank;
		const rerankUsesDecisionModel = rerankBlock?.provider === DECISION_RERANK_PROVIDER;
		const rerankNamesModel = rerankBlock?.model !== undefined && rerankBlock.model.trim() !== "";
		const rerankOptions: RerankAgentOptions | false =
			rerankBlock !== undefined && (rerankUsesDecisionModel || rerankNamesModel) ? rerankBlock : false;
		this.startupDiagnostics = [
			...(options.startupDiagnostics ?? []),
			...(rerankBlock !== undefined && !rerankUsesDecisionModel && !rerankNamesModel
				? [
						{
							code: "rerank-disabled" as const,
							severity: "warning" as const,
							message:
								"Reranking is off: the `rerank` block names no model. Set `rerank.model` (for example the model your provider lists for reranking) to turn it on; without it every source contributes its own top 10 to the first answer.",
							source: "rerank",
						},
					]
				: []),
		];
		this.datasourceAgentSkills = this.buildDatasourceAgentSkills();
		this.configuredSearchPaths = options.searchPaths.map((searchPath) => resolve(searchPath));
		this.languages = options.languages ?? DEFAULT_LANGUAGES;
		this.searchPaths = options.searchPaths.map(pinSearchRoot);
		this.workspaceProjectRoot = options.workspacePath ?? process.cwd();
		this.retrievalScopeBindings = buildRetrievalScopeBindings(
			this.workspaceProjectRoot,
			this.searchPaths,
			this.configuredSearchPaths,
			options.minSync?.binaryPath,
		);
		// The global language setting selects the OCR engine; the workspace pins Tesseract's model cache.
		// When a multimodal embedder (e.g. `native-multimodal:google/embeddinggemma-2`) or opt-in visual parsing
		// is configured, automatically include standalone images via ImageMetadataParser unless explicitly disabled
		// (`parserOptions.images: false`).
		const visualParseConfigured =
			options.visualParse !== undefined && options.visualParse !== false && options.visualParse.enabled !== false;
		const audioParseConfigured =
			options.audioParse !== undefined && options.audioParse !== false && options.audioParse.enabled !== false;
		this.parserOptions = resolveParserOptions(
			withAutoIncludedMedia({
				parserOptions: options.parserOptions,
				embedder: options.minSync?.embedder,
				visualParseConfigured,
				audioParseConfigured,
			}),
			this.languages,
			this.workspaceProjectRoot,
		);
		this.visualParseOptions = options.visualParse;
		this.audioParseOptions = options.audioParse;
		this.jevOptions = options.jev;
		this.dupeyOptions = options.dupey ?? {};
		this.versionFamilyCache =
			this.dupeyOptions === false ? undefined : new WorkspaceVersionFamilyCache(this.workspaceProjectRoot);
		this.fileeOptions = options.filee ?? {};
		this.cloudProbe = options.cloudProbe ?? defaultCloudProbe();
		this.excludeExactDuplicates = options.excludeExactDuplicates ?? true;
		this.exactDuplicateMode =
			options.exactDuplicateMode ??
			(options.dupey !== false && options.dupey?.run !== undefined ? "dupey" : "single-parse");
		const reserved = (options.indexing?.reservedExclusions ?? []).map(pinExcludedPath);
		const reservedSet = new Set(reserved);
		const pinnedExclusions = (options.excludePaths ?? []).map(pinExcludedPath);
		this.reservedExcludePaths = [...reservedSet];
		this.userExcludePaths = pinnedExclusions.filter((entry) => !reservedSet.has(entry));
		this.excludePaths = [...new Set([...this.userExcludePaths, ...this.reservedExcludePaths])];
		this.allowExcludedToolAccess = resolveAllowExcludedToolAccess(options.allowExcludedToolAccess);
		this.indexingPersist = options.indexing?.persist;
		this.wombatConnections = [...(options.wombatConfig?.connections ?? [])];
		this.wombatConfigRead = options.wombatConfig?.read;
		this.wombatConfigPersist = options.wombatConfig?.persist;
		this.lightfindOptions = options.lightfind;
		this.limits = resolveRetrievalLimits(options.limits, rerankOptions !== false);
		this.refreshLimits = validateRefreshLimits(options.refresh);
		const configuredDecisionModel =
			options.jev?.model ?? (typeof options.jev?.backend === "string" ? options.jev.backend : undefined);
		this.reranker = createReranker(
			rerankOptions === false
				? false
				: rerankOptions.provider === DECISION_RERANK_PROVIDER
					? {
							...rerankOptions,
							judge: (state, questions) => this.jevJudge(state, questions),
							...(configuredDecisionModel !== undefined ? { decisionModel: configuredDecisionModel } : {}),
						}
					: { ...rerankOptions, agentDir: options.piAgentDir },
		);
		this.rerankTopN = rerankOptions === false ? undefined : (rerankOptions.topN ?? DEFAULT_RERANK_TOP_N);

		// MinSync is required: there is no option to turn it off and no degraded mode.
		if ((options.minSync as unknown) === false) {
			throw new MinSyncRequiredError(
				"MinSync is required and cannot be disabled; remove `minSync: false` and install the `minsync` binary.",
			);
		}
		// The decision model is required the same way: no option turns it off.
		if ((options.jev as unknown) === false) {
			throw new DecisionModelUnavailableError({
				reason: "disabled",
				detail: "The `jev` option is `false`.",
			});
		}
		const resolvedMinSyncPlan = resolveMinSyncRetrieverPlan({
			...(options.minSync?.embedder === undefined ? {} : { embedder: options.minSync.embedder }),
			...(options.minSync?.sparse === undefined ? {} : { sparse: options.minSync.sparse }),
			...(options.minSync?.bm25 === undefined ? {} : { bm25: options.minSync.bm25 }),
		});
		const minSyncDefaults: MinSyncVectorMethodOptions = {
			...(options.minSync ?? { autoInstall: true }),
			...(resolvedMinSyncPlan.embedder === undefined ? {} : { embedder: resolvedMinSyncPlan.embedder }),
			...(resolvedMinSyncPlan.sparse === undefined ? {} : { sparse: resolvedMinSyncPlan.sparse }),
			...(options.minSync?.bm25 === undefined ? {} : { bm25: resolvedMinSyncPlan.bm25 }),
			root: this.workspaceProjectRoot,
			defaultTopK: this.limits.minSyncTopK,
			scopedTopK: this.limits.minSyncScopedQueryTopK,
			...(this.limits.recordCut === undefined ? {} : { recordCut: this.limits.recordCut }),
		};
		const bm25Only = isBm25OnlyConfig(resolvedMinSyncPlan.embedder, resolvedMinSyncPlan.sparse);
		const sparseOnly = isSparseOnlyEmbedder(resolvedMinSyncPlan.embedder) && !bm25Only;
		const sparseOff = isSparseDisabled(resolvedMinSyncPlan.sparse);
		const bm25On = isBm25Enabled(options.minSync?.bm25);
		// Primary channel adapts to the active tier: `vector` (full), `sparse` (sparse+bm25), or `bm25` (bm25-only).
		this.minSyncMethod = new MinSyncVectorMethod(minSyncDefaults);
		this.minSyncSparseMethod =
			sparseOnly || bm25Only || sparseOff
				? undefined
				: new MinSyncVectorMethod({ ...minSyncDefaults, mode: "sparse" });
		this.minSyncBm25Method =
			bm25Only || !bm25On ? undefined : new MinSyncVectorMethod({ ...minSyncDefaults, mode: "bm25" });
		this.methodRegistry.register(
			this.wrapLocalRetrievalMethod(
				new MinSyncHybridMethod(minSyncDefaults, {
					primary: () => this.minSyncMethod,
					sparse: () => this.minSyncSparseMethod,
					bm25: () => this.minSyncBm25Method,
				}),
			),
		);
		const memPath = memoryPath ?? join(resolveAutoRAGHome(), "memory.json");
		const pastChatsOption = options.pastChatsMemory;
		if (pastChatsOption === false) {
			this.pastChatsMemory = undefined;
		} else if (isSessionMemoryService(pastChatsOption)) {
			this.pastChatsMemory = pastChatsOption;
		} else {
			const resolvedSessionDir =
				pastChatsOption?.sessionDir ?? this.piSessionDir ?? join(this.piAgentDir ?? getAgentDir(), "sessions");
			const resolvedDataDir = pastChatsOption?.dataDir ?? join(dirname(memPath), "session-memory");
			this.pastChatsMemory = createSessionMemoryService({
				sessionDir: resolvedSessionDir,
				dataDir: resolvedDataDir,
				semanticSearch: pastChatsOption?.semanticSearch ?? (!bm25Only && !sparseOnly),
				...(pastChatsOption?.agent === undefined ? {} : { agent: pastChatsOption.agent }),
				...(pastChatsOption?.env === undefined ? {} : { env: pastChatsOption.env }),
				...(pastChatsOption?.binaryPath === undefined ? {} : { binaryPath: pastChatsOption.binaryPath }),
				minSyncBinary:
					pastChatsOption?.minSyncBinary ??
					((install) =>
						resolveMinSyncBinary({
							root: this.workspaceProjectRoot,
							...(options.minSync?.binaryPath === undefined ? {} : { binaryPath: options.minSync.binaryPath }),
							autoInstall: install && options.minSync?.autoInstall !== false,
							...(options.minSync?.installer === undefined ? {} : { installer: options.minSync.installer }),
						})),
			});
		}
		if (this.pastChatsMemory !== undefined) {
			for (const method of this.pastChatsMemory.createRetrievalMethods()) this.methodRegistry.register(method);
		}
		if (options.htmem?.enabled === true) {
			const htMemStatus = getHtMemStatus({
				workspacePath: this.workspaceProjectRoot,
				memoryPath: memPath,
				embedderId: resolvedMinSyncPlan.embedder?.id,
				config: options.htmem,
			});
			if (htMemStatus.readyToServe) {
				this.htMemMethod = new HtMemRetrievalMethod({
					workspacePath: this.workspaceProjectRoot,
					embedderId: resolvedMinSyncPlan.embedder?.id,
					bundlePath: htMemStatus.settings.bundlePath,
					binaryPath: htMemStatus.settings.binaryPath,
					device: htMemStatus.settings.device,
					beams: htMemStatus.settings.beams,
				});
				this.methodRegistry.register(this.wrapLocalRetrievalMethod(this.htMemMethod));
			}
		}
		const registeredDatasourceIds = new Set<string>();
		for (const skill of this.datasourceSkills) {
			const datasourceId = skill.describe().datasourceId;
			if (datasourceId !== undefined) {
				if (registeredDatasourceIds.has(datasourceId)) continue;
				registeredDatasourceIds.add(datasourceId);
			}
			for (const method of skill.retrievalMethods()) this.methodRegistry.register(method);
		}
		if (options.lightfind !== false) {
			const lightfindClient = new LightFindClient({
				...(options.lightfind ?? {}),
				root: this.workspaceProjectRoot,
				folders: this.searchPaths,
				excludeFolders: this.reservedExcludePaths,
			});
			if (lightfindClient.isSupported()) this.lightfindClient = lightfindClient;
		}

		this.memory = new RetrievalMemory({ storagePath: memPath });
		this.memory.load();
		this.memoryVectorPath = memoryVectorStorePath(memPath);
		this.rankingLogPath = options.rankingLog === false ? undefined : rankingLogPath(memPath);
		this.memoryFilePath = memPath;
		this.ltrSettings = {
			enabled: options.ltr?.enabled === true,
			...(options.ltr?.model !== undefined ? { model: options.ltr.model } : {}),
			...(options.ltr?.autoTrain !== undefined ? { autoTrain: options.ltr.autoTrain } : {}),
		};
		this.ltrPersist = options.ltr?.persist;
		// Every retrieval tool funnels its ranked list through the ledger, so this one hook sees what the model was shown.
		this.evidenceLedger.observeResults((tool, query, results) =>
			this.rankingRun?.tool({ surface: tool, query, results }),
		);
		this.minSyncEmbedderConfig = resolvedMinSyncPlan.embedder;
		this.minSyncBinaryPath = options.minSync?.binaryPath;
		this.embedder =
			options.embedder ??
			createEmbedderFromConfig({
				embedder: resolvedMinSyncPlan.embedder,
				autoStart: options.minSync?.autoInstall !== false,
				resolveMinSyncBinary: () =>
					resolveMinSyncBinary({
						root: this.workspaceProjectRoot,
						...(options.minSync?.binaryPath === undefined ? {} : { binaryPath: options.minSync.binaryPath }),
						...(options.minSync?.autoInstall === undefined ? {} : { autoInstall: options.minSync.autoInstall }),
						...(options.minSync?.installer === undefined ? {} : { installer: options.minSync.installer }),
					}),
			});
		this.memoryEmbedder = options.memoryEmbedder === false ? undefined : (options.memoryEmbedder ?? this.embedder);
		this.runLogger = new AutoRAGRunLogger(join(dirname(memPath), "logs", "runs.jsonl"));

		const checkMemoryTool = createCheckMemoryTool(this.memory, () => this.memoryContextOptions());
		// One tool per configured datasource connection, so a question that
		// targets a single connection spawns only that connection's CLIs instead
		// of fanning out to every datasource. Generated from the configured
		// datasource skills, so every connection gets its own tool. These are
		// the only datasource retrieval tools: cross-datasource fan-out lives in
		// search_all_documents.
		const singleDatasourceTools = createSingleDatasourceSearchTools(
			this,
			this.singleDatasourceToolSpecs(),
			this.evidenceLedger,
			{ recordCut: this.limits.recordCut },
		);
		this.searchToolNames = new Set([
			...SEARCH_TOOLS,
			...(this.pastChatsMemory === undefined ? [] : [SEARCH_PAST_CHATS_TOOL_NAME]),
			...singleDatasourceTools.map((tool) => tool.name),
		]);
		const searchPastChatsTool =
			this.pastChatsMemory === undefined
				? undefined
				: createSearchPastChatsTool(this.pastChatsMemory, this.evidenceLedger, {
						recordCut: this.limits.recordCut,
					});
		const readPastChatTool =
			this.pastChatsMemory === undefined
				? undefined
				: createReadPastChatTool(this.pastChatsMemory, this.evidenceLedger);

		const versionBadge = (sourcePath: string): string => this.versionBadgeFor(sourcePath);
		const localIndexReadiness = () =>
			this.minSyncMethod instanceof MinSyncVectorMethod
				? inspectLocalIndexReadiness(
						this.workspaceProjectRoot,
						options.minSync?.workspacePath ?? minSyncWorkspaceRoot(this.workspaceProjectRoot),
					)
				: "ready";
		const searchMinSyncTool = createSearchMinSyncDocumentsTool(
			() => {
				const baseMethod = this.remoteFilteredRetrievalMethod(this.minSyncMethod);
				return this.htMemMethod === undefined
					? baseMethod
					: createHtMemBackedVectorMethod(baseMethod, this.wrapLocalRetrievalMethod(this.htMemMethod));
			},
			(scope) => this.resolveRetrievalScope(scope),
			this.evidenceLedger,
			{ recordCut: this.limits.recordCut, versionBadge, localIndexReadiness },
		);
		const searchAllTool = createSearchAllDocumentsTool(this, this.evidenceLedger, {
			recordCut: this.limits.recordCut,
			versionBadge,
			localIndexReadiness,
		});
		const loadDatasourceSkillTool = createLoadDatasourceSkillTool(this);
		const scanDuplicateDocumentsTool =
			this.dupeyOptions === false
				? undefined
				: createScanDuplicateDocumentsTool({
						scanDuplicateDocuments: (scanOptions) => this.scanDuplicateDocumentsForTool(scanOptions),
					});
		const inspectDocumentVersionsTool =
			this.dupeyOptions === false || this.versionFamilyCache === undefined
				? undefined
				: createInspectDocumentVersionsTool({
						workspaceRoot: this.workspaceProjectRoot,
						versionFamilyCache: this.versionFamilyCache,
						scanParentFolderOnDemand: (absPath) => this.inspectParentFolderVersionsOnDemand(absPath),
					});
		const convertFilesTool = this.fileeOptions === false ? undefined : createConvertFilesTool(this);
		const listFileConversionsTool = this.fileeOptions === false ? undefined : createListFileConversionsTool(this);
		const manageAutomationsTool = createManageAutomationsTool();
		const manageLtrTool = createManageLtrTool({
			memoryPath: memPath,
			settings: () => this.ltrSettings,
			update: (patch) => {
				if (this.ltrPersist === undefined) throw new Error("this session has no config file to save settings to");
				const next = applyLtrPatch(this.ltrSettings, patch);
				this.ltrPersist(next);
				this.ltrSettings = next;
				return next;
			},
			train: () => trainLtrModel({ memoryPath: memPath }),
		});
		const manageIndexingTool = createManageIndexingTool({
			scope: () => ({
				searchPaths: [...this.searchPaths, ...this.unavailableSearchPaths],
				excludePaths: [...this.userExcludePaths],
			}),
			update: (next) => {
				if (this.indexingPersist === undefined)
					throw new Error("this session has no config file to save settings to");
				const { missing } = splitSearchPaths(
					next.searchPaths.filter((path) => this.unavailableSearchPaths.includes(path)),
				);
				const pinnedRoots = next.searchPaths.filter((path) => !missing.includes(path)).map(pinSearchRoot);
				if (missing.length > 0 && pinnedRoots.length === 0)
					throw new Error(
						"cannot remove the last available search root; add another root in the same call or reconnect the missing folders",
					);
				const pinnedUserExclusions = next.excludePaths.map(pinExcludedPath);
				const persisted: IndexingScope = {
					searchPaths: [...pinnedRoots, ...missing],
					excludePaths: pinnedUserExclusions,
				};
				this.indexingPersist(persisted);
				this.unavailableSearchPaths = missing;
				this.configuredSearchPaths = pinnedRoots.map((searchPath) => resolve(searchPath));
				this.searchPaths = pinnedRoots;
				this.userExcludePaths = pinnedUserExclusions;
				this.excludePaths = [...new Set([...this.userExcludePaths, ...this.reservedExcludePaths])];
				this.retrievalScopeBindings = buildRetrievalScopeBindings(
					this.workspaceProjectRoot,
					this.searchPaths,
					this.configuredSearchPaths,
					this.minSyncBinaryPath,
				);
				this.cloudRootsPromise = undefined;
				if (this.lightfindOptions !== false) {
					const updatedLightfind = new LightFindClient({
						...(this.lightfindOptions ?? {}),
						root: this.workspaceProjectRoot,
						folders: this.searchPaths,
						excludeFolders: this.reservedExcludePaths,
					});
					this.lightfindClient = updatedLightfind.isSupported() ? updatedLightfind : undefined;
				}
				return persisted;
			},
			resolveBaseDir: () => this.workspaceProjectRoot,
		});
		const manageWombatTool = createManageWombatTool({
			list: () => (this.wombatConfigRead !== undefined ? this.wombatConfigRead() : this.wombatConnections),
			upsert: (next) => {
				if (this.wombatConfigPersist === undefined)
					throw new Error("this session has no config file to save settings to");
				const saved = this.wombatConfigPersist(next);
				this.wombatConnections = [...this.wombatConnections.filter((entry) => entry.alias !== saved.alias), saved];
				return saved;
			},
			resolveBaseDir: () => this.workspaceProjectRoot,
		});
		const outboundChannels =
			options.messaging === undefined
				? undefined
				: buildChannels(options.messaging, {
						env: process.env,
						fetch: (input, init) => globalThis.fetch(input, init),
						...(options.messagingSecrets === undefined ? {} : { secrets: options.messagingSecrets }),
					});
		const sendMessageTool =
			outboundChannels !== undefined && outboundChannels.size > 0
				? createSendMessageTool(outboundChannels)
				: undefined;
		this.decisionModels = createDecisionModels({ ...options.jev, agentDir: options.piAgentDir });
		this.jevJudge = this.decisionModels.judge;
		this.jevExtension = createJevExtension(this.jevJudge);
		this.selfConfig = options.selfConfig;
		this.hostContext = options.hostContext;
		this.hostStateProvider = options.hostStateProvider;
		this.organizeSkillPath = options.organizeSkillPath;
		this.permissions = options.permissionController ?? new PermissionController(options.permissionMode ?? "full");
		this.subagents = normalizeSubagents(options.subagents);
		this.subagentExtension = createSubagentExtension(this.subagents);
		this.permissionGateOptions = {
			controller: this.permissions,
			...(this.hostContext?.surface !== undefined ? { surface: this.hostContext.surface } : {}),
			mutatingSubagents: mutatingSubagentNames(this.subagents),
			...(options.approveSend === undefined ? {} : { approveSend: options.approveSend }),
			...(outboundChannels === undefined
				? {}
				: {
						describeChannel: (channel: string) => {
							const found = outboundChannels.get(channel);
							return found === undefined ? undefined : (found.whereTo?.() ?? found.describe());
						},
						whereChannel: (channel: string) => outboundChannels.get(channel)?.where?.(),
					}),
			// The self-configuration turn edits AutoRAG's own config at the user's request.
			...(this.selfConfig === undefined ? {} : { trustedPaths: [resolve(this.selfConfig.configPath)] }),
			getExcludedReadPaths: () => (this.allowExcludedToolAccess ? EMPTY_EXCLUSIONS : this.excludePaths),
		};
		this.permissionGate = createPermissionGate(this.permissionGateOptions);
		this.routeModes =
			options.routeModeController ??
			new RouteModeController(options.routeMode ?? DEFAULT_ROUTE_MODE, {
				selfConfigEnabled: this.selfConfig !== undefined,
			});
		this.routeModeControls = createRouteModeControls({ controller: this.routeModes });
		this.cloudRelease = createCloudReleaseExtension({
			probe: this.cloudProbe,
			cloudRoots: () => this.cloudRoots(),
		});
		this.parsedMirrorTools = createParsedMirrorToolsExtension({
			workspaceRoot: this.workspaceProjectRoot,
			searchPaths: () => this.searchPaths,
			excludePaths: () => this.excludePaths,
			allowExcludedToolAccess: () => this.allowExcludedToolAccess,
			ledger: this.evidenceLedger,
			cloudRoots: () => this.cloudRoots(),
			isCloudPlaceholder:
				this.cloudProbe === undefined
					? undefined
					: async (sourcePath) => (await this.cloudProbe!.datalessAmong([sourcePath])).has(sourcePath),
			parserOptions: this.parserOptions,
			datasourceSkills: this.datasourceSkills,
			versionBadge,
		});
		this.progressivePrefetchExtension = createProgressivePrefetchExtension(() => this.activeProgressivePrefetch);
		this.queryDecompositionModel =
			options.queryDecomposition?.model === undefined
				? undefined
				: {
						model: options.queryDecomposition.model,
						...(options.queryDecomposition.apiKey !== undefined
							? { apiKey: options.queryDecomposition.apiKey }
							: {}),
					};

		const lightfindSearchTool =
			this.lightfindClient !== undefined ? createLightFindSearchTool(this, { versionBadge }) : undefined;
		const workspaceTreeTool =
			this.searchPaths.length > 0
				? createWorkspaceTreeTool({ searchPaths: this.searchPaths, excludePaths: this.reservedExcludePaths })
				: undefined;
		const finderTagsProvider =
			process.platform === "darwin" ? (options.finderTagsProvider ?? createFinderTagsClient()) : undefined;
		const finderTagsTools =
			finderTagsProvider !== undefined
				? [
						createFinderTagsListTool(finderTagsProvider),
						createFinderTagsSearchTool(finderTagsProvider),
						createFinderTagsAssignTool(finderTagsProvider, {
							isRemoteSession: () => this.discordRemote || this.telegram || this.piExtensionPaths !== undefined,
						}),
					]
				: [];

		const webSearchOption = options.webSearch;
		const webToolsEnabled = webSearchOption !== false;
		this.webSearchOptions = webToolsEnabled
			? { ...(webSearchOption ?? {}), modelAuth: () => this.modelNativeSearchAuth }
			: undefined;
		const webSearchTool =
			this.webSearchOptions !== undefined
				? createWebSearchTool(this.webSearchOptions, this.evidenceLedger)
				: undefined;
		const webFetchTool =
			webToolsEnabled && webSearchOption?.fetch !== false
				? createWebFetchTool(webSearchOption?.fetch ?? {}, this.evidenceLedger)
				: undefined;
		const generateImageTool =
			options.imageGeneration !== false
				? createGenerateImageTool({
						config: options.imageGeneration,
						outputDir: join(this.workspaceProjectRoot, "generated-images"),
						onProgress: (event) => {
							this.imageGenerationCallback?.(event);
						},
					})
				: undefined;

		// Reserved AutoRAG tool names the agent always owns. Caller tools with
		// these names are dropped (reserved wins), never rejected.
		this.runtimeState = async (): Promise<RuntimeStateSnapshot> => {
			const hostExtra =
				this.hostStateProvider === undefined ? undefined : await Promise.resolve(this.hostStateProvider());
			const model = this.boundPiRuntime?.session.model ?? this.configuredModel;
			const modelLabel = model === undefined ? null : model.provider ? `${model.provider}/${model.id}` : model.id;
			return {
				surface: this.hostContext?.surface ?? "sdk",
				appName: resolveHostAppName(this.hostContext),
				configPath: this.selfConfig?.configPath ?? null,
				workspacePath: this.workspaceProjectRoot,
				model: modelLabel,
				permissionMode: this.permissions.mode,
				indexing: {
					searchPaths: [...this.searchPaths],
					excludePaths: [...this.userExcludePaths],
					minSyncConfigured: this.minSyncMethod !== undefined,
					lightfindEnabled: this.lightfindOptions !== false,
					dupeyEnabled: this.dupeyOptions !== false,
				},
				datasources: {
					configured: this.datasourceSkills.map((skill) => {
						const desc = skill.describe();
						return {
							id: desc.datasourceId ?? desc.name,
							type: desc.type ?? desc.name,
							description: desc.description,
						};
					}),
				},
				features: {
					webSearchEnabled: this.webSearchOptions !== undefined,
					rerankEnabled: this.reranker !== undefined,
					imageGenerationEnabled: options.imageGeneration !== false,
					pastChatsMemoryEnabled: this.pastChatsMemory !== undefined,
					messagingConfigured: options.messaging !== undefined,
					selfConfigEnabled: this.selfConfig !== undefined,
				},
				...(hostExtra !== undefined ? { hostExtra } : {}),
			};
		};
		const inspectRuntimeStateTool = createInspectRuntimeStateTool(this.runtimeState);

		const reservedNames = new Set<string>([
			...ALL_PI_BUILTIN_TOOL_NAMES,
			"check_memory",
			INSPECT_RUNTIME_STATE_TOOL_NAME,
			SEARCH_PAST_CHATS_TOOL_NAME,
			READ_PAST_CHAT_TOOL_NAME,
			...singleDatasourceTools.map((tool) => tool.name),
			LOAD_DATASOURCE_SKILL_TOOL_NAME,
			SEARCH_MINSYNC_DOCUMENTS_TOOL_NAME,
			SEARCH_ALL_DOCUMENTS_TOOL_NAME,
			LIGHTFIND_SEARCH_TOOL_NAME,
			WORKSPACE_TREE_TOOL_NAME,
			SCAN_DUPLICATE_DOCUMENTS_TOOL_NAME,
			INSPECT_DOCUMENT_VERSIONS_TOOL_NAME,
			CONVERT_FILES_TOOL_NAME,
			LIST_FILE_CONVERSIONS_TOOL_NAME,
			MANAGE_AUTOMATIONS_TOOL_NAME,
			SEND_MESSAGE_TOOL_NAME,
			MANAGE_LTR_TOOL_NAME,
			MANAGE_INDEXING_TOOL_NAME,
			MANAGE_WOMBAT_TOOL_NAME,
			JEV_TOOL_NAME,
			WEB_SEARCH_TOOL_NAME,
			WEB_FETCH_TOOL_NAME,
			GENERATE_IMAGE_TOOL_NAME,
			SUBAGENT_TOOL_NAME,
			FINDER_TAGS_LIST_TOOL_NAME,
			FINDER_TAGS_SEARCH_TOOL_NAME,
			FINDER_TAGS_ASSIGN_TOOL_NAME,
		]);
		const droppedCallerToolNames: string[] = [];
		const callerTools = (options.tools ?? []).filter((tool) => {
			if (reservedNames.has(tool.name)) {
				droppedCallerToolNames.push(tool.name);
				return false;
			}
			return true;
		});
		this.droppedCallerToolNames = [...new Set(droppedCallerToolNames)];

		// pi owns the built-in tools; AutoRAG contributes caller and domain tools.
		const orderedTools: AgentTool[] = [
			...callerTools,
			checkMemoryTool,
			inspectRuntimeStateTool,
			...(searchPastChatsTool !== undefined ? [searchPastChatsTool] : []),
			...(readPastChatTool !== undefined ? [readPastChatTool] : []),
			searchMinSyncTool,
			searchAllTool,
			...singleDatasourceTools,
			loadDatasourceSkillTool,
			...(webSearchTool !== undefined ? [webSearchTool] : []),
			...(webFetchTool !== undefined ? [webFetchTool] : []),
			...(generateImageTool !== undefined ? [generateImageTool] : []),
			...(scanDuplicateDocumentsTool !== undefined ? [scanDuplicateDocumentsTool] : []),
			...(inspectDocumentVersionsTool !== undefined ? [inspectDocumentVersionsTool] : []),
			...(convertFilesTool !== undefined ? [convertFilesTool] : []),
			...(listFileConversionsTool !== undefined ? [listFileConversionsTool] : []),
			manageAutomationsTool,
			...(sendMessageTool !== undefined ? [sendMessageTool] : []),
			manageLtrTool,
			manageIndexingTool,
			manageWombatTool,
			...(lightfindSearchTool !== undefined ? [lightfindSearchTool] : []),
			...(workspaceTreeTool !== undefined ? [workspaceTreeTool] : []),
			...finderTagsTools,
		];
		const seenToolNames = new Set<string>();
		const tools = orderedTools.filter((tool) => {
			if (seenToolNames.has(tool.name)) return false;
			seenToolNames.add(tool.name);
			return true;
		});
		this.tools = tools;
		// pi registers the jev tool from its extension; AutoRAG still lists the
		// name so the prompt advertises it and reserved-name checks cover it.
		const toolNames = [
			...PI_BUILTIN_TOOL_NAMES,
			...tools.map((tool) => tool.name),
			JEV_TOOL_NAME,
			...(this.subagents.length > 0 ? [SUBAGENT_TOOL_NAME] : []),
		];
		this.baseSystemPromptConfig = {
			...(this.subagents.length > 0 ? { subagentsSection: buildSubagentsPrompt(this.subagents) } : {}),
			toolNames,
			modelId: options.model?.id,
			datasourceSkills: this.datasourceAgentSkills,
			retrievedContentGuard: false,
			...(this.hostContext !== undefined ? { hostContext: this.hostContext } : {}),
		};
		const systemPrompt = buildSystemPrompt(this.currentSystemPromptConfig());

		this.innerAgent = {
			state: {
				systemPrompt,
				tools: [...PI_BUILTIN_TOOL_NAMES.map((name) => ({ name })), ...tools],
				messages: [],
			},
			transformContext: (messages) => this.withMemoryContext(messages),
		};

		if (options.autoRefresh) {
			this.startAutoRefresh(options.autoRefresh.intervalMs, { immediate: options.autoRefresh.immediate });
		}
	}

	async syncPastChatsMemory(signal?: AbortSignal): Promise<SessionMemorySyncOutcome | undefined> {
		if (this.pastChatsMemory === undefined) return undefined;
		return this.pastChatsMemory.syncNow(signal);
	}

	schedulePastChatsSync(): void {
		this.pastChatsMemory?.scheduleSync();
	}

	async convertFiles(request: FileeConvertRequest, signal?: AbortSignal): Promise<ConvertFilesDetails> {
		if (this.fileeOptions === false) throw new Error("File conversion is disabled.");
		const filee = await resolveFileeOptions(this.fileeOptions, { env: process.env });
		return convertAndRelate(request, {
			filee: { ...filee, ...(signal !== undefined ? { signal } : {}) },
			dupey: this.dupeyOptions,
		});
	}

	async listFileConversions(from?: string, signal?: AbortSignal): Promise<string> {
		if (this.fileeOptions === false) throw new Error("File conversion is disabled.");
		const filee = await resolveFileeOptions(this.fileeOptions, { env: process.env });
		return listFileeFormats(from, { ...filee, ...(signal !== undefined ? { signal } : {}) });
	}

	private localCitationGuardCache:
		| {
				readonly searchPaths: readonly string[];
				readonly excludePaths: readonly string[];
				readonly check: (path: string) => boolean;
		  }
		| undefined;

	private isAllowedLocalCitationFile(targetPath: string): boolean {
		const effectiveExclusions = this.allowExcludedToolAccess ? EMPTY_EXCLUSIONS : this.excludePaths;
		const cached = this.localCitationGuardCache;
		if (
			cached !== undefined &&
			cached.searchPaths === this.searchPaths &&
			cached.excludePaths === effectiveExclusions
		) {
			return cached.check(targetPath);
		}
		const check = createLocalFileCitationGuard(this.searchPaths, effectiveExclusions);
		this.localCitationGuardCache = { searchPaths: this.searchPaths, excludePaths: effectiveExclusions, check };
		return check(targetPath);
	}

	private isInsideConfiguredSearchPaths(targetPath: string): boolean {
		const resolvedTarget = resolve(targetPath);
		let realTarget = resolvedTarget;
		try {
			realTarget = realpathSync(resolvedTarget);
		} catch {}
		for (const root of this.searchPaths) {
			const resolvedRoot = resolve(root);
			if (isPathInside(resolvedTarget, resolvedRoot)) return true;
			try {
				const realRoot = realpathSync(resolvedRoot);
				if (isPathInside(realTarget, realRoot)) return true;
			} catch {}
		}
		return false;
	}

	private countFilesUpTo(dir: string, limit: number): number {
		let count = 0;
		const stack = [dir];
		const skipDirs = new Set([".autorag", ".git", "node_modules", ".Trash", ".Spotlight-V100"]);
		while (stack.length > 0) {
			const current = stack.pop()!;
			let entries: Dirent[];
			try {
				entries = readdirSync(current, { withFileTypes: true });
			} catch {
				continue;
			}
			for (const entry of entries) {
				if (entry.isDirectory()) {
					if (!skipDirs.has(entry.name)) stack.push(join(current, entry.name));
					continue;
				}
				if (entry.isFile()) {
					count += 1;
					if (count > limit) return count;
				}
			}
		}
		return count;
	}

	private async scanSingleDirectoryWithDupey(
		targetDir: string,
		maxFiles = 500,
	): Promise<{ readonly ok: true; readonly scan: DupeyScanResult } | { readonly ok: false; readonly reason: string }> {
		if (this.dupeyOptions === false) {
			return { ok: false, reason: "dupey duplicate scanning is disabled in configuration." };
		}
		if (!this.isInsideConfiguredSearchPaths(targetDir)) {
			return {
				ok: false,
				reason: `Target path ${targetDir} is outside configured search roots. Pass a subfolder inside configured search roots.`,
			};
		}
		const cloudRoots = await this.cloudRoots();
		const scope = cloudScope(targetDir, cloudRoots);
		if (scope.insideCloudRoot) {
			return {
				ok: false,
				reason: `Target folder ${targetDir} lives inside a cloud/network root and cannot be scanned on demand without downloading placeholders.`,
			};
		}
		if (this.countFilesUpTo(targetDir, maxFiles) > maxFiles) {
			return {
				ok: false,
				reason: `Target folder ${targetDir} contains more than ${maxFiles} files, which exceeds the scoped on-demand limit. Narrow \`path\` to a more specific subfolder, or rely on the background duplicate scan.`,
			};
		}
		const excludeDirs = scope.nestedCloudRoots.map((root) => basename(root.path));
		const scan = await scanWithDupey(targetDir, {
			...(this.dupeyOptions || {}),
			...(excludeDirs.length === 0 ? {} : { excludeDirs }),
		});
		return { ok: true, scan };
	}

	async scanDuplicateDocumentsForTool(
		options: ScanDuplicateDocumentsOptions = {},
	): Promise<ScanDuplicateDocumentsDetails> {
		if (this.dupeyOptions === false) {
			return { scans: [], familyCount: 0, exactDuplicateCount: 0 };
		}
		const rawPath = options.path?.trim();
		if (rawPath === undefined || rawPath.length === 0) {
			const cached = readWorkspaceVersionFamilies(this.workspaceProjectRoot);
			if (cached !== null) {
				const families: DupeyScanFamily[] = cached.families.map((family, idx) => {
					const allFiles = [family.head, ...family.members.map((m) => m.path)];
					const hasExact = family.members.every((m) => m.relation === "exact");
					const hasContains = family.members.some((m) => m.relation === "contains");
					const relation = hasExact ? "exact" : hasContains ? "contains" : "near";
					return {
						id: idx,
						relation,
						files: allFiles,
						members: [
							{ path: family.head, relation },
							...family.members.map((m) => ({ path: m.path, relation: m.relation })),
						],
						edges: [],
						pick: { ranked: [{ path: family.head, rank: 1, score: 1, reasons: [] }] },
					};
				});
				const exactDuplicateCount = cached.families.reduce(
					(sum, family) => sum + family.members.filter((m) => m.relation === "exact").length,
					0,
				);
				return {
					scans: [
						{
							dir: cached.locations[0] ?? this.workspaceProjectRoot,
							files: [],
							errors: [],
							families,
						},
					],
					familyCount: families.length,
					exactDuplicateCount,
					source: "cache",
				};
			}
			return {
				scans: [],
				familyCount: 0,
				exactDuplicateCount: 0,
				source: "blocked",
				globalScanBlocked: true,
				note: "No cached workspace duplicate scan is available yet, and the agent cannot trigger a full global dupey scan interactively because it can take minutes on large folders. Pass a specific subfolder in `path` (e.g. a folder found with filename search) for a fast scoped on-demand scan.",
			};
		}

		let targetDir = resolve(this.workspaceProjectRoot, rawPath);
		try {
			const info = statSync(targetDir);
			if (info.isFile()) targetDir = dirname(targetDir);
			else if (!info.isDirectory()) {
				return {
					scans: [],
					familyCount: 0,
					exactDuplicateCount: 0,
					source: "blocked",
					globalScanBlocked: true,
					note: `Target path ${targetDir} is not a readable directory.`,
				};
			}
		} catch {
			return {
				scans: [],
				familyCount: 0,
				exactDuplicateCount: 0,
				source: "blocked",
				globalScanBlocked: true,
				note: `Target path ${targetDir} does not exist.`,
			};
		}

		const outcome = await this.scanSingleDirectoryWithDupey(targetDir);
		if (!outcome.ok) {
			return {
				scans: [],
				familyCount: 0,
				exactDuplicateCount: 0,
				source: "blocked",
				globalScanBlocked: true,
				note: outcome.reason,
			};
		}
		const scan = outcome.scan;
		const hashes = new Map<string, number>();
		for (const file of scan.files) {
			if (typeof file.content_hash !== "string") continue;
			hashes.set(file.content_hash, (hashes.get(file.content_hash) ?? 0) + 1);
		}
		const exactDuplicateCount = [...hashes.values()].reduce((sum, size) => sum + Math.max(0, size - 1), 0);
		return {
			scans: [scan],
			familyCount: scan.families.length,
			exactDuplicateCount,
			source: "scoped-jit",
		};
	}

	async inspectParentFolderVersionsOnDemand(absPath: string): Promise<VersionFamilyLookup | undefined> {
		if (this.dupeyOptions === false) return undefined;
		const parentDir = dirname(resolve(absPath));
		const outcome = await this.scanSingleDirectoryWithDupey(parentDir);
		if (!outcome.ok) return undefined;
		const payload = convertDupeyScanToStoredFamilies(outcome.scan, [parentDir]);
		return lookupVersionFamilyInPayload(payload, absPath);
	}

	async scanDuplicateDocuments(
		options: { readonly excludeDirs?: readonly string[] } = {},
	): Promise<ScanDuplicateDocumentsDetails> {
		if (this.dupeyOptions === false) {
			return { scans: [], familyCount: 0, exactDuplicateCount: 0 };
		}
		// A search root inside a cloud or network folder is skipped whole and a cloud or network folder nested
		// under a root is excluded by name: `dupey scan` opens file contents, which would re-download a released
		// placeholder and re-read a network file over the wire.
		const cloudRoots = await this.cloudRoots();
		const scanRoots: { readonly path: string; readonly excludeDirs: string[] }[] = [];
		for (const searchPath of this.searchPaths) {
			const scope = cloudScope(searchPath, cloudRoots);
			if (scope.insideCloudRoot) continue;
			scanRoots.push({
				path: searchPath,
				excludeDirs: [...scope.nestedCloudRoots.map((root) => basename(root.path)), ...(options.excludeDirs ?? [])],
			});
		}
		const scans = await Promise.all(
			scanRoots.map(({ path, excludeDirs }) =>
				scanWithDupey(path, {
					...(this.dupeyOptions || {}),
					...(excludeDirs.length === 0 ? {} : { excludeDirs }),
				}),
			),
		);
		const familyCount = scans.reduce((count, scan) => count + scan.families.length, 0);
		const exactDuplicateCount = scans.reduce((count, scan) => {
			const hashes = new Map<string, number>();
			for (const file of scan.files) {
				if (typeof file.content_hash !== "string") continue;
				hashes.set(file.content_hash, (hashes.get(file.content_hash) ?? 0) + 1);
			}
			return count + [...hashes.values()].reduce((sum, size) => sum + Math.max(0, size - 1), 0);
		}, 0);
		return { scans, familyCount, exactDuplicateCount };
	}

	/**
	 * Reference memory for the current question: everything judged earlier in
	 * this conversation, up to 25 similar past questions, and matching
	 * long-term insights. Computed once per run (the datasource check and every
	 * model turn share it) so the similar-question search and its embedder call
	 * are not repeated and a fallback is reported once.
	 */
	private loadMemoryContextFor(query: string): Promise<MemoryContext> {
		if (this.memoryContextCache?.query === query) return this.memoryContextCache.context;
		const context = loadMemoryContext(this.memory, query, this.memoryContextOptions()).then((loaded) => {
			if (loaded.fallbackReason !== undefined) {
				this.routingDiagnostics.push({
					code: "memory-search-fallback",
					severity: "warning",
					message: loaded.fallbackReason,
					source: "memory",
				});
			}
			return loaded;
		});
		this.memoryContextCache = { query, context };
		return context;
	}

	private async withMemoryContext(messages: AgentMessage[]): Promise<AgentMessage[]> {
		if (this.lastQuery === undefined) return messages;
		if (this.memoryRunStart) {
			const context = await this.loadMemoryContextFor(this.lastQuery);
			// Requests that overlap each wait on the same load; the first to resume records the message.
			if (this.memoryRunStart) {
				this.memoryRunStart = false;
				let anchor: number | undefined;
				for (let index = messages.length - 1; index >= 0; index--) {
					const message = messages[index];
					if (message?.role === "user") {
						anchor = message.timestamp;
						break;
					}
				}
				if (!context.empty && anchor !== undefined) {
					this.memoryMessages.push({
						anchor,
						message: {
							role: "user",
							content: [{ type: "text", text: `<memory_context>\n${context.text}\n</memory_context>` }],
							timestamp: Date.now(),
						},
					});
				}
			}
		}
		return withMemoryMessages(messages, this.memoryMessages);
	}

	/**
	 * Where evidence came from, or undefined when this run may not see it.
	 * Datasource chunks carry a virtual path rooted at the skill name
	 * (`/kakao/default/...`), but the model sometimes maps a datasource hit to a
	 * bare chunk id. The evidence method then still names the datasource
	 * (`search_datasource_kakao_work`, `datasource:kakao`, `kakao-work-lexical`):
	 * both sides collapse every non-alphanumeric to `_` exactly like generated
	 * tool names, and a datasource id that appears as a whole token attributes
	 * it; longer ids are checked first so `kakao-work` wins over `kakao`.
	 * Indexed files are absolute paths under a search path; web evidence is a URL.
	 * Memory is global (shared across workspaces and configs), so evidence from
	 * an unconfigured datasource, and evidence with no recognizable origin, is
	 * never attributed.
	 */
	private evidenceAttribution(
		catalog: readonly DatasourceCatalogEntry[],
	): (evidence: { readonly source: string; readonly method: string }) => string | undefined {
		const datasourceByRoot = new Map(catalog.map((entry) => [entry.name, entry.datasourceId]));
		const nonDatasourceRoots = new Set(
			this.datasourceSkills.map((skill) => skill.describe().name).filter((name) => !datasourceByRoot.has(name)),
		);
		const methodToken = (value: string): string => `_${value.toLowerCase().replace(/[^a-z0-9]+/gu, "_")}_`;
		const idsLongestFirst = catalog.map((entry) => entry.datasourceId).sort((a, b) => b.length - a.length);
		// Retrieval reports real paths (MinSync resolves symlinks; macOS /var is /private/var), so a root matches by its
		// configured spelling and by its real path.
		const localRoots = [
			...new Set(
				this.configuredSearchPaths.flatMap((configuredRoot) => {
					let real = configuredRoot;
					try {
						real = realpathSync(configuredRoot);
					} catch {
						// A missing root keeps only its configured spelling.
					}
					return [configuredRoot, real].map((path) => path.replaceAll("\\", "/").replace(/\/+$/u, ""));
				}),
			),
		];
		return ({ source, method }) => {
			if (/^https?:\/\//u.test(source)) return "web";
			const normalizedSource = source.replaceAll("\\", "/");
			for (const localRoot of localRoots) {
				if (normalizedSource === localRoot || normalizedSource.startsWith(`${localRoot}/`)) return "local files";
			}
			const root = normalizedSource.startsWith("/") ? (normalizedSource.split("/")[1] ?? "") : "";
			if (nonDatasourceRoots.has(root)) return undefined;
			const byRoot = datasourceByRoot.get(root);
			if (byRoot !== undefined) return byRoot;
			const tokens = methodToken(method);
			return idsLongestFirst.find((id) => tokens.includes(methodToken(id)));
		};
	}

	/** Options shared by the prompt injection and the `check_memory` tool; rebuilt on every call because datasource configuration follows live settings. */
	private memoryContextOptions(): MemoryContextOptions {
		const whereFound = this.evidenceAttribution(this.listDatasources());
		const insightSources = new Set(this.listDatasources().map((entry) => entry.datasourceId));
		return {
			conversationId: this.conversationId,
			isVisible: (record) => whereFound(record) !== undefined,
			isInsightVisible: (insight) =>
				insight.recommendedSources.every((source) => whereFound({ source, method: "" }) !== undefined) &&
				insight.recommendedMethods.every(
					(method) =>
						!method.startsWith("search_datasource_") ||
						[...insightSources].some((id) => method.includes(id.replace(/[^a-zA-Z0-9]+/gu, "_"))),
				),
			...(this.memoryEmbedder !== undefined ? { embedder: this.memoryEmbedder } : {}),
			vectorStorePath: this.memoryVectorPath,
		};
	}

	/** Remember which query and method surfaced each retrieval result, so cited evidence can be traced back. */
	private rememberEvidenceOrigins(
		query: string | undefined,
		method: string,
		results: readonly { readonly source?: string; readonly excerpt: string }[],
	): void {
		if (query === undefined) return;
		for (const result of results) {
			this.evidenceOrigins.add({ query, method, source: result.source ?? "", content: result.excerpt });
		}
	}

	/**
	 * After the final answer: map every cited evidence back to the search query
	 * and method that found it, ask Jev (one batched call, evidence judged in
	 * parallel) whether it really supports the answer sentence it backs, and
	 * keep only what clears the threshold. A failed judgment stores nothing and
	 * says why.
	 */
	private async recordJudgedEvidence(
		sessionId: string,
		question: string,
		details: AutoRAGResultsDetails,
		options?: { readonly deferSave?: boolean },
	): Promise<SearchDocumentDiagnostic | undefined> {
		const pending = await this.judgeEvidenceForMemory(sessionId, question, details);
		return pending === undefined ? undefined : this.commitJudgedEvidence(pending, options);
	}

	private async judgeEvidenceForMemory(
		sessionId: string,
		question: string,
		details: AutoRAGResultsDetails,
	): Promise<PendingEvidenceJudgment | undefined> {
		if (details.mapping.length === 0) return undefined;
		const resultByNumber = new Map(details.results.map((result) => [result.number, result]));
		const units: MemoryEvidenceUnit[] = [];
		for (const entry of details.mapping) {
			const result = resultByNumber.get(entry.number);
			const refs = normalizeEntryEvidenceRefs(entry);
			if (result === undefined || refs.length === 0) continue;
			for (const ref of refs) {
				const excerpt = (ref.excerpt ?? ref.content ?? "").slice(0, MEMORY_EXCERPT_CHARACTERS);
				if (excerpt.length === 0) continue;
				const origin = this.evidenceOrigins.resolve(ref);
				const searchQuery = origin?.query ?? question;
				const method = origin?.method ?? ref.method;
				const id = `${entry.number}:${ref.stableEvidenceId}`;
				units.push({
					id,
					chunkKey: citedChunkKey(ref),
					resultNumber: entry.number,
					title: result.title,
					summary: result.summary,
					searchQuery,
					method,
					excerpt,
					record: {
						id: `${sessionId}:${ref.stableEvidenceId}`,
						sessionId,
						conversationId: this.conversationId,
						question,
						searchQuery,
						method,
						source: ref.source,
						stableEvidenceId: ref.stableEvidenceId,
						resultNumber: entry.number,
						title: result.title,
						excerpt,
					},
				});
			}
		}
		if (units.length === 0) return undefined;
		const judgment = await judgeEvidence(this.jevJudge, { question, answer: details.answer, units });
		return { judgment, units };
	}

	private commitJudgedEvidence(
		pending: PendingEvidenceJudgment,
		options?: { readonly deferSave?: boolean },
	): SearchDocumentDiagnostic {
		const { judgment, units } = pending;
		if (judgment.fallbackReason !== undefined) this.rankingRun?.supported(undefined);
		else {
			const support = new Map<string, number>();
			for (const unit of units) {
				const probability = judgment.probabilities[unit.id];
				if (probability !== undefined)
					support.set(unit.chunkKey, Math.max(support.get(unit.chunkKey) ?? 0, probability));
			}
			this.rankingRun?.supported(support);
		}
		const diagnostic: SearchDocumentDiagnostic =
			judgment.fallbackReason !== undefined
				? {
						code: "evidence-judgment-fallback",
						severity: "warning",
						message: `Jev evidence judgment was unavailable; nothing was added to memory. ${judgment.fallbackReason}`,
						source: "memory",
					}
				: {
						code: "evidence-judged",
						severity: "info",
						message: `Jev judged ${Object.keys(judgment.probabilities).length} of ${units.length} cited evidence; ${judgment.kept.length} supported the question (p >= ${EVIDENCE_SUPPORT_THRESHOLD}) and were added to memory.`,
						source: "memory",
					};
		if (judgment.kept.length === 0) return diagnostic;
		const now = Date.now();
		const keptIds = new Set(judgment.kept);
		this.memory.recordJudgedEvidence(
			units
				.filter((unit) => keptIds.has(unit.id))
				.map((unit) => ({ ...unit.record, probability: judgment.probabilities[unit.id] ?? 0, createdAt: now })),
		);
		if (options?.deferSave !== true) this.memory.save();
		return diagnostic;
	}

	/**
	 * Start a background retrain when the settings ask for one and the log has grown enough. Fire and forget: the
	 * answer never waits on it, one runs at a time per process (and one per memory directory, through the claim lock),
	 * and a failure is dropped here because every attempt is recorded where `autorag ltr status` shows it.
	 */
	private maybeAutoTrainLtr(): void {
		if (this.ltrSettings.autoTrain?.enabled !== true || this.ltrTraining !== undefined) return;
		this.ltrTraining = runAutoTrain({ memoryPath: this.memoryFilePath, settings: this.ltrSettings })
			.catch(() => undefined)
			.finally(() => {
				this.ltrTraining = undefined;
			});
	}

	/**
	 * Freeze the run's ranking candidates and labels and append them to the learning-to-rank log. Features are taken
	 * as they are now, at serve time: the memory prior counts only evidence judged before the run started, and the
	 * similar-question prior is the one this run's memory context actually found (missing when it was never loaded,
	 * so logging never triggers an extra embedding call). A failed write is reported and never fails the search.
	 */
	private async persistRankingRun(details: AutoRAGResultsDetails): Promise<SearchDocumentDiagnostic | undefined> {
		const run = this.rankingRun;
		const path = this.rankingLogPath;
		this.rankingRun = undefined;
		if (run === undefined || path === undefined) return undefined;
		const cachedContext = this.memoryContextCache?.query === this.lastQuery ? this.memoryContextCache : undefined;
		const similarQuestions = cachedContext === undefined ? undefined : (await cachedContext.context).related;
		const record = run.finish({
			finalCitationKeys: details.mapping.flatMap((entry) =>
				(entry.evidenceRefs.length > 0 ? entry.evidenceRefs : [entry]).map((ref) => citedChunkKey(ref)),
			),
			finishedAt: Date.now(),
			priorEvidence: this.memory.getJudgedEvidence(),
			...(similarQuestions !== undefined ? { similarQuestions } : {}),
			origin: this.evidenceAttribution(this.listDatasources()),
		});
		if (record.candidates.length === 0) return undefined;
		try {
			const store = new RankingLogStore(path);
			try {
				store.append(record);
			} finally {
				store.close();
			}
			this.maybeAutoTrainLtr();
			return undefined;
		} catch (error) {
			return {
				code: "ranking-log-failed",
				severity: "warning",
				message: `The learning-to-rank log could not record this search; the answer is unaffected. ${error instanceof Error ? error.message : String(error)}`,
				source: "memory",
			};
		}
	}

	private async resolveSessionModel(): Promise<{
		readonly model: Model<Api>;
		readonly apiKey?: string;
		readonly providerApiKeys?: Readonly<Record<string, string>>;
	}> {
		const boundModel = this.boundPiRuntime?.session.model as Model<Api> | undefined;
		if (boundModel !== undefined) {
			const auth = await this.boundPiRuntime?.session.modelRuntime.getAuth(boundModel);
			const apiKey = auth?.auth.apiKey;
			return {
				model: boundModel,
				...(apiKey !== undefined ? { apiKey, providerApiKeys: { [boundModel.provider]: apiKey } } : {}),
			};
		}
		if (this.configuredModel !== undefined) {
			return {
				model: this.configuredModel,
				...(this.apiKey !== undefined ? { apiKey: this.apiKey } : {}),
				...(this.providerApiKeys !== undefined ? { providerApiKeys: this.providerApiKeys } : {}),
			};
		}
		const local = loadLocalAutoRAGModel();
		return {
			model: local.model,
			apiKey: local.apiKey,
			providerApiKeys: { [local.provider]: local.apiKey },
		};
	}

	private async createSearchSession(
		resolved: {
			readonly model: Model<Api>;
			readonly apiKey?: string;
			readonly providerApiKeys?: Readonly<Record<string, string>>;
		},
		systemPrompt: string,
	): Promise<AutoRAGSearchSession> {
		if (this.boundPiRuntime !== undefined) {
			const session = this.boundPiRuntime.session;
			return {
				agent: session.agent,
				piSession: session,
				prompt: (prompt, display) => this.promptBoundSession(session, prompt, display?.question),
				abort: async () => session.abort(),
				dispose: () => {},
			};
		}
		// The ids a datasource can filter on are part of its tool's description, so read them before the tools are declared.
		await this.refreshSearchFilters();
		const piSession = await createAutoRAGPiSession({
			cwd: this.workspaceProjectRoot,
			agentDir: this.piAgentDir,
			sessionDir: this.piSessionDir,
			persistSession: this.persistPiSessions,
			model: resolved.model,
			apiKey: resolved.apiKey,
			providerApiKeys: resolved.providerApiKeys,
			getSystemPrompt: () => systemPrompt,
			customTools: this.steerableTools(),
			// The model sees each steer framed as a correction of the running search.
			contextTransform: (messages) => this.withMemoryContext(this.withFramedSteers(messages)),
			extensionFactories: [
				this.permissionGate,
				this.parsedMirrorTools,
				this.progressivePrefetchExtension,
				this.jevExtension,
				this.cloudRelease,
				this.subagentExtension,
			],
			extensionToolNames: [JEV_TOOL_NAME, ...this.subagentToolNames()],
		});
		const agent = piSession.session.agent;
		return {
			agent,
			piSession: piSession.session,
			prompt: async (prompt) => piSession.session.prompt(prompt, { source: "extension" }),
			abort: async () => piSession.session.abort(),
			dispose: () => piSession.dispose(),
		};
	}

	private async promptBoundSession(
		session: AutoRAGPiSession["session"],
		text: string,
		question: string | undefined,
	): Promise<void> {
		if (this.terminal === undefined) return session.prompt(text, { source: "extension" });
		if (question === undefined) {
			return session.sendCustomMessage(
				{ customType: TURN_CONTEXT_TYPE, content: [{ type: "text", text }], display: false },
				{ triggerTurn: true },
			);
		}
		const generated = text !== question;
		if (generated) this.pendingTurn.set(text);
		this.ownPrompt = question;
		try {
			await session.prompt(question, {
				source: "extension",
				...(generated ? { expandPromptTemplates: false } : {}),
			});
		} finally {
			this.pendingTurn.take();
			this.ownPrompt = undefined;
		}
	}

	private takeOwnPrompt(text: string): boolean {
		if (this.ownPrompt !== text) return false;
		this.ownPrompt = undefined;
		return true;
	}

	private configureSearchSession(session: AutoRAGSearchSession): readonly (() => void)[] {
		const unsubscribers = [...this.listeners].map((listener) => session.agent.subscribe(listener));
		unsubscribers.push(
			session.agent.subscribe((event) => {
				this.recordSearchToolEvent(event);
				if (event.type === "message_start") this.noteDeliveredMessage(event.message);
				// A user message starts each model request; queued steers go out with it.
				if (event.type === "message_start" && startsModelRequest(event.message)) this.steersReachedModel();
			}),
		);
		return unsubscribers;
	}

	private noteDeliveredMessage(message: AgentMessage): void {
		const turn = this.terminalTurn;
		if (turn === undefined || message.role !== "user") return;
		const key = steerKey(message);
		const text = userMessageText(message);
		if (turn.asked && key !== undefined && text !== undefined && this.interactive.steerTexts.has(text))
			this.deliveredSteers.add(key);
		turn.asked = true;
	}

	private withFramedSteers(messages: AgentMessage[]): AgentMessage[] {
		if (this.terminal === undefined)
			return frameSteers(messages, (message) => {
				const text = userMessageText(message);
				return text !== undefined && this.interactive.steerTexts.has(text);
			});
		return frameSteers(messages, (message) => {
			const key = steerKey(message);
			return key !== undefined && this.deliveredSteers.has(key);
		});
	}

	private recordSearchToolEvent(event: AgentEvent): void {
		this.noteReadFile(event);
		if (event.type === "tool_execution_start") {
			const intent =
				typeof event.args === "object" &&
				event.args !== null &&
				typeof (event.args as { i?: unknown }).i === "string"
					? (event.args as { i: string }).i
					: undefined;
			this.activeEvidenceBoard?.onToolStart(event.toolCallId, event.toolName, event.args, intent);
		}
		if (event.type === "tool_execution_end") {
			const preview = Array.isArray(event.result?.content)
				? event.result.content
						.map((part: { type?: string; text?: string }) =>
							part.type === "text" && typeof part.text === "string" ? part.text : "",
						)
						.join(" ")
						.slice(0, 320)
				: undefined;
			this.activeEvidenceBoard?.onToolEnd(event.toolCallId, event.toolName, undefined, preview);
		}
		if (event.type === "tool_execution_end" && this.toolBurstGuard.record(event.toolName)) {
			if (!this.interactive.harnessAbort) {
				this.routingDiagnostics.push({
					code: "tool-call-burst",
					severity: "warning",
					message: `Stopped the run: ${event.toolName} was called in a runaway loop (more than the allowed calls per window). Run duration and total tool-call count are not limited.`,
				});
			}
			this.interactive.harnessAbort = true;
			void this.activeSession?.abort();
		}
		if (
			event.type === "tool_execution_start" &&
			(this.searchToolNames.has(event.toolName) || event.toolName === "grep")
		) {
			const query: unknown = event.toolName === "grep" ? event.args?.pattern : event.args?.query;
			if (typeof query === "string") this.searchToolQueries.set(event.toolCallId, query);
			const window = windowForTrace(event.args);
			if (window !== undefined) this.searchToolWindows.set(event.toolCallId, window);
			return;
		}
		if (event.type !== "tool_execution_end" || !this.lastQuery) return;
		if (!this.searchToolNames.has(event.toolName) && event.toolName !== "grep") return;
		const details = event.result.details as
			| {
					method?: string;
					sources?: readonly string[];
					resultCount?: number;
					results?: readonly SearchDocumentRetrievalTraceResult[];
			  }
			| undefined;
		if (Array.isArray(details?.results)) {
			const calledQuery = this.searchToolQueries.get(event.toolCallId);
			this.searchToolQueries.delete(event.toolCallId);
			const calledWindow = this.searchToolWindows.get(event.toolCallId);
			this.searchToolWindows.delete(event.toolCallId);
			this.retrievalTrace.push({
				tool: event.toolName,
				...(calledQuery !== undefined ? { query: calledQuery } : {}),
				...(calledWindow !== undefined ? { window: calledWindow } : {}),
				resultCount:
					typeof details?.resultCount === "number" ? details.resultCount : (details?.results?.length ?? 0),
				results: details?.results ?? [],
			});
			this.rememberEvidenceOrigins(
				calledQuery ?? this.lastQuery,
				details?.method ?? event.toolName,
				details?.results ?? [],
			);
			const discovered: RetrievalResult[] = [];
			for (const [index, entry] of (details?.results ?? []).entries()) {
				if (entry.source === undefined || entry.source.trim().length === 0) continue;
				discovered.push({
					id: `${event.toolName}:${index}:${entry.source}`,
					source: entry.source,
					content: entry.excerpt,
					score: entry.score ?? Math.max(0.2, 0.85 - index * 0.05),
					metadata: {
						...(entry.metadata ?? {}),
						method: details?.method ?? event.toolName,
					},
				});
			}
			if (discovered.length > 0) {
				this.activeEvidenceBoard?.addRetrievalResults(details?.method ?? event.toolName, discovered, true);
			}
		}
	}

	/** `subagent` when the host registered subagents, else nothing (pi's allow-list then keeps it out). */
	private subagentToolNames(): readonly string[] {
		return this.subagents.length > 0 ? [SUBAGENT_TOOL_NAME] : [];
	}

	/** The host subagents this agent offers, sorted by name. */
	get registeredSubagents(): readonly SubagentDefinition[] {
		return this.subagents;
	}

	private currentSystemPromptConfig(models: Partial<SystemPromptConfig> = {}): SystemPromptConfig {
		return {
			...this.baseSystemPromptConfig,
			enforceExcludePaths: !this.allowExcludedToolAccess && this.excludePaths.length > 0,
			...models,
		};
	}

	/** The approval gate's controller: read or switch the permission mode of this agent's sessions. */
	get permissionControl(): PermissionController {
		return this.permissions;
	}

	/** The route mode controller: read or switch between `auto` (Jev routing) and explicit routes. */
	get routeModeControl(): RouteModeController {
		return this.routeModes;
	}

	subscribe(listener: Parameters<Agent["subscribe"]>[0]): () => void {
		this.listeners.add(listener);
		return () => {
			this.listeners.delete(listener);
		};
	}

	private noteCheckedSource(source: string): void {
		this.terminalTurn?.checked.set(source.normalize("NFC"), source);
	}

	private noteReadFile(event: AgentEvent): void {
		const reads = this.terminalTurn?.reads;
		if (reads === undefined) return;
		if (event.type === "tool_execution_end") {
			const read = reads.get(event.toolCallId);
			reads.delete(event.toolCallId);
			if (read !== undefined && !event.isError && !isUnreadResult(event.result, read)) this.noteCheckedSource(read);
			return;
		}
		if (event.type !== "tool_execution_start" || event.toolName !== "read") return;
		const path: unknown = event.args?.path;
		if (typeof path !== "string" || path.trim() === "") return;
		const source = resolve(this.workspaceProjectRoot, path);
		if (source.split(sep).includes(".autorag")) return;
		if (this.isAllowedLocalCitationFile(source)) reads.set(event.toolCallId, source);
	}

	private publishSources(
		details: AutoRAGResultsDetails,
		counts: { readonly removed: number; readonly unresolved: number; readonly rejectedSources: readonly string[] },
	): void {
		const turn = this.terminalTurn;
		if (this.terminal === undefined || turn === undefined) return;
		const cited = details.mapping.map(({ number, source, evidenceRefs }) => ({
			number,
			source,
			locations: evidenceRefs.map(sourceLocation),
		}));
		const citedKeys = new Set(cited.map(({ source }) => source.normalize("NFC")));
		try {
			this.terminal.showSources({
				question: turn.question,
				cited,
				checked: [...turn.checked].filter(([key]) => !citedKeys.has(key)).map(([, source]) => source),
				removed: counts.removed,
				unresolved: counts.unresolved,
				rejected: counts.rejectedSources.filter((source) => !citedKeys.has(source.normalize("NFC"))),
				elapsedMs: Math.max(0, Date.now() - this.searchProgress.snapshot().startedAt),
			});
		} catch {}
	}

	private terminalHost(settings: SettingsManager, openTarget: (url: string) => void): TerminalHost {
		const configPath = this.selfConfig?.configPath;
		return {
			version: this.welcomeVersion ?? "",
			cwd: this.workspaceProjectRoot,
			get configured() {
				return configPath !== undefined && existsSync(configPath);
			},
			...(configPath === undefined ? {} : { configPath }),
			settings,
			progress: this.searchProgress,
			routeModes: this.routeModes,
			permissions: this.permissions,
			numbers: this.citationNumbers,
			folders: () => [
				...this.configuredSearchPaths.map((path) => ({ path, available: existsSync(path) })),
				...this.unavailableSearchPaths.map((path) => ({ path, available: false })),
			],
			datasources: () => this.listDatasources(),
			runtimeState: this.runtimeState,
			isCitableFile: (path) => this.isAllowedLocalCitationFile(path),
			evidenceSource: (id) => this.evidenceLedger.lookup(id, { allowLocalFiles: false })[0]?.source,
			readIndex: () => {
				const progress = readRefreshProgress(this.workspaceProjectRoot);
				return {
					progress,
					ownerAlive: progress !== undefined && isRefreshOwnerAlive(progress),
					indexBuilt: existsSync(refreshReadinessPath(this.workspaceProjectRoot)) || this.minSyncMethod.isReady(),
					engineMissing: this.minSyncMethod.needsManualInstall(),
				};
			},
			embeddingHealth: () => this.embedder.health(),
			refreshStatus: () => this.getRefreshStatus(),
			refresh: (options) => this.refresh(false, options),
			find: async (query, signal) => {
				const { results, diagnostics } = await this.retrieveWithDiagnostics(query, {
					topK: TERMINAL_FIND_LIMIT,
					signal,
				});
				const problems = diagnostics.filter(({ severity }) => severity !== "info").map(({ message }) => message);
				return { results, problems: [...new Set(problems)] };
			},
			duplicates: async () =>
				this.dupeyOptions === false
					? undefined
					: this.scanDuplicateDocuments({ excludeDirs: WORKSPACE_STATE_DIRS }),
			previewSource: (source) => this.previewDatasource(source),
			openTarget,
			searchRunning: () => this.interactive.run !== undefined,
			interrupt: () => this.abort(),
			queuedQuestions: () => [...this.interactive.followUps],
			takeQueuedQuestions: () => this.interactive.followUps.splice(0),
			whenIdle: () => this.waitForIdle(),
		};
	}

	interactiveSessionPath(id: string): Promise<string> {
		return resolveSessionPath(id, this.workspaceProjectRoot, this.piSessionDir);
	}

	private askWriteAccess(ui: TerminalUi, reason: string): Promise<boolean> {
		const turn = this.terminalTurn;
		if (turn === undefined) return ui.requestWriteAccess(reason);
		turn.writeAccess ??= ui.requestWriteAccess(reason);
		return turn.writeAccess;
	}

	private leftSession(): boolean {
		return this.terminalTurn?.left.signal.aborted === true;
	}

	private leaveSession(): void {
		const state = this.interactive;
		state.steerTexts.clear();
		state.followUps.length = 0;
		state.queuedSteers.length = 0;
		state.preSessionSteers.length = 0;
		state.nextSubmitIsFollowUp = false;
		if (this.terminalTurn === undefined) return;
		this.terminalTurn.left.abort();
		this.abort();
		this.searchProgress.end();
	}

	private noteInputSession(pi: ExtensionAPI): void {
		if (this.terminal !== undefined) this.inputPi = pi;
	}

	async createPiInteractiveRuntime(options: AutoRAGInteractiveOptions = {}): Promise<AutoRAGPiInteractiveRuntime> {
		const resolved = this.configuredModel === undefined ? undefined : await this.resolveSessionModel();
		// Loaded on demand: the bridge is large and most sessions never enable it.
		const telegramBridge = this.telegram ? (await import("@llblab/pi-telegram")).default : undefined;
		// ask_user opens a dialog at the terminal. A session a chat bridge drives has nobody there to answer it
		// (Discord brings its own question tool), so the tool is offered only when the terminal is the user's.
		const askUser = !this.discordRemote && !this.telegram && this.piExtensionPaths === undefined;
		const settings =
			options.terminal === undefined
				? undefined
				: SettingsManager.create(this.workspaceProjectRoot, this.piAgentDir ?? getAgentDir());
		const ui =
			settings === undefined
				? undefined
				: options.terminal?.(this.terminalHost(settings, options.openTarget ?? (() => undefined)));
		const terminalControls =
			ui === undefined ? undefined : { keysActive: () => ui.acceptsGlobalKeys(), selectWith: () => ui.select };
		const writeApprovals =
			ui === undefined ? undefined : new WriteApprovals(this.permissions, this.permissionGateOptions.surface);
		const runtime = await createAutoRAGPiInteractiveRuntime({
			cwd: this.workspaceProjectRoot,
			agentDir: this.piAgentDir,
			sessionDir: this.piSessionDir,
			persistSession: this.persistPiSessions,
			...(options.sessionPath === undefined ? {} : { sessionPath: options.sessionPath }),
			...(options.continueRecent === undefined ? {} : { continueRecent: options.continueRecent }),
			...(ui === undefined || settings === undefined
				? {}
				: {
						terminal: {
							ui,
							settings,
							takeTurnContext: () => this.pendingTurn.take(),
							takeOwnPrompt: (text) => this.takeOwnPrompt(text),
							leaveSession: () => this.leaveSession(),
						},
					}),
			...(resolved === undefined
				? {}
				: {
						model: resolved.model,
						...(resolved.apiKey !== undefined ? { apiKey: resolved.apiKey } : {}),
						...(resolved.providerApiKeys !== undefined ? { providerApiKeys: resolved.providerApiKeys } : {}),
					}),
			getSystemPrompt: () =>
				buildSystemPrompt(
					this.currentSystemPromptConfig({
						modelId: this.boundPiRuntime?.session.model?.id ?? resolved?.model.id,
						...(askUser ? { toolNames: [...this.baseSystemPromptConfig.toolNames, ASK_USER_TOOL_NAME] } : {}),
					}),
				),
			// The model sees each steer framed as a correction of the running search;
			// the transcript, pi's queue display, and Esc/dequeue restores keep the user's words.
			contextTransform: async (messages) => {
				const remembered = await this.withMemoryContext(
					this.withFramedSteers(
						messages.filter(
							(message) => !(message.role === "custom" && message.customType === RERANK_FAILED_TYPE),
						),
					),
				);
				return ui === undefined ? remembered : terminalContext(remembered);
			},
			customTools:
				writeApprovals === undefined
					? this.steerableTools()
					: this.steerableTools().map((tool) => writeApprovals.guard(tool)),
			onInput: (input, pi) => this.routeInteractiveInput(input, pi),
			isSearchRunning: () => this.interactive.run !== undefined,
			onKey: (key) => this.handleInteractiveKey(key),
			extensionFactories: [
				ui === undefined || terminalControls === undefined || writeApprovals === undefined
					? this.permissionGate
					: createPermissionGate({
							...this.permissionGateOptions,
							...terminalControls,
							terminal: true,
							writeApprovals,
							...(askUser ? { requestWriteAccess: (reason: string) => this.askWriteAccess(ui, reason) } : {}),
						}),
				terminalControls === undefined
					? this.routeModeControls
					: createRouteModeControls({ controller: this.routeModes, ...terminalControls, terminal: true }),
				this.parsedMirrorTools,
				this.progressivePrefetchExtension,
				this.cloudRelease,
				createUserRequestPersistence(this.userRequests),
				createEvidencePersistence(this.evidenceLedger, this.citationNumbers, this.conversationQueries),
				...(ui === undefined
					? [createSearchProgressExtension(this.searchProgress, () => keyText("app.interrupt"))]
					: [trackModelStreaming(this.searchProgress)]),
				createEmbeddingControls({
					...(terminalControls === undefined ? {} : { ...terminalControls, terminal: true }),
					embedder: this.embedder,
					remote: remoteEmbedderFromMinSync(this.minSyncEmbedderConfig) !== undefined,
					resolveMinSyncBinary: () =>
						resolveMinSyncBinary({
							root: this.workspaceProjectRoot,
							...(this.minSyncBinaryPath === undefined ? {} : { binaryPath: this.minSyncBinaryPath }),
							autoInstall: false,
						}),
				}),
				this.jevExtension,
				writeApprovals === undefined || this.subagents.length === 0
					? this.subagentExtension
					: (pi) => pi.registerTool(toToolDefinition(writeApprovals.guard(createSubagentTool(this.subagents)))),
				...(telegramBridge !== undefined ? [telegramBridge] : []),
				...(this.discordRemote ? [this.discordRemoteExtension()] : []),
			],
			extensionToolNames: [
				JEV_TOOL_NAME,
				...this.subagentToolNames(),
				...(this.discordRemote ? DISCORD_REMOTE_TOOL_NAMES : []),
				...(askUser ? [ASK_USER_TOOL_NAME] : []),
			],
			...(this.updateNotice === undefined ? {} : { updateNotice: this.updateNotice }),
			...(askUser
				? { extensionPaths: [resolveAskUserExtensionPath()] }
				: this.piExtensionPaths === undefined
					? {}
					: { extensionPaths: this.piExtensionPaths }),
			...(this.piExtensionFlags === undefined ? {} : { extensionFlags: this.piExtensionFlags }),
		});
		this.boundPiRuntime = runtime.runtime;
		this.terminal = ui;
		this.askUserOffered = askUser;
		this.schedulePastChatsSync();
		const dispose = runtime.dispose;
		return {
			...runtime,
			dispose: async () => {
				if (this.boundPiRuntime === runtime.runtime) {
					this.boundPiRuntime = undefined;
					this.terminal = undefined;
					this.askUserOffered = false;
					this.inputPi = undefined;
					// A disposed session must not receive later numbers.
					this.citationNumbers.setSink(undefined);
					this.conversationQueries.setSink(undefined);
				}
				await dispose();
			},
		};
	}

	/**
	 * Discord messages enter the same machinery as typed input: a new search when
	 * idle, a steer of the running one otherwise (queued as a follow-up question
	 * once the search can no longer take it).
	 */
	private discordRemoteExtension(): ExtensionFactory {
		return createDiscordRemoteExtension({
			submit: (text, pi) => {
				const state = this.interactive;
				this.noteInputSession(pi);
				if (state.run === undefined) {
					this.userRequests.record(text);
					this.startInteractiveQuery(text, pi);
				} else if (!this.steer(text)) {
					this.userRequests.record(text);
					state.followUps.push(text);
				}
			},
			isRunning: () => this.interactive.run !== undefined,
			onRunSettled: (callback) => void this.waitForIdle().then(callback),
		});
	}

	/**
	 * The session's custom tools, with retrieval and web reads interruptible by a
	 * steer: stopping them loses no side effect. bash and the file tools are pi
	 * built-ins and never pass through here.
	 */
	private steerableTools(): AgentTool[] {
		return this.tools
			.filter((tool) => !ALL_PI_BUILTIN_TOOL_NAMES.includes(tool.name as (typeof ALL_PI_BUILTIN_TOOL_NAMES)[number]))
			.map((tool) =>
				this.searchToolNames.has(tool.name) ||
				tool.name === WEB_SEARCH_TOOL_NAME ||
				tool.name === WEB_FETCH_TOOL_NAME
					? this.interruptibleBySteer(tool)
					: tool,
			);
	}

	/**
	 * Lets a steer cut a retrieval tool short, like an interruptible wait in pi:
	 * the tool's signal also aborts on the steer, and the call resolves at once
	 * with a skipped result telling the model to retry if the search still
	 * matters, so the steer reaches the model before the next request.
	 */
	private interruptibleBySteer(tool: AgentTool): AgentTool {
		return {
			...tool,
			execute: async (toolCallId, params, signal, onUpdate) => {
				const steer = this.interactive.steerInterrupt.signal;
				if (steer.aborted) return skippedBySteer(tool.name);
				const combined = signal === undefined ? steer : AbortSignal.any([signal, steer]);
				let onSteer = (): void => {};
				const steered = new Promise<"steered">((resolve) => {
					onSteer = () => resolve("steered");
					steer.addEventListener("abort", onSteer, { once: true });
				});
				try {
					const outcome = await Promise.race([tool.execute(toolCallId, params, combined, onUpdate), steered]);
					return outcome === "steered" ? skippedBySteer(tool.name) : outcome;
				} catch (error) {
					// The steer's abort surfaced as the tool's own error: report the skip, not a failure.
					if (steer.aborted && signal?.aborted !== true) return skippedBySteer(tool.name);
					throw error;
				} finally {
					steer.removeEventListener("abort", onSteer);
				}
			},
		};
	}

	/**
	 * Resolve the model's inline `[eN]` citations against this run's evidence and derive the structured results.
	 * Every cited chunk is first checked for relevance to the sentence that cites it and to what
	 * the user typed in this conversation; a chunk Jev finds unrelated (a table of contents, a footer) is dropped
	 * from the citations before the answer is returned or judged for memory.
	 */
	private async deriveAnswer(text: string): Promise<AutoRAGResultsDetails> {
		this.terminalTurn?.left.signal.throwIfAborted();
		if (this.terminalTurn !== undefined) this.terminalTurn.answered = true;
		const options: LookupEvidenceOptions = {
			allowLocalFiles: true,
			isAllowedLocalFile: (filePath) => this.isAllowedLocalCitationFile(filePath),
		};
		let excludedChunks: ReadonlySet<string> | undefined;
		let removedSources: readonly string[] = [];
		const chunks = citedChunks(text, this.evidenceLedger, options);
		const relevance = await judgeCitationRelevance(this.jevJudge, {
			userMessages: this.conversationQueries.all(),
			chunks,
		});
		this.terminalTurn?.left.signal.throwIfAborted();
		this.rankingRun?.cited(
			chunks.map((chunk) => chunk.key),
			relevance.fallbackReason === undefined ? relevance.probabilities : undefined,
		);
		if (relevance.fallbackReason !== undefined) {
			this.routingDiagnostics.push({
				code: "citation-relevance-fallback",
				severity: "warning",
				message: `Jev citation relevance check was unavailable; every citation was kept. ${relevance.fallbackReason}`,
				source: "agent",
			});
		} else if (relevance.rejected.size > 0) {
			excludedChunks = relevance.rejected;
			removedSources = [
				...new Set(chunks.filter((chunk) => relevance.rejected.has(chunk.key)).map((chunk) => chunk.source)),
			];
		}
		const derived = deriveResultsFromAnswer(text, this.evidenceLedger, {
			...options,
			numbers: this.citationNumbers,
			...(excludedChunks !== undefined ? { excludedChunks } : {}),
		});
		// The answer is derived after the turn's last session event: persist its new numbers and queries now.
		this.citationNumbers.flush();
		this.conversationQueries.flush();
		this.publishSources(derived.details, {
			removed: excludedChunks?.size ?? 0,
			unresolved: this.terminal === undefined ? 0 : countUnresolvedCitations(text, this.evidenceLedger, options),
			rejectedSources: removedSources,
		});
		this.routingDiagnostics.push(...derived.diagnostics);
		if (excludedChunks !== undefined) {
			this.routingDiagnostics.push({
				code: "citation-irrelevant",
				severity: "info",
				message: `Jev found ${excludedChunks.size} cited chunk(s) unrelated to the sentence that cites them or to what the user asked (P(relevant) < ${CITATION_RELEVANCE_FLOOR}) and removed them from the citations: ${removedSources.join(", ")}.`,
				source: "agent",
			});
		}
		return derived.details;
	}

	private routeInteractiveInput(input: AutoRAGInteractiveInput, pi: ExtensionAPI): AutoRAGInputDisposition {
		const state = this.interactive;
		this.noteInputSession(pi);
		const followUp = input.streamingBehavior === "followUp" || state.nextSubmitIsFollowUp;
		state.nextSubmitIsFollowUp = false;
		if (state.run === undefined) {
			this.userRequests.record(input.text);
			this.startInteractiveQuery(input.text, pi);
			return { kind: "handled" };
		}
		if (followUp) {
			this.userRequests.record(input.text);
			state.followUps.push(input.text);
			return { kind: "handled" };
		}
		if (input.streamingBehavior === "steer") {
			// A turn is streaming: pi queues the user's text as steering for that turn.
			state.steers.push(input.text);
			this.userRequests.record(input.text, "steer");
			state.steerTexts.add(input.text);
			this.conversationQueries.add(input.text);
			// Cut any in-flight retrieval short so the steer reaches the model promptly.
			state.steerInterrupt.abort();
			return { kind: "steer", text: input.text };
		}
		// Between phases no turn streams, so pi would start a new prompt. Queue the
		// steer on the search instead: the next phase's model request takes it. A
		// search past its last request (or between queued queries) answers it next.
		if (!this.steer(input.text, input.images)) {
			this.userRequests.record(input.text);
			state.followUps.push(input.text);
		}
		return { kind: "handled" };
	}

	/**
	 * Esc and Alt+Enter during a search. pi handles both itself while a turn
	 * streams (abort, queue follow-up); between phases it ignores Esc and submits
	 * Alt+Enter like Enter, so AutoRAG acts on them there.
	 */
	private handleInteractiveKey(key: AutoRAGInteractiveKey): boolean {
		const state = this.interactive;
		if (state.run === undefined || this.boundPiRuntime?.session.isStreaming === true) return false;
		if (key === "followUp") {
			// pi still submits the editor text; the next input is routed as a follow-up.
			state.nextSubmitIsFollowUp = true;
			return false;
		}
		state.userAborted = true;
		state.steerInterrupt.abort();
		return true;
	}

	/** Runs one TUI query detached from pi's input loop, then any follow-ups queued behind it. */
	private startInteractiveQuery(query: string, pi: ExtensionAPI): void {
		const state = this.interactive;
		const run = (async () => {
			let next: string | undefined = query;
			while (next !== undefined) {
				try {
					await this.runInteractivePiQuery(next, this.inputPi ?? pi);
				} catch (error) {
					this.reportInteractiveFailure(error, this.inputPi ?? pi);
				}
				next = state.followUps.shift();
			}
		})().finally(() => {
			state.run = undefined;
			this.terminalTurn = undefined;
			this.terminal?.refreshTitle();
		});
		state.run = run;
		this.terminal?.refreshTitle();
	}

	private reportInteractiveFailure(error: unknown, pi: ExtensionAPI): void {
		const turn = this.terminalTurn;
		if (this.terminal === undefined || turn === undefined) {
			sendInteractiveFailure(pi, error);
			return;
		}
		if (turn.left.signal.aborted || (this.interactive.userAborted && !turn.answered)) return;
		sendInteractiveFailure(
			pi,
			error,
			this.terminal.describeFailure(error, turn.delivered ? undefined : turn.question),
		);
	}

	private beginTerminalTurn(question: string): TerminalTurn | undefined {
		if (this.terminal === undefined) return undefined;
		this.interactive.userAborted = false;
		this.terminalTurn = {
			question,
			checked: new Map(),
			reads: new Map(),
			left: new AbortController(),
			asked: false,
			delivered: false,
			answered: false,
			stoppedWhileStreaming: false,
		};
		return this.terminalTurn;
	}

	/**
	 * Drives one TUI query through the two-phase search. The model's own
	 * assistant messages (progress notes before a tool call, the fast answer,
	 * the final answer) are already recorded and rendered by the bound pi
	 * session, so nothing is re-sent here: a second copy would show every answer
	 * twice and put it in the model's context twice.
	 */
	private async runInteractivePiQuery(query: string, pi: ExtensionAPI): Promise<void> {
		pi.setSessionName(query.slice(0, 80));
		const state = this.interactive;
		const session = this.boundPiRuntime?.session;
		const turn = this.beginTerminalTurn(query);
		const unsubscribe = session?.subscribe((event) => {
			if (turn !== undefined && event.type === "message_start" && event.message.role === "user")
				turn.delivered = true;
			// Alt+Up (dequeue) and Esc clear the agent's queues, including steers AutoRAG
			// queued between phases: those are gone now, not owed a later answer.
			if (event.type === "queue_update" && state.queuedSteers.length > 0 && !session.agent.hasQueuedMessages()) {
				state.queuedSteers.length = 0;
			}
			// An Esc that aborted a phase ends the search: no later phase may run as if it had finished.
			if (event.type === "agent_settled" && event.aborted && !state.harnessAbort) {
				state.userAborted = true;
				if (turn !== undefined) turn.stoppedWhileStreaming = true;
			}
		});
		try {
			for await (const _event of this.searchDocumentsStream(query)) {
				// Drained for its side effects: the search turn runs while it is consumed.
			}
		} finally {
			unsubscribe?.();
			// Steers no model request took would land in the next prompt as if typed
			// there; the user still wants them answered, so they run as the next queries.
			if (state.queuedSteers.length > 0) {
				session?.agent.clearSteeringQueue();
				if (!state.userAborted) state.followUps.unshift(...state.queuedSteers);
				state.queuedSteers.length = 0;
			}
			if (
				turn !== undefined &&
				state.userAborted &&
				!turn.left.signal.aborted &&
				!turn.answered &&
				!turn.stoppedWhileStreaming
			) {
				this.terminal?.showInterrupted(turn.delivered ? undefined : query);
			}
		}
	}

	/** Resolves once the TUI search and every follow-up queued behind it finished. */
	async waitForIdle(): Promise<void> {
		while (this.interactive.run !== undefined) await this.interactive.run;
	}

	/**
	 * Steers the running `searchDocuments()` / `searchDocumentsStream()` search,
	 * the way Enter steers a TUI search: `text` is a correction of the search in
	 * progress, not a new question. It reaches the search's next model request
	 * (also between phases, where no turn streams), cuts in-flight retrieval and
	 * the baseline prefetch short so it lands promptly, and forces the
	 * verification phase, whose prompt restates it. A steer that lands after
	 * verification's last request gets one more verification turn in the same
	 * search. The final answer stays the answer to the original question.
	 *
	 * Returns false, and does nothing, when no search is running, the search was
	 * stopped, or it is past its last model request; the caller should then ask
	 * the text as a new question.
	 */
	steer(text: string, images: readonly ImageContent[] = []): boolean {
		const state = this.interactive;
		if (!this.activeRun || !state.acceptingSteers || state.userAborted || text.trim() === "") return false;
		state.steers.push(text);
		this.userRequests.record(text, "steer");
		state.steerTexts.add(text);
		this.conversationQueries.add(text);
		// Cut any in-flight retrieval short so the steer reaches the model promptly.
		state.steerInterrupt.abort();
		const content: (TextContent | ImageContent)[] = [{ type: "text", text }, ...images];
		const message: AgentMessage = { role: "user", content, timestamp: Date.now() };
		const agent = this.activeSession?.agent;
		if (agent === undefined) state.preSessionSteers.push(message);
		else agent.steer(message);
		state.queuedSteers.push(text);
		return true;
	}

	/**
	 * Stops the running search as a whole: the streaming model turn, the
	 * baseline prefetch, in-flight retrieval, and every later phase. The search
	 * then resolves without a verified answer.
	 */
	abort(): void {
		if (!this.activeRun) return;
		const state = this.interactive;
		state.userAborted = true;
		state.steerInterrupt.abort();
		this.activeRunAbort?.abort();
		void this.activeSession?.abort();
	}

	/** The next model request took the queued steers into the transcript; later retrieval runs uninterrupted until the next steer. */
	private steersReachedModel(): void {
		const state = this.interactive;
		state.queuedSteers.length = 0;
		if (state.steerInterrupt.signal.aborted && !state.userAborted) state.steerInterrupt = new AbortController();
	}

	/**
	 * Periodically re-runs the incremental {@link refresh} so parsed mirrors and
	 * indexes stay current. Re-parsing is incremental (mtime/size) via the
	 * existing mirror sync; this only schedules it. Opt-in and stoppable.
	 */
	startAutoRefresh(intervalMs: number, options: { immediate?: boolean } = {}): void {
		this.stopAutoRefresh();
		if (this.unavailableSearchPaths.length > 0) return;
		const tick = () => {
			void this.runAutoRefreshTick();
		};
		this.autoRefreshTimer = setInterval(tick, intervalMs);
		this.autoRefreshTimer.unref();
		if (options.immediate) tick();
	}

	stopAutoRefresh(): void {
		if (this.autoRefreshTimer === undefined) return;
		clearInterval(this.autoRefreshTimer);
		this.autoRefreshTimer = undefined;
	}

	/**
	 * Whether the configured index schedule lets a background refresh run now. `override` replaces the
	 * configured schedule (CLI flags). Probes the power source only when the policy depends on it.
	 */
	async indexScheduleDecision(override?: IndexSchedule, now: Date = new Date()): Promise<ScheduleDecision> {
		const schedule = override ?? this.refreshLimits.schedule;
		const source: PowerSource = schedule?.power === "ac" ? await detectPowerSource() : "unknown";
		return evaluateIndexSchedule(schedule, now, source);
	}

	private async runAutoRefreshTick(): Promise<void> {
		if (this.refreshing) return;
		this.refreshing = true;
		try {
			if (!(await this.indexScheduleDecision()).allowed) return;
			await this.refresh(false);
		} catch {
			// Background auto-refresh is best-effort; keep the interval alive.
		} finally {
			this.refreshing = false;
		}
	}

	async searchDocuments(query: string, options: RetrievalOptions = {}): Promise<SearchDocumentsResponse> {
		if (this.activeRun) {
			throw new Error("AutoRAG agent is busy; await the in-flight searchDocuments() call before starting another");
		}

		// MinSync is required: a run that cannot reach it fails here, before any
		// model call, instead of answering from the retrieval paths that remain.
		if (this.minSyncMethod.isBinaryMissing()) throw minSyncBinaryMissingError();

		const sessionId = randomUUID();
		const trimmedQuery = query.trim();
		if (trimmedQuery.length === 0) {
			this.lastQuery = trimmedQuery;
			this.lastSessionId = sessionId;
			return createEmptySearchDocumentsResponse(sessionId, trimmedQuery, this.startupDiagnostics);
		}
		options = this.normalizeRetrievalOptions(options);
		this.activeRetrievalOptions = options;

		const routeOverride = options.routeOverride ?? this.routeModes.routeOverride;
		// A later turn of an interactive conversation is a plain agent turn: the
		// user's message reaches the model as typed, and the model answers from
		// the conversation or searches by tool call. Only the first turn runs the
		// Jev gate and the baseline pipeline — unless the user explicitly selected
		// a non-auto route mode (e.g. via Ctrl+P / `/mode organize`) to force that
		// branch directly on this turn.
		const conversational = this.isConversationTurn() && routeOverride === undefined;
		this.activeRun = true;
		// Progress is up the moment the question is submitted, before any network call.
		this.searchProgress.begin(trimmedQuery);
		// The check is kept per session: the bound pi session in the TUI (so `/new` checks again), else this agent.
		const decisionSession = this.boundPiRuntime?.session.sessionId ?? UNBOUND_DECISION_SESSION;
		const probeOutcome =
			!conversational && this.decisionModelCheckedSession !== decisionSession
				? this.searchProgress
						.step(
							"decision-model",
							"Checking the decision model",
							() => this.decisionModels.check(),
							(status) =>
								status.fallbackFrom === undefined
									? describeDecisionModel(status)
									: `sLLM fallback ${describeDecisionModel(status)} (Jev: ${status.fallbackFrom.reason})`,
						)
						.then(
							(status): { readonly status: DecisionModelStatus } => ({ status }),
							(error: unknown): { readonly error: unknown } => ({ error }),
						)
				: undefined;
		this.toolBurstGuard.reset();
		this.retrievalTrace = [];
		// A conversation keeps one evidence ledger for its whole life: the transcript still shows the earlier
		// [eN] ids, and the session rebuilds the ledger on resume, /new, and tree moves. Only a run that owns
		// no transcript starts over, and result numbers follow the same rule: `[n]` accumulates with the conversation.
		if (this.boundPiRuntime === undefined) {
			this.evidenceLedger.clear();
			this.citationNumbers.reset();
			this.conversationQueries.reset();
		}
		// "Already shown" is per run: an earlier run's tool output may have been compacted away.
		this.evidenceLedger.beginRun();
		if (!conversational) this.evidenceOrigins.clear();
		this.searchToolQueries.clear();
		this.searchToolWindows.clear();
		this.memoryContextCache = undefined;
		this.memoryRunStart = true;
		// A run that owns no transcript is its own conversation, so earlier runs' memory messages have nothing to sit in.
		if (this.boundPiRuntime === undefined) this.memoryMessages = [];
		this.routingDiagnostics = [];
		this.lastQuery = trimmedQuery;
		// A run that owns no TUI session is its own conversation. In the TUI the log is the session's and is fed
		// as the user types, so a follow-up or a steer is never missing and a phase prompt is never in it.
		if (this.boundPiRuntime === undefined) {
			this.userRequests.reset();
			this.userRequests.record(trimmedQuery);
		}
		this.conversationQueries.add(trimmedQuery);
		this.lastSessionId = sessionId;
		this.rankingRun =
			this.rankingLogPath === undefined
				? undefined
				: new RankingRunRecorder({
						runId: sessionId,
						conversationId: this.conversationId,
						question: trimmedQuery,
						startedAt: Date.now(),
					});
		let captured: AutoRAGResultsDetails | undefined;
		let isolatedRun = false;
		let boardSummary: readonly EvidenceBoardCandidate[] | undefined;
		const planAbort = new AbortController();
		this.activeRunAbort = planAbort;
		const steering = this.interactive;
		steering.steers.length = 0;
		steering.queuedSteers.length = 0;
		steering.preSessionSteers.length = 0;
		steering.harnessAbort = false;
		steering.userAborted = false;
		steering.steerInterrupt = new AbortController();
		steering.acceptingSteers = true;
		let session: AutoRAGSearchSession | undefined;
		let unsubscribers: readonly (() => void)[] = [];
		let searchStarted = false;
		try {
			const resolved = await this.resolveSessionModel();
			this.terminalTurn?.left.signal.throwIfAborted();
			// Model-native web search rides on the same model credential the
			// agent loop uses — no separate search key (see web/search/model-auth).
			// It lives on the instance, never in module state, so a second agent
			// in the same process cannot take over this agent's credential.
			this.modelNativeSearchAuth = modelNativeAuthFromAgentModel({
				provider: resolved.model.provider,
				...(resolved.apiKey !== undefined ? { apiKey: resolved.apiKey } : {}),
				...(resolved.model.baseUrl !== undefined ? { baseUrl: resolved.model.baseUrl } : {}),
				modelId: resolved.model.id,
			});
			this.runLogger.write({
				event: "search_started",
				timestamp: new Date().toISOString(),
				sessionId,
				queryLength: trimmedQuery.length,
				model: resolved.model.id,
			});
			searchStarted = true;
			session = await this.createSearchSession(
				resolved,
				buildSystemPrompt(this.currentSystemPromptConfig({ modelId: resolved.model.id })),
			);
			this.activeSession = session;
			unsubscribers = this.configureSearchSession(session);
			for (const message of steering.preSessionSteers) session.agent.steer(message);
			steering.preSessionSteers.length = 0;
			await (async () => {
				// Two-phase flow: a fast minimal-thinking answer from the baseline
				// evidence, then a thinking-on verification pass. Each phase ends in
				// plain assistant text; the harness resolves its inline [eN]
				// citations against the evidence ledger.
				// With Jev enabled, Jev first picks the branch that handles the
				// question — local search, file organization, an extra task, or its
				// own configuration — and whether the question needs decomposition.
				const activeSession = session;
				const sessionAgent = activeSession.piSession;
				const transcript = (): readonly AgentMessage[] =>
					sessionAgent?.messages ?? activeSession.agent.state.messages;
				let lastTurnStopReason: string | undefined;
				const unsubscribeStopReason = activeSession.agent.subscribe((event) => {
					if (event.type === "message_end" && event.message.role === "assistant") {
						lastTurnStopReason = event.message.stopReason;
					}
				});
				const promptWithStopTracking = async (promptText: string, question?: string): Promise<void> => {
					lastTurnStopReason = undefined;
					await activeSession.prompt(promptText, { question });
				};
				const setThinking = (level: AutoRAGThinkingLevel): void => {
					const clamped = clampThinkingLevel(resolved.model, level);
					if (sessionAgent !== undefined) sessionAgent.setThinkingLevel(clamped);
					else activeSession.agent.state.thinkingLevel = clamped;
				};
				try {
					if (conversational) {
						setThinking(this.finalThinkingLevel);
						await this.searchProgress.step(
							"answer",
							"Answering",
							() => promptWithStopTracking(trimmedQuery, trimmedQuery),
							undefined,
							resolved.model.id,
						);
						while (
							!this.interactive.userAborted &&
							!planAbort.signal.aborted &&
							this.interactive.queuedSteers.length > 0
						) {
							await promptWithStopTracking(buildSteerContinuationPrompt(this.interactive.steers));
						}
						steering.acceptingSteers = false;
						if (this.interactive.userAborted) return;
						let turnText = lastTurnStopReason === "length" ? undefined : finalAnswerText(transcript());
						if (turnText === undefined) {
							turnText = await this.recoverFromLengthTruncation(
								activeSession,
								transcript,
								() => this.interactive.userAborted,
								planAbort.signal,
								setThinking,
								lastTurnStopReason,
								resolved.model.id,
							);
						}
						if (turnText !== undefined) captured = await this.deriveAnswer(turnText);
						return;
					}
					const plan = await this.planQuery(
						trimmedQuery,
						resolved,
						planAbort.signal,
						routeOverride,
						probeOutcome,
						decisionSession,
					);
					if (this.terminal !== undefined && this.interactive.userAborted) return;
					if (plan.route === "config" && plan.selfConfigSkill !== undefined && this.selfConfig !== undefined) {
						// Self-configuration: no retrieval and no fast answer. The model
						// gets the full setup skill and edits the config itself, then
						// reports what it changed as its final message. No route changes
						// the active tools, so the loaded skill and the turn prompt scope
						// the work.
						isolatedRun = true;
						// pi's bash tool refuses to run from a missing cwd, and a freshly
						// initialised config has not created its workspace yet.
						mkdirSync(this.workspaceProjectRoot, { recursive: true });
						setThinking(this.finalThinkingLevel);
						const configBefore = snapshotConfigFile(this.selfConfig.configPath);
						await activeSession.prompt(
							buildSelfConfigPrompt({
								query: trimmedQuery,
								configPath: this.selfConfig.configPath,
								agentDir: this.piAgentDir ?? getAgentDir(),
								skill: plan.selfConfigSkill,
								automations: true,
								...(this.hostContext !== undefined ? { hostContext: this.hostContext } : {}),
							}),
							{ question: trimmedQuery },
						);
						const report = finalAnswerText(transcript());
						if (report !== undefined) {
							captured = await this.deriveAnswer(report).catch((error: unknown) => {
								if (!this.leftSession()) throw error;
								return undefined;
							});
						}
						const rolledBack = await rollbackIfBroken(this.selfConfig, configBefore);
						if (rolledBack !== undefined) {
							this.routingDiagnostics.push({
								code: "self-config-rolled-back",
								severity: "warning",
								message: `The edited config did not validate, so the previous config was restored. ${rolledBack}`,
								source: "self-config",
							});
							if (captured !== undefined) {
								captured = {
									...captured,
									answer: `${captured.answer}\n\nWarning: the edited config did not validate, so the previous config was restored (nothing was changed). Problem: ${rolledBack}`,
								};
							}
						}
						return;
					}
					if (plan.route === "organize" && plan.organizeSkill !== undefined) {
						// Acting on files: no retrieval, no fast answer, no verification.
						// The loaded organize skill carries the rules and the turn prompt
						// names the tools the task uses; both replace the tool swap this
						// branch used to make.
						isolatedRun = true;
						if (this.terminal !== undefined && this.askUserOffered && this.permissions.isReadOnly) {
							const allowed = await this.askWriteAccess(this.terminal, trimmedQuery);
							if (!allowed) this.interactive.userAborted = true;
							if (this.interactive.userAborted) return;
						}
						setThinking(this.finalThinkingLevel);
						const organizeReport = await this.runActionTurn(
							activeSession,
							planAbort.signal,
							{
								id: "organize",
								label: "Organizing files and folders",
								prompt: this.buildOrganizePrompt(trimmedQuery, plan.organizeSkill),
								question: trimmedQuery,
								model: resolved.model.id,
							},
							transcript,
						);
						if (organizeReport !== undefined) captured = await this.deriveAnswer(organizeReport);
						return;
					}
					if (plan.route === "extra") {
						isolatedRun = true;
						setThinking(this.finalThinkingLevel);
						const bm25Source = this.minSyncBm25Method?.isReady()
							? this.minSyncBm25Method
							: typeof this.minSyncMethod.resolvedTier === "function" &&
									this.minSyncMethod.resolvedTier() === "bm25-only" &&
									this.minSyncMethod.isReady()
								? this.minSyncMethod
								: undefined;
						const [lightfindHits, bm25Hint] = await Promise.all([
							this.prefetchLightFindFileNames([trimmedQuery], options, planAbort.signal),
							this.searchPaths.length > 0 && bm25Source !== undefined
								? probeExtraLocalHints({
										query: trimmedQuery,
										peekBm25: async (q, topK, sig) =>
											this.filterExcludedRetrievalResults(
												await bm25Source.retrieve(q, {
													topK,
													...(sig !== undefined ? { signal: sig } : {}),
												}),
											),
										signal: planAbort.signal,
									})
								: Promise.resolve(undefined),
						]);
						if (this.interactive.userAborted) return;
						const lightfindSection = formatLightFindPrefetchSection(lightfindHits);
						const extraLocalSection = [lightfindSection, bm25Hint ?? ""].filter((s) => s.length > 0).join("\n\n");
						const extraReport = await this.runActionTurn(
							activeSession,
							planAbort.signal,
							{
								id: "extra",
								label: "Carrying out the request",
								prompt: this.buildExtraPrompt(trimmedQuery, extraLocalSection),
								question: trimmedQuery,
								model: resolved.model.id,
							},
							transcript,
						);
						if (extraReport !== undefined) captured = await this.deriveAnswer(extraReport);
						// An `extra` turn that looked facts up with a search, datasource, or
						// web tool and cited them did retrieve evidence, so it feeds
						// retrieval memory exactly like a local run; a pure-knowledge answer
						// or an action report that cites nothing stays isolated.
						isolatedRun = captured === undefined || captured.mapping.length === 0;
						return;
					}
					const stopped = (): boolean => this.interactive.userAborted;
					if (stopped()) return;
					const queriesPromise = plan.decomposition ?? Promise.resolve(plan.queries);
					const rankingRun = this.rankingRun;
					void queriesPromise.then((searchQueries) => {
						rankingRun?.plan({ searchQueries, datasources: plan.datasources, web: plan.web });
					});
					const resolveMirrorSource = createWorkspaceMirrorSourceResolver({
						workspaceRoot: this.workspaceProjectRoot,
						searchPaths: () => this.searchPaths,
					});
					const datasourceContentTypes = new Map<string, string>();
					for (const entry of this.listDatasources()) {
						if (entry.contentType !== undefined) {
							datasourceContentTypes.set(entry.datasourceId, entry.contentType);
						}
					}
					const boardTracker = new EvidenceBoardTracker({
						workspaceRoot: this.workspaceProjectRoot,
						resolveMirrorSource,
						versionLookup: (sourcePath) => this.versionFamilyCache?.lookup(sourcePath),
						datasourceContentTypes,
						onBoard: (board) => {
							if (!planAbort.signal.aborted) this.evidenceBoardCallback?.(board);
						},
						onFocus: (focus) => {
							if (!planAbort.signal.aborted) this.readingFocusCallback?.(focus);
						},
					});
					const progressiveQueue = new ProgressivePrefetchQueue();
					this.activeEvidenceBoard = boardTracker;
					this.activeProgressivePrefetch = progressiveQueue;
					try {
						setThinking(this.finalThinkingLevel);
						const baseline = await this.prefetchInitialRetrievalContext(
							trimmedQuery,
							queriesPromise,
							options,
							plan.datasources,
							plan.web,
							planAbort.signal,
							boardTracker,
							progressiveQueue,
						);
						if (stopped() || planAbort.signal.aborted) return;
						boardTracker.flushIfDirty();
						await this.searchProgress.step(
							"answer",
							"Searching and verifying sources",
							() =>
								promptWithStopTracking(
									this.buildSinglePassPrompt(trimmedQuery, options, baseline, this.interactive.steers),
									trimmedQuery,
								),
							undefined,
							resolved.model.id,
						);
						while (!stopped() && !planAbort.signal.aborted && progressiveQueue.hasPending()) {
							const lateBlocks = progressiveQueue.drain();
							if (lateBlocks.length === 0) break;
							await this.searchProgress.step(
								"late-evidence",
								"Incorporating additional sources",
								() =>
									promptWithStopTracking(
										`${formatLatePrefetchBlocks(lateBlocks)}\n\nIncorporate any newly arrived primary evidence above if it changes, updates, or completes the answer to "${trimmedQuery}", citing with [eN] ids. End with the complete final answer as plain text.`,
									),
								undefined,
								resolved.model.id,
							);
						}
						while (!stopped() && !planAbort.signal.aborted && this.interactive.queuedSteers.length > 0) {
							await promptWithStopTracking(buildSteerContinuationPrompt(this.interactive.steers));
						}
						steering.acceptingSteers = false;
						if (stopped()) return;
						let finalText = lastTurnStopReason === "length" ? undefined : finalAnswerText(transcript());
						if (finalText === undefined) {
							finalText = await this.recoverFromLengthTruncation(
								activeSession,
								transcript,
								stopped,
								planAbort.signal,
								setThinking,
								lastTurnStopReason,
								resolved.model.id,
							);
						}
						if (finalText !== undefined) {
							captured = await this.deriveAnswer(finalText);
							boardSummary = boardTracker.settle(
								captured.results.map((result, index) => ({
									number: result.number,
									source: captured?.mapping[index]?.source,
								})),
							).candidates;
						}
					} finally {
						this.activeEvidenceBoard = undefined;
						this.activeProgressivePrefetch = undefined;
					}
				} finally {
					unsubscribeStopReason();
				}
			})().finally(() => {
				// Every early return decides synchronously after its last steer check.
				steering.acceptingSteers = false;
				// The answer is complete; judging its evidence for memory is housekeeping, not search.
				this.searchProgress.end();
			});

			if (captured === undefined) {
				// Local sessions resolve with a degraded response that carries the
				// run's retrieval trace instead of throwing away the whole run.
				const reason = lastAssistantText(session?.agent.state.messages ?? []);
				const modelError = lastModelRequestError(session?.agent.state.messages ?? []);
				const response: SearchDocumentsResponse = {
					sessionId,
					query: trimmedQuery,
					results: [],
					answer: buildMissingFinalAnswer(trimmedQuery, reason, this.retrievalTrace, modelError),
					searched: this.retrievalTrace.reduce((total, entry) => total + entry.resultCount, 0),
					warnings: [],
					diagnostics: [
						...this.collectComponentDiagnostics(),
						{
							code: "no-final-answer",
							severity: "warning",
							message:
								"The agent ended its run without a final answer message; returning a degraded response that carries the run's retrieval trace.",
						},
						...(modelError === undefined
							? []
							: [
									{
										code: "model-request-failed" as const,
										severity: "error" as const,
										message: `The model request failed: ${modelError}`,
									},
								]),
					],
					retrievalTrace: this.retrievalTrace,
				};
				this.runLogger.write({
					event: "search_completed",
					timestamp: new Date().toISOString(),
					sessionId,
					resultCount: 0,
					degraded: true,
				});
				return response;
			}
			const componentDiagnostics = this.collectComponentDiagnostics();
			const recorded = recordStructuredResultsSession(
				sessionId,
				trimmedQuery,
				captured,
				this.memory,
				componentDiagnostics,
				{ isolateMemory: isolatedRun, deferSave: !isolatedRun },
			);
			let memoryDiagnostic: SearchDocumentDiagnostic | undefined;
			if (!isolatedRun) {
				try {
					memoryDiagnostic = await this.recordJudgedEvidence(sessionId, trimmedQuery, captured, {
						deferSave: true,
					});
				} finally {
					this.memory.save();
				}
			}
			const rankingDiagnostic = isolatedRun ? undefined : await this.persistRankingRun(captured);
			const extraDiagnostics = [memoryDiagnostic, rankingDiagnostic].filter(
				(diagnostic): diagnostic is SearchDocumentDiagnostic => diagnostic !== undefined,
			);
			const withDiagnostics: SearchDocumentsResponse =
				extraDiagnostics.length === 0
					? recorded
					: { ...recorded, diagnostics: [...(recorded.diagnostics ?? []), ...extraDiagnostics] };
			const response: SearchDocumentsResponse =
				boardSummary !== undefined && boardSummary.length > 0
					? { ...withDiagnostics, boardSummary }
					: withDiagnostics;
			this.runLogger.write({
				event: "search_completed",
				timestamp: new Date().toISOString(),
				sessionId,
				resultCount: response.results.length,
			});
			if (this.persistPiSessions && session?.piSession?.sessionFile !== undefined) {
				this.schedulePastChatsSync();
			}
			return response;
		} catch (error) {
			if (searchStarted) {
				this.runLogger.write({
					event: "search_failed",
					timestamp: new Date().toISOString(),
					sessionId,
					errorType: error instanceof Error ? error.name : "UnknownError",
				});
			}
			throw error;
		} finally {
			const cleanupActions: readonly (() => void)[] = [...unsubscribers, () => session?.dispose()];
			const cleanupResults = await Promise.allSettled(
				cleanupActions.map((cleanup) => Promise.resolve().then(cleanup)),
			);
			const cleanupFailures = cleanupResults.filter(
				(result): result is PromiseRejectedResult => result.status === "rejected",
			);
			if (cleanupFailures.length > 0) {
				this.runLogger.write({
					event: "cleanup_failed",
					timestamp: new Date().toISOString(),
					sessionId,
					failureCount: cleanupFailures.length,
					errorTypes: [
						...new Set(
							cleanupFailures.map(({ reason }) => (reason instanceof Error ? reason.name : "UnknownError")),
						),
					],
				});
			}
			this.searchProgress.end();
			this.activeSession = undefined;
			this.activeRetrievalOptions = undefined;
			this.evidenceBoardCallback = undefined;
			this.readingFocusCallback = undefined;
			this.imageGenerationCallback = undefined;
			this.activeEvidenceBoard = undefined;
			this.activeProgressivePrefetch = undefined;
			this.activeRun = false;
			this.memoryContextCache = undefined;
		}
	}

	/**
	 * Stream bounded progress updates while retaining the stable
	 * {@link searchDocuments} promise API. Progress is the text an assistant
	 * message wrote before calling a tool (`stopReason: "toolUse"`); a message
	 * that ends its turn is an answer, delivered as `preliminary` or
	 * `complete`, never as progress. Callers can render it in a TUI, CLI, or
	 * parent agent and can stop by calling {@link abort}.
	 */
	async *searchDocumentsStream(
		query: string,
		options: RetrievalOptions = {},
	): AsyncGenerator<SearchDocumentsStreamEvent, void, void> {
		const queue: SearchDocumentsStreamEvent[] = [];
		let wake: (() => void) | undefined;
		let settled = false;
		let lastIntent: string | undefined;
		const push = (text: string): void => {
			queue.push({ type: "progress", sessionId: this.lastSessionId ?? "", query: query.trim(), text });
			wake?.();
			wake = undefined;
		};
		const unsubscribe = this.subscribe((event) => {
			// The model says what each tool call is for (intent tracing); the newest one is the progress.
			if (event.type === "message_update" || event.type === "message_end") {
				const intent = intentOfMessage(event.message);
				if (intent !== undefined && intent !== lastIntent) {
					lastIntent = intent;
					push(intent);
					return;
				}
			}
			if (event.type !== "message_end" || event.message.role !== "assistant") return;
			if (event.message.stopReason !== "toolUse") return;
			// A message whose tool call carries an intent has reported it above.
			if (intentOfMessage(event.message) !== undefined) return;
			const text = event.message.content
				.filter((block) => block.type === "text")
				.map((block) => block.text)
				.join("")
				.trim();
			if (text === "") return;
			push(text);
		});
		queue.push({
			type: "progress",
			sessionId: "",
			query: query.trim(),
			text: "Reviewing the query.",
		});
		this.evidenceBoardCallback = (board) => {
			queue.push({ type: "evidence-board", sessionId: this.lastSessionId ?? "", board });
			wake?.();
			wake = undefined;
		};
		this.readingFocusCallback = (focus) => {
			queue.push({ type: "reading-focus", sessionId: this.lastSessionId ?? "", focus });
			wake?.();
			wake = undefined;
		};
		this.imageGenerationCallback = (event) => {
			queue.push({ type: "image-generation", event });
			wake?.();
			wake = undefined;
		};
		const run = this.searchDocuments(query, options)
			.then((response) => {
				queue.push({ type: "complete", response });
			})
			.catch((error) => {
				settled = true;
				wake?.();
				throw error;
			})
			.finally(() => {
				settled = true;
				wake?.();
			});
		try {
			while (!settled || queue.length > 0) {
				if (queue.length === 0) {
					await new Promise<void>((resolve) => {
						wake = resolve;
					});
					continue;
				}
				yield queue.shift() as SearchDocumentsStreamEvent;
			}
			await run;
		} finally {
			unsubscribe();
			await run.catch(() => undefined);
		}
	}

	/**
	 * Build the Pi agent-skill list for every configured datasource skill. All
	 * configured skills are model-visible; a connection is removed from the
	 * model surface by removing it from the config, not by a permission layer.
	 */
	private buildDatasourceAgentSkills(): DatasourceAgentSkill[] {
		const skills: DatasourceAgentSkill[] = [];
		for (const skill of this.datasourceSkills) {
			skills.push(toDatasourceAgentSkill(skill.skillManifest()));
		}
		return skills;
	}

	/**
	 * Per-connection tool specs for the generated `search_datasource_<id>`
	 * tools, one per configured datasource skill; duplicate ids collapse to the
	 * first registration.
	 */
	private singleDatasourceToolSpecs(): SingleDatasourceToolSpec[] {
		const agentSelf = this;
		const seen = new Set<string>();
		const specs: SingleDatasourceToolSpec[] = [];
		for (const skill of this.datasourceSkills) {
			const descriptor = skill.describe();
			if (descriptor.datasourceId === undefined) continue;
			if (seen.has(descriptor.datasourceId)) continue;
			seen.add(descriptor.datasourceId);
			// Instance roots are two-segment sources like /kakao/personal; deeper
			// hierarchy entries would only bloat the tool description.
			const instanceScopes = skill
				.describeSources()
				.map((source) => source.source)
				.filter((source) => source.split("/").filter((segment) => segment.length > 0).length === 2)
				.slice(0, this.limits.toolDescriptionInstanceScopes);
			const datasourceId = descriptor.datasourceId;
			specs.push({
				datasourceId,
				description: descriptor.description,
				instanceScopes,
				// Read when the tool is declared: after the filters were refreshed, so a first session already names the ids.
				get filterNames(): readonly string[] {
					return (agentSelf.searchFilterCache.get(datasourceId) ?? []).map((filter) => filter.name);
				},
				searchFilters: () => agentSelf.searchFilterCache.get(datasourceId) ?? [],
				attachmentRoots: () => skill.attachmentRoots?.() ?? [],
			});
		}
		return specs;
	}

	/**
	 * Configured datasource descriptors for catalog/listing surfaces: every
	 * configured datasource is listed — including ones that expose no retrieval
	 * methods — and each entry carries only identity, capability tags, and
	 * source scope strings (never credentials, config paths, or raw instance
	 * metadata). Duplicate datasource ids collapse to the first registration.
	 */
	listDatasources(): DatasourceCatalogEntry[] {
		const seen = new Set<string>();
		const entries: DatasourceCatalogEntry[] = [];
		for (const skill of this.datasourceSkills) {
			const descriptor = skill.describe();
			if (descriptor.datasourceId === undefined) continue;
			if (seen.has(descriptor.datasourceId)) continue;
			seen.add(descriptor.datasourceId);
			const contentType = skill
				.describeSources()
				.find(
					(source) => typeof source.contentType === "string" && source.contentType.trim().length > 0,
				)?.contentType;
			entries.push({
				datasourceId: descriptor.datasourceId,
				name: descriptor.name,
				type: descriptor.type,
				...(contentType !== undefined ? { contentType } : {}),
				description: descriptor.description,
				tags: [...descriptor.tags],
				capabilities: [...descriptor.capabilities],
				status: descriptor.status,
				sourceScopes: this.datasourceSourceScopes(skill),
			});
		}
		return entries;
	}

	async previewDatasource(source: string, options?: DatasourcePreviewOptions): Promise<DatasourcePreview | null> {
		const normalized = source.trim().replaceAll("\\", "/");
		if (normalized.length === 0) return null;
		if (normalized === PAST_CHATS_SOURCE_PREFIX || normalized.startsWith(`${PAST_CHATS_SOURCE_PREFIX}/`)) {
			return (await this.pastChatsMemory?.preview?.(normalized, options).catch(() => null)) ?? null;
		}
		const exactMatches: DatasourceSkill[] = [];
		const prefixMatches: DatasourceSkill[] = [];
		for (const skill of this.datasourceSkills) {
			if (typeof skill.preview !== "function") continue;
			const scopes = this.datasourceSourceScopes(skill);
			if (scopes.some((scope) => matchesDatasourceScope(normalized, scope))) {
				exactMatches.push(skill);
				continue;
			}
			const descriptor = skill.describe();
			const dsId = descriptor.datasourceId ?? descriptor.name;
			if (
				normalized.startsWith(`/${dsId}/`) ||
				(normalized.startsWith("grep:") && descriptor.type === "coding-agent-sessions")
			) {
				prefixMatches.push(skill);
			}
		}
		for (const skill of [...exactMatches, ...prefixMatches]) {
			const result = await skill.preview!(normalized, options).catch(() => null);
			if (result !== null) return result;
		}
		if (normalized.startsWith("grep:") && this.pastChatsMemory?.preview !== undefined) {
			return this.pastChatsMemory.preview(normalized, options).catch(() => null);
		}
		return null;
	}

	/**
	 * Opaque source scope strings for one datasource. Sources containing a `#`
	 * fragment are invalid and skipped.
	 */
	private datasourceSourceScopes(skill: DatasourceSkill): string[] {
		const scopes = new Set<string>();
		for (const source of skill.describeSources()) {
			const scope = source.source;
			if (scope.includes("#")) continue;
			scopes.add(scope);
		}
		return [...scopes];
	}

	/**
	 * Resolve a configured datasource agent skill by model-visible name for the
	 * `load_datasource_skill` tool. Returns `undefined` for unknown names.
	 */
	loadDatasourceSkill(name: string): DatasourceAgentSkill | undefined {
		return this.datasourceAgentSkills.find((skill) => skill.name === name);
	}

	private async indexDatasources(
		signal?: AbortSignal,
		onProgress?: (progress: AutoRAGRefreshProgress) => void,
	): Promise<readonly DatasourceIndexResult[]> {
		const results: DatasourceIndexResult[] = [];
		const total = this.datasourceSkills.length;
		for (const [position, skill] of this.datasourceSkills.entries()) {
			signal?.throwIfAborted();
			onProgress?.({ phase: "datasources", processed: position, total });
			results.push(await indexWithRetry(skill, this.datasourceRetry, signal));
		}
		onProgress?.({ phase: "datasources", processed: total, total });
		return results;
	}

	/** Path-opaque component diagnostics for the search response. */
	private collectComponentDiagnostics(): SearchDocumentDiagnostic[] {
		const diagnostics: SearchDocumentDiagnostic[] = [...this.startupDiagnostics];
		if (this.droppedCallerToolNames.length > 0) {
			diagnostics.push({
				code: "caller-tool-dropped",
				severity: "info",
				message:
					"One or more caller-provided tools were ignored because AutoRAG reserves read-only search tool names.",
				source: "tools",
			});
		}
		for (const result of this.refreshState.datasources) {
			diagnostics.push(...mapDatasourceDiagnostics(result.diagnostics));
		}
		diagnostics.push(...this.routingDiagnostics);
		return diagnostics;
	}

	private async planQuery(
		query: string,
		resolved: {
			readonly model: Model<Api>;
			readonly apiKey?: string;
			readonly providerApiKeys?: Readonly<Record<string, string>>;
		},
		signal: AbortSignal,
		routeOverride?: QueryRoute,
		probeOutcome?: Promise<{ readonly status: DecisionModelStatus } | { readonly error: unknown }>,
		decisionSession?: string,
	): Promise<{
		readonly route: QueryRoute;
		readonly queries: readonly string[];
		readonly decomposition?: Promise<readonly string[]>;
		readonly datasources: readonly string[];
		/** True when Jev selected the public web, prefetched with the datasources. */
		readonly web: boolean;
		readonly selfConfigSkill?: PackagedAgentSkill;
		readonly organizeSkill?: PackagedAgentSkill;
	}> {
		const judge = this.jevJudge;
		const routingDiagnostics = this.routingDiagnostics;
		let probeSettled = false;
		const settleProbe = async (): Promise<void> => {
			if (probeOutcome === undefined || probeSettled) return;
			probeSettled = true;
			const outcome = await probeOutcome;
			if ("error" in outcome) throw outcome.error;
			routingDiagnostics.push({
				code: "decision-model-checked",
				severity: "info",
				message: `Decision model answered the session check: ${describeDecisionModel(outcome.status)}.`,
				source: "jev",
			});
			const jev = outcome.status.fallbackFrom;
			if (jev !== undefined) {
				const target = [jev.backend, jev.model].filter((part) => part !== undefined).join(" / ");
				routingDiagnostics.push({
					code: "decision-model-fallback",
					severity: "warning",
					message: `Jev${target === "" ? "" : ` (${target})`} is unavailable (${jev.reason}): ${jev.detail} This session decides with the sLLM fallback ${describeDecisionModel(outcome.status)}, whose probabilities are less calibrated than Jev's.`,
					source: "jev",
				});
			}
			if (decisionSession !== undefined) this.decisionModelCheckedSession = decisionSession;
		};
		if (this.decisionModels.fallbackConfigured) await settleProbe();
		// When the caller explicitly chose a route (e.g. an explicit Find / Summarize / Organize / Automate mode),
		// bypass Jev's initial branch classification and take that route directly.
		let route: QueryRoute;
		let decomposeWanted = false;
		let routeProbability: number | undefined;
		let selectionOutcome: Promise<{ readonly plan: SearchDatasourcePlan } | { readonly error: unknown }> | undefined;
		const startSelection = (): Promise<{ readonly plan: SearchDatasourcePlan } | { readonly error: unknown }> =>
			this.searchProgress
				.step(
					"datasource-select",
					"Choosing datasources to search",
					() => this.selectSearchDatasources(query),
					({ choice }) => {
						const ids = [...choice.datasources, ...(choice.web ? [WEB_DATASOURCE_ID] : [])];
						return ids.length === 0 ? "none" : ids.join(", ");
					},
				)
				.then(
					(plan): { readonly plan: SearchDatasourcePlan } => ({ plan }),
					(error: unknown): { readonly error: unknown } => ({ error }),
				);
		const discardSelection = (): void => {
			if (selectionOutcome !== undefined) this.searchProgress.discardStep("datasource-select");
		};
		const explicitRoute =
			routeOverride !== undefined && (routeOverride !== "config" || this.selfConfig !== undefined)
				? routeOverride
				: undefined;
		if (explicitRoute !== undefined) {
			route = explicitRoute;
			if (route === "local") {
				selectionOutcome = startSelection();
				const decomp = this.searchProgress.step(
					"route",
					"Planning search queries",
					() => shouldDecomposeQuery(judge, query),
					() => route,
				);
				await settleProbe();
				decomposeWanted = (await decomp).decompose;
			} else {
				await this.searchProgress.step(
					"route",
					"Routing the question",
					async () => route,
					(routed) => routed,
				);
				await settleProbe();
			}
		} else {
			const routing = this.searchProgress.step(
				"route",
				"Routing the question",
				() => routeQuery(judge, query, { selfConfig: this.selfConfig !== undefined }),
				(routed) => routed.route,
			);
			// The datasource check needs only the question, so it starts with the route check instead of after it. It is
			// speculative: its progress step and diagnostics are kept only when the run takes the local plan. Its outcome is
			// captured here so a failure that lands before it is read cannot surface as an unhandled rejection.
			selectionOutcome = startSelection();
			const decision = await routing;
			await settleProbe();
			if (decision.fallbackReason !== undefined) {
				routingDiagnostics.push({
					code: "query-route-fallback",
					severity: "warning",
					message: `Jev query routing fell back to local search. ${decision.fallbackReason}`,
					source: "jev",
				});
				// The confidence floor keeps a real non-local verdict off the run but
				// the question is still answerable: run the full local plan. Only an
				// unavailable backend or an unusable verdict keeps the bare fallback.
				if (decision.floorApplied !== true) {
					discardSelection();
					return { route: FALLBACK_QUERY_ROUTE, queries: [query], datasources: [], web: false };
				}
			}
			route = decision.route;
			decomposeWanted = decision.decompose;
			routeProbability = decision.routeProbability;
		}
		let selfConfigSkill: PackagedAgentSkill | undefined;
		if (route === "config") {
			try {
				selfConfigSkill = loadPackagedSkill(SETUP_SKILL_NAME, this.selfConfig?.skillPath);
			} catch (error) {
				routingDiagnostics.push({
					code: "self-config-unavailable",
					severity: "warning",
					message: `Jev routed the question to AutoRAG configuration, but the setup skill could not be loaded; searching local sources instead. ${error instanceof Error ? error.message : String(error)}`,
					source: "self-config",
				});
				route = FALLBACK_QUERY_ROUTE;
			}
		}
		let organizeSkill: PackagedAgentSkill | undefined;
		if (route === "organize") {
			try {
				organizeSkill = loadPackagedSkill(ORGANIZE_SKILL_NAME, this.organizeSkillPath);
			} catch (error) {
				routingDiagnostics.push({
					code: "organize-skill-unavailable",
					severity: "warning",
					message: `Jev routed the question to file organization, but the organize skill could not be loaded; searching local sources instead. ${error instanceof Error ? error.message : String(error)}`,
					source: "organize",
				});
				route = FALLBACK_QUERY_ROUTE;
			}
		}
		if (route !== "local") discardSelection();
		const queries: readonly string[] = [query];
		let decomposition: Promise<readonly string[]> | undefined;
		if (decomposeWanted && route === "local") {
			const target = this.queryDecompositionModel ?? {
				model: resolved.model,
				...((resolved.apiKey ?? resolved.providerApiKeys?.[resolved.model.provider]) !== undefined
					? { apiKey: resolved.apiKey ?? resolved.providerApiKeys?.[resolved.model.provider] }
					: {}),
			};
			decomposition = this.searchProgress
				.step(
					"decompose",
					"Splitting the question into search queries",
					() => decomposeQuery(createModelDecompositionCompleter(target, signal), query),
					(list) => `${list.length} ${list.length === 1 ? "query" : "queries"}`,
					target.model.id,
				)
				.then(
					(list): { readonly queries: readonly string[] } => ({ queries: list }),
					(error: unknown): { readonly error: unknown } => ({ error }),
				)
				.then((outcome) => {
					if ("error" in outcome) {
						routingDiagnostics.push({
							code: "query-decomposition-failed",
							severity: "warning",
							message: `Question decomposition failed; searching with the original question. ${outcome.error instanceof Error ? outcome.error.message : String(outcome.error)}`,
							source: "query-decomposition",
						});
						return queries;
					}
					return outcome.queries;
				});
		}
		let selection: SearchDatasourceChoice = { datasources: [], web: false };
		let selectionDiagnostics: readonly SearchDocumentDiagnostic[] = [];
		if (route === "local") {
			const outcome = await (selectionOutcome ?? startSelection());
			if ("error" in outcome) throw outcome.error;
			selectionDiagnostics = outcome.plan.diagnostics;
			selection = outcome.plan.choice;
		}
		const probability = routeProbability === undefined ? "" : ` (p=${routeProbability.toFixed(2)})`;
		const routedBy =
			explicitRoute !== undefined
				? `Caller explicitly routed the question to ${route}`
				: `Jev routed the question to ${route}${probability}`;
		const pushRouted = (list: readonly string[]): void => {
			routingDiagnostics.push({
				code: "query-routed",
				severity: "info",
				message:
					`${routedBy}; ` +
					(route === "config"
						? "configuring AutoRAG with the full setup skill; no retrieval and no fast answer."
						: route === "organize"
							? "organizing files and folders with the organize skill loaded into the turn; every tool stays available, and no retrieval or verification runs."
							: route === "extra"
								? "carrying out the request with every tool; no retrieval and no verification."
								: `searching with ${list.length} ${list.length === 1 ? "query" : "queries"}: ${list.map((entry) => JSON.stringify(entry)).join(", ")}.`),
				source: explicitRoute !== undefined ? "route-override" : "jev",
			});
		};
		if (decomposition !== undefined) {
			decomposition = decomposition.then((list) => {
				routingDiagnostics.push(...selectionDiagnostics);
				pushRouted(list);
				return list;
			});
		} else {
			routingDiagnostics.push(...selectionDiagnostics);
			pushRouted(queries);
		}
		return {
			route,
			queries,
			...(decomposition !== undefined ? { decomposition } : {}),
			datasources: selection.datasources,
			web: selection.web,
			...(selfConfigSkill !== undefined ? { selfConfigSkill } : {}),
			...(organizeSkill !== undefined ? { organizeSkill } : {}),
		};
	}

	/**
	 * Jev datasource check for the local branch: one `noul` per configured
	 * datasource that has retrieval methods, plus the public web when its tools
	 * are enabled, with where similar past questions were answered (from
	 * retrieval memory) in the state. Returns the datasource ids and whether the
	 * web is to be searched with every query before the rerank; a failed check
	 * searches neither. It runs while the route check is still in flight, so it
	 * returns its diagnostics instead of recording them (see
	 * {@link SearchDatasourcePlan}).
	 */
	private async selectSearchDatasources(query: string): Promise<SearchDatasourcePlan> {
		const none: SearchDatasourceChoice = { datasources: [], web: false };
		const searchable = new Set(
			this.methodRegistry
				.list()
				.map((method) => method.describe().datasourceId)
				.filter((datasourceId) => datasourceId !== undefined),
		);
		const catalog = this.listDatasources().filter((entry) => searchable.has(entry.datasourceId));
		const candidates: DatasourceCandidate[] = catalog.map(({ datasourceId, type, description }) => ({
			datasourceId,
			type,
			description,
		}));
		// Web tools off means the web is not a candidate at all: no question, no
		// web-attributed past hints, no web search.
		const webEnabled = this.webSearchOptions !== undefined;
		if (candidates.length === 0 && !webEnabled) return { choice: none, diagnostics: [] };
		const whereFound = this.evidenceAttribution(catalog);
		// A past result is shown only when its evidence is attributed to
		// something this run searches (a configured datasource, a configured
		// search path, or the web): its title is model-written text about that
		// evidence and leaves the machine. The memory context the run already
		// loaded is reused, so similar questions are searched once.
		const context = await this.loadMemoryContextFor(query);
		const pastSearches: PastSearchHint[] = [];
		for (const past of context.related) {
			const results: { title: string; foundIn: string[] }[] = [];
			for (const record of past.records) {
				const place = whereFound(record);
				if (place === undefined) continue;
				const existing = results.find((result) => result.title === record.title);
				if (existing === undefined) results.push({ title: record.title, foundIn: [place] });
				else if (!existing.foundIn.includes(place)) existing.foundIn.push(place);
			}
			if (results.length === 0) continue;
			pastSearches.push({ query: past.question, results: results.slice(0, SIMILAR_PAST_RESULT_LIMIT) });
			if (pastSearches.length === SIMILAR_PAST_SEARCH_LIMIT) break;
		}
		const diagnostics: SearchDocumentDiagnostic[] = [];
		const selection = await selectDatasources(
			this.jevJudge,
			query,
			candidates,
			pastSearches,
			webEnabled ? { web: true } : {},
		);
		if (selection.fallbackReason !== undefined) {
			diagnostics.push({
				code: "datasource-selection-fallback",
				severity: "warning",
				message: `Jev datasource check was unavailable; ${webEnabled ? "no datasource and no web search ran" : "no datasource was searched"} before the fast answer. ${selection.fallbackReason}`,
				source: "jev",
			});
			return { choice: none, diagnostics };
		}
		// A configured datasource under the reserved id keeps it: the web
		// candidate was withheld, so the reserved id names that datasource.
		const webOffered = webEnabled && selection.webIdTaken !== true;
		if (selection.webIdTaken === true) {
			diagnostics.push({
				code: "web-datasource-id-taken",
				severity: "warning",
				message: `The public web was not offered to Jev: a configured datasource already uses the reserved id "${WEB_DATASOURCE_ID}", so that question id would name two candidates. The configured datasource was judged as usual.`,
				source: "jev",
			});
		}
		const describe = (ids: readonly string[]): string =>
			ids.length === 0
				? "none"
				: ids.map((id) => `${id} (p=${selection.probabilities[id]?.toFixed(2) ?? "?"})`).join(", ");
		const judged = [...candidates.map((entry) => entry.datasourceId), ...(webOffered ? [WEB_DATASOURCE_ID] : [])];
		const skipped = judged.filter((id) => !selection.selected.includes(id));
		diagnostics.push({
			code: "datasources-selected",
			severity: "info",
			message: `Jev selected datasources to search before the fast answer: ${describe(selection.selected)}; skipped: ${describe(skipped)}.`,
			source: "jev",
		});
		const datasources = webOffered ? selection.selected.filter((id) => id !== WEB_DATASOURCE_ID) : selection.selected;
		return {
			choice: { datasources, web: webOffered && selection.selected.includes(WEB_DATASOURCE_ID) },
			diagnostics,
		};
	}

	/**
	 * Baseline local evidence for the fast answer. MinSync, every
	 * Jev-selected datasource, and (when Jev selected it) one web search run for
	 * every search query in parallel (MinSync itself queues per workspace), the
	 * per-query hits are interleaved and deduplicated into one pool, and that
	 * pool is reranked against the original question.
	 */
	private async prefetchInitialRetrievalContext(
		query: string,
		searchQueries: readonly string[] | Promise<readonly string[]>,
		options: RetrievalOptions,
		datasources: readonly string[] = [],
		web = false,
		runAbortSignal?: AbortSignal,
		boardTracker?: EvidenceBoardTracker,
		progressiveQueue?: ProgressivePrefetchQueue,
	): Promise<string> {
		const signal = this.interactive.steerInterrupt.signal;
		const initialLightfindPromise = this.prefetchLightFindFileNames([query], options, signal).then((hits) => {
			boardTracker?.addLightFindHits(hits);
			return hits;
		});
		const queries = await searchQueries;
		const retrieveOptions = { topK: this.limits.prefetch.minSyncTopK, scope: options.scope, signal };
		const formatSearchQueries = (list: readonly string[]): string =>
			`Search queries (decomposed from the original question):\n${list.map((entry, index) => `[${index + 1}] ${entry}`).join("\n")}`;

		const extraQueries = queries.filter((entry) => entry.trim() !== query.trim());
		const extraLightfindPromise =
			extraQueries.length > 0
				? this.prefetchLightFindFileNames(extraQueries, options, signal).then((hits) => {
						boardTracker?.addLightFindHits(hits);
						return hits;
					})
				: Promise.resolve<readonly LightFindIdfHit[]>([]);

		const minSyncPromises = queries.map((searchQuery) =>
			this.prefetchMinSyncCandidates(searchQuery, retrieveOptions).then((results) => {
				boardTracker?.addRetrievalResults("minsync", results);
				return results;
			}),
		);

		type RemoteTask = {
			readonly kind: "datasource" | "web";
			readonly surface: string;
			readonly searchQuery: string;
			readonly fallback: string;
			settled: boolean;
			late: boolean;
			results: RetrievalResult[];
			webError?: string;
			readonly promise: Promise<void>;
		};

		const remoteTasks: RemoteTask[] = [];
		const recordLateArrival = (task: RemoteTask): void => {
			if (runAbortSignal?.aborted || signal.aborted) return;
			if (task.webError !== undefined) {
				this.routingDiagnostics.push({
					code: "web-search-failed",
					severity: "warning",
					message: `The web search failed for ${JSON.stringify(task.searchQuery)}: ${task.webError}. The run continued without that web evidence.`,
					source: "web",
				});
			}
			if (task.results.length === 0) return;
			for (const result of task.results) {
				const method = typeof result.metadata.method === "string" ? result.metadata.method : task.fallback;
				this.evidenceOrigins.add({
					query: task.searchQuery,
					method,
					source: result.source,
					content: result.content,
				});
			}
			this.rankingRun?.retrieved({ surface: task.surface, query: task.searchQuery, results: task.results });
			boardTracker?.addRetrievalResults(task.surface, task.results, true);
			if (progressiveQueue !== undefined) {
				const lines = task.results
					.slice(0, this.limits.prefetch.sectionLimit)
					.map((result) => {
						const id = this.evidenceLedger.registerResult("baseline", result);
						return `[${id}] ${result.source}${resultContextSuffix(result.metadata)}${this.versionBadgeFor(result.source)}\n${result.content.replace(/\s+/gu, " ")}`;
					})
					.join("\n");
				progressiveQueue.enqueue(task.surface, lines);
			}
		};

		for (const searchQuery of queries) {
			for (const datasourceId of datasources) {
				const surface = `datasource:${datasourceId}`;
				const task: RemoteTask = {
					kind: "datasource",
					surface,
					searchQuery,
					fallback: singleDatasourceToolName(datasourceId),
					settled: false,
					late: false,
					results: [],
					promise: Promise.resolve(),
				};
				const p = this.searchProgress
					.track(
						surface,
						`Datasource ${datasourceId}`,
						this.searchSingleDatasourceDocuments(datasourceId, searchQuery, {
							topK: this.limits.prefetch.datasourceTopK,
							scope: options.scope,
							signal,
						}),
						{ count: (outcome) => outcome.results.length },
					)
					.then((outcome) => outcome.results)
					.catch((): RetrievalResult[] => [])
					.then((results) => {
						task.results = results;
						task.settled = true;
						if (task.late) {
							recordLateArrival(task);
						} else {
							boardTracker?.addRetrievalResults(surface, results);
						}
					});
				(task as { promise: Promise<void> }).promise = p;
				remoteTasks.push(task);
			}
			if (web) {
				const task: RemoteTask = {
					kind: "web",
					surface: "web",
					searchQuery,
					fallback: WEB_SEARCH_TOOL_NAME,
					settled: false,
					late: false,
					results: [],
					promise: Promise.resolve(),
				};
				const p = this.searchProgress
					.track("web", "Web search", this.prefetchWebSearch(searchQuery, signal), {
						count: (outcome) => outcome.results.length,
					})
					.then((outcome) => {
						task.results = [...outcome.results];
						if (outcome.error !== undefined) task.webError = outcome.error;
						task.settled = true;
						if (task.late) {
							recordLateArrival(task);
						} else {
							boardTracker?.addRetrievalResults("web", outcome.results);
						}
					});
				(task as { promise: Promise<void> }).promise = p;
				remoteTasks.push(task);
			}
		}

		const [minSyncPerQuery, initialLightfindHits, extraLightfindHits] = await Promise.all([
			Promise.all(minSyncPromises),
			initialLightfindPromise,
			extraLightfindPromise,
		]);

		if (remoteTasks.length > 0 && remoteTasks.some((task) => !task.settled)) {
			const allRemote = Promise.all(remoteTasks.map((task) => task.promise));
			if (this.remotePrefetchGraceMs > 0) {
				let timer: ReturnType<typeof setTimeout> | undefined;
				await Promise.race([
					allRemote,
					new Promise<void>((resolve) => {
						timer = setTimeout(resolve, this.remotePrefetchGraceMs);
					}),
				]);
				if (timer !== undefined) clearTimeout(timer);
			}
			for (const task of remoteTasks) {
				if (!task.settled) task.late = true;
			}
		}

		const seenLightfind = new Set<string>();
		const lightfindHits: LightFindIdfHit[] = [];
		for (const hit of [...initialLightfindHits, ...extraLightfindHits]) {
			if (seenLightfind.has(hit.path)) continue;
			seenLightfind.add(hit.path);
			lightfindHits.push(hit);
		}
		const lightfindSection = formatLightFindPrefetchSection(lightfindHits);
		const webFailures: string[] = [];
		const perQueryDatasourceBuckets: RetrievalResult[][][] = queries.map(() => datasources.map(() => []));
		const perQueryWebBuckets: RetrievalResult[][] = queries.map(() => []);

		for (const task of remoteTasks) {
			if (!task.settled || task.late) continue;
			const queryIndex = queries.indexOf(task.searchQuery);
			if (queryIndex < 0) continue;
			if (task.kind === "web") {
				if (task.webError !== undefined) webFailures.push(`${JSON.stringify(task.searchQuery)}: ${task.webError}`);
				perQueryWebBuckets[queryIndex] = task.results;
			} else {
				const dsId = task.surface.slice("datasource:".length);
				const dsIndex = datasources.indexOf(dsId);
				if (dsIndex >= 0) perQueryDatasourceBuckets[queryIndex]![dsIndex] = task.results;
			}
		}

		for (const [index, vector] of minSyncPerQuery.entries()) {
			const searchQuery = queries[index];
			if (searchQuery === undefined) continue;
			const perDatasource = perQueryDatasourceBuckets[index] ?? [];
			const webHits = perQueryWebBuckets[index] ?? [];
			const labelled = [
				...vector.map((result) => ({ result, fallback: SEARCH_MINSYNC_DOCUMENTS_TOOL_NAME })),
				...perDatasource.flatMap((results, datasourceIndex) =>
					results.map((result) => ({
						result,
						fallback: singleDatasourceToolName(datasources[datasourceIndex] ?? ""),
					})),
				),
				...webHits.map((result) => ({
					result,
					fallback: WEB_SEARCH_TOOL_NAME,
				})),
			];
			for (const { result, fallback } of labelled) {
				const method = typeof result.metadata.method === "string" ? result.metadata.method : fallback;
				this.evidenceOrigins.add({ query: searchQuery, method, source: result.source, content: result.content });
			}
			this.rankingRun?.retrieved({ surface: "minsync", query: searchQuery, results: vector });
			for (const [datasourceIndex, results] of perDatasource.entries()) {
				this.rankingRun?.retrieved({
					surface: `datasource:${datasources[datasourceIndex] ?? ""}`,
					query: searchQuery,
					results,
				});
			}
			this.rankingRun?.retrieved({ surface: "web", query: searchQuery, results: webHits });
		}
		if (webFailures.length > 0) {
			this.routingDiagnostics.push({
				code: "web-search-failed",
				severity: "warning",
				message:
					`The web search failed for ${webFailures.length} of ${queries.length} ` +
					`${queries.length === 1 ? "query" : "queries"}: ${webFailures.join("; ")}. ` +
					`The run continued without that web evidence.`,
				source: "web",
			});
		}
		const seenChunks = new Set<string>();
		const unseen = (result: RetrievalResult): boolean => {
			const key = `${result.source}\0${result.content}`;
			if (seenChunks.has(key)) return false;
			seenChunks.add(key);
			return true;
		};
		const minSyncResults = interleave(minSyncPerQuery).filter(unseen);
		const datasourceResults = interleave(
			perQueryDatasourceBuckets.map((perDatasource) => interleave(perDatasource)),
		).filter(unseen);
		const webResults = interleave(perQueryWebBuckets).filter(unseen);
		let reranked: RetrievalResult[] | undefined;
		let rerankFailed = false;
		try {
			reranked = await this.searchProgress.step(
				"rerank",
				"Ranking the candidates",
				() => this.rerankPrefetchPool(query, minSyncResults, datasourceResults, webResults, signal),
				(ranked) => (ranked === undefined ? undefined : `${ranked.length} kept`),
				this.reranker?.describe().model,
			);
		} catch (error) {
			rerankFailed = true;
			if (!signal.aborted) this.reportRerankFailure(error);
		}
		if (reranked !== undefined) {
			const descriptor = this.reranker?.describe();
			this.rankingRun?.reranked({
				provider: descriptor?.provider ?? "unknown",
				model: descriptor?.model ?? "unknown",
				results: reranked,
			});
			const shown = this.applyLtr(reranked);
			this.rankingRun?.exposed({ surface: "baseline", query, results: shown });
			reranked = shown;
			boardTracker?.applyReranked(reranked);
			const baseline = formatRerankedBaseline(
				reranked,
				reranked.map((result) => this.evidenceLedger.registerResult("baseline", result)),
				(source) => this.versionBadgeFor(source),
			);
			const parts = [
				...(queries.length > 1 ? [formatSearchQueries(queries)] : []),
				baseline,
				...(lightfindSection.length > 0 ? [lightfindSection] : []),
			];
			return parts.join("\n\n");
		}

		// Evidence ids are issued once per candidate and never restart, so a
		// candidate id never means two different candidates.
		const sections: string[] = [];
		if (queries.length > 1) sections.push(formatSearchQueries(queries));
		const idFor = (result: RetrievalResult): string => this.evidenceLedger.registerResult("baseline", result);
		let shownMinSync = minSyncResults.slice(0, this.limits.prefetch.sectionLimit);
		let shownDatasource = datasourceResults.slice(0, this.limits.prefetch.sectionLimit);
		let shownWeb = webResults.slice(0, this.limits.prefetch.sectionLimit);
		if (rerankFailed && this.rerankTopN !== undefined) {
			// Retrieval order, not rerank order: fill the cut round-robin by rank
			// across the sources so one source cannot take every slot, and
			// each source keeps its own order.
			const sources = [shownMinSync, shownDatasource, shownWeb];
			const quota = sources.map(() => 0);
			for (let taken = 0, rank = 0; taken < this.rerankTopN; rank++) {
				let advanced = false;
				for (const [slot, source] of sources.entries()) {
					if (rank >= source.length || taken >= this.rerankTopN) continue;
					quota[slot] = rank + 1;
					taken++;
					advanced = true;
				}
				if (!advanced) break;
			}
			shownMinSync = shownMinSync.slice(0, quota[0]);
			shownDatasource = shownDatasource.slice(0, quota[1]);
			shownWeb = shownWeb.slice(0, quota[2]);
		}
		// The sections below are shown in this order, so this is the order the model reads the candidates in.
		this.rankingRun?.exposed({
			surface: "baseline",
			query,
			results: [...shownMinSync, ...shownDatasource, ...shownWeb],
		});
		if (shownMinSync.length > 0) {
			sections.push(
				`MinSync semantic initial candidates:\n${shownMinSync
					.map(
						(result) =>
							`[${idFor(result)}] ${result.source}${resultContextSuffix(result.metadata)}${this.versionBadgeFor(result.source)}\n${result.content.replace(/\s+/gu, " ")}`,
					)
					.join("\n")}`,
			);
		}
		if (shownDatasource.length > 0) {
			sections.push(
				`Datasource initial candidates:\n${shownDatasource
					.map(
						(result) =>
							`[${idFor(result)}] ${result.source}${resultContextSuffix(result.metadata)}\n${result.content.replace(/\s+/gu, " ")}`,
					)
					.join("\n")}`,
			);
		}
		if (shownWeb.length > 0) {
			sections.push(
				`Web initial candidates:\n${shownWeb
					.map((result) => `[${idFor(result)}] ${result.source}\n${result.content.replace(/\s+/gu, " ")}`)
					.join("\n")}`,
			);
		}
		if (lightfindSection.length > 0) {
			sections.push(lightfindSection);
		}
		return sections.length === 0
			? "No initial retrieval candidates were available; use the configured tools and report degradation honestly."
			: sections.join("\n\n");
	}

	private resolveLightFindPrefetchScope(scope: string | undefined): {
		readonly skip: boolean;
		readonly path?: string;
	} {
		if (scope === undefined || scope.trim().length === 0) return { skip: false };
		const normalized = scope.trim();
		const knownDatasources = this.listDatasources().map((d) => d.datasourceId);
		for (const id of knownDatasources) {
			if (normalized === `/${id}` || normalized.startsWith(`/${id}/`)) {
				return { skip: true };
			}
		}
		if (isAbsolute(normalized) && existsSync(normalized)) {
			return { skip: false, path: normalized };
		}
		for (const root of planSourceRoots(this.searchPaths)) {
			if (virtualRootMatches(normalized, root)) {
				return { skip: false, path: root.rootPath };
			}
		}
		return { skip: true };
	}

	private async prefetchLightFindFileNames(
		queries: readonly string[],
		options: RetrievalOptions,
		signal: AbortSignal,
	): Promise<readonly LightFindIdfHit[]> {
		if (this.lightfindClient === undefined || signal.aborted) return [];
		const scope = this.resolveLightFindPrefetchScope(options.scope);
		if (scope.skip) return [];
		const terms = extractLightFindIdfTerms(queries);
		if (terms.length === 0) return [];
		const client = this.lightfindClient;
		try {
			const result = await this.searchProgress.track(
				"lightfind",
				"LightFind file-name search",
				client.searchIdf({
					terms,
					kind: "files",
					matchPath: true,
					...(scope.path !== undefined ? { path: scope.path } : {}),
					maxResults: DEFAULT_LIGHTFIND_PREFETCH_TOP_K,
				}),
				{ count: (outcome) => (outcome.ok ? outcome.results.length : 0) },
			);
			return result.ok ? result.results : [];
		} catch {
			return [];
		}
	}

	/**
	 * MinSync candidates for one baseline query. A reranker decides the final order, so it is shown what either
	 * MinSync channel found: dense and SPLADE are queried separately (MinSync's own `hybrid` fuses them by RRF
	 * and cuts the list before the reranker sees it) and the two lists are unioned by rank. Without a reranker the
	 * baseline is the order itself, so it stays the dense list alone. A failing channel is reported and the other
	 * channel's candidates still count; MinSync being absent still fails the run.
	 */
	private versionBadgeFor(sourcePath: string): string {
		return this.versionFamilyCache?.formatBadge(sourcePath) ?? "";
	}

	private async prefetchMinSyncCandidates(searchQuery: string, options: RetrievalOptions): Promise<RetrievalResult[]> {
		const sparse = this.reranker === undefined ? undefined : this.minSyncSparseMethod;
		// Only run the secondary BM25 channel when a reranker is present AND the workspace index is ready
		// (so unit tests that stub only dense+sparse without a real workspace stay unaffected).
		const bm25 =
			this.reranker !== undefined && this.minSyncBm25Method?.isReady() ? this.minSyncBm25Method : undefined;
		const channels: MinSyncChannelEntry[] = [
			{ id: "minsync", channel: "vector", label: "MinSync semantic search", method: this.minSyncMethod },
		];
		if (sparse !== undefined) {
			channels.push({ id: "minsync-sparse", channel: "sparse", label: "MinSync SPLADE search", method: sparse });
		}
		if (bm25 !== undefined) {
			channels.push({ id: "minsync-bm25", channel: "bm25", label: "MinSync BM25 search", method: bm25 });
		}
		const denseEmbedderModel =
			typeof this.minSyncMethod.queryEmbedderModel === "function"
				? this.minSyncMethod.queryEmbedderModel()
				: undefined;
		const candidates = await retrieveMinSyncChannelUnion(channels, searchQuery, {
			retrievalOptions: options,
			track: (entry, run) =>
				this.searchProgress.track(entry.id, entry.label, run, {
					count: (found) => found.length,
					...(entry.id === "minsync" && denseEmbedderModel !== undefined ? { model: denseEmbedderModel } : {}),
				}),
			onChannelFailure: ({ entry, error }) => {
				const kind = entry.id === "minsync" ? "dense" : entry.id === "minsync-sparse" ? "SPLADE" : "BM25";
				this.routingDiagnostics.push({
					code: "retrieval-method-failed",
					severity: "warning",
					message: `MinSync ${kind} search failed and its candidates were skipped; the other channel's were used: ${describeRetrievalError(error)}`,
					source: entry.id,
				});
			},
		});
		return this.filterExcludedRetrievalResults(candidates);
	}

	/**
	 * One web search for the baseline, on the same provider chain, ordering, and
	 * credentials as the `web_search` tool. Hits carry the URL as their source
	 * and the title plus snippet as their content, so they merge, rerank, and
	 * register like any other candidate. A failure contributes no evidence and
	 * is reported by the caller; a steer abort is the user stopping the search,
	 * not a failure.
	 */
	private async prefetchWebSearch(searchQuery: string, signal: AbortSignal): Promise<PrefetchedWebSearch> {
		const web = this.webSearchOptions;
		if (web === undefined) return { results: [] };
		const modelAuth = web.modelAuth?.();
		try {
			const search = await executeWebSearch(
				{ query: searchQuery, ...(web.provider !== undefined ? { provider: web.provider } : {}) },
				{
					signal,
					...(web.timeoutSeconds !== undefined ? { timeoutMs: web.timeoutSeconds * 1_000 } : {}),
					...(web.order !== undefined ? { order: web.order } : {}),
					...(web.exclude !== undefined ? { exclude: web.exclude } : {}),
					...(modelAuth !== undefined ? { modelAuth } : {}),
				},
			);
			if (search.details.error !== undefined) return { results: [], error: search.details.error };
			const sources = search.details.response.sources;
			return {
				results: sources.map((source, index) => ({
					id: `web:${index}:${source.url}`,
					source: source.url,
					content: source.snippet ? `${source.title} — ${source.snippet}` : source.title,
					score: 1 - index / Math.max(sources.length, 1),
					metadata: { method: WEB_SEARCH_TOOL_NAME },
				})),
			};
		} catch (error) {
			if (signal.aborted) return { results: [] };
			return { results: [], error: error instanceof Error ? error.message : String(error) };
		}
	}

	/**
	 * Rerank the pre-fast-answer baseline pool — MinSync
	 * chunks, Jev-selected datasource chunks, and prefetched web hits — down to
	 * the configured `rerank.topN`. With decomposition the pool merges every
	 * search query's hits (interleaved), capped at the same per-source sizes as a
	 * single query so the rerank request does not grow with the query count.
	 * Returns `undefined` when reranking is disabled or the pool is empty. A
	 * configured reranker that is unavailable, throws, or returns nothing for a
	 * non-empty pool throws, so the caller can report it and fall back.
	 */
	private async rerankPrefetchPool(
		query: string,
		minSyncResults: readonly RetrievalResult[],
		datasourceResults: readonly RetrievalResult[],
		webResults: readonly RetrievalResult[],
		signal: AbortSignal,
	): Promise<RetrievalResult[] | undefined> {
		const reranker = this.reranker;
		if (reranker === undefined) return undefined;
		const rawCandidates: RetrievalResult[] = minSyncResults.slice(0, this.limits.prefetch.minSyncTopK);
		rawCandidates.push(...datasourceResults.slice(0, this.limits.prefetch.sectionLimit));
		rawCandidates.push(...webResults.slice(0, this.limits.prefetch.sectionLimit));
		if (rawCandidates.length === 0) return undefined;
		// Shared canonical reranking core: rerank text candidates to `rerank.topN` while preserving
		// prose-less direct multimodal hits (images without a visual mirror, audio/video windows).
		return rerankCandidates(reranker, query, rawCandidates, {
			...(this.rerankTopN === undefined ? {} : { topN: this.rerankTopN }),
			signal,
		});
	}

	/**
	 * Opt-in learning-to-rank step: reorder the reranked baseline with the configured model. A disabled setting does
	 * nothing at all. An enabled setting that cannot serve (no model passed its gate, the model is gone or no longer
	 * matches this build's features, or scoring throws) leaves the reranker's order untouched and says why in a
	 * diagnostic; evidence is never added or dropped.
	 */
	private applyLtr(reranked: readonly RetrievalResult[]): RetrievalResult[] {
		if (this.ltrSettings.enabled !== true || this.rankingRun === undefined) return [...reranked];
		const scorer = createLtrScorer({
			enabled: true,
			...(this.ltrSettings.model !== undefined ? { model: this.ltrSettings.model } : {}),
			memoryPath: this.memoryFilePath,
		});
		if (scorer.status === "disabled") return [...reranked];
		if (scorer.status !== "active") {
			this.routingDiagnostics.push({
				code: "ltr-unavailable",
				severity: "warning",
				message: `Learning-to-rank is enabled but not used: ${scorer.reason}. The reranker's order was kept.`,
				source: "ltr",
			});
			return [...reranked];
		}
		const outcome = scorer.rank(this.rankingRun.snapshot({ finishedAt: Date.now() }), reranked);
		if (outcome.error !== undefined) {
			this.routingDiagnostics.push({
				code: "ltr-failed",
				severity: "warning",
				message: `Learning-to-rank model ${scorer.modelId} failed and the reranker's order was kept: ${outcome.error}`,
				source: "ltr",
			});
			return outcome.results;
		}
		this.rankingRun.servedBy(scorer.modelId);
		return outcome.results;
	}

	/**
	 * Surface a rerank failure the way a model error is surfaced: a diagnostic on
	 * the response and, in the TUI, a visible notice in the transcript. The run
	 * continues on the retrieval-order fallback.
	 */
	private reportRerankFailure(error: unknown): void {
		const name = this.reranker?.describe().name ?? "reranker";
		const reason = error instanceof Error ? error.message : String(error);
		const message = `Rerank failed (${name}); using retrieval order cut to the top ${this.rerankTopN} instead: ${reason}`;
		this.routingDiagnostics.push({ code: "rerank-failed", severity: "warning", message, source: name });
		void this.boundPiRuntime?.session
			.sendCustomMessage(
				{ customType: RERANK_FAILED_TYPE, content: [{ type: "text", text: message }], display: true },
				{ triggerTurn: false },
			)
			.catch(() => undefined);
	}

	buildSinglePassPrompt(
		query: string,
		options: RetrievalOptions,
		baseline: string,
		steers: readonly string[] = [],
	): string {
		const limit = typeof options.topK === "number" ? ` Cite at most ${options.topK} sources.` : "";
		const scope = options.scope ? ` Restrict scope to ${options.scope}.` : "";
		return (
			`Query: ${query}${limit}${scope}\n\n` +
			formatSteerContext(steers) +
			`Initial retrieval evidence (cite with the printed [eN] ids or [file:<abs path>] for files you open directly):\n${baseline}\n\n` +
			`Goal: deliver one complete, thoroughly verified final answer following the system prompt's Answer Guidelines.\n` +
			`- Start from the initial evidence above. When the baseline already settles a simple, single-source, conflict-free fact unambiguously, answer directly without redundant tool calls.\n` +
			`- Whenever details, completeness, multi-document aggregation, version freshness, visual/audio inspection, or exact numbers/tables could matter, use your tools (\`read\`, \`grep\`, \`lightfind_search\`, \`inspect_document_versions\`, datasource/web search, or \`python3\`/\`node\` via \`bash\`) to verify primary sources before answering.\n` +
			`- Before concluding that a requested document, photo, item, or fact does not exist, broaden your search across alternative keywords, file names, directories, and parsed/visual/audio mirrors at least once.\n` +
			`- Never mention internal search mechanics in your answer. End with your final answer as plain text.`
		);
	}

	/**
	 * True when the bound interactive session already holds an assistant turn:
	 * the query continues a conversation instead of opening one. Read from the
	 * transcript, so a fresh session (`/new`) starts over with the full pipeline.
	 */
	private isConversationTurn(): boolean {
		if (this.boundPiRuntime === undefined) return false;
		return this.boundPiRuntime.session.messages.some((message) => message.role === "assistant");
	}

	/**
	 * Prompt for a request Jev routed to `organize`: act on files and folders
	 * safely and report every change for reversibility.
	 */
	buildOrganizePrompt(query: string, skill: PackagedAgentSkill): string {
		return (
			`Goal: carry out the user's file/folder organization request on disk: ${query}\n\n` +
			`Scope: this is a local file-action task, not a document or web search — stay off content-retrieval, datasource, and web tools.\n\n` +
			`${formatSkillInvocation(skill)}\n\n` +
			`Finish with a concise report in the user's language (no tool call): what you did, anything skipped and why, and any follow-up needed.`
		);
	}

	/**
	 * Prompt for a request Jev routed to `extra`: complete the request in one turn
	 * with full tool access (knowledge answer, targeted lookup, or execution task).
	 */
	buildExtraPrompt(query: string, lightfindSection = ""): string {
		const askUser = this.askUserOffered
			? `ask via ${ASK_USER_TOOL_NAME} rather than guessing`
			: "state the missing detail rather than guessing";
		const header =
			lightfindSection.length > 0
				? `Goal: handle this request completely in this single turn (no follow-up turn): ${query}\n\n`
				: `Goal: handle this request completely in this single turn (no prefetched retrieval and no follow-up turn): ${query}\n\n`;
		const suffix = lightfindSection.length > 0 ? `\n\n${lightfindSection}` : "";
		return (
			header +
			`- Answer directly from stable general knowledge when that reliably settles it.\n` +
			`- Look up the user's records or current public facts with your tools whenever the answer depends on them.\n` +
			`- For action/coding/command tasks, execute the work with your tools and end with a concise outcome report.\n` +
			`- If a required choice belongs only to the user, ${askUser}.\n` +
			`- End with your final answer or report as plain text.` +
			suffix
		);
	}

	private withPermissionMode(prompt: string): string {
		if (this.terminal === undefined || this.permissions.isReadOnly) return prompt;
		return (
			`${prompt}\n\n<permission_mode>${this.permissions.mode}</permission_mode>\n` +
			`File changes are allowed now. This overrides every earlier message in this conversation that says the session is read-only.`
		);
	}

	/**
	 * One tool-capable turn for an action route (`organize`, `extra`): the model
	 * carries the request out with the tools it has and reports through its plain
	 * final message. No retrieval, no fast answer, no verification — and no route
	 * changes the session's active tools, so the turn prompt is what scopes the
	 * work. Returns the report, or `undefined` when the user stopped the run or
	 * the turn ended without one.
	 */
	private async runActionTurn(
		session: AutoRAGSearchSession,
		signal: AbortSignal,
		step: {
			readonly id: string;
			readonly label: string;
			readonly prompt: string;
			readonly question?: string;
			readonly model?: string;
		},
		transcript: () => readonly AgentMessage[],
	): Promise<string | undefined> {
		// pi's bash tool refuses to run from a missing cwd, and the request may
		// name paths under a workspace that has not been created yet.
		mkdirSync(this.workspaceProjectRoot, { recursive: true });
		let lastTurnStopReason: string | undefined;
		const unsubscribe = session.agent.subscribe((event) => {
			if (event.type === "message_end" && event.message.role === "assistant") {
				lastTurnStopReason = event.message.stopReason;
			}
		});
		try {
			await this.searchProgress.step(
				step.id,
				step.label,
				() => {
					lastTurnStopReason = undefined;
					return session.prompt(this.withPermissionMode(step.prompt), { question: step.question });
				},
				undefined,
				step.model,
			);
			while (!this.interactive.userAborted && !signal.aborted && this.interactive.queuedSteers.length > 0) {
				lastTurnStopReason = undefined;
				await session.prompt(buildSteerContinuationPrompt(this.interactive.steers));
			}
		} finally {
			unsubscribe();
		}
		this.interactive.acceptingSteers = false;
		if (this.interactive.userAborted) return undefined;
		const actionText = lastTurnStopReason === "length" ? undefined : finalAnswerText(transcript());
		if (actionText !== undefined) return actionText;
		return this.recoverFromLengthTruncation(
			session,
			transcript,
			() => this.interactive.userAborted,
			signal,
			(level) => session.piSession?.setThinkingLevel(level),
			lastTurnStopReason,
			step.model,
		);
	}

	private async recoverFromLengthTruncation(
		session: AutoRAGSearchSession,
		transcript: () => readonly AgentMessage[],
		stopped: () => boolean,
		signal: AbortSignal,
		setThinking: (level: AutoRAGThinkingLevel) => void,
		observedStopReason?: string,
		model?: string,
	): Promise<string | undefined> {
		if (stopped() || signal.aborted) return undefined;
		const stopReason = observedStopReason ?? lastAssistantStopReason(transcript());
		if (stopReason !== "length") return undefined;
		const previousTools = session.piSession?.getActiveToolNames();
		try {
			session.piSession?.setActiveToolsByName([]);
			setThinking("off");
			const prompt =
				"Your previous turn hit the output token limit before finishing. Write your complete, concise final answer now as plain text with inline [eN] citations using the evidence and calculations already gathered; do not call tools or re-derive from scratch.";
			await this.searchProgress.step(
				"recover",
				"Finalizing answer after output limit",
				() => session.prompt(prompt),
				undefined,
				model,
			);
		} finally {
			if (previousTools !== undefined) session.piSession?.setActiveToolsByName(previousTools);
		}
		if (stopped() || signal.aborted) return undefined;
		return finalAnswerText(transcript());
	}

	async refresh(force = false, opts?: AutoRAGRefreshOptions): Promise<AutoRAGRefreshResult> {
		const signal = opts?.signal;
		signal?.throwIfAborted();
		if (this.unavailableSearchPaths.length > 0) {
			throw new Error(
				`These folders are not available, so the index was left as it is: ${this.unavailableSearchPaths.join(", ")}. Reconnect them or remove them from the config, then start AutoRAG again.`,
			);
		}
		const emitProgress = (event: AutoRAGRefreshProgress): void => {
			try {
				opts?.onProgress?.(event);
			} catch {
				// Progress is observational: a host callback bug must not fail the indexing run.
			}
		};
		const methods = opts?.methods;
		const allMethods = methods === undefined;
		const wants = (m: RefreshMethod): boolean => allMethods || (methods as readonly RefreshMethod[]).includes(m);
		// Two-stage parsing:
		// - Stage 1 (`parsed`): fast base text parsing only — always runs for `parsed`/`minsync`/default refresh.
		// - Stage 2 (`visual`): opt-in advanced VLM/OCR enrichment layered on top of Stage 1 mirrors.
		//   Runs ONLY when explicitly requested (`methods` includes `"visual"`), never blocking Stage 1 onboarding
		//   (`methods: ["parsed", "minsync"]`) or fast default refreshes when `skipVisual: true`.
		const wantsVisual =
			opts?.skipVisual !== true && methods !== undefined && (methods as readonly RefreshMethod[]).includes("visual");
		const wantsAudio =
			opts?.skipAudio !== true && methods !== undefined && (methods as readonly RefreshMethod[]).includes("audio");
		const needsParsed = allMethods || wants("parsed") || wants("minsync") || wantsVisual || wantsAudio;
		const needsMinSync = allMethods || wants("minsync") || wantsVisual || wantsAudio;
		const runId = randomUUID();
		const startedAt = new Date().toISOString();
		let progress: PersistedRefreshProgress = {
			version: 1,
			runId,
			pid: process.pid,
			state: "running",
			phase: "parsed",
			startedAt,
			updatedAt: startedAt,
		};
		this.refreshState = {
			...this.refreshState,
			inFlight: true,
			lastStartedAt: startedAt,
		};
		// Syncs run alongside parsing, so a refresh that fails must stop the one in flight rather than leave it
		// running unattended; a caller's abort reaches it the same way.
		const syncAbort = new AbortController();
		const forwardAbort = (): void => syncAbort.abort(signal?.reason);
		signal?.addEventListener("abort", forwardAbort, { once: true });
		let minSyncPipeline: PipelinedSync | undefined;
		const firstBuild = needsParsed && needsMinSync ? this.minSyncMethod.beginFirstBuild() : undefined;
		const targetTier = opts?.tierOverride ?? this.minSyncMethod.resolvedTier();
		const shouldStage =
			needsParsed &&
			needsMinSync &&
			targetTier !== "bm25-only" &&
			((opts?.progressive === true && firstBuild !== undefined && opts?.tierOverride === undefined) ||
				opts?.stage1Only === true);
		const stage1TierOverride: MinSyncIndexingTier | undefined =
			opts?.tierOverride ?? (shouldStage ? "bm25-only" : undefined);
		try {
			writeRefreshProgress(this.workspaceProjectRoot, progress);
			const batchedMinSync = needsParsed && needsMinSync;
			const minSyncBatches: MinSyncSyncResult[] = [];
			const minSyncBatchFailures: SearchDocumentDiagnostic[] = [];
			let minSyncOmittedFailures = 0;
			let minSyncFailureIdentity: string | undefined;
			let minSyncFailureStreak = 0;
			let minSyncSystemicStop = false;
			let minSyncSyncedBase = 0;
			let minSyncTotalBase = 0;
			minSyncPipeline = batchedMinSync
				? new PipelinedSync({
						sync: async ({ index, virtualPaths }) => {
							syncAbort.signal.throwIfAborted();
							let syncTotal = minSyncTotalBase;
							const result = await this.syncMinSync(
								force && index === 1,
								syncAbort.signal,
								(minsyncProgress) => {
									syncTotal = minSyncTotalBase + minsyncProgress.total;
									progress = updateRefreshProgress(progress, {
										minsync: { synced: minSyncSyncedBase + minsyncProgress.processed, total: syncTotal },
									});
									writeRefreshProgress(this.workspaceProjectRoot, progress);
									emitProgress({
										phase: "minsync",
										processed: minSyncSyncedBase + minsyncProgress.processed,
										total: syncTotal,
									});
								},
								firstBuild,
								stage1TierOverride === undefined ? undefined : { tierOverride: stage1TierOverride },
							);
							minSyncBatches.push(result);
							// Every sync indexes the whole staged mirror, so a successful one also
							// indexes the files of any earlier failed sync: only failures after
							// the last success are still real. A failed sync's content stays
							// staged, so a later sync retries it and the pipeline moves on.
							if (result.ok) {
								minSyncBatchFailures.length = 0;
								minSyncOmittedFailures = 0;
								minSyncFailureIdentity = undefined;
								minSyncFailureStreak = 0;
							} else if (result.reason !== "lock-held") {
								// Keep both structured fields: different causes can share a public code.
								const identity = JSON.stringify([result.reason ?? null, result.diagnostic?.code ?? null]);
								minSyncFailureStreak = identity === minSyncFailureIdentity ? minSyncFailureStreak + 1 : 1;
								minSyncFailureIdentity = identity;
								minSyncSystemicStop = minSyncFailureStreak >= MINSYNC_SYSTEMIC_FAILURE_THRESHOLD;
								const retained = Math.min(
									virtualPaths.length,
									MINSYNC_BATCH_FAILURE_LIMIT - minSyncBatchFailures.length,
								);
								minSyncOmittedFailures += virtualPaths.length - retained;
								for (let pathIndex = 0; pathIndex < retained; pathIndex += 1) {
									minSyncBatchFailures.push({
										code: "minsync-sync-failed",
										severity: "warning",
										message: `This file stayed at its previous index entry: the sync that covered it could not index it and the next sync retries it. ${sanitizeDiagnosticMessage(result.diagnostic?.message ?? result.reason ?? "MinSync sync failed.")}`,
										source: virtualPaths[pathIndex],
									});
								}
							}
							minSyncSyncedBase = syncTotal;
							minSyncTotalBase = syncTotal;
							// A held lock means another sync owns the index: stop the pipeline instead
							// of failing every remaining sync against the same lock.
							// Repeated systemic failures stop at the next committed-batch callback;
							// already in-flight parsing may still commit its current batch.
							return minSyncSystemicStop || (!result.ok && result.reason === "lock-held")
								? { stop: true }
								: undefined;
						},
					})
				: undefined;
			const pipeline = minSyncPipeline;
			const summary = needsParsed
				? await this.syncParsedMirrors(force, {
						...(opts?.retrySkipped === true ? { retrySkipped: true } : {}),
						...(signal === undefined ? {} : { signal }),
						includeVisual: wantsVisual,
						includeAudio: wantsAudio,
						...(pipeline === undefined
							? {}
							: {
									onBatch: (batch: ParsedMirrorBatch): Promise<ParsedMirrorBatchOutcome | undefined> => {
										if (batch.final) {
											// Parsing is over: what is left is waiting for the last sync.
											progress = updateRefreshProgress(progress, { phase: "minsync" });
											writeRefreshProgress(this.workspaceProjectRoot, progress);
										}
										return pipeline.batch(batch);
									},
								}),
						onProgress: (parsedProgress) => {
							progress = updateRefreshProgress(progress, {
								phase: "parsed",
								sourceFiles: { total: parsedProgress.total },
								parsedCounts: {
									scanned: parsedProgress.processed,
									written: parsedProgress.written,
									deleted: parsedProgress.deleted,
									skipped: parsedProgress.skipped,
								},
							});
							// Coalesce display-marker writes; per-file durable recovery belongs to MinSync.
							if (
								parsedProgress.processed % REFRESH_PROGRESS_EVERY === 0 ||
								parsedProgress.processed >= parsedProgress.total
							) {
								writeRefreshProgress(this.workspaceProjectRoot, progress);
							}
							emitProgress({
								phase: "parsed",
								processed: parsedProgress.processed,
								total: parsedProgress.total,
								...(parsedProgress.currentVirtualPath === undefined
									? {}
									: { currentVirtualPath: parsedProgress.currentVirtualPath }),
							});
						},
					})
				: await this.scanMirrorStaleness();
			signal?.throwIfAborted();
			progress = updateRefreshProgress(progress, {
				phase: wants("datasources") ? "datasources" : "finalizing",
				sourceFiles: { total: summary.scanned },
				parsedCounts: {
					scanned: summary.scanned,
					written: summary.written,
					deleted: summary.deleted,
					skipped: summary.skipped,
				},
			});
			writeRefreshProgress(this.workspaceProjectRoot, progress);
			let minsync = batchedMinSync ? aggregateMinSyncBatches(minSyncBatches) : undefined;
			let pendingUpgradeTier: MinSyncIndexingTier | undefined;
			if (shouldStage && minsync?.ok && !minSyncSystemicStop) {
				writeParsedRefreshReadiness(this.workspaceProjectRoot, []);
				try {
					opts?.onStage1Ready?.({
						stage1Tier: "bm25-only",
						targetTier,
						scanned: summary.scanned,
						written: summary.written,
						synced: minsync.synced,
					});
				} catch {}
				if (opts?.stage1Only === true) {
					pendingUpgradeTier = targetTier;
				} else {
					signal?.throwIfAborted();
					progress = updateRefreshProgress(progress, { phase: "minsync" });
					writeRefreshProgress(this.workspaceProjectRoot, progress);
					let upgradeResult = await this.syncMinSync(
						false,
						syncAbort.signal,
						(minsyncProgress) => {
							progress = updateRefreshProgress(progress, {
								minsync: { synced: minsyncProgress.processed, total: minsyncProgress.total },
							});
							writeRefreshProgress(this.workspaceProjectRoot, progress);
							emitProgress({
								phase: "minsync",
								processed: minsyncProgress.processed,
								total: minsyncProgress.total,
							});
						},
						firstBuild,
					);
					if (
						!upgradeResult.ok &&
						targetTier === "full" &&
						upgradeResult.diagnostic?.code === "embedder-unavailable"
					) {
						const sparseFallback = await this.syncMinSync(
							false,
							syncAbort.signal,
							(minsyncProgress) => {
								progress = updateRefreshProgress(progress, {
									minsync: { synced: minsyncProgress.processed, total: minsyncProgress.total },
								});
								writeRefreshProgress(this.workspaceProjectRoot, progress);
								emitProgress({
									phase: "minsync",
									processed: minsyncProgress.processed,
									total: minsyncProgress.total,
								});
							},
							firstBuild,
							{ tierOverride: "sparse+bm25" },
						);
						if (sparseFallback.ok) {
							upgradeResult = sparseFallback;
						}
					}
					minsync = {
						...upgradeResult,
						synced: Math.max(minsync.synced, upgradeResult.synced),
					};
				}
			}
			if (minsync !== undefined) {
				progress = updateRefreshProgress(progress, {
					minsync: {
						synced: minsync.synced,
						total: Math.max(minSyncTotalBase, minsync.synced),
						...(minsync.filesFailed !== undefined && minsync.filesFailed.length > 0
							? { filesSkipped: minsync.filesFailed.length }
							: {}),
					},
				});
				writeRefreshProgress(this.workspaceProjectRoot, progress);
			}
			const datasources = wants("datasources") ? await this.indexDatasources(signal, emitProgress) : [];
			if (wants("datasources")) {
				progress = updateRefreshProgress(progress, {
					phase: "finalizing",
				});
				writeRefreshProgress(this.workspaceProjectRoot, progress);
			}
			signal?.throwIfAborted();
			let lightfind: AutoRAGLightFindRefreshResult | undefined;
			if (this.lightfindClient !== undefined && (allMethods || wants("lightfind") || needsParsed)) {
				progress = updateRefreshProgress(progress, { phase: "lightfind" });
				writeRefreshProgress(this.workspaceProjectRoot, progress);
				signal?.throwIfAborted();
				const indexed = await this.lightfindClient.index();
				lightfind = indexed.ok
					? { ok: true, indexedItems: indexed.indexedItems }
					: { ok: false, reason: indexed.reason, message: indexed.message };
			}
			let dupey: RefreshVersionFamiliesResult | undefined;
			if (this.dupeyOptions !== false && (allMethods || wants("dupey"))) {
				signal?.throwIfAborted();
				dupey = await refreshWorkspaceVersionFamilies(this.workspaceProjectRoot, {
					...(this.dupeyOptions || {}),
					locations: this.searchPaths,
					...(this.minSyncBinaryPath === undefined ? {} : { minSyncBinaryPath: this.minSyncBinaryPath }),
				});
			}
			progress = updateRefreshProgress(progress, { phase: "finalizing" });
			writeRefreshProgress(this.workspaceProjectRoot, progress);
			this.retrievalScopeBindings = buildRetrievalScopeBindings(
				this.workspaceProjectRoot,
				this.searchPaths,
				this.configuredSearchPaths,
				this.minSyncBinaryPath,
			);
			this.refreshState = {
				...this.refreshState,
				lastOutcome: "success",
				counts: {
					scanned: summary.scanned,
					written: summary.written,
					deleted: summary.deleted,
					skipped: summary.skipped,
				},
				mirrorDiagnostics: summary.diagnostics,
				minsync,
				datasources,
				lightfind,
				lastError: undefined,
			};
			if (needsParsed) {
				const duplicateScanWarnings: PersistedDuplicateScanWarning[] = summary.diagnostics
					.filter(
						(d): d is ParsedMirrorDiagnostic & { readonly reason: "timeout" | "scan-failed" } =>
							d.code === "duplicate-scan-failed" && (d.reason === "timeout" || d.reason === "scan-failed"),
					)
					.map((d) => ({
						code: "duplicate-scan-failed",
						severity: "warning",
						source: d.source,
						reason: d.reason,
						message: d.message,
					}));
				const needsOcrWarnings: PersistedNeedsOcrWarning[] = summary.diagnostics
					.filter((d) => d.code === "needs-ocr")
					.map((d) => ({
						code: "needs-ocr",
						severity: "warning",
						source: d.source,
						message: d.message,
					}));
				writeParsedRefreshReadiness(this.workspaceProjectRoot, duplicateScanWarnings, needsOcrWarnings);
			}
			progress = updateRefreshProgress(progress, {
				state: "success",
				finishedAt: new Date().toISOString(),
			});
			writeRefreshProgress(this.workspaceProjectRoot, progress);
			const minsyncDiagnostics = minSyncRefreshDiagnostics(minsync);
			if (minSyncSystemicStop && minsync !== undefined) {
				const terminal = minsyncDiagnostics[0] ?? toMinSyncReasonDiagnostic(minsync.reason ?? "unknown failure");
				minsyncDiagnostics.splice(0, minsyncDiagnostics.length, {
					...terminal,
					reason: sanitizeDiagnosticMessage(minsync.reason ?? minsync.diagnostic?.code ?? "unknown failure"),
					message: `${terminal.message} MinSync refresh stopped after ${MINSYNC_SYSTEMIC_FAILURE_THRESHOLD} consecutive sync failures with the same cause. Committed mirrors are retained; the next refresh resumes the committed work after the cause is fixed.`,
				});
			} else {
				minsyncDiagnostics.push(...minSyncBatchFailures);
				if (minSyncOmittedFailures > 0) {
					minsyncDiagnostics.push({
						code: "minsync-sync-failed",
						severity: "warning",
						source: "minsync",
						message: `${minSyncOmittedFailures} additional per-file MinSync sync failure warnings omitted (limit ${MINSYNC_BATCH_FAILURE_LIMIT}).`,
					});
				}
			}
			const publicMinsync: AutoRAGMinSyncRefreshResult | undefined = minsync
				? {
						ok: minsync.ok,
						synced: minsync.synced,
						...(minsync.reason !== undefined ? { reason: sanitizeDiagnosticMessage(minsync.reason) } : {}),
						...(minsyncDiagnostics.length > 0 ? { diagnostics: minsyncDiagnostics } : {}),
						...(minsync.stagingExcluded !== undefined && minsync.stagingExcluded.length > 0
							? { stagingExcludedCount: minsync.stagingExcluded.length }
							: {}),
						...(minsync.filesFailed !== undefined && minsync.filesFailed.length > 0
							? { filesSkippedCount: minsync.filesFailed.length }
							: {}),
					}
				: undefined;
			const lightfindDiagnostics = lightfindRefreshDiagnostics(lightfind);
			return {
				...summary,
				diagnostics: [
					...this.startupDiagnostics,
					...summary.diagnostics,
					...minsyncDiagnostics,
					...stagingExcludedDiagnostics(minsync?.stagingExcluded),
					...stagingFailedDiagnostics(minsync?.stagingFailed),
					...fileSkippedDiagnostics(minsync?.filesFailed),
					...lightfindDiagnostics,
				],
				minsync: publicMinsync,
				datasources,
				...(lightfind !== undefined ? { lightfind } : {}),
				...(dupey !== undefined ? { dupey } : {}),
				...(needsMinSync ? { tier: targetTier } : {}),
				...(shouldStage ? { staged: true } : {}),
				...(pendingUpgradeTier !== undefined ? { pendingUpgradeTier } : {}),
			};
		} catch (error) {
			syncAbort.abort(error);
			this.refreshState = {
				...this.refreshState,
				lastOutcome: "failed",
				lastError:
					error instanceof MirrorWorkspaceError
						? `Refresh failed: workspace not writable${error.code === undefined ? "" : ` (${error.code})`}`
						: error instanceof Error
							? `Refresh failed: ${error.name}`
							: "Refresh failed.",
			};
			progress = updateRefreshProgress(progress, {
				state: "failed",
				error: this.refreshState.lastError,
				finishedAt: new Date().toISOString(),
			});
			writeRefreshProgress(this.workspaceProjectRoot, progress);
			throw error;
		} finally {
			signal?.removeEventListener("abort", forwardAbort);
			await minSyncPipeline?.settle();
			firstBuild?.end();
			this.refreshState = {
				...this.refreshState,
				inFlight: false,
				lastFinishedAt: new Date().toISOString(),
			};
		}
	}

	/**
	 * One warning when nothing can embed, so semantic search is not silently lexical-only. The text names the
	 * way out; AutoRAG does not start the daemon itself. Shown by `status`, `lite status`, and the MCP status tool.
	 */
	private async embeddingDiagnostics(): Promise<SearchDocumentDiagnostic[]> {
		// A sparse-only index asked for no dense embedder; nothing is missing.
		if (isSparseOnlyEmbedder(this.minSyncEmbedderConfig)) return [];
		const health = await this.embedder.health().catch(() => undefined);
		if (health === undefined || health.alive) return [];
		return [
			{
				code: "embedding-unavailable",
				severity: "warning",
				message:
					health.backend === "remote"
						? `The configured remote embedding endpoint is not answering (${health.detail ?? "no response"}); semantic search is unavailable until it is back.`
						: "No embedding backend is running, so semantic search is unavailable (keyword search still works). Start `inl serve --idle-timeout 0` (docs/indexing/embedding-backends.md), press Ctrl+Shift+E in the TUI, or set minSync.embedder to a remote endpoint.",
				source: "embedding",
			},
		];
	}

	private refreshStatusInFlight: Promise<AutoRAGRefreshStatus> | undefined;

	/**
	 * Path-opaque snapshot of corpus freshness and the last refresh outcome. Runs
	 * a cheap parse-free staleness scan (stat only); never parses in this path.
	 *
	 * Freshness is read from disk, not from this instance's history: a separate CLI
	 * process (for example `autorag status` or `autorag lite status`) reports the
	 * corpus as current when the last refresh left parsed mirrors behind and no
	 * source has changed since.
	 */
	getRefreshStatus(): Promise<AutoRAGRefreshStatus> {
		if (this.refreshStatusInFlight !== undefined) return this.refreshStatusInFlight;
		const pending = this.computeRefreshStatus().finally(() => {
			this.refreshStatusInFlight = undefined;
		});
		this.refreshStatusInFlight = pending;
		return pending;
	}

	private async computeRefreshStatus(): Promise<AutoRAGRefreshStatus> {
		const persistedProgress = readRefreshProgress(this.workspaceProjectRoot);
		let engineUnavailable = this.minSyncMethod.isBinaryMissing();
		let staleDiagnostics: readonly ParsedMirrorDiagnostic[] = [];
		let protocolDiagnostic: SearchDocumentDiagnostic | undefined;
		if (!engineUnavailable) {
			try {
				staleDiagnostics = (await this.scanMirrorStaleness()).diagnostics;
			} catch (error) {
				if (!(error instanceof MinSyncStageError) || error.code !== "unsupported_protocol") throw error;
				engineUnavailable = true;
				protocolDiagnostic = {
					code: "minsync-sync-failed",
					severity: "error",
					source: "minsync",
					reason: error.code,
					message:
						"MinSync lacks the required durable stage protocol. Install the compatible build documented in docs/indexing/embedding-backends.md.",
				};
			}
		}
		const diagnostics: SearchDocumentDiagnostic[] = [
			...this.startupDiagnostics,
			...this.refreshState.mirrorDiagnostics.map(toSearchDiagnostic),
			...staleDiagnostics.map(toSearchDiagnostic),
			...(protocolDiagnostic === undefined ? [] : [protocolDiagnostic]),
			...(await this.embeddingDiagnostics()),
		];
		const activeSourceRoots = planSourceRoots(this.searchPaths);
		const activeSourcePrefixes = new Set(activeSourceRoots.map((root) => root.prefix));
		for (const warning of readPersistedDuplicateScanWarnings(this.workspaceProjectRoot)) {
			if (
				activeSourcePrefixes.has(warning.source) &&
				!diagnostics.some((d) => d.code === warning.code && d.source === warning.source)
			) {
				diagnostics.push(warning);
			}
		}
		for (const warning of readPersistedNeedsOcrWarnings(this.workspaceProjectRoot)) {
			if (
				activeSourceRoots.some((root) => virtualRootMatches(warning.source, root)) &&
				!diagnostics.some((d) => d.code === warning.code && d.source === warning.source)
			) {
				diagnostics.push(warning);
			}
		}
		for (const result of this.refreshState.datasources) {
			diagnostics.push(...mapDatasourceDiagnostics(result.diagnostics));
		}
		for (const diag of minSyncRefreshDiagnostics(this.refreshState.minsync)) {
			if (!diagnostics.some((d) => d.code === diag.code && d.source === diag.source)) {
				diagnostics.push(diag);
			}
		}
		diagnostics.push(...lightfindRefreshDiagnostics(this.refreshState.lightfind));
		if (this.refreshState.watchLimited) {
			diagnostics.push({
				code: "watch-limited",
				severity: "warning",
				message: "Filesystem watch hit its watcher cap; some directories fall back to manual/polling refresh.",
				source: "watch",
			});
		}
		if (this.refreshState.watchFailed) {
			diagnostics.push({
				code: "watch-failed",
				severity: "warning",
				message: "A filesystem watcher could not be established for a configured search path.",
				source: "watch",
			});
		}
		const persistedRunning = persistedProgress?.state === "running";
		const ownerAlive = persistedProgress !== undefined && isRefreshOwnerAlive(persistedProgress);
		const interrupted = persistedRunning && !ownerAlive && !this.refreshState.inFlight;
		if (interrupted) {
			diagnostics.push({
				code: "refresh-interrupted",
				severity: "error",
				message: "A previous refresh stopped before it completed.",
				source: "refresh",
			});
		}
		const state: AutoRAGRefreshStatus["state"] =
			this.refreshState.inFlight || (persistedRunning && ownerAlive)
				? "indexing"
				: interrupted
					? "failed"
					: persistedProgress?.state === "success" || persistedProgress?.state === "failed"
						? persistedProgress.state
						: this.refreshState.lastOutcome === "never"
							? "idle"
							: this.refreshState.lastOutcome;
		const parsedMirrorReady =
			this.refreshState.lastOutcome === "success" ||
			persistedProgress?.state === "success" ||
			existsSync(refreshReadinessPath(this.workspaceProjectRoot));
		const effectiveProgress = this.refreshState.inFlight || persistedRunning ? persistedProgress : undefined;
		return {
			state,
			inFlight: this.refreshState.inFlight,
			lastStartedAt: this.refreshState.lastStartedAt ?? persistedProgress?.startedAt,
			lastFinishedAt: this.refreshState.lastFinishedAt ?? persistedProgress?.finishedAt,
			counts: this.refreshState.counts,
			progress:
				effectiveProgress === undefined
					? undefined
					: {
							phase: effectiveProgress.phase,
							sourceFiles: effectiveProgress.sourceFiles,
							parsedCounts: effectiveProgress.parsedCounts,
							minsync: effectiveProgress.minsync,
							ownerAlive,
						},
			stale: engineUnavailable || !parsedMirrorReady || staleDiagnostics.length > 0,
			diagnostics,
			components: {
				...this.refreshComponentStatus(),
				...(protocolDiagnostic === undefined ? {} : { minsync: "unavailable" }),
			},
			lastError:
				this.refreshState.lastError ??
				(persistedProgress?.state === "failed" ? persistedProgress.error : undefined),
		};
	}

	/**
	 * Synchronous per-component readiness snapshot (minsync/datasources/everything/fsearch).
	 * `minsync` is "ready" only after a successful sync wrote its cursor;
	 * "configured" means the binary resolved but no index exists yet.
	 */
	refreshComponentStatus(): AutoRAGRefreshComponentStatus {
		const status: { minsync?: string; datasources?: string; lightfind?: string } = {};
		status.minsync = this.minSyncMethod.isBinaryMissing()
			? "unavailable"
			: this.refreshState.minsync?.ok === false
				? "degraded"
				: this.minSyncMethod.isReady()
					? "ready"
					: "configured";
		if (this.datasourceSkills.length > 0) {
			status.datasources = this.refreshState.datasources.some((result) => !result.ok) ? "degraded" : "configured";
		}
		if (this.lightfindClient !== undefined) {
			const lightfind = this.refreshState.lightfind;
			status.lightfind =
				lightfind === undefined
					? "configured"
					: lightfind.ok
						? "ready"
						: lightfind.reason === "binary-missing"
							? "unavailable"
							: "degraded";
		}
		return status;
	}

	/**
	 * Opt-in filesystem watch that keeps parsed mirrors and configured indexes
	 * current. Debounced, backpressure-limited (one in-flight refresh plus one
	 * coalesced rerun), stoppable, and safe under rapid change bursts. Excludes
	 * `.autorag`/`.git`/`node_modules` and does not follow symlinks. Coexists with
	 * the polling {@link startAutoRefresh}. Returns a handle whose stop() closes
	 * every watcher and prevents any further scheduled refresh.
	 */
	startWatchRefresh(options: AutoRAGWatchRefreshOptions = {}): AutoRAGWatchRefreshHandle {
		this.refreshState = { ...this.refreshState, watchLimited: false, watchFailed: false };
		const dirs = this.searchPaths.map((searchPath) => resolve(searchPath));
		const watcherFactory = options.watcherFactory ?? this.defaultWatcherFactory();
		const recheckMs = options.scheduleRecheckMs ?? 60_000;
		let stopped = false;
		let recheckTimer: ReturnType<typeof setInterval> | undefined;
		// Changes seen while the schedule is closed are not lost: one deferred refresh runs when it opens.
		const runWhenAllowed = async (): Promise<void> => {
			if (stopped) return;
			if (!(await this.indexScheduleDecision(options.schedule)).allowed) {
				if (recheckTimer === undefined) {
					recheckTimer = setInterval(() => {
						void runWhenAllowed().catch(() => {});
					}, recheckMs);
					recheckTimer.unref();
				}
				return;
			}
			if (recheckTimer !== undefined) {
				clearInterval(recheckTimer);
				recheckTimer = undefined;
			}
			await this.refresh(options.force ?? false);
		};
		const handle = createWatchRefresh({
			dirs,
			debounceMs: options.debounceMs ?? 200,
			maxWatchers: options.maxWatchers ?? 64,
			watcherFactory,
			runRefresh: runWhenAllowed,
			onLimit: () => {
				this.refreshState = { ...this.refreshState, watchLimited: true };
			},
		});
		return {
			trigger: () => handle.trigger(),
			stop(): void {
				stopped = true;
				if (recheckTimer !== undefined) clearInterval(recheckTimer);
				recheckTimer = undefined;
				handle.stop();
			},
		};
	}

	private defaultWatcherFactory(): WatcherFactory {
		return (dir, onChange): WatchWatcher => {
			try {
				const watcher = fsWatch(dir, { recursive: true, persistent: false }, (_event, filename) => {
					onChange(typeof filename === "string" ? filename : null);
				});
				watcher.on("error", () => {
					this.refreshState = { ...this.refreshState, watchFailed: true };
				});
				return { close: () => watcher.close() };
			} catch {
				this.refreshState = { ...this.refreshState, watchFailed: true };
				return { close: () => {} };
			}
		};
	}

	async syncParsedMirrors(
		force = false,
		options: Pick<ParsedMirrorSyncOptions, "signal" | "onProgress" | "retrySkipped" | "onBatch" | "batchSize"> & {
			/** Run Stage 2 (visual-rich VLM + OCR enrichment) on top of Stage 1 base mirrors. Default false (Stage 1 only). */
			readonly includeVisual?: boolean;
			readonly includeAudio?: boolean;
		} = {},
	): Promise<ParsedMirrorSyncResult> {
		const { includeVisual = false, includeAudio = false, ...syncOpts } = options;
		const duplicateFilter = await this.exactDuplicateExclusions();
		const visualParse = includeVisual
			? await resolveVisualParseSyncOptions({
					visualParse: this.visualParseOptions,
					workspaceRoot: this.workspaceProjectRoot,
					languages: this.languages,
					inheritedJev: this.jevOptions,
					agentDir: this.piAgentDir,
				})
			: undefined;
		const audio = includeAudio
			? resolveAudioParserOptions({
					audioParse: this.audioParseOptions,
					agentDir: this.piAgentDir,
				})
			: undefined;
		const effectiveParserOptions = audio !== undefined ? { ...this.parserOptions, audio } : this.parserOptions;
		const synced = await syncParsedMirrors({
			...syncOpts,
			...this.refreshLimits,
			root: this.workspaceProjectRoot,
			searchPaths: this.searchPaths,
			minSyncBinaryPath: await this.minSyncMethod.resolveBinary(),
			force,
			parserOptions: effectiveParserOptions,
			...(visualParse !== undefined ? { visualParse } : {}),
			excludeSourcePaths: duplicateFilter.excluded,
			singleParseExactDedup:
				this.excludeExactDuplicates && this.dupeyOptions !== false && this.exactDuplicateMode === "single-parse",
			userExcludedSourcePaths: new Set(this.excludePaths),
			cloudProbe: this.cloudProbe,
			// Cloud fingerprints feed the exact-duplicate exclusion, so they are recorded only when that is on.
			...(this.excludeExactDuplicates && this.dupeyOptions !== false
				? { cloudFingerprints: { dupey: this.dupeyOptions } }
				: {}),
		});
		if (duplicateFilter.diagnostics.length === 0) return synced;
		return {
			...synced,
			diagnostics: [...duplicateFilter.diagnostics, ...synced.diagnostics],
		};
	}

	/**
	 * Stage 2 opt-in advanced visual parsing: keeps Stage 1 base mirrors intact, runs the vision decision gate
	 * (`vlm` / `ocr` / `plain`) incrementally on rendered pages, writes supplementary visual/OCR mirrors on top,
	 * and syncs MinSync so both mirrors are searchable.
	 */
	refreshVisual(
		force = false,
		opts?: Omit<AutoRAGRefreshOptions, "methods" | "skipVisual">,
	): Promise<AutoRAGRefreshResult> {
		return this.refresh(force, { ...opts, methods: ["visual", "minsync"] });
	}

	refreshAudio(
		force = false,
		opts?: Omit<AutoRAGRefreshOptions, "methods" | "skipAudio">,
	): Promise<AutoRAGRefreshResult> {
		return this.refresh(force, { ...opts, methods: ["audio", "minsync"] });
	}

	/**
	 * Lightweight stat-only staleness scan used by status and when `refresh` is called with
	 * methods that exclude parsed mirrors (e.g. only `datasources`).
	 * Returns a zero-count `ParsedMirrorSyncResult` carrying fresh diagnostics
	 * so the refresh result and status remain consistent.
	 *
	 * It never runs a duplicate scan: that reads every file under every root and costs seconds
	 * on a large corpus. It reuses the exclusions the last refresh recorded instead, so it
	 * differs from a fresh scan in two narrow ways: an indexed file that has since become an
	 * older exact duplicate is not reported (the next refresh drops it), and a newly added file
	 * that is already a duplicate is reported stale until the next refresh excludes it.
	 */
	private async scanMirrorStaleness(): Promise<ParsedMirrorSyncResult> {
		const visualParse = await resolveVisualParseSyncOptions({
			visualParse: this.visualParseOptions,
			workspaceRoot: this.workspaceProjectRoot,
			languages: this.languages,
			inheritedJev: this.jevOptions,
			agentDir: this.piAgentDir,
		}).catch(() => undefined);
		const diagnostics = await detectMirrorStaleness({
			...this.refreshLimits,
			root: this.workspaceProjectRoot,
			searchPaths: this.searchPaths,
			minSyncBinaryPath: this.minSyncBinaryPath,
			parserOptions: this.parserOptions,
			...(visualParse !== undefined ? { visualParse } : {}),
			reuseRecordedDuplicateExclusions: true,
			userExcludedSourcePaths: new Set(this.excludePaths),
			cloudProbe: this.cloudProbe,
		});
		return {
			scanned: 0,
			written: 0,
			deleted: 0,
			skipped: 0,
			indexPath: join(this.workspaceProjectRoot, PARSED_MIRROR_SUBDIR),
			diagnostics,
		};
	}

	/** The machine's non-physical roots, resolved once; a probe failure reads as no roots, never an error. */
	private cloudRoots(): Promise<readonly CloudRoot[]> {
		this.cloudRootsPromise ??= (this.cloudProbe?.cloudRoots(this.searchPaths) ?? Promise.resolve([])).catch(() => []);
		return this.cloudRootsPromise;
	}

	private async exactDuplicateExclusions(): Promise<{
		readonly excluded: ReadonlySet<string>;
		readonly diagnostics: readonly ParsedMirrorDiagnostic[];
	}> {
		if (!this.excludeExactDuplicates || this.dupeyOptions === false || this.exactDuplicateMode === "single-parse")
			return { excluded: new Set(), diagnostics: [] };
		const excluded = new Set<string>();
		const diagnostics: ParsedMirrorDiagnostic[] = [];
		const userExcluded = new Set(this.excludePaths);
		const cloudRoots = await this.cloudRoots();
		// Cloud and network files are never scanned (their placeholders must not be read, and a network file
		// would be re-read over the wire), so their stored fingerprints from the refresh that read them join the
		// same hash groups as the scanned, non-cloud copies.
		const fingerprints = cloudFingerprintExclusions(loadCloudFingerprints(this.workspaceProjectRoot));
		for (const sourceRoot of planSourceRoots(this.searchPaths)) {
			const searchPath = sourceRoot.rootPath;
			const scope = cloudScope(searchPath, cloudRoots);
			let scan: DupeyScanResult;
			if (scope.insideCloudRoot) {
				// `dupey scan` opens file contents, which would re-download every released placeholder (and
				// re-read every network file), so such a search root is never scanned. Its cloud and network
				// files still join the merge through their stored fingerprints, so an exact duplicate among
				// them is still excluded.
				scan = { dir: searchPath, files: [], families: [], errors: [] };
			} else {
				try {
					scan = await scanWithDupey(searchPath, {
						...(this.dupeyOptions || {}),
						...(scope.nestedCloudRoots.length === 0
							? {}
							: { excludeDirs: scope.nestedCloudRoots.map((root) => basename(root.path)) }),
					});
				} catch (error) {
					if (!(error instanceof DupeyCliError)) throw error;
					const timedOut = error.timedOut || /\btimed out\b/i.test(error.message);
					const cause = sanitizeDuplicateScanCause(error.message, searchPath) || "unknown error";
					diagnostics.push({
						code: "duplicate-scan-failed",
						severity: "warning",
						source: sourceRoot.prefix,
						reason: timedOut ? "timeout" : "scan-failed",
						message: timedOut
							? `Exact-duplicate scan timed out for ${sourceRoot.prefix}; duplicates under this root were indexed: ${cause}`
							: `Exact-duplicate scan failed for ${sourceRoot.prefix}; duplicates under this root were indexed: ${cause}`,
					});
					continue;
				}
			}
			const selected = await selectExactDuplicateExclusions(
				searchPath,
				scan,
				(path) => isPathExcluded(path, userExcluded),
				fingerprints,
			);
			for (const path of selected.excluded) excluded.add(path);
		}
		return { excluded, diagnostics };
	}

	/**
	 * `session` marks this as one sync of a refresh that builds the index from nothing, which queries may read beside; only the
	 * refresh passes it.
	 */
	async syncMinSync(
		force = false,
		signal?: AbortSignal,
		onProgress?: (progress: MinSyncSyncProgress) => void,
		session?: FirstBuildSession,
		options?: { readonly tierOverride?: MinSyncIndexingTier },
	): Promise<MinSyncSyncResult> {
		const result = await this.minSyncMethod.sync(force, signal, onProgress, session, options);
		this.refreshState = { ...this.refreshState, minsync: result };
		return result;
	}

	async searchLightfind(request: LightFindSearchRequest): Promise<LightFindSearchResult> {
		if (this.lightfindClient === undefined) {
			return { ok: false, reason: "unsupported-platform", message: "LightFind is not enabled on this host." };
		}
		return this.lightfindClient.search(request);
	}

	async stopLightfind(): Promise<void> {
		await this.lightfindClient?.stop();
	}

	/**
	 * Programmatic retrieval across all registered methods, merged via min-max
	 * normalization + source dedup. Activates the RetrievalMethodRegistry /
	 * ParallelRetriever / ResultMerger pipeline. Returns opaque root-relative
	 * sourced results.
	 */
	async retrieve(query: string, options: RetrievalOptions = {}): Promise<RetrievalResult[]> {
		return (await this.retrieveWithDiagnostics(query, options)).results;
	}

	/**
	 * Programmatic retrieval that also returns diagnostics for any
	 * retrieval method that failed (e.g. MinSync binary missing). Healthy method
	 * results are preserved. The legacy {@link retrieve} return shape is unchanged.
	 */
	async retrieveWithDiagnostics(
		query: string,
		options: RetrievalOptions = {},
	): Promise<{ results: RetrievalResult[]; diagnostics: RetrievalDiagnostic[]; window?: RetrievalWindowReport }> {
		const { results, diagnostics, window } = await this.getRetrievalEngine().retrieve(
			query,
			this.normalizeRetrievalOptions(options),
		);
		return { results, diagnostics, ...(window === undefined ? {} : { window }) };
	}

	async searchAllDocuments(
		query: string,
		options: {
			readonly topK?: number;
			readonly scope?: string;
			readonly since?: number;
			readonly until?: number;
			readonly signal?: AbortSignal;
		} = {},
	): Promise<{ results: RetrievalResult[]; diagnostics: RetrievalDiagnostic[]; window?: RetrievalWindowReport }> {
		return this.retrieveWithDiagnostics(query, {
			topK: options.topK,
			scope: options.scope,
			...(options.since === undefined ? {} : { since: options.since }),
			...(options.until === undefined ? {} : { until: options.until }),
			...(options.signal === undefined ? {} : { signal: options.signal }),
		});
	}

	/**
	 * Search one datasource connection only. Only the target connection's
	 * retrieval methods are registered with the retriever, so no other
	 * datasource CLI is spawned at all and only that connection's hits are
	 * returned. An unknown `datasourceId` yields an empty result set.
	 *
	 * This backs the generated `search_datasource_<id>` tools; every configured
	 * connection has one. Cross-datasource fan-out is
	 * {@link searchAllDocuments}, which spans every retrieval method.
	 */
	async searchSingleDatasourceDocuments(
		datasourceId: string,
		query: string,
		options: {
			readonly topK?: number;
			readonly scope?: string;
			readonly since?: number;
			readonly until?: number;
			readonly filters?: Readonly<Record<string, readonly string[]>>;
			readonly signal?: AbortSignal;
		} = {},
	): Promise<{ results: RetrievalResult[]; diagnostics: RetrievalDiagnostic[]; window?: RetrievalWindowReport }> {
		const hasMethod = this.methodRegistry.list().some((method) => method.describe().datasourceId === datasourceId);
		if (!hasMethod) return { results: [], diagnostics: [] };
		const retrievalOptions: RetrievalOptions = {
			...this.activeRetrievalOptions,
			topK: options.topK ?? this.limits.singleDatasourceTopK,
			scope: options.scope,
			// Single-datasource retrieval is intentionally NOT model-reranked: the
			// caller already narrowed to one connection, so the merged order is kept.
			rerank: false,
			...(options.filters === undefined ? {} : { filters: options.filters }),
			...(options.since === undefined ? {} : { since: options.since }),
			...(options.until === undefined ? {} : { until: options.until }),
			...(options.signal === undefined ? {} : { signal: options.signal }),
		};
		const { results, diagnostics, window } = await this.getRetrievalEngine().retrieveSelected(
			query,
			{ datasourceIds: [datasourceId], local: false },
			retrievalOptions,
		);
		return { results, diagnostics, ...(window === undefined ? {} : { window }) };
	}

	/**
	 * The per-search filters one datasource connection offers now, with the exact ids each accepts. Read from the
	 * datasource itself, so a connection that cannot answer (CLI missing, empty index) offers none and a value is not
	 * second-guessed here. Also refreshes what the connection's tool description names.
	 */
	async searchFilterSpecs(datasourceId: string, signal?: AbortSignal): Promise<readonly SearchFilterSpec[]> {
		const skill = this.datasourceSkills.find((candidate) => candidate.describe().datasourceId === datasourceId);
		if (skill?.searchFilters === undefined || signal?.aborted === true) return [];
		try {
			const specs = await skill.searchFilters();
			this.searchFilterCache.set(datasourceId, specs);
			return specs;
		} catch {
			// A filter list is a convenience for the model; a failing datasource still answers searches (or reports why not).
			return [];
		}
	}

	/** Reads every connection's filters once, before a session declares its tools, so the ids appear in the descriptions. */
	private async refreshSearchFilters(signal?: AbortSignal): Promise<void> {
		const ids = new Set<string>();
		for (const skill of this.datasourceSkills) {
			const id = skill.describe().datasourceId;
			if (id !== undefined && skill.searchFilters !== undefined) ids.add(id);
		}
		await Promise.all([...ids].map((id) => this.searchFilterSpecs(id, signal)));
	}

	/** The retrieval method registry (posix, MinSync, and datasource methods). */
	getMethodRegistry(): RetrievalMethodRegistry {
		return this.methodRegistry;
	}

	/**
	 * The standalone retrieval engine for this agent's method pipeline.
	 * Built on first access using the agent's registered methods and configured
	 * datasource catalog. Model-free — no agent state required.
	 */
	private retrievalEngine: RetrievalEngine | undefined;
	getRetrievalEngine(): RetrievalEngine {
		if (this.retrievalEngine === undefined) {
			this.retrievalEngine = new RetrievalEngine({
				registry: this.methodRegistry,
				defaultTopK: this.limits.mergedEvidenceCeiling,
				...(this.limits.recordCut === undefined ? {} : { recordCut: this.limits.recordCut }),
				...(this.reranker !== undefined ? { reranker: this.reranker } : {}),
				...(this.rerankTopN !== undefined ? { rerankTopN: this.rerankTopN } : {}),
				rerankCandidateTopK: this.limits.prefetch.minSyncTopK,
				datasourceIds: () => [
					...new Set([
						...this.listDatasources().map((entry) => entry.datasourceId),
						...derivedDatasourceIds(this.methodRegistry.list()),
					]),
				],
			});
		}
		return this.retrievalEngine;
	}

	getSystemPrompt(): string {
		return this.innerAgent.state.systemPrompt;
	}

	private excludedPathMatcherCache:
		| { readonly excludePaths: readonly string[]; readonly matches: (path: string) => boolean }
		| undefined;

	private excludedPathMatcher(): (path: string) => boolean {
		const cached = this.excludedPathMatcherCache;
		if (cached !== undefined && cached.excludePaths === this.excludePaths) return cached.matches;
		const matches = createCanonicalPathExclusionMatcher(this.excludePaths);
		this.excludedPathMatcherCache = { excludePaths: this.excludePaths, matches };
		return matches;
	}

	private filterExcludedRetrievalResults(results: readonly RetrievalResult[]): RetrievalResult[] {
		if (this.allowExcludedToolAccess || this.excludePaths.length === 0) return [...results];
		const isExcluded = this.excludedPathMatcher();
		return results.filter((result) => {
			if (isAbsolute(result.source) && isExcluded(result.source)) return false;
			const metaSource = result.metadata?.sourcePath;
			if (typeof metaSource === "string" && isAbsolute(metaSource) && isExcluded(metaSource)) return false;
			return true;
		});
	}

	private wrapLocalRetrievalMethod<
		T extends {
			retrieve(query: string, options: RetrievalOptions): Promise<RetrievalResult[]>;
			describe(): { name: string };
		},
	>(method: T): T {
		return new Proxy(method, {
			get: (target, property, receiver) => {
				if (property !== "retrieve") return Reflect.get(target, property, receiver);
				return async (query: string, options: RetrievalOptions) =>
					this.filterExcludedRetrievalResults(await target.retrieve.call(target, query, options));
			},
		}) as T;
	}

	private remoteFilteredRetrievalMethod<
		T extends {
			retrieve(query: string, options: RetrievalOptions): Promise<RetrievalResult[]>;
			describe(): { name: string };
		},
	>(method: T): T {
		return new Proxy(method, {
			get: (target, property, receiver) => {
				if (property !== "retrieve") return Reflect.get(target, property, receiver);
				return async (query: string, options: RetrievalOptions) => {
					const effective = { ...this.activeRetrievalOptions, ...options };
					return this.filterExcludedRetrievalResults(await target.retrieve.call(target, query, effective));
				};
			},
		}) as T;
	}

	private normalizeRetrievalOptions(options: RetrievalOptions): RetrievalOptions {
		const scope = this.resolveRetrievalScope(options.scope);
		if (scope === undefined) {
			const { scope: _scope, ...rest } = options;
			return rest;
		}
		return { ...options, scope };
	}

	private resolveRetrievalScope(scope: string | undefined): string | undefined {
		return resolveRetrievalScope(
			scope,
			this.retrievalScopeBindings,
			process.platform,
			this.datasourceVirtualScopePrefixes,
		);
	}
}

/** Round-robin merge of ranked lists: every list's first item, then every list's second, and so on. */
function interleave<T>(lists: readonly (readonly T[])[]): T[] {
	const merged: T[] = [];
	const longest = Math.max(0, ...lists.map((list) => list.length));
	for (let rank = 0; rank < longest; rank++) {
		for (const list of lists) {
			const item = list[rank];
			if (item !== undefined) merged.push(item);
		}
	}
	return merged;
}

/**
 * Baseline block for the reranked pre-fast-answer pool. Each candidate carries
 * the evidence id the fast answer cites it by, so a source never has to be
 * retyped and never collides with a result citation number.
 */
function formatRerankedBaseline(
	results: readonly RetrievalResult[],
	evidenceIds: readonly string[],
	versionBadge: (sourcePath: string) => string = () => "",
): string {
	const lines = results.map(
		(result, index) =>
			`[${evidenceIds[index]}] ${result.source}${resultContextSuffix(result.metadata)}${versionBadge(result.source)}\n${result.content.replace(/\s+/gu, " ")}`,
	);
	return `Reranked initial candidates (ordered by relevance to the query; cite evidence by its [eN] id):\n${lines.join("\n")}`;
}

/** The result of a retrieval tool a steer cut short, worded like pi's skipped-tool results. */
function skippedBySteer(toolName: string): AgentToolResult<{ readonly method: string; readonly skipped: "steer" }> {
	return {
		content: [
			{
				type: "text",
				text: `Skipped due to the user's steering message. ${toolName} was stopped before it returned; do not count it as completed work. Apply the steering message, then retry the search if it is still needed.`,
			},
		],
		details: { method: toolName, skipped: "steer" },
	};
}

/**
 * The model's view of a TUI steer. The user typed it while the search ran, to
 * correct a search that is going wrong, so it is framed as a correction of the
 * running search rather than a new question; the final reply stays the answer
 * to the original question.
 */
function buildSteerMessage(text: string): string {
	return (
		`The user interrupted the running search with this correction:\n\n${text}\n\n` +
		`Treat it as direction for the search in progress, not as a new question: adjust which sources, queries, or claims you pursue, then continue. ` +
		`When finished, reply with the final answer to the original question, updated for this correction, and no tool call.`
	);
}

/**
 * Frames the session's steers for the model. pi records, lists, and restores a
 * steer as the text the user typed; only the context sent to the model wraps
 * it in {@link buildSteerMessage}.
 */
function frameSteers(messages: AgentMessage[], isSteer: (message: UserMessage) => boolean): AgentMessage[] {
	return messages.map((message) => {
		if (message.role !== "user" || typeof message.content === "string") return message;
		const [first, ...rest] = message.content;
		if (first?.type !== "text" || !isSteer(message)) return message;
		return { ...message, content: [{ ...first, text: buildSteerMessage(first.text) }, ...rest] };
	});
}

function countUnresolvedCitations(answer: string, ledger: EvidenceLedger, options: LookupEvidenceOptions): number {
	const prose = answer
		.replace(/(```|~~~)[\s\S]*?(?:\1|$)/gu, "")
		.replace(/`([^`\n]*)`/gu, (_span, inner: string) =>
			/^\s*(?:\[(?:e\d|file:)[^\]]*\]\s*)+$/u.test(inner) ? inner : "",
		);
	const resolves = (reference: string): boolean => ledger.lookup(reference, options).length > 0;
	let unresolved = 0;
	let rest = "";
	let cursor = 0;
	for (const marker of answerMarkers(prose, resolves)) {
		rest += prose.slice(cursor, marker.start);
		cursor = marker.end;
		if (marker.kind === "number") unresolved += 1;
		if (marker.kind === "evidence") unresolved += marker.ids.filter((id) => !resolves(id)).length;
	}
	rest += prose.slice(cursor);
	return unresolved + (rest.match(/\[file:[^\]\n]*\](?!\()/gu)?.length ?? 0);
}

function isUnreadResult(result: unknown, path: string): boolean {
	const { content, details } = (result ?? {}) as {
		content?: readonly { text?: string }[];
		details?: { skipped?: unknown };
	};
	if (details?.skipped !== undefined) return true;
	return content?.[0]?.text?.startsWith(`[Unable to parse document ${path} on demand`) === true;
}

function startsModelRequest(message: AgentMessage): boolean {
	return message.role === "user" || (message.role === "custom" && message.customType === TURN_CONTEXT_TYPE);
}

function trackModelStreaming(tracker: SearchProgressTracker): ExtensionFactory {
	return (pi) => {
		pi.on("agent_start", () => tracker.setModelStreaming(true));
		pi.on("agent_end", () => tracker.setModelStreaming(false));
	};
}

function sourceLocation(ref: AutoRAGEvidenceRef): SourceLocation {
	return {
		excerpt: (ref.content ?? "").trim().slice(0, MAX_EXCERPT_CHARS),
		...(ref.lineNumber === undefined ? {} : { lineStart: ref.lineNumber }),
		...(ref.lineEnd === undefined ? {} : { lineEnd: ref.lineEnd }),
		...(ref.pageStart === undefined ? {} : { pageStart: ref.pageStart }),
		...(ref.pageEnd === undefined ? {} : { pageEnd: ref.pageEnd }),
		...(ref.startSec === undefined ? {} : { startSec: ref.startSec }),
		...(ref.endSec === undefined ? {} : { endSec: ref.endSec }),
		...(ref.section === undefined ? {} : { section: ref.section }),
	};
}

/** One run's `<memory_context>` message and the timestamp of the user message it was first placed in front of. */
interface MemoryMessageRecord {
	readonly anchor: number;
	readonly message: AgentMessage;
}

/**
 * Puts each recorded memory message back in front of the user message it was first placed before. A record whose user
 * message is no longer in the transcript (compacted away, another branch) is skipped.
 */
function withMemoryMessages(messages: AgentMessage[], records: readonly MemoryMessageRecord[]): AgentMessage[] {
	if (records.length === 0) return messages;
	const pending = new Map(records.map((record) => [record.anchor, record.message]));
	const out: AgentMessage[] = [];
	let inserted = false;
	for (const message of messages) {
		if (message.role === "user") {
			const memory = pending.get(message.timestamp);
			if (memory !== undefined) {
				pending.delete(message.timestamp);
				out.push(memory);
				inserted = true;
			}
		}
		out.push(message);
	}
	return inserted ? out : messages;
}

/** Restates the run's steers for a verification phase that starts after them. */
function formatSteerContext(steers: readonly string[]): string {
	if (steers.length === 0) return "";
	return (
		`While the search ran, the user corrected it:\n${steers.map((steer) => `- ${steer}`).join("\n")}\n` +
		`The first answer predates these corrections; follow them over it.\n\n`
	);
}

function buildSteerContinuationPrompt(steers: readonly string[]): string {
	return `${formatSteerContext(steers)}Apply the latest correction: search or verify further if it needs that, then reply with the complete final answer to the original question and no tool call.`;
}

function windowForTrace(args: unknown): { since?: string; until?: string } | undefined {
	if (typeof args !== "object" || args === null) return undefined;
	const { since, until } = args as { since?: unknown; until?: unknown };
	let window: TimeWindow | undefined;
	try {
		window = parseTimeWindow({
			since: typeof since === "string" ? since : undefined,
			until: typeof until === "string" ? until : undefined,
		});
	} catch {
		return undefined;
	}
	if (window === undefined) return undefined;
	return {
		...(window.since === undefined ? {} : { since: new Date(window.since).toISOString() }),
		...(window.until === undefined ? {} : { until: new Date(window.until).toISOString() }),
	};
}

function buildMissingFinalAnswer(
	query: string,
	reason: string | undefined,
	trace: readonly SearchDocumentRetrievalTraceEntry[],
	modelError?: string,
): string {
	const lines = [
		`The search run for "${query}" ended without a final answer: the agent stopped before writing one, so no curated answer is available within the configured search range.`,
		...(modelError === undefined ? [] : [`The model request failed: ${modelError}`]),
		...(reason === undefined
			? modelError === undefined
				? ["The agent did not record why it stopped."]
				: []
			: [`The agent's last note before stopping: "${reason.length > 500 ? `${reason.slice(0, 500)}…` : reason}"`]),
		modelError === undefined
			? "Next steps: broaden the configured searchPaths, connect additional datasources via the datasources configuration, or retry with a narrower or different query."
			: "Next steps: fix the model provider error above (rate limit, quota, credentials, or model id) and retry the same query.",
		trace.length > 0
			? "Retrieval candidates gathered before the run ended are attached under `retrievalTrace` for inspection."
			: "No retrieval candidates were gathered before the run ended.",
	];
	return lines.join("\n\n");
}

/**
 * The provider error that ended the run, if the last assistant turn failed.
 * pi-agent-core records a failed request (HTTP 429, auth, unknown model) as an
 * assistant message with stopReason "error" and no text, so without this the
 * degraded answer only says the agent "did not record why it stopped".
 */
function lastModelRequestError(messages: readonly AgentMessage[]): string | undefined {
	for (let index = messages.length - 1; index >= 0; index--) {
		const message = messages[index];
		if (message.role !== "assistant") continue;
		if (message.stopReason !== "error") return undefined;
		return message.errorMessage?.trim() || "the provider returned an error without a message";
	}
	return undefined;
}

/**
 * The run's answer: the text of the last assistant message, when that message
 * ended its turn (`stop`) without calling a tool. A message that stopped on a
 * tool call is a progress note, one that errored, aborted, or hit the length
 * limit never finished its answer, so none of those count.
 */
function finalAnswerText(messages: readonly AgentMessage[]): string | undefined {
	for (let index = messages.length - 1; index >= 0; index--) {
		const message = messages[index];
		if (message.role !== "assistant") continue;
		if (message.stopReason !== "stop") return undefined;
		const text = message.content
			.filter((block) => block.type === "text")
			.map((block) => block.text)
			.join("")
			.trim();
		return text === "" ? undefined : text;
	}
	return undefined;
}

function lastAssistantStopReason(messages: readonly AgentMessage[]): string | undefined {
	for (let index = messages.length - 1; index >= 0; index--) {
		const message = messages[index];
		if (message.role !== "assistant") continue;
		return message.stopReason;
	}
	return undefined;
}

/** The last text the agent wrote, whatever stopped it: the reason a run ended without an answer. */
function lastAssistantText(messages: readonly AgentMessage[]): string | undefined {
	for (let index = messages.length - 1; index >= 0; index--) {
		const message = messages[index];
		if (message.role !== "assistant") continue;
		const text = message.content
			.filter((block) => block.type === "text")
			.map((block) => block.text)
			.join("")
			.trim();
		if (text !== "") return text;
	}
	return undefined;
}

/**
 * Documents the parsed mirror holds but the MinSync index cannot represent:
 * a file name with no canonical source-id form stays searchable only as a raw
 * file, so the gap is reported instead of being dropped silently.
 */
function stagingExcludedDiagnostics(excluded: readonly string[] | undefined): SearchDocumentDiagnostic[] {
	return (excluded ?? []).map((source) => ({
		code: "minsync-staging-excluded",
		severity: "warning",
		message: "Excluded from the MinSync index: this file name cannot be represented as a canonical source id.",
		source,
	}));
}

/**
 * Documents whose staged MinSync path exceeded filesystem limits (e.g. ENAMETOOLONG
 * for long filenames or deep macOS NFD paths) or was rejected as invalid. Isolated per
 * file so the rest of the corpus still stages and indexes.
 */
function stagingFailedDiagnostics(failed: readonly string[] | undefined): SearchDocumentDiagnostic[] {
	return (failed ?? []).map((source) => ({
		code: "minsync-staging-failed",
		severity: "warning",
		message:
			"Skipped from the MinSync index: file name or path is too long to stage; shorten the name or folder path.",
		source,
	}));
}

/** Files MinSync skipped on a partial sync (exit 6): searchable only from older chunks until the next sync retries them. */
function fileSkippedDiagnostics(failed: readonly MinSyncFileFailure[] | undefined): SearchDocumentDiagnostic[] {
	return (failed ?? []).map((failure) => ({
		code: "minsync-file-skipped",
		severity: "warning",
		message: `MinSync skipped this file at the ${failure.stage} stage and will retry it on the next sync: ${sanitizeDiagnosticMessage(failure.error)}`,
		source: failure.path,
	}));
}

function toSearchDiagnostic(diagnostic: ParsedMirrorDiagnostic): SearchDocumentDiagnostic {
	return {
		code: diagnostic.code,
		severity: diagnostic.severity,
		message: diagnostic.message,
		source: diagnostic.source,
		...(diagnostic.reason === undefined ? {} : { reason: diagnostic.reason }),
	};
}

function sanitizeDuplicateScanCause(raw: string, rootPath: string): string {
	let redacted = raw;
	const candidates = new Set([rootPath, resolve(rootPath)]);
	for (const candidate of candidates) {
		if (candidate.length === 0) continue;
		const escaped = candidate.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
		redacted = redacted.replace(new RegExp(`${escaped}(?:[/\\\\][^\\s'"\\)\\]]*)?`, "g"), "<path>");
	}
	return sanitizeDiagnosticMessage(redacted);
}

function sanitizeDiagnosticMessage(raw: string): string {
	// `\s+` must not overlap the leading `\n` or `.split` walks a long newline
	// run quadratically (CodeQL js/polynomial-redos): `[^\S\n]` is whitespace
	// that excludes the newline, so stack-frame indentation still matches.
	let out = raw.split(/\n[^\S\n]+at\s/)[0] ?? raw;
	out = out.replace(/(?:^|[^A-Za-z0-9])(\/(?:[^/\s]+\/)+[^/\s]+)/g, " <path>");
	out = out.replace(/[A-Za-z]:\\[^\s]+/g, "<path>");
	return out.replace(/\s{2,}/g, " ").trim();
}

function lightfindRefreshDiagnostics(lightfind: AutoRAGLightFindRefreshResult | undefined): SearchDocumentDiagnostic[] {
	if (lightfind === undefined || lightfind.ok) return [];
	if (lightfind.reason === "binary-missing") {
		return [
			{
				code: "lightfind-binary-missing",
				severity: "warning",
				message: `lightfind is not installed; file-name search uses a slow filesystem walk: ${lightfind.message ?? "unknown error"}`,
				source: "lightfind",
			},
		];
	}
	return [
		{
			code: "lightfind-index-failed",
			severity: "error",
			message: `LightFind file-name indexing failed: ${lightfind.message ?? lightfind.reason ?? "unknown error"}`,
			source: "lightfind",
		},
	];
}

/**
 * Fold the per-batch MinSync results of one refresh into the single result the
 * public shape and `getRefreshStatus` expect. Every sync indexes the whole
 * staged mirror, so the last batch's result describes the index (its status,
 * staging exclusions and skipped files); only `synced` sums across batches.
 */
function aggregateMinSyncBatches(batches: readonly MinSyncSyncResult[]): MinSyncSyncResult | undefined {
	const last = batches.at(-1);
	if (last === undefined) return undefined;
	return { ...last, synced: batches.reduce((total, batch) => total + batch.synced, 0) };
}

/**
 * Project a MinSync sync result onto refresh diagnostics. A structured MinSync
 * diagnostic wins; otherwise a failed sync is reported through its reason so a
 * degraded semantic index is never silent.
 */
function minSyncRefreshDiagnostics(minsync: MinSyncSyncResult | undefined): SearchDocumentDiagnostic[] {
	if (!minsync) return [];
	const diagnostics: SearchDocumentDiagnostic[] = [];
	if (minsync.diagnostic) diagnostics.push(toMinSyncDiagnostic(minsync.diagnostic, minsync.ok));
	else if (!minsync.ok && minsync.reason) diagnostics.push(toMinSyncReasonDiagnostic(minsync.reason));
	return diagnostics;
}

function toMinSyncDiagnostic(diag: MinSyncDiagnostic, ok: boolean): SearchDocumentDiagnostic {
	const code: SearchDocumentDiagnosticCode =
		diag.code === "embedder-unavailable"
			? "embedder-unavailable"
			: diag.code === "embedding-identity-mismatch"
				? "embedding-identity-mismatch"
				: diag.code === "minsync-lock-held"
					? "minsync-lock-held"
					: "minsync-sync-failed";
	return {
		code,
		severity: ok ? "info" : "error",
		message: sanitizeDiagnosticMessage(diag.message),
		source: "minsync",
	};
}

function toMinSyncReasonDiagnostic(reason: string): SearchDocumentDiagnostic {
	return {
		code: "minsync-sync-failed",
		severity: "error",
		message: `MinSync sync failed: ${sanitizeDiagnosticMessage(reason)}`,
		source: "minsync",
	};
}

/**
 * Canonicalize a user exclusion the same way collectFiles builds sourcePath:
 * realpath the parent chain (like pinSearchRoot does for roots) but keep the
 * final component literal, so excluding a symlinked file still matches.
 * Missing paths keep their resolved form — exclusion of a not-yet-existing
 * path is legitimate.
 */
function pinExcludedPath(path: string): string {
	if (isGlobExclusion(path)) return path;
	const resolvedPath = resolve(path);
	try {
		return join(realpathSync(dirname(resolvedPath)), basename(resolvedPath));
	} catch {
		return resolvedPath;
	}
}

function pinSearchRoot(searchPath: string): string {
	const resolvedPath = resolve(searchPath);
	let canonicalPath: string;
	try {
		canonicalPath = realpathSync(resolvedPath);
	} catch (error) {
		if (hasFileSystemErrorCode(error, "ENOENT")) {
			throw new Error(`AutoRAG search root does not exist: ${resolvedPath}`, { cause: error });
		}
		if (hasFileSystemErrorCode(error, "ENOTDIR")) {
			throw new Error(`AutoRAG search root is not a directory: ${resolvedPath}`, { cause: error });
		}
		throw new Error(`AutoRAG search root could not be resolved: ${resolvedPath}`, { cause: error });
	}
	let isDirectory: boolean;
	try {
		isDirectory = statSync(canonicalPath).isDirectory();
	} catch (error) {
		if (hasFileSystemErrorCode(error, "ENOENT")) {
			throw new Error(`AutoRAG search root does not exist: ${resolvedPath}`, { cause: error });
		}
		throw new Error(`AutoRAG search root could not be inspected: ${resolvedPath}`, { cause: error });
	}
	if (!isDirectory) {
		throw new Error(`AutoRAG search root is not a directory: ${resolvedPath}`);
	}
	return canonicalPath;
}

function hasFileSystemErrorCode(error: unknown, code: string): boolean {
	return error instanceof Error && "code" in error && error.code === code;
}
