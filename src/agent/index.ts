export type { AutoRAGAgentOptions, AutoRefreshOptions } from "./agent.ts";
export { AutoRAGAgent } from "./agent.ts";
export {
	CONVERT_FILES_TOOL_NAME,
	type ConvertFilesDetails,
	createConvertFilesTool,
	createListFileConversionsTool,
	type FileConversionProvider,
	LIST_FILE_CONVERSIONS_TOOL_NAME,
} from "./convert-tool.ts";
export {
	buildDatasourceSkillsPrompt,
	createLoadDatasourceSkillTool,
	type DatasourceSkillProvider,
	datasourceSkillLocation,
	formatDatasourceSkillInvocation,
	LOAD_DATASOURCE_SKILL_TOOL_NAME,
	type LoadDatasourceSkillDetails,
	toDatasourceAgentSkill,
} from "./datasource-skill.ts";
export {
	BIVIA_API_KEY_ENV_VARS,
	BIVIA_BASE_URL,
	BIVIA_DEFAULT_MODEL,
	BIVIA_PROVIDER_ID,
	biviaProvider,
	DECISION_PROVIDER_DEFAULT_MODELS,
	type DecisionModelRuntime,
	getBiviaEnvApiKey,
	PiDecisionBackend,
	type PiDecisionBackendOptions,
	registerDecisionProviders,
} from "./decision-backends.ts";
export {
	DECISION_MODEL_UNAVAILABLE_CODE,
	type DecisionModelFailure,
	type DecisionModelFailureReason,
	DecisionModelUnavailableError,
} from "./decision-model-check.ts";
export {
	createScanDuplicateDocumentsTool,
	SCAN_DUPLICATE_DOCUMENTS_TOOL_NAME,
	type ScanDuplicateDocumentsDetails,
	type ScanDuplicateDocumentsProvider,
} from "./dupey-tool.ts";
export {
	cleanExcerptSnippet,
	createWorkspaceMirrorSourceResolver,
	type EvidenceBoardActionKind,
	type EvidenceBoardActiveAction,
	type EvidenceBoardCandidate,
	type EvidenceBoardSnapshot,
	type EvidenceBoardStage,
	EvidenceBoardTracker,
	type EvidenceBoardTrackerOptions,
	type EvidenceCandidateActivity,
	type EvidenceSourceKind,
	type EvidenceVersionRelation,
	type LightFindBoardHit,
	normalizeEvidenceCandidateId,
	type ReadingFocusUpdate,
	type WorkspaceMirrorResolverOptions,
} from "./evidence-board.ts";
export {
	createGenerateImageTool,
	GENERATE_IMAGE_TOOL_NAME,
	type GenerateImageDetails,
	type GenerateImageOptions,
	type GenerateImageToolOptions,
	generateImage,
	IMAGE_GENERATION_BACKGROUNDS,
	IMAGE_GENERATION_FORMATS,
	IMAGE_GENERATION_QUALITIES,
	type ImageGenerationBackend,
	type ImageGenerationBackground,
	type ImageGenerationConfig,
	type ImageGenerationFormat,
	type ImageGenerationProgressEvent,
	type ImageGenerationQuality,
	type ImageGenerationResult,
	type ResolveImageBackendInput,
	resolveImageGenerationBackend,
} from "./image-generation-tool.ts";
export {
	applyIndexingScopePatch,
	createManageIndexingTool,
	type IndexingPathCheck,
	type IndexingPathOptions,
	type IndexingPathState,
	type IndexingScope,
	type IndexingScopePatch,
	type IndexingScopeUpdateResult,
	type IndexingToolHost,
	inspectIndexingPaths,
	MANAGE_INDEXING_TOOL_NAME,
	type ManageIndexingDetails,
} from "./indexing-tool.ts";
export {
	createJevExtension,
	JEV_TOOL_NAME,
	type JevToolOptions,
} from "./jev-extension.ts";
export type { ModelRetryOptions } from "./model-retry.ts";
export {
	createReadPastChatTool,
	createSearchPastChatsTool,
	READ_PAST_CHAT_TOOL_NAME,
	type ReadPastChatDetails,
	SEARCH_PAST_CHATS_TOOL_NAME,
	type SearchPastChatsDetails,
} from "./past-chats-tool.ts";
export {
	buildOfficePersonaPrompt,
	DEFAULT_OFFICE_PERSONA_ID,
	getOfficePersona,
	listOfficePersonas,
	OFFICE_PERSONA_IDS,
	type OfficePersonaDefinition,
	type OfficePersonaId,
} from "./persona.ts";
export type {
	AutoRAGEmittedResult,
	AutoRAGMappingEntry,
	AutoRAGResultsDetails,
} from "./results.ts";
export { reportSchema } from "./results.ts";
export {
	availableRouteModes,
	BASE_ROUTE_MODES,
	createRouteModeControls,
	cycleRouteMode,
	DEFAULT_ROUTE_MODE,
	describeRouteMode,
	parseRouteMode,
	ROUTE_MODE_CYCLE_KEY,
	ROUTE_MODE_STATUS_KEY,
	ROUTE_MODES,
	type RouteMode,
	RouteModeController,
	type RouteModeControlsOptions,
	routeModeStatusLabel,
	routeOverrideForMode,
} from "./route-mode.ts";
export {
	createInspectRuntimeStateTool,
	INSPECT_RUNTIME_STATE_TOOL_NAME,
	type InspectRuntimeStateDetails,
	type RuntimeDatasourceInfo,
	type RuntimeStateSection,
	type RuntimeStateSnapshot,
} from "./runtime-status-tool.ts";
export {
	buildHostIdentityLead,
	buildRuntimeSurfaceSection,
	type HostContext,
	type RuntimeSurface,
	resolveHostAppName,
} from "./runtime-surface.ts";
export {
	createSearchAllDocumentsTool,
	SEARCH_ALL_DOCUMENTS_TOOL_NAME,
	type SearchAllDocumentsDetails,
	type SearchAllDocumentsProvider,
	type SearchAllDocumentsResult,
} from "./search-all-tool.ts";
export type {
	SearchDocumentDiagnostic,
	SearchDocumentDiagnosticCode,
	SearchDocumentDiagnosticSeverity,
	SearchDocumentEvidence,
	SearchDocumentResult,
	SearchDocumentsResponse,
	SearchDocumentsStreamEvent,
	SearchDocumentWarning,
} from "./search-documents.ts";
export {
	createSearchMinSyncDocumentsTool,
	SEARCH_MINSYNC_DOCUMENTS_TOOL_NAME,
	type SearchMinSyncDocumentsDetails,
} from "./search-minsync-tool.ts";
export {
	createSingleDatasourceSearchTools,
	formatDatasourceResults,
	SEARCH_SINGLE_DATASOURCE_TOOL_PREFIX,
	type SearchSingleDatasourceDetails,
	type SingleDatasourceSearchProvider,
	type SingleDatasourceToolSpec,
	singleDatasourceToolName,
} from "./search-single-datasource-tool.ts";
export { SLLM_BACKEND, SLLM_DECISION_TOOL_NAME, SllmDecisionBackend, type SllmDecisionModel } from "./sllm-decision.ts";
export { buildSystemPrompt, type SystemPromptConfig } from "./system-prompt.ts";
export {
	createInspectDocumentVersionsTool,
	INSPECT_DOCUMENT_VERSIONS_TOOL_NAME,
	type InspectDocumentVersionsDetails,
	type InspectDocumentVersionsProvider,
} from "./version-history-tool.ts";
export {
	applyWombatConfigPatch,
	applyWombatConnectionToDatasources,
	createManageWombatTool,
	MANAGE_WOMBAT_TOOL_NAME,
	type ManageWombatDetails,
	readWombatConnectionsFromDatasources,
	type WombatConfigPatch,
	type WombatConfigUpdateResult,
	type WombatConnectionSnapshot,
	type WombatToolHost,
} from "./wombat-tool.ts";
