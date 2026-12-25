export { bm25Scores, tokenize } from "./bm25.ts";
export { DEFAULT_RERANK_CANDIDATE_TOP_K, RetrievalEngine, type RetrievalEngineOptions } from "./engine.ts";
export { FallbackRetrievalMethod } from "./fallback.ts";
export type { MergeOptions } from "./merger.ts";
export { ParallelRetriever, ResultMerger } from "./merger.ts";
export { RetrievalMethodRegistry } from "./registry.ts";
export {
	type CreateRerankerOptions,
	createReranker,
	DECISION_RERANK_MAX_BATCH_SIZE,
	DECISION_RERANK_MAX_PASSAGE_CHARS,
	DECISION_RERANK_MIN_PASSAGE_CHARS,
	DECISION_RERANK_PROVIDER,
	DECISION_RERANK_TOKEN_BUDGET,
	DEFAULT_DAZZI_RERANK_MODEL,
	DEFAULT_RERANK_API_KEY_ENV,
	DEFAULT_RERANK_MODEL,
	DEFAULT_RERANK_PROVIDER,
	DEFAULT_RERANK_TOP_N,
	DecisionReranker,
	type DecisionRerankerOptions,
	type DecisionRerankJudge,
	defaultRerankApiKeyEnv,
	defaultRerankModel,
	OpenRouterReranker,
	type OpenRouterRerankerOptions,
	type Reranker,
	type RerankerDescriptor,
	type RerankFallbackOptions,
	type RerankOptions,
	rerankCandidates,
	rerankCandidatesWithFallback,
	SUPPORTED_RERANK_PROVIDERS,
} from "./rerank.ts";
export {
	matchesVirtualPathScope,
	normalizeVirtualPath,
	normalizeVirtualPathScope,
	virtualPathScopeToRegExp,
} from "./scope.ts";
export {
	type DatasourceCatalogEntry,
	derivedDatasourceIds,
	type RetrievalSelection,
	RetrievalSelectionError,
	type RetrievalSelectionErrorCode,
	resolveSelectedMethods,
} from "./selection.ts";
export {
	describeRetrievalError,
	groupUnsearchedSurfaces,
	MINSYNC_SURFACE,
	type RetrievalSkip,
	retrievalSurfaceFor,
} from "./skip.ts";
export type {
	RetrievalDiagnostic,
	RetrievalDiagnosticCode,
	RetrievalMethod,
	RetrievalMethodDescriptor,
	RetrievalMissingSource,
	RetrievalOptions,
	RetrievalResult,
	RetrievalSourceMissingEvent,
	RetrievalUnsearchedSurface,
	RetrievalWithDiagnostics,
} from "./types.ts";
