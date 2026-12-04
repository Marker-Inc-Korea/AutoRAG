/**
 * RetrievalEngine — standalone typed seam for model-free retrieval.
 *
 * Wraps the existing retrieval pipeline (registry, parallel retriever,
 * datasource scope filter, and merger) into a single public entry point.
 * Exposes a deterministic, self-contained retrieval API with diagnostics.
 *
 * Every configured/connected datasource is searchable without permission
 * setup. The ordinary query `scope` narrows scope-capable datasource results
 * after retrieval; local (non-datasource) methods and datasources without
 * source-scope support pass through untouched.
 */

import { filterDatasourceScope } from "../datasource/scope.ts";
import { ParallelRetriever, ResultMerger } from "./merger.ts";
import type { RecordCut } from "./record-cut.ts";
import { RetrievalMethodRegistry } from "./registry.ts";
import { DEFAULT_RERANK_TOP_N, type Reranker, rerankCandidatesWithFallback } from "./rerank.ts";
import { derivedDatasourceIds, type RetrievalSelection, resolveSelectedMethods } from "./selection.ts";
import type {
	RetrievalDiagnostic,
	RetrievalMethod,
	RetrievalOptions,
	RetrievalResult,
	RetrievalUnsearchedSurface,
	RetrievalWindowReport,
} from "./types.ts";

/**
 * Safety ceiling on merged evidence, not a relevance filter. The merger keeps
 * every distinct chunk, so a run's real size is whatever the registered methods
 * returned; this only guards against an unbounded registry.
 */
const DEFAULT_MERGED_EVIDENCE_CEILING = 500;

/**
 * Default wide candidate depth per retrieval surface before reranking, matching
 * `AutoRAGAgent`'s prefetch candidate pool (`DEFAULT_PREFETCH_LIMITS.reranked.minSyncTopK`).
 */
export const DEFAULT_RERANK_CANDIDATE_TOP_K = 100;

/** Options for constructing a standalone {@link RetrievalEngine}. */
export interface RetrievalEngineOptions {
	/**
	 * Optional shared method registry (e.g. `AutoRAGAgent`'s own registry) so methods
	 * registered after engine construction are immediately visible without copying.
	 */
	readonly registry?: RetrievalMethodRegistry;
	/**
	 * Default `topK` when the caller omits it. This is a safety ceiling on
	 * merged evidence, not a relevance cut: the merger returns every distinct
	 * chunk, so the effective size is whatever the registered methods returned.
	 * @default 500
	 */
	readonly defaultTopK?: number;
	/** Default deduplication flag. @default true */
	readonly defaultDedup?: boolean;
	/**
	 * Configured datasource ids from the skill catalog, including datasources
	 * that expose no retrieval methods. {@link retrieveSelected} uses this to
	 * tell an unknown datasource id from a known one. When omitted, the engine
	 * derives ids from its registered methods; method-less datasources are then
	 * treated as unknown.
	 */
	readonly datasourceIds?: () => readonly string[];
	/**
	 * Optional post-merge reranker. When set, every retrieval path (`retrieve` and
	 * `retrieveSelected`) gathers a wide multi-channel candidate pool and reorders
	 * it through {@link rerankCandidatesWithFallback} (preserving prose-less direct
	 * multimodal image/audio/video hits). A reranker failure is reported as a
	 * `rerank-failed` diagnostic and the unranked order is kept cut to `topK`.
	 */
	readonly reranker?: Reranker;
	/**
	 * Number of merged text results kept after reranking when the caller omits `topK`.
	 * Only applies when {@link reranker} is set. @default DEFAULT_RERANK_TOP_N
	 */
	readonly rerankTopN?: number;
	/**
	 * Wide per-method candidate depth requested before reranking so the reranker can
	 * promote relevant hits beyond the caller's final `topK`.
	 * @default DEFAULT_RERANK_CANDIDATE_TOP_K
	 */
	readonly rerankCandidateTopK?: number;
	/**
	 * Cut the merged pool to `topK` spread across documents instead of by chunk, so one long document cannot
	 * take every slot (see {@link RecordCut}). Unset keeps the plain top-`topK` cut.
	 */
	readonly recordCut?: RecordCut;
}

/**
 * Single unified retrieval & reranking pipeline shared across CLI/TUI (`AutoRAGAgent`),
 * `AutoRAGLite`, MCP (`autorag.search`), and Spotlight (`find`).
 *
 * Every retrieval entry point (`retrieve` and `retrieveSelected`) executes the same
 * pipeline:
 * ```
 * methods = all registered (or narrowed by selection)
 * [when reranker active & options.rerank !== false]
 *   byMethod = retriever.retrieveWithDiagnostics(methods, query, { topK: widePool, forRerank: true })
 *   filtered = filterDatasourceScope(byMethod, methods, options.scope)
 *   merged   = merger.merge(filtered, { topK: fullPool, dedup })
 *   results  = rerankCandidatesWithFallback(reranker, query, merged, diagnostics, { topN: finalTopK })
 * [without reranker or options.rerank === false]
 *   byMethod = retriever.retrieveWithDiagnostics(methods, query, options)
 *   filtered = filterDatasourceScope(byMethod, methods, options.scope)
 *   results  = merger.merge(filtered, { topK, dedup, recordCut })
 * ```
 *
 * The engine does NOT handle refresh lifecycle, MinSync sync, Jikji, or
 * agent-level concerns. It is purely the single shared retrieval composition core.
 */
export class RetrievalEngine {
	private readonly registry: RetrievalMethodRegistry;
	private readonly retriever: ParallelRetriever;
	private readonly merger: ResultMerger;
	private readonly defaultTopK: number;
	private readonly defaultDedup: boolean;
	private readonly datasourceIdsProvider: (() => readonly string[]) | undefined;
	private readonly reranker: Reranker | undefined;
	private readonly rerankTopN: number;
	private readonly rerankCandidateTopK: number;
	private readonly recordCut: RecordCut | undefined;

	constructor(options: RetrievalEngineOptions = {}) {
		this.registry = options.registry ?? new RetrievalMethodRegistry();
		this.retriever = new ParallelRetriever();
		this.merger = new ResultMerger();
		this.defaultTopK = options.defaultTopK ?? DEFAULT_MERGED_EVIDENCE_CEILING;
		this.defaultDedup = options.defaultDedup ?? true;
		this.datasourceIdsProvider = options.datasourceIds;
		this.reranker = options.reranker;
		this.rerankTopN = options.rerankTopN ?? DEFAULT_RERANK_TOP_N;
		this.rerankCandidateTopK = options.rerankCandidateTopK ?? DEFAULT_RERANK_CANDIDATE_TOP_K;
		this.recordCut = options.recordCut;
	}

	/** The underlying method registry. Intentionally public for tooling. */
	getMethodRegistry(): RetrievalMethodRegistry {
		return this.registry;
	}

	/**
	 * Register a retrieval method. Overrides the registered-once check from
	 * {@link RetrievalMethodRegistry} per caller requirement.
	 *
	 * @throws {Error} if a method with the same name is already registered.
	 */
	register(method: RetrievalMethod): void {
		this.registry.register(method);
	}

	/**
	 * Register multiple methods in one call. Stop-on-first-error semantics:
	 * registration fails atomically if any method conflicts with an already-
	 * registered name; earlier methods in the batch are not retained.
	 *
	 * @throws {Error} if any method name duplicates an existing or in-batch registration.
	 */
	registerMany(methods: readonly RetrievalMethod[]): void {
		// Check all conflicts before mutating.
		const names = new Set<string>();
		for (const method of methods) {
			const name = method.describe().name;
			if (this.registry.get(name) !== undefined || names.has(name)) {
				throw new Error(`Retrieval method "${name}" is already registered`);
			}
			names.add(name);
		}
		for (const method of methods) {
			this.registry.register(method);
		}
	}

	/**
	 * Run the unified retrieval pipeline — parallel retrieve, datasource filter,
	 * merge, and (when configured) multimodal-preserving reranking.
	 */
	async retrieve(
		query: string,
		options: RetrievalOptions = {},
	): Promise<{
		results: RetrievalResult[];
		diagnostics: RetrievalDiagnostic[];
		unsearched: RetrievalUnsearchedSurface[];
		window?: RetrievalWindowReport;
	}> {
		return this.runPipeline(this.registry.list(), query, options);
	}

	/**
	 * Run retrieval and return results keyed per method (unmerged) with
	 * diagnostics. Unlike {@link retrieve}, this does NOT merge or sort —
	 * callers get the raw per-method view after datasource filtering.
	 */
	async retrieveByMethod(
		query: string,
		options: RetrievalOptions = {},
	): Promise<{
		byMethod: Map<string, RetrievalResult[]>;
		diagnostics: RetrievalDiagnostic[];
		unsearched: RetrievalUnsearchedSurface[];
		window?: RetrievalWindowReport;
	}> {
		const methods = this.registry.list();
		const {
			results: byMethod,
			diagnostics,
			unsearched,
			window,
		} = await this.retriever.retrieveWithDiagnostics(methods, query, options);
		const filtered = filterDatasourceScope(byMethod, methods, options.scope);
		return { byMethod: filtered, diagnostics, unsearched, ...(window === undefined ? {} : { window }) };
	}

	/**
	 * Run the unified retrieval pipeline on a selected subset of the registered
	 * methods. Selection happens BEFORE any backend is invoked so unselected
	 * datasources never spawn; the remaining stages (wide candidate pooling,
	 * scope filtering, merging, and multimodal-preserving reranking) are identical
	 * to {@link retrieve}.
	 */
	async retrieveSelected(
		query: string,
		selection: RetrievalSelection = {},
		options: RetrievalOptions = {},
	): Promise<{
		results: RetrievalResult[];
		diagnostics: RetrievalDiagnostic[];
		unsearched: RetrievalUnsearchedSurface[];
		window?: RetrievalWindowReport;
	}> {
		const datasourceIds = this.datasourceIdsProvider?.() ?? derivedDatasourceIds(this.registry.list());
		const methods = resolveSelectedMethods(this.registry.list(), selection, datasourceIds);
		return this.runPipeline(methods, query, options);
	}

	/** Single shared retrieval & reranking pipeline backing `retrieve` and `retrieveSelected`. */
	private async runPipeline(
		methods: RetrievalMethod[],
		query: string,
		options: RetrievalOptions,
	): Promise<{
		results: RetrievalResult[];
		diagnostics: RetrievalDiagnostic[];
		unsearched: RetrievalUnsearchedSurface[];
		window?: RetrievalWindowReport;
	}> {
		const useReranker = this.reranker !== undefined && options.rerank !== false;
		const finalTopK = useReranker ? (options.topK ?? this.rerankTopN) : (options.topK ?? this.defaultTopK);
		const methodOptions: RetrievalOptions = useReranker
			? {
					...options,
					topK: Math.max(finalTopK, this.rerankCandidateTopK),
					forRerank: true,
				}
			: options;
		const {
			results: byMethod,
			diagnostics,
			unsearched,
			window,
		} = await this.retriever.retrieveWithDiagnostics(methods, query, methodOptions);
		const filtered = filterDatasourceScope(byMethod, methods, options.scope);
		if (!useReranker) {
			const results = this.merger.merge(filtered, {
				topK: finalTopK,
				dedup: this.defaultDedup,
				...(this.recordCut === undefined ? {} : { recordCut: this.recordCut }),
			});
			return { results, diagnostics, unsearched, ...(window === undefined ? {} : { window }) };
		}
		// Keep the full candidate pool across methods before reranking so the reranker can promote
		// relevant hits beyond `finalTopK` and keep direct multimodal media/image hits untouched.
		let poolSize = 0;
		for (const methodResults of filtered.values()) poolSize += methodResults.length;
		const mergedPool = this.merger.merge(filtered, {
			topK: Math.max(poolSize, finalTopK),
			dedup: this.defaultDedup,
		});
		const fallbackCut = (pool: readonly RetrievalResult[]): RetrievalResult[] =>
			this.recordCut === undefined
				? pool.slice(0, finalTopK)
				: this.recordCut.cut(pool, finalTopK, (result) => result.source);
		const results = await rerankCandidatesWithFallback(this.reranker, query, mergedPool, diagnostics, {
			topN: finalTopK,
			...(options.signal === undefined ? {} : { signal: options.signal }),
			fallbackCut,
		});
		return { results, diagnostics, unsearched, ...(window === undefined ? {} : { window }) };
	}
}
