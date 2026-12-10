import { filterDatasourceScope } from "../datasource/scope.ts";
import { ParallelRetriever, ResultMerger } from "./merger.ts";
import type { RecordCut } from "./record-cut.ts";
import { RetrievalMethodRegistry } from "./registry.ts";
import { DEFAULT_RERANK_TOP_N, type Reranker, rerankCandidatesWithFallback } from "./rerank.ts";
import { derivedDatasourceIds, type RetrievalSelection, resolveSelectedMethods } from "./selection.ts";
import { describeRetrievalError } from "./skip.ts";
import type {
	RetrievalDiagnostic,
	RetrievalMethod,
	RetrievalOptions,
	RetrievalResult,
	RetrievalUnsearchedSurface,
	RetrievalWindowReport,
} from "./types.ts";

const DEFAULT_MERGED_EVIDENCE_CEILING = 500;

export const DEFAULT_RERANK_CANDIDATE_TOP_K = 100;

export interface RetrievalEngineOptions {
	readonly registry?: RetrievalMethodRegistry;
	readonly defaultTopK?: number;
	readonly defaultDedup?: boolean;
	readonly datasourceIds?: () => readonly string[];
	readonly reranker?: Reranker;
	readonly rerankTopN?: number;
	readonly rerankCandidateTopK?: number;
	readonly recordCut?: RecordCut;
	readonly annotate?: (results: readonly RetrievalResult[]) => RetrievalResult[];
}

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
	private readonly annotate: RetrievalEngineOptions["annotate"];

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
		this.annotate = options.annotate;
	}

	getMethodRegistry(): RetrievalMethodRegistry {
		return this.registry;
	}

	register(method: RetrievalMethod): void {
		this.registry.register(method);
	}

	registerMany(methods: readonly RetrievalMethod[]): void {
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
			return {
				results: this.annotated(results, diagnostics),
				diagnostics,
				unsearched,
				...(window === undefined ? {} : { window }),
			};
		}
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
		return {
			results: this.annotated(results, diagnostics),
			diagnostics,
			unsearched,
			...(window === undefined ? {} : { window }),
		};
	}

	private annotated(results: RetrievalResult[], diagnostics: RetrievalDiagnostic[]): RetrievalResult[] {
		if (this.annotate === undefined) return results;
		try {
			return this.annotate(results);
		} catch (error) {
			diagnostics.push({
				code: "retrieval-method-failed",
				severity: "warning",
				message: `Slipbox lines could not be attached; the results are unaffected. ${describeRetrievalError(error)}`,
				source: "slipbox",
			});
			return results;
		}
	}
}
