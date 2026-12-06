import { publishedAtFrom } from "../../../retrieval/time-window.ts";
import type {
	RetrievalMethod,
	RetrievalMethodDescriptor,
	RetrievalOptions,
	RetrievalResult,
} from "../../../retrieval/types.ts";
import { datasourceCliError } from "../../errors.ts";
import { lazykatokSourcePath } from "./paths.ts";
import type { LazykatokHit, LazykatokSearchMode, LazykatokSearchOptions, LazykatokSearchResult } from "./types.ts";

export interface LazykatokSearchClient {
	search(mode: LazykatokSearchMode, query: string, options?: LazykatokSearchOptions): Promise<LazykatokSearchResult>;
}

export interface LazykatokMethodOptions {
	readonly client: LazykatokSearchClient;
	readonly instanceId: string;
	readonly tags?: readonly string[];
}

const KAKAO_DATASOURCE_ID = "kakao";
const DEFAULT_KAKAO_TAGS = ["kakaotalk", "personal", "pii"] as const;
const DEFAULT_TOP_K = 20;

export class LazykatokBm25Method implements RetrievalMethod {
	private readonly client: LazykatokSearchClient;
	private readonly instanceId: string;
	private readonly tags: readonly string[];

	constructor(options: LazykatokMethodOptions) {
		this.client = options.client;
		this.instanceId = options.instanceId;
		this.tags = options.tags ?? DEFAULT_KAKAO_TAGS;
	}

	describe(): RetrievalMethodDescriptor {
		return {
			name: "kakao-bm25",
			type: "bm25",
			description: "BM25 lexical retrieval over KakaoTalk chat chunks via the external lazykatok CLI",
			status: "active",
			capabilities: ["lexical", "keyword-mode", "external-cli", "path-opaque-sources"],
			datasourceId: KAKAO_DATASOURCE_ID,
			tags: this.tags,
		};
	}

	retrieve(query: string, options: RetrievalOptions): Promise<RetrievalResult[]> {
		return retrieveLazykatok(this.client, "keyword", "kakao-bm25", this.instanceId, query, options);
	}
}

export class LazykatokHybridMethod implements RetrievalMethod {
	private readonly client: LazykatokSearchClient;
	private readonly instanceId: string;
	private readonly tags: readonly string[];

	constructor(options: LazykatokMethodOptions) {
		this.client = options.client;
		this.instanceId = options.instanceId;
		this.tags = options.tags ?? DEFAULT_KAKAO_TAGS;
	}

	describe(): RetrievalMethodDescriptor {
		return {
			name: "kakao-hybrid",
			type: "hybrid",
			description: "Hybrid BM25 + semantic retrieval over KakaoTalk chat chunks via the external lazykatok CLI",
			status: "active",
			capabilities: ["lexical", "semantic", "hybrid", "external-cli", "path-opaque-sources"],
			datasourceId: KAKAO_DATASOURCE_ID,
			tags: this.tags,
		};
	}

	retrieve(query: string, options: RetrievalOptions): Promise<RetrievalResult[]> {
		return retrieveLazykatok(this.client, "hybrid", "kakao-hybrid", this.instanceId, query, options);
	}
}

async function retrieveLazykatok(
	client: LazykatokSearchClient,
	mode: LazykatokSearchMode,
	methodName: string,
	instanceId: string,
	query: string,
	options: RetrievalOptions,
): Promise<RetrievalResult[]> {
	const trimmed = query.trim();
	if (trimmed.length === 0) return [];
	const topK = options.topK ?? DEFAULT_TOP_K;
	const searchOptions: LazykatokSearchOptions = { topK, signal: options.signal };

	const result: LazykatokSearchResult = await client.search(mode, trimmed, searchOptions);
	if (!result.ok) throw datasourceCliError(KAKAO_DATASOURCE_ID, `search --mode ${mode}`, result);

	const mapped: RetrievalResult[] = [];
	for (const hit of result.hits) {
		const source = lazykatokSource(instanceId, hit);
		mapped.push(toRetrievalResult(hit, source, methodName, instanceId, mode));
		if (mapped.length >= topK) break;
	}
	return mapped;
}

function lazykatokSource(instanceId: string, hit: LazykatokHit): string {
	return lazykatokSourcePath(instanceId, hit.chunkId);
}

function toRetrievalResult(
	hit: LazykatokHit,
	source: string,
	methodName: string,
	instanceId: string,
	mode: LazykatokSearchMode,
): RetrievalResult {
	return {
		id: `kakao:${instanceId}:${hit.chunkId}`,
		content: hit.content,
		source,
		score: hit.score,
		metadata: {
			...(hit.metadata ?? {}),
			method: methodName,
			datasourceId: KAKAO_DATASOURCE_ID,
			instanceId,
			mode,
			chunkId: hit.chunkId,
			...publishedAtFrom(hit.metadata?.startedAt),
		},
	};
}
