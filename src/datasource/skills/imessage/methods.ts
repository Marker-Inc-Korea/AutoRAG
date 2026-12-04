import { FallbackRetrievalMethod } from "../../../retrieval/fallback.ts";
import { windowFromOptions } from "../../../retrieval/time-window.ts";
import type {
	RetrievalMethod,
	RetrievalMethodDescriptor,
	RetrievalOptions,
	RetrievalResult,
} from "../../../retrieval/types.ts";
import { datasourceSourcePath, matchesDatasourceScope } from "../../scope.ts";
import type { IMessageIndexStore } from "./index-store.ts";
import type { IMessageSearchHit } from "./types.ts";

export type IMessageRetrievalMode = "bm25" | "hybrid";

export interface IMessageMethodOptions {
	readonly store: IMessageIndexStore;
	readonly mode: IMessageRetrievalMode;
	readonly datasourceId: string;
	readonly skillType: string;
	readonly instanceId: string;
	readonly tags: readonly string[];
}

const DEFAULT_TOP_K = 20;

export function imessageMethodName(datasourceId: string, mode: IMessageRetrievalMode): string {
	return `${datasourceId}-${mode}`;
}

const MODE_META: Record<
	IMessageRetrievalMode,
	{ readonly type: RetrievalMethodDescriptor["type"]; readonly text: string; readonly capabilities: readonly string[] }
> = {
	bm25: { type: "bm25", text: "BM25-ranked FTS5 retrieval", capabilities: ["lexical", "fts5", "bm25"] },
	hybrid: {
		type: "hybrid",
		text: "Hybrid BM25 + semantic retrieval (reciprocal rank fusion)",
		capabilities: ["lexical", "semantic", "hybrid"],
	},
};

export class IMessageRetrievalMethod implements RetrievalMethod {
	private readonly options: IMessageMethodOptions;

	constructor(options: IMessageMethodOptions) {
		this.options = options;
	}

	describe(): RetrievalMethodDescriptor {
		const { datasourceId, skillType, mode, tags } = this.options;
		const meta = MODE_META[mode];
		return {
			name: imessageMethodName(datasourceId, mode),
			type: meta.type,
			description: `${meta.text} over ${skillType} messages indexed locally from macOS Messages`,
			status: "active",
			capabilities: [...meta.capabilities, "scoped", "path-opaque-sources"],
			datasourceId,
			tags,
		};
	}

	async retrieve(query: string, options: RetrievalOptions): Promise<RetrievalResult[]> {
		const trimmed = query.trim();
		if (trimmed.length === 0) return [];
		const topK = options.topK ?? DEFAULT_TOP_K;
		if (topK <= 0) return [];
		options.signal?.throwIfAborted();

		const window = windowFromOptions(options);
		const services = options.filters?.services;
		const queryOptions = {
			...(window === undefined ? {} : { window }),
			...(services !== undefined && services.length > 0 ? { services } : {}),
		};
		const hits =
			this.options.mode === "bm25"
				? this.options.store.searchLexical(trimmed, topK, queryOptions)
				: await this.options.store.searchHybrid(trimmed, topK, queryOptions);

		const results: RetrievalResult[] = [];
		for (const hit of hits) {
			const mapped = this.toResult(hit, options);
			if (mapped !== undefined) results.push(mapped);
		}
		return results;
	}

	private toResult(hit: IMessageSearchHit, options: RetrievalOptions): RetrievalResult | undefined {
		const { datasourceId, instanceId, mode } = this.options;
		const source = datasourceSourcePath(datasourceId, instanceId, hit.chunkId);
		if (!matchesDatasourceScope(source, options.scope)) return undefined;
		const chatLabel = hit.metadata.chatName ?? hit.metadata.chatId ?? "unknown";
		return {
			id: `${datasourceId}:${instanceId}:${hit.chunkId}`,
			content: hit.content,
			source,
			score: hit.score,
			metadata: {
				...hit.metadata,
				method: imessageMethodName(datasourceId, mode),
				datasourceId,
				instanceId,
				backend: "sqlite",
				...(hit.title !== undefined ? { title: hit.title } : {}),
				hierarchy: `chats/${chatLabel}`,
				...(hit.publishedAt !== undefined ? { publishedAt: hit.publishedAt } : {}),
			},
		};
	}
}

/** Single method per connection: hybrid-first with automatic BM25 fallback when semantic is enabled, else BM25. */
export function imessageFirstMethod(options: Omit<IMessageMethodOptions, "mode">): RetrievalMethod {
	const bm25 = new IMessageRetrievalMethod({ ...options, mode: "bm25" });
	if (!options.store.semanticEnabled) return bm25;
	return new FallbackRetrievalMethod(new IMessageRetrievalMethod({ ...options, mode: "hybrid" }), [bm25]);
}
