import { stripNativeEmbedderPrefix } from "../minsync/embedder-config.ts";
import type { MinSyncEmbedderConfig } from "../minsync/types.ts";

const QWEN3_MODEL_NAME = "qwen/qwen3-embedding-0.6b";

export const QWEN3_QUERY_PREFIX =
	"Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:";

export const EMBEDDINGGEMMA2_QUERY_PREFIX = "task: search result | query: ";
export const EMBEDDINGGEMMA2_PASSAGE_PREFIX = "title: none | text: ";

export interface EmbeddingPrefixes {
	readonly query: string;
	readonly passage: string;
}

function isLocalQwen3(embedder: MinSyncEmbedderConfig | undefined): boolean {
	if (embedder?.baseUrl !== undefined) return false;
	const id = embedder?.id;
	if (id === undefined) return false;
	return id.startsWith("native:") && id.slice("native:".length).toLowerCase() === QWEN3_MODEL_NAME;
}

function isLocalEmbeddingGemma2(embedder: MinSyncEmbedderConfig | undefined): boolean {
	if (embedder?.baseUrl !== undefined) return false;
	const id = embedder?.id;
	if (id === undefined) return true;
	if (!id.startsWith("native:") && !id.startsWith("native-multimodal:")) return false;
	return stripNativeEmbedderPrefix(id).toLowerCase() === "google/embeddinggemma-2";
}

export function resolveEmbeddingPrefixes(embedder: MinSyncEmbedderConfig | undefined): EmbeddingPrefixes {
	if (isLocalEmbeddingGemma2(embedder)) {
		return {
			query: embedder?.queryPrefix ?? EMBEDDINGGEMMA2_QUERY_PREFIX,
			passage: embedder?.passagePrefix ?? EMBEDDINGGEMMA2_PASSAGE_PREFIX,
		};
	}
	return {
		query: embedder?.queryPrefix ?? (isLocalQwen3(embedder) ? QWEN3_QUERY_PREFIX : ""),
		passage: embedder?.passagePrefix ?? "",
	};
}
