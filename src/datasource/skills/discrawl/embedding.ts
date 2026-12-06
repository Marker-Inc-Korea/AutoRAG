import type { EmbedderEndpoint } from "../../../embedding/embedder.ts";
import type { DiscrawlEmbeddingRuntime } from "./types.ts";

export const LOCAL_EMBEDDING_KEY_ENV = "AUTORAG_LOCAL_EMBEDDING_KEY";
export const LOCAL_EMBEDDING_KEY_PLACEHOLDER = "local";

export function discrawlEmbeddingRuntimeFor(
	endpoint: EmbedderEndpoint | undefined,
): DiscrawlEmbeddingRuntime | undefined {
	if (endpoint === undefined || endpoint.protocol !== "openai") return undefined;
	const root = endpoint.baseUrl.replace(/\/+$/, "").replace(/\/v1$/, "");
	const local = endpoint.backend === "daemon";
	return {
		provider: "openai_compatible",
		model: endpoint.model,
		baseUrl: `${root}/v1`,
		...(endpoint.dimension === undefined ? {} : { dimensions: endpoint.dimension }),
		...(local
			? { apiKeyEnv: LOCAL_EMBEDDING_KEY_ENV, apiKeyValue: LOCAL_EMBEDDING_KEY_PLACEHOLDER }
			: endpoint.apiKeyEnv === undefined
				? {}
				: { apiKeyEnv: endpoint.apiKeyEnv }),
	};
}
