import type { EmbedderEndpoint, ManagedEmbedder } from "../embedding/embedder.ts";

export interface ResolvedEmbeddingEndpoint extends EmbedderEndpoint {
	readonly dimension: number;
}

export type EmbeddingEndpointSource = () => Promise<ResolvedEmbeddingEndpoint | undefined>;

const LOOPBACK_HOSTS: Record<string, true> = { "127.0.0.1": true, localhost: true, "[::1]": true, "::1": true };

function isLoopback(baseUrl: string): boolean {
	try {
		return LOOPBACK_HOSTS[new URL(baseUrl).hostname] === true;
	} catch {
		return false;
	}
}

function apiKeyValue(endpoint: EmbedderEndpoint, parentEnv: NodeJS.ProcessEnv): string | undefined {
	if (endpoint.apiKeyEnv === undefined) return undefined;
	const key = parentEnv[endpoint.apiKeyEnv];
	if (typeof key !== "string" || key.length === 0) {
		throw new Error(`embedding API key is not set: environment variable ${endpoint.apiKeyEnv} is empty or missing`);
	}
	return key;
}

export function embeddingEndpointSource(embedder: ManagedEmbedder): EmbeddingEndpointSource {
	return async () => {
		const endpoint = await embedder.describeEndpoint();
		if (endpoint === undefined) return undefined;
		const dimension = endpoint.dimension ?? (await embedder.identity()).dimension;
		return { ...endpoint, dimension };
	};
}

export function mailcrawlEmbeddingEnv(
	endpoint: ResolvedEmbeddingEndpoint,
	parentEnv: NodeJS.ProcessEnv = process.env,
): Record<string, string> {
	const env: Record<string, string> = {
		MAILCRAWL_EMBEDDER_PROVIDER: endpoint.protocol,
		MAILCRAWL_EMBED_URL: endpoint.baseUrl,
		MAILCRAWL_EMBED_MODEL: endpoint.model,
		MAILCRAWL_EMBED_DIM: String(endpoint.dimension),
	};
	if (endpoint.backend === "remote" && !isLoopback(endpoint.baseUrl)) env.MAILCRAWL_EMBED_ALLOW_REMOTE = "1";
	if (endpoint.queryPrefix) env.MAILCRAWL_QUERY_PREFIX = endpoint.queryPrefix;
	if (endpoint.passagePrefix) env.MAILCRAWL_PASSAGE_PREFIX = endpoint.passagePrefix;
	const key = apiKeyValue(endpoint, parentEnv);
	if (key !== undefined && endpoint.apiKeyEnv !== undefined) {
		env.MAILCRAWL_EMBED_API_KEY_ENV = endpoint.apiKeyEnv;
		env[endpoint.apiKeyEnv] = key;
	}
	return env;
}

export function lazykatokEmbeddingEnv(
	endpoint: ResolvedEmbeddingEndpoint,
	parentEnv: NodeJS.ProcessEnv = process.env,
): Record<string, string> | undefined {
	if (endpoint.protocol !== "openai") return undefined;
	const env: Record<string, string> = {
		KATOK_EMBEDDER: "openai-compatible",
		KATOK_EMBED_URL: endpoint.baseUrl,
		KATOK_EMBED_MODEL: endpoint.model,
		KATOK_EMBED_DIM: String(endpoint.dimension),
	};
	const key = apiKeyValue(endpoint, parentEnv);
	if (key !== undefined) env.KATOK_EMBED_API_KEY = key;
	return env;
}
