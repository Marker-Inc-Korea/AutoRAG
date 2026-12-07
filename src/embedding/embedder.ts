export interface EmbeddingIdentity {
	readonly provider: string;
	readonly model: string;
	readonly dimension: number;
}

export type EmbedRole = "query" | "document";

export interface EmbedOptions {
	readonly role?: EmbedRole;
}

export interface Embedder {
	identity(): Promise<EmbeddingIdentity>;
	embed(texts: readonly string[], options?: EmbedOptions): Promise<readonly (readonly number[])[]>;
}

export type EmbeddingBackend = "daemon" | "in-process" | "remote" | "none";

export interface EmbedderHealth {
	readonly backend: EmbeddingBackend;
	readonly alive: boolean;
	readonly detail?: string;
}

export interface EmbedderEndpoint {
	readonly baseUrl: string;
	readonly protocol: "openai" | "tei";
	readonly model: string;
	readonly dimension: number | undefined;
	readonly apiKeyEnv?: string;
	readonly queryPrefix?: string;
	readonly passagePrefix?: string;
	readonly backend: "daemon" | "remote";
}

export interface ManagedEmbedder extends Embedder {
	health(): Promise<EmbedderHealth>;
	describeEndpoint(): Promise<EmbedderEndpoint | undefined>;
	close(): Promise<void>;
}
