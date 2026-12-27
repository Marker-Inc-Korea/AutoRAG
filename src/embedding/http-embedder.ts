import { redactTextForSurface } from "../privacy/index.ts";
import type { Embedder, EmbeddingIdentity } from "./embedder.ts";

function isLoopbackBaseUrl(baseUrl: string): boolean {
	try {
		const host = new URL(baseUrl).hostname.toLowerCase();
		return host === "localhost" || host === "127.0.0.1" || host === "::1" || host === "[::1]";
	} catch {
		return false;
	}
}

export type EmbeddingProtocol = "openai" | "tei";

export interface HttpEmbedderOptions {
	readonly protocol: EmbeddingProtocol;
	readonly baseUrl: string;
	readonly model: string;
	readonly dimension?: number;
	readonly provider: string;
	readonly apiKeyEnv?: string;
	readonly env?: NodeJS.ProcessEnv;
	readonly batchSize?: number;
	readonly truncate?: boolean;
	readonly timeoutMs?: number;
	readonly fetchImpl?: typeof fetch;
}

export const DEFAULT_EMBED_BATCH_SIZE = 32;
const DEFAULT_TIMEOUT_MS = 120_000;

function endpoint(options: HttpEmbedderOptions): string {
	const root = options.baseUrl.replace(/\/+$/, "");
	if (options.protocol === "tei") return `${root}/embed`;
	return `${root.replace(/\/v1$/, "")}/v1/embeddings`;
}

function headers(options: HttpEmbedderOptions): Record<string, string> {
	const result: Record<string, string> = { "Content-Type": "application/json" };
	if (options.apiKeyEnv === undefined) return result;
	const key = (options.env ?? process.env)[options.apiKeyEnv];
	if (typeof key !== "string" || key.length === 0) {
		throw new Error(`embedding API key is not set: environment variable ${options.apiKeyEnv} is empty or missing`);
	}
	result.Authorization = `Bearer ${key}`;
	return result;
}

function requestBody(options: HttpEmbedderOptions, batch: readonly string[]): string {
	if (options.protocol === "tei") {
		return JSON.stringify({ inputs: batch, ...(options.truncate === true ? { truncate: true } : {}) });
	}
	return JSON.stringify({ model: options.model, input: batch });
}

function parseVectors(options: HttpEmbedderOptions, json: unknown, expected: number): number[][] {
	let rows: unknown[];
	if (options.protocol === "tei") {
		rows = Array.isArray(json) ? json : [];
	} else {
		const data = (json as { data?: { index?: number; embedding?: unknown }[] } | null)?.data;
		rows = Array.isArray(data)
			? [...data].sort((a, b) => (a.index ?? 0) - (b.index ?? 0)).map((row) => row.embedding)
			: [];
	}
	if (rows.length !== expected || rows.some((row) => !Array.isArray(row))) {
		throw new Error(`embedding endpoint returned ${rows.length} usable vectors for ${expected} inputs`);
	}
	return rows as number[][];
}

export function createHttpEmbedder(options: HttpEmbedderOptions): Embedder {
	const fetchImpl = options.fetchImpl ?? fetch;
	const batchSize = Math.max(1, options.batchSize ?? DEFAULT_EMBED_BATCH_SIZE);
	let dimension = options.dimension;
	let probing: Promise<void> | undefined;

	async function request(batch: readonly string[]): Promise<number[][]> {
		const surface = isLoopbackBaseUrl(options.baseUrl) ? "local" : "remote";
		const outbound = batch.map((item) => redactTextForSurface(item, surface, options.env ?? process.env));
		const response = await fetchImpl(endpoint(options), {
			method: "POST",
			headers: headers(options),
			body: requestBody(options, outbound),
			signal: AbortSignal.timeout(options.timeoutMs ?? DEFAULT_TIMEOUT_MS),
		});
		if (!response.ok) {
			const detail = await response.text().catch(() => "");
			throw new Error(`embedding endpoint ${endpoint(options)} returned HTTP ${response.status}: ${detail}`);
		}
		const vectors = parseVectors(options, await response.json(), batch.length);
		dimension ??= vectors[0]?.length;
		if (vectors.some((vector) => vector.length !== dimension)) {
			throw new Error(`embedding endpoint returned a vector whose dimension differs from the expected ${dimension}`);
		}
		return vectors;
	}

	async function learnDimension(): Promise<void> {
		if (dimension !== undefined) return;
		probing ??= request(["dimension probe"]).then(() => undefined);
		await probing;
	}

	return {
		async identity(): Promise<EmbeddingIdentity> {
			await learnDimension();
			return { provider: options.provider, model: options.model, dimension: dimension as number };
		},
		async embed(texts) {
			if (texts.length === 0) return [];
			const vectors: number[][] = [];
			for (let offset = 0; offset < texts.length; offset += batchSize) {
				vectors.push(...(await request(texts.slice(offset, offset + batchSize))));
			}
			return vectors;
		},
	};
}
