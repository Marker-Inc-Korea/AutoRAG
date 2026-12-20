import { API_PATH, PROVIDER_ID as DAZZI_PROVIDER_ID, resolveBaseUrl } from "../cloud/config.ts";
import { DAZZI_LOGIN_REQUIRED_MESSAGE, readDazziLoginToken } from "../cloud/credential.ts";
import { keepDirectHitsAfterRerank } from "../minsync/media-hit.ts";
import { redactSecrets, secretRedactionEnabled } from "../privacy/index.ts";
import {
	DECISION_RERANK_PROVIDER,
	DecisionReranker,
	type DecisionRerankerOptions,
	type DecisionRerankJudge,
} from "./decision-rerank.ts";
import type { RetrievalDiagnostic, RetrievalResult } from "./types.ts";

export {
	DECISION_RERANK_MAX_BATCH_SIZE,
	DECISION_RERANK_MAX_PASSAGE_CHARS,
	DECISION_RERANK_MIN_PASSAGE_CHARS,
	DECISION_RERANK_PROVIDER,
	DECISION_RERANK_TOKEN_BUDGET,
	DecisionReranker,
	type DecisionRerankerOptions,
	type DecisionRerankJudge,
} from "./decision-rerank.ts";

const OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1";

export const DEFAULT_RERANK_MODEL = "voyageai/rerank-3-lite";
export const DEFAULT_RERANK_PROVIDER = "openrouter";
export const DEFAULT_RERANK_API_KEY_ENV = "OPENROUTER_API_KEY";
export const DEFAULT_DAZZI_RERANK_MODEL = "qwen/qwen3-reranker-8b";
export const DEFAULT_RERANK_TIMEOUT_MS = 60_000;
export const DEFAULT_RERANK_TOP_N = 25;
/**
 * Longest document, in UTF-16 units, sent to a reranker. The hosted Dazzi
 * reranker rejects a document of 131,072 characters or more with HTTP 400 and
 * fails the whole request; 131,000 stays under that with a small margin.
 */
export const RERANK_MAX_DOCUMENT_CHARS = 131_000;
export const SUPPORTED_RERANK_PROVIDERS: readonly string[] = [
	DEFAULT_RERANK_PROVIDER,
	DAZZI_PROVIDER_ID,
	DECISION_RERANK_PROVIDER,
];

export function defaultRerankModel(provider: string): string {
	return provider === DAZZI_PROVIDER_ID ? DEFAULT_DAZZI_RERANK_MODEL : DEFAULT_RERANK_MODEL;
}

export function defaultRerankApiKeyEnv(provider: string): string | undefined {
	return provider === DAZZI_PROVIDER_ID || provider === DECISION_RERANK_PROVIDER
		? undefined
		: DEFAULT_RERANK_API_KEY_ENV;
}

export interface RerankerDescriptor {
	readonly name: string;
	readonly provider: string;
	readonly model: string;
	readonly available: boolean;
	readonly reason?: string;
}

export interface RerankOptions {
	readonly topN?: number;
	readonly signal?: AbortSignal;
}

export interface Reranker {
	describe(): RerankerDescriptor;
	rerank(query: string, results: readonly RetrievalResult[], options?: RerankOptions): Promise<RetrievalResult[]>;
}

export interface RerankClient {
	rerank(
		request: {
			requestBody: {
				model: string;
				query: string;
				documents: string[];
				topN?: number;
			};
		},
		options?: { signal?: AbortSignal },
	): Promise<RerankResponse>;
}

export interface RerankResponse {
	readonly results: ReadonlyArray<{
		readonly index: number;
		readonly relevanceScore: number;
	}>;
	readonly model?: string;
	readonly provider?: string;
}

export interface OpenRouterRerankerOptions {
	readonly provider?: string;
	readonly model?: string;
	readonly apiKey?: string;
	readonly apiKeyEnv?: string;
	readonly agentDir?: string;
	readonly baseUrl?: string;
	readonly timeoutMs?: number;
	readonly env?: NodeJS.ProcessEnv;
	readonly client?: RerankClient;
}

export interface CreateRerankerOptions extends OpenRouterRerankerOptions {
	readonly provider?: string;
	readonly judge?: DecisionRerankJudge;
	readonly decisionModel?: string;
}

export function createReranker(config: CreateRerankerOptions | false | undefined): Reranker | undefined {
	if (config === false || config === undefined) return undefined;
	const provider = config.provider ?? DEFAULT_RERANK_PROVIDER;
	if (!SUPPORTED_RERANK_PROVIDERS.includes(provider)) {
		throw new Error(
			`Unsupported rerank provider "${provider}"; supported providers: ${SUPPORTED_RERANK_PROVIDERS.join(", ")}`,
		);
	}
	if (provider === DECISION_RERANK_PROVIDER) {
		const decisionOptions: DecisionRerankerOptions = {
			...(config.judge !== undefined ? { judge: config.judge } : {}),
			...(config.decisionModel !== undefined
				? { model: config.decisionModel }
				: config.model !== undefined
					? { model: config.model }
					: {}),
			...(config.timeoutMs !== undefined ? { timeoutMs: config.timeoutMs } : {}),
		};
		return new DecisionReranker(decisionOptions);
	}
	return new OpenRouterReranker({ ...config, provider });
}

function dazziApiBaseUrl(env: NodeJS.ProcessEnv): string {
	const root = resolveBaseUrl(env);
	return root.endsWith(API_PATH) ? root : `${root}${API_PATH}`;
}

/**
 * Rerank client over plain `fetch`. The OpenRouter SDK validates every result
 * against a schema that requires a `document` echo, which Dazzi does not send:
 * the SDK then rejects a successful HTTP 200. Only `index` and
 * `relevance_score` are read here, and a malformed or non-2xx response throws
 * with the status and body so the failure is reported, not hidden.
 */
function createFetchRerankClient(options: {
	readonly apiKey: string;
	readonly baseUrl: string;
	readonly timeoutMs: number;
}): RerankClient {
	const url = `${trimTrailingSlashes(options.baseUrl)}/rerank`;
	return {
		rerank: async ({ requestBody }, requestOptions) => {
			const { topN, ...rest } = requestBody;
			const timeout = AbortSignal.timeout(options.timeoutMs);
			const signal = AbortSignal.any([requestOptions?.signal, timeout].filter((entry) => entry !== undefined));
			const response = await fetch(url, {
				method: "POST",
				headers: { authorization: `Bearer ${options.apiKey}`, "content-type": "application/json" },
				body: JSON.stringify({ ...rest, ...(topN !== undefined ? { top_n: topN } : {}) }),
				signal,
			});
			const text = await response.text();
			if (!response.ok) throw new Error(`rerank request failed (HTTP ${response.status}): ${text.slice(0, 500)}`);
			let body: unknown;
			try {
				body = JSON.parse(text);
			} catch {
				throw new Error(`rerank response is not JSON: ${text.slice(0, 200)}`);
			}
			const results = readField(body, "results");
			if (!Array.isArray(results)) throw new Error(`rerank response has no results array: ${text.slice(0, 200)}`);
			const parsed = results.map((entry: unknown) => {
				const index = readField(entry, "index");
				const score = readField(entry, "relevance_score");
				if (typeof index !== "number" || !Number.isInteger(index) || typeof score !== "number") {
					throw new Error(`rerank response has a malformed result: ${JSON.stringify(entry).slice(0, 200)}`);
				}
				return { index, relevanceScore: score };
			});
			const model = readField(body, "model");
			const provider = readField(body, "provider");
			return {
				results: parsed,
				...(typeof model === "string" ? { model } : {}),
				...(typeof provider === "string" ? { provider } : {}),
			};
		},
	};
}

function trimTrailingSlashes(value: string): string {
	let end = value.length;
	while (end > 0 && value.charCodeAt(end - 1) === 47) end--;
	return value.slice(0, end);
}

function readField(value: unknown, key: string): unknown {
	return typeof value === "object" && value !== null && key in value ? Reflect.get(value, key) : undefined;
}

export class OpenRouterReranker implements Reranker {
	private readonly model: string;
	private readonly provider: string;
	private readonly client: RerankClient | undefined;
	private readonly unavailableReason: string | undefined;

	constructor(options: OpenRouterRerankerOptions = {}) {
		this.provider = options.provider ?? DEFAULT_RERANK_PROVIDER;
		this.model = options.model ?? defaultRerankModel(this.provider);
		if (options.client !== undefined) {
			this.client = options.client;
			return;
		}
		const env = options.env ?? process.env;
		const isDazzi = this.provider === DAZZI_PROVIDER_ID;
		const apiKeyEnv = options.apiKeyEnv ?? defaultRerankApiKeyEnv(this.provider);
		const apiKey =
			options.apiKey ??
			(isDazzi ? readDazziLoginToken(options.agentDir) : apiKeyEnv === undefined ? undefined : env[apiKeyEnv]);
		if (apiKey === undefined || apiKey.length === 0) {
			this.unavailableReason = isDazzi
				? DAZZI_LOGIN_REQUIRED_MESSAGE
				: `no API key: set ${apiKeyEnv} or configure rerank.apiKeyEnv`;
			return;
		}
		const baseUrl = options.baseUrl ?? (isDazzi ? dazziApiBaseUrl(env) : OPENROUTER_BASE_URL);
		this.client = createFetchRerankClient({
			apiKey,
			baseUrl,
			timeoutMs: options.timeoutMs ?? DEFAULT_RERANK_TIMEOUT_MS,
		});
	}

	describe(): RerankerDescriptor {
		return {
			name: this.provider,
			provider: this.provider,
			model: this.model,
			available: this.client !== undefined,
			...(this.unavailableReason !== undefined ? { reason: this.unavailableReason } : {}),
		};
	}

	async rerank(
		query: string,
		results: readonly RetrievalResult[],
		options: RerankOptions = {},
	): Promise<RetrievalResult[]> {
		if (this.client === undefined) {
			throw new Error(this.unavailableReason ?? "reranker is unavailable");
		}
		if (results.length === 0) return [];

		// The provider fails the whole request with HTTP 400 for an empty document
		const sent: number[] = [];
		const documents: string[] = [];
		for (let index = 0; index < results.length; index += 1) {
			const content = (results[index] as RetrievalResult).content;
			if (content.trim() === "") continue;
			sent.push(index);
			if (content.length <= RERANK_MAX_DOCUMENT_CHARS) {
				documents.push(content);
				continue;
			}
			// Do not leave half of a surrogate pair at the cut.
			const lastKept = content.charCodeAt(RERANK_MAX_DOCUMENT_CHARS - 1);
			const cut =
				lastKept >= 0xd800 && lastKept <= 0xdbff ? RERANK_MAX_DOCUMENT_CHARS - 1 : RERANK_MAX_DOCUMENT_CHARS;
			documents.push(content.slice(0, cut));
		}
		if (documents.length === 0) {
			return options.topN === undefined ? [...results] : results.slice(0, options.topN);
		}

		const redact = secretRedactionEnabled();
		const requestBody: {
			model: string;
			query: string;
			documents: string[];
			topN?: number;
		} = {
			model: this.model,
			query: redact ? redactSecrets(query) : query,
			documents: redact ? documents.map(redactSecrets) : documents,
		};
		if (options.topN !== undefined) requestBody.topN = options.topN;

		const response = await this.client.rerank({ requestBody }, { signal: options.signal });
		const ordered = Array.isArray(response?.results) ? response.results : [];
		const seen = new Set<number>();
		const reranked: RetrievalResult[] = [];
		for (const entry of ordered) {
			const originalIndex = sent[entry.index];
			if (originalIndex === undefined || seen.has(originalIndex)) continue;
			const original = results[originalIndex] as RetrievalResult;
			seen.add(originalIndex);
			reranked.push({
				...original,
				score: entry.relevanceScore,
				metadata: {
					...original.metadata,
					rerankProvider: this.provider,
					rerankModel: response.model ?? this.model,
					rerankScore: entry.relevanceScore,
				},
			});
		}
		if (options.topN === undefined) {
			for (let index = 0; index < results.length; index += 1) {
				if (seen.has(index)) continue;
				reranked.push(results[index] as RetrievalResult);
			}
		}
		return reranked;
	}
}

export async function rerankCandidates(
	reranker: Reranker,
	query: string,
	candidates: readonly RetrievalResult[],
	options: RerankOptions = {},
): Promise<RetrievalResult[]> {
	if (candidates.length === 0) return [];
	const kept = await keepDirectHitsAfterRerank(candidates, async (textCandidates) => {
		const descriptor = reranker.describe();
		if (!descriptor.available) {
			throw new Error(`reranker is unavailable: ${descriptor.reason ?? "unknown reason"}`);
		}
		return reranker.rerank(query, textCandidates, options);
	});
	if (kept.length === 0) {
		throw new Error("reranker returned no results for a non-empty candidate pool");
	}
	return kept;
}

export interface RerankFallbackOptions extends RerankOptions {
	readonly fallbackCut?: (candidates: readonly RetrievalResult[]) => RetrievalResult[];
}

export async function rerankCandidatesWithFallback(
	reranker: Reranker | undefined,
	query: string,
	candidates: readonly RetrievalResult[],
	diagnostics: RetrievalDiagnostic[],
	options: RerankFallbackOptions = {},
): Promise<RetrievalResult[]> {
	if (reranker === undefined || candidates.length === 0) return [...candidates];
	const fallback = (): RetrievalResult[] =>
		options.fallbackCut === undefined ? [...candidates] : options.fallbackCut(candidates);
	const descriptor = reranker.describe();
	if (!descriptor.available) {
		const reason = descriptor.reason ?? "unknown reason";
		diagnostics.push({
			code: "rerank-failed",
			severity: "warning",
			message: `Reranker "${descriptor.name}" is configured but unavailable; merged order preserved: ${reason}`,
			source: descriptor.name,
			...(descriptor.reason !== undefined ? { reason: descriptor.reason } : {}),
		});
		return fallback();
	}
	try {
		return await rerankCandidates(reranker, query, candidates, {
			...(options.topN === undefined ? {} : { topN: options.topN }),
			...(options.signal === undefined ? {} : { signal: options.signal }),
		});
	} catch (error) {
		const reason = error instanceof Error ? error.message : String(error);
		diagnostics.push({
			code: "rerank-failed",
			severity: "warning",
			message: `Reranker "${descriptor.name}" failed and was skipped; merged order preserved: ${reason}`,
			source: descriptor.name,
			reason,
		});
		return fallback();
	}
}
