import { check, type Judgment, type Question, type State, type Verdict } from "jev-use";
import { redactSecrets, secretRedactionEnabled } from "../privacy/index.ts";
import type { Reranker, RerankerDescriptor, RerankOptions } from "./rerank.ts";
import type { RetrievalResult } from "./types.ts";

export const DECISION_RERANK_PROVIDER = "jev";
export const DECISION_RERANK_TOKEN_BUDGET = 24_000;
export const DECISION_RERANK_MIN_PASSAGE_CHARS = 200;
export const DECISION_RERANK_MAX_PASSAGE_CHARS = 1_500;
export const DECISION_RERANK_MAX_BATCH_SIZE = 100;

const DECISION_RERANK_SHRINK_FACTORS = [1.0, 0.6, 0.35] as const;
const DECISION_RERANK_MAX_CONCURRENT_BATCHES = 2;
const TOKEN_LIMIT_ERROR_PATTERN =
	/max_tokens_exceeded|context[_ -]?length|maximum context|too long|payload too large|request too large|token limit|\b413\b/iu;

export type DecisionRerankJudge = (state: State, questions: Question[]) => Promise<Judgment>;

export interface DecisionRerankerOptions {
	readonly judge?: DecisionRerankJudge;
	readonly model?: string;
	readonly timeoutMs?: number;
	readonly tokenBudget?: number;
	readonly maxBatchSize?: number;
}

function passageLabel(index: number): string {
	return `c${String(index).padStart(3, "0")}`;
}

function passageQuestion(label: string): Question {
	return {
		...check(
			`Is passage ${label} in the state relevant to the question given in the state? A passage is relevant if it contains information that helps answer the question. Judge topical relevance to the question.`,
		),
		id: label,
	};
}

function estimateTokensPerChar(texts: readonly string[]): number {
	let totalChars = 0;
	let estimatedTokens = 0;
	for (const text of texts) {
		for (let i = 0; i < text.length; i += 1) {
			totalChars += 1;
			estimatedTokens += text.charCodeAt(i) <= 0x7f ? 0.45 : 1.0;
		}
	}
	if (totalChars === 0) return 0.45;
	return Math.min(1.0, Math.max(0.45, estimatedTokens / totalChars));
}

function baseCharCap(texts: readonly string[], tokenBudget: number): number {
	const ratio = estimateTokensPerChar(texts);
	const raw = Math.floor(tokenBudget / Math.max(1, texts.length) / ratio);
	return Math.max(DECISION_RERANK_MIN_PASSAGE_CHARS, Math.min(DECISION_RERANK_MAX_PASSAGE_CHARS, raw));
}

function truncateSafe(text: string, maxChars: number): string {
	if (text.length <= maxChars) return text;
	const lastKept = text.charCodeAt(maxChars - 1);
	const cut = lastKept >= 0xd800 && lastKept <= 0xdbff ? maxChars - 1 : maxChars;
	return text.slice(0, cut);
}

function isTokenLimitError(message: string | undefined): boolean {
	return message !== undefined && TOKEN_LIMIT_ERROR_PATTERN.test(message);
}

function abortErrorOf(signal: AbortSignal): unknown {
	return signal.reason ?? new DOMException("Aborted", "AbortError");
}

async function withSignalAndTimeout<T>(
	run: () => Promise<T>,
	signal: AbortSignal | undefined,
	timeoutMs: number | undefined,
): Promise<T> {
	if (signal?.aborted) throw abortErrorOf(signal);
	if (signal === undefined && timeoutMs === undefined) return run();

	return new Promise<T>((resolve, reject) => {
		let settled = false;
		let timer: ReturnType<typeof setTimeout> | undefined;

		const cleanup = (): void => {
			if (timer !== undefined) clearTimeout(timer);
			if (signal !== undefined) signal.removeEventListener("abort", onAbort);
		};

		const onAbort = (): void => {
			if (settled) return;
			settled = true;
			cleanup();
			reject(abortErrorOf(signal!));
		};

		if (signal !== undefined) signal.addEventListener("abort", onAbort, { once: true });
		if (timeoutMs !== undefined) {
			timer = setTimeout(() => {
				if (settled) return;
				settled = true;
				cleanup();
				reject(new Error(`decision rerank timed out after ${timeoutMs}ms`));
			}, timeoutMs);
		}

		run().then(
			(value) => {
				if (settled) return;
				settled = true;
				cleanup();
				resolve(value);
			},
			(error) => {
				if (settled) return;
				settled = true;
				cleanup();
				reject(error);
			},
		);
	});
}

interface BatchCandidate {
	readonly originalIndex: number;
	readonly content: string;
}

interface BatchOutcome {
	readonly scores: readonly (number | undefined)[];
	readonly model?: string;
}

export class DecisionReranker implements Reranker {
	private readonly judge: DecisionRerankJudge | undefined;
	private readonly configuredModel: string | undefined;
	private readonly timeoutMs: number | undefined;
	private readonly tokenBudget: number;
	private readonly maxBatchSize: number;
	private lastServedModel: string | undefined;

	constructor(options: DecisionRerankerOptions = {}) {
		this.judge = options.judge;
		this.configuredModel = options.model;
		this.timeoutMs = options.timeoutMs;
		this.tokenBudget = options.tokenBudget ?? DECISION_RERANK_TOKEN_BUDGET;
		this.maxBatchSize = Math.max(1, options.maxBatchSize ?? DECISION_RERANK_MAX_BATCH_SIZE);
	}

	describe(): RerankerDescriptor {
		return {
			name: DECISION_RERANK_PROVIDER,
			provider: DECISION_RERANK_PROVIDER,
			model: this.lastServedModel ?? this.configuredModel ?? DECISION_RERANK_PROVIDER,
			available: this.judge !== undefined,
			...(this.judge === undefined ? { reason: "decision model judge is unavailable" } : {}),
		};
	}

	async rerank(
		query: string,
		results: readonly RetrievalResult[],
		options: RerankOptions = {},
	): Promise<RetrievalResult[]> {
		if (this.judge === undefined) {
			throw new Error("decision model judge is unavailable");
		}
		if (results.length === 0) return [];
		if (options.signal?.aborted) throw abortErrorOf(options.signal);

		const redact = secretRedactionEnabled();
		const candidates: BatchCandidate[] = [];
		for (let index = 0; index < results.length; index += 1) {
			const content = (results[index] as RetrievalResult).content;
			if (content.trim() === "") continue;
			candidates.push({
				originalIndex: index,
				content: redact ? redactSecrets(content) : content,
			});
		}
		if (candidates.length === 0) {
			return options.topN === undefined ? [...results] : results.slice(0, options.topN);
		}

		const safeQuery = redact ? redactSecrets(query) : query;
		const batches: BatchCandidate[][] = [];
		for (let offset = 0; offset < candidates.length; offset += this.maxBatchSize) {
			batches.push(candidates.slice(offset, offset + this.maxBatchSize));
		}

		const outcomes = new Array<BatchOutcome>(batches.length);
		let cursor = 0;
		const workerCount = Math.min(DECISION_RERANK_MAX_CONCURRENT_BATCHES, batches.length);
		await Promise.all(
			Array.from({ length: workerCount }, async () => {
				while (cursor < batches.length) {
					const batchIndex = cursor;
					cursor += 1;
					outcomes[batchIndex] = await this.scoreBatch(safeQuery, batches[batchIndex]!, options.signal);
				}
			}),
		);

		let servedModel: string | undefined;
		const scored: { readonly originalIndex: number; readonly score: number }[] = [];
		for (let batchIndex = 0; batchIndex < batches.length; batchIndex += 1) {
			const batch = batches[batchIndex]!;
			const outcome = outcomes[batchIndex]!;
			if (servedModel === undefined && outcome.model !== undefined && outcome.model.trim() !== "") {
				servedModel = outcome.model;
			}
			for (let itemIndex = 0; itemIndex < batch.length; itemIndex += 1) {
				const score = outcome.scores[itemIndex];
				if (score === undefined) continue;
				scored.push({ originalIndex: batch[itemIndex]!.originalIndex, score });
			}
		}

		if (servedModel !== undefined) this.lastServedModel = servedModel;
		const modelName = servedModel ?? this.configuredModel ?? DECISION_RERANK_PROVIDER;

		scored.sort((a, b) => b.score - a.score || a.originalIndex - b.originalIndex);

		const seen = new Set<number>();
		const reranked: RetrievalResult[] = [];
		for (const entry of scored) {
			const original = results[entry.originalIndex] as RetrievalResult;
			seen.add(entry.originalIndex);
			reranked.push({
				...original,
				score: entry.score,
				metadata: {
					...original.metadata,
					rerankProvider: DECISION_RERANK_PROVIDER,
					rerankModel: modelName,
					rerankScore: entry.score,
				},
			});
		}

		if (options.topN !== undefined) {
			return reranked.slice(0, options.topN);
		}
		for (let index = 0; index < results.length; index += 1) {
			if (seen.has(index)) continue;
			reranked.push(results[index] as RetrievalResult);
		}
		return reranked;
	}

	private async scoreBatch(
		query: string,
		batch: readonly BatchCandidate[],
		signal: AbortSignal | undefined,
	): Promise<BatchOutcome> {
		const judge = this.judge!;
		const initialCap = baseCharCap(
			batch.map((candidate) => candidate.content),
			this.tokenBudget,
		);
		let previousCap = -1;

		for (let step = 0; step < DECISION_RERANK_SHRINK_FACTORS.length; step += 1) {
			if (signal?.aborted) throw abortErrorOf(signal);
			const factor = DECISION_RERANK_SHRINK_FACTORS[step]!;
			const cap = Math.max(1, Math.floor(initialCap * factor));
			if (cap === previousCap) continue;
			previousCap = cap;

			const passages: Record<string, string> = {};
			const questions: Question[] = [];
			for (let index = 0; index < batch.length; index += 1) {
				const label = passageLabel(index);
				passages[label] = truncateSafe(batch[index]!.content, cap);
				questions.push(passageQuestion(label));
			}

			const hasMoreShrink = step < DECISION_RERANK_SHRINK_FACTORS.length - 1;
			let judgment: Judgment;
			try {
				judgment = await withSignalAndTimeout(
					() => judge({ question: query, passages }, questions),
					signal,
					this.timeoutMs,
				);
			} catch (error) {
				if (signal?.aborted) throw error;
				const message = error instanceof Error ? error.message : String(error);
				if (hasMoreShrink && isTokenLimitError(message)) continue;
				throw error;
			}

			const byId = new Map<string, Verdict>();
			for (const verdict of judgment.verdicts) {
				if (typeof verdict.id === "string" && verdict.id.length > 0) byId.set(verdict.id, verdict);
			}

			const scores = new Array<number | undefined>(batch.length);
			let answeredCount = 0;
			let firstHint: string | undefined;
			for (let index = 0; index < batch.length; index += 1) {
				const label = passageLabel(index);
				const verdict = byId.get(label) ?? judgment.verdicts[index];
				if (typeof verdict?.answer === "number" && Number.isFinite(verdict.answer)) {
					scores[index] = verdict.answer;
					answeredCount += 1;
				} else if (firstHint === undefined && typeof verdict?.hint === "string" && verdict.hint.length > 0) {
					firstHint = verdict.hint;
				}
			}

			if (answeredCount === 0) {
				if (hasMoreShrink && isTokenLimitError(firstHint)) continue;
				throw new Error(firstHint ?? "decision model returned no usable rerank verdicts");
			}

			return {
				scores,
				...(judgment.model !== undefined ? { model: judgment.model } : {}),
			};
		}

		throw new Error("decision model rerank exhausted context shrink retries");
	}
}
