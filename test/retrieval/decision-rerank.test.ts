import type { Judgment, Question, State, Verdict } from "jev-use";
import { describe, expect, it } from "vitest";
import { configureSecretRedaction } from "../../src/privacy/index.ts";
import {
	createReranker,
	DECISION_RERANK_PROVIDER,
	DecisionReranker,
	type DecisionRerankJudge,
	rerankCandidates,
	rerankCandidatesWithFallback,
} from "../../src/retrieval/rerank.ts";
import type { RetrievalDiagnostic, RetrievalResult } from "../../src/retrieval/types.ts";

function result(id: string, content: string, metadata: Record<string, unknown> = {}): RetrievalResult {
	return { id, content, source: `/${id}.md`, score: 0.5, metadata };
}

function judgmentOf(
	entries: ReadonlyArray<{ id: string; answer?: number; hint?: string }>,
	model = "typesafe/jev-1.14",
): Judgment {
	const verdicts: Verdict[] = entries.map((entry) => ({
		id: entry.id,
		type: "noul",
		question: "",
		answer: entry.answer ?? null,
		confidence: entry.answer === undefined ? 0 : 1,
		escalate: entry.answer === undefined,
		...(entry.hint !== undefined ? { hint: entry.hint } : {}),
	}));
	return {
		answers: Object.fromEntries(verdicts.map((v) => [v.id, v])),
		verdicts,
		escalated: verdicts.some((v) => v.escalate),
		backend: "openrouter",
		model,
		latencyMs: 42,
	};
}

describe("DecisionReranker", () => {
	it("sends batched pointwise noul questions over { question, passages } and reorders with stable tie-breaks", async () => {
		let capturedState: State | undefined;
		let capturedQuestions: Question[] = [];
		const judge: DecisionRerankJudge = async (state, questions) => {
			capturedState = state;
			capturedQuestions = questions;
			return judgmentOf([
				{ id: "c000", answer: 0.2 },
				{ id: "c001", answer: 0.8 },
				{ id: "c002", answer: 0.8 },
				{ id: "c003", answer: 0.95 },
			]);
		};

		const reranker = new DecisionReranker({ judge, model: "typesafe/jev-1.13" });
		const out = await reranker.rerank("find budget", [
			result("a", "first"),
			result("b", "second"),
			result("c", "third"),
			result("d", "fourth"),
		]);

		expect(capturedState).toEqual({
			question: "find budget",
			passages: {
				c000: "first",
				c001: "second",
				c002: "third",
				c003: "fourth",
			},
		});
		expect(capturedQuestions.map((q) => ({ id: q.id, type: q.type }))).toEqual([
			{ id: "c000", type: "noul" },
			{ id: "c001", type: "noul" },
			{ id: "c002", type: "noul" },
			{ id: "c003", type: "noul" },
		]);
		expect(out.map((entry) => entry.id)).toEqual(["d", "b", "c", "a"]);
		expect(out.map((entry) => entry.score)).toEqual([0.95, 0.8, 0.8, 0.2]);
		expect(out[0]?.metadata.rerankProvider).toBe(DECISION_RERANK_PROVIDER);
		expect(out[0]?.metadata.rerankModel).toBe("typesafe/jev-1.14");
		expect(out[0]?.metadata.rerankScore).toBe(0.95);
		expect(reranker.describe()).toEqual({
			name: DECISION_RERANK_PROVIDER,
			provider: DECISION_RERANK_PROVIDER,
			model: "typesafe/jev-1.14",
			available: true,
		});
	});

	it("honors topN and preserves full original content even when request passages are truncated", async () => {
		const longContent = "x".repeat(4_000);
		let sentLength = 0;
		const judge: DecisionRerankJudge = async (state) => {
			const passages = (state as { passages: Record<string, string> }).passages;
			sentLength = passages.c000?.length ?? 0;
			return judgmentOf([
				{ id: "c000", answer: 0.4 },
				{ id: "c001", answer: 0.9 },
			]);
		};

		const reranker = new DecisionReranker({ judge });
		const out = await reranker.rerank("q", [result("long", longContent), result("short", "short")], { topN: 1 });
		expect(sentLength).toBeLessThanOrEqual(1_500);
		expect(out.map((entry) => entry.id)).toEqual(["short"]);

		const all = await reranker.rerank("q", [result("long", longContent), result("short", "short")]);
		expect(all[1]?.content).toBe(longContent);
	});

	it("retries with shrunk passage caps when the backend hits a token limit error", async () => {
		const capsSeen: number[] = [];
		const judge: DecisionRerankJudge = async (state) => {
			const passages = (state as { passages: Record<string, string> }).passages;
			capsSeen.push(passages.c000?.length ?? 0);
			if (capsSeen.length === 1) {
				throw new Error("HTTP 400: max_tokens_exceeded");
			}
			return judgmentOf([
				{ id: "c000", answer: 0.3 },
				{ id: "c001", answer: 0.7 },
			]);
		};

		const reranker = new DecisionReranker({ judge });
		const out = await reranker.rerank("q", [result("a", "a".repeat(2_000)), result("b", "b".repeat(2_000))]);
		expect(capsSeen.length).toBe(2);
		expect(capsSeen[1]).toBeLessThan(capsSeen[0]!);
		expect(out.map((entry) => entry.id)).toEqual(["b", "a"]);
	});

	it("splits pools larger than maxBatchSize and ranks globally across batches", async () => {
		const batchSizes: number[] = [];
		const judge: DecisionRerankJudge = async (state, questions) => {
			const passages = (state as { passages: Record<string, string> }).passages;
			batchSizes.push(questions.length);
			return judgmentOf(
				questions.map((question) => {
					const text = passages[question.id ?? ""] ?? "";
					const value = Number(text.replace("doc-", "")) / 10;
					return { id: question.id ?? "", answer: value };
				}),
			);
		};

		const reranker = new DecisionReranker({ judge, maxBatchSize: 2 });
		const out = await reranker.rerank(
			"q",
			[result("1", "doc-1"), result("4", "doc-4"), result("2", "doc-2"), result("5", "doc-5"), result("3", "doc-3")],
			{ topN: 3 },
		);

		expect(batchSizes.sort((a, b) => b - a)).toEqual([2, 2, 1]);
		expect(out.map((entry) => entry.id)).toEqual(["5", "4", "3"]);
	});

	it("skips blank documents and keeps direct multimodal hits via rerankCandidates", async () => {
		let seenCount = 0;
		const judge: DecisionRerankJudge = async (_state, questions) => {
			seenCount = questions.length;
			return judgmentOf(questions.map((q, idx) => ({ id: q.id ?? "", answer: idx === 0 ? 0.2 : 0.9 })));
		};

		const reranker = new DecisionReranker({ judge });
		const mediaHit: RetrievalResult = {
			id: "img",
			content: "",
			source: "/photo.png",
			score: 0.7,
			metadata: { mirrorKind: "image" },
		};
		const out = await rerankCandidates(reranker, "q", [result("a", "alpha"), mediaHit, result("b", "beta")], {
			topN: 2,
		});
		expect(seenCount).toBe(2);
		expect(out.map((entry) => entry.id)).toEqual(["b", "a", "img"]);
	});

	it("throws and falls back via rerankCandidatesWithFallback when verdicts have no numeric answers", async () => {
		const judge: DecisionRerankJudge = async (_state, questions) =>
			judgmentOf(
				questions.map((q) => ({
					id: q.id ?? "",
					hint: "Jev backend failed (HTTP 503); answer this yourself.",
				})),
			);

		const reranker = new DecisionReranker({ judge });
		const diagnostics: RetrievalDiagnostic[] = [];
		const out = await rerankCandidatesWithFallback(
			reranker,
			"q",
			[result("a", "alpha"), result("b", "beta")],
			diagnostics,
		);
		expect(out.map((entry) => entry.id)).toEqual(["a", "b"]);
		expect(diagnostics.some((entry) => entry.code === "rerank-failed")).toBe(true);
	});

	it("aborts immediately when signal is aborted and honors timeoutMs", async () => {
		const controller = new AbortController();
		controller.abort(new Error("steered"));
		const reranker = new DecisionReranker({
			judge: async () => new Promise(() => {}),
		});
		await expect(reranker.rerank("q", [result("a", "alpha")], { signal: controller.signal })).rejects.toThrow(
			"steered",
		);

		const timed = new DecisionReranker({
			timeoutMs: 30,
			judge: async () => new Promise(() => {}),
		});
		await expect(timed.rerank("q", [result("a", "alpha")])).rejects.toThrow(/timed out/);
	});

	it("reports unavailable when created without a judge", async () => {
		const reranker = createReranker({ provider: DECISION_RERANK_PROVIDER });
		expect(reranker).toBeInstanceOf(DecisionReranker);
		expect(reranker?.describe().available).toBe(false);
		await expect(reranker?.rerank("q", [result("a", "alpha")])).rejects.toThrow(/unavailable/);
	});

	it("redacts secrets from query and passages when secret redaction is enabled", async () => {
		let seenState: { question: string; passages: Record<string, string> } | undefined;
		const judge: DecisionRerankJudge = async (state) => {
			seenState = state as { question: string; passages: Record<string, string> };
			return judgmentOf([{ id: "c000", answer: 0.9 }]);
		};

		configureSecretRedaction({ redact: true });
		try {
			const secret = "ghp_a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8";
			const reranker = new DecisionReranker({ judge });
			await reranker.rerank(`token ${secret}`, [result("a", `body ${secret}`)]);
			expect(seenState?.question).not.toContain(secret);
			expect(seenState?.passages.c000).not.toContain(secret);
		} finally {
			configureSecretRedaction({ redact: false });
		}
	});
});
