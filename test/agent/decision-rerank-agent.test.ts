import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { BackendRequest, BackendResponse, JevBackend } from "jev-use";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { DECISION_RERANK_PROVIDER } from "../../src/retrieval/rerank.ts";
import type { RetrievalOptions, RetrievalResult } from "../../src/retrieval/types.ts";

let root: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-decision-rerank-"));
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

describe("AutoRAGAgent with provider: jev reranker", () => {
	it("enables reranking with the configured decision model without rerank.model", async () => {
		const requests: BackendRequest[] = [];
		const backend: JevBackend = {
			name: "stub-decision",
			async judge(request: BackendRequest): Promise<BackendResponse> {
				requests.push(request);
				const state = request.state as { passages: Record<string, string> };
				return {
					model: "typesafe/jev-1.14",
					latencyMs: 12,
					answers: request.questions.map((question) => {
						const text = state.passages[question.id] ?? "";
						return { answer: text.includes("target") ? 0.95 : 0.1 };
					}),
				};
			},
		};

		const agent = new AutoRAGAgent({
			searchPaths: [root],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { autoInstall: false },
			jev: { backend },
			rerank: { provider: DECISION_RERANK_PROVIDER, topN: 2 },
		});

		const internals = agent as unknown as {
			startupDiagnostics: readonly { readonly code: string }[];
			minSyncMethod: unknown;
			minSyncSparseMethod: unknown;
			minSyncBm25Method: unknown;
			prefetchInitialRetrievalContext: (
				query: string,
				searchQueries: readonly string[],
				options: RetrievalOptions,
			) => Promise<string>;
		};

		expect(internals.startupDiagnostics.some((d) => d.code === "rerank-disabled")).toBe(false);

		const seenTopK: number[] = [];
		const candidates: RetrievalResult[] = [
			{ id: "d1", source: "/docs/a.md", content: "unrelated noise", score: 0.9, metadata: {} },
			{ id: "d2", source: "/docs/b.md", content: "contains target answer", score: 0.4, metadata: {} },
			{ id: "d3", source: "/docs/c.md", content: "other noise", score: 0.7, metadata: {} },
		];
		internals.minSyncMethod = {
			isReady: () => true,
			isBinaryMissing: () => false,
			retrieve: async (_query: string, options: RetrievalOptions) => {
				seenTopK.push(options.topK ?? 0);
				return candidates;
			},
		};
		internals.minSyncSparseMethod = undefined;
		internals.minSyncBm25Method = undefined;

		const baseline = await internals.prefetchInitialRetrievalContext("find target", ["find target"], {});
		expect(seenTopK).toEqual([100]);
		expect(requests).toHaveLength(1);
		expect(requests[0]?.questions.map((q) => ({ id: q.id, type: q.type }))).toEqual([
			{ id: "c000", type: "noul" },
			{ id: "c001", type: "noul" },
			{ id: "c002", type: "noul" },
		]);
		expect(baseline.indexOf("/docs/b.md")).toBeGreaterThan(-1);
		expect(baseline.indexOf("/docs/b.md")).toBeLessThan(baseline.indexOf("/docs/a.md"));
		expect(baseline).not.toContain("/docs/c.md");
	});
});
