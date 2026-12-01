import { once } from "node:events";
import { mkdtempSync, rmSync } from "node:fs";
import { createServer, type Server } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent, type AutoRAGAgentOptions } from "../../src/agent/agent.ts";
import { retrieveMinSyncChannelUnion } from "../../src/minsync/channel-union.ts";
import { MinSyncRequiredError } from "../../src/minsync/errors.ts";
import { MinSyncHybridMethod, type MinSyncVectorMethod } from "../../src/minsync/method.ts";
import { DEFAULT_RERANK_CANDIDATE_TOP_K, RetrievalEngine } from "../../src/retrieval/engine.ts";
import { rerankCandidates } from "../../src/retrieval/rerank.ts";
import type {
	RetrievalMethod,
	RetrievalMethodDescriptor,
	RetrievalOptions,
	RetrievalResult,
} from "../../src/retrieval/types.ts";

let root: string;
let server: Server | undefined;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-unified-core-"));
});

afterEach(() => {
	server?.closeAllConnections();
	server?.close();
	server = undefined;
	rmSync(root, { recursive: true, force: true });
});

function textHit(id: string, score = 0.5, content = `prose ${id}`): RetrievalResult {
	return { id, source: `/docs/${id}.md`, content, score, metadata: { method: "minsync" } };
}

function imageHit(id: string, score = 0.9): RetrievalResult {
	return {
		id,
		source: `/photos/${id}.png`,
		content: `Image file: ${id}.png (direct multimodal visual embedding match — use \`read\` on this path to inspect the image directly)`,
		score,
		metadata: { method: "minsync", mirrorKind: "image" },
	};
}

function mediaHit(id: string, kind: "audio" | "video" = "video", score = 0.85): RetrievalResult {
	return {
		id,
		source: `/media/${id}.mp4`,
		content: `Video file: ${id}.mp4, 0:10–0:20 (direct multimodal ${kind} embedding match)`,
		score,
		metadata: { method: "minsync", mirrorKind: "media", mediaKind: kind, startSec: 10, endSec: 20 },
	};
}

function mockChannel(
	results: RetrievalResult[] | Error,
	seenOptions: RetrievalOptions[] = [],
): Pick<MinSyncVectorMethod, "retrieve" | "isReady" | "isBinaryMissing"> {
	return {
		isReady: () => true,
		isBinaryMissing: () => false,
		retrieve: async (_query, options) => {
			seenOptions.push(options);
			if (results instanceof Error) throw results;
			return results;
		},
	};
}

/** Local HTTP reranker that ranks hits containing `boostTerm` first and records every request. */
async function startMockRerankServer(boostTerm: string): Promise<{
	baseUrl: string;
	requests: Array<{ query: string; documents: string[]; topN?: number }>;
}> {
	const requests: Array<{ query: string; documents: string[]; topN?: number }> = [];
	server = createServer((req, res) => {
		let body = "";
		req.on("data", (chunk) => {
			body += chunk;
		});
		req.on("end", () => {
			const parsed = JSON.parse(body) as { query: string; documents: string[]; top_n?: number };
			requests.push({ query: parsed.query, documents: parsed.documents, topN: parsed.top_n });
			const scored = parsed.documents
				.map((doc, index) => ({
					document: { text: doc },
					index,
					relevance_score: doc.includes(boostTerm) ? 0.99 - index * 0.001 : 0.2 - index * 0.001,
				}))
				.sort((a, b) => b.relevance_score - a.relevance_score)
				.slice(0, parsed.top_n ?? parsed.documents.length);
			res.writeHead(200, { "content-type": "application/json" });
			res.end(JSON.stringify({ model: "test-rerank", results: scored }));
		});
	});
	server.listen(0, "127.0.0.1");
	await once(server, "listening");
	const addr = server.address();
	const port = typeof addr === "object" && addr !== null ? addr.port : 0;
	return { baseUrl: `http://127.0.0.1:${port}/`, requests };
}

describe("unified retrieval and reranking core", () => {
	describe("rerankCandidates", () => {
		it("never sends prose-less direct image or media hits to the reranker and keeps all of them after reranked text", async () => {
			const seenDocs: string[][] = [];
			const reranker = {
				describe: () => ({ name: "stub", provider: "stub", model: "m", available: true }),
				rerank: async (_query: string, results: readonly RetrievalResult[], opts?: { topN?: number }) => {
					seenDocs.push(results.map((r) => r.id));
					return [...results].reverse().slice(0, opts?.topN ?? results.length);
				},
			};

			const out = await rerankCandidates(
				reranker,
				"passport",
				[textHit("t1"), imageHit("passport"), textHit("t2"), mediaHit("clip"), textHit("t3")],
				{ topN: 2 },
			);

			expect(seenDocs).toEqual([["t1", "t2", "t3"]]);
			expect(out.map((r) => r.id)).toEqual(["t3", "t2", "passport", "clip"]);
		});

		it("throws when the reranker reports unavailable so callers emit rerank-failed", async () => {
			const reranker = {
				describe: () => ({ name: "stub", provider: "stub", model: "m", available: false, reason: "no API key" }),
				rerank: async () => [],
			};
			await expect(rerankCandidates(reranker, "q", [textHit("t1")], { topN: 5 })).rejects.toThrow(/no API key/);
		});
	});

	describe("retrieveMinSyncChannelUnion", () => {
		it("unions active channels in rank-interleaved order and isolates partial channel failure", async () => {
			const failures: string[] = [];
			const out = await retrieveMinSyncChannelUnion(
				[
					{
						id: "minsync",
						channel: "vector",
						label: "dense",
						method: mockChannel([imageHit("passport"), textHit("v2")]),
					},
					{
						id: "minsync-sparse",
						channel: "sparse",
						label: "SPLADE",
						method: mockChannel([textHit("s1"), textHit("v2")]),
					},
					{
						id: "minsync-bm25",
						channel: "bm25",
						label: "BM25",
						method: mockChannel(new Error("bm25 sidecar missing")),
					},
				],
				"passport",
				{
					retrievalOptions: { topK: 50 },
					onChannelFailure: ({ entry }) => failures.push(entry.id),
				},
			);

			expect(out.map((r) => r.id)).toEqual(["passport", "s1", "v2"]);
			expect(failures).toEqual(["minsync-bm25"]);
		});

		it("rethrows MinSyncRequiredError immediately without degrading", async () => {
			await expect(
				retrieveMinSyncChannelUnion(
					[
						{ id: "minsync", channel: "vector", label: "dense", method: mockChannel([textHit("v1")]) },
						{
							id: "minsync-sparse",
							channel: "sparse",
							label: "SPLADE",
							method: mockChannel(new MinSyncRequiredError("binary missing")),
						},
					],
					"q",
					{ retrievalOptions: { topK: 10 } },
				),
			).rejects.toBeInstanceOf(MinSyncRequiredError);
		});
	});

	describe("RetrievalEngine.retrieve and retrieveSelected share one unified pipeline", () => {
		it("retrieveSelected runs the same wide candidate pool + reranker + direct-hit preservation as retrieve", async () => {
			const seenOptions: RetrievalOptions[] = [];
			const rerankedInputs: string[][] = [];
			const method: RetrievalMethod = {
				describe: (): RetrievalMethodDescriptor => ({
					name: "hybrid",
					type: "hybrid",
					description: "stub hybrid",
					status: "active",
					capabilities: ["semantic", "lexical"],
				}),
				retrieve: async (_query, options) => {
					seenOptions.push(options);
					// Put the best text hit at rank 12 (outside topK=4) and a direct image at rank 3.
					return [
						...Array.from({ length: 11 }, (_, i) => textHit(`filler-${i}`, 0.9 - i * 0.01)),
						imageHit("passport", 0.7),
						textHit("needle", 0.3, "exact answer needle"),
					];
				},
			};

			const engine = new RetrievalEngine({
				rerankCandidateTopK: DEFAULT_RERANK_CANDIDATE_TOP_K,
				reranker: {
					describe: () => ({ name: "stub", provider: "stub", model: "m", available: true }),
					rerank: async (_query, results, opts) => {
						rerankedInputs.push(results.map((r) => r.id));
						const sorted = [...results].sort((a, b) => Number(b.id === "needle") - Number(a.id === "needle"));
						return sorted.slice(0, opts?.topN ?? sorted.length);
					},
				},
			});
			engine.register(method);

			const viaRetrieve = await engine.retrieve("needle", { topK: 4 });
			const viaSelected = await engine.retrieveSelected("needle", { local: true }, { topK: 4 });

			// Both paths requested wide candidate pool with forRerank: true BEFORE reranking.
			expect(seenOptions).toHaveLength(2);
			expect(seenOptions[0]?.forRerank).toBe(true);
			expect(seenOptions[0]?.topK).toBe(DEFAULT_RERANK_CANDIDATE_TOP_K);
			expect(seenOptions[1]?.forRerank).toBe(true);
			expect(seenOptions[1]?.topK).toBe(DEFAULT_RERANK_CANDIDATE_TOP_K);

			// Reranker saw only text (never the direct image placeholder) and promoted rank-12 "needle" into top-4.
			expect(rerankedInputs[0]).not.toContain("passport");
			expect(rerankedInputs[1]).not.toContain("passport");
			expect(viaRetrieve.results.map((r) => r.id)).toEqual(viaSelected.results.map((r) => r.id));
			expect(viaSelected.results[0]?.id).toBe("needle");
			expect(viaSelected.results.map((r) => r.id)).toContain("passport");
			// 4 reranked text hits + 1 preserved direct image hit.
			expect(viaSelected.results).toHaveLength(5);
		});

		it("cuts fallback merged results back down to the requested topK when the reranker fails", async () => {
			const method: RetrievalMethod = {
				describe: (): RetrievalMethodDescriptor => ({
					name: "hybrid",
					type: "hybrid",
					description: "stub",
					status: "active",
					capabilities: [],
				}),
				retrieve: async () => Array.from({ length: 20 }, (_, i) => textHit(`d-${i}`, 1 - i * 0.01)),
			};
			const engine = new RetrievalEngine({
				reranker: {
					describe: () => ({ name: "stub", provider: "stub", model: "m", available: true }),
					rerank: async () => {
						throw new Error("upstream 503");
					},
				},
			});
			engine.register(method);

			const { results, diagnostics } = await engine.retrieveSelected("q", { local: true }, { topK: 5 });
			expect(results).toHaveLength(5);
			expect(diagnostics.some((d) => d.code === "rerank-failed")).toBe(true);
		});

		it("skips reranking and wide over-fetch when options.rerank is explicitly false", async () => {
			let rerankCalled = false;
			const seenOptions: RetrievalOptions[] = [];
			const method: RetrievalMethod = {
				describe: (): RetrievalMethodDescriptor => ({
					name: "kakao",
					type: "bm25",
					description: "datasource",
					status: "active",
					capabilities: [],
					datasourceId: "kakao",
				}),
				retrieve: async (_query, options) => {
					seenOptions.push(options);
					return [textHit("k1"), textHit("k2")];
				},
			};
			const engine = new RetrievalEngine({
				reranker: {
					describe: () => ({ name: "stub", provider: "stub", model: "m", available: true }),
					rerank: async () => {
						rerankCalled = true;
						return [];
					},
				},
			});
			engine.register(method);

			const { results } = await engine.retrieveSelected(
				"q",
				{ datasourceIds: ["kakao"], local: false },
				{ topK: 2, rerank: false },
			);
			expect(rerankCalled).toBe(false);
			expect(seenOptions[0]?.forRerank).toBeUndefined();
			expect(seenOptions[0]?.topK).toBe(2);
			expect(results).toHaveLength(2);
		});
	});

	describe("AutoRAGAgent, AutoRAGLite (RetrievalEngine), and MCP share identical channel-union + rerank behavior", () => {
		it("MinSyncHybridMethod uses channel union when forRerank is true and preserves dense image alongside sparse text", async () => {
			const denseOpts: RetrievalOptions[] = [];
			const sparseOpts: RetrievalOptions[] = [];
			const hybrid = new MinSyncHybridMethod(
				{ root, autoInstall: false },
				{
					primary: () =>
						mockChannel(
							[imageHit("passport", 0.61), textHit("dense-text", 0.55)],
							denseOpts,
						) as MinSyncVectorMethod,
					sparse: () =>
						mockChannel(
							[textHit("sparse-exact", 18.4, "exact code ERR_99"), textHit("dense-text", 12.1)],
							sparseOpts,
						) as MinSyncVectorMethod,
				},
			);

			const results = await hybrid.retrieve("passport ERR_99", { topK: 100, forRerank: true });
			expect(denseOpts[0]?.topK).toBe(100);
			expect(sparseOpts[0]?.topK).toBe(100);
			// Rank-interleaved order preserved with strictly decreasing normalized scores (SPLADE 18.4 does not bury dense 0.61).
			expect(results.map((r) => r.id)).toEqual(["passport", "sparse-exact", "dense-text"]);
			expect(results[0]!.score).toBeGreaterThan(results[1]!.score);
			expect(results[1]!.score).toBeGreaterThan(results[2]!.score);
		});

		it("produces identical top results across AutoRAGAgent.retrieveWithDiagnostics, getRetrievalEngine().retrieve, and retrieveSelected (MCP)", async () => {
			const mockRerank = await startMockRerankServer("GOLD_FACT");
			const agentOptions: AutoRAGAgentOptions = {
				searchPaths: [root],
				workspacePath: root,
				memoryPath: join(root, "memory.json"),
				minSync: { autoInstall: false },
				jikji: false,
				rerank: {
					provider: "openrouter",
					model: "test-rerank",
					apiKey: "k",
					baseUrl: mockRerank.baseUrl,
					topN: 3,
				},
			};
			const agent = new AutoRAGAgent(agentOptions);
			const internals = agent as unknown as {
				minSyncMethod: unknown;
				minSyncSparseMethod: unknown;
			};

			// Dense finds Passport.png #1 and filler text; SPLADE finds GOLD_FACT at rank #10 (outside topK=3).
			const filler = Array.from({ length: 9 }, (_, i) => textHit(`filler-${i}`, 0.5 - i * 0.01));
			internals.minSyncMethod = mockChannel([imageHit("passport", 0.88), ...filler.slice(0, 4)]);
			internals.minSyncSparseMethod = mockChannel([...filler, textHit("sparse-gold", 14.0, "contains GOLD_FACT")]);

			const viaAgent = await agent.retrieveWithDiagnostics("passport GOLD_FACT", { topK: 3 });
			const viaLiteRetrieve = await agent.getRetrievalEngine().retrieve("passport GOLD_FACT", { topK: 3 });
			const viaMcpSelected = await agent
				.getRetrievalEngine()
				.retrieveSelected("passport GOLD_FACT", { local: true }, { topK: 3 });

			const expectedIds = viaAgent.results.map((r) => r.id);
			expect(viaLiteRetrieve.results.map((r) => r.id)).toEqual(expectedIds);
			expect(viaMcpSelected.results.map((r) => r.id)).toEqual(expectedIds);
			// GOLD_FACT (only in SPLADE at rank 10) promoted to #1 by reranker, AND passport image preserved!
			expect(expectedIds[0]).toBe("sparse-gold");
			expect(expectedIds).toContain("passport");
			// Reranker was invoked by ALL THREE surfaces and NEVER sent the image placeholder.
			expect(mockRerank.requests).toHaveLength(3);
			for (const req of mockRerank.requests) {
				expect(req.documents.every((d) => !d.includes("passport.png"))).toBe(true);
			}
		});
	});
});
