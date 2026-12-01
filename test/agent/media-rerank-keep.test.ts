import { once } from "node:events";
import { mkdtempSync, rmSync } from "node:fs";
import { createServer, type Server } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent, type AutoRAGAgentOptions } from "../../src/agent/agent.ts";
import { keepDirectHitsAfterRerank } from "../../src/minsync/media-hit.ts";
import type { RetrievalOptions, RetrievalResult } from "../../src/retrieval/types.ts";

interface AgentInternals {
	minSyncMethod: unknown;
	minSyncSparseMethod: unknown;
	prefetchInitialRetrievalContext: (
		query: string,
		searchQueries: readonly string[],
		options: RetrievalOptions,
	) => Promise<string>;
}

let root: string;
let server: Server | undefined;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-media-rerank-keep-"));
});

afterEach(() => {
	server?.closeAllConnections();
	server?.close();
	server = undefined;
	rmSync(root, { recursive: true, force: true });
});

function text(id: string): RetrievalResult {
	return { id, source: `/docs/${id}.md`, content: `chunk ${id}`, score: 1, metadata: { method: "minsync" } };
}

function media(id: string, kind: "audio" | "video" = "video"): RetrievalResult {
	return {
		id,
		source: `/media/${id}.mp4`,
		content: `${kind} file: ${id}.mp4 (direct multimodal ${kind} embedding match)`,
		score: 0.5,
		metadata: { method: "minsync", mirrorKind: "media", mediaKind: kind },
	};
}

/** A rerank endpoint that scores the documents in reverse order, so a dropped candidate is visible. */
async function reverseRerankServer(): Promise<Partial<AutoRAGAgentOptions>> {
	server = createServer((request, response) => {
		let body = "";
		request.on("data", (part) => {
			body += part;
		});
		request.on("end", () => {
			const parsed = JSON.parse(body) as { documents: string[]; top_n?: number };
			const scored = parsed.documents
				.map((document, index) => ({
					document: { text: document },
					index,
					relevance_score: index / parsed.documents.length,
				}))
				.sort((a, b) => b.relevance_score - a.relevance_score)
				.slice(0, parsed.top_n ?? parsed.documents.length);
			response.writeHead(200, { "content-type": "application/json" });
			response.end(JSON.stringify({ model: "test-rerank", results: scored }));
		});
	});
	server.listen(0, "127.0.0.1");
	await once(server, "listening");
	const address = server.address();
	const port = typeof address === "object" && address !== null ? address.port : 0;
	return {
		rerank: {
			provider: "openrouter",
			model: "test-rerank",
			apiKey: "k",
			baseUrl: `http://127.0.0.1:${port}/`,
			topN: 2,
		},
	};
}

function agentWith(extra: Partial<AutoRAGAgentOptions>): AgentInternals {
	return new AutoRAGAgent({
		searchPaths: [root],
		workspacePath: root,
		memoryPath: join(root, "memory.json"),
		minSync: { autoInstall: false },
		jikji: false,
		...extra,
	}) as unknown as AgentInternals;
}

describe("keepDirectHitsAfterRerank", () => {
	it("reranks only what has prose and keeps every direct hit, whatever the cut", async () => {
		const seen: string[][] = [];
		const out = await keepDirectHitsAfterRerank(
			[text("a"), media("m1"), text("b"), media("m2"), media("m3", "audio"), text("c")],
			async (candidates) => {
				seen.push(candidates.map((candidate) => candidate.id));
				return candidates.slice(0, 1);
			},
		);
		expect(seen).toEqual([["a", "b", "c"]]);
		expect(out.map((result) => result.id)).toEqual(["a", "m1", "m2", "m3"]);
	});

	it("returns the direct hits alone when nothing has prose, without calling the reranker", async () => {
		let called = false;
		const out = await keepDirectHitsAfterRerank([media("m1"), media("m2")], async () => {
			called = true;
			return [];
		});
		expect(called).toBe(false);
		expect(out.map((result) => result.id)).toEqual(["m1", "m2"]);
	});

	it("keeps an image with a visual mirror in the reranked pool, not among the kept direct hits", async () => {
		const mirrored: RetrievalResult = {
			...text("img"),
			metadata: { method: "minsync", mirrorKind: "image", hasVisualComplement: true },
		};
		const seen: string[][] = [];
		await keepDirectHitsAfterRerank([mirrored, media("m1")], async (candidates) => {
			seen.push(candidates.map((candidate) => candidate.id));
			return candidates;
		});
		expect(seen).toEqual([["img"]]);
	});
});

describe("reranking never drops a hit the text search did not find", () => {
	it("unified RetrievalEngine (retrieveWithDiagnostics, lite retrieve, and MCP retrieveSelected) keeps all eight media windows when the reranker cuts to two", async () => {
		const agent = new AutoRAGAgent({
			searchPaths: [root],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { autoInstall: false },
			jikji: false,
			...(await reverseRerankServer()),
		});
		const internals = agent as unknown as AgentInternals;
		const windows = Array.from({ length: 8 }, (_, index) => media(`w${index}`));
		internals.minSyncMethod = {
			isReady: () => true,
			isBinaryMissing: () => false,
			retrieve: async () => [text("a"), text("b"), text("c"), ...windows],
		};
		internals.minSyncSparseMethod = {
			isReady: () => true,
			isBinaryMissing: () => false,
			retrieve: async () => [text("a"), text("b"), text("c")],
		};

		const viaAgent = await agent.retrieveWithDiagnostics("scene");
		const viaLite = await agent.getRetrievalEngine().retrieve("scene");
		const viaMcp = await agent.getRetrievalEngine().retrieveSelected("scene", { local: true });

		for (const out of [viaAgent.results, viaLite.results, viaMcp.results]) {
			const ids = out.map((result) => result.id);
			for (const window of windows) expect(ids).toContain(window.id);
			expect(ids.filter((id) => !id.startsWith("w"))).toHaveLength(2);
		}
	});

	it("the fast-answer baseline keeps all eight media windows when the reranker cuts to two", async () => {
		const agent = agentWith(await reverseRerankServer());
		const windows = Array.from({ length: 8 }, (_, index) => media(`w${index}`));
		agent.minSyncMethod = {
			isReady: () => true,
			isBinaryMissing: () => false,
			retrieve: async () => [text("a"), text("b"), text("c"), ...windows],
		};
		agent.minSyncSparseMethod = {
			isReady: () => true,
			isBinaryMissing: () => false,
			retrieve: async () => [],
		};
		const baseline = await agent.prefetchInitialRetrievalContext("scene", ["scene"], {});
		for (const window of windows) expect(baseline).toContain(`${window.id}.mp4`);
	});
});
