import { randomUUID } from "node:crypto";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fauxAssistantMessage } from "@earendil-works/pi-ai";
import { registerFauxProvider } from "@earendil-works/pi-ai/compat";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent, type AutoRAGAgentOptions } from "../../src/agent/agent.ts";
import type { EvidenceLedger } from "../../src/agent/evidence-ledger.ts";
import type { MultiVectorMethod } from "../../src/retrieval/multivector.ts";
import type { RetrievalOptions, RetrievalResult } from "../../src/retrieval/types.ts";
import { baselineJev } from "../helpers/baseline-jev.ts";

interface Internals {
	minSyncMethod: unknown;
	routingDiagnostics: { code: string; source?: string; message: string }[];
	evidenceLedger: EvidenceLedger;
	multiVectorVisualContent: { type: string; data?: string }[];
	prefetchInitialRetrievalContext(query: string, queries: string[], options: RetrievalOptions): Promise<string>;
}

let root: string;
const agents: AutoRAGAgent[] = [];
beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-multivector-agent-"));
	mkdirSync(join(root, "multivector"));
	writeFileSync(join(root, "multivector", "__init__.py"), "");
	const png = Buffer.from(
		"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl6aQAAAABJRU5ErkJggg==",
		"base64",
	);
	for (const page of [1, 2]) writeFileSync(join(root, `page-${page}.png`), png);
	writeFileSync(join(root, "paper.pdf"), "%PDF-1.7\n");
	const results: RetrievalResult[] = [1, 2].map((page) => ({
		id: `page-${page}`,
		source: join(root, "paper.pdf"),
		content: "",
		score: 1 / page,
		metadata: {
			pageStart: page,
			pageEnd: page,
			image_path: join(root, `page-${page}.png`),
			mirrorKind: "image",
			hasVisualComplement: false,
		},
	}));
	writeFileSync(
		join(root, "multivector", "__main__.py"),
		`import json,sys\nfrom pathlib import Path\nresults=json.loads(${JSON.stringify(JSON.stringify(results))})\nfor line in sys.stdin:\n r=json.loads(line)\n with Path('requests.jsonl').open('a') as f: f.write(json.dumps(r)+'\\n')\n if r.get('query')=='fail': out={'error':{'type':'RuntimeError','message':'missing visual index /real/pages/index.npz'}}\n elif r['op']=='search': out={'result':{'results':results}}\n else: out={'result':{'items':2}}\n print(json.dumps({'id':r['id'],**out}),flush=True)\n`,
	);
});
afterEach(async () => {
	for (const agent of agents.splice(0))
		await (agent.getMethodRegistry().get("multivector") as MultiVectorMethod | undefined)?.close();
	rmSync(root, { recursive: true, force: true });
});

function make(enabled = true, extra: Partial<AutoRAGAgentOptions> = {}): AutoRAGAgent {
	const agent = new AutoRAGAgent({
		searchPaths: [root],
		workspacePath: join(root, "agent"),
		memoryPath: join(root, "memory.json"),
		memoryEmbedder: false,
		minSync: { autoInstall: false },
		everything: false,
		fsearch: false,
		webSearch: false,
		multiVector: enabled
			? {
					python: "python3",
					workspace: root,
					config: "config.json",
					refreshIndex: "local-pages",
					attachImages: true,
				}
			: false,
		...extra,
	});
	agents.push(agent);
	return agent;
}

function internals(agent: AutoRAGAgent): Internals {
	const instance = agent as unknown as Internals;
	instance.minSyncMethod = { isReady: () => true, isBinaryMissing: () => false, retrieve: async () => [] };
	return instance;
}

describe("multi-vector shared Agent integration", () => {
	it("waits for real page bytes before the first model request even when a parsed mirror exists", async () => {
		mkdirSync(join(root, "agent", ".autorag", "minsync", "files"), { recursive: true });
		const registration = registerFauxProvider({
			api: `faux-multivector-${randomUUID()}`,
			models: [{ id: "vision", input: ["text", "image"] }],
		});
		const counts: number[] = [];
		registration.setResponses(
			[1, 2].map(() => (context) => {
				const user = [...context.messages].reverse().find((message) => message.role === "user");
				counts.push(
					user !== undefined && Array.isArray(user.content)
						? user.content.filter((part) => part.type === "image").length
						: 0,
				);
				return fauxAssistantMessage("Evidence [e1] [e2].", { stopReason: "stop" });
			}),
		);
		try {
			const agent = make(true, { model: registration.getModel(), jev: baselineJev() });
			internals(agent);
			const response = await agent.searchDocuments("q");
			expect(counts[0]).toBe(2);
			expect(
				response.results.flatMap((result) => result.evidence.map((evidence) => evidence.pageStart)).sort(),
			).toEqual([1, 2]);
		} finally {
			registration.unregister();
		}
	});

	it("is disabled by default and registers in the common retrieval engine only with opt-in", async () => {
		expect(make(false).getMethodRegistry().get("multivector")).toBeUndefined();
		const agent = make();
		const results = await agent
			.getRetrievalEngine()
			.retrieveSelected("q", { methods: ["multivector"] }, { topK: 2, rerank: false });
		expect(results.results).toHaveLength(2);
		expect(results.results.map((hit) => hit.metadata.pageStart)).toEqual([1, 2]);
	});

	it("supplies distinct visual pages to the first-answer ledger and opt-in pixel context", async () => {
		const instance = internals(make());
		const context = await instance.prefetchInitialRetrievalContext("q", ["q"], {});
		const ids = [...new Set([...context.matchAll(/\[(e\d+)\]/gu)].map((match) => match[1]))];
		expect(ids).toHaveLength(2);
		const pages = ids.flatMap((id) =>
			instance.evidenceLedger.lookup(id, { allowLocalFiles: true }).map((entry) => entry.pageStart),
		);
		expect(pages.sort()).toEqual([1, 2]);
		expect(instance.multiVectorVisualContent.filter((part) => part.type === "image")).toHaveLength(2);
	});

	it("retains healthy evidence and reports the underlying multi-vector failure", async () => {
		const instance = internals(make());
		instance.minSyncMethod = {
			isReady: () => true,
			isBinaryMissing: () => false,
			retrieve: async () => [
				{
					id: "healthy",
					source: join(root, "paper.pdf"),
					content: "healthy Hybrid evidence",
					score: 1,
					metadata: {},
				},
			],
		};
		const context = await instance.prefetchInitialRetrievalContext("fail", ["fail"], {});
		expect(context).toContain("healthy Hybrid evidence");
		expect(instance.routingDiagnostics).toEqual(
			expect.arrayContaining([expect.objectContaining({ code: "retrieval-method-failed", source: "multivector" })]),
		);
		expect(instance.routingDiagnostics.find((item) => item.source === "multivector")?.message).toContain(
			"/real/pages/index.npz",
		);
	});

	it("updates the explicitly configured backend during refresh without searching or invoking MinSync", async () => {
		const agent = make();
		const result = await agent.refresh(true, { methods: ["multivector"] });
		expect(result.multiVector).toMatchObject({ items: 2 });
		const requests = readFileSync(join(root, "requests.jsonl"), "utf8")
			.trim()
			.split("\n")
			.map((line) => JSON.parse(line));
		expect(requests).toMatchObject([{ op: "refresh", request: { name: "local-pages", paths: [root], force: true } }]);
	});
	it("disposes the Agent's warm worker through the public lifecycle", async () => {
		const agent = make();
		const backend = agent.getMethodRegistry().get("multivector") as MultiVectorMethod;
		await backend.retrieve("q");
		await agent.dispose();
		await expect(backend.retrieve("q")).rejects.toThrow("closed");
	});
	it("refreshes configured index batches through the Agent without a legacy single-index name", async () => {
		const agent = make(true, {
			multiVector: {
				python: "python3",
				workspace: root,
				config: "config.json",
				refreshIndexes: ["text", "visual32"],
			},
		});
		await agent.refresh(false, { methods: ["multivector"] });
		const request = JSON.parse(readFileSync(join(root, "requests.jsonl"), "utf8"));
		expect(request).toMatchObject({
			op: "refresh",
			request: { names: ["text", "visual32"], paths: [root], force: false },
		});
	});
	it("assesses the original question once while prefetching its decomposed queries", async () => {
		const agent = make(true, {
			multiVector: { python: "python3", workspace: root, config: "config.json", progressive: true },
		});
		const parts = ["2023 revenue", "2024 revenue"];
		const query = "Compare 2023 and 2024 revenue";
		const textQueries: string[] = [];
		const worker = join(root, "multivector", "__main__.py");
		writeFileSync(worker, readFileSync(worker, "utf8").replace("r['op']=='search'", "r['op']=='search_progressive'"));
		const instance = internals(agent);
		instance.minSyncMethod = {
			isReady: () => true,
			isBinaryMissing: () => false,
			retrieve: async (value: string) => {
				textQueries.push(value);
				return [];
			},
		};
		await instance.prefetchInitialRetrievalContext(query, parts, {});
		const requests = readFileSync(join(root, "requests.jsonl"), "utf8")
			.trim()
			.split("\n")
			.map((line) => JSON.parse(line));
		expect(requests).toEqual([expect.objectContaining({ op: "search_progressive", query })]);
		expect(textQueries).toEqual(parts);
	});
	it("waits for a progressive assessment before drafting even when page images are disabled", async () => {
		mkdirSync(join(root, "agent", ".autorag", "minsync", "files"), { recursive: true });
		const assessment = {
			selectedK: 128,
			stopReason: "stages_exhausted",
			sufficient: false,
			requirements: [{ id: "r1", requirement: "trend", requires_visual: true }],
			unresolved: ["r1"],
			assessments: [],
		};
		const worker = join(root, "multivector", "__main__.py");
		writeFileSync(
			worker,
			readFileSync(worker, "utf8")
				.replace(
					"for line in sys.stdin:",
					`for hit in results: hit['metadata']['progressiveAssessment']=json.loads(${JSON.stringify(JSON.stringify(assessment))})\nfor line in sys.stdin:`,
				)
				.replaceAll("r['op']=='search'", "r['op'] in ['search','search_progressive']"),
		);
		const registration = registerFauxProvider({
			api: `faux-progressive-${randomUUID()}`,
			models: [{ id: "text", input: ["text"] }],
		});
		const captured: unknown[] = [];
		registration.setResponses(
			[1, 2].map(() => (context) => {
				const lastUser = [...context.messages].reverse().find((message) => message.role === "user");
				const parts = lastUser !== undefined && Array.isArray(lastUser.content) ? lastUser.content : [];
				const notes = parts
					.filter(
						(part) => part.type === "text" && part.text.startsWith('{"kind":"retrieval_progressive_assessment"'),
					)
					.map((part) => (part.type === "text" ? JSON.parse(part.text) : null));
				captured.push(notes);
				return fauxAssistantMessage("Evidence [e1].", { stopReason: "stop" });
			}),
		);
		try {
			const agent = make(true, {
				model: registration.getModel(),
				jev: baselineJev(),
				multiVector: {
					python: "python3",
					workspace: root,
					config: "config.json",
					progressive: true,
					attachImages: false,
				},
			});
			internals(agent).minSyncMethod = {
				isReady: () => true,
				isBinaryMissing: () => false,
				retrieve: async () =>
					[1, 2].map((page) => ({
						id: `hybrid-${page}`,
						source: join(root, "paper.pdf"),
						content: "",
						score: 1,
						metadata: { pageStart: page, pageEnd: page, mirrorKind: "image" },
					})),
			};
			await agent.searchDocuments("q");
			expect(captured[0]).toEqual([
				expect.objectContaining({ kind: "retrieval_progressive_assessment", assessment }),
			]);
		} finally {
			registration.unregister();
		}
	});
});
