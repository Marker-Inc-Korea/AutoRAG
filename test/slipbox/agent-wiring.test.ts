import { randomUUID } from "node:crypto";
import { once } from "node:events";
import { existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import {
	type Context,
	type FauxProviderRegistration,
	type FauxResponseStep,
	fauxAssistantMessage,
} from "@earendil-works/pi-ai";
import { registerFauxProvider } from "@earendil-works/pi-ai/compat";
import type { JevBackend } from "jev-use";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AutoRAGAgent, type AutoRAGAgentOptions } from "../../src/agent/agent.ts";
import { datasourceQuestionId, QUERY_ROUTE_QUESTION_ID, type QueryRoute } from "../../src/agent/query-routing.ts";
import { SEARCH_MINSYNC_DOCUMENTS_TOOL_NAME } from "../../src/agent/search-minsync-tool.ts";
import type { DatasourceSkill } from "../../src/datasource/types.ts";
import { RankingLogStore, rankingLogPath } from "../../src/memory/ranking-log.ts";
import type { RetrievalResult } from "../../src/retrieval/types.ts";
import { MANAGE_SLIPBOX_MEMO_TOOL_NAME } from "../../src/slipbox/memo-tool.ts";
import { type SlipboxError, slipboxPath } from "../../src/slipbox/store.ts";
import { BaselineDecisionBackend } from "../helpers/baseline-jev.ts";

const QUESTION = "what is the budget?";
const REASON = "Contract and chat agree on the budget.";
const SLACK = "/slack/default/chunks/C1-10-000001";

let root: string;
let docs: string;
let pdf: string;
let note: string;
let memoryPath: string;
let registrations: FauxProviderRegistration[];
let localResults: RetrievalResult[];

beforeEach(() => {
	root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-slipbox-wiring-")));
	docs = join(root, "docs");
	mkdirSync(join(docs, "contracts"), { recursive: true });
	pdf = join(docs, "contracts", "sla.pdf");
	note = join(docs, "note.md");
	writeFileSync(pdf, "pdf");
	writeFileSync(note, "# Budget\nplan");
	memoryPath = join(root, "memory.json");
	registrations = [];
	localResults = [
		hit(pdf, "page four", { pageStart: 4, pageEnd: 5 }),
		hit(pdf, "page nine", { pageStart: 9, pageEnd: 9 }),
		hit(note, "plan", { section: "Budget, 50%" }),
	];
});

afterEach(() => {
	vi.restoreAllMocks();
	for (const registration of registrations) registration.unregister();
	rmSync(root, { recursive: true, force: true });
});

function hit(source: string, content: string, metadata: Record<string, unknown> = {}): RetrievalResult {
	return { id: `${source}:${content}`, source, content, score: 1, metadata };
}

function faux(...responses: FauxResponseStep[]) {
	const registration = registerFauxProvider({ api: `faux-${randomUUID()}`, models: [{ id: "faux-model" }] });
	registration.setResponses(responses);
	registrations.push(registration);
	return registration;
}

function promptText(context: Context): string {
	return context.messages
		.flatMap((message) =>
			message.role !== "user"
				? []
				: typeof message.content === "string"
					? [message.content]
					: message.content.map((part) => (part.type === "text" ? part.text : "")),
		)
		.join("\n");
}

function reply(text: string) {
	return fauxAssistantMessage(text, { stopReason: "stop" });
}

function citing(cited: readonly string[], prompts: string[] = []): FauxResponseStep[] {
	return [
		(context) => {
			prompts.push(promptText(context));
			return reply("Draft.");
		},
		(context) => {
			const rows = promptText(context).split("\n");
			const ids = cited.map((content) => {
				const body = rows.indexOf(content);
				const header = rows
					.slice(0, body)
					.reverse()
					.find((row) => /^\[e\d+\] /u.test(row));
				return /^\[(e\d+)\]/u.exec(header ?? "")?.[1] ?? "missing";
			});
			return reply(`Answer.${ids.map((id, index) => ` Claim ${index} [${id}].`).join("")}`);
		},
	];
}

const ALL_CITED = ["page four", "page nine", "plan", "chat"];

function jev(route: QueryRoute = "local"): JevBackend {
	const baseline = new BaselineDecisionBackend();
	return {
		name: "slipbox-test",
		async judge(request) {
			const outcome = await baseline.judge(request);
			return {
				...outcome,
				answers: request.questions.map((question, index) => {
					if (question.id === datasourceQuestionId("slack")) return { answer: 1 };
					if (question.id === QUERY_ROUTE_QUESTION_ID)
						return { answer: route, distribution: { [route]: 1 }, confidence: 1 };
					return outcome.answers[index] ?? { answer: 0 };
				}),
			};
		},
	};
}

const slack: DatasourceSkill = {
	describe: () => ({
		name: "slack",
		type: "chat",
		description: "chat",
		capabilities: ["keyword"],
		status: "active",
		datasourceId: "slack",
		tags: ["slack"],
	}),
	polling: () => ({ mode: "none" }),
	skillManifest: () => ({ name: "datasource-slack", description: "Search slack.", content: "# slack" }),
	index: async () => ({
		ok: true,
		instanceId: "default",
		skill: "slack",
		chunkCount: 1,
		indexedAt: 1,
		diagnostics: [],
	}),
	retrievalMethods: () => [
		{
			describe: () => ({
				name: "slack.keyword",
				type: "bm25",
				description: "chat",
				status: "active",
				capabilities: ["keyword"],
				datasourceId: "slack",
			}),
			retrieve: async () => [hit(SLACK, "chat", { channelId: "C1" })],
		},
	],
	describeSources: () => [],
};

type Seams = {
	minSyncMethod: unknown;
	tools: AgentTool[];
	interactive: { run: Promise<void> | undefined };
	handleInteractiveKey(key: string): boolean;
};

function agentWith(registration: FauxProviderRegistration, options: Partial<AutoRAGAgentOptions> = {}) {
	const agent = new AutoRAGAgent({
		searchPaths: [docs],
		memoryPath,
		workspacePath: root,
		minSync: { autoInstall: false },
		lightfind: false,
		memoryEmbedder: false,
		persistPiSessions: false,
		jev: { backend: jev() },
		datasourceSkills: [slack],
		model: registration.getModel(),
		slipbox: true,
		...options,
	});
	const seams = agent as unknown as Seams;
	seams.minSyncMethod = {
		isReady: () => true,
		isBinaryMissing: () => false,
		retrieve: async () => localResults,
	};
	return { agent, seams };
}

function withDb<T>(read: (db: DatabaseSync) => T): T {
	const db = new DatabaseSync(slipboxPath(memoryPath));
	try {
		return read(db);
	} finally {
		db.close();
	}
}

const column = (sql: string): unknown[] =>
	withDb((db) =>
		db
			.prepare(sql)
			.all()
			.map((row) => Object.values(row)[0]),
	);
const reasons = () => column("SELECT reason FROM links ORDER BY id");
const uses = () => column("SELECT source FROM uses ORDER BY source");
const codes = (response: { diagnostics?: readonly { code: string }[] }) =>
	(response.diagnostics ?? []).map((diagnostic) => diagnostic.code);
const linkLines = (text: string) => text.split("\n").filter((line) => /^(?:linked|cut|candidate) #\d+/u.test(line));

async function record(cited: readonly string[] = ALL_CITED): Promise<void> {
	await agentWith(faux(...citing(cited), reply(REASON))).agent.searchDocuments(QUESTION);
}

async function localSearch(options: Partial<AutoRAGAgentOptions> = {}): Promise<string> {
	const { seams } = agentWith(faux(), options);
	const tool = seams.tools.find((entry) => entry.name === SEARCH_MINSYNC_DOCUMENTS_TOOL_NAME);
	const outcome = await tool?.execute("call", { query: "budget" } as never);
	return (outcome?.content ?? []).map((part) => (part.type === "text" ? part.text : "")).join("\n");
}

function memoTool(options: Partial<AutoRAGAgentOptions> = {}): AgentTool | undefined {
	return agentWith(faux(), options).seams.tools.find((entry) => entry.name === MANAGE_SLIPBOX_MEMO_TOOL_NAME);
}

async function reversingReranker() {
	const server = createServer((request, response) => {
		let body = "";
		request.on("data", (chunk) => {
			body += chunk;
		});
		request.on("end", () => {
			requests.push(body);
			const { documents } = JSON.parse(body) as { documents: string[] };
			const results = documents
				.map((text, index) => ({ document: { text }, index, relevance_score: (index + 1) / documents.length }))
				.reverse();
			response.writeHead(200, { "content-type": "application/json" });
			response.end(JSON.stringify({ model: "test-rerank", results }));
		});
	});
	const requests: string[] = [];
	server.listen(0, "127.0.0.1");
	await once(server, "listening");
	const address = server.address();
	const port = typeof address === "object" && address !== null ? address.port : 0;
	return {
		requests,
		rerank: { provider: "openrouter", model: "test-rerank", apiKey: "k", baseUrl: `http://127.0.0.1:${port}/` },
		close: () => {
			server.closeAllConnections();
			server.close();
		},
	};
}

describe("slipbox recording", () => {
	it("records the final citations as one run and one candidate link, one address per cited chunk", async () => {
		const decomposition = faux();
		const session = faux(...citing(ALL_CITED), reply(REASON));
		const { agent } = agentWith(session, { queryDecomposition: { model: decomposition.getModel() } });

		const response = await agent.searchDocuments(QUESTION);

		expect(uses()).toEqual(
			[`${pdf}#page=4`, `${pdf}#page=9`, `${note}#section=${encodeURIComponent("Budget, 50%")}`, SLACK].sort(),
		);
		expect(column("SELECT COUNT(*) FROM runs")).toEqual([1]);
		expect(column("SELECT status FROM links")).toEqual(["candidate"]);
		expect(reasons()).toEqual([REASON]);
		expect(session.state.callCount).toBe(3);
		expect(decomposition.state.callCount).toBe(0);
		expect(codes(response)).not.toContain("slipbox-record-failed");
	});

	it("sends the question, the final answer and the existing reasons to the reason call", async () => {
		await record();
		const prompts: string[] = [];
		const session = faux(...citing(ALL_CITED), (context) => {
			prompts.push(promptText(context));
			return reply(REASON);
		});

		const response = await agentWith(session).agent.searchDocuments(QUESTION);

		expect(prompts[0]).toContain(JSON.stringify(QUESTION));
		expect(prompts[0]).toContain(JSON.stringify(response.answer));
		expect(prompts[0]).toContain(JSON.stringify([REASON]));
		expect(reasons()).toEqual([REASON]);
	});

	it("keeps the answer and records the question when the reason call fails or is empty", async () => {
		const failing = faux(...citing(["page four", "chat"]), fauxAssistantMessage("", { stopReason: "error" }));
		const failed = await agentWith(failing).agent.searchDocuments(QUESTION);
		const empty = await agentWith(faux(...citing(["page nine", "chat"]), reply(" \n"))).agent.searchDocuments(
			QUESTION,
		);

		expect(failed.results).toHaveLength(2);
		expect(codes(failed)).toContain("slipbox-record-failed");
		expect(codes(empty)).not.toContain("slipbox-record-failed");
		expect(reasons()).toEqual([QUESTION, QUESTION]);
	});

	function hangingReason() {
		let entered = (): void => {};
		const started = new Promise<void>((resolve) => {
			entered = resolve;
		});
		const step: FauxResponseStep = async (_context, options) => {
			entered();
			await new Promise<void>((resolve) => {
				options?.signal?.addEventListener("abort", () => resolve(), { once: true });
			});
			return reply(REASON);
		};
		return { step, started };
	}

	it.each(["escape", "abort"] as const)("stops the reason call on %s and still records the question", async (how) => {
		vi.spyOn(AbortSignal, "timeout").mockReturnValue(new AbortController().signal);
		const { step, started } = hangingReason();
		const { agent, seams } = agentWith(faux(...citing(ALL_CITED), step));

		const search = agent.searchDocuments(QUESTION);
		await started;
		if (how === "abort") agent.abort();
		else {
			seams.interactive.run = search.then(() => undefined);
			expect(seams.handleInteractiveKey("interrupt")).toBe(true);
		}
		const response = await search;

		expect(response.results.length).toBeGreaterThan(0);
		expect(codes(response)).not.toContain("slipbox-record-failed");
		expect(reasons()).toEqual([QUESTION]);
	});

	it("gives up on the reason call at its deadline and records the question", async () => {
		const deadline = new AbortController();
		const timeout = vi.spyOn(AbortSignal, "timeout").mockReturnValue(deadline.signal);
		const { step, started } = hangingReason();
		const search = agentWith(faux(...citing(ALL_CITED), step)).agent.searchDocuments(QUESTION);
		await started;
		deadline.abort();

		expect(codes(await search)).toContain("slipbox-record-failed");
		expect(timeout).toHaveBeenCalledWith(15_000);
		expect(reasons()).toEqual([QUESTION]);
	});

	it("makes no reason call for a single source", async () => {
		const session = faux(...citing(["chat"]));
		await agentWith(session).agent.searchDocuments(QUESTION);

		expect(session.state.callCount).toBe(2);
		expect(uses()).toEqual([SLACK]);
		expect(reasons()).toEqual([]);
	});

	it("makes no reason call when a confirmed link covers the sources", async () => {
		await record();
		withDb((db) => db.exec("UPDATE links SET status = 'confirmed'"));
		const session = faux(...citing(ALL_CITED));
		await agentWith(session).agent.searchDocuments(QUESTION);

		expect(session.state.callCount).toBe(2);
		expect(column("SELECT last_run FROM links")).toEqual([2]);
	});

	it("records a cited web page together with a local file", async () => {
		const url = "https://example.com/sla#page=3";
		localResults = [...localResults, hit(url, "web page")];
		await record(["page four", "web page"]);

		expect(uses()).toEqual([`${pdf}#page=4`, url].sort());
	});

	it.each([
		["an answer without citations", "local", [reply("Draft."), reply("Nothing found.")]],
		["an isolated extra turn", "extra", [reply("Done.")]],
	] as const)("records nothing for %s", async (_name, route, steps) => {
		await agentWith(faux(...steps), { jev: { backend: jev(route) } }).agent.searchDocuments(QUESTION);

		expect(existsSync(slipboxPath(memoryPath))).toBe(false);
	});

	it("keeps the answer and reports warnings when the database cannot be used", async () => {
		mkdirSync(slipboxPath(memoryPath));
		const response = await agentWith(faux(...citing(ALL_CITED))).agent.searchDocuments(QUESTION);

		expect(response.results.length).toBeGreaterThan(0);
		const slipbox = response.diagnostics?.filter((diagnostic) => diagnostic.source === "slipbox") ?? [];
		expect(new Set(slipbox.map((diagnostic) => diagnostic.code))).toEqual(
			new Set(["retrieval-method-failed", "slipbox-record-failed"]),
		);
		expect(slipbox.every((diagnostic) => diagnostic.severity === "warning")).toBe(true);
	});
});

describe("slipbox lines in search output", () => {
	it("shows a link once across the local and datasource results of the first search", async () => {
		await record();
		const prompts: string[] = [];
		await agentWith(faux(...citing(ALL_CITED, prompts), reply(REASON))).agent.searchDocuments(QUESTION);

		expect(linkLines(prompts[0] ?? "")).toHaveLength(1);
		expect(linkLines(prompts[0] ?? "")[0]).toContain(REASON);
	});

	it("shows each link once after reranking and keeps it out of the rerank request and the ranking log", async () => {
		await record();
		await record(["page nine", "plan"]);
		const server = await reversingReranker();
		try {
			const prompts: string[] = [];
			const { agent } = agentWith(faux(...citing(ALL_CITED, prompts), reply(REASON)), { rerank: server.rerank });
			await agent.searchDocuments(QUESTION);

			expect(linkLines(prompts[0] ?? "")).toHaveLength(2);
			expect(server.requests).toHaveLength(1);
			expect(server.requests.join()).not.toContain(REASON);
			const log = new RankingLogStore(rankingLogPath(memoryPath));
			try {
				const runs = log.list().runs;
				expect(runs).toHaveLength(3);
				expect(JSON.stringify(runs)).not.toContain(REASON);
			} finally {
				log.close();
			}
		} finally {
			server.close();
		}
	});

	it("attaches lines to the local search tool and to engine results", async () => {
		await record();

		expect(linkLines(await localSearch())).toHaveLength(1);
		const { results } = await agentWith(faux())
			.agent.getRetrievalEngine()
			.retrieveSelected("budget", { datasourceIds: ["slack"], local: false });
		expect(results[0]?.metadata.slipbox).toHaveLength(1);
	});

	it("changes nothing and creates no database when slipbox is off", async () => {
		expect(memoTool({ slipbox: false })).toBeUndefined();
		const session = faux(...citing(ALL_CITED));
		await agentWith(session, { slipbox: false }).agent.searchDocuments(QUESTION);
		expect(session.state.callCount).toBe(2);
		expect(existsSync(slipboxPath(memoryPath))).toBe(false);

		await record();
		expect(linkLines(await localSearch({ slipbox: false }))).toEqual([]);
		expect(await localSearch({ slipbox: undefined })).toBe(await localSearch({ slipbox: false }));
	});
});

describe("manage_slipbox_memo", () => {
	it("always owns its name, so a caller tool with that name is dropped", () => {
		const impostor = { name: MANAGE_SLIPBOX_MEMO_TOOL_NAME, label: "impostor" } as AgentTool;
		expect(memoTool({ slipbox: false, tools: [impostor] })).toBeUndefined();
		expect(memoTool({ tools: [impostor] })?.label).not.toBe("impostor");
	});

	it("confirms and cuts the candidate an answer recorded, and shows the blocking link when refused", async () => {
		await record(["page four", "chat"]);
		const tool = memoTool();
		const act = async (params: Record<string, unknown>) => {
			const outcome = await tool?.execute("call", params as never);
			const part = outcome?.content[0];
			return JSON.parse(part?.type === "text" ? part.text : "null");
		};
		const members = [`${pdf}#page=4`, SLACK];

		expect(await act({ action: "update", id: 1, members, reason: REASON })).toMatchObject({
			link: { id: 1, status: "confirmed" },
		});
		expect(linkLines(await localSearch())[0]).toMatch(/^linked #1/u);
		await act({ action: "delete", id: 1, reason: "unrelated" });
		expect(linkLines(await localSearch())[0]).toMatch(/^cut #1/u);

		const refused = await act({ action: "create", members, reason: REASON }).catch((error: Error) => error);
		expect((refused.cause as SlipboxError).code).toBe("slipbox-link-suppressed");
		const [head, link] = refused.message.split("\n");
		expect(head.startsWith("slipbox-link-suppressed")).toBe(true);
		expect(JSON.parse(link)).toMatchObject({ id: 1, status: "cut", reason: "unrelated" });
	});
});

describe("slipbox line visibility", () => {
	beforeEach(async () => {
		await record(["page four", "plan", "chat"]);
		localResults = [hit(note, "plan", { section: "Budget, 50%" })];
		expect(linkLines(await localSearch())).toHaveLength(1);
	});

	it.each([
		["a file", () => pdf],
		["a folder", () => join(docs, "contracts")],
		["a glob", () => "**/*.pdf"],
		[
			"a symlink to the folder",
			() => {
				const alias = join(root, "alias");
				symlinkSync(join(docs, "contracts"), alias);
				return alias;
			},
		],
	])("hides a link whose member is excluded by %s, and keeps the record", async (_name, entry) => {
		expect(linkLines(await localSearch({ excludePaths: [entry()] }))).toEqual([]);
		expect(reasons()).toEqual([REASON]);
	});

	it("hides a link with a member of a datasource that is not configured", async () => {
		expect(linkLines(await localSearch({ datasourceSkills: [] }))).toEqual([]);
	});

	it("hides a link with a local member outside the search folders", async () => {
		const other = join(root, "other");
		mkdirSync(other);
		expect(linkLines(await localSearch({ searchPaths: [other] }))).toEqual([]);
	});
});
