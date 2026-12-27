import { randomUUID } from "node:crypto";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fauxAssistantMessage, fauxToolCall } from "@earendil-works/pi-ai";
import { registerFauxProvider } from "@earendil-works/pi-ai/compat";
import { MockBackend } from "jev-use";
import { expect, it, vi } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { EvidenceLedger } from "../../src/agent/evidence-ledger.ts";
import { DECOMPOSE_QUESTION_ID, QUERY_ROUTE_QUESTION_ID } from "../../src/agent/query-routing.ts";
import { createWebFetchTool, WEB_FETCH_TOOL_NAME } from "../../src/agent/web-fetch-tool.ts";
import { citationsRelevant } from "../helpers/citations-relevant.ts";

const url = "https://docs.google.com/document/d/fixture_17/edit";
const trackedUrl = "https://docs.google.com/document/d/fixture_17/view?usp=sharing#heading=h.example";
const clause = "The Operations Lead approves equipment quotes up to 400,000 KRW.";

function googleDoc(text: string): Response {
	return new Response(`${text}\n`, { headers: { "content-type": "text/plain; charset=utf-8" } });
}

async function withAgent(
	enabled: boolean,
	check: (
		agent: AutoRAGAgent,
		reg: ReturnType<typeof registerFauxProvider>,
		fetchImpl: ReturnType<typeof vi.fn<typeof fetch>>,
	) => Promise<void>,
): Promise<void> {
	const root = mkdtempSync(join(tmpdir(), "autorag-linked-doc-test-"));
	const reg = registerFauxProvider({ api: `faux-doc-link-${randomUUID()}`, models: [{ id: "doc-link-test" }] });
	const fetchImpl = vi.fn<typeof fetch>(async () => googleDoc(clause));
	try {
		const agent = new AutoRAGAgent({
			model: reg.getModel(),
			apiKey: randomUUID(),
			searchPaths: [],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { autoInstall: false },
			memoryEmbedder: false,
			rankingLog: false,
			webSearch: enabled ? { fetch: { fetch: fetchImpl } } : false,
			lightfind: false,
			filee: false,
			jev: {
				backend: citationsRelevant(
					new MockBackend({
						[QUERY_ROUTE_QUESTION_ID]: {
							answer: "extra",
							distribution: { local: 0.1, organize: 0.1, extra: 0.8 },
							confidence: 0.8,
						},
						[DECOMPOSE_QUESTION_ID]: { answer: 0.1 },
					}),
				),
			},
		});
		try {
			await check(agent, reg, fetchImpl);
		} finally {
			agent.stopAutoRefresh();
		}
	} finally {
		reg.unregister();
		rmSync(root, { recursive: true, force: true });
	}
}

it("follows a Google Docs link via web_fetch without adding a separate tool and cites the canonical URL", async () => {
	await withAgent(true, async (agent, reg, fetchImpl) => {
		const excerpt = `Quote received. Approval policy: ${trackedUrl}`;
		const mail = "/mailcrawl/fixture/chunks/message-1";
		const search = vi.spyOn(agent, "searchAllDocuments").mockResolvedValue({
			results: [{ id: "mail-1", source: mail, content: excerpt, score: 1, metadata: {} }],
			diagnostics: [],
		});
		const registeredToolNames = (
			(agent as unknown as { innerAgent: { state: { tools: { name: string }[] } } }).innerAgent.state.tools ?? []
		).map((t) => t.name);
		expect(registeredToolNames).toContain(WEB_FETCH_TOOL_NAME);
		expect(registeredToolNames).not.toContain("read_google_doc");
		reg.setResponses([
			fauxAssistantMessage([fauxToolCall("search_all_documents", { query: "equipment quote" })], {
				stopReason: "toolUse",
			}),
			(context) => {
				const observed = JSON.stringify(
					[...context.messages]
						.reverse()
						.find((m) => m.role === "toolResult" && m.toolName === "search_all_documents"),
				);
				expect(observed).toContain(trackedUrl);
				expect(observed).not.toContain(clause);
				expect(fetchImpl).not.toHaveBeenCalled();
				return fauxAssistantMessage([fauxToolCall(WEB_FETCH_TOOL_NAME, { url: trackedUrl })], {
					stopReason: "toolUse",
				});
			},
			(context) => {
				const observed = JSON.stringify(
					[...context.messages]
						.reverse()
						.find((m) => m.role === "toolResult" && m.toolName === WEB_FETCH_TOOL_NAME),
				);
				expect(observed).toContain(clause);
				expect(observed).toContain(url);
				expect(observed).toContain("[e2]");
				return fauxAssistantMessage(`${clause} [e2]`);
			},
		]);

		const result = await agent.searchDocuments("Who can approve the equipment quote from my mail?");
		expect(search).toHaveBeenCalledOnce();
		expect(fetchImpl).toHaveBeenCalledOnce();
		expect(result.answer).toContain("Operations Lead");
		expect(result.results).toHaveLength(1);
		expect(result.results[0]?.source).toBe(url);
		expect(result.results[0]?.evidence).toEqual(
			expect.arrayContaining([expect.objectContaining({ excerpt: expect.stringContaining(clause) })]),
		);
	});
});

it("does not advertise web_fetch when web search is disabled", async () => {
	await withAgent(false, async (agent, reg, fetchImpl) => {
		reg.setResponses([
			(context) => {
				expect(context).not.toMatchObject({
					tools: expect.arrayContaining([expect.objectContaining({ name: WEB_FETCH_TOOL_NAME })]),
				});
				expect(context).toMatchObject({
					tools: expect.arrayContaining([expect.objectContaining({ name: "search_all_documents" })]),
				});
				return fauxAssistantMessage("No document was opened.");
			},
		]);
		await agent.searchDocuments("Read the linked approval policy.");
		expect(fetchImpl).not.toHaveBeenCalled();
	});
});

it("checks access on every read without recording failed reads or exposing a provider error body", async () => {
	const ledger = new EvidenceLedger();
	const opaque = randomUUID();
	const fetchImpl = vi
		.fn<typeof fetch>()
		.mockResolvedValueOnce(googleDoc(clause))
		.mockResolvedValueOnce(new Response(opaque, { status: 403 }));
	const tool = createWebFetchTool({ fetch: fetchImpl }, ledger);

	const found = await tool.execute("approved", { url });
	expect(found.details).toMatchObject({
		method: WEB_FETCH_TOOL_NAME,
		finalUrl: url,
		fetchMethod: "google-docs",
		available: true,
	});
	expect(ledger.lookup("e1", { allowLocalFiles: false })).toEqual([
		expect.objectContaining({ source: url, content: clause }),
	]);
	expect(ledger.takeUnsaved()).toHaveLength(1);

	const denied = await tool.execute("denied", { url });
	expect(denied.details).toMatchObject({
		method: WEB_FETCH_TOOL_NAME,
		finalUrl: url,
		fetchMethod: "failed",
		available: false,
	});
	expect(fetchImpl).toHaveBeenCalledTimes(2);
	expect(JSON.stringify(denied)).not.toContain(opaque);
	expect(new Headers(fetchImpl.mock.calls[0]?.[1]?.headers).has("authorization")).toBe(false);
	expect(ledger.takeUnsaved()).toEqual([]);
});

it("never records evidence from a cancelled read", async () => {
	const ledger = new EvidenceLedger();
	const controller = new AbortController();
	const fetchImpl = vi.fn<typeof fetch>(async (_input, options) => {
		expect(options?.signal?.aborted).toBe(false);
		controller.abort();
		expect(options?.signal?.aborted).toBe(true);
		return googleDoc(clause);
	});
	const tool = createWebFetchTool({ fetch: fetchImpl }, ledger);
	const result = await tool.execute("abort", { url }, controller.signal);
	expect(result.details).toMatchObject({
		method: WEB_FETCH_TOOL_NAME,
		fetchMethod: "failed",
		available: false,
	});
	expect(fetchImpl).toHaveBeenCalledOnce();
	expect(ledger.takeUnsaved()).toEqual([]);
});
