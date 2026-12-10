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
import { createGoogleDocsReadTool, READ_GOOGLE_DOC_TOOL_NAME } from "../../src/agent/google-docs-tool.ts";
import {
	DECOMPOSE_QUESTION_ID,
	FOLLOW_UP_QUESTION_ID,
	QUERY_ROUTE_QUESTION_ID,
} from "../../src/agent/query-routing.ts";
import { citationsRelevant } from "../helpers/citations-relevant.ts";

const url = "https://docs.google.com/document/d/fixture_17/edit";
const trackedUrl = `${url}?usp=sharing#heading=h.example`;
const clause = "The Operations Lead approves equipment quotes up to 400,000 KRW.";

function googleDoc(text: string): Response {
	return Response.json({
		documentId: "fixture_17",
		title: "Synthetic approval policy",
		body: { content: [{ paragraph: { elements: [{ textRun: { content: text } }] } }] },
	});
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
			webSearch: false,
			lightfind: false,
			filee: false,
			...(enabled ? { googleDocs: { getAccessToken: randomUUID, fetchImpl } } : {}),
			jev: {
				backend: citationsRelevant(
					new MockBackend({
						[QUERY_ROUTE_QUESTION_ID]: {
							answer: "extra",
							distribution: { local: 0.1, organize: 0.1, extra: 0.8 },
							confidence: 0.8,
						},
						[DECOMPOSE_QUESTION_ID]: { answer: 0.1 },
						[FOLLOW_UP_QUESTION_ID]: { answer: 0.1 },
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

it("follows a link from the registered mail search response and cites the Google Docs text", async () => {
	await withAgent(true, async (agent, reg, fetchImpl) => {
		const excerpt = `Quote received. Approval policy: ${trackedUrl}`;
		const mail = "/mailcrawl/fixture/chunks/message-1";
		const search = vi.spyOn(agent, "searchAllDocuments").mockResolvedValue({
			results: [{ id: "mail-1", source: mail, content: excerpt, score: 1, metadata: {} }],
			diagnostics: [],
		});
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
				return fauxAssistantMessage([fauxToolCall(READ_GOOGLE_DOC_TOOL_NAME, { url: trackedUrl })], {
					stopReason: "toolUse",
				});
			},
			(context) => {
				const observed = JSON.stringify(
					[...context.messages]
						.reverse()
						.find((m) => m.role === "toolResult" && m.toolName === READ_GOOGLE_DOC_TOOL_NAME),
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

it("does not advertise Google Docs without an approved connection", async () => {
	await withAgent(false, async (agent, reg, fetchImpl) => {
		reg.setResponses([
			(context) => {
				expect(context).not.toMatchObject({
					tools: expect.arrayContaining([expect.objectContaining({ name: READ_GOOGLE_DOC_TOOL_NAME })]),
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

it("rejects other URLs and absent authorization before making a request", async () => {
	const ledger = new EvidenceLedger();
	const fetchImpl = vi.fn<typeof fetch>();
	const getAccessToken = vi.fn(randomUUID);
	const tool = createGoogleDocsReadTool({ fetchImpl, getAccessToken }, ledger);
	const invalid = await tool.execute("bad-url", { url: `https://elsewhere.example/${randomUUID()}` });
	expect(invalid.details).toEqual({ ok: false, reason: "invalid-url" });
	expect(fetchImpl).not.toHaveBeenCalled();
	expect(getAccessToken).not.toHaveBeenCalled();
	const revoked = await createGoogleDocsReadTool({ fetchImpl, getAccessToken: () => undefined }, ledger).execute(
		"revoked",
		{ url },
	);
	expect(revoked.details).toEqual({ ok: false, reason: "unauthorized", url });
	expect(fetchImpl).not.toHaveBeenCalled();
	expect(ledger.takeUnsaved()).toEqual([]);
});

it("checks access on every read without exposing a provider error body", async () => {
	const ledger = new EvidenceLedger();
	const opaque = randomUUID();
	const credential = randomUUID();
	const fetchImpl = vi
		.fn<typeof fetch>()
		.mockResolvedValueOnce(googleDoc(clause))
		.mockResolvedValueOnce(new Response(opaque, { status: 403 }));
	const tool = createGoogleDocsReadTool({ fetchImpl, getAccessToken: () => credential }, ledger);
	const found = await tool.execute("approved", { url });
	expect(found.details).toMatchObject({ ok: true, url, evidenceId: "e1" });
	expect(ledger.lookup("e1", { allowLocalFiles: false })).toEqual([
		expect.objectContaining({ source: url, content: `${clause}\n` }),
	]);
	expect(ledger.takeUnsaved()).toHaveLength(1);

	const denied = await tool.execute("denied", { url });
	expect(denied.details).toEqual({ ok: false, reason: "forbidden", url });
	expect(fetchImpl).toHaveBeenCalledTimes(2);
	expect(JSON.stringify(denied)).not.toContain(opaque);
	expect(JSON.stringify(denied)).not.toContain(credential);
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
	const tool = createGoogleDocsReadTool({ fetchImpl, getAccessToken: randomUUID }, ledger);
	const result = await tool.execute("abort", { url }, controller.signal);
	expect(result.details).toEqual({ ok: false, reason: "aborted", url });
	expect(fetchImpl).toHaveBeenCalledOnce();
	expect(ledger.takeUnsaved()).toEqual([]);
});

it("reopens a long document at the returned offset and keeps each citation within the ledger's bound", async () => {
	const ledger = new EvidenceLedger();
	const fetchImpl = vi.fn<typeof fetch>(async () => googleDoc(`${"A".repeat(1_999)}😀${clause}`));
	const tool = createGoogleDocsReadTool({ fetchImpl, getAccessToken: randomUUID }, ledger);
	const first = await tool.execute("head", { url });
	expect(first.details).toEqual({ ok: true, url, evidenceId: "e1", nextOffset: 1_999 });
	const next = await tool.execute("tail", { url, offset: 1_999 });
	expect(next.details).toEqual({ ok: true, url, evidenceId: "e2" });
	expect(ledger.lookup("e2", { allowLocalFiles: false })[0]?.content).toBe(`😀${clause}\n`);
	expect(fetchImpl).toHaveBeenCalledTimes(2);
});
