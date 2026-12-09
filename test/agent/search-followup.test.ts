import { randomUUID } from "node:crypto";
import { mkdtempSync, realpathSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentEvent, AgentTool } from "@earendil-works/pi-agent-core";
import { type FauxProviderRegistration, fauxAssistantMessage, fauxToolCall } from "@earendil-works/pi-ai";
import { registerFauxProvider } from "@earendil-works/pi-ai/compat";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { createLightFindSearchTool } from "../../src/agent/lightfind-search-tool.ts";
import { createSearchAllDocumentsTool } from "../../src/agent/search-all-tool.ts";
import type { SearchDocumentRetrievalTraceEntry } from "../../src/agent/search-documents.ts";
import { createSearchMinSyncDocumentsTool } from "../../src/agent/search-minsync-tool.ts";
import { createSingleDatasourceSearchTools } from "../../src/agent/search-single-datasource-tool.ts";
import type { ToolBurstGuardOptions } from "../../src/agent/tool-burst-guard.ts";
import type { DatasourceSkill } from "../../src/datasource/types.ts";
import type { MinSyncVectorMethod } from "../../src/minsync/method.ts";
import type { RetrievalDiagnostic, RetrievalResult } from "../../src/retrieval/types.ts";
import { baselineJev } from "../helpers/baseline-jev.ts";

let root: string;
let registrations: FauxProviderRegistration[];
const query = "refund approval";
const hit: RetrievalResult = {
	id: "refund",
	source: "/docs/refund.txt",
	content: "Director approval is required.",
	score: 1,
	metadata: {},
};
const diagnostic: RetrievalDiagnostic = {
	code: "retrieval-method-failed",
	severity: "warning",
	source: "unavailable-method",
	message: "local retrieval failed",
};

beforeEach(() => {
	root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-search-followup-")));
	registrations = [];
	vi.stubEnv("AUTORAG_HOME", join(root, "home"));
	vi.stubEnv("AUTORAG_CONFIG", join(root, "home", "config.json"));
});

afterEach(() => {
	for (const registration of registrations) registration.unregister();
	vi.restoreAllMocks();
	vi.unstubAllEnvs();
	rmSync(root, { recursive: true, force: true });
});

// Register a real configured connection so its generated name is tracked by
// AutoRAG. The tests below replace only the retrieval provider, not the hooks.
const skill: DatasourceSkill = {
	describe: () => ({
		name: "fixture",
		type: "chat",
		description: "Local fixture",
		capabilities: [],
		tags: ["fixture"],
		status: "active",
		datasourceId: "fixture",
	}),
	polling: () => ({ mode: "none" }),
	index: async () => ({
		ok: true,
		skill: "fixture",
		instanceId: "default",
		chunkCount: 0,
		indexedAt: 1,
		diagnostics: [],
	}),
	retrievalMethods: () => [],
	describeSources: () => [],
	skillManifest: () => ({ name: "fixture", description: "Local fixture", content: "Local fixture" }),
};

interface Internals {
	innerAgent: { state: { tools: { name: string }[] } };
	tools: AgentTool[];
	retrievalTrace: SearchDocumentRetrievalTraceEntry[];
	activeSession?: { abort(): Promise<void> };
}

function setup(
	toolOrFactory: AgentTool | ((agent: AutoRAGAgent) => AgentTool),
	toolCallBurstGuard: ToolBurstGuardOptions | false | undefined = undefined,
	searchPaths = [root],
) {
	const registration = registerFauxProvider({ api: `faux-${randomUUID()}`, models: [{ id: "followup" }] });
	registrations.push(registration);
	const agent = new AutoRAGAgent({
		model: registration.getModel(),
		searchPaths,
		workspacePath: root,
		memoryPath: join(root, "memory.json"),
		jev: baselineJev(),
		minSync: { autoInstall: false },
		lightfind: false,
		webSearch: false,
		datasourceSkills: [skill],
		toolCallBurstGuard,
	});
	const tool = typeof toolOrFactory === "function" ? toolOrFactory(agent) : toolOrFactory;
	const internal = agent as unknown as Internals;
	// Use the production tool wrappers with local provider fakes on every OS.
	// The production session executes them normally, including error handling.
	const index = internal.tools.findIndex((entry) => entry.name === tool.name);
	if (index >= 0) internal.tools[index] = tool;
	else internal.tools.push(tool);
	internal.innerAgent.state.tools = [...internal.tools];
	return { agent, internal, registration, tool };
}

function allTool(results: RetrievalResult[], diagnostics: RetrievalDiagnostic[] = []) {
	return createSearchAllDocumentsTool({ searchAllDocuments: async () => ({ results, diagnostics }) });
}

function metadataTool(details: unknown): AgentTool {
	return {
		...allTool([]),
		execute: async () => ({ content: [{ type: "text", text: "Fixture evidence" }], details }),
	};
}

function datasourceTool(results: RetrievalResult[], diagnostics: RetrievalDiagnostic[] = []) {
	return createSingleDatasourceSearchTools(
		{ searchSingleDatasourceDocuments: async () => ({ results, diagnostics }) },
		[{ datasourceId: "fixture", description: "Local fixture", instanceScopes: [] }],
	)[0]!;
}

function minSyncTool(results: RetrievalResult[], failure = false) {
	return createSearchMinSyncDocumentsTool(
		() =>
			({
				retrieve: async () => {
					if (failure) throw new Error("local MinSync failed");
					return results;
				},
			}) as unknown as MinSyncVectorMethod,
	);
}

const cases: { name: string; tool: () => AgentTool; blank?: boolean; error?: boolean }[] = [
	{ name: "merged evidence", tool: () => allTool([hit]) },
	{ name: "empty merged search", tool: () => allTool([]) },
	{ name: "blank query", tool: () => allTool([hit]), blank: true },
	{ name: "all methods failed", tool: () => allTool([], [diagnostic]) },
	{ name: "partial merged evidence", tool: () => allTool([hit], [diagnostic]) },
	{
		name: "thrown search failure",
		tool: () =>
			createSearchAllDocumentsTool({
				searchAllDocuments: async () => {
					throw new Error("local failure");
				},
			}),
		error: true,
	},
	{
		name: "aborted retrieval",
		tool: () =>
			createSearchAllDocumentsTool({
				searchAllDocuments: async () => {
					throw new DOMException("cancelled", "AbortError");
				},
			}),
		error: true,
	},
	{ name: "datasource evidence", tool: () => datasourceTool([hit]) },
	{ name: "empty datasource", tool: () => datasourceTool([]) },
	{ name: "failed datasource", tool: () => datasourceTool([], [diagnostic]) },
	{ name: "partial datasource evidence", tool: () => datasourceTool([hit], [diagnostic]) },
	{ name: "semantic evidence", tool: () => minSyncTool([hit]) },
	{ name: "empty semantic search", tool: () => minSyncTool([]) },
	{ name: "failed semantic search", tool: () => minSyncTool([], true), error: true },
	{
		name: "LightFind evidence",
		tool: () =>
			createLightFindSearchTool({
				searchLightfind: async () => ({
					ok: true,
					backend: "lightfind",
					results: [{ path: hit.source, name: "doc.md", type: "file", size: undefined, dateModified: undefined }],
				}),
			}),
	},
	{
		name: "empty LightFind",
		tool: () =>
			createLightFindSearchTool({ searchLightfind: async () => ({ ok: true, backend: "lightfind", results: [] }) }),
	},
	{
		name: "failed LightFind",
		tool: () =>
			createLightFindSearchTool({
				searchLightfind: async () => ({ ok: false, reason: "search-failed", message: "local failure" }),
			}),
	},
];

// Exercise compatibility boundaries through the real session execution path.
for (const resultCount of [0, -1, Number.NaN, Number.POSITIVE_INFINITY, "1", null, undefined]) {
	cases.push({
		name: `explicit invalid/empty count ${String(resultCount)} cannot use legacy evidence`,
		tool: () => metadataTool({ resultCount, sources: [hit.source], results: [hit] }),
	});
}
cases.push(
	{ name: "legacy source identity", tool: () => metadataTool({ sources: [hit.source] }) },
	{ name: "legacy result identity", tool: () => metadataTool({ results: [hit] }) },
	{ name: "invalid legacy sources", tool: () => metadataTool({ sources: [null, " ", 1] }) },
	{ name: "invalid legacy results", tool: () => metadataTool({ results: [null, {}, 1] }) },
	{
		name: "positive count with harmless information",
		tool: () => metadataTool({ resultCount: 1, diagnostics: [{ code: "cache-hit", severity: "info" }] }),
	},
	{
		name: "positive count with harmless warning",
		tool: () => metadataTool({ resultCount: 1, diagnostics: [{ code: "cache-miss", severity: "warning" }] }),
	},
	{
		name: "positive count with explicit diagnostic error",
		tool: () => metadataTool({ resultCount: 1, diagnostics: [{ code: "other", severity: "error" }] }),
	},
	{
		name: "positive count with a failed retrieval method",
		tool: () => allTool([hit], [{ ...diagnostic, code: "retrieval-method-failed" }]),
	},
	{
		name: "legacy source with failed method",
		tool: () => metadataTool({ sources: [hit.source], diagnostics: [diagnostic] }),
	},
);

describe("records the retrieval trace for search tools", () => {
	it.each(cases)("$name", async ({ name, tool: makeTool, blank, error }) => {
		const tool = makeTool();
		const { agent, internal, registration } = setup(tool);
		registration.setResponses([
			fauxAssistantMessage([fauxToolCall(tool.name, { query: blank ? " " : query })], { stopReason: "toolUse" }),
			fauxAssistantMessage("Done", { stopReason: "stop" }),
			fauxAssistantMessage("Done", { stopReason: "stop" }),
		]);
		const events: AgentEvent[] = [];
		agent.subscribe((event) => {
			events.push(event);
		});
		await agent.searchDocuments(query);
		const ends = events.filter(
			(event): event is Extract<AgentEvent, { type: "tool_execution_end" }> =>
				event.type === "tool_execution_end" && event.toolName === tool.name,
		);
		expect(ends).toHaveLength(1);
		expect(ends[0]).toMatchObject({ isError: error ?? false });
		if (name.startsWith("partial ")) {
			expect(ends[0]).toMatchObject({
				result: { details: { resultCount: 1, sources: [hit.source], diagnostics: [diagnostic] } },
			});
		}
		const details = ends[0]?.result.details as
			| { resultCount?: number; results?: SearchDocumentRetrievalTraceEntry["results"] }
			| undefined;
		if (Array.isArray(details?.results)) {
			expect(internal.retrievalTrace).toEqual([
				expect.objectContaining({
					tool: tool.name,
					resultCount: typeof details.resultCount === "number" ? details.resultCount : details.results.length,
					results: details.results,
				}),
			]);
		}
	});
});

it("aborts a runaway tool loop and preserves the retrieval trace", async () => {
	const tool = allTool([], [diagnostic]);
	const { agent, internal, registration } = setup(tool, { maxCalls: 1, windowMs: 60_000 });
	// The guard aborts the run at the first call of the burst; with no answer message
	// the run resolves degraded and keeps the retrieval trace.
	registration.setResponses([fauxAssistantMessage([fauxToolCall(tool.name, { query })], { stopReason: "toolUse" })]);
	let abortCalls = 0;
	agent.subscribe((event) => {
		if (event.type !== "tool_execution_start" || !internal.activeSession) return;
		const session = internal.activeSession;
		const abort = session.abort.bind(session);
		vi.spyOn(session, "abort").mockImplementation(async () => {
			abortCalls += 1;
			await abort();
		});
	});
	const response = await agent.searchDocuments(query);
	expect(abortCalls).toBe(1);
	expect(response.diagnostics).toContainEqual(expect.objectContaining({ code: "tool-call-burst" }));
	expect(response.retrievalTrace).toEqual([{ tool: tool.name, query, resultCount: 0, results: [] }]);
});

it("attributes the retrieval trace query to the tool call start args", async () => {
	const tool = allTool([hit]);
	const { agent, internal, registration } = setup(tool);
	const attributed = "unique attribution query";
	registration.setResponses([
		fauxAssistantMessage([fauxToolCall(tool.name, { query: attributed })], { stopReason: "toolUse" }),
		fauxAssistantMessage("Done", { stopReason: "stop" }),
		fauxAssistantMessage("Done", { stopReason: "stop" }),
	]);
	await agent.searchDocuments(attributed);
	expect(internal.retrievalTrace).toEqual([
		expect.objectContaining({ tool: tool.name, query: attributed, resultCount: 1 }),
	]);
});
