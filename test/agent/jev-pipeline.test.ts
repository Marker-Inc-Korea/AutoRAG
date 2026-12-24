import { randomUUID } from "node:crypto";
import { once } from "node:events";
import { existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
	type AssistantMessage,
	type Context,
	type FauxProviderRegistration,
	type FauxResponseStep,
	fauxAssistantMessage,
	fauxToolCall,
} from "@earendil-works/pi-ai";
import { registerFauxProvider } from "@earendil-works/pi-ai/compat";
import { BackendError, type JevBackend, MockBackend } from "jev-use";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AutoRAGAgent, type AutoRAGAgentOptions } from "../../src/agent/agent.ts";
import { CITATION_QUESTION_ID_PREFIX } from "../../src/agent/citation-relevance.ts";
import {
	DECISION_MODEL_PROBE_QUESTION_ID,
	DECISION_MODEL_UNAVAILABLE_CODE,
	DecisionModelUnavailableError,
} from "../../src/agent/decision-model-check.ts";
import { EVIDENCE_QUESTION_ID_PREFIX } from "../../src/agent/evidence-judgment.ts";
import {
	DECOMPOSE_QUESTION_ID,
	datasourceQuestionId,
	FOLLOW_UP_QUESTION_ID,
	QUERY_ROUTE_QUESTION_ID,
	type QueryRoute,
	WEB_DATASOURCE_ID,
} from "../../src/agent/query-routing.ts";
import type { SearchDocumentsStreamEvent } from "../../src/agent/search-documents.ts";
import type { SearchProgressTracker } from "../../src/agent/search-progress.ts";
import type { WebSearchToolOptions } from "../../src/agent/web-search-tool.ts";
import type { DatasourceIndexResult, DatasourceSkill, PollingMetadata } from "../../src/datasource/types.ts";
import type { JudgedEvidenceRecord } from "../../src/memory/judged-evidence.ts";
import { buildLtrDataset, LTR_FEATURE_NAMES } from "../../src/memory/ltr-export.ts";
import { RetrievalMemory } from "../../src/memory/memory.ts";
import { RankingLogStore, type RankingRunRecord, rankingLogPath } from "../../src/memory/ranking-log.ts";
import type { RetrievalOptions, RetrievalResult } from "../../src/retrieval/types.ts";
import { clearRegisteredSearchProviders, registerSearchProvider } from "../../src/web/search/provider.ts";
import { SEARCH_PROVIDER_ORDER, type SearchSource } from "../../src/web/search/types.ts";
import { baselineJev } from "../helpers/baseline-jev.ts";
import { citationsRelevant } from "../helpers/citations-relevant.ts";
import { storedEvidence } from "../helpers/stored-evidence.ts";

let root: string;
let docs: string;
let registrations: FauxProviderRegistration[];

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-jev-pipeline-"));
	docs = join(root, "docs");
	mkdirSync(docs, { recursive: true });
	registrations = [];
});

afterEach(() => {
	for (const registration of registrations) registration.unregister();
	clearRegisteredSearchProviders();
	rmSync(root, { recursive: true, force: true });
});

function fauxModel(...responses: FauxResponseStep[]) {
	const registration = registerFauxProvider({ api: `faux-${randomUUID()}`, models: [{ id: "faux-model" }] });
	registration.setResponses(responses);
	registrations.push(registration);
	return registration.getModel();
}

function lastUserText(context: Context): string {
	const lastUser = [...context.messages].reverse().find((message) => message.role === "user");
	if (lastUser === undefined) return "";
	return typeof lastUser.content === "string"
		? lastUser.content
		: lastUser.content.map((part) => (part.type === "text" ? part.text : "")).join("");
}

function capture(step: FauxResponseStep, prompts: string[]): FauxResponseStep {
	return (context) => {
		prompts.push(lastUserText(context));
		return step as AssistantMessage;
	};
}

/** The fast phase ends with a plain message; cite `[eN]` for evidence the tools returned. */
function fastAnswer(answer: string): FauxResponseStep {
	return fauxAssistantMessage(answer, { stopReason: "stop" });
}

/** The verification phase also ends with a plain message. */
function finalAnswer(answer: string): FauxResponseStep {
	return fauxAssistantMessage(answer, { stopReason: "stop" });
}

function jevRouting(
	route: QueryRoute,
	decomposeProbability: number,
	followUpProbability = 0.9,
	datasourceProbabilities: Readonly<Record<string, number>> = {},
	webProbability = 0,
): JevBackend {
	const distribution = { local: 0.1, organize: 0.1, extra: 0.1, [route]: 0.8 };
	return citationsRelevant(
		new MockBackend({
			[QUERY_ROUTE_QUESTION_ID]: { answer: route, distribution, confidence: 0.8 },
			[DECOMPOSE_QUESTION_ID]: { answer: decomposeProbability },
			[FOLLOW_UP_QUESTION_ID]: { answer: followUpProbability },
			// The gate asks about the public web whenever web tools are enabled, so
			// every test pins that answer too: unpinned, the mock synthesizes one and
			// a run would start a real web search.
			[datasourceQuestionId(WEB_DATASOURCE_ID)]: { answer: webProbability },
			...Object.fromEntries(
				Object.entries(datasourceProbabilities).map(([datasourceId, answer]) => [
					datasourceQuestionId(datasourceId),
					{ answer },
				]),
			),
		}),
	);
}

/**
 * Answers every evidence-support question with a fixed probability and
 * delegates all other questions, so memory tests control what Jev keeps.
 */
function judgingEvidenceAs(probability: number, inner: JevBackend): JevBackend {
	return {
		name: inner.name,
		async judge(request) {
			const evidenceIndexes = request.questions
				.map((question, index) => (question.id.startsWith(EVIDENCE_QUESTION_ID_PREFIX) ? index : -1))
				.filter((index) => index >= 0);
			if (evidenceIndexes.length === 0) return inner.judge(request);
			const rest = await inner.judge({
				...request,
				questions: request.questions.filter((_, index) => !evidenceIndexes.includes(index)),
			});
			let next = 0;
			return {
				...rest,
				answers: request.questions.map((_, index) =>
					evidenceIndexes.includes(index) ? { answer: probability } : (rest.answers[next++] ?? { answer: 0 }),
				),
			};
		},
	};
}

/**
 * A chat datasource whose single retrieval method records every query it
 * receives. `resultFor` may override the surfaced source/method/content so a
 * test can pin the exact evidence string the model will cite in `refs`.
 */
function recordingDatasource(
	datasourceId: string,
	description: string,
	resultFor?: (query: string, callIndex: number) => { source?: string; method?: string; content?: string },
) {
	const queries: string[] = [];
	let callIndex = 0;
	const skill: DatasourceSkill = {
		describe: () => ({
			name: datasourceId,
			type: "chat",
			description,
			capabilities: ["keyword", "polling"],
			tags: [datasourceId],
			status: "active",
			datasourceId,
			instanceId: "default",
		}),
		polling: (): PollingMetadata => ({ mode: "none" }),
		skillManifest: () => ({
			name: `datasource-${datasourceId}`,
			description: `Search ${datasourceId}.`,
			content: `# ${datasourceId}`,
		}),
		index: async (): Promise<DatasourceIndexResult> => ({
			ok: true,
			instanceId: "default",
			skill: datasourceId,
			chunkCount: 1,
			indexedAt: 1,
			diagnostics: [],
		}),
		retrievalMethods: () => [
			{
				describe: () => ({
					name: `${datasourceId}.keyword`,
					type: "bm25" as const,
					description: `${datasourceId} keyword method`,
					status: "active" as const,
					capabilities: ["keyword"],
					datasourceId,
					tags: [datasourceId],
				}),
				retrieve: async (query: string) => {
					queries.push(query);
					const override = resultFor?.(query, callIndex++) ?? {};
					return [
						{
							id: `${datasourceId}-${query}`,
							source: override.source ?? `/${datasourceId}/default/${query.replace(/\W+/gu, "-")}`,
							content: override.content ?? `${datasourceId} evidence for ${query}`,
							score: 1,
							metadata: override.method === undefined ? {} : { method: override.method },
						},
					];
				},
			},
		],
		describeSources: () => [
			{
				source: `/${datasourceId}/default`,
				datasourceId,
				skill: datasourceId,
				instanceId: "default",
				contentType: "chat",
				metadata: {},
			},
		],
	};
	return { queries, skill };
}

/** OpenRouter-compatible rerank endpoint that records requests and reverses the pool order. */
async function startRerankServer() {
	const requests: { query: unknown; documents: unknown[] }[] = [];
	const server = createServer((request, response) => {
		let body = "";
		request.on("data", (chunk) => {
			body += chunk;
		});
		request.on("end", () => {
			const parsed: unknown = JSON.parse(body.length > 0 ? body : "{}");
			const query = typeof parsed === "object" && parsed !== null && "query" in parsed ? parsed.query : undefined;
			const documents =
				typeof parsed === "object" && parsed !== null && "documents" in parsed && Array.isArray(parsed.documents)
					? parsed.documents
					: [];
			requests.push({ query, documents });
			const results = documents
				.map((document, index) => ({
					document: { text: typeof document === "string" ? document : "" },
					index,
					relevance_score: (index + 1) / documents.length,
				}))
				.reverse();
			response.writeHead(200, { "content-type": "application/json" });
			response.end(JSON.stringify({ model: "test-rerank", results }));
		});
	});
	server.listen(0, "127.0.0.1");
	await once(server, "listening");
	const address = server.address();
	const port = typeof address === "object" && address !== null ? address.port : 0;
	return {
		requests,
		rerank: {
			provider: "openrouter",
			model: "test-rerank",
			apiKey: "test-key",
			baseUrl: `http://127.0.0.1:${port}/`,
		},
		close: () => {
			server.closeAllConnections();
			server.close();
		},
	};
}

/** MinSync stand-in that records every query and the peak number of retrievals in flight at once. */
function recordingMinSync(queryEmbedderModel?: string) {
	const queries: string[] = [];
	const stats = { inFlight: 0, maxInFlight: 0 };
	return {
		queries,
		stats,
		method: {
			...(queryEmbedderModel === undefined ? {} : { queryEmbedderModel: () => queryEmbedderModel }),
			isReady: () => true,
			isBinaryMissing: () => false,
			retrieve: async (query: string, _options: RetrievalOptions): Promise<RetrievalResult[]> => {
				queries.push(query);
				stats.inFlight += 1;
				stats.maxInFlight = Math.max(stats.maxInFlight, stats.inFlight);
				// Yield so sibling retrievals started in the same tick overlap this one.
				await Promise.resolve();
				await Promise.resolve();
				stats.inFlight -= 1;
				return [
					{
						id: `hit-${query}`,
						source: join(docs, `${query.replace(/\W+/gu, "-")}.txt`),
						content: `evidence for ${query}`,
						score: 1,
						metadata: {},
					},
				];
			},
		},
	};
}

/**
 * Registers the one web search provider a test's chain may use and records
 * every query it receives. `outcome` is the sources to answer with, or an
 * error to fail every query with.
 */
function registerFakeWebSearch(outcome: readonly SearchSource[] | { readonly error: string }): string[] {
	const queries: string[] = [];
	registerSearchProvider({
		id: "duckduckgo",
		label: "Fake DuckDuckGo",
		isAvailable: () => true,
		search: async ({ query }) => {
			queries.push(query);
			if ("error" in outcome) throw new Error(outcome.error);
			return { provider: "duckduckgo", sources: [...outcome] };
		},
	});
	return queries;
}

/** Chain restriction that leaves the fake DuckDuckGo provider as the only one a run may use. */
const WEB_ONLY_CHAIN = {
	order: ["duckduckgo"],
	exclude: SEARCH_PROVIDER_ORDER.filter((id) => id !== "duckduckgo"),
} satisfies WebSearchToolOptions;

/** The evidence id the baseline printed directly before `url`. */
function baselineEvidenceId(prompt: string, url: string): string | undefined {
	const escaped = url.replace(/[.*+?^${}()|[\]\\]/gu, "\\$&");
	return new RegExp(`\\[(e\\d+)\\] ${escaped}`, "u").exec(prompt)?.[1];
}

/** Records the fast prompt and answers with `render(id)` for the baseline id of `url`. */
function citeBaselineEvidence(
	prompts: string[],
	url: string,
	render: (evidenceId: string) => string,
): FauxResponseStep {
	return (context) => {
		const prompt = lastUserText(context);
		prompts.push(prompt);
		return fauxAssistantMessage(render(baselineEvidenceId(prompt, url) ?? "e1"), {
			stopReason: "stop",
		}) as AssistantMessage;
	};
}

/** The evidence id the `web_search` tool printed for `url`, read from its own tool result. */
function webEvidenceIdFromContext(context: Context, url: string): string | undefined {
	const text = context.messages
		.flatMap((message) =>
			message.role === "toolResult" && message.toolName === "web_search"
				? message.content.map((part) => (part.type === "text" ? part.text : ""))
				: [],
		)
		.join("\n");
	const escaped = url.replace(/[.*+?^${}()|[\]\\]/gu, "\\$&");
	return new RegExp(`\\[(e\\d+)\\][^\\n]*\\n\\s*${escaped}`, "u").exec(text)?.[1];
}

function agentWith(options: Partial<AutoRAGAgentOptions> & Pick<AutoRAGAgentOptions, "model">): AutoRAGAgent {
	return new AutoRAGAgent({
		searchPaths: [docs],
		memoryPath: join(root, "memory.json"),
		workspacePath: root,
		minSync: { autoInstall: false },
		memoryEmbedder: false,
		// A hermetic decision backend: individual tests override it with their own scenario.
		jev: baselineJev(),
		...options,
	});
}

/** Replaces the agent's private MinSync method; the field is the established test seam. */
function injectMinSync(agent: AutoRAGAgent, method: unknown): void {
	const internals = agent as unknown as { minSyncMethod: unknown };
	internals.minSyncMethod = method;
}

async function collect(agent: AutoRAGAgent, query: string): Promise<SearchDocumentsStreamEvent[]> {
	const events: SearchDocumentsStreamEvent[] = [];
	for await (const event of agent.searchDocumentsStream(query)) events.push(event);
	return events;
}

describe("Jev query pipeline before the fast answer", () => {
	it("answers a general-knowledge question immediately without any retrieval or verification phase", async () => {
		const prompts: string[] = [];
		const model = fauxModel(capture(fastAnswer("Paris is the capital of France."), prompts));
		const agent = agentWith({ model, jev: { backend: jevRouting("extra", 0.9) } });
		const minSync = recordingMinSync();
		injectMinSync(agent, minSync.method);

		const events = await collect(agent, "What is the capital of France?");

		expect(minSync.queries).toEqual([]);
		expect(prompts).toHaveLength(1);
		expect(prompts[0]).toContain("What is the capital of France?");
		expect(prompts[0]).not.toContain("Baseline retrieval evidence");
		expect(events.some((event) => event.type === "preliminary")).toBe(false);
		const complete = events.find((event) => event.type === "complete");
		if (complete?.type !== "complete") throw new Error("expected a complete event");
		expect(complete.response.answer).toBe("Paris is the capital of France.");
		expect(complete.response.results).toEqual([]);
		expect(complete.response.diagnostics?.some((diagnostic) => diagnostic.code === "no-final-answer")).toBe(false);
		const { searchProgress } = agent as unknown as { searchProgress: SearchProgressTracker };
		expect(searchProgress.snapshot().steps.find((step) => step.id === "extra")?.model).toBe("faux-model");
	});

	it("decomposes a local question with the configured model and searches every sub-query in parallel", async () => {
		const prompts: string[] = [];
		const decompositionPrompts: string[] = [];
		const decompositionModel = fauxModel(
			capture(
				fauxAssistantMessage('{"queries": ["Q3 budget approver", "Q4 budget approver"]}', { stopReason: "stop" }),
				decompositionPrompts,
			),
		);
		const model = fauxModel(
			capture(fastAnswer("Fast: Q3 and Q4 approvers found."), prompts),
			capture(finalAnswer("Verified approvers."), prompts),
		);
		const agent = agentWith({
			model,
			jev: { backend: jevRouting("local", 0.9) },
			queryDecomposition: { model: decompositionModel },
		});
		const minSync = recordingMinSync();
		injectMinSync(agent, minSync.method);

		const events = await collect(agent, "Who approved the Q3 and Q4 budgets?");

		expect(decompositionPrompts).toHaveLength(1);
		expect(decompositionPrompts[0]).toContain("Who approved the Q3 and Q4 budgets?");
		expect([...minSync.queries].sort()).toEqual(["Q3 budget approver", "Q4 budget approver"]);
		expect(minSync.stats.maxInFlight).toBe(2);
		const fastPrompt = prompts[0] ?? "";
		expect(fastPrompt).toContain("Baseline retrieval evidence");
		expect(fastPrompt).toContain("evidence for Q3 budget approver");
		expect(fastPrompt).toContain("evidence for Q4 budget approver");
		expect(fastPrompt).toContain("Q3 budget approver");
		expect(events.some((event) => event.type === "preliminary")).toBe(true);
		const complete = events.find((event) => event.type === "complete");
		expect(complete?.type === "complete" && complete.response.answer).toBe("Verified approvers.");
	});

	it("reranks the merged pool of every decomposed local query against the original question", async () => {
		const rerankServer = await startRerankServer();
		try {
			const prompts: string[] = [];
			const decompositionModel = fauxModel(
				fauxAssistantMessage('{"queries": ["Q3 budget approver", "Q4 budget approver"]}', { stopReason: "stop" }),
			);
			const model = fauxModel(
				capture(fastAnswer("Fast: approvers found."), prompts),
				finalAnswer("Verified approvers."),
			);
			const agent = agentWith({
				model,
				jev: { backend: jevRouting("local", 0.9) },
				queryDecomposition: { model: decompositionModel },
				rerank: rerankServer.rerank,
			});
			const minSync = recordingMinSync();
			injectMinSync(agent, minSync.method);

			await agent.searchDocuments("Who approved the Q3 and Q4 budgets?");

			expect(rerankServer.requests).toHaveLength(1);
			expect(rerankServer.requests[0]?.query).toBe("Who approved the Q3 and Q4 budgets?");
			const pool = JSON.stringify(rerankServer.requests[0]?.documents);
			expect(pool).toContain("evidence for Q3 budget approver");
			expect(pool).toContain("evidence for Q4 budget approver");
			const fastPrompt = prompts[0] ?? "";
			expect(fastPrompt).toContain("Reranked initial candidates");
			expect(fastPrompt).toContain("Q3 budget approver");
			expect(fastPrompt.indexOf("evidence for Q4 budget approver")).toBeLessThan(
				fastPrompt.indexOf("evidence for Q3 budget approver"),
			);
		} finally {
			rerankServer.close();
		}
	});

	it("reports a failed rerank and falls back to retrieval order cut to topN", async () => {
		const server = createServer((_request, response) => {
			response.writeHead(500, { "content-type": "application/json" });
			response.end(JSON.stringify({ error: "rerank backend down" }));
		});
		server.listen(0, "127.0.0.1");
		await once(server, "listening");
		const address = server.address();
		const port = typeof address === "object" && address !== null ? address.port : 0;
		try {
			const prompts: string[] = [];
			const decompositionModel = fauxModel(
				fauxAssistantMessage('{"queries": ["Who approved the budget?"]}', { stopReason: "stop" }),
			);
			const model = fauxModel(
				capture(fastAnswer("Fast: approvers found."), prompts),
				finalAnswer("Verified approvers."),
			);
			const agent = agentWith({
				model,
				queryDecomposition: { model: decompositionModel },
				jev: { backend: jevRouting("local", 0.9) },
				rerank: {
					provider: "openrouter",
					model: "test-rerank",
					apiKey: "test-key",
					baseUrl: `http://127.0.0.1:${port}/`,
					topN: 2,
				},
			});
			const hits = Array.from({ length: 5 }, (_, rank) => ({
				id: `hit-${rank}`,
				source: join(docs, `hit-${rank}.txt`),
				content: `retrieval rank ${rank}`,
				score: 1 - rank / 10,
				metadata: {},
			}));
			injectMinSync(agent, {
				isReady: () => true,
				isBinaryMissing: () => false,
				retrieve: async (): Promise<RetrievalResult[]> => hits,
			});

			const response = await agent.searchDocuments("Who approved the budget?");

			const fastPrompt = prompts[0] ?? "";
			expect(fastPrompt).toContain("retrieval rank 0");
			expect(fastPrompt).toContain("retrieval rank 1");
			expect(fastPrompt).not.toContain("retrieval rank 2");
			expect(fastPrompt).not.toContain("Reranked initial candidates");
			const failure = response.diagnostics?.find((diagnostic) => diagnostic.code === "rerank-failed");
			expect(failure?.message).toContain("HTTP 500");
		} finally {
			server.closeAllConnections();
			server.close();
		}
	});

	it("searches only the datasources Jev judges needed and adds their chunks to the fast-answer evidence", async () => {
		const prompts: string[] = [];
		const source = "/slack/default/release-date";
		const model = fauxModel(
			capture(fastAnswer("Fast: the release moved to Friday."), prompts),
			finalAnswer("Verified: Friday."),
		);
		const slack = recordingDatasource("slack", "Company Slack: engineering and release channels", () => ({
			source,
		}));
		const discord = recordingDatasource("discord", "Gaming community Discord server");
		const agent = agentWith({
			model,
			jev: { backend: jevRouting("local", 0.1, 0.9, { slack: 0.9, discord: 0.1 }) },
			datasourceSkills: [slack.skill, discord.skill],
		});
		const minSync = recordingMinSync();
		injectMinSync(agent, minSync.method);

		const response = await agent.searchDocuments("when is the release?");

		expect(slack.queries).toEqual(["when is the release?"]);
		expect(discord.queries).toEqual([]);
		expect(minSync.queries).toEqual(["when is the release?"]);
		const fastPrompt = prompts[0] ?? "";
		expect(fastPrompt).toContain("slack evidence for when is the release?");
		// The MinSync chunk is still there alongside the datasource chunk.
		expect(fastPrompt).toContain(join(docs, "when-is-the-release-.txt"));
		expect(fastPrompt).not.toContain("discord evidence");
		expect(
			response.diagnostics?.some(
				(diagnostic) =>
					diagnostic.code === "datasources-selected" &&
					diagnostic.message.includes("slack") &&
					diagnostic.message.includes("0.90"),
			),
		).toBe(true);
	});

	it("tells Jev which datasources answered a similar past question, from retrieval memory", async () => {
		const states: string[] = [];
		const routing = judgingEvidenceAs(0.9, jevRouting("local", 0.1, 0.1, { slack: 0.9, discord: 0.1 }));
		const recordingJev: JevBackend = {
			name: "recording",
			async judge(request) {
				if (request.questions.some((question) => question.id === datasourceQuestionId("slack"))) {
					states.push(String(request.state));
				}
				return routing.judge(request);
			},
		};
		const pastSource = "/slack/default/release-plan";
		const slack = recordingDatasource("slack", "Company Slack: engineering and release channels", () => ({
			source: pastSource,
		}));
		const discord = recordingDatasource("discord", "Gaming community Discord server");
		const model = fauxModel(fastAnswer("The release moved to Friday [e2]."), fastAnswer("Still Friday [e4]."));
		const agent = agentWith({
			model,
			jev: { backend: recordingJev },
			datasourceSkills: [slack.skill, discord.skill],
		});
		injectMinSync(agent, recordingMinSync().method);

		await agent.searchDocuments("팀에서 릴리즈 날짜 언제로 정했지?");
		await agent.searchDocuments("릴리즈 날짜 언제로 정했어?");

		expect(states).toHaveLength(2);
		expect(states[0]).not.toContain("Similar past questions");
		expect(states[1]).toContain("Similar past questions");
		expect(states[1]).toMatch(/"팀에서 릴리즈 날짜 언제로 정했지\?"\n {2}- "release-plan" \[slack\]/u);
		expect(states[1]).not.toContain("[discord]");
	});

	it("attributes past evidence to the datasource named in its retrieval method, even without a virtual-path source", async () => {
		const states: string[] = [];
		const routing = judgingEvidenceAs(0.9, jevRouting("local", 0.1, 0.9, { slack: 0.1, discord: 0.9 }));
		const recordingJev: JevBackend = {
			name: "recording",
			async judge(request) {
				if (request.questions.some((question) => question.id === datasourceQuestionId("discord"))) {
					states.push(String(request.state));
				}
				return routing.judge(request);
			},
		};
		const slack = recordingDatasource("slack", "Company Slack: engineering and release channels");
		const discord = recordingDatasource("discord", "Gaming community Discord server", () => ({
			source: "chunk_77ab",
			method: "datasource:discord",
		}));
		const model = fauxModel(
			fastAnswer("Not sure yet."),
			finalAnswer("The raid is on Saturday [e2]."),
			fastAnswer("Saturday [e4]."),
			finalAnswer("Saturday [e4]."),
		);
		const agent = agentWith({
			model,
			jev: { backend: recordingJev },
			datasourceSkills: [slack.skill, discord.skill],
		});
		injectMinSync(agent, recordingMinSync().method);

		await agent.searchDocuments("길드 레이드 언제 하기로 했지?");
		await agent.searchDocuments("레이드 언제 하기로 했어?");

		expect(states[1]).toContain('"길드 레이드 언제 하기로 했지?"');
		expect(states[1]).toContain('"chunk_77ab" [discord]');
		expect(states[1]).not.toContain("[slack]");
	});

	it("attributes evidence from a hyphenated datasource id to that datasource, not a shorter one it contains", async () => {
		const states: string[] = [];
		const routing = judgingEvidenceAs(0.9, jevRouting("local", 0.1, 0.9, { "kakao-work": 0.9, kakao: 0.1 }));
		const recordingJev: JevBackend = {
			name: "recording",
			async judge(request) {
				if (request.questions.some((question) => question.id === datasourceQuestionId("kakao-work"))) {
					states.push(String(request.state));
				}
				return routing.judge(request);
			},
		};
		const kakao = recordingDatasource("kakao", "Personal KakaoTalk chats");
		const kakaoWork = recordingDatasource("kakao-work", "Work KakaoTalk chats", (_query, callIndex) =>
			callIndex === 0
				? { source: "chunk_9f", method: "search_datasource_kakao_work" }
				: callIndex === 1
					? { source: "chunk_a0", method: "kakao-work-lexical" }
					: { source: "chunk_9f" },
		);
		// The evidence ledger keeps issuing ids across runs, so each run's
		// baseline chunk is two ordinals past the previous run's.
		const model = fauxModel(
			fastAnswer("Not sure."),
			finalAnswer("Standup is at 10 [e2]."),
			fastAnswer("Not sure."),
			finalAnswer("Standup is at 10 [e4]."),
			fastAnswer("10 [e6]."),
			finalAnswer("10am [e6]."),
		);
		const agent = agentWith({
			model,
			jev: { backend: recordingJev },
			datasourceSkills: [kakao.skill, kakaoWork.skill],
		});
		injectMinSync(agent, recordingMinSync().method);

		await agent.searchDocuments("회사 단톡 스탠드업 몇 시야?");
		await agent.searchDocuments("회사 단톡방 스탠드업 몇 시였어?");
		await agent.searchDocuments("회사 단톡 스탠드업 몇시?");

		const state = states[2] ?? "";
		// Two distinct past searches (one per method form), both attributed to kakao-work.
		expect(state.match(/\[kakao-work\]/gu)).toHaveLength(2);
		expect(state).not.toContain("[kakao]");
	});

	it("searches a selected datasource with every decomposed query and reranks its chunks in the same pool", async () => {
		const rerankServer = await startRerankServer();
		try {
			const prompts: string[] = [];
			const decompositionModel = fauxModel(
				fauxAssistantMessage('{"queries": ["release date", "release owner"]}', { stopReason: "stop" }),
			);
			const model = fauxModel(
				capture(fastAnswer("Fast release answer."), prompts),
				finalAnswer("Verified release answer."),
			);
			const slack = recordingDatasource("slack", "Company Slack: engineering and release channels");
			const agent = agentWith({
				model,
				jev: { backend: jevRouting("local", 0.9, 0.9, { slack: 0.7 }) },
				queryDecomposition: { model: decompositionModel },
				rerank: rerankServer.rerank,
				datasourceSkills: [slack.skill],
			});
			const minSync = recordingMinSync();
			injectMinSync(agent, minSync.method);

			await agent.searchDocuments("When is the release and who owns it?");

			expect([...slack.queries].sort()).toEqual(["release date", "release owner"]);
			expect([...minSync.queries].sort()).toEqual(["release date", "release owner"]);
			expect(rerankServer.requests).toHaveLength(1);
			expect(rerankServer.requests[0]?.query).toBe("When is the release and who owns it?");
			const documents = [...(rerankServer.requests[0]?.documents ?? [])].sort();
			// Datasource and MinSync chunks compete in one pool, not replace each other.
			expect(documents).toEqual(
				[
					"evidence for release date",
					"evidence for release owner",
					"slack evidence for release date",
					"slack evidence for release owner",
				].sort(),
			);
			expect(prompts[0]).toContain("slack evidence for release owner");
		} finally {
			rerankServer.close();
		}
	});

	it("searches no datasource and records why when the datasource check fails", async () => {
		// Answers the availability probe and every other question like a plain
		// local run; only the datasource check itself fails.
		const failing: JevBackend = {
			name: "partial",
			async judge(request) {
				if (request.questions.some((question) => question.id.startsWith("datasource:"))) {
					throw new Error("datasource check exploded");
				}
				return jevRouting("local", 0.1).judge(request);
			},
		};
		const model = fauxModel(fastAnswer("Fast."), finalAnswer("Verified."));
		const slack = recordingDatasource("slack", "Company Slack: engineering and release channels");
		const agent = agentWith({
			model,
			jev: { backend: failing },
			datasourceSkills: [slack.skill],
		});
		injectMinSync(agent, recordingMinSync().method);

		const response = await agent.searchDocuments("when is the release?");

		expect(slack.queries).toEqual([]);
		expect(
			response.diagnostics?.some(
				(diagnostic) =>
					diagnostic.code === "datasource-selection-fallback" &&
					diagnostic.message.includes("datasource check exploded"),
			),
		).toBe(true);
	});

	describe("route and datasource checks run concurrently", () => {
		/**
		 * Wraps `inner` and records when the route check and the datasource check start and end. The route verdict
		 * is held until the datasource check has started (or `holdMs` passes), so it can only finish after it when
		 * both calls are in flight at once; a sequential pipeline makes it wait the full `holdMs` and then finish first.
		 */
		function timeline(inner: JevBackend, holdMs = 400): { backend: JevBackend; events: string[] } {
			const events: string[] = [];
			let datasourceStarted: () => void = () => {};
			const datasourceSeen = new Promise<void>((resolve) => {
				datasourceStarted = resolve;
			});
			const backend: JevBackend = {
				name: inner.name,
				async judge(request) {
					if (request.questions.some((question) => question.id === QUERY_ROUTE_QUESTION_ID)) {
						events.push("route:start");
						await Promise.race([datasourceSeen, new Promise((resolve) => setTimeout(resolve, holdMs))]);
						const verdict = await inner.judge(request);
						events.push("route:end");
						return verdict;
					}
					if (request.questions.some((question) => question.id.startsWith("datasource:"))) {
						events.push("datasource:start");
						datasourceStarted();
						const verdict = await inner.judge(request);
						events.push("datasource:end");
						return verdict;
					}
					return inner.judge(request);
				},
			};
			return { backend, events };
		}

		function progressStepIds(agent: AutoRAGAgent): string[] {
			const { searchProgress } = agent as unknown as { searchProgress: SearchProgressTracker };
			return searchProgress.snapshot().steps.map((step) => step.id);
		}

		it("starts the datasource check while the route check is still in flight and still searches what it selects", async () => {
			const calls = timeline(jevRouting("local", 0.1, 0.9, { slack: 0.9 }));
			const model = fauxModel(fastAnswer("Fast."), finalAnswer("Verified."));
			const slack = recordingDatasource("slack", "Company Slack: engineering and release channels");
			const agent = agentWith({ model, jev: { backend: calls.backend }, datasourceSkills: [slack.skill] });
			injectMinSync(agent, recordingMinSync().method);

			await agent.searchDocuments("when is the release?");

			expect(calls.events).toContain("datasource:start");
			expect(calls.events.indexOf("datasource:start")).toBeLessThan(calls.events.indexOf("route:end"));
			expect(slack.queries).toEqual(["when is the release?"]);
		});

		it("leaves no trace of the datasource check on a run that leaves the local route", async () => {
			const model = fauxModel(fastAnswer("Paris is the capital of France."));
			const slack = recordingDatasource("slack", "Company Slack: engineering and release channels");
			const agent = agentWith({
				model,
				jev: { backend: jevRouting("extra", 0.1, 0.9, { slack: 0.9 }) },
				datasourceSkills: [slack.skill],
			});
			const minSync = recordingMinSync();
			injectMinSync(agent, minSync.method);

			const response = await agent.searchDocuments("What is the capital of France?");

			expect(slack.queries).toEqual([]);
			expect(minSync.queries).toEqual([]);
			expect(response.answer).toBe("Paris is the capital of France.");
			const codes = response.diagnostics?.map((diagnostic) => diagnostic.code) ?? [];
			expect(codes).toContain("query-routed");
			expect(codes).not.toContain("datasources-selected");
			expect(codes).not.toContain("datasource-selection-fallback");
			expect(progressStepIds(agent)).not.toContain("datasource-select");
		});

		it("does not report a failed datasource check on a run that never used it", async () => {
			const inner = jevRouting("extra", 0.1, 0.9, { slack: 0.9 });
			const failing: JevBackend = {
				name: "datasource-check-exploding",
				async judge(request) {
					if (request.questions.some((question) => question.id.startsWith("datasource:"))) {
						throw new Error("datasource check exploded");
					}
					return inner.judge(request);
				},
			};
			const model = fauxModel(fastAnswer("Paris is the capital of France."));
			const slack = recordingDatasource("slack", "Company Slack: engineering and release channels");
			const agent = agentWith({ model, jev: { backend: failing }, datasourceSkills: [slack.skill] });
			injectMinSync(agent, recordingMinSync().method);

			const response = await agent.searchDocuments("What is the capital of France?");

			expect(response.answer).toBe("Paris is the capital of France.");
			expect(response.diagnostics?.some((diagnostic) => diagnostic.code === "datasource-selection-fallback")).toBe(
				false,
			);
		});

		it("does not fail a run that leaves the local route when the datasource check itself crashes", async () => {
			const model = fauxModel(fastAnswer("Paris is the capital of France."));
			const slack = recordingDatasource("slack", "Company Slack: engineering and release channels");
			const agent = agentWith({
				model,
				jev: { backend: jevRouting("extra", 0.1, 0.9, { slack: 0.9 }) },
				datasourceSkills: [slack.skill],
			});
			injectMinSync(agent, recordingMinSync().method);
			vi.spyOn(
				agent as unknown as { selectSearchDatasources: () => Promise<unknown> },
				"selectSearchDatasources",
			).mockRejectedValue(new Error("datasource check crashed"));

			const response = await agent.searchDocuments("What is the capital of France?");

			expect(response.answer).toBe("Paris is the capital of France.");
			expect(progressStepIds(agent)).not.toContain("datasource-select");
		});

		it("discards the datasource verdict when the routing verdict is unusable", async () => {
			const inner = jevRouting("local", 0.1, 0.9, { slack: 0.9 });
			const unusableRoute: JevBackend = {
				name: "unusable-route",
				async judge(request) {
					if (request.questions.some((question) => question.id === QUERY_ROUTE_QUESTION_ID)) {
						return { answers: [{ answer: "web", distribution: { web: 0.9, direct: 0.1 } }, { answer: 0.1 }] };
					}
					return inner.judge(request);
				},
			};
			const model = fauxModel(fastAnswer("Fast."), finalAnswer("Verified."));
			const slack = recordingDatasource("slack", "Company Slack: engineering and release channels");
			const agent = agentWith({ model, jev: { backend: unusableRoute }, datasourceSkills: [slack.skill] });
			const minSync = recordingMinSync();
			injectMinSync(agent, minSync.method);

			const response = await agent.searchDocuments("when is the release?");

			// An unusable verdict keeps the bare single-query local search: the datasource Jev picked meanwhile is not searched.
			expect(minSync.queries).toEqual(["when is the release?"]);
			expect(slack.queries).toEqual([]);
			const codes = response.diagnostics?.map((diagnostic) => diagnostic.code) ?? [];
			expect(codes).toContain("query-route-fallback");
			expect(codes).not.toContain("datasources-selected");
		});
	});

	describe("decision model check and routing run concurrently", () => {
		function timeline(inner: JevBackend, holdMs = 400): { backend: JevBackend; events: string[] } {
			const events: string[] = [];
			let routeStarted: () => void = () => {};
			const routeSeen = new Promise<void>((resolve) => {
				routeStarted = resolve;
			});
			const backend: JevBackend = {
				name: inner.name,
				async judge(request) {
					if (request.questions.some((question) => question.id === DECISION_MODEL_PROBE_QUESTION_ID)) {
						events.push("probe:start");
						await Promise.race([routeSeen, new Promise((resolve) => setTimeout(resolve, holdMs))]);
						const verdict = await inner.judge(request);
						events.push("probe:end");
						return verdict;
					}
					if (request.questions.some((question) => question.id === QUERY_ROUTE_QUESTION_ID)) {
						events.push("route:start");
						routeStarted();
						const verdict = await inner.judge(request);
						events.push("route:end");
						return verdict;
					}
					return inner.judge(request);
				},
			};
			return { backend, events };
		}

		it("starts routing while the probe is still in flight and keeps the probe diagnostic first", async () => {
			const calls = timeline(jevRouting("local", 0.1, 0.9));
			const model = fauxModel(fastAnswer("Fast."), finalAnswer("Verified."));
			const agent = agentWith({ model, jev: { backend: calls.backend } });
			injectMinSync(agent, recordingMinSync().method);

			const response = await agent.searchDocuments("when is the release?");

			expect(calls.events).toContain("route:start");
			expect(calls.events.indexOf("route:start")).toBeLessThan(calls.events.indexOf("probe:end"));
			const codes = response.diagnostics?.map((diagnostic) => diagnostic.code) ?? [];
			const routingCodes = [
				"decision-model-checked",
				"query-route-fallback",
				"datasources-selected",
				"query-routed",
			];
			expect(codes.filter((code) => routingCodes.includes(code))[0]).toBe("decision-model-checked");
		});

		it("rejects with decision-model-unavailable when the probe fails", async () => {
			const inner = jevRouting("local", 0.1, 0.9);
			const backend: JevBackend = {
				name: "probe-exploding",
				async judge(request) {
					if (request.questions.some((question) => question.id === DECISION_MODEL_PROBE_QUESTION_ID)) {
						throw new BackendError("probe-exploding", "HTTP 401: No auth credentials found", 401);
					}
					return inner.judge(request);
				},
			};
			const model = fauxModel(fastAnswer("Fast."), finalAnswer("Verified."));
			const agent = agentWith({ model, jev: { backend } });
			injectMinSync(agent, recordingMinSync().method);

			const error = await agent.searchDocuments("when is the release?").then(
				() => undefined,
				(caught: unknown) => caught,
			);

			expect(error).toBeInstanceOf(DecisionModelUnavailableError);
			expect((error as DecisionModelUnavailableError).code).toBe(DECISION_MODEL_UNAVAILABLE_CODE);
			expect((error as DecisionModelUnavailableError).reason).toBe("unauthorized");
		});

		it("finishes the probe before routing starts when an sLLM fallback is configured", async () => {
			const calls = timeline(jevRouting("local", 0.1, 0.9));
			const model = fauxModel(fastAnswer("Fast."), finalAnswer("Verified."));
			const agent = agentWith({
				model,
				jev: { backend: calls.backend, sllm: { model: fauxModel(fastAnswer("unused")) } },
			});
			injectMinSync(agent, recordingMinSync().method);

			await agent.searchDocuments("when is the release?");

			expect(calls.events).toContain("probe:end");
			expect(calls.events.indexOf("probe:end")).toBeLessThan(calls.events.indexOf("route:start"));
		});

		it("records the probe diagnostic before the routing fallback when the routing verdict is unusable", async () => {
			const inner = jevRouting("local", 0.1, 0.9);
			const unusableRoute: JevBackend = {
				name: "unusable-route",
				async judge(request) {
					if (request.questions.some((question) => question.id === QUERY_ROUTE_QUESTION_ID)) {
						return { answers: [{ answer: "web", distribution: { web: 0.9, direct: 0.1 } }, { answer: 0.1 }] };
					}
					return inner.judge(request);
				},
			};
			const model = fauxModel(fastAnswer("Fast."), finalAnswer("Verified."));
			const agent = agentWith({ model, jev: { backend: unusableRoute } });
			injectMinSync(agent, recordingMinSync().method);

			const response = await agent.searchDocuments("when is the release?");

			const codes = response.diagnostics?.map((diagnostic) => diagnostic.code) ?? [];
			expect(codes).toContain("decision-model-checked");
			expect(codes.indexOf("decision-model-checked")).toBeLessThan(codes.indexOf("query-route-fallback"));
		});
	});

	describe("query decomposition overlaps the fast answer", () => {
		it("starts the fast answer's first model call while decomposition is still in flight", async () => {
			const events: string[] = [];
			let fastStarted: () => void = () => {};
			const fastSeen = new Promise<void>((resolve) => {
				fastStarted = resolve;
			});
			const decompositionModel = fauxModel(async () => {
				events.push("decompose:start");
				await Promise.race([fastSeen, new Promise((resolve) => setTimeout(resolve, 400))]);
				events.push("decompose:end");
				return fauxAssistantMessage('{"queries": ["release date", "release owner"]}', {
					stopReason: "stop",
				}) as AssistantMessage;
			});
			const model = fauxModel(() => {
				events.push("fast:start");
				fastStarted();
				return fastAnswer("Fast release answer.") as AssistantMessage;
			}, finalAnswer("Verified release answer."));
			const agent = agentWith({
				model,
				jev: { backend: jevRouting("local", 0.9) },
				queryDecomposition: { model: decompositionModel },
				parallelFastPhase: true,
			});
			const minSync = recordingMinSync();
			injectMinSync(agent, minSync.method);

			await agent.searchDocuments("when is the release and who owns it?");

			expect(events).toContain("decompose:start");
			expect(events.indexOf("fast:start")).toBeLessThan(events.indexOf("decompose:end"));
			expect([...minSync.queries].sort()).toEqual(["release date", "release owner"]);
		});

		it("records the datasource selection before the routed plan that names the decomposed queries", async () => {
			const decompositionModel = fauxModel(
				fauxAssistantMessage('{"queries": ["release date", "release owner"]}', { stopReason: "stop" }),
			);
			const model = fauxModel(fastAnswer("Fast."), finalAnswer("Verified."));
			const slack = recordingDatasource("slack", "Company Slack: engineering and release channels");
			const agent = agentWith({
				model,
				jev: { backend: jevRouting("local", 0.9, 0.9, { slack: 0.9 }) },
				queryDecomposition: { model: decompositionModel },
				datasourceSkills: [slack.skill],
			});
			injectMinSync(agent, recordingMinSync().method);

			const response = await agent.searchDocuments("when is the release and who owns it?");

			const codes = response.diagnostics?.map((diagnostic) => diagnostic.code) ?? [];
			expect(codes).toContain("datasources-selected");
			expect(codes.indexOf("datasources-selected")).toBeLessThan(codes.indexOf("query-routed"));
			const routed = response.diagnostics?.find((diagnostic) => diagnostic.code === "query-routed");
			expect(routed?.message).toContain('"release date"');
			expect(routed?.message).toContain('"release owner"');
		});

		it("reports the decomposition failure before the routed plan and searches the original question once", async () => {
			const decompositionModel = fauxModel(
				fauxAssistantMessage("", { stopReason: "error", errorMessage: "decomposition model exploded" }),
			);
			const model = fauxModel(fastAnswer("Fast."), finalAnswer("Verified."));
			const agent = agentWith({
				model,
				jev: { backend: jevRouting("local", 0.9) },
				queryDecomposition: { model: decompositionModel },
			});
			const minSync = recordingMinSync();
			injectMinSync(agent, minSync.method);

			const response = await agent.searchDocuments("when is the release?");

			expect(minSync.queries).toEqual(["when is the release?"]);
			const codes = response.diagnostics?.map((diagnostic) => diagnostic.code) ?? [];
			expect(codes).toContain("query-decomposition-failed");
			expect(codes.indexOf("query-decomposition-failed")).toBeLessThan(codes.indexOf("query-routed"));
			const failed = response.diagnostics?.find((diagnostic) => diagnostic.code === "query-decomposition-failed");
			expect(failed?.message).toContain("decomposition model exploded");
			const routed = response.diagnostics?.find((diagnostic) => diagnostic.code === "query-routed");
			expect(routed?.message).toContain('"when is the release?"');
		});

		it("keeps the decomposition failure ahead of the datasource selection when selection settles first", async () => {
			let releaseDecomposition = (): void => {};
			const selectionJudged = new Promise<void>((resolve) => {
				releaseDecomposition = resolve;
			});
			const decompositionModel = fauxModel(async () => {
				await selectionJudged;
				return fauxAssistantMessage("", {
					stopReason: "error",
					errorMessage: "decomposition model exploded",
				}) as AssistantMessage;
			});
			const inner = jevRouting("local", 0.9, 0.9, { slack: 0.9 });
			const backend: JevBackend = {
				name: inner.name,
				async judge(request) {
					const verdict = await inner.judge(request);
					if (request.questions.some((question) => question.id.startsWith("datasource:"))) releaseDecomposition();
					return verdict;
				},
			};
			const model = fauxModel(fastAnswer("Fast."), finalAnswer("Verified."));
			const slack = recordingDatasource("slack", "Company Slack: engineering and release channels");
			const agent = agentWith({
				model,
				jev: { backend },
				queryDecomposition: { model: decompositionModel },
				datasourceSkills: [slack.skill],
			});
			const minSync = recordingMinSync();
			injectMinSync(agent, minSync.method);

			const response = await agent.searchDocuments("when is the release?");

			expect(minSync.queries).toEqual(["when is the release?"]);
			const codes = response.diagnostics?.map((diagnostic) => diagnostic.code) ?? [];
			expect(codes).toContain("query-decomposition-failed");
			expect(codes.indexOf("query-decomposition-failed")).toBeLessThan(codes.indexOf("datasources-selected"));
			expect(codes.indexOf("datasources-selected")).toBeLessThan(codes.indexOf("query-routed"));
		});
	});

	it("records the full diagnostic chain in order on a final local answer", async () => {
		const model = fauxModel(fastAnswer("Mina Park approved the Q3 budget [e2]."));
		const agent = agentWith({
			model,
			jev: { backend: jevRouting("local", 0.1, 0.1, { slack: 0.9 }) },
			datasourceSkills: [evidenceDatasource()],
		});
		injectMinSync(agent, recordingMinSync().method);

		const response = await agent.searchDocuments("who approved the Q3 budget?");

		const codes = response.diagnostics?.map((diagnostic) => diagnostic.code) ?? [];
		const chain = [
			"decision-model-checked",
			"datasources-selected",
			"query-routed",
			"follow-up-skipped",
			"evidence-judged",
		] as const;
		const positions = chain.map((code) => codes.indexOf(code));
		expect(positions.every((position) => position >= 0)).toBe(true);
		expect([...positions].sort((a, b) => a - b)).toEqual(positions);
	});

	it("defaults the decomposition model to the session model", async () => {
		const prompts: string[] = [];
		const model = fauxModel(
			fauxAssistantMessage('["lease signer", "lease start date"]', { stopReason: "stop" }),
			capture(fastAnswer("Fast lease answer."), prompts),
			finalAnswer("Verified lease answer."),
		);
		const agent = agentWith({ model, jev: { backend: jevRouting("local", 0.8) } });
		const minSync = recordingMinSync();
		injectMinSync(agent, minSync.method);

		const response = await agent.searchDocuments("Who signed the lease and when does it start?");

		expect([...minSync.queries].sort()).toEqual(["lease signer", "lease start date"]);
		expect(prompts[0]).toContain("evidence for lease start date");
		expect(response.answer).toBe("Verified lease answer.");
	});

	it("searches the original question once when Jev says decomposition is unnecessary", async () => {
		const model = fauxModel(fastAnswer("Fast."), finalAnswer("Verified."));
		const agent = agentWith({ model, jev: { backend: jevRouting("local", 0.1) } });
		const minSync = recordingMinSync();
		injectMinSync(agent, minSync.method);

		await agent.searchDocuments("where is the signed lease?");

		expect(minSync.queries).toEqual(["where is the signed lease?"]);
	});

	it("offers the public web in the datasource gate and prefetches its hits when Jev selects it", async () => {
		const url = "https://nodejs.org/en/about/previous-releases";
		const webQueries = registerFakeWebSearch([
			{ title: "Node.js Previous Releases", url, snippet: "Node.js 26 is the current LTS." },
		]);
		const prompts: string[] = [];
		const model = fauxModel(
			citeBaselineEvidence(prompts, url, (id) => `Node.js 26 is the current Active LTS [${id}].`),
			finalAnswer("Verified: 26."),
		);
		const agent = agentWith({
			model,
			// The fast answer is final, so its cited evidence stands as the run's results.
			jev: { backend: jevRouting("local", 0.1, 0.1, {}, 0.9) },
			webSearch: WEB_ONLY_CHAIN,
		});
		const minSync = recordingMinSync();
		injectMinSync(agent, minSync.method);

		const response = await agent.searchDocuments("What is the latest Node.js LTS?");

		// One web search for the original question, alongside the local sources.
		expect(webQueries).toEqual(["What is the latest Node.js LTS?"]);
		expect(minSync.queries).toEqual(["What is the latest Node.js LTS?"]);
		const fastPrompt = prompts[0] ?? "";
		expect(fastPrompt).toContain("Web initial candidates:");
		expect(fastPrompt).toContain(url);
		expect(fastPrompt).toContain("Node.js Previous Releases — Node.js 26 is the current LTS.");
		expect(fastPrompt).toContain("evidence for What is the latest Node.js LTS?");
		expect(
			response.diagnostics?.some(
				(diagnostic) => diagnostic.code === "datasources-selected" && diagnostic.message.includes("web (p=0.90)"),
			),
		).toBe(true);
		// The cited web evidence becomes a result whose source is the URL.
		expect(response.results.map((result) => result.source)).toContain(url);
		expect(response.answer).toContain("[1]");
	});

	it("searches no web when Jev does not select the web candidate, and still lists it as skipped", async () => {
		const webQueries = registerFakeWebSearch([{ title: "unused", url: "https://example.com/x" }]);
		const prompts: string[] = [];
		const model = fauxModel(
			capture(fastAnswer("Fast local answer."), prompts),
			capture(finalAnswer("Verified answer."), prompts),
		);
		const agent = agentWith({ model, jev: { backend: jevRouting("local", 0.1) }, webSearch: WEB_ONLY_CHAIN });
		const minSync = recordingMinSync();
		injectMinSync(agent, minSync.method);

		const response = await agent.searchDocuments("What is the latest Node.js LTS?");

		expect(minSync.queries).toEqual(["What is the latest Node.js LTS?"]);
		expect(webQueries).toEqual([]);
		const fastPrompt = prompts[0] ?? "";
		expect(fastPrompt).toContain("evidence for What is the latest Node.js LTS?");
		expect(fastPrompt).not.toContain("Web initial candidates");
		expect(fastPrompt).not.toContain("example.com");
		expect(
			response.diagnostics?.some(
				(diagnostic) =>
					diagnostic.code === "datasources-selected" && /skipped: web \(p=0\.00\)/u.test(diagnostic.message),
			),
		).toBe(true);
		// The web tools stay callable by the model itself, in both phases.
	});

	it("reports a failed web search and runs normally without its evidence", async () => {
		const webQueries = registerFakeWebSearch({ error: "all providers failed" });
		const prompts: string[] = [];
		const model = fauxModel(capture(fastAnswer("Fast local answer."), prompts), finalAnswer("Verified answer."));
		const agent = agentWith({
			model,
			jev: { backend: jevRouting("local", 0.1, 0.9, {}, 0.9) },
			webSearch: WEB_ONLY_CHAIN,
		});
		injectMinSync(agent, recordingMinSync().method);

		const response = await agent.searchDocuments("What is the latest Node.js LTS?");

		expect(webQueries).toEqual(["What is the latest Node.js LTS?"]);
		expect(prompts[0]).toContain("evidence for What is the latest Node.js LTS?");
		expect(prompts[0]).not.toContain("Web initial candidates");
		const failure = response.diagnostics?.find((diagnostic) => diagnostic.code === "web-search-failed");
		expect(failure?.message).toContain("all providers failed");
		expect(failure?.message).toContain("What is the latest Node.js LTS?");
		expect(response.answer).toBe("Verified answer.");
	});

	it("withholds the web candidate when a configured datasource owns the reserved id", async () => {
		const webQueries = registerFakeWebSearch([{ title: "unused", url: "https://example.com/x" }]);
		const prompts: string[] = [];
		const model = fauxModel(
			capture(fastAnswer("Configured web datasource answer."), prompts),
			finalAnswer("Verified."),
		);
		const configured = recordingDatasource(WEB_DATASOURCE_ID, "A chat datasource the operator called web", () => ({
			source: "/web/default/hit",
		}));
		const agent = agentWith({
			model,
			jev: { backend: jevRouting("local", 0.1, 0.9, { [WEB_DATASOURCE_ID]: 0.9 }) },
			webSearch: WEB_ONLY_CHAIN,
			datasourceSkills: [configured.skill],
		});
		injectMinSync(agent, recordingMinSync().method);

		const response = await agent.searchDocuments("what did the team say?");

		// The reserved id names the configured datasource: it was searched, and no
		// web search ran for it.
		expect(configured.queries).toEqual(["what did the team say?"]);
		expect(webQueries).toEqual([]);
		const taken = response.diagnostics?.find((diagnostic) => diagnostic.code === "web-datasource-id-taken");
		expect(taken?.message).toContain(WEB_DATASOURCE_ID);
		expect(prompts[0]).toContain("/web/default/hit");
	});

	it("lets the fast phase call web_search itself and turns the cited evidence into results", async () => {
		const url = "https://nodejs.org/en/about/previous-releases";
		const webQueries = registerFakeWebSearch([
			{ title: "Node.js Previous Releases", url, snippet: "Node.js 26 is the current LTS." },
		]);
		const prompts: string[] = [];
		const model = fauxModel(
			(context) => {
				prompts.push(lastUserText(context));
				return fauxAssistantMessage([fauxToolCall("web_search", { query: "latest Node.js LTS release" })], {
					stopReason: "toolUse",
				}) as AssistantMessage;
			},
			(context) => {
				prompts.push(lastUserText(context));
				const id = webEvidenceIdFromContext(context, url) ?? "e1";
				return fauxAssistantMessage(`The current LTS is Node.js 26 [${id}].`, {
					stopReason: "stop",
				}) as AssistantMessage;
			},
		);
		const agent = agentWith({
			model,
			// No correction needed: the fast answer is final, so its results stand.
			jev: { backend: jevRouting("local", 0.1, 0.1) },
			webSearch: WEB_ONLY_CHAIN,
		});
		injectMinSync(agent, recordingMinSync().method);

		const response = await agent.searchDocuments("What is the latest Node.js LTS?");

		expect(webQueries).toEqual(["latest Node.js LTS release"]);
		expect(response.results.map((result) => result.source)).toContain(url);
		expect(response.answer).toContain("Node.js 26");
	});

	it("does not mention web search in either phase when web tools are disabled", async () => {
		const prompts: string[] = [];
		const model = fauxModel(capture(fastAnswer("Fast."), prompts), capture(finalAnswer("Verified."), prompts));
		const agent = agentWith({ model, jev: { backend: jevRouting("local", 0.1) }, webSearch: false });
		injectMinSync(agent, recordingMinSync().method);

		const response = await agent.searchDocuments("What is the latest Node.js LTS?");

		// No web candidate at all: the gate does not even ask about it.
		expect(
			response.diagnostics?.some(
				(diagnostic) => diagnostic.code === "datasources-selected" && diagnostic.message.includes("web"),
			),
		).toBe(false);
	});

	it("keeps today's single-query local search when the routing verdict is unreachable", async () => {
		// The session's availability probe passes; only the routing verdict itself cannot be fetched.
		const down: JevBackend = {
			name: "down",
			async judge(request) {
				if (request.questions.some((question) => question.id === QUERY_ROUTE_QUESTION_ID)) {
					throw new Error("connection refused");
				}
				return jevRouting("local", 0.1).judge(request);
			},
		};
		const model = fauxModel(fastAnswer("Fast."), finalAnswer("Verified."));
		const agent = agentWith({ model, jev: { backend: down } });
		const minSync = recordingMinSync();
		injectMinSync(agent, minSync.method);

		const response = await agent.searchDocuments("where is the signed lease?");

		expect(minSync.queries).toEqual(["where is the signed lease?"]);
		expect(
			response.diagnostics?.some(
				(diagnostic) =>
					diagnostic.code === "query-route-fallback" && diagnostic.message.includes("connection refused"),
			),
		).toBe(true);
	});

	it("runs the full local plan when a non-local branch misses the confidence floor", async () => {
		const prompts: string[] = [];
		const decompositionPrompts: string[] = [];
		const decompositionModel = fauxModel(
			capture(
				fauxAssistantMessage('{"queries": ["Q3 budget approver", "Q4 budget approver"]}', { stopReason: "stop" }),
				decompositionPrompts,
			),
		);
		const model = fauxModel(
			capture(fastAnswer("Fast: approvers found."), prompts),
			capture(finalAnswer("Verified approvers."), prompts),
		);
		const slack = recordingDatasource("slack", "Company Slack: engineering and release channels");
		// An extra verdict at 0.6: below the floor, so it must not run as an extra turn.
		const routing = citationsRelevant(
			new MockBackend({
				[QUERY_ROUTE_QUESTION_ID]: {
					answer: "extra",
					distribution: { local: 0.4, extra: 0.6 },
					confidence: 0.2,
				},
				[DECOMPOSE_QUESTION_ID]: { answer: 0.9 },
				[FOLLOW_UP_QUESTION_ID]: { answer: 0.9 },
				[datasourceQuestionId("slack")]: { answer: 0.8 },
			}),
		);
		const agent = agentWith({
			model,
			jev: { backend: routing },
			queryDecomposition: { model: decompositionModel },
			datasourceSkills: [slack.skill],
		});
		const minSync = recordingMinSync();
		injectMinSync(agent, minSync.method);

		const response = await agent.searchDocuments("Who approved the Q3 and Q4 budgets?");

		// A floor fallback is a real local plan: decomposition and the datasource
		// check both ran, and every search query reached both sources.
		expect(decompositionPrompts).toHaveLength(1);
		expect([...minSync.queries].sort()).toEqual(["Q3 budget approver", "Q4 budget approver"]);
		expect([...slack.queries].sort()).toEqual(["Q3 budget approver", "Q4 budget approver"]);
		expect(prompts[0]).toContain("Baseline retrieval evidence");
		expect(response.answer).toBe("Verified approvers.");
		expect(
			response.diagnostics?.some(
				(diagnostic) =>
					diagnostic.code === "query-route-fallback" &&
					diagnostic.message.includes("confidence floor") &&
					diagnostic.message.includes("extra"),
			),
		).toBe(true);
		expect(
			response.diagnostics?.some(
				(diagnostic) =>
					diagnostic.code === "query-routed" &&
					diagnostic.message.includes("local") &&
					diagnostic.message.includes("p=0.60"),
			),
		).toBe(true);
	});

	it("keeps the bare single-query local fallback when the routing verdict itself is unusable", async () => {
		const unusable: JevBackend = {
			name: "unusable",
			async judge() {
				return {
					answers: [{ answer: "web", distribution: { web: 0.9, direct: 0.1 } }, { answer: 0.9 }],
				};
			},
		};
		const decompositionModel = fauxModel(fauxAssistantMessage('{"queries": ["never used"]}', { stopReason: "stop" }));
		const model = fauxModel(fastAnswer("Fast."), finalAnswer("Verified."));
		const slack = recordingDatasource("slack", "Company Slack: engineering channels");
		const agent = agentWith({
			model,
			jev: { backend: unusable },
			queryDecomposition: { model: decompositionModel },
			datasourceSkills: [slack.skill],
		});
		const minSync = recordingMinSync();
		injectMinSync(agent, minSync.method);

		const response = await agent.searchDocuments("where is the signed lease?");

		expect([...minSync.queries]).toEqual(["where is the signed lease?"]);
		expect(slack.queries).toEqual([]);
		expect(response.diagnostics?.some((diagnostic) => diagnostic.code === "query-route-fallback")).toBe(true);
	});

	it("ends after the fast answer when Jev says no correction, clarification, or further research is needed", async () => {
		const prompts: string[] = [];
		const source = join(docs, "who-approved-the-Q3-budget-.txt");
		const model = fauxModel(capture(fastAnswer("The Q3 budget was approved by Mina Park [e1]."), prompts));
		const agent = agentWith({ model, jev: { backend: jevRouting("local", 0.1, 0.1) } });
		injectMinSync(agent, recordingMinSync().method);

		const events = await collect(agent, "who approved the Q3 budget?");

		// Only the fast prompt reached the model: no verification phase ran.
		expect(prompts).toHaveLength(1);
		expect(events.some((event) => event.type === "preliminary")).toBe(false);
		const complete = events.find((event) => event.type === "complete");
		if (complete?.type !== "complete") throw new Error("expected a complete event");
		expect(complete.response.answer).toBe("The Q3 budget was approved by Mina Park [1].");
		expect(complete.response.results.map((result) => result.source)).toEqual([source]);
		// The stored evidence is what the retrieval step recorded, not the fast
		// answer's own text: the memory must hold the real chunk.
		const [stored] = storedEvidence(join(root, "memory.json"), complete.response.sessionId, 1);
		expect(stored?.source).toBe(source);
		expect(stored?.method).toBe("baseline");
		expect(stored?.content).toBe("evidence for who approved the Q3 budget?");
		expect(stored?.retrievalResultId).toBe("hit-who approved the Q3 budget?");
		expect(complete.response.diagnostics?.some((diagnostic) => diagnostic.code === "no-final-answer")).toBe(false);
		expect(
			complete.response.diagnostics?.some(
				(diagnostic) => diagnostic.code === "follow-up-skipped" && diagnostic.message.includes("0.10"),
			),
		).toBe(true);
	});

	it("continues to verification when Jev says the fast answer needs follow-up", async () => {
		const prompts: string[] = [];
		const model = fauxModel(
			capture(fastAnswer("The approver is not stated in the evidence."), prompts),
			capture(finalAnswer("Verified: Mina Park approved the Q3 budget."), prompts),
		);
		const agent = agentWith({ model, jev: { backend: jevRouting("local", 0.1, 0.8) } });
		injectMinSync(agent, recordingMinSync().method);

		const events = await collect(agent, "who approved the Q3 budget?");

		expect(prompts).toHaveLength(2);
		expect(events.some((event) => event.type === "preliminary")).toBe(true);
		const complete = events.find((event) => event.type === "complete");
		expect(complete?.type === "complete" && complete.response.answer).toBe(
			"Verified: Mina Park approved the Q3 budget.",
		);
	});

	it("names the answer, reranker, and dense embedder models on their progress steps", async () => {
		const rerankServer = await startRerankServer();
		try {
			const model = fauxModel(fastAnswer("Fast: approvers found."), finalAnswer("Verified approvers."));
			const agent = agentWith({
				model,
				jev: { backend: jevRouting("local", 0.1, 0.8) },
				rerank: rerankServer.rerank,
				minSync: {
					autoInstall: false,
					embedder: { id: "native:Qwen/Qwen3-Embedding-0.6B" },
					sparse: { id: "none" },
				},
			});
			injectMinSync(agent, recordingMinSync("Qwen/Qwen3-Embedding-0.6B").method);

			await agent.searchDocuments("who approved the Q3 budget?");

			const { searchProgress } = agent as unknown as { searchProgress: SearchProgressTracker };
			const steps = searchProgress.snapshot().steps;
			expect(steps.find((step) => step.id === "fast")?.model).toBe("faux-model");
			expect(steps.find((step) => step.id === "verify")?.model).toBe("faux-model");
			expect(steps.find((step) => step.id === "rerank")?.model).toBe("test-rerank");
			expect(steps.find((step) => step.id === "minsync")?.model).toBe("Qwen/Qwen3-Embedding-0.6B");
			expect(steps.find((step) => step.id === "route")).not.toHaveProperty("model");
		} finally {
			rerankServer.close();
		}
	});

	it("names the configured query decomposition model on the decompose progress step", async () => {
		const registration = registerFauxProvider({
			api: `faux-${randomUUID()}`,
			models: [{ id: "decompose-model" }],
		});
		registration.setResponses([
			fauxAssistantMessage('{"queries": ["Q3 budget approver", "Q4 budget approver"]}', { stopReason: "stop" }),
		]);
		registrations.push(registration);
		const model = fauxModel(fastAnswer("Fast: approvers found."), finalAnswer("Verified approvers."));
		const agent = agentWith({
			model,
			jev: { backend: jevRouting("local", 0.9) },
			queryDecomposition: { model: registration.getModel() },
		});
		injectMinSync(agent, recordingMinSync().method);

		await agent.searchDocuments("Who approved the Q3 and Q4 budgets?");

		const { searchProgress } = agent as unknown as { searchProgress: SearchProgressTracker };
		const step = searchProgress.snapshot().steps.find((entry) => entry.id === "decompose");
		expect(step).toMatchObject({ model: "decompose-model", status: "done", detail: "2 queries" });
	});

	it("uses the session model id on the decompose step when no decomposition model is configured", async () => {
		const registration = registerFauxProvider({
			api: `faux-${randomUUID()}`,
			models: [{ id: "session-model" }],
		});
		registration.setResponses([
			fauxAssistantMessage('{"queries": ["release date"]}', { stopReason: "stop" }),
			fastAnswer("Fast."),
			finalAnswer("Verified."),
		]);
		registrations.push(registration);
		const agent = agentWith({
			model: registration.getModel(),
			jev: { backend: jevRouting("local", 0.9) },
		});
		injectMinSync(agent, recordingMinSync().method);

		await agent.searchDocuments("when is the release?");

		const { searchProgress } = agent as unknown as { searchProgress: SearchProgressTracker };
		expect(searchProgress.snapshot().steps.find((entry) => entry.id === "decompose")?.model).toBe("session-model");
	});

	describe("follow-up check and citation relevance run concurrently", () => {
		function timeline(inner: JevBackend, holdMs = 400): { backend: JevBackend; events: string[] } {
			const events: string[] = [];
			let followUpStarted: () => void = () => {};
			const followUpSeen = new Promise<void>((resolve) => {
				followUpStarted = resolve;
			});
			const backend: JevBackend = {
				name: inner.name,
				async judge(request) {
					if (request.questions.some((question) => question.id?.startsWith(CITATION_QUESTION_ID_PREFIX))) {
						events.push("citation:start");
						await Promise.race([followUpSeen, new Promise((resolve) => setTimeout(resolve, holdMs))]);
						const verdict = await inner.judge(request);
						events.push("citation:end");
						return verdict;
					}
					if (request.questions.some((question) => question.id === FOLLOW_UP_QUESTION_ID)) {
						events.push("follow_up:start");
						followUpStarted();
						const verdict = await inner.judge(request);
						events.push("follow_up:end");
						return verdict;
					}
					return inner.judge(request);
				},
			};
			return { backend, events };
		}

		it("starts the follow-up check while citation relevance is still in flight and still ends on the fast answer", async () => {
			const calls = timeline(jevRouting("local", 0.1, 0.1));
			const model = fauxModel(fastAnswer("The Q3 budget was approved by Mina Park [e1]."));
			const agent = agentWith({ model, jev: { backend: calls.backend } });
			injectMinSync(agent, recordingMinSync().method);

			const response = await agent.searchDocuments("who approved the Q3 budget?");

			expect(calls.events).toContain("follow_up:start");
			expect(calls.events.indexOf("follow_up:start")).toBeLessThan(calls.events.indexOf("citation:end"));
			expect(response.answer).toBe("The Q3 budget was approved by Mina Park [1].");
			expect(response.diagnostics?.some((diagnostic) => diagnostic.code === "follow-up-skipped")).toBe(true);
		});

		it("records citation diagnostics before follow-up diagnostics even when the follow-up verdict lands first", async () => {
			const inner = jevRouting("local", 0.1, 0.1, { slack: 0.9 });
			let followUpEnded: () => void = () => {};
			const followUpDone = new Promise<void>((resolve) => {
				followUpEnded = resolve;
			});
			const isCitation = (id: string | undefined): boolean => id?.startsWith(CITATION_QUESTION_ID_PREFIX) === true;
			const backend: JevBackend = {
				name: inner.name,
				async judge(request) {
					if (request.questions.some((question) => isCitation(question.id))) {
						await Promise.race([followUpDone, new Promise((resolve) => setTimeout(resolve, 400))]);
						const rest = await inner.judge({
							...request,
							questions: request.questions.filter((question) => !isCitation(question.id)),
						});
						let next = 0;
						return {
							...rest,
							answers: request.questions.map((question) => {
								if (!isCitation(question.id)) return rest.answers[next++] ?? { answer: 0 };
								return { answer: question.question.includes("Moved in May") ? 0.02 : 0.95 };
							}),
						};
					}
					const verdict = await inner.judge(request);
					if (request.questions.some((question) => question.id === FOLLOW_UP_QUESTION_ID)) followUpEnded();
					return verdict;
				},
			};
			const model = fauxModel(fastAnswer("Mina Park approved the Q3 budget [e2]. The office moved in May [e3]."));
			const agent = agentWith({ model, jev: { backend }, datasourceSkills: [evidenceDatasource()] });
			injectMinSync(agent, recordingMinSync().method);

			const response = await agent.searchDocuments("who approved the Q3 budget?");

			const codes = response.diagnostics?.map((diagnostic) => diagnostic.code) ?? [];
			expect(codes).toContain("citation-irrelevant");
			expect(codes).toContain("follow-up-skipped");
			expect(codes.indexOf("citation-irrelevant")).toBeLessThan(codes.indexOf("follow-up-skipped"));
		});

		it("judges the fast answer as the model wrote it, with its [eN] markers and before citation filtering", async () => {
			const states: string[] = [];
			const inner = jevRouting("local", 0.1, 0.1);
			const backend: JevBackend = {
				name: inner.name,
				async judge(request) {
					if (request.questions.some((question) => question.id === FOLLOW_UP_QUESTION_ID)) {
						states.push(String(request.state));
					}
					return inner.judge(request);
				},
			};
			const model = fauxModel(fastAnswer("The Q3 budget was approved by Mina Park [e1]."));
			const agent = agentWith({ model, jev: { backend } });
			injectMinSync(agent, recordingMinSync().method);

			await agent.searchDocuments("who approved the Q3 budget?");

			expect(states).toHaveLength(1);
			expect(states[0]).toContain("First answer:\nThe Q3 budget was approved by Mina Park [e1].");
			expect(states[0]).not.toContain("Mina Park [1].");
		});

		it("verifies the fast answer and reports the fallback when the follow-up check itself fails", async () => {
			const inner = jevRouting("local", 0.1, 0.1);
			const failing: JevBackend = {
				name: "follow-up-exploding",
				async judge(request) {
					if (request.questions.some((question) => question.id === FOLLOW_UP_QUESTION_ID)) {
						throw new Error("follow-up backend exploded");
					}
					return inner.judge(request);
				},
			};
			const prompts: string[] = [];
			const model = fauxModel(
				capture(fastAnswer("The Q3 budget was approved by Mina Park [e1]."), prompts),
				capture(finalAnswer("Verified: Mina Park approved the Q3 budget."), prompts),
			);
			const agent = agentWith({ model, jev: { backend: failing } });
			injectMinSync(agent, recordingMinSync().method);

			const response = await agent.searchDocuments("who approved the Q3 budget?");

			expect(prompts).toHaveLength(2);
			expect(response.answer).toBe("Verified: Mina Park approved the Q3 budget.");
			const fallback = response.diagnostics?.find((diagnostic) => diagnostic.code === "follow-up-check-fallback");
			expect(fallback?.message).toContain("follow-up backend exploded");
		});
	});

	/** Cites the two baseline slack chunks: budget is `e2`, office is `e3`. */
	function twoEvidenceAnswer(): FauxResponseStep {
		return finalAnswer("Mina Park approved the Q3 budget [e2]. The office moved in May [e3].");
	}

	function evidenceDatasource(): DatasourceSkill {
		const { skill } = recordingDatasource("slack", "Company Slack");
		return {
			...skill,
			retrievalMethods: () =>
				skill.retrievalMethods().map((method) => ({
					...method,
					async retrieve(): Promise<RetrievalResult[]> {
						return [
							{
								id: "budget",
								source: "/slack/default/budget",
								content: "Mina Park approved the Q3 budget",
								score: 1,
								metadata: { method: "search_datasource_slack" },
							},
							{
								id: "office",
								source: "/slack/default/office",
								content: "Moved in May",
								score: 0.9,
								metadata: { method: "search_datasource_slack" },
							},
						];
					},
				})),
		};
	}

	describe("citation relevance", () => {
		/** Scores every citation question by whether its evidence text contains `unrelated`. */
		function citationJudge(unrelated: string): { backend: JevBackend; asked: string[] } {
			const asked: string[] = [];
			const inner = jevRouting("local", 0.1, 0.9, { slack: 0.9 });
			const backend: JevBackend = {
				name: inner.name,
				async judge(request) {
					const isCitation = (id: string | undefined): boolean =>
						id?.startsWith(CITATION_QUESTION_ID_PREFIX) === true;
					if (!request.questions.some((question) => isCitation(question.id))) return inner.judge(request);
					const rest = await inner.judge({
						...request,
						questions: request.questions.filter((question) => !isCitation(question.id)),
					});
					let next = 0;
					return {
						...rest,
						answers: request.questions.map((question) => {
							if (!isCitation(question.id)) return rest.answers[next++] ?? { answer: 0 };
							asked.push(question.question);
							return { answer: question.question.includes(unrelated) ? 0.02 : 0.95 };
						}),
					};
				},
			};
			return { backend, asked };
		}

		it("removes a cited chunk Jev finds unrelated from the answer, the results, and the memory judgment", async () => {
			const judge = citationJudge("Moved in May");
			const model = fauxModel(fastAnswer("Not sure."), twoEvidenceAnswer());
			const agent = agentWith({ model, jev: { backend: judge.backend }, datasourceSkills: [evidenceDatasource()] });
			injectMinSync(agent, recordingMinSync().method);

			const response = await agent.searchDocuments("who approved the Q3 budget?");

			expect(judge.asked).toHaveLength(2);
			expect(response.answer).toBe("Mina Park approved the Q3 budget [1]. The office moved in May.");
			expect(response.results.map((result) => result.title)).toEqual(["budget"]);
			const removed = response.diagnostics?.find((diagnostic) => diagnostic.code === "citation-irrelevant");
			expect(removed?.message).toContain("/slack/default/office");
			expect(removed?.message).not.toContain("/slack/default/budget");
			const judged = response.diagnostics?.find((diagnostic) => diagnostic.code === "evidence-judged");
			expect(judged?.message).toContain("of 1 cited evidence");
		});

		it("keeps every citation and says why when Jev cannot judge relevance", async () => {
			const inner = jevRouting("local", 0.1, 0.9, { slack: 0.9 });
			const failing: JevBackend = {
				name: "flaky",
				async judge(request) {
					if (request.questions.some((question) => question.id?.startsWith(CITATION_QUESTION_ID_PREFIX))) {
						throw new Error("citation backend exploded");
					}
					return inner.judge(request);
				},
			};
			const model = fauxModel(fastAnswer("Not sure."), twoEvidenceAnswer());
			const agent = agentWith({ model, jev: { backend: failing }, datasourceSkills: [evidenceDatasource()] });
			injectMinSync(agent, recordingMinSync().method);

			const response = await agent.searchDocuments("who approved the Q3 budget?");

			expect(response.answer).toBe("Mina Park approved the Q3 budget [1]. The office moved in May [2].");
			expect(response.results).toHaveLength(2);
			const fallback = response.diagnostics?.find((diagnostic) => diagnostic.code === "citation-relevance-fallback");
			expect(fallback?.message).toContain("citation backend exploded");
		});
	});
	describe("evidence judgment for retrieval memory", () => {
		/** Records every evidence question Jev is asked, answering each from `byEvidence` (default 0.9). */
		function evidenceJudge(
			inner: JevBackend,
			probabilityFor: (questionText: string) => number,
		): { backend: JevBackend; calls: { state: string; questions: string[] }[] } {
			const calls: { state: string; questions: string[] }[] = [];
			const backend: JevBackend = {
				name: inner.name,
				async judge(request) {
					const evidence = request.questions.filter((question) =>
						question.id.startsWith(EVIDENCE_QUESTION_ID_PREFIX),
					);
					if (evidence.length === 0) return inner.judge(request);
					calls.push({ state: String(request.state), questions: evidence.map((question) => question.question) });
					const rest = await inner.judge({
						...request,
						questions: request.questions.filter(
							(question) => !question.id.startsWith(EVIDENCE_QUESTION_ID_PREFIX),
						),
					});
					let next = 0;
					return {
						...rest,
						answers: request.questions.map((question) =>
							question.id.startsWith(EVIDENCE_QUESTION_ID_PREFIX)
								? { answer: probabilityFor(question.question) }
								: (rest.answers[next++] ?? { answer: 0 }),
						),
					};
				},
			};
			return { backend, calls };
		}

		it("judges every cited evidence in one Jev call and stores only what supports the question (p >= 0.7)", async () => {
			const judge = evidenceJudge(jevRouting("local", 0.1, 0.9, { slack: 0.9 }), (text) =>
				text.includes("Mina Park approved") ? 0.7 : 0.69,
			);
			const slack = evidenceDatasource();
			const model = fauxModel(fastAnswer("Not sure."), twoEvidenceAnswer());
			const agent = agentWith({
				model,
				jev: { backend: judge.backend },
				datasourceSkills: [slack],
			});
			injectMinSync(agent, recordingMinSync().method);

			const response = await agent.searchDocuments("who approved the Q3 budget?");

			expect(judge.calls).toHaveLength(1);
			expect(judge.calls[0]?.questions).toHaveLength(2);
			expect(judge.calls[0]?.state).toContain('"who approved the Q3 budget?"');
			expect(judge.calls[0]?.state).not.toContain("Moved in May");
			const stored = new RetrievalMemory({ storagePath: join(root, "memory.json") });
			stored.load();
			expect(stored.getJudgedEvidence().map((record) => record.title)).toEqual(["budget"]);
			expect(stored.getJudgedEvidence()[0]).toMatchObject({
				question: "who approved the Q3 budget?",
				method: "search_datasource_slack",
				source: "/slack/default/budget",
				probability: 0.7,
			});
			const judged = response.diagnostics?.find((diagnostic) => diagnostic.code === "evidence-judged");
			expect(judged?.message).toContain("1 supported");
		});

		it("stores nothing and says why when Jev cannot judge the evidence", async () => {
			const failing: JevBackend = {
				name: "flaky",
				async judge(request) {
					if (request.questions.some((question) => question.id.startsWith(EVIDENCE_QUESTION_ID_PREFIX))) {
						throw new Error("evidence backend exploded");
					}
					return jevRouting("local", 0.1, 0.9, { slack: 0.9 }).judge(request);
				},
			};
			const slack = evidenceDatasource();
			const model = fauxModel(fastAnswer("Not sure."), twoEvidenceAnswer());
			const agent = agentWith({
				model,
				jev: { backend: failing },
				datasourceSkills: [slack],
			});
			injectMinSync(agent, recordingMinSync().method);

			const response = await agent.searchDocuments("who approved the Q3 budget?");

			const fallback = response.diagnostics?.find((diagnostic) => diagnostic.code === "evidence-judgment-fallback");
			expect(fallback?.message).toContain("evidence backend exploded");
			const stored = new RetrievalMemory({ storagePath: join(root, "memory.json") });
			stored.load();
			expect(stored.getJudgedEvidence()).toEqual([]);
		});

		it("attributes cited evidence to the search query that surfaced it", async () => {
			const judge = evidenceJudge(jevRouting("local", 0.9, 0.9, { slack: 0.9 }), () => 0.95);
			const decompositionModel = fauxModel(
				fauxAssistantMessage('{"queries": ["Q3 budget approver", "office move date"]}', { stopReason: "stop" }),
			);
			const slack = recordingDatasource("slack", "Company Slack");
			const model = fauxModel(fastAnswer("Not sure."), finalAnswer("Found it [e4]."));
			const agent = agentWith({
				model,
				jev: { backend: judge.backend },
				queryDecomposition: { model: decompositionModel },
				datasourceSkills: [slack.skill],
			});
			injectMinSync(agent, recordingMinSync().method);

			await agent.searchDocuments("When did the office move and who approved the budget?");

			const stored = new RetrievalMemory({ storagePath: join(root, "memory.json") });
			stored.load();
			expect(stored.getJudgedEvidence()[0]).toMatchObject({
				question: "When did the office move and who approved the budget?",
				searchQuery: "office move date",
				method: "search_datasource_slack",
			});
			expect(judge.calls[0]?.questions[0]).toContain("office move date");
		});

		function followUpTimeline(inner: JevBackend, holdMs = 400): { backend: JevBackend; events: string[] } {
			const events: string[] = [];
			let evidenceStarted: () => void = () => {};
			const evidenceSeen = new Promise<void>((resolve) => {
				evidenceStarted = resolve;
			});
			const backend: JevBackend = {
				name: inner.name,
				async judge(request) {
					if (request.questions.some((question) => question.id === FOLLOW_UP_QUESTION_ID)) {
						events.push("follow_up:start");
						await Promise.race([evidenceSeen, new Promise((resolve) => setTimeout(resolve, holdMs))]);
						const verdict = await inner.judge(request);
						events.push("follow_up:end");
						return verdict;
					}
					if (request.questions.some((question) => question.id.startsWith(EVIDENCE_QUESTION_ID_PREFIX))) {
						events.push("evidence:start");
						evidenceStarted();
						const verdict = await inner.judge(request);
						events.push("evidence:end");
						return verdict;
					}
					return inner.judge(request);
				},
			};
			return { backend, events };
		}

		it("starts the evidence judgment while the follow-up check is still in flight on a final fast answer", async () => {
			const calls = followUpTimeline(jevRouting("local", 0.1, 0.1));
			const model = fauxModel(fastAnswer("The Q3 budget was approved by Mina Park [e1]."));
			const agent = agentWith({ model, jev: { backend: calls.backend } });
			injectMinSync(agent, recordingMinSync().method);

			const response = await agent.searchDocuments("who approved the Q3 budget?");

			expect(calls.events).toContain("evidence:start");
			expect(calls.events.indexOf("evidence:start")).toBeLessThan(calls.events.indexOf("follow_up:end"));
			expect(response.answer).toBe("The Q3 budget was approved by Mina Park [1].");
			const codes = response.diagnostics?.map((diagnostic) => diagnostic.code) ?? [];
			expect(codes).toContain("follow-up-skipped");
			expect(codes).toContain("evidence-judged");
			expect(codes.indexOf("follow-up-skipped")).toBeLessThan(codes.indexOf("evidence-judged"));
		});

		it("discards the speculative judgment when verification runs and stores only the final answer's evidence", async () => {
			const judge = evidenceJudge(jevRouting("local", 0.1, 0.9, { slack: 0.9 }), () => 0.95);
			const model = fauxModel(
				fastAnswer("The office moved in May [e3]."),
				finalAnswer("Mina Park approved the Q3 budget [e2]."),
			);
			const agent = agentWith({ model, jev: { backend: judge.backend }, datasourceSkills: [evidenceDatasource()] });
			injectMinSync(agent, recordingMinSync().method);

			await agent.searchDocuments("who approved the Q3 budget?");

			expect(judge.calls).toHaveLength(2);
			expect(judge.calls[0]?.state).toContain("The office moved in May");
			expect(judge.calls[1]?.state).toContain("Mina Park approved the Q3 budget");
			const stored = new RetrievalMemory({ storagePath: join(root, "memory.json") });
			stored.load();
			expect(stored.getJudgedEvidence().map((record) => record.title)).toEqual(["budget"]);
		});
	});

	describe("learning-to-rank log", () => {
		/** Answers each citation question by `relevance`, each evidence question by `support`, the rest by `inner`. */
		function labellingJudge(
			inner: JevBackend,
			relevance: (questionText: string) => number,
			support: (questionText: string) => number,
		): JevBackend {
			return {
				name: inner.name,
				async judge(request) {
					const own = (id: string): boolean =>
						id.startsWith(CITATION_QUESTION_ID_PREFIX) || id.startsWith(EVIDENCE_QUESTION_ID_PREFIX);
					const rest = await inner.judge({ ...request, questions: request.questions.filter((q) => !own(q.id)) });
					let next = 0;
					return {
						...rest,
						answers: request.questions.map((question) => {
							if (question.id.startsWith(CITATION_QUESTION_ID_PREFIX))
								return { answer: relevance(question.question) };
							if (question.id.startsWith(EVIDENCE_QUESTION_ID_PREFIX))
								return { answer: support(question.question) };
							return rest.answers[next++] ?? { answer: 0 };
						}),
					};
				},
			};
		}

		function loggedRuns(): RankingRunRecord[] {
			const store = new RankingLogStore(rankingLogPath(join(root, "memory.json")));
			try {
				return [...store.list().runs];
			} finally {
				store.close();
			}
		}

		it("logs the whole reranked pool with serve-time channel ranks, exposure, and graded outcome labels", async () => {
			const rerankServer = await startRerankServer();
			try {
				const prompts: string[] = [];
				const budget = "/slack/default/budget";
				const office = "/slack/default/office";
				// The draft cites the office chunk; the final answer cites the budget chunk and the office chunk again.
				const model = fauxModel(
					citeBaselineEvidence(prompts, office, (id) => `The office moved in May [${id}].`),
					(context) => {
						const prompt = context.messages
							.flatMap((message) =>
								message.role === "user" && typeof message.content !== "string"
									? message.content.map((part) => (part.type === "text" ? part.text : ""))
									: [],
							)
							.join("\n");
						const budgetId = baselineEvidenceId(prompts[0] ?? prompt, budget) ?? "e1";
						const officeId = baselineEvidenceId(prompts[0] ?? prompt, office) ?? "e2";
						return fauxAssistantMessage(
							`Mina Park approved the Q3 budget [${budgetId}]. Moved in May [${officeId}].`,
							{
								stopReason: "stop",
							},
						) as AssistantMessage;
					},
				);
				const judge = labellingJudge(
					jevRouting("local", 0.1, 0.9, { slack: 0.9 }),
					(text) => (text.includes("Moved in May") ? 0.1 : 0.9),
					() => 0.85,
				);
				const agent = agentWith({
					model,
					jev: { backend: judge },
					datasourceSkills: [evidenceDatasource()],
					rerank: rerankServer.rerank,
				});
				injectMinSync(agent, recordingMinSync().method);

				const response = await agent.searchDocuments("who approved the Q3 budget?");
				expect(response.diagnostics?.map((diagnostic) => diagnostic.code)).not.toContain("ranking-log-failed");

				const [run] = loggedRuns();
				expect(run).toMatchObject({
					runId: response.sessionId,
					question: "who approved the Q3 budget?",
					datasources: ["slack"],
					reranker: { provider: "openrouter", model: "test-rerank" },
					judgments: { citationRelevance: "judged", support: "judged" },
				});
				const bySource = new Map(run?.candidates.map((candidate) => [candidate.source, candidate]));
				// Every pool member is logged, cited or not: the negatives are what a ranker learns from.
				expect([...bySource.keys()].sort()).toEqual(
					[join(docs, "who-approved-the-Q3-budget-.txt"), budget, office].sort(),
				);
				const budgetRow = bySource.get(budget);
				expect(budgetRow?.observations[0]).toMatchObject({
					stage: "prefetch",
					surface: "datasource:slack",
					method: "search_datasource_slack",
					rank: 1,
					score: 1,
				});
				expect(budgetRow?.rerank?.rank).toBeGreaterThan(0);
				expect(budgetRow?.exposures[0]?.surface).toBe("baseline");
				expect(budgetRow?.origin).toBe("slack");
				expect(budgetRow?.labels).toEqual({ citedFinal: true, modelCited: true, relevance: 0.9, support: 0.85 });
				// Cited twice, found unrelated both times, so the final answer dropped it: a labelled negative.
				expect(bySource.get(office)?.labels).toMatchObject({ citedFinal: false, modelCited: true, relevance: 0.1 });
				expect(bySource.get(join(docs, "who-approved-the-Q3-budget-.txt"))?.labels).toEqual({
					citedFinal: false,
					modelCited: false,
				});

				const dataset = buildLtrDataset(loggedRuns(), { validFraction: 0 });
				expect(dataset.manifest.vocabularies.origin).toEqual({ "local files": 0, slack: 1 });
				const rowBySource = new Map(dataset.train.rows.map((row) => [row.source, row]));
				expect(dataset.train.groups).toEqual([3]);
				expect([rowBySource.get(budget)?.label, rowBySource.get(office)?.label]).toEqual([3, 0]);
				expect(rowBySource.get(budget)?.features[LTR_FEATURE_NAMES.indexOf("origin_id")]).toBe(1);
				expect(rowBySource.get(budget)?.features[LTR_FEATURE_NAMES.indexOf("primary_norm_score")]).toBe(1);
				expect(rowBySource.get(office)?.features[LTR_FEATURE_NAMES.indexOf("primary_norm_score")]).toBe(0);
			} finally {
				rerankServer.close();
			}
		});

		it("logs what a retrieval tool showed the model during verification as a tool observation and exposure", async () => {
			const model = fauxModel(
				fastAnswer("Not sure."),
				fauxAssistantMessage([fauxToolCall("search_datasource_slack", { query: "budget approver" })], {
					stopReason: "toolUse",
				}),
				(context) => {
					const text = context.messages
						.flatMap((message) =>
							message.role === "toolResult"
								? message.content.map((part) => (part.type === "text" ? part.text : ""))
								: [],
						)
						.join("\n");
					const id = /\[(e\d+)\] \/slack\/default\/budget/u.exec(text)?.[1] ?? "e1";
					return fauxAssistantMessage(`Mina Park approved the Q3 budget [${id}].`, {
						stopReason: "stop",
					}) as AssistantMessage;
				},
			);
			const agent = agentWith({
				model,
				jev: {
					backend: labellingJudge(
						jevRouting("local", 0.1),
						() => 0.9,
						() => 0.9,
					),
				},
				datasourceSkills: [evidenceDatasource()],
			});
			injectMinSync(agent, recordingMinSync().method);

			await agent.searchDocuments("who approved the Q3 budget?");

			const [run] = loggedRuns();
			const budget = run?.candidates.find((candidate) => candidate.source === "/slack/default/budget");
			expect(budget?.observations).toEqual([
				expect.objectContaining({
					stage: "tool",
					surface: "search_datasource_slack",
					query: "budget approver",
					rank: 1,
				}),
			]);
			expect(budget?.exposures).toEqual([
				{ surface: "search_datasource_slack", query: "budget approver", position: 1 },
			]);
			expect(budget?.labels.citedFinal).toBe(true);
			expect(
				run?.candidates.find((candidate) => candidate.source === "/slack/default/office")?.labels.citedFinal,
			).toBe(false);
		});

		it("logs nothing when the ranking log is turned off", async () => {
			const model = fauxModel(fastAnswer("Not sure."), finalAnswer("Verified."));
			const agent = agentWith({ model, rankingLog: false });
			injectMinSync(agent, recordingMinSync().method);

			await agent.searchDocuments("who approved the Q3 budget?");

			expect(existsSync(rankingLogPath(join(root, "memory.json")))).toBe(false);
		});

		it("logs the decomposed search queries as the run's plan", async () => {
			const decompositionModel = fauxModel(
				fauxAssistantMessage('{"queries": ["release date", "release owner"]}', { stopReason: "stop" }),
			);
			const model = fauxModel(fastAnswer("Fast."), finalAnswer("Verified."));
			const agent = agentWith({
				model,
				jev: { backend: jevRouting("local", 0.9) },
				queryDecomposition: { model: decompositionModel },
			});
			injectMinSync(agent, recordingMinSync().method);

			await agent.searchDocuments("when is the release and who owns it?");

			const [run] = loggedRuns();
			expect(run?.searchQueries).toEqual(["release date", "release owner"]);
		});

		it("attributes a local file to local files when the search path is reached through a symlink", async () => {
			// MinSync reports real paths (macOS: /var -> /private/var), the configured search path may be a link.
			const linked = join(root, "linked-docs");
			symlinkSync(docs, linked);
			const realSource = join(realpathSync(docs), "budget.txt");
			const model = fauxModel(fastAnswer("Not sure."), finalAnswer("Verified."));
			const agent = agentWith({ model, searchPaths: [linked] });
			injectMinSync(agent, {
				...recordingMinSync().method,
				retrieve: async (): Promise<RetrievalResult[]> => [
					{ id: "a", source: realSource, content: "Mina approved.", score: 1, metadata: {} },
					{ id: "b", source: join(realpathSync(docs), "x.txt"), content: "Other.", score: 0.5, metadata: {} },
				],
			});

			await agent.searchDocuments("who approved the Q3 budget?");

			const [run] = loggedRuns();
			expect(run?.candidates.map((candidate) => candidate.origin)).toEqual(["local files", "local files"]);
		});
	});

	describe("memory as reference context", () => {
		function seededMemory(records: readonly Partial<JudgedEvidenceRecord>[]): string {
			const memoryPath = join(root, "memory.json");
			const memory = new RetrievalMemory({ storagePath: memoryPath });
			memory.load();
			memory.recordJudgedEvidence(
				records.map((partial, index) => ({
					id: `seed-${index}`,
					sessionId: `seed-session-${index}`,
					conversationId: "earlier-conversation",
					question: "when is the release",
					searchQuery: "when is the release",
					method: "search_datasource_slack",
					source: "/slack/default/release-plan",
					stableEvidenceId: `slack:seed-${index}`,
					resultNumber: 1,
					title: "Release plan",
					excerpt: "The release moved to Friday.",
					probability: 0.9,
					createdAt: 1_000 + index,
					...partial,
				})),
			);
			memory.save();
			return memoryPath;
		}

		it("shows similar past questions in the model's context and never reorders retrieval results", async () => {
			const memoryPath = seededMemory([{}]);
			const contexts: string[] = [];
			const slack = recordingDatasource("slack", "Company Slack");
			const model = fauxModel((context) => {
				contexts.push(context.messages.map((message) => JSON.stringify(message.content)).join("\n"));
				return fastAnswer("Friday.") as AssistantMessage;
			});
			const agent = agentWith({
				model,
				memoryPath,
				jev: { backend: jevRouting("local", 0.1, 0.1, { slack: 0.9 }) },
				datasourceSkills: [slack.skill],
			});
			injectMinSync(agent, recordingMinSync().method);

			await agent.searchDocuments("when is the release date?");

			const seen = contexts[0] ?? "";
			expect(seen).toContain("<memory_context>");
			expect(seen).toContain("Similar Past Questions");
			expect(seen).toContain("The release moved to Friday.");
		});

		it("shows what the current conversation already found, even for an unrelated follow-up", async () => {
			const memoryPath = seededMemory([]);
			const contexts: string[] = [];
			const slack = evidenceDatasource();
			const judge = {
				name: "judge",
				async judge(request: Parameters<JevBackend["judge"]>[0]) {
					const inner = jevRouting("local", 0.1, 0.9, { slack: 0.9 });
					const evidence = request.questions.filter((question) =>
						question.id.startsWith(EVIDENCE_QUESTION_ID_PREFIX),
					);
					if (evidence.length === 0) return inner.judge(request);
					const rest = await inner.judge({
						...request,
						questions: request.questions.filter(
							(question) => !question.id.startsWith(EVIDENCE_QUESTION_ID_PREFIX),
						),
					});
					let next = 0;
					return {
						...rest,
						answers: request.questions.map((question) =>
							question.id.startsWith(EVIDENCE_QUESTION_ID_PREFIX)
								? { answer: 0.9 }
								: (rest.answers[next++] ?? { answer: 0 }),
						),
					};
				},
			} satisfies JevBackend;
			const model = fauxModel(
				fastAnswer("Not sure."),
				twoEvidenceAnswer(),
				(context) => {
					contexts.push(context.messages.map((message) => JSON.stringify(message.content)).join("\n"));
					return fastAnswer("Something else.") as AssistantMessage;
				},
				finalAnswer("Something else."),
			);
			const agent = agentWith({
				model,
				memoryPath,
				jev: { backend: judge },
				datasourceSkills: [slack],
			});
			injectMinSync(agent, recordingMinSync().method);

			await agent.searchDocuments("who approved the Q3 budget?");
			await agent.searchDocuments("what is the weather on Mars?");

			const seen = contexts[0] ?? "";
			expect(seen).toContain("Current Conversation Memory");
			expect(seen).toContain("budget");
		});
	});
});
