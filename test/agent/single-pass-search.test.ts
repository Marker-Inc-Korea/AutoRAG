import { randomUUID } from "node:crypto";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
	type AssistantMessage,
	type FauxProviderRegistration,
	type FauxResponseStep,
	fauxAssistantMessage,
	fauxToolCall,
} from "@earendil-works/pi-ai";
import { registerFauxProvider } from "@earendil-works/pi-ai/compat";
import type { BackendRequest, BackendResponse, JevBackend } from "jev-use";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent, type AutoRAGAgentOptions } from "../../src/agent/agent.ts";
import { CITATION_QUESTION_ID_PREFIX } from "../../src/agent/citation-relevance.ts";
import { datasourceQuestionId, QUERY_ROUTE_QUESTION_ID } from "../../src/agent/query-routing.ts";
import type { SearchDocumentsStreamEvent } from "../../src/agent/search-documents.ts";
import type {
	DatasourceIndexResult,
	DatasourceSkill,
	PollingMetadata,
	SourceDescription,
} from "../../src/datasource/types.ts";
import type {
	RetrievalMethod,
	RetrievalMethodDescriptor,
	RetrievalOptions,
	RetrievalResult,
} from "../../src/retrieval/types.ts";
import { baselineJev } from "../helpers/baseline-jev.ts";

let root: string;
let docs: string;
let registrations: FauxProviderRegistration[];

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-single-pass-"));
	docs = join(root, "docs");
	registrations = [];
	mkdirSync(docs, { recursive: true });
	writeFileSync(
		join(docs, "refund-policy.txt"),
		[
			"Refund exceptions require director approval before payout.",
			"Finance acknowledged the policy in the July review.",
		].join("\n"),
	);
});

afterEach(() => {
	for (const reg of registrations) reg.unregister();
	rmSync(root, { recursive: true, force: true });
});

function fauxModel(reasoning: boolean, ...responses: FauxResponseStep[]) {
	const reg = registerFauxProvider({
		api: `faux-${randomUUID()}`,
		models: [{ id: "faux-model", reasoning }],
	});
	reg.setResponses(responses);
	registrations.push(reg);
	return reg.getModel();
}

function recordThinking(step: FauxResponseStep, log: (string | undefined)[]): FauxResponseStep {
	return (_context, options) => {
		log.push(options?.reasoning);
		return step as AssistantMessage;
	};
}

function finalAnswer(answer: string): FauxResponseStep {
	return fauxAssistantMessage(`${answer} [file:${join(docs, "refund-policy.txt")}]`, { stopReason: "stop" });
}

class DelayedDatasourceMethod implements RetrievalMethod {
	private readonly datasourceId: string;
	private readonly rows: readonly RetrievalResult[];
	private readonly delayMs: number;

	constructor(datasourceId: string, rows: readonly RetrievalResult[], delayMs: number) {
		this.datasourceId = datasourceId;
		this.rows = rows;
		this.delayMs = delayMs;
	}

	describe(): RetrievalMethodDescriptor {
		return {
			name: `${this.datasourceId}.keyword`,
			type: "bm25",
			description: `${this.datasourceId} test method`,
			status: "active",
			capabilities: ["keyword"],
			datasourceId: this.datasourceId,
			tags: [this.datasourceId],
		};
	}

	async retrieve(_query: string, options: RetrievalOptions): Promise<RetrievalResult[]> {
		if (this.delayMs > 0) {
			await new Promise<void>((resolve) => setTimeout(resolve, this.delayMs));
		}
		return this.rows.slice(0, options.topK ?? this.rows.length);
	}
}

function makeDatasourceSkill(datasourceId: string, rows: readonly RetrievalResult[], delayMs = 0): DatasourceSkill {
	const method = new DelayedDatasourceMethod(datasourceId, rows, delayMs);
	return {
		describe() {
			return {
				name: datasourceId,
				type: "chat",
				description: `${datasourceId} messages`,
				capabilities: ["keyword", "polling"],
				tags: [datasourceId],
				status: "active",
				datasourceId,
				instanceId: "acct-1",
				instances: ["acct-1"],
			};
		},
		polling(): PollingMetadata {
			return { mode: "poll", intervalMs: 60_000 };
		},
		skillManifest() {
			return {
				name: `datasource-${datasourceId}`,
				description: `Search ${datasourceId}`,
				content: `# ${datasourceId}`,
			};
		},
		async index(): Promise<DatasourceIndexResult> {
			return {
				ok: true,
				instanceId: "acct-1",
				skill: datasourceId,
				chunkCount: rows.length,
				indexedAt: 1,
				diagnostics: [],
			};
		},
		retrievalMethods() {
			return [method];
		},
		describeSources(): readonly SourceDescription[] {
			return [
				{
					source: `/${datasourceId}/acct-1`,
					datasourceId,
					skill: datasourceId,
					instanceId: "acct-1",
					contentType: "chat",
					metadata: { description: `${datasourceId} history` },
				},
			];
		},
	};
}

function agentOptions(
	model: ReturnType<typeof fauxModel>,
	extra: Partial<AutoRAGAgentOptions> = {},
): AutoRAGAgentOptions {
	return {
		model,
		searchPaths: [docs],
		memoryPath: join(root, "memory.json"),
		workspacePath: root,
		minSync: { autoInstall: false },
		jev: baselineJev(),
		...extra,
	};
}

async function collectEvents(agent: AutoRAGAgent, query: string): Promise<SearchDocumentsStreamEvent[]> {
	const events: SearchDocumentsStreamEvent[] = [];
	for await (const event of agent.searchDocumentsStream(query)) events.push(event);
	return events;
}

describe("clean single-pass search with live evidence board", () => {
	it("runs a single high-thinking pass, emits reading-focus and settled evidence-board, and never uses revise_answer or follow_up", async () => {
		const thinkingLog: (string | undefined)[] = [];
		const askedQuestionIds: string[] = [];
		const seenToolNames: string[][] = [];

		const backend: JevBackend = {
			name: "spy",
			async judge(request: BackendRequest): Promise<BackendResponse> {
				for (const q of request.questions) askedQuestionIds.push(q.id);
				return {
					model: "spy",
					answers: request.questions.map((q) => {
						if (q.type === "choice" && q.id === QUERY_ROUTE_QUESTION_ID) {
							return { answer: "local", distribution: { local: 1 }, confidence: 1 };
						}
						if (q.type === "noul" && q.id.startsWith(CITATION_QUESTION_ID_PREFIX)) {
							return { answer: 1 };
						}
						return q.type === "noul" ? { answer: 0 } : { answer: 0, confidence: 1 };
					}),
				};
			},
		};

		const policyPath = join(docs, "refund-policy.txt");
		const model = fauxModel(
			true,
			(context, options) => {
				thinkingLog.push(options?.reasoning);
				seenToolNames.push(((context as { tools?: readonly { name: string }[] }).tools ?? []).map((t) => t.name));
				return fauxAssistantMessage([fauxToolCall("read", { path: policyPath })], {
					stopReason: "toolUse",
				}) as AssistantMessage;
			},
			recordThinking(finalAnswer("Refund exceptions require director approval before payout."), thinkingLog),
		);

		const agent = new AutoRAGAgent(
			agentOptions(model, {
				jev: { backend },
				thinking: { fast: "minimal", final: "high" },
				parallelFastPhase: true,
			}),
		);

		const events = await collectEvents(agent, "what approval do refund exceptions need?");

		expect(thinkingLog).toEqual(["high", "high"]);
		expect(seenToolNames[0]).not.toContain("revise_answer");
		expect(askedQuestionIds).not.toContain("follow_up");

		const focusEvents = events.filter((e) => e.type === "reading-focus");
		expect(focusEvents.length).toBeGreaterThanOrEqual(2);
		expect(focusEvents[0]?.type === "reading-focus" && focusEvents[0].focus.activity).toBe("reading");
		expect(focusEvents.at(-1)?.type === "reading-focus" && focusEvents.at(-1)?.focus.activity).toBe("verified");

		const boardEvents = events.filter((e) => e.type === "evidence-board");
		expect(boardEvents.length).toBeGreaterThanOrEqual(2);
		const lastBoard = boardEvents.at(-1);
		expect(lastBoard?.type === "evidence-board" && lastBoard.board.stage).toBe("settled");

		const completeEvents = events.filter((e) => e.type === "complete");
		expect(completeEvents).toHaveLength(1);
		const complete = completeEvents[0];
		if (complete?.type !== "complete") throw new Error("missing complete");
		expect(complete.response.answer).toContain("[1]");
		expect(complete.response.results[0]?.source).toBe(policyPath);
		expect(complete.response.boardSummary?.[0]).toMatchObject({
			source: policyPath,
			citationNumber: 1,
		});
	});

	it("starts the LLM with fast sources and progressively injects late remote datasource results into tool_result", async () => {
		const seenToolResults: string[] = [];
		let releaseSlow!: () => void;
		const slowGate = new Promise<void>((resolve) => {
			releaseSlow = resolve;
		});
		const fastDs = makeDatasourceSkill(
			"kakao",
			[
				{
					id: "k1",
					source: "/kakao/acct-1/msg-1",
					content: "Initial note: review starts Monday",
					score: 0.9,
					metadata: { method: "kakao.keyword" },
				},
			],
			0,
		);
		const slowMethod: RetrievalMethod = {
			describe: () => ({
				name: "slack.keyword",
				type: "bm25",
				description: "slack test method",
				status: "active",
				capabilities: ["keyword"],
				datasourceId: "slack",
				tags: ["slack"],
			}),
			async retrieve() {
				await slowGate;
				return [
					{
						id: "s1",
						source: "/slack/acct-1/msg-9",
						content: "Final update: deadline moved to Friday",
						score: 0.95,
						metadata: { method: "slack.keyword" },
					},
				];
			},
		};
		const slowDs: DatasourceSkill = {
			...makeDatasourceSkill("slack", [], 0),
			retrievalMethods: () => [slowMethod],
		};

		const selectBothBackend: JevBackend = {
			name: "select-both",
			async judge(request: BackendRequest): Promise<BackendResponse> {
				return {
					model: "select-both",
					answers: request.questions.map((q) => {
						if (q.type === "choice" && q.id === QUERY_ROUTE_QUESTION_ID) {
							return { answer: "local", distribution: { local: 1 }, confidence: 1 };
						}
						if (
							q.type === "noul" &&
							(q.id === datasourceQuestionId("kakao") ||
								q.id === datasourceQuestionId("slack") ||
								q.id.startsWith(CITATION_QUESTION_ID_PREFIX))
						) {
							return { answer: 1 };
						}
						return q.type === "noul" ? { answer: 0 } : { answer: 0, confidence: 1 };
					}),
				};
			},
		};

		const policyPath = join(docs, "refund-policy.txt");
		let turn = 0;
		const model = fauxModel(
			true,
			async () => {
				turn += 1;
				releaseSlow();
				await new Promise<void>((resolve) => setTimeout(resolve, 25));
				return fauxAssistantMessage([fauxToolCall("read", { path: policyPath })], {
					stopReason: "toolUse",
				}) as AssistantMessage;
			},
			(context) => {
				turn += 1;
				for (const msg of context.messages) {
					if (msg.role === "toolResult") {
						const text = msg.content.map((part) => (part.type === "text" ? part.text : "")).join("\n");
						seenToolResults.push(text);
					}
				}
				return finalAnswer("Deadline moved to Friday.") as AssistantMessage;
			},
		);

		const agent = new AutoRAGAgent(
			agentOptions(model, {
				jev: { backend: selectBothBackend },
				datasourceSkills: [fastDs, slowDs],
				remotePrefetchGraceMs: 10,
			}),
		);

		const events = await collectEvents(agent, "when is the deadline?");

		expect(turn).toBe(2);
		const boards = events.filter((e) => e.type === "evidence-board");
		const sawKakao = boards.some(
			(e) => e.type === "evidence-board" && e.board.candidates.some((c) => c.source === "/kakao/acct-1/msg-1"),
		);
		const sawSlack = boards.some(
			(e) => e.type === "evidence-board" && e.board.candidates.some((c) => c.source === "/slack/acct-1/msg-9"),
		);
		expect(sawKakao).toBe(true);
		expect(sawSlack).toBe(true);
		expect(seenToolResults.some((text) => text.includes("/slack/acct-1/msg-9"))).toBe(true);
		expect(events.some((e) => e.type === "complete")).toBe(true);
	});
});
