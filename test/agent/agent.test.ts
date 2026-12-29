import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import type { JudgedEvidenceRecord } from "../../src/memory/judged-evidence.ts";
import { RetrievalMemory } from "../../src/memory/memory.ts";
import { baselineJev } from "../helpers/baseline-jev.ts";
import { fakeMinSyncLoggedModes, writeFakeMinSync } from "../helpers/fake-minsync.ts";

const FIXTURE_DIR = "test/fixtures/sample-project";
let tmpDir: string;

beforeEach(() => {
	tmpDir = mkdtempSync(join(tmpdir(), "autorag-agent-test-"));
});

afterEach(() => {
	rmSync(tmpDir, { recursive: true, force: true });
});

interface AgentInternals {
	lastQuery: string | undefined;
	/** Set when a run starts; the run's first model request builds its memory message. */
	memoryRunStart: boolean;
	conversationId: string;
	memory: RetrievalMemory;
	minSyncMethod:
		| {
				describe(): { name: string };
				isBinaryMissing(): boolean;
		  }
		| undefined;
	innerAgent: {
		transformContext?: (
			messages: Array<{ role: "user"; content: Array<{ type: "text"; text: string }>; timestamp: number }>,
		) => Promise<Array<{ role: string; content: Array<{ type: "text"; text: string }>; timestamp: number }>>;
	};
	tools: readonly AgentTool[];
	createSearchSession: () => unknown;
}

function internals(agent: AutoRAGAgent): AgentInternals {
	return agent as unknown as AgentInternals;
}

function fakeModel() {
	return { id: "test-model", provider: "test-provider", api: "test-api" } as never;
}

let recordCounter = 0;

function judgedRecord(overrides: Partial<JudgedEvidenceRecord> = {}): JudgedEvidenceRecord {
	recordCounter += 1;
	const sessionId = overrides.sessionId ?? `session-${recordCounter}`;
	const conversationId = overrides.conversationId ?? "past-conversation";
	return {
		id: `${conversationId}:${sessionId}:e${recordCounter}`,
		sessionId,
		conversationId,
		question: "how to deploy the service",
		searchQuery: "how to deploy the service",
		method: "grep",
		source: `${resolve(FIXTURE_DIR)}/docs/guide.md`,
		stableEvidenceId: `e${recordCounter}`,
		resultNumber: 1,
		title: `Evidence ${recordCounter}`,
		excerpt: `excerpt ${recordCounter}`,
		probability: 0.9,
		createdAt: recordCounter,
		...overrides,
	};
}
describe("AutoRAGAgent run duration", () => {
	it("lets a run outlast the former 10 minute search timeout without aborting it", async () => {
		vi.useFakeTimers();
		try {
			let abortCalls = 0;
			let promptStarted: () => void = () => undefined;
			const started = new Promise<void>((resolve) => {
				promptStarted = resolve;
			});
			let openGate: () => void = () => undefined;
			const gate = new Promise<void>((resolve) => {
				openGate = resolve;
			});
			const session = {
				agent: { subscribe: () => () => undefined, state: { messages: [] } },
				prompt: async () => {
					promptStarted();
					await gate;
				},
				abort: async () => {
					abortCalls += 1;
				},
				dispose: () => undefined,
			};
			const agent = new AutoRAGAgent({
				model: fakeModel(),
				searchPaths: [FIXTURE_DIR],
				memoryPath: join(tmpDir, "memory.json"),
				minSync: { autoInstall: false },
				jev: baselineJev(),
			});
			internals(agent).createSearchSession = () => session;

			const search = agent.searchDocuments("long running query");
			await started;
			await vi.advanceTimersByTimeAsync(60 * 60 * 1000);
			expect(abortCalls).toBe(0);

			openGate();
			const response = await search;
			expect(abortCalls).toBe(0);
			expect(response.diagnostics?.some((d) => d.code === "no-final-answer")).toBe(true);
		} finally {
			vi.useRealTimers();
		}
	});
});

describe("AutoRAGAgent", () => {
	describe("tool burst guard", () => {
		function burstSession(events: readonly unknown[], onAbort: () => void) {
			return {
				agent: {
					subscribe: (listener: (event: unknown) => void) => {
						for (const event of events) listener(event);
						return () => undefined;
					},
					state: { messages: [] },
				},
				prompt: async () => undefined,
				abort: async () => {
					onAbort();
				},
				dispose: () => undefined,
			};
		}

		function toolEnds(toolName: string, count: number): unknown[] {
			return Array.from({ length: count }, (_, i) => ({
				type: "tool_execution_end",
				toolName,
				toolCallId: `${toolName}-${i}`,
				result: { details: {} },
				isError: false,
			}));
		}

		function burstAgent(toolCallBurstGuard: { maxCalls: number; windowMs: number } | false, session: unknown) {
			const agent = new AutoRAGAgent({
				model: fakeModel(),
				searchPaths: [FIXTURE_DIR],
				memoryPath: join(tmpDir, "memory.json"),
				toolCallBurstGuard,
				minSync: { autoInstall: false },
				jev: baselineJev(),
			});
			internals(agent).createSearchSession = () => session;
			return agent;
		}

		it("aborts the run when one tool is called maxCalls times inside the window", async () => {
			let abortCalls = 0;
			const agent = burstAgent(
				{ maxCalls: 3, windowMs: 60_000 },
				burstSession(toolEnds("bash", 3), () => {
					abortCalls += 1;
				}),
			);

			const response = await agent.searchDocuments("loop query");
			expect(abortCalls).toBe(1);
			expect(response.diagnostics).toContainEqual(
				expect.objectContaining({ code: "tool-call-burst", severity: "warning" }),
			);
		});

		it("does not abort below the burst threshold", async () => {
			let abortCalls = 0;
			const agent = burstAgent(
				{ maxCalls: 3, windowMs: 60_000 },
				burstSession(toolEnds("bash", 2), () => {
					abortCalls += 1;
				}),
			);

			const response = await agent.searchDocuments("fine query");
			expect(abortCalls).toBe(0);
			expect(response.diagnostics?.some((d) => d.code === "tool-call-burst")).toBe(false);
		});

		it("does not abort when the calls are spread over many different tools", async () => {
			let abortCalls = 0;
			const events = ["bash", "read", "grep", "find"].flatMap((name) => toolEnds(name, 2));
			const agent = burstAgent(
				{ maxCalls: 3, windowMs: 60_000 },
				burstSession(events, () => {
					abortCalls += 1;
				}),
			);

			await agent.searchDocuments("many tools query");
			expect(abortCalls).toBe(0);
		});

		it("never aborts when the guard is disabled", async () => {
			let abortCalls = 0;
			const agent = burstAgent(
				false,
				burstSession(toolEnds("bash", 500), () => {
					abortCalls += 1;
				}),
			);

			await agent.searchDocuments("disabled query");
			expect(abortCalls).toBe(0);
		});

		it("rejects an invalid guard config at construction", () => {
			expect(
				() =>
					new AutoRAGAgent({
						searchPaths: [FIXTURE_DIR],
						memoryPath: join(tmpDir, "memory.json"),
						toolCallBurstGuard: { maxCalls: 0, windowMs: 1_000 },
					}),
			).toThrow("toolCallBurstGuard.maxCalls must be a positive integer");
		});

		it("re-arms for the next run", async () => {
			let abortCalls = 0;
			const agent = burstAgent(
				{ maxCalls: 2, windowMs: 60_000 },
				burstSession(toolEnds("bash", 2), () => {
					abortCalls += 1;
				}),
			);

			await agent.searchDocuments("first run");
			await agent.searchDocuments("second run");
			expect(abortCalls).toBe(2);
		});
	});

	it("does not cap retrieval tools at three executions per source", async () => {
		// A prior sync creates the MinSync workspace; without it the query's spawn
		// fails on the missing working directory, and CI has no repo-local one.
		mkdirSync(join(tmpDir, ".autorag", "minsync", ".minsync"), { recursive: true });
		writeFileSync(join(tmpDir, ".autorag", "minsync", ".minsync", "cursor.json"), "{}");
		const binaryPath = join(tmpDir, "fake-minsync.mjs");
		const logPath = join(tmpDir, "minsync.log");
		writeFakeMinSync(binaryPath, logPath);
		const agent = new AutoRAGAgent({
			model: fakeModel(),
			searchPaths: [FIXTURE_DIR],
			memoryPath: join(tmpDir, "memory.json"),
			workspacePath: tmpDir,
			minSync: { binaryPath, autoInstall: false },
		});
		const tool = internals(agent).tools.find((entry) => entry.name === "semantic_search_local_docs");
		expect(tool).toBeDefined();
		const execute = tool?.execute as (id: string, params: { query: string }) => Promise<{ details?: unknown }>;
		for (let i = 0; i < 4; i++) {
			const result = await execute(`call-${i}`, { query: "same source" });
			// Every call reaches the underlying tool; no per-source cap short-circuits it.
			expect(result.details).not.toMatchObject({ limitReached: true });
		}
		const fifth = await execute("call-5", { query: "same source" });
		expect(fifth.details).toMatchObject({ method: "semantic_search_local_docs", resultCount: 0 });
		expect(fakeMinSyncLoggedModes(logPath)).toHaveLength(5);
	});

	it("creates with default config", () => {
		const agent = new AutoRAGAgent({
			searchPaths: [FIXTURE_DIR],
			memoryPath: join(tmpDir, "memory.json"),
		});
		expect(agent).toBeDefined();
	});

	it("accepts MinSync chunk size configuration", () => {
		const agent = new AutoRAGAgent({
			searchPaths: [FIXTURE_DIR],
			memoryPath: join(tmpDir, "memory.json"),
			minSync: { maxChunkSize: 1000, autoInstall: false },
		});

		expect((internals(agent).minSyncMethod as unknown as { maxChunkSize?: number }).maxChunkSize).toBe(1000);
	});

	it("accepts and retains configured languages", () => {
		const agent = new AutoRAGAgent({
			searchPaths: [FIXTURE_DIR],
			memoryPath: join(tmpDir, "memory.json"),
			languages: ["ja", "en"],
		});

		expect(agent.languages).toEqual(["ja", "en"]);
	});

	it("registers the dupey duplicate scan tool by default", () => {
		const agent = new AutoRAGAgent({
			searchPaths: [FIXTURE_DIR],
			memoryPath: join(tmpDir, "memory.json"),
		});
		expect(internals(agent).tools.map((tool) => tool.name)).toContain("scan_duplicate_documents");
	});

	it("can disable the dupey duplicate scan tool", () => {
		const agent = new AutoRAGAgent({
			searchPaths: [FIXTURE_DIR],
			memoryPath: join(tmpDir, "memory.json"),
			dupey: false,
		});
		expect(internals(agent).tools.map((tool) => tool.name)).not.toContain("scan_duplicate_documents");
	});

	it("registers the manage_automations tool", () => {
		const agent = new AutoRAGAgent({
			searchPaths: [FIXTURE_DIR],
			memoryPath: join(tmpDir, "memory.json"),
		});
		expect(internals(agent).tools.map((tool) => tool.name)).toContain("manage_automations");
	});

	it("subscribe returns an unsubscribe function", () => {
		const agent = new AutoRAGAgent({
			searchPaths: [FIXTURE_DIR],
			memoryPath: join(tmpDir, "memory.json"),
		});
		const unsubscribe = agent.subscribe(() => undefined);
		expect(typeof unsubscribe).toBe("function");
		expect(() => unsubscribe()).not.toThrow();
	});

	it("injects durable long-term insights into the memory context", async () => {
		const memPath = join(tmpDir, "memory.json");
		const seeded = new RetrievalMemory({ storagePath: memPath });
		seeded.recordJudgedEvidence(
			Array.from({ length: 100 }, (_, index) =>
				judgedRecord({
					sessionId: index % 2 === 0 ? "session-a" : "session-b",
					createdAt: index,
				}),
			),
		);
		seeded.save();

		const agent = new AutoRAGAgent({
			searchPaths: [FIXTURE_DIR],
			memoryPath: memPath,
			memoryEmbedder: false,
		});
		internals(agent).lastQuery = "deploy the service";
		internals(agent).memoryRunStart = true;

		const transformed = await internals(agent).innerAgent.transformContext?.([
			{ role: "user", content: [{ type: "text", text: "hello" }], timestamp: Date.now() },
		]);

		expect(transformed?.[0].content[0].text).toContain("<memory_context>");
		expect(transformed?.[0].content[0].text).toContain("Long-Term Retrieval Insights");
	});

	it("injects current-conversation evidence into the memory context", async () => {
		const agent = new AutoRAGAgent({
			searchPaths: [FIXTURE_DIR],
			memoryPath: join(tmpDir, "memory.json"),
			memoryEmbedder: false,
		});
		internals(agent).memory.recordJudgedEvidence([
			judgedRecord({
				conversationId: internals(agent).conversationId,
				question: "alpha topic",
				searchQuery: "alpha topic",
				title: "Alpha title",
			}),
		]);
		internals(agent).lastQuery = "alpha topic";
		internals(agent).memoryRunStart = true;

		const transformed = await internals(agent).innerAgent.transformContext?.([
			{ role: "user", content: [{ type: "text", text: "hello" }], timestamp: Date.now() },
		]);

		expect(transformed?.[0].content[0].text).toContain("<memory_context>");
		expect(transformed?.[0].content[0].text).toContain("Current Conversation Memory");
		expect(transformed?.[0].content[0].text).toContain("Alpha title");
	});

	it("returns messages unchanged when only another conversation has evidence", async () => {
		const agent = new AutoRAGAgent({
			searchPaths: [FIXTURE_DIR],
			memoryPath: join(tmpDir, "memory.json"),
			memoryEmbedder: false,
		});
		internals(agent).memory.recordJudgedEvidence([
			judgedRecord({
				conversationId: "other-conversation",
				question: "alpha topic",
				searchQuery: "alpha topic",
			}),
		]);
		internals(agent).lastQuery = "photosynthesis cellular respiration";
		internals(agent).memoryRunStart = true;

		const messages = [{ role: "user" as const, content: [{ type: "text" as const, text: "hello" }], timestamp: 1 }];
		const transformed = await internals(agent).innerAgent.transformContext?.(messages);

		expect(transformed).toEqual(messages);
		expect(transformed?.[0].content[0].text).not.toContain("<memory_context>");
	});
});

describe("AutoRAGAgent default method registration", () => {
	it("searches local files through MinSync hybrid only, keeping the vector method for its dedicated tool", () => {
		const agent = new AutoRAGAgent({
			searchPaths: [FIXTURE_DIR],
			memoryPath: join(tmpDir, "memory.json"),
		});
		const internal = internals(agent);
		expect(internal.minSyncMethod).toBeDefined();
		expect(internal.minSyncMethod?.describe().name).toBe("minsync");
		const registered = agent
			.getMethodRegistry()
			.list()
			.map((method) => method.describe().name);
		expect(registered).toContain("hybrid");
		expect(registered).not.toContain("minsync");
		const hybridMethod = agent
			.getMethodRegistry()
			.list()
			.find((method) => method.describe().name === "hybrid");
		expect(["hybrid", "sparse", "bm25"]).toContain(hybridMethod?.describe().type);
	});

	it("defaults MinSync autoInstall to true when undefined", () => {
		const agent = new AutoRAGAgent({
			searchPaths: [FIXTURE_DIR],
			memoryPath: join(tmpDir, "memory.json"),
		});
		expect(internals(agent).minSyncMethod).toBeDefined();
	});
});

describe("AutoRAGAgent.getRetrievalEngine delegation", () => {
	it("getRetrievalEngine() registers all agent methods", () => {
		const agent = new AutoRAGAgent({
			searchPaths: [FIXTURE_DIR],
			memoryPath: join(tmpDir, "memory.json"),
		});
		const engine = agent.getRetrievalEngine();
		// Should include the registered methods (hybrid MinSync, etc.)
		expect(engine.getMethodRegistry().get("hybrid")).toBeDefined();
		expect(engine.getMethodRegistry().list().length).toBeGreaterThanOrEqual(1);
	});

	it("getRetrievalEngine() is cached (same instance on second call)", () => {
		const agent = new AutoRAGAgent({
			searchPaths: [FIXTURE_DIR],
			memoryPath: join(tmpDir, "memory.json"),
		});
		const first = agent.getRetrievalEngine();
		const second = agent.getRetrievalEngine();
		expect(first).toBe(second);
	});
});
