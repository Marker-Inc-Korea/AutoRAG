import { randomUUID } from "node:crypto";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
	type FauxProviderRegistration,
	type FauxResponseStep,
	fauxAssistantMessage,
	fauxToolCall,
} from "@earendil-works/pi-ai";
import { registerFauxProvider } from "@earendil-works/pi-ai/compat";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import type { SearchProgressTracker } from "../../src/agent/search-progress.ts";
import { baselineJev } from "../helpers/baseline-jev.ts";

let root: string;
let docs: string;
let registrations: FauxProviderRegistration[];

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-length-recovery-"));
	docs = join(root, "docs");
	registrations = [];
	mkdirSync(docs, { recursive: true });
	writeFileSync(join(docs, "metrics.txt"), "Quarterly growth was 12.5%.\n");
});

afterEach(() => {
	for (const reg of registrations) reg.unregister();
	rmSync(root, { recursive: true, force: true });
});

const NOOP_CLOUD_PROBE = {
	cloudRoots: async () => [],
	datalessAmong: async () => new Set<string>(),
	providerOf: async () => undefined,
	canRelease: () => false,
	evict: async () => ({ ok: true as const }),
};

function longPartial(prefix: string): string {
	return `${prefix} ${"detail ".repeat(40).trim()}`;
}

function fauxModel(...responses: FauxResponseStep[]) {
	const reg = registerFauxProvider({
		api: `faux-${randomUUID()}`,
		models: [{ id: "faux-model", reasoning: true, maxTokens: 64 }],
	});
	reg.setResponses(responses);
	registrations.push(reg);
	return reg.getModel();
}

describe("length truncation recovery and calculator removal", () => {
	it("does not register the calculator tool", () => {
		const model = fauxModel(fauxAssistantMessage("ok"));
		const agent = new AutoRAGAgent({
			searchPaths: [docs],
			workspacePath: join(root, "ws"),
			memoryPath: join(root, "memory.json"),
			model,
			jev: baselineJev(),
			lightfind: false,
			dupey: false,
			filee: false,
			webSearch: false,
			rerank: false,
			persistPiSessions: false,
		});
		const toolNames = (agent as unknown as { tools: readonly { name: string }[] }).tools.map((tool) => tool.name);
		expect(toolNames).not.toContain("calculator");
	});

	it("recovers from a length-truncated verification turn with a tool-free final answer", async () => {
		const capturedThinking: (string | undefined)[] = [];
		const model = fauxModel(
			() => fauxAssistantMessage([{ type: "thinking", thinking: "t".repeat(300) }], { stopReason: "length" }),
			(_context, options) => {
				capturedThinking.push(options?.reasoning);
				return fauxAssistantMessage("Confirmed: 12.5%.", { stopReason: "stop" });
			},
		);
		const agent = new AutoRAGAgent({
			searchPaths: [docs],
			workspacePath: join(root, "ws"),
			memoryPath: join(root, "memory.json"),
			model,
			jev: baselineJev(),
			lightfind: false,
			dupey: false,
			filee: false,
			webSearch: false,
			rerank: false,
			persistPiSessions: false,
			parallelFastPhase: false,
		});
		const response = await agent.searchDocuments("What was quarterly growth?");
		expect((response.diagnostics ?? []).map((d) => d.code)).not.toContain("no-final-answer");
		expect(response.answer).toContain("12.5%");
		expect(capturedThinking).toEqual([undefined]);
		const { searchProgress } = agent as unknown as { searchProgress: SearchProgressTracker };
		expect(searchProgress.snapshot().steps.find((step) => step.id === "recover")?.model).toBe("faux-model");
	});

	it("recovers cleanly when a length-truncated turn already wrote partial text", async () => {
		let calls = 0;
		const model = fauxModel(
			() => {
				calls += 1;
				return fauxAssistantMessage(longPartial("Quarterly growth was 12.5% and"), {
					stopReason: "length",
				});
			},
			() => {
				calls += 1;
				return fauxAssistantMessage("Quarterly growth was 12.5%.", { stopReason: "stop" });
			},
		);
		const agent = new AutoRAGAgent({
			searchPaths: [docs],
			workspacePath: join(root, "ws"),
			memoryPath: join(root, "memory.json"),
			model,
			jev: baselineJev(),
			lightfind: false,
			dupey: false,
			filee: false,
			webSearch: false,
			rerank: false,
			persistPiSessions: false,
			parallelFastPhase: false,
			cloudProbe: NOOP_CLOUD_PROBE,
			modelRetry: { maxRetries: 1, baseDelayMs: 1 },
		});

		const response = await agent.searchDocuments("What was quarterly growth?");

		expect(calls).toBe(2);
		expect(response.degraded).toBeUndefined();
		expect(response.answer).toBe("Quarterly growth was 12.5%.");
		expect((response.diagnostics ?? []).map((d) => d.code)).not.toContain("answer-truncated");
		expect((response.diagnostics ?? []).map((d) => d.code)).not.toContain("no-final-answer");
	});

	it("preserves the partial answer and emits answer-truncated when recovery also hits length", async () => {
		let calls = 0;
		const firstPartial = longPartial("Initial partial: 12.5%");
		const secondPartial = longPartial("Concise partial: 12.5% year over year");
		const model = fauxModel(
			() => {
				calls += 1;
				return fauxAssistantMessage(firstPartial, { stopReason: "length" });
			},
			() => {
				calls += 1;
				return fauxAssistantMessage(secondPartial, { stopReason: "length" });
			},
		);
		const agent = new AutoRAGAgent({
			searchPaths: [docs],
			workspacePath: join(root, "ws"),
			memoryPath: join(root, "memory.json"),
			model,
			jev: baselineJev(),
			lightfind: false,
			dupey: false,
			filee: false,
			webSearch: false,
			rerank: false,
			persistPiSessions: false,
			parallelFastPhase: false,
			cloudProbe: NOOP_CLOUD_PROBE,
			modelRetry: { maxRetries: 1, baseDelayMs: 1 },
		});

		const response = await agent.searchDocuments("What was quarterly growth?");

		expect(calls).toBe(2);
		expect(response.degraded).toBeUndefined();
		expect(response.answer).toBe(secondPartial);
		expect(response.diagnostics).toContainEqual(
			expect.objectContaining({ code: "answer-truncated", severity: "warning" }),
		);
		expect((response.diagnostics ?? []).map((d) => d.code)).not.toContain("no-final-answer");
	});

	it("falls back to the pre-recovery partial answer when recovery fails with an error", async () => {
		let calls = 0;
		const preserved = longPartial("Preserved partial: 12.5%");
		const model = fauxModel(
			() => {
				calls += 1;
				return fauxAssistantMessage(preserved, { stopReason: "length" });
			},
			() => {
				calls += 1;
				return fauxAssistantMessage([], { stopReason: "error", errorMessage: "401 Unauthorized" });
			},
		);
		const agent = new AutoRAGAgent({
			searchPaths: [docs],
			workspacePath: join(root, "ws"),
			memoryPath: join(root, "memory.json"),
			model,
			jev: baselineJev(),
			lightfind: false,
			dupey: false,
			filee: false,
			webSearch: false,
			rerank: false,
			persistPiSessions: false,
			parallelFastPhase: false,
			cloudProbe: NOOP_CLOUD_PROBE,
			modelRetry: { maxRetries: 2, baseDelayMs: 1 },
		});

		const response = await agent.searchDocuments("What was quarterly growth?");

		expect(calls).toBe(2);
		expect(response.degraded).toBeUndefined();
		expect(response.answer).toBe(preserved);
		expect(response.diagnostics).toContainEqual(
			expect.objectContaining({ code: "answer-truncated", severity: "warning" }),
		);
		expect((response.diagnostics ?? []).map((d) => d.code)).not.toContain("no-final-answer");
	});

	it("does not treat a length-truncated tool-call preamble as a final answer when recovery fails", async () => {
		const model = fauxModel(
			() =>
				fauxAssistantMessage(
					[
						{ type: "text", text: longPartial("Checking metrics file") },
						fauxToolCall("read", { path: join(docs, "metrics.txt") }),
					],
					{ stopReason: "length" },
				),
			() => fauxAssistantMessage([], { stopReason: "error", errorMessage: "401 Unauthorized" }),
		);
		const agent = new AutoRAGAgent({
			searchPaths: [docs],
			workspacePath: join(root, "ws"),
			memoryPath: join(root, "memory.json"),
			model,
			jev: baselineJev(),
			lightfind: false,
			dupey: false,
			filee: false,
			webSearch: false,
			rerank: false,
			persistPiSessions: false,
			parallelFastPhase: false,
			cloudProbe: NOOP_CLOUD_PROBE,
			modelRetry: { maxRetries: 1, baseDelayMs: 1 },
		});

		const response = await agent.searchDocuments("What was quarterly growth?");

		expect(response.degraded).toBe(true);
		expect((response.diagnostics ?? []).map((d) => d.code)).toContain("no-final-answer");
		expect((response.diagnostics ?? []).map((d) => d.code)).not.toContain("answer-truncated");
	});
});
