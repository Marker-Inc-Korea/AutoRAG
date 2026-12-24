import { randomUUID } from "node:crypto";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { type FauxProviderRegistration, type FauxResponseStep, fauxAssistantMessage } from "@earendil-works/pi-ai";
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

function fauxModel(...responses: FauxResponseStep[]) {
	const reg = registerFauxProvider({
		api: `faux-${randomUUID()}`,
		models: [{ id: "faux-model", reasoning: true }],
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
			fauxAssistantMessage("Not yet confirmed."),
			() => ({
				...fauxAssistantMessage("", { stopReason: "length" }),
				usage: {
					input: 500,
					output: 16_384,
					cacheRead: 0,
					cacheWrite: 0,
					totalTokens: 16_884,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
				},
			}),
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
});
