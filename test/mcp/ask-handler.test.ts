import { afterEach, expect, it, vi } from "vitest";
import type { AutoRAGAgentOptions } from "../../src/agent/agent.ts";
import { createMcpAskHandler } from "../../src/mcp/index.ts";

const built = vi.hoisted((): AutoRAGAgentOptions[] => []);

vi.mock("../../src/agent/agent.ts", async (original) => ({
	...(await original<typeof import("../../src/agent/agent.ts")>()),
	AutoRAGAgent: class {
		constructor(options: AutoRAGAgentOptions) {
			built.push(options);
		}
		searchDocuments = async () => ({});
	},
}));

vi.mock("../../src/cli/config.ts", async (original) => ({
	...(await original<typeof import("../../src/cli/config.ts")>()),
	resolveConfig: () => ({ searchPaths: ["."], slipbox: true }),
	resolveAgentModel: async () => ({ model: {} }),
	resolveQueryDecompositionModel: async () => undefined,
	resolveSllmDecisionModel: async () => undefined,
}));

afterEach(() => {
	built.length = 0;
});

it.each([
	[true, false],
	[false, true],
])("autorag.ask with readOnly %s runs an agent with slipbox %s", async (readOnly, slipbox) => {
	await createMcpAskHandler({ env: {}, readOnly })({ query: "q", mode: "auto" });
	expect(built).toHaveLength(1);
	expect(built[0]?.slipbox).toBe(slipbox);
});
