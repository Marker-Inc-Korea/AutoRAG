import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import {
	createInspectRuntimeStateTool,
	INSPECT_RUNTIME_STATE_TOOL_NAME,
	type RuntimeStateSnapshot,
} from "../../src/agent/runtime-status-tool.ts";

function parseToolJson(result: { content: readonly { type: string; text?: string }[] }): Record<string, unknown> {
	const text = result.content.find((part) => part.type === "text")?.text ?? "";
	return JSON.parse(text) as Record<string, unknown>;
}

describe("inspect_runtime_state tool", () => {
	let tempRoot: string;

	beforeEach(() => {
		tempRoot = mkdtempSync(join(tmpdir(), "autorag-runtime-status-"));
	});

	afterEach(() => {
		rmSync(tempRoot, { recursive: true, force: true });
	});

	it("returns full structured snapshot and supports section filtering", async () => {
		const snapshot: RuntimeStateSnapshot = {
			surface: "dazzi",
			appName: "Dazzi",
			configPath: "/tmp/config.json",
			workspacePath: "/tmp/ws",
			model: "dazzi/test-model",
			permissionMode: "ask",
			indexing: {
				searchPaths: ["/docs", "/notes"],
				excludePaths: ["**/node_modules/**"],
				minSyncConfigured: true,
				lightfindEnabled: true,
				dupeyEnabled: true,
			},
			datasources: {
				configured: [{ id: "discord", type: "discord", description: "Discord desktop cache" }],
			},
			features: {
				webSearchEnabled: true,
				rerankEnabled: true,
				imageGenerationEnabled: true,
				pastChatsMemoryEnabled: false,
				messagingConfigured: false,
				selfConfigEnabled: true,
			},
			hostExtra: {
				connectedRelayTargets: 0,
			},
		};
		const tool = createInspectRuntimeStateTool(() => snapshot);

		const all = parseToolJson(await tool.execute("call-1", {}, undefined, undefined));
		expect(all.surface).toBe("dazzi");
		expect(all.appName).toBe("Dazzi");
		expect(all.indexing).toEqual(snapshot.indexing);
		expect(all.datasources).toEqual(snapshot.datasources);
		expect(all.features).toEqual(snapshot.features);
		expect(all.hostExtra).toEqual({ connectedRelayTargets: 0 });

		const indexingOnly = parseToolJson(await tool.execute("call-2", { section: "indexing" }, undefined, undefined));
		expect(indexingOnly.section).toBe("indexing");
		expect(indexingOnly.indexing).toEqual(snapshot.indexing);
		expect(indexingOnly.datasources).toBeUndefined();

		const dsOnly = parseToolJson(await tool.execute("call-3", { section: "datasources" }, undefined, undefined));
		expect(dsOnly.section).toBe("datasources");
		expect(dsOnly.datasources).toEqual(snapshot.datasources);
		expect(dsOnly.indexing).toBeUndefined();
	});

	it("is registered on AutoRAGAgent and reflects hostContext and hostStateProvider", async () => {
		const agent = new AutoRAGAgent({
			searchPaths: [tempRoot],
			workspacePath: join(tempRoot, "ws"),
			hostContext: {
				surface: "tui",
				appName: "AutoRAG",
			},
			hostStateProvider: () => ({ customFlag: true }),
		});

		const state = (
			agent as unknown as {
				innerAgent: {
					state: {
						systemPrompt: string;
						tools: { name: string; execute?: (...args: unknown[]) => Promise<unknown> }[];
					};
				};
			}
		).innerAgent.state;

		expect(state.systemPrompt).toContain('<runtime_surface name="tui">');
		const statusTool = state.tools.find((t) => t.name === INSPECT_RUNTIME_STATE_TOOL_NAME);
		expect(statusTool).toBeDefined();

		const result = (await statusTool!.execute!("call-agent-1", {}, undefined, undefined)) as {
			content: readonly { type: string; text?: string }[];
		};
		const payload = parseToolJson(result);
		expect(payload.surface).toBe("tui");
		expect((payload.indexing as { searchPaths: string[] }).searchPaths).toHaveLength(1);
		expect(payload.hostExtra).toEqual({ customFlag: true });
	});
});
