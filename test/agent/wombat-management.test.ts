import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { describeReadOnlyBlock } from "../../src/agent/permission-gate.ts";
import { MANAGE_WOMBAT_TOOL_NAME, type ManageWombatDetails } from "../../src/agent/wombat-tool.ts";
import { buildAgentOptions, resolveConfig, writeConfigObject } from "../../src/cli/config.ts";

function registeredTool(agent: AutoRAGAgent, name: string): AgentTool | undefined {
	const list = (agent as unknown as { tools: readonly AgentTool[] }).tools;
	return list.find((tool) => tool.name === name);
}

describe("manage_wombat integration with AutoRAGAgent and config", () => {
	let root: string;
	let docsDir: string;
	let workspaceDir: string;
	let configPath: string;
	let aiderRepo: string;

	beforeEach(() => {
		root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-wombat-mgmt-")));
		docsDir = join(root, "docs");
		workspaceDir = join(root, "ws");
		aiderRepo = join(root, "aider-repo");
		configPath = join(root, "config.json");
		mkdirSync(docsDir, { recursive: true });
		mkdirSync(workspaceDir, { recursive: true });
		mkdirSync(aiderRepo, { recursive: true });
	});

	afterEach(() => {
		rmSync(root, { recursive: true, force: true });
	});

	it("creates and updates datasources.wombat in config.json while preserving unrelated fields", async () => {
		writeConfigObject(configPath, {
			searchPaths: [docsDir],
			workspacePath: workspaceDir,
			memoryPath: join(root, "memory.json"),
			rankingLog: false,
			datasources: {
				obsidian: { connector: { vaultPath: docsDir } },
			},
		});

		const config = resolveConfig({ flags: { config: configPath }, cwd: root, env: {} });
		const options = buildAgentOptions(config);
		const agent = new AutoRAGAgent({ ...options, lightfind: false });

		const tool = registeredTool(agent, MANAGE_WOMBAT_TOOL_NAME);
		expect(tool).toBeDefined();

		const addRes = await tool?.execute("c1", {
			action: "update",
			add_agents: ["Claude Code", "codex"],
			add_sources: { aider: [aiderRepo] },
			include_subagents: true,
		} as never);
		const addDetails = addRes?.details as ManageWombatDetails;
		expect(addDetails.changed).toBe(true);
		expect(addDetails.connection?.agents).toEqual(["claude-code", "codex"]);

		const saved1 = JSON.parse(readFileSync(configPath, "utf8")) as {
			rankingLog?: boolean;
			datasources?: Record<string, { enabled?: boolean; connector?: Record<string, unknown> }>;
		};
		expect(saved1.rankingLog).toBe(false);
		expect(saved1.datasources?.obsidian).toEqual({ connector: { vaultPath: docsDir } });
		expect(saved1.datasources?.wombat).toEqual({
			enabled: true,
			connector: {
				agents: ["claude-code", "codex"],
				sources: { aider: [aiderRepo] },
				includeSubagents: true,
			},
		});

		const addMore = await tool?.execute("c2", {
			action: "update",
			add_agents: ["gemini-cli", "omp"],
			remove_agents: ["codex"],
		} as never);
		expect((addMore?.details as ManageWombatDetails | undefined)?.connection?.agents).toEqual([
			"claude-code",
			"gemini",
			"omp",
		]);

		const saved2 = JSON.parse(readFileSync(configPath, "utf8")) as {
			datasources?: Record<string, { connector?: Record<string, unknown> }>;
		};
		expect(saved2.datasources?.wombat?.connector?.agents).toEqual(["claude-code", "gemini", "omp"]);

		const resetAll = await tool?.execute("c3", {
			action: "update",
			track_all_agents: true,
			remove_sources: { aider: [] },
			include_subagents: false,
		} as never);
		expect((resetAll?.details as ManageWombatDetails | undefined)?.connection?.agents).toBeUndefined();

		const saved3 = JSON.parse(readFileSync(configPath, "utf8")) as {
			datasources?: Record<string, { connector?: Record<string, unknown> }>;
		};
		expect(saved3.datasources?.wombat?.connector).toBeUndefined();
	});

	it("preserves custom wombat alias and existing connector fields like binaryPath and dataDir", async () => {
		const dataDir = join(root, "wombat-custom");
		writeConfigObject(configPath, {
			searchPaths: [docsDir],
			workspacePath: workspaceDir,
			memoryPath: join(root, "memory.json"),
			datasources: {
				"ai-sessions": {
					type: "wombat",
					enabled: true,
					connector: { binaryPath: "/opt/bin/wombat", dataDir },
				},
			},
		});

		const config = resolveConfig({ flags: { config: configPath }, cwd: root, env: {} });
		const options = buildAgentOptions(config);
		const agent = new AutoRAGAgent({ ...options, lightfind: false });
		const tool = registeredTool(agent, MANAGE_WOMBAT_TOOL_NAME);

		const res = await tool?.execute("c1", {
			action: "update",
			set_agents: ["claude-code", "pi"],
		} as never);
		expect((res?.details as ManageWombatDetails | undefined)?.connection?.alias).toBe("ai-sessions");

		const saved = JSON.parse(readFileSync(configPath, "utf8")) as {
			datasources?: Record<string, { type?: string; connector?: Record<string, unknown> }>;
		};
		expect(saved.datasources?.["ai-sessions"]).toEqual({
			type: "wombat",
			enabled: true,
			connector: {
				binaryPath: "/opt/bin/wombat",
				dataDir,
				agents: ["claude-code", "pi"],
			},
		});
		expect(saved.datasources?.wombat).toBeUndefined();
	});

	it("refuses mutations when constructed without a config persistence callback", async () => {
		const agent = new AutoRAGAgent({
			searchPaths: [docsDir],
			workspacePath: workspaceDir,
			memoryPath: join(root, "memory.json"),
			lightfind: false,
		});
		const tool = registeredTool(agent, MANAGE_WOMBAT_TOOL_NAME);
		expect(tool).toBeDefined();

		const status = await tool?.execute("c1", { action: "status" } as never);
		expect((status?.details as ManageWombatDetails | undefined)?.action).toBe("status");

		await expect(tool?.execute("c2", { action: "update", add_agents: ["codex"] } as never)).rejects.toThrow(
			/no config file/u,
		);
		expect(existsSync(configPath)).toBe(false);
	});

	it("reserves manage_wombat so caller tools cannot override it", () => {
		const agent = new AutoRAGAgent({
			searchPaths: [docsDir],
			workspacePath: workspaceDir,
			memoryPath: join(root, "memory.json"),
			lightfind: false,
			tools: [
				{
					name: MANAGE_WOMBAT_TOOL_NAME,
					label: "Shadow",
					description: "Shadow",
					parameters: {} as never,
					execute: async () => ({ content: [{ type: "text", text: "shadow" }], details: undefined }),
				},
			],
		});
		const tool = registeredTool(agent, MANAGE_WOMBAT_TOOL_NAME);
		expect(tool?.label).not.toBe("Shadow");
	});

	it("allows manage_wombat status in readonly mode and blocks update", () => {
		expect(
			describeReadOnlyBlock(MANAGE_WOMBAT_TOOL_NAME, { action: "status" }, root, new Set(), undefined),
		).toBeUndefined();
		expect(describeReadOnlyBlock(MANAGE_WOMBAT_TOOL_NAME, { action: "update" }, root, new Set(), undefined)).toBe(
			"manage_wombat (update)",
		);
	});
});
