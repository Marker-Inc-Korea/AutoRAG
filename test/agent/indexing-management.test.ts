import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { MANAGE_INDEXING_TOOL_NAME, type ManageIndexingDetails } from "../../src/agent/indexing-tool.ts";
import { buildAgentOptions, resolveConfig, writeConfigObject } from "../../src/cli/config.ts";
import { loadMirrorIndex } from "../../src/mirror/index-store.ts";

function registeredTool(agent: AutoRAGAgent, name: string): AgentTool | undefined {
	const list = (agent as unknown as { tools: readonly AgentTool[] }).tools;
	return list.find((tool) => tool.name === name);
}

describe("manage_indexing integration with AutoRAGAgent and config", () => {
	let root: string;
	let docsDir: string;
	let extraDir: string;
	let workspaceDir: string;
	let configPath: string;
	let keepFile: string;
	let secretFile: string;
	let extraFile: string;

	beforeEach(() => {
		root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-indexing-mgmt-")));
		docsDir = join(root, "docs");
		extraDir = join(root, "extra");
		workspaceDir = join(root, "ws");
		configPath = join(root, "config.json");
		mkdirSync(docsDir, { recursive: true });
		mkdirSync(extraDir, { recursive: true });
		mkdirSync(workspaceDir, { recursive: true });
		keepFile = join(docsDir, "keep.txt");
		secretFile = join(docsDir, "secret.txt");
		extraFile = join(extraDir, "extra.txt");
		writeFileSync(keepFile, "public handbook note");
		writeFileSync(secretFile, "confidential draft note");
		writeFileSync(extraFile, "extra folder note");
	});

	afterEach(() => {
		rmSync(root, { recursive: true, force: true });
	});

	it("persists exclusions and search roots to config.json and applies them on the next refresh", async () => {
		writeConfigObject(configPath, {
			searchPaths: [docsDir],
			workspacePath: workspaceDir,
			memoryPath: join(root, "memory.json"),
			rankingLog: false,
		});

		const config = resolveConfig({ flags: { config: configPath }, cwd: root, env: {} });
		const options = buildAgentOptions(config);
		const agent = new AutoRAGAgent({ ...options, lightfind: false });

		const tool = registeredTool(agent, MANAGE_INDEXING_TOOL_NAME);
		expect(tool).toBeDefined();

		await agent.refresh(false, { methods: ["parsed"] });
		const beforeMirrors = Object.values(loadMirrorIndex(workspaceDir).entries).map((entry) => entry.sourcePath);
		expect(beforeMirrors).toContain(keepFile);
		expect(beforeMirrors).toContain(secretFile);

		const excludeRes = await tool?.execute("c1", {
			action: "update",
			exclude: [secretFile],
			add_roots: [extraDir],
		} as never);
		const excludeDetails = excludeRes?.details as ManageIndexingDetails;
		expect(excludeDetails.changed).toBe(true);
		expect(excludeDetails.scope).toEqual({
			searchPaths: [docsDir, extraDir],
			excludePaths: [secretFile],
		});

		const savedAfterExclude = JSON.parse(readFileSync(configPath, "utf8")) as Record<string, unknown>;
		expect(savedAfterExclude.searchPaths).toEqual([docsDir, extraDir]);
		expect(savedAfterExclude.excludePaths).toEqual([secretFile]);
		expect(savedAfterExclude.rankingLog).toBe(false);

		await agent.refresh(false, { methods: ["parsed"] });
		const afterExcludeIndex = loadMirrorIndex(workspaceDir);
		const afterExcludeSources = Object.values(afterExcludeIndex.entries).map((entry) => entry.sourcePath);
		expect(afterExcludeSources).toContain(keepFile);
		expect(afterExcludeSources).toContain(extraFile);
		expect(afterExcludeSources).not.toContain(secretFile);
		const secretSkip = Object.values(afterExcludeIndex.skipped ?? {}).find((skip) => skip.sourcePath === secretFile);
		expect(secretSkip?.reason).toBe("user-excluded");

		const includeRes = await tool?.execute("c2", {
			action: "update",
			include: [secretFile],
			remove_roots: [extraDir],
		} as never);
		const includeDetails = includeRes?.details as ManageIndexingDetails;
		expect(includeDetails.changed).toBe(true);
		expect(includeDetails.scope).toEqual({
			searchPaths: [docsDir],
			excludePaths: [],
		});

		const savedAfterInclude = JSON.parse(readFileSync(configPath, "utf8")) as Record<string, unknown>;
		expect(savedAfterInclude.searchPaths).toEqual([docsDir]);
		expect("excludePaths" in savedAfterInclude).toBe(false);

		await agent.refresh(false, { methods: ["parsed"] });
		const afterIncludeSources = Object.values(loadMirrorIndex(workspaceDir).entries).map((entry) => entry.sourcePath);
		expect(afterIncludeSources).toContain(keepFile);
		expect(afterIncludeSources).toContain(secretFile);
		expect(afterIncludeSources).not.toContain(extraFile);
	});

	it("preserves auto-derived wombat mirror exclusions without writing them to config.json", async () => {
		const wombatDataDir = join(root, "wombat-data");
		mkdirSync(wombatDataDir, { recursive: true });
		writeConfigObject(configPath, {
			searchPaths: [docsDir],
			workspacePath: workspaceDir,
			memoryPath: join(root, "memory.json"),
			datasources: {
				wombat: {
					enabled: true,
					type: "wombat",
					connector: { dataDir: wombatDataDir },
				},
			},
		});

		const config = resolveConfig({ flags: { config: configPath }, cwd: root, env: {} });
		const options = buildAgentOptions(config);
		const agent = new AutoRAGAgent({ ...options, lightfind: false });
		const tool = registeredTool(agent, MANAGE_INDEXING_TOOL_NAME);

		const status = await tool?.execute("c1", { action: "status" } as never);
		const statusDetails = status?.details as ManageIndexingDetails | undefined;
		expect(statusDetails?.scope.excludePaths).toEqual([]);

		await tool?.execute("c2", { action: "update", exclude: [secretFile] } as never);
		const saved = JSON.parse(readFileSync(configPath, "utf8")) as Record<string, unknown>;
		expect(saved.excludePaths).toEqual([secretFile]);
	});

	it("refuses mutations when constructed without an indexing persistence callback", async () => {
		const agent = new AutoRAGAgent({
			searchPaths: [docsDir],
			workspacePath: workspaceDir,
			memoryPath: join(root, "memory.json"),
			lightfind: false,
		});
		const tool = registeredTool(agent, MANAGE_INDEXING_TOOL_NAME);
		expect(tool).toBeDefined();

		const status = await tool?.execute("c1", { action: "status", paths: [keepFile] } as never);
		const statusDetails = status?.details as ManageIndexingDetails | undefined;
		expect(statusDetails?.checks).toEqual([{ path: keepFile, state: "indexed", matchedRoot: docsDir }]);

		await expect(tool?.execute("c2", { action: "update", exclude: [secretFile] } as never)).rejects.toThrow(
			/no config file/u,
		);
		expect(existsSync(configPath)).toBe(false);
	});

	it("reserves manage_indexing so caller tools cannot override it", () => {
		const agent = new AutoRAGAgent({
			searchPaths: [docsDir],
			workspacePath: workspaceDir,
			memoryPath: join(root, "memory.json"),
			lightfind: false,
			tools: [
				{
					name: MANAGE_INDEXING_TOOL_NAME,
					label: "Shadow",
					description: "Shadow",
					parameters: {} as never,
					execute: async () => ({ content: [{ type: "text", text: "shadow" }], details: undefined }),
				},
			],
		});
		const tool = registeredTool(agent, MANAGE_INDEXING_TOOL_NAME);
		expect(tool?.label).toBe("Manage Indexing Scope");
	});
});
