import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { parseMethodFlag } from "../../src/cli/commands/refresh.ts";
import { normalizeLimitsConfig, resolveConfig, writeDefaultConfig } from "../../src/cli/config.ts";
import { AutoRAGLite } from "../../src/core.ts";

const FIXTURE_DIR = "test/fixtures/sample-project";
let tmpDir: string;

beforeEach(() => {
	tmpDir = mkdtempSync(join(tmpdir(), "autorag-agent-jikji-removed-"));
});

afterEach(() => {
	rmSync(tmpDir, { recursive: true, force: true });
});

interface AgentInternals {
	innerAgent: { state: { tools: AgentTool[] } };
}

function makeAgent(): AutoRAGAgent {
	return new AutoRAGAgent({
		searchPaths: [FIXTURE_DIR],
		workspacePath: tmpDir,
		memoryPath: join(tmpDir, "memory.json"),
		minSync: { autoInstall: false },
		webSearch: false,
	});
}

function toolNames(agent: AutoRAGAgent): string[] {
	const internals = agent as unknown as AgentInternals;
	return internals.innerAgent.state.tools.map((tool) => tool.name);
}

describe("Jikji surface is removed", () => {
	it("registers no jikji_find tool and exposes no Jikji methods on AutoRAGAgent or AutoRAGLite", () => {
		const agent = makeAgent();
		const names = toolNames(agent);
		expect(names).not.toContain("jikji_find");
		expect(agent).not.toHaveProperty("findJikji");
		expect(agent).not.toHaveProperty("prepareJikji");
		expect(agent.refreshComponentStatus()).not.toHaveProperty("jikji");

		const lite = new AutoRAGLite({
			searchPaths: [FIXTURE_DIR],
			workspacePath: tmpDir,
			memoryPath: join(tmpDir, "memory.json"),
			minSync: { autoInstall: false },
		});
		expect(lite).not.toHaveProperty("prepareJikji");
	});

	it("omits jikji from new default configs and ignores legacy jikji keys in existing config files", () => {
		const defaultPath = join(tmpDir, "default-config.json");
		writeDefaultConfig(defaultPath, {
			searchPaths: [FIXTURE_DIR],
			workspacePath: tmpDir,
		});
		const written = JSON.parse(readFileSync(defaultPath, "utf8")) as Record<string, unknown>;
		expect(written).not.toHaveProperty("jikji");

		const configPath = join(tmpDir, "config.json");
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [FIXTURE_DIR],
				workspacePath: tmpDir,
				jikji: { enableMediaIndex: false },
			}),
			"utf8",
		);
		const resolved = resolveConfig({ flags: { config: configPath }, env: { HOME: tmpDir }, cwd: tmpDir });
		expect(resolved).not.toHaveProperty("jikji");
	});

	it("excludes jikji from refresh methods and rejects explicit --method jikji", () => {
		expect(parseMethodFlag("all")).not.toContain("jikji");
		expect(() => parseMethodFlag("jikji")).toThrow(/Unknown --method/i);
	});

	it("rejects removed jikji prefetch limit fields", () => {
		expect(() => normalizeLimitsConfig({ prefetch: { jikjiTopK: 10 } })).toThrow(/not a recognized field/);
		expect(() => normalizeLimitsConfig({ prefetch: { jikjiPathLimit: 50 } })).toThrow(/not a recognized field/);
	});
});
