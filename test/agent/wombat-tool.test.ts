import { mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
	applyWombatConfigPatch,
	createManageWombatTool,
	MANAGE_WOMBAT_TOOL_NAME,
	type ManageWombatDetails,
	type WombatConnectionSnapshot,
} from "../../src/agent/wombat-tool.ts";
import {
	defaultWombatAgentCandidatePaths,
	detectLocalWombatAgents,
	normalizeWombatAgentId,
	WOMBAT_AGENT_SPECS,
	WOMBAT_AGENTS,
} from "../../src/datasource/skills/wombat/index.ts";

describe("wombat agent catalog and local detection", () => {
	let root: string;

	beforeEach(() => {
		root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-wombat-detect-")));
	});

	afterEach(() => {
		rmSync(root, { recursive: true, force: true });
	});

	it("covers every canonical wombat agent in WOMBAT_AGENT_SPECS", () => {
		expect(WOMBAT_AGENT_SPECS.map((spec) => spec.id)).toEqual([...WOMBAT_AGENTS]);
		for (const spec of WOMBAT_AGENT_SPECS) {
			expect(spec.label.length).toBeGreaterThan(0);
			expect(normalizeWombatAgentId(spec.id)).toBe(spec.id);
			expect(normalizeWombatAgentId(spec.label)).toBe(spec.id);
		}
	});

	it("normalizes common aliases and case/spacing variants to canonical agent ids", () => {
		expect(normalizeWombatAgentId("Claude Code")).toBe("claude-code");
		expect(normalizeWombatAgentId("claude")).toBe("claude-code");
		expect(normalizeWombatAgentId("CLAUDE_CODE")).toBe("claude-code");
		expect(normalizeWombatAgentId("oh-my-pi")).toBe("omp");
		expect(normalizeWombatAgentId("gemini-cli")).toBe("gemini");
		expect(normalizeWombatAgentId("github-copilot")).toBe("copilot");
		expect(normalizeWombatAgentId("factory-droid")).toBe("droid");
		expect(normalizeWombatAgentId("kilocode")).toBe("kilo");
		expect(normalizeWombatAgentId("agy")).toBe("antigravity");
		expect(normalizeWombatAgentId("google-antigravity")).toBe("antigravity");
		expect(normalizeWombatAgentId("antigravity-cli")).toBe("antigravity");
		expect(normalizeWombatAgentId("dazzi")).toBe("dazzi");
		expect(normalizeWombatAgentId("dazzi-app")).toBe("dazzi");
		expect(normalizeWombatAgentId("autorag")).toBe("dazzi");
		expect(normalizeWombatAgentId("unknown-agent")).toBeUndefined();
	});

	it("detects installed coding agents from default home paths and env overrides", () => {
		const home = join(root, "home");
		const customCodex = join(root, "custom-codex");
		mkdirSync(join(home, ".claude", "projects"), { recursive: true });
		mkdirSync(join(customCodex, "sessions"), { recursive: true });
		mkdirSync(join(home, ".pi", "agent", "sessions"), { recursive: true });
		mkdirSync(join(home, ".gemini", "antigravity"), { recursive: true });
		mkdirSync(join(home, ".gemini", "antigravity-cli"), { recursive: true });

		const detected = detectLocalWombatAgents({ HOME: home, CODEX_HOME: customCodex });
		const byId = new Map(detected.map((entry) => [entry.id, entry]));

		expect(byId.get("claude-code")?.detected).toBe(true);
		expect(byId.get("claude-code")?.detectedPaths).toEqual([join(home, ".claude", "projects")]);
		expect(byId.get("codex")?.detected).toBe(true);
		expect(byId.get("codex")?.detectedPaths).toEqual([join(customCodex, "sessions")]);
		expect(byId.get("pi")?.detected).toBe(true);
		expect(byId.get("antigravity")?.detected).toBe(true);
		expect(byId.get("antigravity")?.detectedPaths).toEqual([
			join(home, ".gemini", "antigravity"),
			join(home, ".gemini", "antigravity-cli"),
		]);
		expect(byId.get("gemini")?.detected).toBe(true);
		expect(byId.get("aider")?.requiresCustomPath).toBe(true);
	});

	it("resolves Dazzi session paths per platform and honors DAZZI_SESSIONS_DIR / DAZZI_HOME overrides", () => {
		const home = join(root, "home");
		const macSessions = join(home, "Library", "Application Support", "@autorag", "app", "chat-sessions");
		mkdirSync(macSessions, { recursive: true });

		expect(defaultWombatAgentCandidatePaths("dazzi", { HOME: home }, "darwin")).toEqual([
			join(home, "Library", "Application Support", "@autorag", "app", "chat-sessions"),
			join(home, "Library", "Application Support", "Dazzi", "chat-sessions"),
			join(home, "Library", "Application Support", "Dazzi Preview", "chat-sessions"),
		]);
		expect(defaultWombatAgentCandidatePaths("dazzi", { HOME: home, APPDATA: "/win/roaming" }, "win32")).toEqual([
			join("/win/roaming", "@autorag", "app", "chat-sessions"),
			join("/win/roaming", "Dazzi", "chat-sessions"),
			join("/win/roaming", "Dazzi Preview", "chat-sessions"),
		]);
		expect(defaultWombatAgentCandidatePaths("dazzi", { HOME: home, XDG_CONFIG_HOME: "/lin/cfg" }, "linux")).toEqual([
			join("/lin/cfg", "@autorag", "app", "chat-sessions"),
			join("/lin/cfg", "Dazzi", "chat-sessions"),
			join("/lin/cfg", "Dazzi Preview", "chat-sessions"),
		]);
		expect(
			defaultWombatAgentCandidatePaths(
				"dazzi",
				{ HOME: home, DAZZI_SESSIONS_DIR: "/custom/dazzi-sessions" },
				"darwin",
			),
		).toEqual(["/custom/dazzi-sessions"]);
		expect(
			defaultWombatAgentCandidatePaths("dazzi", { HOME: home, DAZZI_HOME: "/custom/dazzi-home" }, "darwin"),
		).toEqual(["/custom/dazzi-home"]);

		const detected = detectLocalWombatAgents({ HOME: home }, undefined, "darwin");
		const dazzi = detected.find((entry) => entry.id === "dazzi");
		expect(dazzi?.detected).toBe(true);
		expect(dazzi?.detectedPaths).toEqual([macSessions]);
	});
});

describe("applyWombatConfigPatch and manage_wombat tool", () => {
	let root: string;
	let repoA: string;
	let repoB: string;

	beforeEach(() => {
		root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-wombat-tool-")));
		repoA = join(root, "repo-a");
		repoB = join(root, "repo-b");
		mkdirSync(repoA, { recursive: true });
		mkdirSync(repoB, { recursive: true });
	});

	afterEach(() => {
		rmSync(root, { recursive: true, force: true });
	});

	it("creates a wombat connection with normalized agents when none is configured yet", () => {
		const outcome = applyWombatConfigPatch(
			undefined,
			{ addAgents: ["Claude Code", "codex", "oh-my-pi"] },
			{ alias: "wombat", baseDir: root },
		);

		expect(outcome.changed).toBe(true);
		expect(outcome.connection.enabled).toBe(true);
		expect(outcome.connection.agents).toEqual(["claude-code", "codex", "omp"]);
		expect(outcome.addedAgents).toEqual(["claude-code", "codex", "omp"]);
	});

	it("adds and removes agents from an existing allowlist and supports removing from all-agents mode", () => {
		const initial: WombatConnectionSnapshot = {
			alias: "wombat",
			configured: true,
			enabled: true,
			agents: ["claude-code"],
			sources: {},
			includeSubagents: false,
			includeEphemeral: false,
		};

		const added = applyWombatConfigPatch(
			initial,
			{ addAgents: ["gemini-cli", "claude"] },
			{ alias: "wombat", baseDir: root },
		);
		expect(added.changed).toBe(true);
		expect(added.connection.agents).toEqual(["claude-code", "gemini"]);
		expect(added.addedAgents).toEqual(["gemini"]);

		const removed = applyWombatConfigPatch(
			added.connection,
			{ removeAgents: ["claude-code"] },
			{ alias: "wombat", baseDir: root },
		);
		expect(removed.changed).toBe(true);
		expect(removed.connection.agents).toEqual(["gemini"]);
		expect(removed.removedAgents).toEqual(["claude-code"]);

		const trackAll: WombatConnectionSnapshot = {
			...initial,
			agents: undefined,
		};
		const excludedOne = applyWombatConfigPatch(
			trackAll,
			{ removeAgents: ["aider"] },
			{ alias: "wombat", baseDir: root },
		);
		expect(excludedOne.changed).toBe(true);
		expect(excludedOne.connection.agents).toHaveLength(WOMBAT_AGENTS.length - 1);
		expect(excludedOne.connection.agents).not.toContain("aider");
	});

	it("clears the agents filter with trackAllAgents or empty setAgents", () => {
		const filtered: WombatConnectionSnapshot = {
			alias: "wombat",
			configured: true,
			enabled: true,
			agents: ["claude-code", "codex"],
			sources: {},
			includeSubagents: false,
			includeEphemeral: false,
		};

		const reset = applyWombatConfigPatch(filtered, { trackAllAgents: true }, { alias: "wombat", baseDir: root });
		expect(reset.changed).toBe(true);
		expect(reset.connection.agents).toBeUndefined();

		const resetByEmpty = applyWombatConfigPatch(filtered, { setAgents: [] }, { alias: "wombat", baseDir: root });
		expect(resetByEmpty.changed).toBe(true);
		expect(resetByEmpty.connection.agents).toBeUndefined();
	});

	it("rejects unknown agent names and refuses removing every tracked agent", () => {
		const initial: WombatConnectionSnapshot = {
			alias: "wombat",
			configured: true,
			enabled: true,
			agents: ["claude-code"],
			sources: {},
			includeSubagents: false,
			includeEphemeral: false,
		};

		expect(() =>
			applyWombatConfigPatch(initial, { addAgents: ["not-a-real-agent"] }, { alias: "wombat", baseDir: root }),
		).toThrow(/unknown wombat agent/u);

		expect(() =>
			applyWombatConfigPatch(initial, { removeAgents: ["claude-code"] }, { alias: "wombat", baseDir: root }),
		).toThrow(/at least one/u);
	});

	it("adds and removes custom sources and toggles includeSubagents and includeEphemeral", () => {
		const initial: WombatConnectionSnapshot = {
			alias: "wombat",
			configured: true,
			enabled: true,
			agents: undefined,
			sources: {},
			includeSubagents: false,
			includeEphemeral: false,
		};

		const updated = applyWombatConfigPatch(
			initial,
			{
				addSources: { aider: [repoA, repoB] },
				includeSubagents: true,
				includeEphemeral: true,
			},
			{ alias: "wombat", baseDir: root },
		);
		expect(updated.changed).toBe(true);
		expect(updated.connection.sources).toEqual({ aider: [repoA, repoB] });
		expect(updated.connection.includeSubagents).toBe(true);
		expect(updated.connection.includeEphemeral).toBe(true);

		const pruned = applyWombatConfigPatch(
			updated.connection,
			{ removeSources: { aider: [repoA] } },
			{ alias: "wombat", baseDir: root },
		);
		expect(pruned.connection.sources).toEqual({ aider: [repoB] });

		const cleared = applyWombatConfigPatch(
			pruned.connection,
			{ removeSources: { aider: [] } },
			{ alias: "wombat", baseDir: root },
		);
		expect(cleared.connection.sources).toEqual({});
	});

	it("executes status and update through createManageWombatTool", async () => {
		let stored: WombatConnectionSnapshot[] = [];
		const tool = createManageWombatTool({
			list: () => stored,
			upsert: (next) => {
				stored = [...stored.filter((item) => item.alias !== next.alias), next];
				return next;
			},
			resolveBaseDir: () => root,
			env: () => ({ HOME: root }),
		});

		expect(tool.name).toBe(MANAGE_WOMBAT_TOOL_NAME);

		const statusBefore = await tool.execute("t1", { action: "status" } as never);
		const detailsBefore = statusBefore.details as ManageWombatDetails;
		expect(detailsBefore.action).toBe("status");
		expect(detailsBefore.connections).toEqual([]);
		expect(detailsBefore.supportedAgents).toHaveLength(WOMBAT_AGENTS.length);

		const updateRes = await tool.execute("t2", {
			action: "update",
			add_agents: ["claude-code", "codex"],
			add_sources: { aider: [repoA] },
			include_subagents: true,
		} as never);
		const updateDetails = updateRes.details as ManageWombatDetails;
		expect(updateDetails.action).toBe("update");
		expect(updateDetails.changed).toBe(true);
		expect(updateDetails.connection?.agents).toEqual(["claude-code", "codex"]);
		expect(updateDetails.connection?.sources).toEqual({ aider: [repoA] });
		expect(updateDetails.connection?.includeSubagents).toBe(true);
	});
});
