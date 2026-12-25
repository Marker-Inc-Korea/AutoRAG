import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { resolveAgentModel, resolveConfig } from "../../src/cli/config.ts";

const LIVE = process.env.AUTORAG_RUNTIME_SURFACE_LIVE === "1" && Boolean(process.env.OPENROUTER_API_KEY);
const MODEL_ID = process.env.AUTORAG_LIVE_MODEL ?? "deepseek/deepseek-v4.1-flash-1214";

let root: string;

beforeEach(() => {
	root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-surface-live-")));
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

async function makeLiveAgent(options: {
	readonly docsDir: string;
	readonly hostContext: NonNullable<ConstructorParameters<typeof AutoRAGAgent>[0]["hostContext"]>;
	readonly hostStateProvider?: ConstructorParameters<typeof AutoRAGAgent>[0]["hostStateProvider"];
}) {
	const agentDir = join(root, "agent");
	const wsDir = join(root, "ws");
	const sessionDir = join(root, "sessions");
	mkdirSync(agentDir, { recursive: true });
	mkdirSync(wsDir, { recursive: true });
	mkdirSync(sessionDir, { recursive: true });
	const cfgPath = join(root, "config.json");
	writeFileSync(cfgPath, JSON.stringify({ searchPaths: [options.docsDir] }));
	const config = resolveConfig({
		flags: { "model-provider": "openrouter", "model-id": MODEL_ID },
		env: { ...process.env, AUTORAG_CONFIG: cfgPath, AUTORAG_HOME: root, PI_CODING_AGENT_DIR: agentDir },
		cwd: root,
		readOnly: true,
	});
	const resolved = await resolveAgentModel(config);
	return new AutoRAGAgent({
		model: resolved.model,
		...(resolved.apiKey !== undefined ? { apiKey: resolved.apiKey } : {}),
		...(resolved.providerApiKeys !== undefined ? { providerApiKeys: resolved.providerApiKeys } : {}),
		searchPaths: [options.docsDir],
		workspacePath: wsDir,
		memoryPath: join(root, "memory.json"),
		minSync: { autoInstall: false },
		lightfind: false,
		dupey: false,
		filee: false,
		rerank: false,
		rankingLog: false,
		piAgentDir: agentDir,
		piSessionDir: sessionDir,
		persistPiSessions: false,
		hostContext: options.hostContext,
		...(options.hostStateProvider !== undefined ? { hostStateProvider: options.hostStateProvider } : {}),
	});
}

describe.skipIf(!LIVE)("live E2E: runtime surface context & inspect_runtime_state", () => {
	it("uses inspect_runtime_state and knows TUI slash commands on tui surface", async () => {
		const docsDir = join(root, "alpha-project-docs");
		mkdirSync(docsDir, { recursive: true });
		const stateProbe = vi.fn(() => ({ probed: true }));
		const agent = await makeLiveAgent({
			docsDir,
			hostContext: { surface: "tui" },
			hostStateProvider: stateProbe,
		});
		const response = await agent.searchDocuments(
			"Check my current runtime state: which search folder is configured, and what TUI slash command cycles routing mode?",
			{ routeOverride: "extra" },
		);
		expect(stateProbe).toHaveBeenCalled();
		expect(response.answer).toContain(basename(docsDir));
		expect(response.answer).toContain("/mode");
	}, 90_000);

	it("inspects live hostStateProvider on dazzi surface without suggesting CLI commands", async () => {
		const docsDir = join(root, "work-handbook");
		mkdirSync(docsDir, { recursive: true });
		const stateProbe = vi.fn(() => ({ connectedApps: ["obsidian"], indexingState: "ready" }));
		const agent = await makeLiveAgent({
			docsDir,
			hostContext: { surface: "dazzi", appName: "Dazzi" },
			hostStateProvider: stateProbe,
		});
		const response = await agent.searchDocuments("지금 내 앱에 어떤 폴더랑 앱이 연결돼 있는지 확인해줘.", {
			routeOverride: "extra",
		});
		expect(stateProbe).toHaveBeenCalled();
		expect(response.answer).toContain(basename(docsDir));
		expect(response.answer.toLowerCase()).toContain("obsidian");
		expect(response.answer).not.toContain("autorag health");
	}, 90_000);
});
