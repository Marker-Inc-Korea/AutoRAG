import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, delimiter, join } from "node:path";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { MANAGE_WOMBAT_TOOL_NAME } from "../../src/agent/wombat-tool.ts";
import { buildAgentOptions, resolveAgentModel, resolveConfig, writeConfigObject } from "../../src/cli/config.ts";
import { grepDatasourceSkills } from "../../src/datasource/grep.ts";
import { findWombatBinary } from "../../src/datasource/skills/wombat/index.ts";
import type { DatasourceSkill } from "../../src/datasource/types.ts";
import { realMinSync } from "../helpers/real-minsync.ts";

const WOMBAT_BIN = process.env.WOMBAT_BIN || findWombatBinary();
const LIVE_CLI = process.env.AUTORAG_WOMBAT_LIVE === "1" && Boolean(WOMBAT_BIN);
const LIVE_LLM = LIVE_CLI && Boolean(process.env.OPENROUTER_API_KEY);
const MODEL_ID = process.env.AUTORAG_WOMBAT_LIVE_MODEL ?? "qwen/qwen3.7-flash";

let root: string;
let savedPiAgentDir: string | undefined;
let savedPath: string | undefined;

function pathWithoutFakeMinSync(rawPath: string | undefined): string {
	return (rawPath ?? "")
		.split(delimiter)
		.filter((dir) => dir.length > 0 && !basename(dir).startsWith("autorag-fake-minsync-path-"))
		.join(delimiter);
}

function writeCodexSession(dir: string, id: string, text: string): void {
	mkdirSync(dir, { recursive: true });
	const lines = [
		JSON.stringify({ type: "session_meta", payload: { session_id: id, cwd: "/work/codex-app" } }),
		JSON.stringify({
			type: "response_item",
			payload: { type: "message", role: "user", content: [{ type: "input_text", text }] },
		}),
		JSON.stringify({
			type: "response_item",
			payload: { type: "message", role: "assistant", content: [{ type: "output_text", text: `Handled: ${text}` }] },
		}),
	];
	writeFileSync(join(dir, `rollout-${id}.jsonl`), `${lines.join("\n")}\n`);
}

function writePiSession(dir: string, id: string, text: string): void {
	const projectDir = join(dir, "--work-pi-app--");
	mkdirSync(projectDir, { recursive: true });
	const lines = [
		JSON.stringify({ type: "session", id, cwd: "/work/pi-app" }),
		JSON.stringify({ type: "message", message: { role: "user", content: [{ type: "text", text }] } }),
		JSON.stringify({
			type: "message",
			message: { role: "assistant", content: [{ type: "text", text: `Done: ${text}` }] },
		}),
	];
	writeFileSync(join(projectDir, `2026-11-04_${id}.jsonl`), `${lines.join("\n")}\n`);
}

beforeEach(() => {
	root = realpathSync(mkdtempSync(join(tmpdir(), "arag-wombat-mgmt-live-")));
	savedPiAgentDir = process.env.PI_CODING_AGENT_DIR;
	savedPath = process.env.PATH;
	process.env.PATH = pathWithoutFakeMinSync(savedPath);
});

afterEach(() => {
	if (savedPiAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
	else process.env.PI_CODING_AGENT_DIR = savedPiAgentDir;
	if (savedPath === undefined) delete process.env.PATH;
	else process.env.PATH = savedPath;
	rmSync(root, { recursive: true, force: true });
});

describe.skipIf(!LIVE_CLI)("manage_wombat live CLI + MinSync e2e", () => {
	it("updates tracked agents via manage_wombat, syncs real wombat, and filters retrieval end-to-end", async () => {
		const docs = join(root, "docs");
		const workspace = join(root, "workspace");
		const wombatData = join(root, "wombat-data");
		const codexDir = join(root, "fake-home", ".codex", "sessions");
		const piDir = join(root, "fake-home", ".pi", "agent", "sessions");
		const configPath = join(root, "config.json");
		mkdirSync(docs, { recursive: true });
		mkdirSync(workspace, { recursive: true });
		writeFileSync(join(docs, "readme.txt"), "local placeholder document\n");
		writeCodexSession(codexDir, "codex-001", "Refactor quantum billing ledger migration");
		writePiSession(piDir, "pi-001", "Configure zephyr telemetry pipeline alerts");

		writeConfigObject(configPath, {
			searchPaths: [docs],
			workspacePath: workspace,
			memoryPath: join(root, "memory.json"),
			rankingLog: false,
			minSync: {
				autoInstall: false,
				binaryPath: realMinSync(),
				embedder: { id: "none" },
				sparse: { id: "none" },
			},
			datasources: {
				wombat: {
					enabled: true,
					connector: {
						binaryPath: WOMBAT_BIN,
						dataDir: wombatData,
						embedder: "none",
						agents: ["codex"],
						sources: { codex: [codexDir], pi: [piDir] },
					},
				},
			},
		});

		const config1 = resolveConfig({ flags: { config: configPath }, cwd: root, env: { ...process.env } });
		const agent1 = new AutoRAGAgent({
			...buildAgentOptions(config1),
			minSync: { autoInstall: false, binaryPath: realMinSync(), embedder: { id: "none" }, sparse: { id: "none" } },
			lightfind: false,
			webSearch: false,
		});

		const refresh1 = await agent1.refresh(false, { methods: ["datasources"] });
		expect(refresh1.datasources?.[0]?.ok, JSON.stringify(refresh1.datasources)).toBe(true);

		const codexHit1 = await agent1.searchAllDocuments("quantum billing ledger", { scope: "/wombat/**", topK: 5 });
		expect(codexHit1.results.some((r) => r.metadata?.agent === "codex")).toBe(true);
		const piHit1 = await agent1.searchAllDocuments("zephyr telemetry pipeline", { scope: "/wombat/**", topK: 5 });
		expect(piHit1.results.some((r) => r.metadata?.agent === "pi")).toBe(false);

		const tool = (agent1 as unknown as { tools: readonly AgentTool[] }).tools.find(
			(t) => t.name === MANAGE_WOMBAT_TOOL_NAME,
		);
		expect(tool).toBeDefined();
		await tool?.execute("c1", { action: "update", add_agents: ["pi"] } as never);

		const saved = JSON.parse(readFileSync(configPath, "utf8")) as {
			datasources?: { wombat?: { connector?: { agents?: string[] } } };
		};
		expect(saved.datasources?.wombat?.connector?.agents).toEqual(["codex", "pi"]);

		const config2 = resolveConfig({ flags: { config: configPath }, cwd: root, env: { ...process.env } });
		const agent2 = new AutoRAGAgent({
			...buildAgentOptions(config2),
			minSync: { autoInstall: false, binaryPath: realMinSync(), embedder: { id: "none" }, sparse: { id: "none" } },
			lightfind: false,
			webSearch: false,
		});
		const refresh2 = await agent2.refresh(false, { methods: ["datasources"] });
		expect(refresh2.datasources?.[0]?.ok, JSON.stringify(refresh2.datasources)).toBe(true);

		const piHit2 = await agent2.searchAllDocuments("zephyr telemetry pipeline", { scope: "/wombat/**", topK: 5 });
		expect(piHit2.results.some((r) => r.metadata?.agent === "pi")).toBe(true);
	}, 60_000);

	it("indexes Dazzi sessions via real wombat and retrieves them through search_datasource_wombat and grep", async () => {
		const docs = join(root, "docs");
		const workspace = join(root, "workspace");
		const wombatData = join(root, "wombat-data");
		const dazziApp = join(root, "dazzi-app");
		const sessionsDir = join(dazziApp, "chat-sessions");
		const historyDir = join(dazziApp, "chat-history");
		const configPath = join(root, "config.json");
		mkdirSync(docs, { recursive: true });
		mkdirSync(workspace, { recursive: true });
		mkdirSync(sessionsDir, { recursive: true });
		mkdirSync(historyDir, { recursive: true });
		writeFileSync(join(docs, "readme.txt"), "local placeholder document\n");

		const sid = "dazzi-live-01";
		const filename = `2026-12-23T10-00-00-000Z_${sid}.jsonl`;
		writeFileSync(join(sessionsDir, "index.json"), JSON.stringify({ version: 1, chats: { "chat-1": filename } }));
		writeFileSync(
			join(historyDir, "chats.json"),
			JSON.stringify([{ id: "chat-1", title: "Dazzi Live E2E Session" }]),
		);
		const lines = [
			JSON.stringify({
				type: "session",
				id: sid,
				cwd: "/Users/alice/.autorag/workspace",
				timestamp: "2026-12-23T10:00:00.000Z",
			}),
			JSON.stringify({
				type: "custom",
				customType: "autorag.user-request",
				timestamp: "2026-12-23T10:00:01.000Z",
				data: { text: "dazzi_amber_ledger 회계 담당자 누구야?", kind: "request" },
			}),
			JSON.stringify({
				type: "message",
				timestamp: "2026-12-23T10:00:01.100Z",
				message: {
					role: "user",
					content: [
						{
							type: "text",
							text: "Query: dazzi_amber_ledger 회계 담당자 누구야?\n\nDAZZI_LIVE_WRAPPER_NOISE",
						},
					],
				},
			}),
			JSON.stringify({
				type: "message",
				timestamp: "2026-12-23T10:00:02.000Z",
				message: {
					role: "assistant",
					stopReason: "toolUse",
					content: [
						{ type: "thinking", thinking: "DAZZI_LIVE_THINKING_NOISE" },
						{ type: "text", text: "DAZZI_LIVE_PROGRESS_NOISE" },
						{ type: "toolCall", id: "tc-1", name: "read", arguments: { path: "/a.md" } },
					],
				},
			}),
			JSON.stringify({
				type: "message",
				timestamp: "2026-12-23T10:00:04.000Z",
				message: {
					role: "assistant",
					stopReason: "stop",
					content: [{ type: "text", text: "dazzi_amber_ledger 회계 담당자는 박지민 매니저입니다." }],
				},
			}),
		];
		writeFileSync(join(sessionsDir, filename), `${lines.join("\n")}\n`);

		writeConfigObject(configPath, {
			searchPaths: [docs],
			workspacePath: workspace,
			memoryPath: join(root, "memory.json"),
			rankingLog: false,
			minSync: {
				autoInstall: false,
				binaryPath: realMinSync(),
				embedder: { id: "none" },
				sparse: { id: "none" },
			},
			datasources: {
				wombat: {
					enabled: true,
					connector: {
						binaryPath: WOMBAT_BIN,
						dataDir: wombatData,
						embedder: "none",
						agents: ["dazzi"],
						sources: { dazzi: [dazziApp] },
					},
				},
			},
		});

		const config = resolveConfig({ flags: { config: configPath }, cwd: root, env: { ...process.env } });
		const agent = new AutoRAGAgent({
			...buildAgentOptions(config),
			minSync: { autoInstall: false, binaryPath: realMinSync(), embedder: { id: "none" }, sparse: { id: "none" } },
			lightfind: false,
			webSearch: false,
		});

		const refresh = await agent.refresh(false, { methods: ["datasources"] });
		expect(refresh.datasources?.[0]?.ok, JSON.stringify(refresh.datasources)).toBe(true);

		const tools = (agent as unknown as { tools: readonly AgentTool[] }).tools;
		const searchTool = tools.find((t) => t.name === "search_datasource_wombat");
		expect(searchTool).toBeDefined();
		const searchResult = await searchTool?.execute("s1", {
			query: "dazzi_amber_ledger",
			top_k: 5,
			agents: ["dazzi"],
		} as never);
		const searchText =
			searchResult?.content
				.filter((part): part is { type: "text"; text: string } => part.type === "text")
				.map((part) => part.text)
				.join("\n") ?? "";
		expect(searchText).toContain("dazzi:dazzi-live-01");
		expect(searchText).toContain("Dazzi Live E2E Session");
		expect(searchText).toContain("박지민");
		expect(searchText).not.toContain("DAZZI_LIVE_WRAPPER_NOISE");
		expect(searchText).not.toContain("DAZZI_LIVE_THINKING_NOISE");
		expect(searchText).not.toContain("DAZZI_LIVE_PROGRESS_NOISE");

		const datasourceSkills = (agent as unknown as { datasourceSkills: readonly DatasourceSkill[] }).datasourceSkills;
		const grepResult = await grepDatasourceSkills(datasourceSkills, "박지민", { scope: "/wombat" });
		expect(grepResult.hits.some((hit) => hit.metadata?.agent === "dazzi" && hit.content.includes("박지민"))).toBe(
			true,
		);
	}, 60_000);
});

describe.skipIf(!LIVE_LLM)("manage_wombat live LLM e2e", () => {
	it("invokes manage_wombat from natural language to add tracked coding agents and persists config.json", async () => {
		const docs = join(root, "docs");
		const workspace = join(root, "workspace");
		const wombatData = join(root, "wombat-data");
		const agentDir = join(root, "pi-agent");
		const configPath = join(root, "config.json");
		for (const dir of [docs, workspace, agentDir]) mkdirSync(dir, { recursive: true });
		process.env.PI_CODING_AGENT_DIR = agentDir;
		writeFileSync(join(docs, "note.txt"), "note\n");

		writeConfigObject(configPath, {
			searchPaths: [docs],
			workspacePath: workspace,
			memoryPath: join(root, "memory.json"),
			rankingLog: false,
			datasources: {
				wombat: {
					enabled: true,
					connector: {
						binaryPath: WOMBAT_BIN,
						dataDir: wombatData,
						agents: ["claude-code"],
					},
				},
			},
		});

		const config = resolveConfig({
			flags: { config: configPath, "model-provider": "openrouter", "model-id": MODEL_ID },
			env: { ...process.env },
			cwd: root,
			readOnly: true,
		});
		const resolved = await resolveAgentModel(config);
		const agent = new AutoRAGAgent({
			...buildAgentOptions(config),
			model: resolved.model,
			...(resolved.apiKey !== undefined ? { apiKey: resolved.apiKey } : {}),
			...(resolved.providerApiKeys !== undefined ? { providerApiKeys: resolved.providerApiKeys } : {}),
			minSync: { autoInstall: false, binaryPath: realMinSync(), embedder: { id: "none" }, sparse: { id: "none" } },
			jev: { backend: "openrouter" },
			permissionMode: "full",
			lightfind: false,
			webSearch: false,
			piAgentDir: agentDir,
			piSessionDir: join(root, "sessions"),
		});

		const called: string[] = [];
		const unsub = agent.subscribe((event) => {
			if (event.type === "tool_execution_start") called.push(event.toolName);
		});
		try {
			await agent.searchDocuments("wombat 추적 코딩 에이전트 설정에 codex랑 gemini 추가해줘.");
		} finally {
			unsub();
		}

		expect(called).toContain(MANAGE_WOMBAT_TOOL_NAME);
		const saved = JSON.parse(readFileSync(configPath, "utf8")) as {
			datasources?: { wombat?: { connector?: { agents?: string[] } } };
		};
		expect(saved.datasources?.wombat?.connector?.agents).toEqual(
			expect.arrayContaining(["claude-code", "codex", "gemini"]),
		);
	}, 90_000);
});
