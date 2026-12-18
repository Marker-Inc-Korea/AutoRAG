import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { MANAGE_INDEXING_TOOL_NAME } from "../../src/agent/indexing-tool.ts";
import { buildAgentOptions, resolveAgentModel, resolveConfig, writeConfigObject } from "../../src/cli/config.ts";
import { realMinSync } from "../helpers/real-minsync.ts";

const LIVE = process.env.AUTORAG_INDEXING_LIVE === "1" && Boolean(process.env.OPENROUTER_API_KEY);
const MODEL_ID = process.env.AUTORAG_INDEXING_LIVE_MODEL ?? "qwen/qwen3.7-flash";
const LIVE_TIER = process.env.AUTORAG_INDEXING_LIVE_TIER as "bm25-only" | "sparse+bm25" | "full" | undefined;
const REFRESH_OPTIONS = {
	methods: ["parsed", "minsync"] as ("parsed" | "minsync")[],
	...(LIVE_TIER === undefined ? {} : { tierOverride: LIVE_TIER }),
};

let root: string;
let savedPiAgentDir: string | undefined;

beforeEach(() => {
	root = realpathSync(mkdtempSync(join(tmpdir(), "arag-indexing-live-")));
	savedPiAgentDir = process.env.PI_CODING_AGENT_DIR;
});

afterEach(() => {
	if (savedPiAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
	else process.env.PI_CODING_AGENT_DIR = savedPiAgentDir;
	rmSync(root, { recursive: true, force: true });
});

describe.skipIf(!LIVE)("manage_indexing live e2e (real LLM, Jev, and MinSync)", () => {
	it("excludes a file and folder and adds a root via manage_indexing, updates MinSync, then re-includes", async () => {
		const docs = join(root, "docs");
		const archive = join(docs, "archive");
		const extra = join(root, "extra");
		const workspace = join(root, "workspace");
		const agentDir = join(root, "pi-agent");
		const memoryPath = join(root, "memory.json");
		const configPath = join(root, "config.json");
		for (const dir of [archive, extra, workspace, agentDir]) mkdirSync(dir, { recursive: true });
		process.env.PI_CODING_AGENT_DIR = agentDir;

		const keepFile = join(docs, "refund-policy.txt");
		const secretFile = join(docs, "secret-payroll.txt");
		const archivedFile = join(archive, "legacy-notes.txt");
		const extraFile = join(extra, "quarterly-budget.txt");
		writeFileSync(keepFile, "Refund exceptions require director approval before payout.\n");
		writeFileSync(secretFile, "Confidential payroll table for executive compensation 2026.\n");
		writeFileSync(archivedFile, "Archived legacy mainframe migration memo from 2019.\n");
		writeFileSync(extraFile, "Quarterly infrastructure budget reserves 42000 USD for storage.\n");

		writeConfigObject(configPath, {
			searchPaths: [docs],
			workspacePath: workspace,
			memoryPath,
			rankingLog: false,
		});

		const config = resolveConfig({
			flags: { config: configPath, "model-provider": "openrouter", "model-id": MODEL_ID },
			env: { ...process.env },
			cwd: root,
			readOnly: true,
		});
		const resolved = await resolveAgentModel(config);
		const baseOptions = buildAgentOptions(config);
		const agent = new AutoRAGAgent({
			...baseOptions,
			model: resolved.model,
			...(resolved.apiKey !== undefined ? { apiKey: resolved.apiKey } : {}),
			...(resolved.providerApiKeys !== undefined ? { providerApiKeys: resolved.providerApiKeys } : {}),
			minSync: {
				autoInstall: false,
				binaryPath: realMinSync(),
				...(LIVE_TIER === "bm25-only" ? { embedder: { id: "none" }, sparse: { id: "none" } } : {}),
			},
			jev: { backend: "openrouter" },
			permissionMode: "full",
			lightfind: false,
			webSearch: false,
			piAgentDir: agentDir,
			piSessionDir: join(root, "sessions"),
		});

		const firstRefresh = await agent.refresh(true, REFRESH_OPTIONS);
		expect(firstRefresh.minsync?.ok, JSON.stringify(firstRefresh.minsync)).toBe(true);
		expect(existsSync(join(workspace, ".autorag", "minsync", ".minsync", "cursor.json"))).toBe(true);

		const initialSecret = await agent.searchAllDocuments("Confidential payroll table executive compensation");
		expect(initialSecret.results.map((r) => r.source)).toContain(secretFile);

		const calledTurn1: string[] = [];
		const unsub1 = agent.subscribe((event) => {
			if (event.type === "tool_execution_start") calledTurn1.push(event.toolName);
		});
		try {
			await agent.searchDocuments(
				`인덱싱 설정에서 ${secretFile} 파일과 ${archive} 폴더를 제외하고, ${extra} 폴더를 인덱싱 검색 루트에 추가해줘.`,
			);
		} finally {
			unsub1();
		}

		expect(calledTurn1).toContain(MANAGE_INDEXING_TOOL_NAME);
		const savedAfterExclude = JSON.parse(readFileSync(configPath, "utf8")) as {
			searchPaths?: string[];
			excludePaths?: string[];
		};
		expect(savedAfterExclude.searchPaths).toContain(docs);
		expect(savedAfterExclude.searchPaths).toContain(extra);
		expect(savedAfterExclude.excludePaths).toContain(secretFile);
		expect(savedAfterExclude.excludePaths).toContain(archive);

		const secondRefresh = await agent.refresh(false, REFRESH_OPTIONS);
		expect(secondRefresh.minsync?.ok, JSON.stringify(secondRefresh.minsync)).toBe(true);

		const afterExcludeSecret = await agent.searchAllDocuments("Confidential payroll table executive compensation");
		expect(afterExcludeSecret.results.map((r) => r.source)).not.toContain(secretFile);
		const afterExcludeArchived = await agent.searchAllDocuments("Archived legacy mainframe migration memo");
		expect(afterExcludeArchived.results.map((r) => r.source)).not.toContain(archivedFile);
		const afterAddExtra = await agent.searchAllDocuments("Quarterly infrastructure budget 42000 USD");
		expect(afterAddExtra.results.map((r) => r.source)).toContain(extraFile);

		const calledTurn2: string[] = [];
		const unsub2 = agent.subscribe((event) => {
			if (event.type === "tool_execution_start") calledTurn2.push(event.toolName);
		});
		try {
			await agent.searchDocuments(
				`이제 ${secretFile} 파일을 다시 인덱싱에 포함시키고, ${extra} 폴더는 인덱싱 검색 루트에서 제거해줘.`,
			);
		} finally {
			unsub2();
		}

		expect(calledTurn2).toContain(MANAGE_INDEXING_TOOL_NAME);
		const savedAfterInclude = JSON.parse(readFileSync(configPath, "utf8")) as {
			searchPaths?: string[];
			excludePaths?: string[];
		};
		expect(savedAfterInclude.searchPaths).toEqual([docs]);
		expect(savedAfterInclude.excludePaths).toEqual([archive]);

		const thirdRefresh = await agent.refresh(false, REFRESH_OPTIONS);
		expect(thirdRefresh.minsync?.ok, JSON.stringify(thirdRefresh.minsync)).toBe(true);

		const afterReincludeSecret = await agent.searchAllDocuments("Confidential payroll table executive compensation");
		expect(afterReincludeSecret.results.map((r) => r.source)).toContain(secretFile);
		const afterRemoveExtra = await agent.searchAllDocuments("Quarterly infrastructure budget 42000 USD");
		expect(afterRemoveExtra.results.map((r) => r.source)).not.toContain(extraFile);
	}, 240_000);
});
