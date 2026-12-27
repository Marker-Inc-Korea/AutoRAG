import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AutoRAGAgent, type AutoRAGRefreshStage1Info } from "../../src/agent/agent.ts";
import { runDuplicates } from "../../src/cli/commands/duplicates.ts";
import { buildProgressiveRefreshOptions, parseTierFlag } from "../../src/cli/commands/refresh.ts";
import type { CommandContext } from "../../src/cli/commands/types.ts";
import { MinSyncClient } from "../../src/minsync/client.ts";
import type { MinSyncIndexingTier } from "../../src/minsync/hardware.ts";
import { MinSyncVectorMethod } from "../../src/minsync/method.ts";
import { fakeMinSyncStageSimulatorPath } from "../helpers/fake-minsync.ts";

let root: string;
let docs: string;
let fakeMinSyncBin: string;

function writeFakeMinSync(binaryPath: string): void {
	writeFileSync(
		binaryPath,
		`#!/usr/bin/env node
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const args = process.argv.slice(2);
if (args[0] === "stage") {
  const eqArg = args.find((a) => a.startsWith("--state-dir="));
  const flagAt = args.indexOf("--state-dir");
  const stateDir = eqArg ? eqArg.slice("--state-dir=".length) : flagAt >= 0 ? args[flagAt + 1] : args[1];
  require(${JSON.stringify(fakeMinSyncStageSimulatorPath)}).runStage({ stateDir });
} else {
  console.log(JSON.stringify({ ok: true }));
}
`,
		{ mode: 0o755 },
	);
}

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-progressive-"));
	docs = join(root, "docs");
	mkdirSync(docs, { recursive: true });
	writeFileSync(join(docs, "guide.txt"), "Progressive tiered indexing guide content.\n", "utf8");
	fakeMinSyncBin = join(root, "fake-minsync.mjs");
	writeFakeMinSync(fakeMinSyncBin);
});

afterEach(() => {
	vi.restoreAllMocks();
	rmSync(root, { recursive: true, force: true });
});

describe("progressive tiered indexing in AutoRAGAgent", () => {
	it("runs Stage 1 bm25-only first and then Stage 2 hardware-tier upgrade without re-parsing", async () => {
		const recordedSyncConfigs: Array<{
			embedder: unknown;
			sparse: unknown;
			bm25: unknown;
		}> = [];
		vi.spyOn(MinSyncClient.prototype, "sync").mockImplementation(async function (this: MinSyncClient) {
			const internal = this as unknown as {
				embedder?: unknown;
				sparse?: unknown;
				bm25?: unknown;
				workspacePath: string;
			};
			recordedSyncConfigs.push({
				embedder: internal.embedder,
				sparse: internal.sparse,
				bm25: internal.bm25,
			});
			return {
				ok: true,
				synced: 1,
				workspacePath: internal.workspacePath,
			};
		});

		const stage1Events: AutoRAGRefreshStage1Info[] = [];
		const agent = new AutoRAGAgent({
			workspacePath: root,
			searchPaths: [docs],
			memoryPath: join(root, "memory.json"),
			lightfind: false,
			dupey: false,
			minSync: {
				binaryPath: fakeMinSyncBin,
				autoInstall: false,
				embedder: { id: "native:google/embeddinggemma-2" },
				sparse: { id: "native:KURE-Sparse-nano" },
				bm25: { enabled: true, language: "multilingual" },
			},
		});

		const result = await agent.refresh(false, {
			methods: ["parsed", "minsync"],
			progressive: true,
			onStage1Ready: (info) => stage1Events.push(info),
		});

		expect(result.minsync?.ok).toBe(true);
		expect(result.staged).toBe(true);
		expect(result.tier).toBe("full");
		expect(result.pendingUpgradeTier).toBeUndefined();
		expect(stage1Events).toHaveLength(1);
		expect(stage1Events[0]).toMatchObject({
			stage1Tier: "bm25-only",
			targetTier: "full",
			written: 1,
		});
		expect(recordedSyncConfigs).toHaveLength(2);
		expect(recordedSyncConfigs[0]).toEqual({
			embedder: { id: "none" },
			sparse: { id: "none" },
			bm25: { enabled: true, language: "multilingual" },
		});
		expect(recordedSyncConfigs[1]).toEqual({
			embedder: { id: "native:google/embeddinggemma-2" },
			sparse: { id: "native:KURE-Sparse-nano" },
			bm25: { enabled: true, language: "multilingual" },
		});
	});

	it("returns immediately after Stage 1 with pendingUpgradeTier when stage1Only is true", async () => {
		const recordedSyncConfigs: Array<{ embedder: unknown; sparse: unknown }> = [];
		vi.spyOn(MinSyncClient.prototype, "sync").mockImplementation(async function (this: MinSyncClient) {
			const internal = this as unknown as { embedder?: unknown; sparse?: unknown; workspacePath: string };
			recordedSyncConfigs.push({ embedder: internal.embedder, sparse: internal.sparse });
			return { ok: true, synced: 1, workspacePath: internal.workspacePath };
		});

		const agent = new AutoRAGAgent({
			workspacePath: root,
			searchPaths: [docs],
			memoryPath: join(root, "memory.json"),
			lightfind: false,
			dupey: false,
			minSync: {
				binaryPath: fakeMinSyncBin,
				autoInstall: false,
				embedder: { id: "none" },
				sparse: { id: "native:KURE-Sparse-nano" },
				bm25: { enabled: true, language: "multilingual" },
			},
		});

		const result = await agent.refresh(false, {
			methods: ["parsed", "minsync"],
			stage1Only: true,
		});

		expect(result.staged).toBe(true);
		expect(result.tier).toBe("sparse+bm25");
		expect(result.pendingUpgradeTier).toBe("sparse+bm25");
		expect(recordedSyncConfigs).toHaveLength(1);
		expect(recordedSyncConfigs[0]).toEqual({
			embedder: { id: "none" },
			sparse: { id: "none" },
		});
	});

	it("skips Stage 2 completely when hardware tier is already bm25-only", async () => {
		const recordedSyncConfigs: Array<{ embedder: unknown; sparse: unknown }> = [];
		vi.spyOn(MinSyncClient.prototype, "sync").mockImplementation(async function (this: MinSyncClient) {
			const internal = this as unknown as { embedder?: unknown; sparse?: unknown; workspacePath: string };
			recordedSyncConfigs.push({ embedder: internal.embedder, sparse: internal.sparse });
			return { ok: true, synced: 1, workspacePath: internal.workspacePath };
		});

		const stage1Events: AutoRAGRefreshStage1Info[] = [];
		const agent = new AutoRAGAgent({
			workspacePath: root,
			searchPaths: [docs],
			memoryPath: join(root, "memory.json"),
			lightfind: false,
			dupey: false,
			minSync: {
				binaryPath: fakeMinSyncBin,
				autoInstall: false,
				embedder: { id: "none" },
				sparse: { id: "none" },
				bm25: { enabled: true, language: "multilingual" },
			},
		});

		const result = await agent.refresh(false, {
			methods: ["parsed", "minsync"],
			progressive: true,
			onStage1Ready: (info) => stage1Events.push(info),
		});

		expect(result.staged).toBeUndefined();
		expect(result.tier).toBe("bm25-only");
		expect(result.pendingUpgradeTier).toBeUndefined();
		expect(stage1Events).toHaveLength(0);
		expect(recordedSyncConfigs).toHaveLength(1);
	});

	it("degrades Stage 2 from full to sparse+bm25 when dense embedder is unavailable", async () => {
		const recordedTiers: Array<{ embedder: unknown; sparse: unknown }> = [];
		vi.spyOn(MinSyncClient.prototype, "sync").mockImplementation(async function (this: MinSyncClient) {
			const internal = this as unknown as {
				embedder?: { id?: string };
				sparse?: { id?: string };
				workspacePath: string;
			};
			recordedTiers.push({ embedder: internal.embedder, sparse: internal.sparse });
			if (internal.embedder?.id === "native:google/embeddinggemma-2") {
				return {
					ok: false,
					synced: 0,
					workspacePath: internal.workspacePath,
					reason: "check-failed: embedder unavailable",
					diagnostic: { code: "embedder-unavailable", message: "dense down", retryable: true },
				};
			}
			return { ok: true, synced: 1, workspacePath: internal.workspacePath };
		});

		const agent = new AutoRAGAgent({
			workspacePath: root,
			searchPaths: [docs],
			memoryPath: join(root, "memory.json"),
			lightfind: false,
			dupey: false,
			minSync: {
				binaryPath: fakeMinSyncBin,
				autoInstall: false,
				embedder: { id: "native:google/embeddinggemma-2" },
				sparse: { id: "native:KURE-Sparse-nano" },
				bm25: { enabled: true, language: "multilingual" },
			},
		});

		const result = await agent.refresh(false, {
			methods: ["parsed", "minsync"],
			progressive: true,
		});

		expect(result.minsync?.ok).toBe(true);
		expect(recordedTiers).toEqual([
			{ embedder: { id: "none" }, sparse: { id: "none" } },
			{ embedder: { id: "native:google/embeddinggemma-2" }, sparse: { id: "native:KURE-Sparse-nano" } },
			{ embedder: { id: "none" }, sparse: { id: "native:KURE-Sparse-nano" } },
		]);
	});

	it("queries Stage 1 bm25-only workspace directly in bm25 mode even on a full-tier retriever", async () => {
		const minsyncDir = join(root, ".autorag", "minsync", ".minsync");
		mkdirSync(minsyncDir, { recursive: true });
		writeFileSync(
			join(minsyncDir, "config.toml"),
			'[embedder]\nid = "none"\n\n[sparse]\nid = "none"\n\n[bm25]\nenabled = true\nlanguage = "multilingual"\n',
			"utf8",
		);
		writeFileSync(join(minsyncDir, "cursor.json"), '{"ready":true}', "utf8");
		const queriedModes: string[] = [];
		vi.spyOn(MinSyncClient.prototype, "query").mockImplementation(async (_q, _k, mode) => {
			queriedModes.push(mode ?? "default");
			return [];
		});

		const method = new MinSyncVectorMethod({
			root,
			binaryPath: fakeMinSyncBin,
			workspacePath: join(root, ".autorag", "minsync"),
			autoInstall: false,
			embedder: { id: "native:google/embeddinggemma-2" },
			sparse: { id: "native:KURE-Sparse-nano" },
			bm25: { enabled: true, language: "multilingual" },
			mode: "hybrid",
		});

		await method.retrieve("custody appeal", { topK: 5 });
		expect(queriedModes).toEqual(["bm25"]);
	});

	it("reports the dense embedder model only when the built workspace uses the dense embedder", () => {
		const minsyncDir = join(root, ".autorag", "minsync", ".minsync");
		mkdirSync(minsyncDir, { recursive: true });
		const method = new MinSyncVectorMethod({
			root,
			binaryPath: fakeMinSyncBin,
			workspacePath: join(root, ".autorag", "minsync"),
			autoInstall: false,
			embedder: { id: "native:google/embeddinggemma-2" },
			sparse: { id: "native:KURE-Sparse-nano" },
			bm25: { enabled: true, language: "multilingual" },
		});
		expect(method.queryEmbedderModel()).toBe("google/embeddinggemma-2");

		writeFileSync(
			join(minsyncDir, "config.toml"),
			'[embedder]\nid = "none"\n\n[sparse]\nid = "native:KURE-Sparse-nano"\n\n[bm25]\nenabled = true\nlanguage = "multilingual"\n',
			"utf8",
		);
		expect(method.queryEmbedderModel()).toBeUndefined();

		writeFileSync(
			join(minsyncDir, "config.toml"),
			'[embedder]\nid = "none"\n\n[sparse]\nid = "none"\n\n[bm25]\nenabled = true\nlanguage = "multilingual"\n',
			"utf8",
		);
		expect(method.queryEmbedderModel()).toBeUndefined();
	});

	it("preserves Stage 1 bm25-only workspace when mode-switch preflight embedder check fails", async () => {
		const wsDir = join(root, "minsync-preserve");
		const dotDir = join(wsDir, ".minsync");
		mkdirSync(dotDir, { recursive: true });
		const stage1Config = '[embedder]\nid = "none"\n\n[sparse]\nid = "none"\n\n[bm25]\nenabled = true\n';
		writeFileSync(join(dotDir, "config.toml"), stage1Config, "utf8");
		writeFileSync(join(dotDir, "cursor.json"), '{"stage1":true}', "utf8");

		const logPath = join(root, "calls.log");
		const fakeBin = join(root, "preflight-fail-minsync.mjs");
		writeFileSync(
			fakeBin,
			`#!/usr/bin/env node
import { appendFileSync } from "node:fs";
const args = process.argv.slice(2);
appendFileSync(${JSON.stringify(logPath)}, JSON.stringify(args) + "\\n");
if (args[0] === "check") {
  console.log(JSON.stringify({ embedder_ok: false, vectorstore_ok: true }));
  console.error("embedder check failed: 500 Internal Server Error");
  process.exit(2);
}
console.log(JSON.stringify({ ok: true }));
`,
			{ mode: 0o755 },
		);

		const client = new MinSyncClient({
			binaryPath: fakeBin,
			workspacePath: wsDir,
			embedder: { id: "native:google/embeddinggemma-2" },
			sparse: { id: "native:KURE-Sparse-nano" },
			bm25: { enabled: true, language: "multilingual" },
		});

		const res = await client.sync(false);
		expect(res.ok).toBe(false);
		expect(res.diagnostic?.code).toBe("embedder-unavailable");
		expect(readFileSync(join(dotDir, "config.toml"), "utf8")).toBe(stage1Config);
		expect(existsSync(join(dotDir, "cursor.json"))).toBe(true);
		const calls = readFileSync(logPath, "utf8")
			.trim()
			.split("\n")
			.map((l) => JSON.parse(l) as string[]);
		expect(calls.some((c) => c[0] === "init")).toBe(false);
	});
});

describe("CLI progressive refresh and duplicates flags", () => {
	it("parses valid --tier values and rejects unknown ones", () => {
		expect(parseTierFlag("bm25-only")).toBe<MinSyncIndexingTier>("bm25-only");
		expect(parseTierFlag("sparse+bm25")).toBe<MinSyncIndexingTier>("sparse+bm25");
		expect(parseTierFlag("full")).toBe<MinSyncIndexingTier>("full");
		expect(parseTierFlag(undefined)).toBeUndefined();
		expect(() => parseTierFlag("invalid")).toThrow(/Unknown --tier/u);
	});

	it("enables progressive staging by default and maps --background-upgrade to stage1Only", () => {
		const stderr: string[] = [];
		const ctx: CommandContext = {
			positionals: [],
			flags: { "background-upgrade": true },
			json: false,
			debug: false,
			cwd: root,
			stdout: () => undefined,
			stderr: (line) => stderr.push(line),
		};
		const { options, backgroundUpgrade } = buildProgressiveRefreshOptions(ctx, new AbortController().signal);
		expect(backgroundUpgrade).toBe(true);
		expect(options.progressive).toBe(true);
		expect(options.stage1Only).toBe(true);
		options.onStage1Ready?.({
			stage1Tier: "bm25-only",
			targetTier: "full",
			scanned: 10,
			written: 10,
			synced: 10,
		});
		expect(stderr[0]).toContain("stage 1 ready (bm25-only");
		expect(stderr[0]).toContain("background upgrade to full");
	});

	it("supports --images-only mode in runDuplicates", async () => {
		const stdout: string[] = [];
		const ctx: CommandContext = {
			positionals: [],
			flags: { "search-paths": docs, "images-only": true },
			json: true,
			debug: false,
			cwd: root,
			stdout: (line) => stdout.push(line),
			stderr: () => undefined,
		};
		const code = await runDuplicates(ctx, async (dir) => ({
			dir,
			files: [],
			families: [],
			errors: [],
		}));
		expect(code).toBe(0);
		const parsed = JSON.parse(stdout[0]!) as { mode: string };
		expect(parsed.mode).toBe("images-only");
	});
});
