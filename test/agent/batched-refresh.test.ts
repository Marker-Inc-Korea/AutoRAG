import { execFileSync } from "node:child_process";
import {
	chmodSync,
	existsSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	rmSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AutoRAGAgent, type AutoRAGRefreshProgress, MinSyncVectorMethod } from "../../src/index.ts";
import { MinSyncStageSession } from "../../src/minsync/stage.ts";
import type { MinSyncDiagnosticCode } from "../../src/minsync/types.ts";
import { loadMirrorIndex } from "../../src/mirror/index.ts";
import { DEFAULT_MIRROR_BATCH_SIZE } from "../../src/mirror/sync.ts";
import { PlainTextParser } from "../../src/parser/index.ts";
import { fakeMinSyncStageSimulatorPath } from "../helpers/fake-minsync.ts";

let root: string;
let docs: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-batched-refresh-"));
	docs = join(root, "docs");
	mkdirSync(docs, { recursive: true });
});

afterEach(() => {
	vi.restoreAllMocks();
	rmSync(root, { recursive: true, force: true });
});

function makeAgent(options: {
	readonly binary: string;
	readonly workspacePath: string;
	readonly extra?: Record<string, unknown>;
}) {
	return new AutoRAGAgent({
		searchPaths: [docs],
		memoryPath: join(root, "memory.json"),
		workspacePath: root,
		lightfind: false,
		minSync: { binaryPath: options.binary, workspacePath: options.workspacePath, autoInstall: false },
		...options.extra,
	});
}

function writeSources(count: number): void {
	for (let index = 0; index < count; index += 1) {
		writeFileSync(join(docs, `f${String(index).padStart(2, "0")}.txt`), `content ${index}\n`);
	}
}

/**
 * A MinSync stand-in that stages through the shared simulator, answers queries by
 * walking the staged `files/`, and records every `sync` run (invocation number and
 * the staged paths it saw). `failAtSync` makes the n-th sync exit non-zero; `holdFirstSyncPath`
 * keeps the first sync running until that file exists, so a test decides when it may finish.
 */
function writeBatchedMinSync(
	binaryPath: string,
	logPath: string,
	counterPath: string,
	options: {
		readonly failAtSync?: number;
		readonly holdFirstSyncPath?: string;
		readonly holdSecondSyncPath?: string;
	} = {},
): void {
	const { failAtSync = 0, holdFirstSyncPath = "", holdSecondSyncPath = "" } = options;
	writeFileSync(
		binaryPath,
		`#!/usr/bin/env node
import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";

const require = createRequire(import.meta.url);
const args = process.argv.slice(2);
const config = join(process.cwd(), ".minsync", "config.toml");
const cursor = join(process.cwd(), ".minsync", "cursor.json");

const walk = (dir, rel) => {
  const out = [];
  if (!existsSync(dir)) return out;
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const nextRel = rel ? rel + "/" + entry.name : entry.name;
    const nextPath = join(dir, entry.name);
    if (entry.isDirectory()) out.push(...walk(nextPath, nextRel));
    else out.push("files/" + nextRel);
  }
  return out;
};

if (args[0] === "stage") {
  const eqArg = args.find((a) => a.startsWith("--state-dir="));
  const flagAt = args.indexOf("--state-dir");
  const stateDir = eqArg ? eqArg.slice("--state-dir=".length) : flagAt >= 0 ? args[flagAt + 1] : args[1];
  require(${JSON.stringify(fakeMinSyncStageSimulatorPath)}).runStage({ stateDir });
} else if (args[0] === "init") {
  mkdirSync(dirname(config), { recursive: true });
  writeFileSync(config, '[embedder]\\nid = "fixture"\\n');
  console.log(JSON.stringify({ initialized: true }));
} else if (args[0] === "check") {
  console.log(JSON.stringify({ vectorstore_ok: true, embedder_ok: true }));
} else if (args[0] === "sync") {
  let run = 0;
  try { run = Number(readFileSync(${JSON.stringify(counterPath)}, "utf8")); } catch {}
  run += 1;
  writeFileSync(${JSON.stringify(counterPath)}, String(run));
  const staged = walk(join(process.cwd(), "files"), "");
  appendFileSync(${JSON.stringify(logPath)}, JSON.stringify({ run, staged }) + "\\n");
  // Like MinSync: a transaction is open while a sync runs, and the cursor appears when it ends.
  mkdirSync(dirname(cursor), { recursive: true });
  writeFileSync(join(dirname(cursor), "txn.json"), JSON.stringify({ source_id: "files", status: "started" }));
  const holdPath = run === 1 ? ${JSON.stringify(holdFirstSyncPath)} : run === 2 ? ${JSON.stringify(holdSecondSyncPath)} : "";
  if (holdPath) {
    // Another process releases this sync, so the wait is on a file the test writes, not on a timer.
    const deadline = Date.now() + 20000;
    while (!existsSync(holdPath) && Date.now() < deadline) Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 25);
    writeFileSync(holdPath + ".result", existsSync(holdPath) ? "released" : "timeout");
  }
  if (${failAtSync} > 0 && run === ${failAtSync}) {
    console.error("synthetic batch failure");
    process.exit(1);
  }
  mkdirSync(dirname(cursor), { recursive: true });
  writeFileSync(cursor, JSON.stringify({ ready: true }));
  rmSync(join(dirname(cursor), "txn.json"), { force: true });
  console.log(JSON.stringify({ files_processed: staged.length }));
} else if (args[0] === "query") {
  const hits = walk(join(process.cwd(), "files"), "").map((path) => ({
    path,
    score: 0.9,
    text: readFileSync(join(process.cwd(), path), "utf8"),
  }));
  console.log(JSON.stringify({ results: hits }));
} else {
  console.error("unexpected fake minsync command: " + args.join(" "));
  process.exit(2);
}
`,
	);
	chmodSync(binaryPath, 0o755);
}

function syncRuns(logPath: string): { readonly run: number; readonly staged: readonly string[] }[] {
	if (!existsSync(logPath)) return [];
	const runs: { run: number; staged: string[] }[] = [];
	for (const line of readFileSync(logPath, "utf8").split("\n")) {
		if (line.length === 0) continue;
		const parsed: unknown = JSON.parse(line);
		if (
			typeof parsed === "object" &&
			parsed !== null &&
			"run" in parsed &&
			typeof parsed.run === "number" &&
			"staged" in parsed &&
			Array.isArray(parsed.staged)
		) {
			runs.push({
				run: parsed.run,
				staged: parsed.staged.filter((path): path is string => typeof path === "string"),
			});
		}
	}
	return runs;
}

function stagedFiles(workspacePath: string): string[] {
	const out: string[] = [];
	const walk = (dir: string, rel: string): void => {
		if (!existsSync(dir)) return;
		for (const entry of readdirSync(dir, { withFileTypes: true })) {
			const nextRel = rel ? `${rel}/${entry.name}` : entry.name;
			if (entry.isDirectory()) walk(join(dir, entry.name), nextRel);
			else out.push(`files/${nextRel}`);
		}
	};
	walk(join(workspacePath, "files"), "");
	return out.sort();
}

function queryHits(binary: string, workspacePath: string): number {
	const stdout = execFileSync(process.execPath, [binary, "query", "--format", "json", "-k", "1000", "anything"], {
		cwd: workspacePath,
		encoding: "utf8",
	});
	const parsed: unknown = JSON.parse(stdout);
	if (typeof parsed === "object" && parsed !== null && "results" in parsed && Array.isArray(parsed.results)) {
		return parsed.results.length;
	}
	return 0;
}

/**
 * Releases a held first sync once parsing reaches its last source. A refresh that parsed and synced one
 * batch at a time would never get there while the sync waits, so a release proves the two overlapped.
 */
function releaseWhenParsingEnds(holdPath: string, total: number): (progress: AutoRAGRefreshProgress) => void {
	return (progress) => {
		if (progress.phase === "parsed" && progress.processed === total - 1) writeFileSync(holdPath, "");
	};
}

describe("batched refresh", () => {
	it("reads fresh committed mirrors through one observer per refresh", async () => {
		const binary = join(root, "batched-minsync.mjs");
		writeBatchedMinSync(binary, join(root, "minsync.log"), join(root, "minsync.counter"));
		const agent = makeAgent({ binary, workspacePath: join(root, ".autorag", "minsync") });
		const inspect = vi.spyOn(MinSyncStageSession.prototype, "inspectPersisted");
		writeSources(1);
		await agent.refresh(false, { methods: ["parsed", "minsync"] });
		const first = inspect.mock.contexts[0];
		expect(inspect).toHaveBeenCalledTimes(2);
		expect(new Set(inspect.mock.contexts).size).toBe(1);
		inspect.mockClear();
		writeSources(2);
		await agent.refresh(false, { methods: ["parsed", "minsync"] });
		expect(inspect).toHaveBeenCalledTimes(3);
		expect(new Set(inspect.mock.contexts).size).toBe(1);
		expect(inspect.mock.contexts[0]).not.toBe(first);
		const reports = await Promise.all(inspect.mock.results.map((call) => call.value));
		expect(reports.map((report) => report.items.length)).toEqual([1, 2, 2]);
	});

	it("stops repeated check failures and resumes committed mirrors without premature deletions", async () => {
		const binary = join(root, "batched-minsync.mjs");
		writeBatchedMinSync(binary, join(root, "minsync.log"), join(root, "minsync.counter"));
		const workspacePath = join(root, ".autorag", "minsync");
		const agent = makeAgent({ binary, workspacePath, extra: { refresh: { maxDeleteRatio: 1 } } });
		const syncMirrors = agent.syncParsedMirrors.bind(agent);
		vi.spyOn(agent, "syncParsedMirrors").mockImplementation((force, options) =>
			syncMirrors(force, { ...options, batchSize: 2 }),
		);
		writeFileSync(join(docs, "removed.txt"), "removed source");
		writeFileSync(join(docs, "z-unreached.txt"), "previously indexed source");
		await agent.refresh(false, { methods: ["minsync"] });
		const previous = loadMirrorIndex(root, { minSyncBinaryPath: binary }).entries;
		rmSync(join(docs, "removed.txt"));
		const total = 12;
		writeSources(total);
		const parse = vi.spyOn(PlainTextParser.prototype, "parse");
		const message = "exit status 1: /tmp/index/config.toml: invalid compact_target_rows";
		const sync = vi.spyOn(agent, "syncMinSync").mockResolvedValue({
			ok: false,
			synced: 0,
			workspacePath,
			reason: "check-failed",
			diagnostic: { code: "sync-failed", message },
		});

		const stopped = await agent.refresh(false, { methods: ["minsync"] });

		expect(sync).toHaveBeenCalledTimes(3);
		expect(parse.mock.calls.length).toBeGreaterThan(0);
		expect(parse.mock.calls.length).toBeLessThan(total);
		expect(stopped.written).toBe(parse.mock.calls.length);
		expect(stopped.deleted).toBe(0);
		expect(stopped.minsync).toMatchObject({ ok: false, reason: "check-failed" });
		for (const diagnostics of [stopped.diagnostics, stopped.minsync?.diagnostics]) {
			const failures = diagnostics?.filter((d) => d.code === "minsync-sync-failed");
			expect(failures).toHaveLength(1);
			expect(failures?.[0]).toMatchObject({ source: "minsync", reason: "check-failed", severity: "error" });
			expect(failures?.[0]?.message).toContain("exit status 1: <path> invalid compact_target_rows");
			expect(failures?.[0]?.message).not.toContain("/tmp/index");
			expect(failures?.[0]?.message).toContain("next refresh resumes");
		}
		const committed = loadMirrorIndex(root, { minSyncBinaryPath: binary }).entries;
		for (const [path, entry] of Object.entries(previous)) expect(committed[path]).toEqual(entry);
		const parsedPaths = parse.mock.calls.map(([input]) => input.virtualPath);
		for (const path of parsedPaths) expect(committed[path]).toBeDefined();
		expect(stagedFiles(workspacePath).some((path) => path.endsWith("removed.txt.md"))).toBe(true);
		expect(stagedFiles(workspacePath).some((path) => path.endsWith("z-unreached.txt.md"))).toBe(true);

		sync.mockRestore();
		parse.mockClear();
		const resumed = await agent.refresh(false, { methods: ["minsync"] });
		expect(resumed.minsync?.ok).toBe(true);
		expect(resumed.written).toBe(total - parsedPaths.length);
		expect(parse).toHaveBeenCalledTimes(total - parsedPaths.length);
		expect(parse.mock.calls.every(([input]) => !parsedPaths.includes(input.virtualPath))).toBe(true);
		const finished = loadMirrorIndex(root, { minSyncBinaryPath: binary }).entries;
		for (const path of parsedPaths) expect(finished[path]).toEqual(committed[path]);
		expect(finished["/docs/z-unreached.txt"]).toEqual(previous["/docs/z-unreached.txt"]);
		expect(finished["/docs/removed.txt"]).toBeUndefined();
		expect(resumed.deleted).toBe(1);
		expect(stagedFiles(workspacePath)).toHaveLength(total + 1);
	});

	it.each<{
		reason?: string;
		code?: MinSyncDiagnosticCode;
	}>([
		{ reason: "init-failed", code: "sync-failed" },
		{ reason: "embedder-unavailable", code: "embedder-unavailable" },
		{ reason: "check-failed" },
		{ code: "sync-failed" },
		{},
		{ reason: "lock-held", code: "minsync-lock-held" },
	])("stops a repeated structured failure %j regardless of changing prose", async ({ reason, code }) => {
		writeSources(8);
		const binary = join(root, "batched-minsync.mjs");
		writeBatchedMinSync(binary, join(root, "minsync.log"), join(root, "minsync.counter"));
		const workspacePath = join(root, ".autorag", "minsync");
		const agent = makeAgent({ binary, workspacePath });
		const syncMirrors = agent.syncParsedMirrors.bind(agent);
		vi.spyOn(agent, "syncParsedMirrors").mockImplementation((force, options) =>
			syncMirrors(force, { ...options, batchSize: 1 }),
		);
		let attempts = 0;
		const sync = vi.spyOn(agent, "syncMinSync").mockImplementation(async () => ({
			ok: false,
			synced: 0,
			workspacePath,
			...(reason === undefined ? {} : { reason }),
			...(code === undefined ? {} : { diagnostic: { code, message: `failure ${++attempts} at /tmp/index` } }),
		}));
		const result = await agent.refresh(false, { methods: ["minsync"] });
		expect(sync).toHaveBeenCalledTimes(reason === "lock-held" ? 1 : 3);
		expect(result.written).toBeLessThan(8);
		expect(result.minsync?.ok).toBe(false);
		expect(result.minsync?.reason).toBe(reason);
		expect(result.minsync?.diagnostics).toHaveLength(1);
		const diagnostic = result.minsync?.diagnostics?.[0];
		expect(result.diagnostics.filter((d) => d.source === "minsync")).toEqual([diagnostic]);
		expect(diagnostic?.code).toBe(
			code === "embedder-unavailable" || code === "minsync-lock-held" ? code : "minsync-sync-failed",
		);
		if (code !== undefined) expect(diagnostic?.message).toContain(`failure ${attempts} at <path>`);
		expect(diagnostic?.message).not.toContain("/tmp/index");
		if (reason !== "lock-held") {
			expect(diagnostic?.reason).toBe(reason ?? code ?? "unknown failure");
			expect(diagnostic?.message).toContain("next refresh resumes");
		}
	});

	it.each(["reason", "code", "success"] as const)("resets the failure streak on a changed %s", async (change) => {
		writeSources(8);
		const binary = join(root, "batched-minsync.mjs");
		writeBatchedMinSync(binary, join(root, "minsync.log"), join(root, "minsync.counter"));
		const workspacePath = join(root, ".autorag", "minsync");
		const agent = makeAgent({ binary, workspacePath });
		const syncMirrors = agent.syncParsedMirrors.bind(agent);
		vi.spyOn(agent, "syncParsedMirrors").mockImplementation((force, options) =>
			syncMirrors(force, { ...options, batchSize: 1 }),
		);
		let attempts = 0;
		const sync = vi.spyOn(agent, "syncMinSync").mockImplementation(async () => {
			attempts += 1;
			if (attempts >= 6 || (attempts === 3 && change === "success")) return { ok: true, synced: 1, workspacePath };
			return {
				ok: false,
				synced: 0,
				workspacePath,
				reason: attempts === 3 && change === "reason" ? "init-failed" : "check-failed",
				diagnostic: {
					code: attempts === 3 && change === "code" ? "migration-required" : "sync-failed",
					message: "failed",
				},
			};
		});
		const result = await agent.refresh(false, { methods: ["minsync"] });
		expect(sync).toHaveBeenCalledTimes(8);
		expect(result.written).toBe(8);
		expect(result.minsync?.ok).toBe(true);
		expect(result.minsync?.diagnostics).toBeUndefined();
		expect(result.diagnostics.filter((d) => d.code === "minsync-sync-failed")).toEqual([]);
	});

	it.each(["single", "alternating", "alternating-recovered", "recovered", "partial"] as const)(
		"bounds per-file diagnostics for %s failures",
		async (scenario) => {
			const workspacePath = join(root, ".autorag", "minsync");
			const agent = makeAgent({ binary: "minsync", workspacePath });
			const batches = scenario === "single" ? 1 : 6;
			const virtualPaths = Array.from({ length: 100_000 }, (_, index) => `/docs/f${index}.txt`);
			let attempts = 0;
			const partialFailure = { path: "/docs/skipped.txt", stage: "embed", error: "cannot embed /tmp/skipped.txt" };
			const sync = vi.spyOn(agent, "syncMinSync").mockImplementation(async () => {
				attempts += 1;
				// Two failures, a success, two more failures, a success: both the cap and streak must reset.
				if (
					((scenario === "recovered" || scenario === "partial") && attempts % 3 === 0) ||
					(scenario === "alternating-recovered" && attempts === batches)
				) {
					return {
						ok: true,
						synced: 1,
						workspacePath,
						...(scenario === "partial" ? { filesFailed: [partialFailure] } : {}),
					};
				}
				return {
					ok: false,
					synced: 0,
					workspacePath,
					reason: scenario.startsWith("alternating") && attempts % 2 === 0 ? "init-failed" : "check-failed",
					diagnostic: { code: "sync-failed", message: "exit 1: /tmp/config.toml: invalid compact_target_rows" },
				};
			});
			vi.spyOn(agent, "syncParsedMirrors").mockImplementation(async (_force, options) => {
				for (let index = 1; index <= batches; index += 1) {
					const outcome = await options?.onBatch?.({ index, virtualPaths, final: index === batches });
					expect(outcome?.stop).not.toBe(true);
					// Let the immediate scripted sync settle before handing over another committed batch.
					await Promise.resolve();
				}
				return {
					scanned: virtualPaths.length,
					written: virtualPaths.length,
					deleted: 0,
					skipped: 0,
					indexPath: "",
					diagnostics: [],
				};
			});
			const result = await agent.refresh(false, { methods: ["minsync"] });
			expect(sync).toHaveBeenCalledTimes(batches);
			if (scenario === "recovered" || scenario === "partial" || scenario === "alternating-recovered") {
				expect(result.minsync?.ok).toBe(true);
				expect(result.minsync?.diagnostics).toBeUndefined();
				expect(result.diagnostics.filter((d) => d.code === "minsync-sync-failed")).toEqual([]);
				expect(result.diagnostics.filter((d) => d.code === "minsync-file-skipped")).toHaveLength(
					scenario === "partial" ? 1 : 0,
				);
			} else {
				expect(result.minsync?.ok).toBe(false);
				for (const diagnostics of [result.diagnostics, result.minsync?.diagnostics]) {
					const failures = diagnostics?.filter((d) => d.code === "minsync-sync-failed");
					expect(failures).toHaveLength(102);
					expect(failures?.filter((d) => d.source !== "minsync")).toHaveLength(100);
					expect(
						failures?.filter((d) => d.message.includes(`${batches * 100_000 - 100} additional per-file`)),
					).toHaveLength(1);
					expect(failures?.find((d) => d.severity === "error")?.message).toBe(
						"exit 1: <path> invalid compact_target_rows",
					);
				}
			}
		},
	);

	it("syncs the first batch while the rest is still being parsed", async () => {
		const total = DEFAULT_MIRROR_BATCH_SIZE + 5;
		writeSources(total);
		const binary = join(root, "batched-minsync.mjs");
		const logPath = join(root, "minsync.log");
		const counterPath = join(root, "minsync.counter");
		const hold = join(root, "hold");
		writeBatchedMinSync(binary, logPath, counterPath, { holdFirstSyncPath: hold });
		const workspacePath = join(root, ".autorag", "minsync");
		const method = new MinSyncVectorMethod({ root, binaryPath: binary, workspacePath, autoInstall: false });
		const agent = makeAgent({ binary, workspacePath });

		await agent.refresh(true, { methods: ["minsync"], onProgress: releaseWhenParsingEnds(hold, total) });

		// The first sync only finished because parsing carried on to the last source.
		expect(readFileSync(`${hold}.result`, "utf8")).toBe("released");
		// Two syncs, not one per batch: the first covered batch 1, the second everything committed meanwhile.
		const runs = syncRuns(logPath);
		expect(runs).toHaveLength(2);
		expect(runs[0]?.staged.length).toBeGreaterThanOrEqual(DEFAULT_MIRROR_BATCH_SIZE);
		expect(runs[1]?.staged).toHaveLength(total);
		expect(method.isReady()).toBe(true);
		expect(queryHits(binary, workspacePath)).toBe(total);
		const results = await method.retrieve("content", { topK: 5 });
		expect(results.length).toBeGreaterThan(0);
	});

	it("answers a query while the refresh's second sync runs, and still answers beside a later sync of the built index", async () => {
		const total = DEFAULT_MIRROR_BATCH_SIZE + 5;
		writeSources(total);
		const binary = join(root, "batched-minsync.mjs");
		const logPath = join(root, "minsync.log");
		const counterPath = join(root, "minsync.counter");
		const holdOne = join(root, "hold-one");
		const holdTwo = join(root, "hold-two");
		writeBatchedMinSync(binary, logPath, counterPath, { holdFirstSyncPath: holdOne, holdSecondSyncPath: holdTwo });
		const workspacePath = join(root, ".autorag", "minsync");
		const method = new MinSyncVectorMethod({ root, binaryPath: binary, workspacePath, autoInstall: false });
		const agent = makeAgent({ binary, workspacePath });

		const refresh = agent.refresh(true, { methods: ["minsync"], onProgress: releaseWhenParsingEnds(holdOne, total) });
		// The refresh's second sync starts on an index whose cursor the first one wrote, and waits for this test to release it.
		await vi.waitFor(() => expect(syncRuns(logPath)).toHaveLength(2), { timeout: 20_000 });
		expect(existsSync(join(workspacePath, ".minsync", "cursor.json"))).toBe(true);
		const during = await method.retrieve("content", { topK: 5 });
		expect(during.length).toBeGreaterThan(0);
		writeFileSync(holdTwo, "");
		await refresh;

		// Over: a later sync of the built index is an ordinary sync, and a query still reads beside it.
		writeFileSync(join(docs, "late.txt"), "late content\n");
		rmSync(holdTwo, { force: true });
		const later = agent.syncMinSync(false);
		await expect(method.retrieve("content", { topK: 5 })).resolves.not.toHaveLength(0);
		writeFileSync(holdTwo, "");
		await later;
	});

	it("continues past a failing MinSync sync and a later sync recovers its files", async () => {
		const total = DEFAULT_MIRROR_BATCH_SIZE * 2 + 10;
		writeSources(total);
		const binary = join(root, "batched-minsync.mjs");
		const logPath = join(root, "minsync.log");
		const counterPath = join(root, "minsync.counter");
		const hold = join(root, "hold");
		writeBatchedMinSync(binary, logPath, counterPath, { failAtSync: 1, holdFirstSyncPath: hold });
		const workspacePath = join(root, ".autorag", "minsync");
		const agent = makeAgent({ binary, workspacePath });

		const result = await agent.refresh(true, {
			methods: ["minsync"],
			onProgress: releaseWhenParsingEnds(hold, total),
		});

		// The failure did not stop the next sync, which indexed the failed sync's still-staged files.
		const runs = syncRuns(logPath);
		expect(runs).toHaveLength(2);
		expect(runs[1]?.staged).toHaveLength(total);
		expect(result.minsync?.ok).toBe(true);
		expect(result.diagnostics.filter((diagnostic) => diagnostic.code === "minsync-sync-failed")).toEqual([]);
	});

	it("reports the files covered by a failed final sync", async () => {
		const total = DEFAULT_MIRROR_BATCH_SIZE * 2 + 10;
		writeSources(total);
		const binary = join(root, "batched-minsync.mjs");
		const logPath = join(root, "minsync.log");
		const counterPath = join(root, "minsync.counter");
		const hold = join(root, "hold");
		writeBatchedMinSync(binary, logPath, counterPath, { failAtSync: 2, holdFirstSyncPath: hold });
		const workspacePath = join(root, ".autorag", "minsync");
		const agent = makeAgent({ binary, workspacePath });

		const result = await agent.refresh(true, {
			methods: ["minsync"],
			onProgress: releaseWhenParsingEnds(hold, total),
		});

		// The first sync covered batch 1 and succeeded; the failed second one covered every later batch.
		expect(result.minsync?.ok).toBe(false);
		const sources = result.diagnostics
			.filter((diagnostic) => diagnostic.code === "minsync-sync-failed" && diagnostic.source !== "minsync")
			.map((diagnostic) => diagnostic.source);
		expect(sources).toContain("/docs/f25.txt");
		expect(sources).toContain("/docs/f59.txt");
		expect(sources).not.toContain("/docs/f24.txt");
		expect(sources).toHaveLength(total - DEFAULT_MIRROR_BATCH_SIZE);
	});

	it("keeps not-yet-reached documents mid-refresh and deletes removed sources at the end", async () => {
		const total = DEFAULT_MIRROR_BATCH_SIZE + 5;
		writeSources(total);
		const binary = join(root, "batched-minsync.mjs");
		const logPath = join(root, "minsync.log");
		const counterPath = join(root, "minsync.counter");
		writeBatchedMinSync(binary, logPath, counterPath);
		const workspacePath = join(root, ".autorag", "minsync");
		const agent = makeAgent({ binary, workspacePath });

		await agent.refresh(true, { methods: ["minsync"] });
		// Remove a source from the first batch's range before the incremental refresh.
		rmSync(join(docs, "f00.txt"));

		let boundary:
			| {
					readonly staged: readonly string[];
					readonly mirrorHasRemoved: boolean;
					readonly mirrorHasUnreached: boolean;
			  }
			| undefined;
		const result = await agent.refresh(false, {
			methods: ["minsync"],
			onProgress: (progress: AutoRAGRefreshProgress) => {
				if (boundary !== undefined) return;
				if (progress.phase !== "parsed" || progress.processed !== DEFAULT_MIRROR_BATCH_SIZE) return;
				const index = loadMirrorIndex(root, { minSyncBinaryPath: binary });
				boundary = {
					staged: stagedFiles(workspacePath),
					mirrorHasRemoved: Object.hasOwn(index.entries, "/docs/f00.txt"),
					mirrorHasUnreached: Object.hasOwn(index.entries, "/docs/f29.txt"),
				};
			},
		});

		// The removed source is only deleted with the final batch; not-yet-reached
		// documents keep their staged copy and their mirror entry.
		expect(boundary?.staged.some((path) => path.endsWith("f00.txt.md"))).toBe(true);
		expect(boundary?.staged.some((path) => path.endsWith("f29.txt.md"))).toBe(true);
		expect(boundary?.mirrorHasRemoved).toBe(true);
		expect(boundary?.mirrorHasUnreached).toBe(true);

		// By the end the removed source is gone from both the mirror and staging.
		expect(result.deleted).toBe(1);
		expect(loadMirrorIndex(root, { minSyncBinaryPath: binary }).entries["/docs/f00.txt"]).toBeUndefined();
		expect(stagedFiles(workspacePath).some((path) => path.endsWith("f00.txt.md"))).toBe(false);
	});

	it("starts no sync for batches whose mirrors did not change, and always syncs after the final one", async () => {
		const total = DEFAULT_MIRROR_BATCH_SIZE * 2 + 10;
		writeSources(total);
		const binary = join(root, "batched-minsync.mjs");
		const logPath = join(root, "minsync.log");
		const counterPath = join(root, "minsync.counter");
		const hold = join(root, "hold");
		writeBatchedMinSync(binary, logPath, counterPath, { holdFirstSyncPath: hold });
		const workspacePath = join(root, ".autorag", "minsync");
		const agent = makeAgent({ binary, workspacePath });
		await agent.refresh(true, { methods: ["minsync"], onProgress: releaseWhenParsingEnds(hold, total) });
		expect(syncRuns(logPath)).toHaveLength(2);

		// Nothing changed: only the final batch syncs.
		await agent.refresh(false, { methods: ["minsync"] });
		expect(syncRuns(logPath)).toHaveLength(3);

		// A change in the middle batch syncs it, and the final batch syncs once more.
		writeFileSync(join(docs, "f30.txt"), "changed content\n");
		await agent.refresh(false, { methods: ["minsync"] });
		expect(syncRuns(logPath)).toHaveLength(5);
	});

	it("still suppresses a mass delete in the batched refresh", async () => {
		for (let index = 0; index < 150; index += 1) writeFileSync(join(docs, `n${index}.txt`), `Note ${index}\n`);
		const binary = join(root, "batched-minsync.mjs");
		const logPath = join(root, "minsync.log");
		const counterPath = join(root, "minsync.counter");
		writeBatchedMinSync(binary, logPath, counterPath);
		const workspacePath = join(root, ".autorag", "minsync");
		const agent = makeAgent({
			binary,
			workspacePath,
			extra: { refresh: { maxDeleteRatio: 0.1 } },
		});

		await agent.refresh(false, { methods: ["minsync"] });
		for (let index = 0; index < 120; index += 1) rmSync(join(docs, `n${index}.txt`));

		const suppressed = await agent.refresh(false, { methods: ["minsync"] });
		expect(suppressed.deleted).toBe(0);
		expect(suppressed.diagnostics.some((diagnostic) => diagnostic.code === "mass-delete-suppressed")).toBe(true);

		const forced = await agent.refresh(true, { methods: ["minsync"] });
		expect(forced.deleted).toBe(120);
	});
});
