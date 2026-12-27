import {
	chmodSync,
	copyFileSync,
	existsSync,
	lstatSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	realpathSync,
	rmSync,
	statSync,
	symlinkSync,
	utimesSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, dirname, join } from "node:path";
import { parse } from "smol-toml";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { resolveMinSyncBinary } from "../../src/minsync/binary.ts";
import { DEFAULT_MINSYNC_EMBEDDER_ID, DEFAULT_MINSYNC_SPARSE_ID } from "../../src/minsync/embedder-config.ts";
import * as minSyncHardware from "../../src/minsync/hardware.ts";
import {
	ensureLocalEmbedder,
	ensureMinSyncBinary,
	MINSYNC_VERSION,
	MinSyncClient,
	MinSyncHybridMethod,
	MinSyncQueryError,
	MinSyncReleaseError,
	MinSyncRequiredError,
	MinSyncVectorMethod,
	minSyncConfigPath,
	rewriteEmbedderConfig,
} from "../../src/minsync/index.ts";
import type { MinSyncEmbedderConfig } from "../../src/minsync/types.ts";
import { MINSYNC_MIN_VERSION } from "../../src/minsync/version.ts";
import { runWorkspaceQuery, runWorkspaceSync } from "../../src/minsync/workspace-lock.ts";
import type { ParsedMirrorEntry } from "../../src/mirror/index-store.ts";
import { writePagesSidecar } from "../../src/mirror/pages-sidecar.ts";
import { parsedOutputPath } from "../../src/mirror/paths.ts";
import type { ParsedPages } from "../../src/parser/pages.ts";
import { RetrievalEngine } from "../../src/retrieval/engine.ts";
import { ParallelRetriever } from "../../src/retrieval/merger.ts";
import { RecordCut } from "../../src/retrieval/record-cut.ts";
import type { RetrievalFallbackEvent, RetrievalSourceMissingEvent } from "../../src/retrieval/types.ts";
import { fakeMinSyncStageSimulatorPath } from "../helpers/fake-minsync.ts";
import { seedMinSyncStage } from "../helpers/seed-minsync-stage.ts";

let root: string;
let source: string;
let parsedOutput: string;
let minsyncBinary: string;
let minsyncWorkspace: string;
let logPath: string;

beforeEach(async () => {
	root = mkdtempSync(join(tmpdir(), "autorag-minsync-test-"));
	source = join(root, "docs");
	const parsedRoot = join(root, ".autorag", "parsed", "files", "docs");
	parsedOutput = join(parsedRoot, "policy.txt.md");
	minsyncWorkspace = join(root, ".autorag", "minsync");
	logPath = join(root, "minsync-calls.jsonl");
	minsyncBinary = join(root, "fake-minsync.mjs");
	mkdirSync(source, { recursive: true });
	mkdirSync(parsedRoot, { recursive: true });
	mkdirSync(minsyncWorkspace, { recursive: true });
	writeFileSync(join(source, "policy.txt"), "raw policy source\n");
	writeFileSync(parsedOutput, "Parsed renewal policy with cancellation terms.\n");
	await seedMinSyncStage(root, {
		version: 1,
		entries: {
			"/docs/policy.txt": {
				virtualPath: "/docs/policy.txt",
				sourcePath: join(source, "policy.txt"),
				outputPath: parsedOutput,
				parserName: "plain-text",
				sourceMtimeNs: 1,
				sourceSizeBytes: 18,
				updatedAt: "2026-01-01T00:00:00.000Z",
			},
		},
	});
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

/** What each fake-minsync invocation saw of OPENAI_API_KEY, kept apart from the call log other tests compare exactly. */
function loggedEnv(): { command: string; openaiKey: string | null }[] {
	const path = `${logPath}.env`;
	return existsSync(path)
		? readFileSync(path, "utf8")
				.trim()
				.split("\n")
				.filter((line) => line.length > 0)
				.map((line) => JSON.parse(line) as { command: string; openaiKey: string | null })
		: [];
}

/**
 * `syncHoldPath`: while a file exists there, the fake `sync` does not finish. The wait lives in the child process,
 * where no fake clock reaches; removing the file (or the whole temp root, if a test fails) frees it.
 */
function writeFakeMinSync(queryJson: string, strictQuery = false, syncDelayMs = 0, syncHoldPath?: string): void {
	writeFileSync(
		minsyncBinary,
		`#!/usr/bin/env node
import { appendFileSync, existsSync, mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { createRequire } from "node:module";

const args = process.argv.slice(2);
const config = join(process.cwd(), ".minsync", "config.toml");
const cursor = join(process.cwd(), ".minsync", "cursor.json");
appendFileSync(${JSON.stringify(logPath)}, JSON.stringify({ args, cwd: process.cwd() }) + "\\n");
appendFileSync(${JSON.stringify(`${logPath}.env`)}, JSON.stringify({ command: args[0], openaiKey: process.env.OPENAI_API_KEY ?? null }) + "\\n");

if (args[0] === "stage") { createRequire(import.meta.url)(${JSON.stringify(fakeMinSyncStageSimulatorPath)}).runStage({stateDir: args[args.indexOf("--state-dir") + 1]}); } else {
if (args[0] === "init") {
  mkdirSync(dirname(config), { recursive: true });
  const embedderAt = args.indexOf("--embedder");
  const embedderId = embedderAt === -1 ? "openai" : args[embedderAt + 1];
  writeFileSync(config, "[embedder]\\nid = \\"" + embedderId + "\\"\\n" + (embedderId === "none" ? "\\n[vectorstore.options]\\ndimension = 1\\n" : ""));
  console.log(JSON.stringify({ initialized: true }));
  process.exit(0);
}

if (args[0] === "check") {
  console.log(JSON.stringify({ vectorstore_ok: true, embedder_ok: true }));
  process.exit(0);
}

if (args[0] === "sync") {
  ${syncDelayMs > 0 ? `await new Promise((resolve) => setTimeout(resolve, ${syncDelayMs}));` : ""}
  ${syncHoldPath === undefined ? "" : `while (existsSync(${JSON.stringify(syncHoldPath)})) await new Promise((resolve) => setTimeout(resolve, 10));`}
  mkdirSync(dirname(cursor), { recursive: true });
  writeFileSync(cursor, JSON.stringify({ ready: true }));
  console.log(JSON.stringify({ files_processed: 1, files_processed_paths: ["files/docs/policy.txt.md"] }));
  process.exit(0);
}

if (args[0] === "query") {
  ${strictQuery ? 'const supported = args.length === 8 && args[1] === "--format" && args[2] === "json" && args[3] === "--mode" && args[4] === "sparse" && args[5] === "-k" && !args[6].startsWith("--");\n  if (!supported) { console.error("unsupported query arguments: " + args.join(" ")); process.exit(2); }' : ""}
  console.log(${JSON.stringify(queryJson)});
  process.exit(0);
}

console.error("unexpected fake minsync command: " + args.join(" "));
process.exit(2);
}
`,
	);
	chmodSync(minsyncBinary, 0o755);
}

function loggedCalls(): readonly string[] {
	return readFileSync(logPath, "utf8")
		.trim()
		.split("\n")
		.filter((line) => line.length > 0);
}

function minSyncCwd(): string {
	return realpathSync(minsyncWorkspace);
}

function requireValue<T>(value: T | undefined, label: string): T {
	if (value === undefined) throw new Error(`missing ${label}`);
	return value;
}

describe("MinSyncClient", () => {
	it("uses the official query command with its selected mode", async () => {
		// Given
		writeFakeMinSync(JSON.stringify({ results: [{ path: parsedOutput, score: 0.9, text: "semantic hit" }] }), true);
		const client = new MinSyncClient({ binaryPath: minsyncBinary, workspacePath: minsyncWorkspace });

		// When
		const results = await client.query("renewal cancellation", 2, "sparse");

		// Then
		expect(results).toEqual([{ path: parsedOutput, score: 0.9, text: "semantic hit" }]);
		expect(JSON.parse(loggedCalls()[0] ?? "{}").args).toEqual([
			"query",
			"--format",
			"json",
			"--mode",
			"sparse",
			"-k",
			"2",
			"renewal cancellation",
		]);
	});

	it("does not rewrite the managed config during a query", async () => {
		const config = join(minsyncWorkspace, ".minsync", "config.toml");
		mkdirSync(join(minsyncWorkspace, ".minsync"), { recursive: true });
		const original = '[embedder]\nid = "indexed"\n';
		writeFileSync(config, original);
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const client = new MinSyncClient({
			binaryPath: minsyncBinary,
			workspacePath: minsyncWorkspace,
			embedder: { id: "query-only", dimension: 1024 },
		});

		await client.query("renewal cancellation", 2);

		expect(readFileSync(config, "utf8")).toBe(original);
	});

	it.each([
		{ timeoutMs: 360_000, expected: 360_000 },
		{ timeoutMs: 2_147_483_648, expected: 2_147_483_647 },
	])("applies a bounded subprocess timeout for sparse timeout $timeoutMs", async ({ timeoutMs, expected }) => {
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const client = new MinSyncClient({
			binaryPath: minsyncBinary,
			workspacePath: minsyncWorkspace,
			sparse: { id: DEFAULT_MINSYNC_SPARSE_ID, timeoutMs },
		});
		const timer = vi.spyOn(globalThis, "setTimeout");
		try {
			await client.query("renewal cancellation", 2, "sparse");
			expect(timer).toHaveBeenCalledWith(expect.any(Function), expected);
		} finally {
			timer.mockRestore();
		}
	});

	it("surfaces the native query failure instead of returning empty hits", async () => {
		// Given
		writeFileSync(
			minsyncBinary,
			`#!/usr/bin/env node
if (process.argv[2] === "query") {
  console.error("embedding failed: local endpoint unavailable");
  process.exit(5);
}
process.exit(2);
`,
		);
		chmodSync(minsyncBinary, 0o755);
		const client = new MinSyncClient({ binaryPath: minsyncBinary, workspacePath: minsyncWorkspace });

		// When
		const query = client.query("renewal cancellation", 2);

		// Then
		await expect(query).rejects.toBeInstanceOf(MinSyncQueryError);
		await expect(query).rejects.toMatchObject({
			code: 5,
			stderr: "embedding failed: local endpoint unavailable\n",
		});
	});

	it("stops an aborted query process before the next sync starts", async () => {
		const startedMarker = join(root, "query-started");
		writeFileSync(
			minsyncBinary,
			`#!/usr/bin/env node
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
const state = join(process.cwd(), ".minsync");
if (process.argv[2] === "stage") {
  createRequire(import.meta.url)(${JSON.stringify(fakeMinSyncStageSimulatorPath)}).runStage({ stateDir: process.argv[process.argv.indexOf("--state-dir") + 1] });
} else if (process.argv[2] === "query") {
  if (process.argv.at(-1) === "blocked query") {
    writeFileSync(${JSON.stringify(startedMarker)}, String(process.pid));
    setInterval(() => {}, 1 << 30);
  } else {
    console.log(JSON.stringify({ results: [] }));
  }
} else if (process.argv[2] === "init") {
  mkdirSync(state, { recursive: true });
  writeFileSync(join(state, "config.toml"), '[embedder]\\nid = "none"\\n');
  console.log(JSON.stringify({ initialized: true }));
} else if (process.argv[2] === "check") {
  console.log(JSON.stringify({ vectorstore_ok: true, embedder_ok: true }));
} else if (process.argv[2] === "sync") {
  try {
    process.kill(Number(readFileSync(${JSON.stringify(startedMarker)}, "utf8")), 0);
    process.exit(2);
  } catch (error) {
    if (error.code !== "ESRCH") throw error;
  }
  writeFileSync(join(state, "cursor.json"), "{}");
  console.log(JSON.stringify({ files_processed: 1 }));
} else {
  process.exit(2);
}
`,
		);
		chmodSync(minsyncBinary, 0o755);
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
			embedder: { id: "none" },
			sparse: { id: "none" },
		});
		const controller = new AbortController();
		controller.signal.addEventListener("abort", (event) => event.stopImmediatePropagation());

		const query = method.retrieve("blocked query", { topK: 2, signal: controller.signal });
		const cancelled = expect(query).rejects.toMatchObject({ name: "AbortError" });
		try {
			await vi.waitFor(() => expect(existsSync(startedMarker)).toBe(true), { timeout: 15_000 });
			const refresh = method.sync();
			controller.abort();
			await cancelled;
			await expect(refresh).resolves.toMatchObject({ ok: true });
			await expect(method.retrieve("follow-up query", { topK: 1 })).resolves.toEqual([]);
		} finally {
			controller.abort();
			await cancelled;
		}
	});
});

describe("local embedder preflight", () => {
	it("starts Ollama when its direct OpenAI-compatible endpoint is unavailable", async () => {
		// Given
		let ready = false;
		let starts = 0;

		// When
		await ensureLocalEmbedder({
			baseUrl: "http://127.0.0.1:11434/v1",
			probe: async () => ready,
			start: async () => {
				starts += 1;
				ready = true;
			},
			timeoutMs: 1_000,
		});

		// Then
		expect(starts).toBe(1);
	});

	it("leaves TEI endpoints caller-managed", async () => {
		// Given
		let starts = 0;

		// When
		await ensureLocalEmbedder({
			baseUrl: "http://127.0.0.1:18080",
			start: async () => {
				starts += 1;
			},
		});

		// Then
		expect(starts).toBe(0);
	});
});

describe("MinSyncVectorMethod", () => {
	it("syncs parsed mirror files through minsync sync when a mirror index exists", async () => {
		// Given
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
		});

		// When
		const result = await method.sync();

		// Then
		expect(result).toMatchObject({ synced: 1 });
		const initCall = loggedCalls()
			.map((line) => JSON.parse(line) as { args: string[]; cwd: string })
			.find((call) => call.args[0] === "init");
		expect(initCall?.cwd).toBe(minSyncCwd());
		expect(initCall?.args.slice(0, 3)).toEqual(["init", "--format", "json"]);
		expect(loggedCalls()).toContainEqual(JSON.stringify({ args: ["check", "--format", "json"], cwd: minSyncCwd() }));
		expect(loggedCalls()).toContainEqual(
			JSON.stringify({ args: ["sync", "--full", "--format", "json", "--progress", "jsonl"], cwd: minSyncCwd() }),
		);
	});

	it("updates only the changed parsed mirror file", async () => {
		// Given
		const guideOutput = join(root, ".autorag", "parsed", "files", "docs", "guide.txt.md");
		writeFileSync(join(source, "guide.txt"), "raw guide source\n");
		writeFileSync(guideOutput, "Parsed guide that does not change.\n");
		await seedMinSyncStage(root, {
			version: 1,
			entries: {
				"/docs/guide.txt": {
					virtualPath: "/docs/guide.txt",
					sourcePath: join(source, "guide.txt"),
					outputPath: guideOutput,
					parserName: "plain-text",
					sourceMtimeNs: 1,
					sourceSizeBytes: 17,
					updatedAt: "2026-01-01T00:00:00.000Z",
				},
				"/docs/policy.txt": {
					virtualPath: "/docs/policy.txt",
					sourcePath: join(source, "policy.txt"),
					outputPath: parsedOutput,
					parserName: "plain-text",
					sourceMtimeNs: 1,
					sourceSizeBytes: 18,
					updatedAt: "2026-01-01T00:00:00.000Z",
				},
			},
		});
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
		});
		await method.sync();
		const stagedGuide = join(minsyncWorkspace, "files", "docs", "guide.txt.md");
		const stagedPolicy = join(minsyncWorkspace, "files", "docs", "policy.txt.md");
		const preservedTime = new Date("2020-01-01T00:00:00.000Z");
		utimesSync(stagedGuide, preservedTime, preservedTime);

		// When
		writeFileSync(parsedOutput, "Parsed renewal policy with updated cancellation terms.\n");
		await seedMinSyncStage(root, {
			version: 1,
			entries: {
				"/docs/guide.txt": {
					virtualPath: "/docs/guide.txt",
					sourcePath: join(source, "guide.txt"),
					outputPath: guideOutput,
					parserName: "plain-text",
					sourceMtimeNs: 1,
					sourceSizeBytes: 17,
					updatedAt: "2026-01-01T00:00:00.000Z",
				},
				"/docs/policy.txt": {
					virtualPath: "/docs/policy.txt",
					sourcePath: join(source, "policy.txt"),
					outputPath: parsedOutput,
					parserName: "plain-text",
					sourceMtimeNs: 2,
					sourceSizeBytes: 18,
					updatedAt: "2026-01-02T00:00:00.000Z",
				},
			},
		});
		await method.sync();

		// Then
		expect(readFileSync(stagedPolicy, "utf8")).toContain("updated cancellation terms");
		expect(readFileSync(stagedGuide, "utf8")).toBe("Parsed guide that does not change.\n");
		expect(statSync(stagedGuide).mtimeMs).toBe(preservedTime.getTime());
	});

	it("adds and removes only corresponding staged mirror files", async () => {
		// Given
		const archiveOutput = join(root, ".autorag", "parsed", "files", "docs", "archive.txt.md");
		writeFileSync(join(source, "archive.txt"), "raw archive source\n");
		writeFileSync(archiveOutput, "Parsed archive to remove.\n");
		await seedMinSyncStage(root, {
			version: 1,
			entries: {
				"/docs/archive.txt": {
					virtualPath: "/docs/archive.txt",
					sourcePath: join(source, "archive.txt"),
					outputPath: archiveOutput,
					parserName: "plain-text",
					sourceMtimeNs: 1,
					sourceSizeBytes: 19,
					updatedAt: "2026-01-01T00:00:00.000Z",
				},
				"/docs/policy.txt": {
					virtualPath: "/docs/policy.txt",
					sourcePath: join(source, "policy.txt"),
					outputPath: parsedOutput,
					parserName: "plain-text",
					sourceMtimeNs: 1,
					sourceSizeBytes: 18,
					updatedAt: "2026-01-01T00:00:00.000Z",
				},
			},
		});
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
		});
		await method.sync();
		const stagedArchive = join(minsyncWorkspace, "files", "docs", "archive.txt.md");
		const stagedPolicy = join(minsyncWorkspace, "files", "docs", "policy.txt.md");
		const preservedTime = new Date("2020-01-01T00:00:00.000Z");
		utimesSync(stagedPolicy, preservedTime, preservedTime);
		const noticeOutput = join(root, ".autorag", "parsed", "files", "docs", "notice.txt.md");
		writeFileSync(join(source, "notice.txt"), "raw notice source\n");
		writeFileSync(noticeOutput, "Parsed new notice.\n");
		await seedMinSyncStage(root, {
			version: 1,
			entries: {
				"/docs/notice.txt": {
					virtualPath: "/docs/notice.txt",
					sourcePath: join(source, "notice.txt"),
					outputPath: noticeOutput,
					parserName: "plain-text",
					sourceMtimeNs: 2,
					sourceSizeBytes: 18,
					updatedAt: "2026-01-02T00:00:00.000Z",
				},
				"/docs/policy.txt": {
					virtualPath: "/docs/policy.txt",
					sourcePath: join(source, "policy.txt"),
					outputPath: parsedOutput,
					parserName: "plain-text",
					sourceMtimeNs: 1,
					sourceSizeBytes: 18,
					updatedAt: "2026-01-01T00:00:00.000Z",
				},
			},
		});

		// When
		await method.sync();

		// Then
		expect(existsSync(stagedArchive)).toBe(false);
		expect(readFileSync(join(minsyncWorkspace, "files", "docs", "notice.txt.md"), "utf8")).toBe(
			"Parsed new notice.\n",
		);
		expect(statSync(stagedPolicy).mtimeMs).toBe(preservedTime.getTime());
	});

	it("stages parsed mirror entries whose file names contain '#' or '?'", async () => {
		// Given: real documents whose names carry URL-looking characters.
		// `#` is legal on every host; `?` is reserved on Windows, so that half of
		// the case only exists where such a file can be created.
		const questionMarkHost = process.platform !== "win32";
		const receiptOutput = join(root, ".autorag", "parsed", "files", "docs", "receipt #2832-1476.txt.md");
		const queryOutput = join(root, ".autorag", "parsed", "files", "docs", "what ? query.txt.md");
		writeFileSync(join(source, "receipt #2832-1476.txt"), "raw receipt source\n");
		writeFileSync(receiptOutput, "Parsed receipt #2832-1476 for the July payout.\n");
		if (questionMarkHost) {
			writeFileSync(join(source, "what ? query.txt"), "raw query-marked source\n");
			writeFileSync(queryOutput, "Parsed query-marked note about payouts.\n");
		}
		await seedMinSyncStage(root, {
			version: 1,
			entries: {
				"/docs/policy.txt": {
					virtualPath: "/docs/policy.txt",
					sourcePath: join(source, "policy.txt"),
					outputPath: parsedOutput,
					parserName: "plain-text",
					sourceMtimeNs: 1,
					sourceSizeBytes: 18,
					updatedAt: "2026-01-01T00:00:00.000Z",
				},
				"/docs/receipt #2832-1476.txt": {
					virtualPath: "/docs/receipt #2832-1476.txt",
					sourcePath: join(source, "receipt #2832-1476.txt"),
					outputPath: receiptOutput,
					parserName: "plain-text",
					sourceMtimeNs: 1,
					sourceSizeBytes: 18,
					updatedAt: "2026-01-01T00:00:00.000Z",
				},
				...(questionMarkHost
					? {
							"/docs/what ? query.txt": {
								virtualPath: "/docs/what ? query.txt",
								sourcePath: join(source, "what ? query.txt"),
								outputPath: queryOutput,
								parserName: "plain-text",
								sourceMtimeNs: 1,
								sourceSizeBytes: 25,
								updatedAt: "2026-01-01T00:00:00.000Z",
							},
						}
					: {}),
			},
		});
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
		});

		// When
		await method.sync();

		// Then: every parsed document reaches the MinSync staging mirror.
		expect(readFileSync(join(minsyncWorkspace, "files", "docs", "receipt #2832-1476.txt.md"), "utf8")).toBe(
			"Parsed receipt #2832-1476 for the July payout.\n",
		);
		if (questionMarkHost) {
			expect(readFileSync(join(minsyncWorkspace, "files", "docs", "what ? query.txt.md"), "utf8")).toBe(
				"Parsed query-marked note about payouts.\n",
			);
		}
	});

	it("reports staging exclusions through refresh diagnostics instead of dropping them silently", async () => {
		// Given: a file name that cannot become a canonical source id (a POSIX
		// backslash) — parseable, but not representable as a virtual id.
		// Windows reserves the backslash as a path separator, so such a file
		// name cannot exist there; the exclusion is POSIX-only by nature.
		if (process.platform === "win32") return;
		const trickyName = "policy\\note.txt";
		writeFileSync(join(source, trickyName), "raw policy source\n");
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const agent = new AutoRAGAgent({
			searchPaths: [source],
			memoryPath: join(root, "memory.json"),
			workspacePath: root,
			lightfind: false,
			minSync: { binaryPath: minsyncBinary, workspacePath: minsyncWorkspace },
		});

		// When
		const result = await agent.refresh(false, { methods: ["minsync"] });

		// Then: the excluded document is named in the refresh diagnostics.
		const excluded = result.diagnostics.filter((diagnostic) => diagnostic.code === "minsync-staging-excluded");
		expect(excluded.map((diagnostic) => diagnostic.source)).toEqual(["/docs/policy\\note.txt"]);
	});

	it("ignores traversal entries in a corrupt staging state", async () => {
		// Given
		const outsidePath = join(root, "outside.md");
		writeFileSync(outsidePath, "must survive\n");
		mkdirSync(minsyncWorkspace, { recursive: true });
		writeFileSync(
			join(root, ".autorag", ".minsync-autorag-staging.json"),
			`${JSON.stringify({
				version: 1,
				entries: {
					"/../../../outside": {
						outputPath: parsedOutput,
						updatedAt: "2026-01-01T00:00:00.000Z",
					},
				},
			})}\n`,
		);
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
		});

		// When
		await method.sync();

		// Then
		expect(readFileSync(outsidePath, "utf8")).toBe("must survive\n");
	});

	it("removes staged files missing from the persisted staging state", async () => {
		// Given
		const stagedPolicy = join(minsyncWorkspace, "files", "docs", "policy.txt.md");
		const orphanPath = join(minsyncWorkspace, "files", "docs", "orphan.txt.md");
		mkdirSync(join(minsyncWorkspace, "files", "docs"), { recursive: true });
		writeFileSync(stagedPolicy, "Parsed renewal policy with cancellation and refund terms.\n");
		writeFileSync(orphanPath, "orphan from interrupted staging\n");
		writeFileSync(
			join(root, ".autorag", ".minsync-autorag-staging.json"),
			`${JSON.stringify({
				version: 1,
				entries: {
					"/docs/policy.txt": {
						outputPath: parsedOutput,
						updatedAt: "2026-01-01T00:00:00.000Z",
					},
				},
			})}\n`,
		);
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
		});

		// When
		await method.sync();

		// Then
		expect(existsSync(orphanPath)).toBe(false);
		expect(readFileSync(stagedPolicy, "utf8")).toBe(readFileSync(parsedOutput, "utf8"));
	});

	it("rebuilds a symlinked staging root without touching its target", async () => {
		// Given
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
		});
		await method.sync();
		const filesRoot = join(minsyncWorkspace, "files");
		const outsideDirectory = join(root, "outside-staging-target");
		const outsideFile = join(outsideDirectory, "must-survive.txt");
		rmSync(filesRoot, { recursive: true, force: true });
		mkdirSync(outsideDirectory, { recursive: true });
		writeFileSync(outsideFile, "must survive\n");
		symlinkSync(outsideDirectory, filesRoot, "dir");

		// When
		await method.sync();

		// Then
		expect(readFileSync(outsideFile, "utf8")).toBe("must survive\n");
		expect(lstatSync(filesRoot).isSymbolicLink()).toBe(false);
		expect(lstatSync(filesRoot).isDirectory()).toBe(true);
		expect(readFileSync(join(filesRoot, "docs", "policy.txt.md"), "utf8")).toContain("cancellation terms");
	});

	it("replaces a staged file symlink without reading or overwriting its target", async () => {
		// Given
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
		});
		await method.sync();
		const stagedPolicy = join(minsyncWorkspace, "files", "docs", "policy.txt.md");
		const outsideFile = join(root, "outside-policy.md");
		rmSync(stagedPolicy, { force: true });
		writeFileSync(outsideFile, "must survive\n");
		symlinkSync(outsideFile, stagedPolicy);

		// When
		await method.sync();

		// Then
		expect(readFileSync(outsideFile, "utf8")).toBe("must survive\n");
		expect(lstatSync(stagedPolicy).isSymbolicLink()).toBe(false);
		expect(lstatSync(stagedPolicy).isFile()).toBe(true);
		expect(readFileSync(stagedPolicy, "utf8")).toContain("cancellation terms");
	});

	describe("page of a chunk (#2111)", () => {
		const PAGED = [
			"# Report",
			"",
			"alpha page one",
			"",
			"bravo page two",
			"bravo more",
			"",
			"charlie page three",
			"",
		].join("\n");

		async function retrieveWith(
			sidecar: unknown,
			chunks: string[],
			markdown = PAGED,
		): Promise<Record<string, unknown>[]> {
			writeFileSync(parsedOutput, markdown);
			if (sidecar !== undefined) {
				writePagesSidecar(parsedOutputPath(root, "/docs/policy.txt"), markdown, sidecar as ParsedPages);
			}
			await seedMinSyncStage(root, {
				version: 1,
				entries: {
					"/docs/policy.txt": {
						virtualPath: "/docs/policy.txt",
						sourcePath: join(source, "policy.txt"),
						outputPath: parsedOutput,
						parserName: "kordoc",
						sourceMtimeNs: 2,
						sourceSizeBytes: 18,
						updatedAt: "2026-01-02T00:00:00.000Z",
					},
				},
			});
			writeFakeMinSync(
				JSON.stringify({ results: chunks.map((text) => ({ path: parsedOutput, score: 0.9, text })) }),
			);
			const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
			return (await method.retrieve("q", { topK: chunks.length })).map((result) => result.metadata);
		}

		const LAYOUT = {
			mode: "layout",
			pageCount: 4,
			spans: [
				{ page: 1, lineStart: 1, lineEnd: 3 },
				{ page: 2, lineStart: 5, lineEnd: 6 },
				{ page: 4, lineStart: 8, lineEnd: 8 },
			],
		};

		it("recovers an interior table row and rejects ambiguous rows through the cached index", async () => {
			const header = "| Item | Limit |\n| --- | --- |";
			const shared = "| Shared | 10 |";
			const unique = "| Bolt | 20 |";
			const markdown = ["# Report", header, shared, unique, "", "# Other", header, "| Nut | 30 |", shared].join(
				"\n",
			);
			const [row, ambiguous] = await retrieveWith(
				LAYOUT,
				[`${header}\n${unique}`, `${header}\n${shared}`],
				markdown,
			);
			expect(row).toMatchObject({ lineNumber: 5, lineEnd: 5, section: "Report", pageStart: 2, pageEnd: 2 });
			expect(ambiguous).not.toHaveProperty("lineNumber");
			expect(ambiguous).not.toHaveProperty("section");
			expect(ambiguous).not.toHaveProperty("pageStart");
		});

		it("stamps the page range next to the line range, both pages for a chunk across a break", async () => {
			const [one, across, last] = await retrieveWith(LAYOUT, [
				"bravo page two",
				"alpha page one\n\nbravo page two",
				"charlie page three",
			]);
			expect(one).toMatchObject({ lineNumber: 5, lineEnd: 5, pageStart: 2, pageEnd: 2 });
			expect(across).toMatchObject({ lineNumber: 3, lineEnd: 5, pageStart: 1, pageEnd: 2 });
			expect(last).toMatchObject({ lineNumber: 8, pageStart: 4, pageEnd: 4 });
		});

		it("locates a chunk whose text MinSync prefixed with its own path line, and keeps the content as returned", async () => {
			writeFileSync(parsedOutput, PAGED);
			writePagesSidecar(parsedOutputPath(root, "/docs/policy.txt"), PAGED, LAYOUT as ParsedPages);
			await seedMinSyncStage(root, {
				version: 1,
				entries: {
					"/docs/policy.txt": {
						virtualPath: "/docs/policy.txt",
						sourcePath: join(source, "policy.txt"),
						outputPath: parsedOutput,
						parserName: "kordoc",
						sourceMtimeNs: 2,
						sourceSizeBytes: 18,
						updatedAt: "2026-01-02T00:00:00.000Z",
					},
				},
			});
			const path = "files/docs/policy.txt.md";
			// MinSync truncates the heading it prepends, so the first line is not always the whole path.
			const heading = "files/docs/policy.tx";
			writeFakeMinSync(
				JSON.stringify({
					results: [
						{ path, heading_path: heading, score: 0.9, text: `${heading}\nbravo page two\nbravo more` },
						{ path, heading_path: path, score: 0.8, text: `${path}\nbravo page two` },
					],
				}),
			);
			const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
			const [truncated, whole] = await method.retrieve("q", { topK: 2 });
			expect(truncated?.metadata).toMatchObject({ lineNumber: 5, lineEnd: 6, pageStart: 2, pageEnd: 2 });
			expect(truncated?.content).toBe(`${heading}\nbravo page two\nbravo more`);
			expect(whole?.metadata).toMatchObject({ lineNumber: 5, lineEnd: 5, pageStart: 2 });
		});

		it("never strips a first line that is not MinSync's heading", async () => {
			writeFileSync(parsedOutput, "files/docs/policy.tx\nreal first line\n");
			await seedMinSyncStage(root, {
				version: 1,
				entries: {
					"/docs/policy.txt": {
						virtualPath: "/docs/policy.txt",
						sourcePath: join(source, "policy.txt"),
						outputPath: parsedOutput,
						parserName: "plain-text",
						sourceMtimeNs: 2,
						sourceSizeBytes: 18,
						updatedAt: "2026-01-02T00:00:00.000Z",
					},
				},
			});
			writeFakeMinSync(
				JSON.stringify({
					results: [
						{
							path: "files/docs/policy.txt.md",
							heading_path: "other heading",
							score: 0.9,
							text: "files/docs/policy.tx\nreal first line",
						},
					],
				}),
			);
			const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
			const [result] = await method.retrieve("q", { topK: 1 });
			expect(result?.metadata).toMatchObject({ lineNumber: 1, lineEnd: 2 });
		});

		it("returns each audio or video window as its own hit, with the file and its time range", async () => {
			writeFileSync(join(source, "talk.mp3"), "not really audio");
			writeFileSync(join(source, "demo.mp4"), "not really video");
			const stub = (name: string) => join(root, ".autorag", "parsed", "files", `${name}.md`);
			mkdirSync(join(root, ".autorag", "parsed", "files"), { recursive: true });
			for (const name of ["talk.mp3", "demo.mp4"]) writeFileSync(stub(name), `# ${name}\n`);
			const entry = (name: string, parserName: string) => ({
				virtualPath: `/docs/${name}`,
				sourcePath: join(source, name),
				outputPath: stub(name),
				parserName,
				sourceMtimeNs: 2,
				sourceSizeBytes: 16,
				updatedAt: "2026-01-02T00:00:00.000Z",
			});
			await seedMinSyncStage(root, {
				version: 1,
				entries: {
					"/docs/talk.mp3": entry("talk.mp3", "media-metadata"),
					"/docs/demo.mp4": entry("demo.mp4", "media-metadata"),
				},
			});
			// MinSync names the window in `heading_path` (path#t=START,END) and returns no text for it.
			writeFakeMinSync(
				JSON.stringify({
					results: [
						{
							path: "files/docs/talk.mp3",
							doc_id: "win1",
							heading_path: "docs/talk.mp3#t=25,55",
							chunk_type: "audio",
							score: 0.9,
							text: "",
						},
						{
							path: "files/docs/demo.mp4",
							doc_id: "win2",
							heading_path: "docs/demo.mp4#t=50,80",
							chunk_type: "video",
							score: 0.8,
							text: "",
						},
						{
							path: "files/docs/talk.mp3",
							doc_id: "win3",
							heading_path: "docs/talk.mp3#t=0,30",
							chunk_type: "audio",
							score: 0.7,
							text: "",
						},
					],
				}),
			);
			const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
			const results = await method.retrieve("q", { topK: 5 });
			// Each window is its own hit, in MinSync's order: a hit says where, so windows are never blurred together.
			expect(
				results.map((r) => [
					r.source.split("/").pop(),
					r.metadata?.startSec,
					r.metadata?.endSec,
					r.metadata?.mediaKind,
				]),
			).toEqual([
				["talk.mp3", 25, 55, "audio"],
				["demo.mp4", 50, 80, "video"],
				["talk.mp3", 0, 30, "audio"],
			]);
			expect(results[0]?.metadata).toMatchObject({ mirrorKind: "media" });
			expect(results[0]?.content).toBe(
				"Audio file: talk.mp3, 0:25–0:55 (direct multimodal audio embedding match — open the file at this time range)",
			);
			expect(results[0]?.score).toBe(0.9);
			expect(results[0]?.metadata).not.toHaveProperty("lineNumber");
			// The windows of one file have distinct ids.
			expect(new Set(results.map((r) => r.id)).size).toBe(3);
		});

		it("keeps line and section locations unchanged for a document without pages", async () => {
			const [result] = await retrieveWith(undefined, ["bravo page two"]);
			expect(result).toMatchObject({ lineNumber: 5, lineEnd: 5, section: "Report" });
			expect(result).not.toHaveProperty("pageStart");
			expect(result).not.toHaveProperty("pageEnd");
		});

		it("never stamps an exact page for a section-mode document", async () => {
			const [result] = await retrieveWith({ ...LAYOUT, mode: "section" }, ["bravo page two"]);
			expect(result).toMatchObject({ lineNumber: 5 });
			expect(result).not.toHaveProperty("pageStart");
		});

		it("stamps no page for a chunk the chunker rewrote or one that occurs twice", async () => {
			const [rewritten] = await retrieveWith(LAYOUT, ["alpha | page | one"]);
			expect(rewritten).not.toHaveProperty("lineNumber");
			expect(rewritten).not.toHaveProperty("pageStart");
		});

		it("stamps no page for a chunk that occurs twice", async () => {
			const [twice] = await retrieveWith(LAYOUT, ["alpha page one"], `${PAGED}\nalpha page one\n`);
			expect(twice).not.toHaveProperty("lineNumber");
			expect(twice).not.toHaveProperty("pageStart");
		});

		it("ignores a page index measured on a different text than the mirror now holds", async () => {
			writeFileSync(parsedOutput, PAGED);
			writePagesSidecar(
				parsedOutputPath(root, "/docs/policy.txt"),
				"an older version of the document\n",
				LAYOUT as ParsedPages,
			);
			await seedMinSyncStage(root, {
				version: 1,
				entries: {
					"/docs/policy.txt": {
						virtualPath: "/docs/policy.txt",
						sourcePath: join(source, "policy.txt"),
						outputPath: parsedOutput,
						parserName: "kordoc",
						sourceMtimeNs: 2,
						sourceSizeBytes: 18,
						updatedAt: "2026-01-02T00:00:00.000Z",
					},
				},
			});
			writeFakeMinSync(JSON.stringify({ results: [{ path: parsedOutput, score: 0.9, text: "bravo page two" }] }));
			const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
			const [result] = await method.retrieve("q", { topK: 1 });
			expect(result?.metadata).toMatchObject({ lineNumber: 5 });
			expect(result?.metadata).not.toHaveProperty("pageStart");
		});
	});

	it("stamps the line range and enclosing article of a chunk found in the parsed mirror (#1692)", async () => {
		// Given
		writeFileSync(
			parsedOutput,
			[
				"# 이용약관",
				"",
				"제5조(회원의 의무)",
				"① 회원은 관계 법령을 준수하여야 한다.",
				"② 회원은 타인의 계정을 도용하여서는 아니 된다.",
				"",
			].join("\n"),
		);
		await seedMinSyncStage(root, {
			version: 1,
			entries: {
				"/docs/policy.txt": {
					virtualPath: "/docs/policy.txt",
					sourcePath: join(source, "policy.txt"),
					outputPath: parsedOutput,
					parserName: "plain-text",
					sourceMtimeNs: 2,
					sourceSizeBytes: 18,
					updatedAt: "2026-01-02T00:00:00.000Z",
				},
			},
		});
		writeFakeMinSync(
			JSON.stringify({
				results: [
					{ path: parsedOutput, score: 0.9, text: "② 회원은 타인의 계정을 도용하여서는 아니 된다." },
					{ path: parsedOutput, score: 0.8, text: "text the mirror does not contain" },
				],
			}),
		);
		const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });

		// When
		const results = await method.retrieve("계정 도용", { topK: 2 });

		// Then
		expect(results[0]?.metadata).toMatchObject({ lineNumber: 5, lineEnd: 5, section: "제5조(회원의 의무)" });
		expect(results[1]?.metadata).not.toHaveProperty("lineNumber");
		expect(results[1]?.metadata).not.toHaveProperty("section");
	});

	it("returns vector results with the canonical virtual source", async () => {
		// Given
		writeFakeMinSync(
			JSON.stringify({
				results: [
					{
						path: parsedOutput,
						score: 0.91,
						text: "Parsed renewal policy with cancellation terms.",
					},
				],
			}),
		);
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
		});

		// When
		const results = await method.retrieve("renewal cancellation", { topK: 2 });

		// Then
		expect(results).toHaveLength(1);
		const result = requireValue(results[0], "first vector result");
		expect(result.source).toBe(realpathSync(join(source, "policy.txt")));
		expect(result.content).toBe("Parsed renewal policy with cancellation terms.");
		expect(result.score).toBe(0.91);
		expect(result.metadata).toMatchObject({ method: "minsync", virtualPath: "/docs/policy.txt" });
		expect(loggedCalls()).toContainEqual(
			JSON.stringify({
				args: ["query", "--format", "json", "--mode", "vector", "-k", "2", "renewal cancellation"],
				cwd: minSyncCwd(),
			}),
		);
	});

	describe("hits whose source file is gone", () => {
		let goneOutput: string;

		beforeEach(async () => {
			// A stale index entry: the stage still lists the document, but its source file was moved or deleted.
			goneOutput = parsedOutputPath(root, "/docs/gone.txt");
			mkdirSync(dirname(goneOutput), { recursive: true });
			writeFileSync(goneOutput, "Parsed text of a document whose source vanished.\n");
			const entry = (virtualPath: string, sourcePath: string, outputPath: string): ParsedMirrorEntry => ({
				virtualPath,
				sourcePath,
				outputPath,
				parserName: "plain-text",
				sourceMtimeNs: 1,
				sourceSizeBytes: 18,
				updatedAt: "2026-01-01T00:00:00.000Z",
			});
			await seedMinSyncStage(root, {
				version: 1,
				entries: {
					"/docs/policy.txt": entry("/docs/policy.txt", join(source, "policy.txt"), parsedOutput),
					"/docs/gone.txt": entry("/docs/gone.txt", join(source, "gone.txt"), goneOutput),
				},
			});
			// The stale entry ranks first, so it must not hide the live hit behind it.
			writeFakeMinSync(
				JSON.stringify({
					results: [
						{ path: goneOutput, score: 0.99, text: "Gone chunk." },
						{ path: parsedOutput, score: 0.5, text: "Live chunk." },
					],
				}),
			);
		});

		it("skips the hit, keeps the rest and reports the skipped path once", async () => {
			const method = new MinSyncHybridMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
			const events: RetrievalSourceMissingEvent[] = [];

			const results = await method.retrieve("renewal", { topK: 2, onSourceMissing: (event) => events.push(event) });

			expect(results.map((result) => result.content)).toEqual(["Live chunk."]);
			expect(events).toHaveLength(1);
			expect(events[0]?.method).toBe("hybrid");
			expect(events[0]?.missing).toEqual([
				{ virtualPath: "/docs/gone.txt", sourcePath: join(source, "gone.txt"), code: "ENOENT" },
			]);
		});

		it("skips the hit with the record cut on", async () => {
			const method = new MinSyncHybridMethod({
				binaryPath: minsyncBinary,
				root,
				workspacePath: minsyncWorkspace,
				recordCut: new RecordCut(),
			});
			const events: RetrievalSourceMissingEvent[] = [];

			const results = await method.retrieve("renewal", { topK: 2, onSourceMissing: (event) => events.push(event) });

			expect(results.map((result) => result.content)).toEqual(["Live chunk."]);
			expect(events).toHaveLength(1);
			expect(events[0]?.missing.map((entry) => entry.virtualPath)).toEqual(["/docs/gone.txt"]);
		});

		it("does not mark the surface unsearched and reports a retrieval-source-missing diagnostic", async () => {
			const method = new MinSyncHybridMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });

			const { results, diagnostics, unsearched } = await new ParallelRetriever().retrieveWithDiagnostics(
				[method],
				"renewal",
				{ topK: 2 },
			);

			expect(results.get("hybrid")).toHaveLength(1);
			expect(unsearched).toEqual([]);
			expect(diagnostics.map((diagnostic) => diagnostic.code)).toEqual(["retrieval-source-missing"]);
			expect(diagnostics[0]?.severity).toBe("warning");
			expect(diagnostics[0]?.reason).toContain(join(source, "gone.txt"));
		});

		it.skipIf(process.platform === "win32" || process.getuid?.() === 0)(
			"still propagates an error that is not a missing file",
			async () => {
				// A source under a directory the process cannot traverse fails with EACCES, not ENOENT.
				const locked = join(root, "locked");
				mkdirSync(locked);
				writeFileSync(join(locked, "secret.txt"), "x\n");
				await seedMinSyncStage(root, {
					version: 1,
					entries: {
						"/docs/policy.txt": {
							virtualPath: "/docs/policy.txt",
							sourcePath: join(locked, "secret.txt"),
							outputPath: parsedOutput,
							parserName: "plain-text",
							sourceMtimeNs: 1,
							sourceSizeBytes: 2,
							updatedAt: "2026-01-01T00:00:00.000Z",
						},
					},
				});
				chmodSync(locked, 0o000);
				try {
					const method = new MinSyncHybridMethod({
						binaryPath: minsyncBinary,
						root,
						workspacePath: minsyncWorkspace,
					});
					const onSourceMissing = vi.fn();

					await expect(method.retrieve("renewal", { topK: 2, onSourceMissing })).rejects.toMatchObject({
						code: "EACCES",
					});
					expect(onSourceMissing).not.toHaveBeenCalled();
				} finally {
					chmodSync(locked, 0o755);
				}
			},
		);
	});

	it("gives each chunk of one parsed mirror its own evidence id", async () => {
		// Several chunks of one document share MinSync's `path` (the parsed mirror).
		// Keying evidence on that path alone gave every passage the same id, so the
		// merger treated them as one duplicate and only the best chunk survived.
		// MinSync's per-chunk `doc_id` is what keeps them distinct.
		writeFakeMinSync(
			JSON.stringify({
				results: [
					{ path: parsedOutput, score: 0.93, text: "First passage.", doc_id: "chunk-aaa" },
					{ path: parsedOutput, score: 0.9, text: "Second passage.", doc_id: "chunk-bbb" },
					{ path: parsedOutput, score: 0.88, text: "Third passage.", doc_id: "chunk-ccc" },
				],
			}),
		);
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
		});

		const results = await method.retrieve("renewal cancellation", { topK: 5 });

		expect(results).toHaveLength(3);
		expect(new Set(results.map((result) => result.id)).size).toBe(3);
		// They remain one document: the source path is shared.
		expect(new Set(results.map((result) => result.source)).size).toBe(1);
		expect(results.map((result) => result.content)).toEqual(["First passage.", "Second passage.", "Third passage."]);
	});

	it("runs parallel retrieval processes that share one MinSync workspace", async () => {
		const hold = join(root, "hold-queries");
		const started = join(root, "started-queries");
		writeFileSync(hold, "");
		mkdirSync(started);
		writeFileSync(
			minsyncBinary,
			`#!/usr/bin/env node
import { existsSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { setTimeout } from "node:timers/promises";
import { createRequire } from "node:module";
if (process.argv[2] === "stage") {
  createRequire(import.meta.url)(${JSON.stringify(fakeMinSyncStageSimulatorPath)}).runStage({ stateDir: process.argv[process.argv.indexOf("--state-dir") + 1] });
} else {
  writeFileSync(join(${JSON.stringify(started)}, String(process.pid)), "");
  while (existsSync(${JSON.stringify(hold)})) await setTimeout(10);
  console.log(JSON.stringify({ results: [{ path: ${JSON.stringify(parsedOutput)}, score: 0.9, text: "Parsed renewal policy with cancellation terms." }] }));
}
`,
		);
		chmodSync(minsyncBinary, 0o755);
		const options = {
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
			embedder: { id: "openai:text-embedding-3-small" },
			sparse: { id: "none" },
		};
		const vector = new MinSyncVectorMethod({ ...options, mode: "vector" });
		const bm25 = new MinSyncVectorMethod({ ...options, mode: "bm25" });
		const results = Promise.all([
			vector.retrieve("renewal cancellation", { topK: 2 }),
			bm25.retrieve("renewal cancellation", { topK: 2 }),
		]);
		try {
			await vi.waitFor(() => expect(readdirSync(started)).toHaveLength(2), { timeout: 5_000 });
		} finally {
			rmSync(hold, { force: true });
			await results;
		}
		const [semantic, lexical] = await results;
		expect(semantic).toHaveLength(1);
		expect(lexical).toHaveLength(1);
	});

	it("answers a failed hybrid query from sparse retrieval and tells the pipeline the semantic half was down", async () => {
		writeFileSync(
			minsyncBinary,
			`#!/usr/bin/env node
import { createRequire } from "node:module";
const args = process.argv.slice(2);
if (args[0] === "stage") {
  createRequire(import.meta.url)(${JSON.stringify(fakeMinSyncStageSimulatorPath)}).runStage({ stateDir: args[args.indexOf("--state-dir") + 1] });
} else {
if (args[args.indexOf("--mode") + 1] === "hybrid") {
  console.error("embedder unreachable at http://127.0.0.1:9");
  process.exit(2);
}
console.log(JSON.stringify({ results: [{ path: ${JSON.stringify(parsedOutput)}, score: 0.9, text: "Sparse answer." }] }));
}
`,
		);
		chmodSync(minsyncBinary, 0o755);
		const hybrid = new MinSyncHybridMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const events: RetrievalFallbackEvent[] = [];

		const results = await hybrid.retrieve("renewal", { topK: 2, onFallback: (event) => events.push(event) });

		expect(results.map((result) => result.content)).toEqual(["Sparse answer."]);
		expect(events).toHaveLength(1);
		expect(events[0]).toMatchObject({ method: "hybrid", fallback: "sparse" });
		expect(events[0]?.reason).toContain("embedder unreachable at http://127.0.0.1:9");
	});

	it("refuses a query, rather than queueing it, while a first sync has nothing readable yet", async () => {
		writeFakeMinSync(JSON.stringify({ results: [] }), false, 200);
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
		});
		const refresh = method.sync();

		await expect(method.retrieve("renewal cancellation", { topK: 1 })).rejects.toThrow(
			`another sync is in progress (${minsyncWorkspace})`,
		);
		await refresh;
	});

	function writeFirstSyncFake(opts: { prepMs?: number; syncMs: number }): void {
		const started = join(root, "sync-started");
		writeFileSync(
			minsyncBinary,
			`#!/usr/bin/env node
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { createRequire } from "node:module";
const args = process.argv.slice(2);
const state = join(process.cwd(), ".minsync");
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
if (args[0] === "stage") { createRequire(import.meta.url)(${JSON.stringify(fakeMinSyncStageSimulatorPath)}).runStage({stateDir: args[args.indexOf("--state-dir") + 1]}); } else {
if (args[0] === "init") { mkdirSync(state, { recursive: true }); writeFileSync(join(state, "config.toml"), "[embedder]\\nid = \\"openai\\"\\n"); console.log(JSON.stringify({ initialized: true })); process.exit(0); }
if (args[0] === "check") { console.log(JSON.stringify({ vectorstore_ok: true, embedder_ok: true })); process.exit(0); }
if (args[0] === "sync") {
  writeFileSync(${JSON.stringify(started)}, "1");
  await wait(${opts.prepMs ?? 0});
  mkdirSync(state, { recursive: true });
  if (!existsSync(join(state, "txn.json"))) writeFileSync(join(state, "txn.json"), JSON.stringify({ source_id: "files", status: "started" }));
  await wait(${opts.syncMs});
  writeFileSync(join(state, "cursor.json"), JSON.stringify({ ready: true }));
  console.log(JSON.stringify({ files_processed: 1, files_processed_paths: [] }));
  process.exit(0);
}
if (args[0] === "query") {
  console.log(JSON.stringify({ results: [] }));
  process.exit(0);
}
process.exit(2);
}
`,
		);
		chmodSync(minsyncBinary, 0o755);
	}

	function holdOperation() {
		let release!: () => void;
		const released = new Promise<void>((resolve) => {
			release = resolve;
		});
		return { run: vi.fn(() => released), release };
	}

	/** Resolves once the fake `minsync sync` process is running, whether or not it has opened its transaction yet. */
	async function untilSyncProcessStarted(): Promise<void> {
		await vi.waitFor(() => expect(existsSync(join(root, "sync-started"))).toBe(true), { timeout: 5_000 });
	}

	/** Resolves once the fake first sync has opened its transaction, so a query after this sees what a real one would. */
	async function untilFirstSyncOpened(): Promise<void> {
		await vi.waitFor(() => expect(existsSync(join(minsyncWorkspace, ".minsync", "txn.json"))).toBe(true), {
			timeout: 5_000,
		});
	}

	it("searches the batches a first sync has committed while that sync still runs", async () => {
		writeFirstSyncFake({ syncMs: 600 });
		const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const refresh = method.sync();
		await untilFirstSyncOpened();

		await expect(method.retrieve("renewal cancellation", { topK: 1 })).resolves.toEqual([]);
		await refresh;
	});

	it("runs two queries beside the first sync without occupying another workspace's slots", async () => {
		const writer = holdOperation();
		const one = holdOperation();
		const two = holdOperation();
		const queued = holdOperation();
		const other = holdOperation();
		const refresh = runWorkspaceSync(minsyncWorkspace, writer.run);
		const requests: Promise<void>[] = [refresh];
		try {
			await vi.waitFor(() => expect(writer.run).toHaveBeenCalled());
			mkdirSync(join(minsyncWorkspace, ".minsync"), { recursive: true });
			writeFileSync(join(minsyncWorkspace, ".minsync", "txn.json"), "{}");
			const first = runWorkspaceQuery(minsyncWorkspace, one.run);
			requests.push(
				first,
				runWorkspaceQuery(minsyncWorkspace, two.run),
				runWorkspaceQuery(minsyncWorkspace, queued.run),
			);
			requests.push(runWorkspaceQuery(join(root, "other-workspace"), other.run));
			await vi.waitFor(() => {
				expect(one.run).toHaveBeenCalled();
				expect(two.run).toHaveBeenCalled();
				expect(other.run).toHaveBeenCalled();
			});
			expect(queued.run).not.toHaveBeenCalled();
			one.release();
			await first;
			await vi.waitFor(() => expect(queued.run).toHaveBeenCalledOnce());
		} finally {
			for (const operation of [writer, one, two, queued, other]) operation.release();
			await Promise.all(requests);
		}
	});

	it("refuses a query in the gap before MinSync has opened its transaction, as before", async () => {
		writeFirstSyncFake({ prepMs: 700, syncMs: 100 });
		const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const refresh = method.sync();
		await untilSyncProcessStarted();

		// The sync is running but there is no transaction yet: `minsync query` would say "never synced".
		await expect(method.retrieve("renewal cancellation", { topK: 1 })).rejects.toThrow(
			`another sync is in progress (${minsyncWorkspace})`,
		);
		await refresh;
	});

	it("refuses a query beside the first sync that follows an interrupted one, whose rows may be another embedder's", async () => {
		writeFirstSyncFake({ syncMs: 600 });
		// An earlier first sync was cut short: its transaction marker and journal are still there and there is no cursor.
		mkdirSync(join(minsyncWorkspace, ".minsync"), { recursive: true });
		writeFileSync(
			join(minsyncWorkspace, ".minsync", "txn.json"),
			JSON.stringify({ source_id: "files", status: "started" }),
		);
		const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const refresh = method.sync();
		// The sync process is really running, with a transaction already open: only the leftover marker tells it from a clean one.
		await untilSyncProcessStarted();

		await expect(method.retrieve("renewal cancellation", { topK: 1 })).rejects.toThrow(
			`another sync is in progress (${minsyncWorkspace})`,
		);
		await refresh;
	});

	it("refuses a query beside a first sync that follows an aborted one which left only its journal", async () => {
		writeFirstSyncFake({ syncMs: 600 });
		// Run 1 was interrupted, run 2 cleared the transaction and was aborted during its scan: rows and journal remain, no marker.
		mkdirSync(join(minsyncWorkspace, ".minsync"), { recursive: true });
		writeFileSync(join(minsyncWorkspace, ".minsync", "progress.jsonl"), "{}\n");
		const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const refresh = method.sync();
		await untilSyncProcessStarted();
		await untilFirstSyncOpened();

		await expect(method.retrieve("renewal cancellation", { topK: 1 })).rejects.toThrow(
			`another sync is in progress (${minsyncWorkspace})`,
		);
		await refresh;
	});

	it("starts a sync after both prior queries finish and before a query admitted during that wait", async () => {
		mkdirSync(join(minsyncWorkspace, ".minsync"), { recursive: true });
		writeFileSync(join(minsyncWorkspace, ".minsync", "cursor.json"), "{}");
		const one = holdOperation();
		const two = holdOperation();
		const writer = holdOperation();
		const late = vi.fn(async () => expect(writer.run).toHaveBeenCalled());
		const first = runWorkspaceQuery(minsyncWorkspace, one.run);
		const second = runWorkspaceQuery(minsyncWorkspace, two.run);
		const refresh = runWorkspaceSync(minsyncWorkspace, writer.run);
		const requests: Promise<unknown>[] = [first, second, refresh];
		try {
			await vi.waitFor(() => expect(two.run).toHaveBeenCalled());
			const later = runWorkspaceQuery(minsyncWorkspace, late);
			requests.push(later);
			one.release();
			await first;
			expect(writer.run).not.toHaveBeenCalled();
			expect(late).not.toHaveBeenCalled();
			two.release();
			await later;
		} finally {
			for (const operation of [one, two, writer]) operation.release();
			await Promise.all(requests);
		}
	});

	it("runs a new query alongside a query that outlasts the first sync", async () => {
		const writer = holdOperation();
		const original = holdOperation();
		const refresh = runWorkspaceSync(minsyncWorkspace, writer.run);
		const requests: Promise<void>[] = [refresh];
		try {
			await vi.waitFor(() => expect(writer.run).toHaveBeenCalled());
			mkdirSync(join(minsyncWorkspace, ".minsync"), { recursive: true });
			writeFileSync(join(minsyncWorkspace, ".minsync", "txn.json"), "{}");
			requests.push(runWorkspaceQuery(minsyncWorkspace, original.run));
			await vi.waitFor(() => expect(original.run).toHaveBeenCalled());
			writer.release();
			await refresh;
			const later = vi.fn(async () => {});
			requests.push(runWorkspaceQuery(minsyncWorkspace, later));
			await vi.waitFor(() => expect(later).toHaveBeenCalled());
		} finally {
			writer.release();
			original.release();
			await Promise.all(requests);
		}
	});

	it("searches beside every sync of a refresh that builds the index from nothing, not only the first", async () => {
		writeFirstSyncFake({ syncMs: 600 });
		const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const session = method.beginFirstBuild();
		expect(session).toBeDefined();
		await method.sync(false, undefined, undefined, session);
		// The second sync of the same refresh starts on an index whose cursor the first one wrote.
		rmSync(join(root, "sync-started"), { force: true });
		const second = method.sync(false, undefined, undefined, session);
		await untilSyncProcessStarted();
		expect(existsSync(join(minsyncWorkspace, ".minsync", "cursor.json"))).toBe(true);
		await expect(method.retrieve("renewal cancellation", { topK: 1 })).resolves.toEqual([]);
		await second;
		session?.end();
	});

	it("answers beside a sync from another caller once the first build has written its cursor, which MinSync checks the embedder against", async () => {
		writeFirstSyncFake({ syncMs: 600 });
		const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const session = method.beginFirstBuild();
		await method.sync(false, undefined, undefined, session);
		// A second instance on the same workspace, with no session: it may rewrite the index (a forced sync). The index has a cursor now.
		const other = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		rmSync(join(root, "sync-started"), { force: true });
		const foreign = other.sync(true);
		await untilSyncProcessStarted();
		await expect(method.retrieve("renewal cancellation", { topK: 1 })).resolves.toEqual([]);
		await foreign;
		session?.end();
	});

	it("answers beside a sync that still carries the ended first-build session, since the index has a cursor", async () => {
		writeFirstSyncFake({ syncMs: 400 });
		const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const session = method.beginFirstBuild();
		await method.sync(false, undefined, undefined, session);
		session?.end();
		// A sync that still carries the ended session is an ordinary sync of a built index.
		const later = method.sync(false, undefined, undefined, session);
		await expect(method.retrieve("renewal cancellation", { topK: 1 })).resolves.toEqual([]);
		await later;
	});

	it("opens no first-build session on an index that already exists", async () => {
		mkdirSync(join(minsyncWorkspace, ".minsync"), { recursive: true });
		writeFileSync(join(minsyncWorkspace, ".minsync", "cursor.json"), JSON.stringify({ ready: true }));
		const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		expect(method.beginFirstBuild()).toBeUndefined();
	});

	it("lets a query read beside the first sync of a first build", async () => {
		writeFirstSyncFake({ syncMs: 600 });
		const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const session = method.beginFirstBuild();
		const first = method.sync(false, undefined, undefined, session);
		await untilFirstSyncOpened();
		await expect(method.retrieve("renewal cancellation", { topK: 1 })).resolves.toEqual([]);
		await first;
		session?.end();
	});

	it("refuses a query when a sync from another caller is queued behind a running session sync", async () => {
		writeFirstSyncFake({ syncMs: 700 });
		const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const session = method.beginFirstBuild();
		const first = method.sync(false, undefined, undefined, session);
		await untilFirstSyncOpened();
		// Not started yet: it waits behind the session's sync, but it is registered, and it may rebuild the index.
		const other = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const foreign = other.sync(true);
		await expect(method.retrieve("renewal cancellation", { topK: 1 })).rejects.toThrow("another sync is in progress");
		await Promise.all([first, foreign]);
		session?.end();
	});

	it("answers beside a session sync that starts over rows a sync from another caller wrote, now an ordinary sync of a built index", async () => {
		writeFirstSyncFake({ syncMs: 500 });
		const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const session = method.beginFirstBuild();
		const other = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		// A sync without the session runs first on the clean workspace; the refresh's own sync queues behind it.
		const foreign = other.sync();
		await untilSyncProcessStarted();
		const own = method.sync(false, undefined, undefined, session);
		// While the foreign sync is the first sync of a clean index, a query beside it is the ordinary, allowed case.
		await untilFirstSyncOpened();
		await expect(method.retrieve("renewal cancellation", { topK: 1 })).resolves.toEqual([]);
		await foreign;
		// The session's sync now starts on an index another caller built: it is an ordinary sync, and the session is over.
		rmSync(join(root, "sync-started"), { force: true });
		await untilSyncProcessStarted();
		await expect(method.retrieve("renewal cancellation", { topK: 1 })).resolves.toEqual([]);
		expect(session?.isOpen()).toBe(false);
		await own;
	});

	it("ends the session when a sync from another caller has run since it opened, so its later syncs are ordinary syncs of a built index", async () => {
		writeFirstSyncFake({ syncMs: 400 });
		const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const session = method.beginFirstBuild();
		// Another instance (another embedder, say) builds the clean workspace before the refresh's first sync starts.
		const other = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		await other.sync();
		rmSync(join(root, "sync-started"), { force: true });
		const own = method.sync(false, undefined, undefined, session);
		await untilSyncProcessStarted();
		// The session's sync now starts on an index another caller built: an ordinary sync of a built index, which a query may read beside.
		await expect(method.retrieve("renewal cancellation", { topK: 1 })).resolves.toEqual([]);
		expect(session?.isOpen()).toBe(false);
		await own;
	});

	it("opens one first-build session per workspace at a time", async () => {
		const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const first = method.beginFirstBuild();
		expect(first).toBeDefined();
		expect(method.beginFirstBuild()).toBeUndefined();
		first?.end();
		const again = method.beginFirstBuild();
		expect(again).toBeDefined();
		again?.end();
	});

	it("opens no first-build session while a sync from another caller is still preparing", async () => {
		writeFirstSyncFake({ prepMs: 500, syncMs: 300 });
		const other = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const foreign = other.sync();
		await untilSyncProcessStarted();
		// The workspace still looks clean (no transaction yet), but that sync is about to write it.
		expect(existsSync(join(minsyncWorkspace, ".minsync", "txn.json"))).toBe(false);
		expect(other.beginFirstBuild()).toBeUndefined();
		await foreign;
	});

	it("treats a session sync as ordinary when the session ended before the sync started, and still reads beside it", async () => {
		writeFirstSyncFake({ syncMs: 700 });
		const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const session = method.beginFirstBuild();
		const first = method.sync(false, undefined, undefined, session);
		await untilFirstSyncOpened();
		// Registered behind the running sync, then the refresh ends before it gets to start.
		const second = method.sync(false, undefined, undefined, session);
		session?.end();
		await first;
		rmSync(join(root, "sync-started"), { force: true });
		await untilSyncProcessStarted();
		await expect(method.retrieve("renewal cancellation", { topK: 1 })).resolves.toEqual([]);
		await second;
	});

	it("starts a follow-up sync after running queries finish and before a third queued query", async () => {
		const writer = holdOperation();
		const one = holdOperation();
		const two = holdOperation();
		const queued = holdOperation();
		const later = holdOperation();
		const first = runWorkspaceSync(minsyncWorkspace, writer.run);
		const requests: Promise<void>[] = [first];
		try {
			await vi.waitFor(() => expect(writer.run).toHaveBeenCalled());
			const state = join(minsyncWorkspace, ".minsync");
			mkdirSync(state, { recursive: true });
			writeFileSync(join(state, "txn.json"), "{}");
			const queryOne = runWorkspaceQuery(minsyncWorkspace, one.run);
			const queryTwo = runWorkspaceQuery(minsyncWorkspace, two.run);
			const queryThree = runWorkspaceQuery(minsyncWorkspace, queued.run);
			requests.push(queryOne, queryTwo, queryThree);
			await vi.waitFor(() => expect(two.run).toHaveBeenCalled());
			expect(queued.run).not.toHaveBeenCalled();
			writeFileSync(join(state, "cursor.json"), "{}");
			writer.release();
			await first;
			requests.push(runWorkspaceSync(minsyncWorkspace, later.run));
			await new Promise<void>((resolve) => setImmediate(resolve));
			one.release();
			await queryOne;
			expect(queued.run).not.toHaveBeenCalled();
			expect(later.run).not.toHaveBeenCalled();
			two.release();
			await vi.waitFor(() => expect(queued.run).toHaveBeenCalled());
			expect(later.run).toHaveBeenCalledOnce();
			queued.release();
		} finally {
			for (const operation of [writer, one, two, queued, later]) operation.release();
			await Promise.all(requests);
		}
	});

	it("cancels a queued query before spawning it and reuses slots after a query fails", async () => {
		const one = holdOperation();
		const two = holdOperation();
		const cancelled = vi.fn(async () => {});
		const next = vi.fn(async () => {});
		const controller = new AbortController();
		const first = runWorkspaceQuery(minsyncWorkspace, async () => {
			await one.run();
			throw new Error("query failed");
		});
		const failed = expect(first).rejects.toThrow("query failed");
		const second = runWorkspaceQuery(minsyncWorkspace, two.run);
		const queued = runWorkspaceQuery(minsyncWorkspace, cancelled, { signal: controller.signal });
		const aborted = expect(queued).rejects.toMatchObject({ name: "AbortError" });
		const later = runWorkspaceQuery(minsyncWorkspace, next);
		try {
			controller.abort();
			await aborted;
			expect(cancelled).not.toHaveBeenCalled();
			expect(next).not.toHaveBeenCalled();
			one.release();
			await later;
			expect(next).toHaveBeenCalledOnce();
		} finally {
			one.release();
			two.release();
			await Promise.all([failed, second, aborted, later]);
		}
	});

	it("refuses queued first-build queries and new queries when an incompatible sync is queued", async () => {
		const writer = holdOperation();
		const one = holdOperation();
		const two = holdOperation();
		const foreign = holdOperation();
		const queued = vi.fn(async () => {});
		const refresh = runWorkspaceSync(minsyncWorkspace, writer.run);
		const requests: Promise<void>[] = [refresh];
		try {
			await vi.waitFor(() => expect(writer.run).toHaveBeenCalled());
			mkdirSync(join(minsyncWorkspace, ".minsync"), { recursive: true });
			writeFileSync(join(minsyncWorkspace, ".minsync", "txn.json"), "{}");
			requests.push(runWorkspaceQuery(minsyncWorkspace, one.run), runWorkspaceQuery(minsyncWorkspace, two.run));
			await vi.waitFor(() => expect(two.run).toHaveBeenCalled());
			const queuedQuery = runWorkspaceQuery(minsyncWorkspace, queued);
			const refused = expect(queuedQuery).rejects.toThrow(`another sync is in progress (${minsyncWorkspace})`);
			requests.push(runWorkspaceSync(minsyncWorkspace, foreign.run));
			await expect(runWorkspaceQuery(minsyncWorkspace, queued)).rejects.toThrow(
				`another sync is in progress (${minsyncWorkspace})`,
			);
			one.release();
			await refused;
			expect(queued).not.toHaveBeenCalled();
			writer.release();
			two.release();
			await vi.waitFor(() => expect(foreign.run).toHaveBeenCalled());
			expect(queued).not.toHaveBeenCalled();
			foreign.release();
		} finally {
			for (const operation of [writer, one, two, foreign]) operation.release();
			await Promise.all(requests);
		}
		expect(queued).not.toHaveBeenCalled();
	});

	it("starts an unrelated sync while its first query waits for capacity in another workspace", async () => {
		const one = holdOperation();
		const two = holdOperation();
		const three = holdOperation();
		const four = holdOperation();
		const writer = holdOperation();
		const queued = vi.fn(async () => {});
		const otherWorkspace = join(root, "other-workspace");
		const busyWorkspace = join(root, "busy-workspace");
		const requests = [
			runWorkspaceQuery(minsyncWorkspace, one.run),
			runWorkspaceQuery(minsyncWorkspace, two.run),
			runWorkspaceQuery(busyWorkspace, three.run),
			runWorkspaceQuery(busyWorkspace, four.run),
			runWorkspaceQuery(otherWorkspace, queued),
			runWorkspaceSync(otherWorkspace, writer.run),
		];
		try {
			await vi.waitFor(() => expect(writer.run).toHaveBeenCalledOnce());
			expect(one.run).toHaveBeenCalledOnce();
			expect(two.run).toHaveBeenCalledOnce();
			expect(three.run).toHaveBeenCalledOnce();
			expect(four.run).toHaveBeenCalledOnce();
			expect(queued).not.toHaveBeenCalled();
		} finally {
			for (const operation of [one, two, three, four, writer]) operation.release();
			await Promise.all(requests);
		}
		expect(queued).toHaveBeenCalledOnce();
	});

	it.each([
		{ duringFirstSync: true, marker: "txn.json" },
		{ duringFirstSync: false, marker: "cursor.json" },
	])("starts an accepted query when $marker appears during the first sync", async ({ duringFirstSync, marker }) => {
		const one = holdOperation();
		const two = holdOperation();
		const writer = holdOperation();
		const queued = vi.fn(async () => {});
		const otherWorkspace = join(root, "other-workspace");
		const state = join(otherWorkspace, ".minsync");
		const blockers = [runWorkspaceQuery(minsyncWorkspace, one.run), runWorkspaceQuery(minsyncWorkspace, two.run)];
		const search = runWorkspaceQuery(otherWorkspace, queued, { duringFirstSync });
		const refresh = runWorkspaceSync(otherWorkspace, writer.run);
		try {
			await vi.waitFor(() => expect(writer.run).toHaveBeenCalledOnce());
			await expect(runWorkspaceQuery(otherWorkspace, queued, { duringFirstSync })).rejects.toThrow(
				/another sync is in progress/,
			);
			one.release();
			two.release();
			await Promise.all(blockers);
			expect(queued).not.toHaveBeenCalled();
			mkdirSync(state, { recursive: true });
			writeFileSync(join(state, "txn.json"), "{}");
			if (marker === "cursor.json") {
				await expect(runWorkspaceQuery(otherWorkspace, queued, { duringFirstSync })).rejects.toThrow(
					/another sync is in progress/,
				);
				expect(queued).not.toHaveBeenCalled();
				writeFileSync(join(state, marker), "{}");
			}
			await vi.waitFor(() => expect(queued).toHaveBeenCalledOnce());
		} finally {
			for (const operation of [one, two, writer]) operation.release();
			await Promise.all([...blockers, search, refresh]);
		}
	});

	it("cancels a query waiting for a sync even when another abort listener stops propagation", async () => {
		const state = join(minsyncWorkspace, ".minsync");
		mkdirSync(state, { recursive: true });
		writeFileSync(join(state, "cursor.json"), "{}");
		const prior = holdOperation();
		const writer = holdOperation();
		const skipped = vi.fn(async () => {});
		const controller = new AbortController();
		controller.signal.addEventListener("abort", (event) => event.stopImmediatePropagation());
		const first = runWorkspaceQuery(minsyncWorkspace, prior.run);
		const sync = runWorkspaceSync(minsyncWorkspace, writer.run);
		const requests = [first, sync];
		try {
			await vi.waitFor(() => expect(prior.run).toHaveBeenCalled());
			const late = runWorkspaceQuery(minsyncWorkspace, skipped, { signal: controller.signal });
			const cancelled = expect(late).rejects.toMatchObject({ name: "AbortError" });
			controller.abort();
			await cancelled;
			expect(writer.run).not.toHaveBeenCalled();
			prior.release();
			writer.release();
			await sync;
			await runWorkspaceSync(minsyncWorkspace, async () => {});
			expect(skipped).not.toHaveBeenCalled();
		} finally {
			prior.release();
			writer.release();
			await Promise.all(requests);
		}
	});

	it("allows BM25 to fill a slot while an unclassified model query waits", async () => {
		const dense = holdOperation();
		const sparse = holdOperation();
		const lexical = holdOperation();
		const first = runWorkspaceQuery(minsyncWorkspace, dense.run, { mode: "vector" });
		const requests = [
			first,
			runWorkspaceQuery(join(root, "other-workspace"), sparse.run, { mode: "sparse" }),
			runWorkspaceQuery(minsyncWorkspace, lexical.run),
		];
		try {
			await vi.waitFor(() => expect(lexical.run).toHaveBeenCalledOnce());
			expect(dense.run).toHaveBeenCalledOnce();
			expect(sparse.run).not.toHaveBeenCalled();
			dense.release();
			await first;
			await vi.waitFor(() => expect(sparse.run).toHaveBeenCalledOnce());
		} finally {
			for (const operation of [dense, sparse, lexical]) operation.release();
			await Promise.all(requests);
		}
	});

	it("allows four searches across workspaces while limiting model-backed searches to two", async () => {
		const workspaces = Array.from({ length: 3 }, (_, index) => join(root, `workspace-${index}`));
		for (const workspace of workspaces) {
			const config = minSyncConfigPath(workspace);
			mkdirSync(dirname(config), { recursive: true });
			writeFileSync(config, '[embedder]\nid = "openai:remote-test"\n');
		}
		const models = [holdOperation(), holdOperation(), holdOperation()] as const;
		const lexical = [holdOperation(), holdOperation(), holdOperation()] as const;
		const requests = [
			...models.map((model, index) => runWorkspaceQuery(workspaces[index]!, model.run, { mode: "vector" })),
			...lexical.map((query, index) => runWorkspaceQuery(workspaces[index]!, query.run)),
		];
		try {
			await vi.waitFor(() => expect(lexical[1].run).toHaveBeenCalledOnce());
			for (const operation of [models[0], models[1], lexical[0]]) expect(operation.run).toHaveBeenCalledOnce();
			expect(models[2].run).not.toHaveBeenCalled();
			expect(lexical[2].run).not.toHaveBeenCalled();
			lexical[0].release();
			await vi.waitFor(() => expect(lexical[2].run).toHaveBeenCalledOnce());
			expect(models[2].run).not.toHaveBeenCalled();
			models[0].release();
			await vi.waitFor(() => expect(models[2].run).toHaveBeenCalledOnce());
		} finally {
			for (const operation of [...models, ...lexical]) operation.release();
			await Promise.all(requests);
		}
	});

	it.each([
		{ id: "openai:remote-test", ramGiB: 8, overlaps: true, nextMode: "bm25" },
		{ id: DEFAULT_MINSYNC_EMBEDDER_ID, ramGiB: 24, overlaps: true, nextMode: "vector" },
		{ id: DEFAULT_MINSYNC_EMBEDDER_ID, ramGiB: 16, overlaps: false, nextMode: "bm25" },
	] as const)("schedules dense and SPLADE with $id and $ramGiB GiB", async ({ id, ramGiB, overlaps, nextMode }) => {
		const hardware = vi.spyOn(minSyncHardware, "probeMinSyncHardware").mockReturnValue({
			platform: "darwin",
			arch: "arm64",
			cores: 8,
			totalRamBytes: ramGiB * 1024 ** 3,
			cudaGpus: [],
		});
		mkdirSync(dirname(minSyncConfigPath(minsyncWorkspace)));
		writeFileSync(
			minSyncConfigPath(minsyncWorkspace),
			`[embedder]\nid = "${id}"\n[sparse]\nid = "${DEFAULT_MINSYNC_SPARSE_ID}"\n`,
		);
		const dense = holdOperation();
		const sparse = holdOperation();
		const next = holdOperation();
		const first = runWorkspaceQuery(minsyncWorkspace, dense.run, { mode: "vector" });
		const second = runWorkspaceQuery(minsyncWorkspace, sparse.run, { mode: "sparse" });
		const third = runWorkspaceQuery(minsyncWorkspace, next.run, { mode: nextMode });
		try {
			await vi.waitFor(() => expect(dense.run).toHaveBeenCalledOnce());
			if (overlaps) {
				await vi.waitFor(() => expect(sparse.run).toHaveBeenCalledOnce());
				expect(next.run).not.toHaveBeenCalled();
				sparse.release();
				await second;
				if (nextMode === "vector") expect(next.run).not.toHaveBeenCalled();
			} else {
				await vi.waitFor(() => expect(next.run).toHaveBeenCalledOnce());
				expect(sparse.run).not.toHaveBeenCalled();
			}
			dense.release();
			await first;
			await vi.waitFor(() => {
				expect(sparse.run).toHaveBeenCalledOnce();
				expect(next.run).toHaveBeenCalledOnce();
			});
		} finally {
			for (const operation of [dense, sparse, next]) operation.release();
			await Promise.all([first, second, third]);
			hardware.mockRestore();
		}
	});

	it("lets a queued hybrid query reserve the next local-model slot before later model queries", async () => {
		const hardware = vi.spyOn(minSyncHardware, "probeMinSyncHardware").mockReturnValue({
			platform: "darwin",
			arch: "arm64",
			cores: 8,
			totalRamBytes: 24 * 1024 ** 3,
			cudaGpus: [],
		});
		mkdirSync(dirname(minSyncConfigPath(minsyncWorkspace)));
		writeFileSync(
			minSyncConfigPath(minsyncWorkspace),
			`[embedder]\nid = "${DEFAULT_MINSYNC_EMBEDDER_ID}"\n[sparse]\nid = "${DEFAULT_MINSYNC_SPARSE_ID}"\n`,
		);
		const dense = holdOperation();
		const hybrid = holdOperation();
		const sparse = holdOperation();
		const lexical = vi.fn(async () => {});
		const first = runWorkspaceQuery(minsyncWorkspace, dense.run, { mode: "vector" });
		const second = runWorkspaceQuery(minsyncWorkspace, hybrid.run, { mode: "hybrid" });
		const third = runWorkspaceQuery(minsyncWorkspace, sparse.run, { mode: "sparse" });
		const fourth = runWorkspaceQuery(minsyncWorkspace, lexical);
		try {
			await vi.waitFor(() => expect(lexical).toHaveBeenCalledOnce());
			expect(dense.run).toHaveBeenCalledOnce();
			expect(hybrid.run).not.toHaveBeenCalled();
			expect(sparse.run).not.toHaveBeenCalled();
			dense.release();
			await vi.waitFor(() => expect(hybrid.run).toHaveBeenCalledOnce());
			expect(sparse.run).not.toHaveBeenCalled();
			hybrid.release();
			await vi.waitFor(() => expect(sparse.run).toHaveBeenCalledOnce());
		} finally {
			for (const operation of [dense, hybrid, sparse]) operation.release();
			await Promise.all([first, second, third, fourth]);
			hardware.mockRestore();
		}
	});

	it("shares a writer queue through a directory alias before the workspace exists", async () => {
		const folder = join(root, "parent");
		const alias = join(root, "alias");
		mkdirSync(folder);
		symlinkSync(folder, alias, process.platform === "win32" ? "junction" : "dir");
		const workspace = join(folder, "new-index");
		const first = holdOperation();
		const second = vi.fn(async () => {});
		const running = runWorkspaceSync(workspace, first.run);
		const waiting = runWorkspaceSync(join(alias, "new-index"), second);
		try {
			await vi.waitFor(() => expect(first.run).toHaveBeenCalledOnce());
			expect(second).not.toHaveBeenCalled();
			mkdirSync(workspace);
		} finally {
			first.release();
			await Promise.all([running, waiting]);
		}
		expect(second).toHaveBeenCalledOnce();
	});

	it.each([
		["with its transaction open", ["cursor.json", "txn.json"]],
		["before it has opened its transaction", ["cursor.json"]],
	] as const)(
		"answers from the index a refresh is updating, %s, without waiting for the refresh",
		async (_phase, state) => {
			const hit = { path: parsedOutput, score: 0.9, text: "Parsed renewal policy with cancellation terms." };
			const hold = join(root, "hold-sync");
			writeFileSync(hold, "");
			writeFakeMinSync(JSON.stringify({ results: [hit] }), false, 0, hold);
			mkdirSync(join(minsyncWorkspace, ".minsync"), { recursive: true });
			for (const file of state) {
				writeFileSync(join(minsyncWorkspace, ".minsync", file), JSON.stringify({ ready: true }));
			}
			const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
			const refresh = method.sync();

			// The refresh is held inside MinSync, so an answer can only have come from beside it.
			const results = await method.retrieve("renewal cancellation", { topK: 1 });

			expect(results.map((result) => result.content)).toEqual(["Parsed renewal policy with cancellation terms."]);
			rmSync(hold);
			await refresh;
		},
	);

	it("routes lexical retrieval through MinSync sparse mode", async () => {
		writeFakeMinSync(
			JSON.stringify({
				results: [
					{
						path: "files/docs/policy.txt.md",
						score: 0.88,
						text: "Sparse hit from MinSync.",
					},
				],
			}),
		);
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
			mode: "sparse",
		});

		const results = await method.retrieve("renewal cancellation", { topK: 2 });

		expect(results[0]?.metadata.method).toBe("minsync-sparse");
		expect(loggedCalls()).toContainEqual(
			JSON.stringify({
				args: ["query", "--format", "json", "--mode", "sparse", "-k", "2", "renewal cancellation"],
				cwd: minSyncCwd(),
			}),
		);
	});

	describe("time window", () => {
		const day = (month: number, d: number): number => Date.UTC(2026, month - 1, d);
		const NS_PER_MS = 1_000_000;

		/** Three documents dated across July, August and September, all matching the fake query. */
		async function seedDatedCorpus(): Promise<void> {
			const entries: Record<string, ParsedMirrorEntry> = {};
			const hits: { path: string; score: number; text: string; doc_id: string }[] = [];
			const dated = [
				["jul", day(7, 10), 0.99],
				["aug", day(8, 10), 0.8],
				["sep", day(9, 10), 0.7],
			] as const;
			for (const [name, mtimeMs, score] of dated) {
				const output = join(root, ".autorag", "parsed", "files", "docs", `${name}.txt.md`);
				writeFileSync(join(source, `${name}.txt`), `raw ${name}\n`);
				writeFileSync(output, `Parsed ${name} renewal notes.\n`);
				entries[`/docs/${name}.txt`] = {
					virtualPath: `/docs/${name}.txt`,
					sourcePath: join(source, `${name}.txt`),
					outputPath: output,
					parserName: "plain-text",
					sourceMtimeNs: mtimeMs * NS_PER_MS,
					sourceSizeBytes: 10,
					updatedAt: "2026-10-01T00:00:00.000Z",
				};
				hits.push({
					path: `files/docs/${name}.txt.md`,
					score,
					text: `Parsed ${name} renewal notes.`,
					doc_id: name,
				});
			}
			await seedMinSyncStage(root, { version: 1, entries });
			writeFakeMinSync(JSON.stringify({ results: hits }));
		}

		it.each(["sparse", "hybrid"] as const)(
			"%s: reports each hit's source mtime and the window keeps only the requested month",
			async (mode) => {
				await seedDatedCorpus();
				const method = new MinSyncVectorMethod({
					binaryPath: minsyncBinary,
					root,
					workspacePath: minsyncWorkspace,
					mode,
				});

				const all = await method.retrieve("renewal", { topK: 10 });
				expect(all.map((r) => r.metadata.sourceMtimeMs)).toEqual([day(7, 10), day(8, 10), day(9, 10)]);

				const engine = new RetrievalEngine();
				engine.register(method);
				const august = await engine.retrieve("renewal", { topK: 10, since: day(8, 1), until: day(9, 1) });
				// The July document ranks first by score, and must not survive an August window.
				expect(august.results.map((r) => r.metadata.virtualPath)).toEqual(["/docs/aug.txt"]);
				expect(august.window).toMatchObject({ examined: 3, matched: 1, untimed: 0 });
			},
		);

		it("asks MinSync for the over-fetched depth, not the caller's topK, when a window is set", async () => {
			await seedDatedCorpus();
			const method = new MinSyncVectorMethod({
				binaryPath: minsyncBinary,
				root,
				workspacePath: minsyncWorkspace,
				mode: "sparse",
			});
			const engine = new RetrievalEngine();
			engine.register(method);

			await engine.retrieve("renewal", { topK: 2, since: day(8, 1), until: day(9, 1) });

			const queries = loggedCalls()
				.map((line) => JSON.parse(line) as { args: string[] })
				.filter((c) => c.args[0] === "query");
			expect(queries[0]?.args).toContain("22");
		});

		it("window and scope compose: a window never surfaces a result scope excludes", async () => {
			await seedDatedCorpus();
			const method = new MinSyncVectorMethod({
				binaryPath: minsyncBinary,
				root,
				workspacePath: minsyncWorkspace,
				mode: "sparse",
			});
			const engine = new RetrievalEngine();
			engine.register(method);

			const { results } = await engine.retrieve("renewal", {
				topK: 10,
				scope: "/docs/sep.txt",
				since: day(8, 1),
			});

			expect(results.map((r) => r.metadata.virtualPath)).toEqual(["/docs/sep.txt"]);
		});
	});

	it("never auto-installs during retrieval; a missing binary fails with MinSyncRequiredError", async () => {
		// Given: no binary anywhere, and an installer that records any attempt.
		const originalPath = process.env.PATH;
		process.env.PATH = join(root, "empty-path");
		const installAttempts: string[] = [];
		const method = new MinSyncVectorMethod({
			root,
			workspacePath: minsyncWorkspace,
			installer: {
				cargoInstaller: async () => {
					installAttempts.push("cargo");
					throw new Error("mock cargo failure");
				},
				releaseProvider: async () => {
					installAttempts.push("release");
					throw new Error("mock install failure");
				},
			},
			autoInstall: true,
		});
		const engine = new RetrievalEngine();
		engine.register(method);

		try {
			// When / Then: the query fails loudly and never waits on an install.
			await expect(engine.retrieve("renewal cancellation")).rejects.toBeInstanceOf(MinSyncRequiredError);
			expect(installAttempts).toEqual([]);
		} finally {
			process.env.PATH = originalPath;
		}
	});

	it("maps real MinSync relative file paths to original source files", async () => {
		// Given
		writeFakeMinSync(
			JSON.stringify([
				{
					path: "files/docs/policy.txt.md",
					score: 0.77,
					text: "Relative path hit from MinSync.",
				},
			]),
		);
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
		});

		// When
		const results = await method.retrieve("relative path", { topK: 1 });

		// Then
		expect(results).toHaveLength(1);
		const result = requireValue(results[0], "relative path result");
		expect(result.source).toBe(realpathSync(join(source, "policy.txt")));
		expect(result.metadata.virtualPath).toBe("/docs/policy.txt");
		expect(result.content).toBe("Relative path hit from MinSync.");
	});

	it("fails retrieval with MinSyncRequiredError when the minsync binary is missing", async () => {
		// Given
		const method = new MinSyncVectorMethod({
			binaryPath: join(root, "missing-minsync"),
			root,
			workspacePath: minsyncWorkspace,
		});

		// When / Then: no empty result stands in for the missing binary.
		await expect(method.retrieve("renewal cancellation", { topK: 2 })).rejects.toBeInstanceOf(MinSyncRequiredError);
	});

	it("returns empty vector results when minsync query emits malformed JSON", async () => {
		// Given
		writeFakeMinSync("{not json");
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
		});

		// When
		const results = await method.retrieve("renewal cancellation", { topK: 2 });

		// Then
		expect(results).toEqual([]);
	});

	it("prefers cargo install over a GitHub release asset when no binary exists", async () => {
		const installedBinary = join(root, ".autorag", "bin", "minsync");
		const order: string[] = [];
		const release = {
			tagName: "v0.2.1",
			assets: [
				{
					name: "minsync-v0.2.1-aarch64-apple-darwin.tar.gz",
					downloadUrl: "https://example.test/minsync.tgz",
					sha256: "7350561268bb4e0b9e1621f8557f97e73b43e78e6a09fb2dada54cd413c0c971",
				},
			],
		};

		const resolved = await ensureMinSyncBinary({
			root,
			platform: "darwin",
			arch: "arm64",
			cargoInstaller: async (destination) => {
				order.push("cargo");
				mkdirSync(join(root, ".autorag", "bin"), { recursive: true });
				writeFakeMinSync(JSON.stringify({ results: [] }));
				copyFileSync(minsyncBinary, destination);
				chmodSync(destination, 0o755);
				return { binaryPath: destination, version: MINSYNC_VERSION };
			},
			releaseProvider: async () => {
				order.push("github");
				return release;
			},
			assetInstaller: async () => {
				order.push("github-asset");
				writeFileSync(installedBinary, "#!/usr/bin/env node\n");
				chmodSync(installedBinary, 0o755);
			},
		});

		expect(order).toEqual(["cargo"]);
		expect(resolved).toMatchObject({ binaryPath: installedBinary, version: MINSYNC_VERSION });
	});

	it("does not compile minsync from cargo during NODE_ENV=test without an injected locator", async () => {
		const installedBinary = join(root, ".autorag", "bin", "minsync");
		const order: string[] = [];
		const release = {
			tagName: "v0.2.1",
			assets: [
				{
					name: "minsync-v0.2.1-aarch64-apple-darwin.tar.gz",
					downloadUrl: "https://example.test/minsync.tgz",
					sha256: "7350561268bb4e0b9e1621f8557f97e73b43e78e6a09fb2dada54cd413c0c971",
				},
			],
		};

		const resolved = await ensureMinSyncBinary({
			root,
			platform: "darwin",
			arch: "arm64",
			releaseProvider: async () => {
				order.push("github");
				return release;
			},
			assetInstaller: async (_asset, destination) => {
				order.push("github-asset");
				writeFakeMinSync(JSON.stringify({ results: [] }));
				copyFileSync(minsyncBinary, destination);
				chmodSync(destination, 0o755);
			},
		});

		expect(order).toEqual(["github", "github-asset"]);
		expect(resolved).toMatchObject({ binaryPath: installedBinary, version: "v0.2.1" });
	});

	it("skips cargo install and uses GitHub when cargo is not on PATH", async () => {
		const installedBinary = join(root, ".autorag", "bin", "minsync");
		const order: string[] = [];
		const release = {
			tagName: "v0.2.1",
			assets: [
				{
					name: "minsync-v0.2.1-aarch64-apple-darwin.tar.gz",
					downloadUrl: "https://example.test/minsync.tgz",
					sha256: "7350561268bb4e0b9e1621f8557f97e73b43e78e6a09fb2dada54cd413c0c971",
				},
			],
		};

		const resolved = await ensureMinSyncBinary({
			root,
			platform: "darwin",
			arch: "arm64",
			cargoLocator: () => undefined,
			releaseProvider: async () => {
				order.push("github");
				return release;
			},
			assetInstaller: async (_asset, destination) => {
				order.push("github-asset");
				writeFakeMinSync(JSON.stringify({ results: [] }));
				copyFileSync(minsyncBinary, destination);
				chmodSync(destination, 0o755);
			},
		});

		expect(order).toEqual(["github", "github-asset"]);
		expect(resolved).toMatchObject({ binaryPath: installedBinary, version: "v0.2.1" });
	});

	it("falls back to the GitHub release asset when cargo install is unavailable", async () => {
		// Given
		const installedBinary = join(root, ".autorag", "bin", "minsync");
		const release = {
			tagName: "v0.2.1",
			assets: [
				{
					name: "minsync-v0.2.1-aarch64-apple-darwin.tar.gz",
					downloadUrl: "https://example.test/minsync.tgz",
					sha256: "7350561268bb4e0b9e1621f8557f97e73b43e78e6a09fb2dada54cd413c0c971",
				},
			],
		};

		// When
		const resolved = await ensureMinSyncBinary({
			root,
			platform: "darwin",
			arch: "arm64",
			cargoInstaller: async () => undefined,
			releaseProvider: async () => release,
			assetInstaller: async (asset, destination) => {
				expect(asset.name).toBe("minsync-v0.2.1-aarch64-apple-darwin.tar.gz");
				writeFakeMinSync(JSON.stringify({ results: [] }));
				copyFileSync(minsyncBinary, destination);
				chmodSync(destination, 0o755);
			},
		});

		// Then
		expect(resolved).toMatchObject({ binaryPath: installedBinary, version: "v0.2.1" });
	});

	it("falls back to the GitHub release asset when cargo install throws", async () => {
		const installedBinary = join(root, ".autorag", "bin", "minsync");
		const release = {
			tagName: "v0.2.1",
			assets: [
				{
					name: "minsync-v0.2.1-aarch64-apple-darwin.tar.gz",
					downloadUrl: "https://example.test/minsync.tgz",
					sha256: "7350561268bb4e0b9e1621f8557f97e73b43e78e6a09fb2dada54cd413c0c971",
				},
			],
		};

		const resolved = await ensureMinSyncBinary({
			root,
			platform: "darwin",
			arch: "arm64",
			cargoInstaller: async () => {
				throw new MinSyncReleaseError("cargo missing");
			},
			releaseProvider: async () => release,
			assetInstaller: async (_asset, destination) => {
				writeFakeMinSync(JSON.stringify({ results: [] }));
				copyFileSync(minsyncBinary, destination);
				chmodSync(destination, 0o755);
			},
		});

		expect(resolved).toMatchObject({ binaryPath: installedBinary, version: "v0.2.1" });
	});

	it("rejects an incompatible downloaded binary without leaving it cached or opening a stage", async () => {
		const installedBinary = join(root, ".autorag", "bin", "minsync");
		rmSync(join(root, ".autorag", "parsed", "stage"), { recursive: true, force: true });
		await expect(
			ensureMinSyncBinary({
				root,
				platform: "darwin",
				arch: "arm64",
				cargoInstaller: async () => undefined,
				releaseProvider: async () => ({
					tagName: "v0.5.0",
					assets: [
						{
							name: "minsync-v0.5.0-aarch64-apple-darwin.tar.gz",
							downloadUrl: "https://example.test/minsync.tgz",
							sha256: "a".repeat(64),
						},
					],
				}),
				assetInstaller: async (_asset, destination) => {
					writeFileSync(
						destination,
						`#!/usr/bin/env node
process.stdin.once("data", () => console.log(JSON.stringify({ ok: false, op: "unknown", error: { code: "invalid_request", message: "unknown capabilities" } })));
`,
					);
				},
			}),
		).rejects.toMatchObject({ code: "unsupported_protocol" });
		expect(existsSync(installedBinary)).toBe(false);
		expect(existsSync(join(root, ".autorag", "parsed", "stage"))).toBe(false);
	});

	it("rejects release assets without a usable sha256 digest", async () => {
		// Given
		const release = {
			tagName: "v0.2.1",
			assets: [
				{
					name: "minsync-v0.2.1-aarch64-apple-darwin.tar.gz",
					downloadUrl: "https://example.test/minsync.tgz",
				},
			],
		};

		// When / Then
		await expect(
			ensureMinSyncBinary({
				root,
				platform: "darwin",
				arch: "arm64",
				cargoInstaller: async () => undefined,
				releaseProvider: async () => release,
			}),
		).rejects.toThrow("sha256");
	});

	it("rejects release assets with malformed sha256 digests", async () => {
		// Given
		const release = {
			tagName: "v0.2.1",
			assets: [
				{
					name: "minsync-v0.2.1-aarch64-apple-darwin.tar.gz",
					downloadUrl: "https://example.test/minsync.tgz",
					sha256: "fixture-digest",
				},
			],
		};

		// When / Then
		await expect(
			ensureMinSyncBinary({
				root,
				platform: "darwin",
				arch: "arm64",
				cargoInstaller: async () => undefined,
				releaseProvider: async () => release,
			}),
		).rejects.toThrow("sha256");
	});

	it("selects the aarch64-unknown-linux-gnu release asset on Linux arm64", async () => {
		const installedBinary = join(root, ".autorag", "bin", "minsync");
		const release = {
			tagName: "v0.8.1",
			assets: [
				{
					name: "minsync-v0.8.1-x86_64-unknown-linux-gnu.tar.gz",
					downloadUrl: "https://example.test/minsync-x64.tgz",
					sha256: "b".repeat(64),
				},
				{
					name: "minsync-v0.8.1-aarch64-unknown-linux-gnu.tar.gz",
					downloadUrl: "https://example.test/minsync-arm64.tgz",
					sha256: "c".repeat(64),
				},
			],
		};

		const resolved = await ensureMinSyncBinary({
			root,
			platform: "linux",
			arch: "arm64",
			cargoInstaller: async () => undefined,
			releaseProvider: async () => release,
			assetInstaller: async (asset, destination) => {
				expect(asset.name).toBe("minsync-v0.8.1-aarch64-unknown-linux-gnu.tar.gz");
				writeFakeMinSync(JSON.stringify({ results: [] }));
				copyFileSync(minsyncBinary, destination);
				chmodSync(destination, 0o755);
			},
		});

		expect(resolved).toMatchObject({ binaryPath: installedBinary, version: "v0.8.1" });
	});

	it("surfaces loader stderr and cleans up when a newly installed binary crashes on startup", async () => {
		const installedBinary = join(root, ".autorag", "bin", "minsync");
		const release = {
			tagName: "v0.8.3",
			assets: [
				{
					name: "minsync-v0.8.3-x86_64-unknown-linux-gnu.tar.gz",
					downloadUrl: "https://example.test/minsync-x64.tgz",
					sha256: "d".repeat(64),
				},
			],
		};

		await expect(
			ensureMinSyncBinary({
				root,
				platform: "linux",
				arch: "x64",
				cargoInstaller: async () => undefined,
				releaseProvider: async () => release,
				assetInstaller: async (_asset, destination) => {
					writeFileSync(
						destination,
						`#!/usr/bin/env node
process.stderr.write("./minsync: /lib/x86_64-linux-gnu/libm.so.6: version 'GLIBC_2.43' not found\\n");
process.exit(127);
`,
						{ mode: 0o755 },
					);
				},
			}),
		).rejects.toThrow("GLIBC_2.43");
		expect(existsSync(installedBinary)).toBe(false);
	});
});

describe("MinSyncVectorMethod embedder plumbing", () => {
	it("passes --embedder <id> to init when embedder.id is set", async () => {
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
			embedder: { id: "openai:voyageai/voyage-4-large" },
		});

		const result = await method.sync();

		expect(result).toMatchObject({ synced: 1 });
		const initCall = loggedCalls()
			.map((line) => JSON.parse(line) as { args: string[]; cwd: string })
			.find((call) => call.args[0] === "init");
		expect(initCall?.args).toContain("--embedder");
		const embedderIdx = initCall?.args.indexOf("--embedder");
		expect(initCall?.args[embedderIdx! + 1]).toBe("openai:voyageai/voyage-4-large");
	});

	it("passes the hardware-auto-tiered --embedder when no embedder.id is set", async () => {
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
		});

		await method.sync();

		const initCall = loggedCalls()
			.map((line) => JSON.parse(line) as { args: string[]; cwd: string })
			.find((call) => call.args[0] === "init");
		expect(initCall?.args).toContain("--embedder");
	});

	it("fails with MinSyncRequiredError when no binary is available and autoInstall is false", async () => {
		const savedPath = process.env.PATH;
		process.env.PATH = "/nonexistent";
		try {
			const method = new MinSyncVectorMethod({
				binaryPath: join(root, "nonexistent-binary"),
				root,
				workspacePath: minsyncWorkspace,
				autoInstall: false,
			});

			await expect(method.sync()).rejects.toBeInstanceOf(MinSyncRequiredError);
		} finally {
			process.env.PATH = savedPath;
		}
	});

	it("auto-installs a verified release when no binary is available", async () => {
		const savedPath = process.env.PATH;
		process.env.PATH = savedPath
			?.split(delimiter)
			.filter((directory) => !existsSync(join(directory, process.platform === "win32" ? "minsync.exe" : "minsync")))
			.join(delimiter);
		writeFakeMinSync(JSON.stringify({ results: [] }));
		try {
			const method = new MinSyncVectorMethod({
				root,
				workspacePath: minsyncWorkspace,
				embedder: { id: "openai" },
				installer: {
					platform: "darwin",
					arch: "arm64",
					cargoInstaller: async () => undefined,
					releaseProvider: async () => ({
						tagName: "v0.3.0",
						assets: [
							{
								name: "minsync-v0.3.0-aarch64-apple-darwin.tar.gz",
								downloadUrl: "https://example.test/minsync.tar.gz",
								sha256: "a".repeat(64),
							},
						],
					}),
					assetInstaller: async (_asset, destination) => {
						copyFileSync(minsyncBinary, destination);
					},
				},
			});

			const result = await method.sync();

			expect(result).toMatchObject({ ok: true, synced: 1 });
			expect(existsSync(join(root, ".autorag", "bin", "minsync"))).toBe(true);
		} finally {
			process.env.PATH = savedPath;
		}
	});

	it("degrades with missing-api-key-env when apiKeyEnv is set but env var is empty", async () => {
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
			embedder: { apiKeyEnv: "MINSYNC_TEST_MISSING_KEY" },
		});

		const result = await method.sync();

		expect(result).toMatchObject({ ok: false, synced: 0 });
		expect(result.reason).toContain("missing-api-key-env");
		expect(result.reason).toContain("MINSYNC_TEST_MISSING_KEY");
	});

	it("proceeds with sync when apiKeyEnv is set and env var has a value", async () => {
		writeFakeMinSync(JSON.stringify({ results: [] }));
		process.env.MINSYNC_TEST_PRESENT_KEY = "test-key-value";
		try {
			const method = new MinSyncVectorMethod({
				binaryPath: minsyncBinary,
				root,
				workspacePath: minsyncWorkspace,
				embedder: { apiKeyEnv: "MINSYNC_TEST_PRESENT_KEY" },
			});

			const result = await method.sync();

			expect(result).toMatchObject({ ok: true, synced: 1 });
		} finally {
			delete process.env.MINSYNC_TEST_PRESENT_KEY;
		}
	});

	it("projects init stderr to a fixed path-opaque reason", async () => {
		// Fake binary that emits a secret-looking string on stderr for init.
		writeFileSync(
			minsyncBinary,
			`#!/usr/bin/env node
const args = process.argv.slice(2);
if (args[0] === "init") {
  console.error("auth failed for key sk-abc123def456 in region us-east-1");
  process.exit(1);
}
process.exit(2);
`,
		);
		chmodSync(minsyncBinary, 0o755);

		const client = new MinSyncClient({
			binaryPath: minsyncBinary,
			workspacePath: minsyncWorkspace,
		});

		const result = await client.sync();

		expect(result.ok).toBe(false);
		expect(result.reason).not.toContain("sk-abc123def456");
		expect(result.reason).toBe("init-failed");
	});

	it("materializes the managed CLI boundary before native commands", async () => {
		const workspace = mkdtempSync(join(tmpdir(), "autorag-minsync-managed-"));
		const binary = join(workspace, "minsync");
		const callsPath = join(workspace, "managed-calls.jsonl");
		writeFileSync(
			binary,
			`#!/usr/bin/env node
import { appendFileSync, mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
const args = process.argv.slice(2);
appendFileSync(${JSON.stringify(callsPath)}, JSON.stringify({ cwd: process.cwd(), args }) + "\\n");
const config = join(process.cwd(), ".minsync", "config.toml");
const cursor = join(process.cwd(), ".minsync", "cursor.json");
if (args[0] === "init") { mkdirSync(dirname(config), { recursive: true }); writeFileSync(config, "[embedder]\\n"); }
if (args[0] === "check") process.stdout.write('{"embedder_ok":true,"vectorstore_ok":true}');
if (args[0] === "sync") { mkdirSync(dirname(cursor), { recursive: true }); writeFileSync(cursor, "{}"); process.stdout.write('{"synced":1}'); }
`,
		);
		chmodSync(binary, 0o755);

		const result = await new MinSyncClient({ binaryPath: binary, workspacePath: workspace }).sync();

		expect(result).toMatchObject({ ok: true, synced: 1 });
		const calls = readFileSync(callsPath, "utf8")
			.trim()
			.split("\n")
			.map((line) => JSON.parse(line) as { cwd: string; args: string[] });
		expect(calls.every((call) => call.cwd === realpathSync(workspace))).toBe(true);
		expect(calls.map((call) => call.args[0])).toEqual(["init", "check", "sync"]);
		rmSync(workspace, { recursive: true, force: true });
	});

	it("requires init to materialize config.toml before reading it", async () => {
		writeFileSync(
			minsyncBinary,
			`#!/usr/bin/env node
import { appendFileSync } from "node:fs";
const args = process.argv.slice(2);
appendFileSync(${JSON.stringify(logPath)}, JSON.stringify({ args }) + "\\n");
if (args[0] === "check") process.stdout.write('{"embedder_ok":true,"vectorstore_ok":true}');
if (args[0] === "sync") process.stdout.write('{"synced":1}');
`,
		);
		chmodSync(minsyncBinary, 0o755);
		const result = await new MinSyncClient({
			binaryPath: minsyncBinary,
			workspacePath: minsyncWorkspace,
			embedder: { id: "test" },
		}).sync();

		expect(result).toMatchObject({ ok: false, reason: "init-failed" });
		expect(loggedCalls().map((line) => JSON.parse(line).args[0])).toEqual(["init"]);
	});

	it("rewrites allowlisted embedder fields into .minsync/config.toml after init", async () => {
		// Create a minimal config.toml that init would have produced
		const minsyncConfigDir = join(minsyncWorkspace, ".minsync");
		mkdirSync(minsyncConfigDir, { recursive: true });
		writeFileSync(
			minSyncConfigPath(minsyncWorkspace),
			`[embedder]
id = "openai:voyageai/voyage-4-lite"
base_url = "https://api.openai.com/v1"

[vectorstore]
[vectorstore.options]
dimension = 1024
`,
		);

		writeFakeMinSync(JSON.stringify({ results: [] }));

		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
			embedder: {
				id: "openai:voyageai/voyage-4-large",
				baseUrl: "https://embed.example.com/v1",
				dimension: 2048,
				queryPrefix: "query:",
				passagePrefix: "passage:",
				batchSize: 64,
				maxRetries: 5,
				maxConcurrent: 4,
				timeoutMs: 30_000,
			},
			maxChunkSize: 1000,
		});

		const result = await method.sync();

		expect(result).toMatchObject({ ok: true, synced: 1 });

		const rewritten = parse(readFileSync(minSyncConfigPath(minsyncWorkspace), "utf8")) as Record<
			string,
			Record<string, unknown>
		>;
		expect(rewritten.embedder?.id).toBe("openai:voyageai/voyage-4-large");
		expect(rewritten.embedder?.base_url).toBe("https://embed.example.com/v1");
		expect(rewritten.embedder?.query_prefix).toBe("query:");
		expect(rewritten.embedder?.passage_prefix).toBe("passage:");
		expect(rewritten.embedder?.batch_size).toBe(64);
		expect(rewritten.embedder?.max_retries).toBe(5);
		expect(rewritten.embedder?.max_concurrent).toBe(4);
		expect(rewritten.embedder?.timeout_seconds).toBe(30);
		expect((rewritten.vectorstore?.options as { dimension?: number } | undefined)?.dimension).toBe(2048);
		expect((rewritten.chunker?.options as { max_chunk_size?: number } | undefined)?.max_chunk_size).toBe(1000);
	});

	it("forces a full sync when the configured chunk size changes", async () => {
		const minsyncConfigDir = join(minsyncWorkspace, ".minsync");
		mkdirSync(minsyncConfigDir, { recursive: true });
		writeFileSync(
			minSyncConfigPath(minsyncWorkspace),
			`[chunker.options]
max_chunk_size = 4096
`,
		);
		writeFileSync(join(minsyncConfigDir, "cursor.json"), "{}");
		writeFakeMinSync(JSON.stringify({ results: [] }));

		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
			maxChunkSize: 1000,
		});

		await method.sync();

		const syncCall = loggedCalls()
			.map((line) => JSON.parse(line) as { args: string[] })
			.find((call) => call.args[0] === "sync");
		expect(syncCall?.args).toEqual(["sync", "--full", "--format", "json", "--progress", "jsonl"]);
	});

	it("restores the previous config when a forced full sync fails", async () => {
		const minsyncConfigDir = join(minsyncWorkspace, ".minsync");
		const originalConfig = "[chunker.options]\nmax_chunk_size = 4096\n";
		mkdirSync(minsyncConfigDir, { recursive: true });
		writeFileSync(minSyncConfigPath(minsyncWorkspace), originalConfig);
		writeFileSync(join(minsyncConfigDir, "cursor.json"), "{}");
		writeFileSync(
			minsyncBinary,
			`#!/usr/bin/env node
import { appendFileSync, existsSync } from "node:fs";
import { join } from "node:path";
const args = process.argv.slice(2);
if (args[0] === "stage") {
  (await import("node:module")).createRequire(import.meta.url)(${JSON.stringify(fakeMinSyncStageSimulatorPath)}).runStage({ stateDir: args[args.indexOf("--state-dir") + 1] });
} else {
const cursor = join(process.cwd(), ".minsync", "cursor.json");
const entry = { args, ...(args[0] === "sync" ? { cursorExists: existsSync(cursor) } : {}) };
appendFileSync(${JSON.stringify(logPath)}, JSON.stringify(entry) + "\\n");
if (args[0] === "check") process.stdout.write('{"embedder_ok":true,"vectorstore_ok":true}');
if (args[0] === "sync") process.exit(1);
}
`,
		);
		chmodSync(minsyncBinary, 0o755);

		const result = await new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
			maxChunkSize: 1000,
		}).sync();

		expect(result).toMatchObject({ ok: false, reason: "sync-failed" });
		expect(readFileSync(minSyncConfigPath(minsyncWorkspace), "utf8")).toBe(originalConfig);
		expect(existsSync(join(minsyncConfigDir, "cursor.json"))).toBe(true);
		const syncCall = loggedCalls()
			.map((line) => JSON.parse(line) as { args: string[]; cursorExists?: boolean })
			.find((call) => call.args[0] === "sync");
		expect(syncCall?.cursorExists).toBe(true);
	});

	it("uses the MinSync chunk size for sparse indexing", async () => {
		const minsyncConfigDir = join(minsyncWorkspace, ".minsync");
		mkdirSync(minsyncConfigDir, { recursive: true });
		writeFileSync(minSyncConfigPath(minsyncWorkspace), "[chunker.options]\n");
		writeFakeMinSync(JSON.stringify({ results: [] }));

		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
			maxChunkSize: 1000,
			mode: "sparse",
		});

		await method.sync();

		const rewritten = parse(readFileSync(minSyncConfigPath(minsyncWorkspace), "utf8")) as Record<
			string,
			Record<string, unknown>
		>;
		expect((rewritten.chunker?.options as { max_chunk_size?: number } | undefined)?.max_chunk_size).toBe(1000);
	});

	it("defaults to in-process native EmbeddingGemma 2 embeddings (768d) without starting the gateway", async () => {
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
		});

		const result = await method.sync();
		expect(result.ok).toBe(true);

		const identity = JSON.parse(
			readFileSync(join(minsyncWorkspace, ".minsync", "autorag-embedding-identity.json"), "utf8"),
		);
		expect(identity).toMatchObject({
			provider: "native",
			model: "google/embeddinggemma-2",
			dimension: 768,
			runtimeBuild: "minsync-native",
		});
	});

	it("throws MinSyncRequiredError on a missing binary during sync instead of returning ok:false", async () => {
		const savedPath = process.env.PATH;
		process.env.PATH = "/nonexistent";
		try {
			const method = new MinSyncVectorMethod({
				binaryPath: join(root, "nonexistent"),
				root,
				workspacePath: minsyncWorkspace,
				autoInstall: false,
			});

			await expect(method.sync()).rejects.toBeInstanceOf(MinSyncRequiredError);
		} finally {
			process.env.PATH = savedPath;
		}
	});
});

describe("MinSync embedder selection", () => {
	it("defaults to native EmbeddingGemma 2 and never writes an AutoRAG-owned endpoint", async () => {
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const result = await new MinSyncClient({ binaryPath: minsyncBinary, workspacePath: minsyncWorkspace }).sync();
		expect(result.ok).toBe(true);
		const config = parse(readFileSync(minSyncConfigPath(minsyncWorkspace), "utf8")) as Record<
			string,
			Record<string, unknown>
		>;
		expect(config.embedder).toMatchObject({ id: "native:google/embeddinggemma-2" });
		expect(config.embedder?.base_url).toBeUndefined();
		expect(config.vectorstore?.options).toMatchObject({ dimension: 768 });
	});

	it("passes a configured remote endpoint through to MinSync untouched", async () => {
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const result = await new MinSyncClient({
			binaryPath: minsyncBinary,
			workspacePath: minsyncWorkspace,
			embedder: {
				id: "openai:text-embedding-3-small",
				baseUrl: "https://router.example/api",
				apiKeyEnv: "REMOTE_EMBED_KEY",
				dimension: 1536,
			},
		}).sync();
		// The key variable is named, not required to exist for this assertion: the fake binary never calls out.
		expect(result).toMatchObject({ ok: false, reason: "missing-api-key-env:REMOTE_EMBED_KEY" });
		process.env.REMOTE_EMBED_KEY = "sk-test";
		try {
			const ok = await new MinSyncClient({
				binaryPath: minsyncBinary,
				workspacePath: minsyncWorkspace,
				embedder: {
					id: "openai:text-embedding-3-small",
					baseUrl: "https://router.example/api",
					apiKeyEnv: "REMOTE_EMBED_KEY",
					dimension: 1536,
				},
			}).sync();
			expect(ok.ok).toBe(true);
		} finally {
			delete process.env.REMOTE_EMBED_KEY;
		}
		const config = parse(readFileSync(minSyncConfigPath(minsyncWorkspace), "utf8")) as Record<
			string,
			Record<string, unknown>
		>;
		expect(config.embedder).toMatchObject({
			id: "openai:text-embedding-3-small",
			base_url: "https://router.example/api",
		});
		expect(config.vectorstore?.options).toMatchObject({ dimension: 1536 });
	});

	it("keeps an operator endpoint without an id instead of forcing native embeddings", async () => {
		writeFakeMinSync(JSON.stringify({ results: [] }));
		mkdirSync(join(minsyncWorkspace, ".minsync"), { recursive: true });
		writeFileSync(
			minSyncConfigPath(minsyncWorkspace),
			`[embedder]\nid = "tei:google/embeddinggemma-300m"\nbase_url = "http://127.0.0.1:18080"\n\n[vectorstore.options]\ndimension = 768\n`,
		);
		const result = await new MinSyncClient({
			binaryPath: minsyncBinary,
			workspacePath: minsyncWorkspace,
			embedder: { baseUrl: "http://127.0.0.1:18080", dimension: 768 },
		}).sync();
		expect(result.ok).toBe(true);
		const config = parse(readFileSync(minSyncConfigPath(minsyncWorkspace), "utf8")) as Record<
			string,
			Record<string, unknown>
		>;
		expect(config.embedder?.base_url).toBe("http://127.0.0.1:18080");
		expect(config.embedder?.id).toBe("tei:google/embeddinggemma-300m");
	});

	it("gives the minsync child the key the operator's apiKeyEnv names, because MinSync reads OPENAI_API_KEY only", async () => {
		writeFakeMinSync(JSON.stringify({ results: [] }));
		process.env.OPERATOR_EMBED_KEY = "sk-operator";
		const savedOpenAi = process.env.OPENAI_API_KEY;
		delete process.env.OPENAI_API_KEY;
		try {
			const embedder = {
				id: "openai:text-embedding-3-small",
				baseUrl: "https://router.example/api",
				apiKeyEnv: "OPERATOR_EMBED_KEY",
				dimension: 1536,
			};
			const client = new MinSyncClient({ binaryPath: minsyncBinary, workspacePath: minsyncWorkspace, embedder });
			expect((await client.sync()).ok).toBe(true);
			await client.query("q", 3);
			const calls = loggedEnv();
			for (const command of ["check", "sync", "query"]) {
				expect(calls.find((call) => call.command === command)?.openaiKey, command).toBe("sk-operator");
			}
		} finally {
			delete process.env.OPERATOR_EMBED_KEY;
			if (savedOpenAi !== undefined) process.env.OPENAI_API_KEY = savedOpenAi;
		}
	});

	it("does not touch OPENAI_API_KEY for a local native embedder", async () => {
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const savedOpenAi = process.env.OPENAI_API_KEY;
		delete process.env.OPENAI_API_KEY;
		try {
			const client = new MinSyncClient({ binaryPath: minsyncBinary, workspacePath: minsyncWorkspace });
			await client.sync();
			expect(loggedEnv().find((call) => call.command === "sync")?.openaiKey).toBeNull();
		} finally {
			if (savedOpenAi !== undefined) process.env.OPENAI_API_KEY = savedOpenAi;
		}
	});

	it("keeps operator batching settings next to a remote endpoint", async () => {
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const result = await new MinSyncClient({
			binaryPath: minsyncBinary,
			workspacePath: minsyncWorkspace,
			embedder: {
				id: "tei:BAAI/bge-m3",
				baseUrl: "http://gpu-box:8080",
				dimension: 1024,
				batchSize: 32,
				maxRetries: 5,
				maxConcurrent: 2,
				timeoutMs: 120_000,
			},
		}).sync();
		expect(result.ok).toBe(true);
		const config = parse(readFileSync(minSyncConfigPath(minsyncWorkspace), "utf8")) as Record<
			string,
			Record<string, unknown>
		>;
		expect(config.embedder).toMatchObject({
			id: "tei:BAAI/bge-m3",
			base_url: "http://gpu-box:8080",
			batch_size: 32,
			max_retries: 5,
			max_concurrent: 2,
			timeout_seconds: 120,
		});
	});

	it("lets a long sync outlive a small embedder timeout instead of killing the process", async () => {
		// The embedder timeoutMs is a per-batch embedding HTTP timeout (written to
		// config.toml as timeout_seconds). It must not SIGTERM `minsync sync`:
		// a full reindex can legitimately run far longer than any per-request
		// timeout, so an operator tuning batches to fail fast must not kill the
		// sync process mid-run.
		writeFakeMinSync(JSON.stringify({ results: [] }), false, 400);
		const result = await new MinSyncClient({
			binaryPath: minsyncBinary,
			workspacePath: minsyncWorkspace,
			embedder: { id: "openai", timeoutMs: 150 },
		}).sync();
		expect(result).toMatchObject({ ok: true, synced: 1 });
		const config = parse(readFileSync(minSyncConfigPath(minsyncWorkspace), "utf8")) as Record<
			string,
			Record<string, unknown>
		>;
		expect(config.embedder).toMatchObject({ id: "openai", timeout_seconds: 1 });
	});

	it("forces full reindex for stale identity without deleting the prior cursor", async () => {
		mkdirSync(join(minsyncWorkspace, ".minsync"), { recursive: true });
		writeFileSync(minSyncConfigPath(minsyncWorkspace), "[vectorstore.options]\ndimension = 1024\n");
		writeFileSync(join(minsyncWorkspace, ".minsync", "cursor.json"), "{}");
		writeFileSync(
			join(minsyncWorkspace, ".minsync", "autorag-embedding-identity.json"),
			JSON.stringify({ provider: "old" }),
		);
		writeFakeMinSync(JSON.stringify({ results: [] }));
		await new MinSyncClient({ binaryPath: minsyncBinary, workspacePath: minsyncWorkspace }).sync();
		const syncCall = loggedCalls()
			.map((line) => JSON.parse(line))
			.find((call) => call.args[0] === "sync");
		expect(syncCall.args).toEqual(["sync", "--full", "--format", "json", "--progress", "jsonl"]);
		expect(existsSync(join(minsyncWorkspace, ".minsync", "cursor.json"))).toBe(true);
	});
});

describe("Qwen3 query instruction in MinSync config", () => {
	const QWEN3_QUERY_PREFIX =
		"Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:";

	type Toml = Record<string, Record<string, unknown>>;
	const readConfig = (): Toml => parse(readFileSync(minSyncConfigPath(minsyncWorkspace), "utf8")) as Toml;
	const readIdentity = () =>
		JSON.parse(readFileSync(join(minsyncWorkspace, ".minsync", "autorag-embedding-identity.json"), "utf8"));
	const syncCalls = () =>
		loggedCalls()
			.map((line) => JSON.parse(line))
			.filter((call) => call.args[0] === "sync");
	const client = (embedder?: MinSyncEmbedderConfig) =>
		new MinSyncClient({
			binaryPath: minsyncBinary,
			workspacePath: minsyncWorkspace,
			...(embedder === undefined ? {} : { embedder }),
		});

	it("defaults the native Qwen3 embedder to the model card's query instruction", async () => {
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const result = await client({ id: "native:Qwen/Qwen3-Embedding-0.6B", dimension: 1024 }).sync();
		expect(result.ok).toBe(true);
		expect(readConfig().embedder?.query_prefix).toBe(QWEN3_QUERY_PREFIX);
		expect(readConfig().embedder?.passage_prefix).toBeUndefined();
		expect(readIdentity().queryPrefix).toBe(QWEN3_QUERY_PREFIX);
	});

	it("defaults to EmbeddingGemma 2 retrieval prompts when no embedder is configured at all", async () => {
		writeFakeMinSync(JSON.stringify({ results: [] }));
		await client().sync();
		expect(readConfig().embedder?.query_prefix).toBe("task: search result | query: ");
		expect(readConfig().embedder?.passage_prefix).toBe("title: none | text: ");
	});

	it("lets an operator-set empty queryPrefix win", async () => {
		writeFakeMinSync(JSON.stringify({ results: [] }));
		await client({ id: "native:Qwen/Qwen3-Embedding-0.6B", dimension: 1024, queryPrefix: "" }).sync();
		expect(readConfig().embedder?.query_prefix).toBe("");
		expect(readIdentity().queryPrefix).toBe("");
	});

	it("lets an operator-set custom queryPrefix win", async () => {
		writeFakeMinSync(JSON.stringify({ results: [] }));
		await client({ id: "native:Qwen/Qwen3-Embedding-0.6B", queryPrefix: "Instruct: custom\nQuery:" }).sync();
		expect(readConfig().embedder?.query_prefix).toBe("Instruct: custom\nQuery:");
	});

	it("does not add the Qwen3 instruction to another native model", async () => {
		writeFakeMinSync(JSON.stringify({ results: [] }));
		await client({ id: "native:BAAI/bge-small-en-v1.5", dimension: 384 }).sync();
		expect(readConfig().embedder?.query_prefix).toBeUndefined();
		expect(readIdentity().queryPrefix).toBe("");
	});

	it("does not re-embed stored documents when only the query prefix changes", async () => {
		writeFakeMinSync(JSON.stringify({ results: [] }));
		// Index built before the instruction existed: empty query prefix.
		await client({ id: "native:Qwen/Qwen3-Embedding-0.6B", dimension: 1024, queryPrefix: "" }).sync();
		expect(syncCalls().at(-1).args).toEqual(["sync", "--full", "--format", "json", "--progress", "jsonl"]);
		// Same documents, new default query prefix: incremental, not --full.
		const result = await client({ id: "native:Qwen/Qwen3-Embedding-0.6B", dimension: 1024 }).sync();
		expect(result.ok).toBe(true);
		expect(syncCalls().at(-1).args).toEqual(["sync", "--format", "json", "--progress", "jsonl"]);
		expect(readIdentity().queryPrefix).toBe(QWEN3_QUERY_PREFIX);
		expect(result.diagnostic).toBeUndefined();
	});

	it("still re-embeds documents when the passage prefix changes", async () => {
		writeFakeMinSync(JSON.stringify({ results: [] }));
		await client({ id: "native:Qwen/Qwen3-Embedding-0.6B", dimension: 1024, passagePrefix: "" }).sync();
		await client({ id: "native:Qwen/Qwen3-Embedding-0.6B", dimension: 1024, passagePrefix: "passage: " }).sync();
		expect(syncCalls().at(-1).args).toEqual(["sync", "--full", "--format", "json", "--progress", "jsonl"]);
	});
});

describe("rewriteEmbedderConfig", () => {
	it("returns false when config.toml does not exist", () => {
		expect(rewriteEmbedderConfig(minsyncWorkspace, { id: "test-embedder" })).toBe(false);
	});

	it("only writes fields present on the embedder config", () => {
		const minsyncConfigDir = join(minsyncWorkspace, ".minsync");
		mkdirSync(minsyncConfigDir, { recursive: true });
		writeFileSync(
			minSyncConfigPath(minsyncWorkspace),
			`[embedder]
id = "old-id"
base_url = "https://old.example.com"

[vectorstore]
[vectorstore.options]
dimension = 1536
`,
		);

		rewriteEmbedderConfig(minsyncWorkspace, { id: "new-id" });

		const rewritten = parse(readFileSync(minSyncConfigPath(minsyncWorkspace), "utf8")) as Record<
			string,
			Record<string, unknown>
		>;
		expect(rewritten.embedder?.id).toBe("new-id");
		expect(rewritten.embedder?.base_url).toBe("https://old.example.com");
		expect((rewritten.vectorstore?.options as { dimension?: number } | undefined)?.dimension).toBe(1536);
	});

	it("writes the managed file-size limit into [sync] and leaves the rest of it alone", () => {
		mkdirSync(join(minsyncWorkspace, ".minsync"), { recursive: true });
		writeFileSync(
			minSyncConfigPath(minsyncWorkspace),
			`[embedder]
id = "native-multimodal:google/embeddinggemma-2"

[sync]
batch_files = 7
max_file_bytes = 67108864
`,
		);

		rewriteEmbedderConfig(
			minsyncWorkspace,
			{ id: "native-multimodal:google/embeddinggemma-2" },
			{ maxFileBytes: 2147483648 },
		);

		const rewritten = parse(readFileSync(minSyncConfigPath(minsyncWorkspace), "utf8")) as Record<
			string,
			Record<string, unknown>
		>;
		expect(rewritten.sync?.max_file_bytes).toBe(2147483648);
		expect(rewritten.sync?.batch_files).toBe(7);

		// Not asked for: the section is left as it is, and is not created.
		rewriteEmbedderConfig(minsyncWorkspace, { id: "native-multimodal:google/embeddinggemma-2" }, {});
		const again = parse(readFileSync(minSyncConfigPath(minsyncWorkspace), "utf8")) as Record<
			string,
			Record<string, unknown>
		>;
		expect(again.sync?.max_file_bytes).toBe(2147483648);
	});

	it("strips base_url and prefixes when switching to native embedding", () => {
		mkdirSync(join(minsyncWorkspace, ".minsync"), { recursive: true });
		writeFileSync(
			minSyncConfigPath(minsyncWorkspace),
			`[embedder]
id = "tei:google/embeddinggemma-300m"
base_url = "http://127.0.0.1:8080"
query_prefix = "task: search result | query: "
passage_prefix = "title: none | text: "

[vectorstore.options]
dimension = 768
`,
		);

		rewriteEmbedderConfig(minsyncWorkspace, { id: "native:Qwen/Qwen3-Embedding-0.6B", dimension: 1024 });

		const rewritten = parse(readFileSync(minSyncConfigPath(minsyncWorkspace), "utf8")) as Record<
			string,
			Record<string, unknown>
		>;
		expect(rewritten.embedder?.id).toBe("native:Qwen/Qwen3-Embedding-0.6B");
		expect(rewritten.embedder?.base_url).toBeUndefined();
		expect(rewritten.embedder?.query_prefix).toBeUndefined();
		expect(rewritten.embedder?.passage_prefix).toBeUndefined();
		expect((rewritten.vectorstore?.options as { dimension?: number } | undefined)?.dimension).toBe(1024);
	});
});

describe("BM25-era MinSync workspace", () => {
	function callArgs(command: string): readonly string[] | undefined {
		return loggedCalls()
			.map((line) => JSON.parse(line) as { args: string[] })
			.find((call) => call.args[0] === command)?.args;
	}

	function method(): MinSyncVectorMethod {
		return new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
	}

	it("drops a BM25-era [lexical] table so MinSync 0.6 can migrate the index in place", async () => {
		const dir = join(minsyncWorkspace, ".minsync");
		mkdirSync(dir, { recursive: true });
		writeFileSync(
			minSyncConfigPath(minsyncWorkspace),
			'[embedder]\nid = "kept"\n\n[lexical]\nlanguage = "multilingual"\n',
		);
		writeFileSync(join(dir, "cursor.json"), "{}");
		writeFakeMinSync(JSON.stringify({ results: [] }));

		const result = await method().sync();

		expect(result).toMatchObject({ ok: true });
		expect(callArgs("init")).toBeUndefined();
		const rewritten = parse(readFileSync(minSyncConfigPath(minsyncWorkspace), "utf8")) as Record<string, unknown>;
		expect(rewritten.lexical).toBeUndefined();
	});
});

describe("sparse-only MinSync workspace", () => {
	const sparseOnly = { id: "none" } as const;

	function calls(): { args: string[] }[] {
		return loggedCalls().map((line) => JSON.parse(line) as { args: string[] });
	}

	function writeDenseWorkspace(): void {
		const dir = join(minsyncWorkspace, ".minsync");
		mkdirSync(dir, { recursive: true });
		writeFileSync(
			minSyncConfigPath(minsyncWorkspace),
			'[embedder]\nid = "native:Qwen/Qwen3-Embedding-0.6B"\n\n[vectorstore.options]\ndimension = 1024\n',
		);
		writeFileSync(join(dir, "cursor.json"), "{}");
		writeFileSync(join(dir, "autorag-embedding-identity.json"), "{}");
	}

	it("re-initializes a dense workspace as sparse-only and rebuilds it in full", async () => {
		writeDenseWorkspace();
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
			embedder: sparseOnly,
		});

		const result = await method.sync();

		expect(result).toMatchObject({ ok: true });
		expect(calls().find((call) => call.args[0] === "init")?.args).toEqual([
			"init",
			"--format",
			"json",
			"--force",
			"--embedder",
			"none",
		]);
		expect(calls().find((call) => call.args[0] === "sync")?.args).toContain("--full");
		const rewritten = parse(readFileSync(minSyncConfigPath(minsyncWorkspace), "utf8")) as {
			embedder?: { id?: string };
			vectorstore?: { options?: { dimension?: number } };
		};
		expect(rewritten.embedder?.id).toBe("none");
		// A leftover 1024 would make MinSync refuse the sparse-only store.
		expect(rewritten.vectorstore?.options?.dimension).not.toBe(1024);
		expect(existsSync(join(minsyncWorkspace, ".minsync", "autorag-embedding-identity.json"))).toBe(false);
	});

	it("re-initializes a sparse-only workspace when a dense embedder is configured again", async () => {
		const dir = join(minsyncWorkspace, ".minsync");
		mkdirSync(dir, { recursive: true });
		writeFileSync(minSyncConfigPath(minsyncWorkspace), '[embedder]\nid = "none"\n');
		writeFileSync(join(dir, "cursor.json"), "{}");
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });

		await method.sync();

		expect(calls().find((call) => call.args[0] === "init")?.args).toContain("--force");
		expect(calls().find((call) => call.args[0] === "sync")?.args).toContain("--full");
	});

	it("leaves an already sparse-only workspace alone and syncs it incrementally", async () => {
		const dir = join(minsyncWorkspace, ".minsync");
		mkdirSync(dir, { recursive: true });
		writeFileSync(minSyncConfigPath(minsyncWorkspace), '[embedder]\nid = "none"\n');
		writeFileSync(join(dir, "cursor.json"), "{}");
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
			embedder: sparseOnly,
		});

		await method.sync();

		expect(calls().some((call) => call.args[0] === "init")).toBe(false);
		expect(calls().find((call) => call.args[0] === "sync")?.args).not.toContain("--full");
	});

	it("answers the hybrid method with sparse retrieval, not a degraded fallback", async () => {
		writeFakeMinSync(
			JSON.stringify({ results: [{ path: "files/docs/policy.txt.md", score: 3.1, text: "Sparse hit." }] }),
		);
		const hybrid = new MinSyncHybridMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
			embedder: sparseOnly,
		});
		const events: RetrievalFallbackEvent[] = [];

		const results = await hybrid.retrieve("renewal", { topK: 2, onFallback: (event) => events.push(event) });

		expect(results.map((result) => result.content)).toEqual(["Sparse hit."]);
		expect(events).toEqual([]);
		expect(
			calls()
				.filter((call) => call.args[0] === "query")
				.map((call) => call.args[4]),
		).toEqual(["sparse"]);
		expect(hybrid.describe()).toMatchObject({ name: "hybrid", type: "sparse" });
		expect(hybrid.describe().capabilities).not.toContain("semantic");
	});
});

describe("MinSync version floor", () => {
	const originalPath = process.env.PATH;

	afterEach(() => {
		process.env.PATH = originalPath;
	});

	function versionedBinary(directory: string, version: string): string {
		mkdirSync(directory, { recursive: true });
		const path = join(directory, "minsync");
		writeFileSync(
			path,
			`#!${process.execPath}\nif (process.argv[2] === "--version") { console.log("minsync ${version}"); process.exit(0); }\nprocess.exit(0);\n`,
		);
		chmodSync(path, 0o755);
		return path;
	}

	it("skips a PATH minsync older than the floor for a newer one later on PATH", async () => {
		const old = versionedBinary(join(root, "old-bin"), "0.5.1");
		const current = versionedBinary(join(root, "new-bin"), MINSYNC_MIN_VERSION);
		process.env.PATH = [dirname(old), dirname(current)].join(delimiter);

		await expect(resolveMinSyncBinary({ root, install: false })).resolves.toBe(current);
	});

	it("treats 0.7.10 as outdated: it predates incremental LSM sparse and 1-header-per-chunk tables", async () => {
		const outdated = versionedBinary(join(root, "outdated-bin"), "0.7.10");
		const current = versionedBinary(join(root, "current-bin"), "0.8.3");
		process.env.PATH = [dirname(outdated), dirname(current)].join(delimiter);

		await expect(resolveMinSyncBinary({ root, install: false })).resolves.toBe(current);
		expect(MINSYNC_VERSION).toBe("0.8.3");
	});

	it("refuses an outdated binary instead of running it, naming its version", async () => {
		const old = versionedBinary(join(root, "old-bin"), "0.5.1");
		process.env.PATH = dirname(old);

		const resolved = resolveMinSyncBinary({ root, install: false });

		await expect(resolved).rejects.toBeInstanceOf(MinSyncRequiredError);
		await expect(resolved).rejects.toThrow(`0.5.1 at ${old}`);
	});

	it("replaces an outdated cached binary through the installer", async () => {
		process.env.PATH = [join(root, "empty-path"), dirname(process.execPath)].join(delimiter);
		const cached = versionedBinary(join(root, ".autorag", "bin"), "0.5.1");
		const installs: string[] = [];

		const resolved = await resolveMinSyncBinary({
			root,
			installer: {
				cargoInstaller: async (destination) => {
					installs.push(destination);
					writeFakeMinSync(JSON.stringify({ results: [] }));
					copyFileSync(minsyncBinary, destination);
					chmodSync(destination, 0o755);
					return { binaryPath: destination, version: MINSYNC_VERSION };
				},
			},
		});

		expect(installs).toEqual([cached]);
		expect(resolved).toBe(cached);
	});

	it("uses a binary whose --version is not a MinSync version line (custom build)", async () => {
		writeFakeMinSync(JSON.stringify({ results: [] }));
		const custom = join(root, "custom-bin", "minsync");
		mkdirSync(dirname(custom), { recursive: true });
		copyFileSync(minsyncBinary, custom);
		chmodSync(custom, 0o755);
		process.env.PATH = dirname(custom);

		await expect(resolveMinSyncBinary({ root, install: false })).resolves.toBe(custom);
	});
});
