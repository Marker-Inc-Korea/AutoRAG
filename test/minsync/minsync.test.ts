import {
	chmodSync,
	copyFileSync,
	existsSync,
	lstatSync,
	mkdirSync,
	mkdtempSync,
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
import { createChangedSourceReader } from "../../src/mirror/changed-source.ts";
import type { ParsedMirrorEntry } from "../../src/mirror/index-store.ts";
import { writePagesSidecar } from "../../src/mirror/pages-sidecar.ts";
import { parsedOutputPath } from "../../src/mirror/paths.ts";
import { createDefaultParserRegistry } from "../../src/parser/defaults.ts";
import type { ParsedPages } from "../../src/parser/pages.ts";
import { normalizeMarkdown } from "../../src/parser/text.ts";
import { RetrievalEngine } from "../../src/retrieval/engine.ts";
import { ParallelRetriever } from "../../src/retrieval/merger.ts";
import { RecordCut } from "../../src/retrieval/record-cut.ts";
import type {
	RetrievalFallbackEvent,
	RetrievalSourceChangedEvent,
	RetrievalSourceMissingEvent,
} from "../../src/retrieval/types.ts";
import { createDocxFixture } from "../fixtures/document-formats.ts";
import { createMultiPagePdfBuffer } from "../fixtures/minimal-pdf.ts";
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
				sourceMtimeNs: 1_000_000,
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

	it("stops a running query when its retrieval signal aborts", async () => {
		// A steer aborts the baseline prefetch's MinSync query: the process must
		// stop and free the workspace instead of running to completion. The fake
		// query announces itself, then never finishes on its own.
		const startedMarker = join(root, "query-started");
		writeFileSync(
			minsyncBinary,
			`#!/usr/bin/env node
import { writeFileSync } from "node:fs";
import { createRequire } from "node:module";
if (process.argv[2] === "stage") {
  createRequire(import.meta.url)(${JSON.stringify(fakeMinSyncStageSimulatorPath)}).runStage({ stateDir: process.argv[process.argv.indexOf("--state-dir") + 1] });
} else
if (process.argv[2] === "query") {
  writeFileSync(${JSON.stringify(startedMarker)}, "");
  setInterval(() => {}, 1 << 30);
} else {
  process.exit(2);
}
`,
		);
		chmodSync(minsyncBinary, 0o755);
		const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const controller = new AbortController();

		const query = method.retrieve("renewal cancellation", { topK: 2, signal: controller.signal });
		// Spawning node is slow under a loaded parallel suite: wait on the marker, not the 1s default.
		await vi.waitFor(() => expect(existsSync(startedMarker)).toBe(true), { timeout: 15_000 });
		controller.abort();

		await expect(query).rejects.toThrow(/aborted/i);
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
					sourceMtimeNs: 1_000_000,
					sourceSizeBytes: 17,
					updatedAt: "2026-01-01T00:00:00.000Z",
				},
				"/docs/policy.txt": {
					virtualPath: "/docs/policy.txt",
					sourcePath: join(source, "policy.txt"),
					outputPath: parsedOutput,
					parserName: "plain-text",
					sourceMtimeNs: 1_000_000,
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
					sourceMtimeNs: 1_000_000,
					sourceSizeBytes: 17,
					updatedAt: "2026-01-01T00:00:00.000Z",
				},
				"/docs/policy.txt": {
					virtualPath: "/docs/policy.txt",
					sourcePath: join(source, "policy.txt"),
					outputPath: parsedOutput,
					parserName: "plain-text",
					sourceMtimeNs: 2_000_000,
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
					sourceMtimeNs: 1_000_000,
					sourceSizeBytes: 19,
					updatedAt: "2026-01-01T00:00:00.000Z",
				},
				"/docs/policy.txt": {
					virtualPath: "/docs/policy.txt",
					sourcePath: join(source, "policy.txt"),
					outputPath: parsedOutput,
					parserName: "plain-text",
					sourceMtimeNs: 1_000_000,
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
					sourceMtimeNs: 2_000_000,
					sourceSizeBytes: 18,
					updatedAt: "2026-01-02T00:00:00.000Z",
				},
				"/docs/policy.txt": {
					virtualPath: "/docs/policy.txt",
					sourcePath: join(source, "policy.txt"),
					outputPath: parsedOutput,
					parserName: "plain-text",
					sourceMtimeNs: 1_000_000,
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
					sourceMtimeNs: 1_000_000,
					sourceSizeBytes: 18,
					updatedAt: "2026-01-01T00:00:00.000Z",
				},
				"/docs/receipt #2832-1476.txt": {
					virtualPath: "/docs/receipt #2832-1476.txt",
					sourcePath: join(source, "receipt #2832-1476.txt"),
					outputPath: receiptOutput,
					parserName: "plain-text",
					sourceMtimeNs: 1_000_000,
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
								sourceMtimeNs: 1_000_000,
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
						sourceMtimeNs: 2_000_000,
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
						sourceMtimeNs: 2_000_000,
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
						sourceMtimeNs: 2_000_000,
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
				sourceMtimeNs: 2_000_000,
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
						sourceMtimeNs: 2_000_000,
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
					sourceMtimeNs: 2_000_000,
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
				sourceMtimeNs: 1_000_000,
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
							sourceMtimeNs: 1_000_000,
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

	it("serializes parallel retrievals that share one MinSync workspace", async () => {
		// MinSync allows a single operation per workspace: a second concurrent
		// operation fails with "another sync is in progress". AutoRAG registers the
		// vector and hybrid methods, and the retriever runs them in parallel.
		writeFileSync(
			minsyncBinary,
			`#!/usr/bin/env node
import { closeSync, mkdirSync, openSync, unlinkSync } from "node:fs";
import { dirname, join } from "node:path";
import { createRequire } from "node:module";
if (process.argv[2] === "stage") {
  createRequire(import.meta.url)(${JSON.stringify(fakeMinSyncStageSimulatorPath)}).runStage({ stateDir: process.argv[process.argv.indexOf("--state-dir") + 1] });
} else {

const lock = join(process.cwd(), ".minsync", "lock");
mkdirSync(dirname(lock), { recursive: true });
let fd;
try {
  fd = openSync(lock, "wx");
} catch (error) {
  if (error.code === "EEXIST") {
    console.error("another sync is in progress");
    process.exit(2);
  }
  throw error;
}
closeSync(fd);
await new Promise((resolve) => setTimeout(resolve, 120));
unlinkSync(lock);
console.log(JSON.stringify({ results: [{ path: ${JSON.stringify(parsedOutput)}, score: 0.9, text: "Parsed renewal policy with cancellation terms." }] }));
process.exit(0);
}
`,
		);
		chmodSync(minsyncBinary, 0o755);
		const vector = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const hybrid = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
			mode: "hybrid",
		});

		const [semantic, hybridResults] = await Promise.all([
			vector.retrieve("renewal cancellation", { topK: 2 }),
			hybrid.retrieve("renewal cancellation", { topK: 2 }),
		]);

		expect(semantic).toHaveLength(1);
		expect(hybridResults).toHaveLength(1);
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

	/**
	 * A fake MinSync that behaves like the real one around a first sync: `sync` first does its preparation (`prepMs`, during which
	 * there is no `txn.json`), then opens its transaction unless one is already there (an interrupted run's), works for `syncMs`, and
	 * writes `cursor.json` when it ends. `query` records itself as a file while it runs, so the peak count of queries at one moment
	 * is the number of files seen at once, with no read-modify-write between processes.
	 */
	function writeFirstSyncFake(opts: { prepMs?: number; syncMs: number; queryMs?: number }): {
		/** The most `minsync query` processes alive at one moment. */
		readonly overlap: () => number;
		/** For each `minsync sync` that started: how many queries were running at that moment. */
		readonly queriesAliveAtSyncStart: () => number[];
	} {
		const liveDir = join(root, "live-queries");
		const peakLog = join(root, "peak-queries.log");
		const syncSawLog = join(root, "sync-saw-queries.log");
		const started = join(root, "sync-started");
		writeFileSync(
			minsyncBinary,
			`#!/usr/bin/env node
import { appendFileSync, existsSync, mkdirSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { createRequire } from "node:module";
const args = process.argv.slice(2);
const state = join(process.cwd(), ".minsync");
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
if (args[0] === "stage") { createRequire(import.meta.url)(${JSON.stringify(fakeMinSyncStageSimulatorPath)}).runStage({stateDir: args[args.indexOf("--state-dir") + 1]}); } else {
if (args[0] === "init") { mkdirSync(state, { recursive: true }); writeFileSync(join(state, "config.toml"), "[embedder]\\nid = \\"openai\\"\\n"); console.log(JSON.stringify({ initialized: true })); process.exit(0); }
if (args[0] === "check") { console.log(JSON.stringify({ vectorstore_ok: true, embedder_ok: true })); process.exit(0); }
if (args[0] === "sync") {
  mkdirSync(${JSON.stringify(liveDir)}, { recursive: true });
  appendFileSync(${JSON.stringify(syncSawLog)}, readdirSync(${JSON.stringify(liveDir)}).length + "\\n");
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
  mkdirSync(${JSON.stringify(liveDir)}, { recursive: true });
  const mine = join(${JSON.stringify(liveDir)}, String(process.pid));
  writeFileSync(mine, "1");
  appendFileSync(${JSON.stringify(peakLog)}, readdirSync(${JSON.stringify(liveDir)}).length + "\\n");
  await wait(${opts.queryMs ?? 0});
  rmSync(mine);
  console.log(JSON.stringify({ results: [] }));
  process.exit(0);
}
process.exit(2);
}
`,
		);
		chmodSync(minsyncBinary, 0o755);
		const lines = (file: string): number[] =>
			existsSync(file)
				? readFileSync(file, "utf8")
						.split("\n")
						.filter((line) => line.trim() !== "")
						.map(Number)
				: [];
		return {
			overlap: () => Math.max(0, ...lines(peakLog)),
			queriesAliveAtSyncStart: () => lines(syncSawLog),
		};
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

	it("runs the queries of a first sync one at a time, not all at once", async () => {
		const fake = writeFirstSyncFake({ syncMs: 1_200, queryMs: 150 });
		const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const refresh = method.sync();
		await untilFirstSyncOpened();

		await Promise.all([1, 2, 3].map((n) => method.retrieve(`renewal cancellation ${n}`, { topK: 1 })));
		await refresh;
		expect(fake.overlap()).toBe(1);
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

	it("never runs a normal sync under a query that was queued beside the first sync", async () => {
		const fake = writeFirstSyncFake({ syncMs: 300, queryMs: 500 });
		const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const first = method.sync();
		await untilFirstSyncOpened();
		// Two queries beside the first sync: the second waits behind the first, and the first sync ends while it waits.
		const settled = Promise.allSettled([
			method.retrieve("renewal one", { topK: 1 }),
			method.retrieve("renewal two", { topK: 1 }),
		]);
		await first;
		// A refresh of the now built index starts at once, while the second query is still queued or running.
		const later = method.sync();
		const [one, two] = await settled;
		await later;
		expect(one?.status).toBe("fulfilled");
		// The second query either ran before the later sync began or was refused: never beside it.
		expect(
			two?.status === "fulfilled" ||
				String((two as PromiseRejectedResult).reason).includes("another sync is in progress"),
		).toBe(true);
		// Both syncs started with no query running: the later one waited for the queries instead of starting under them.
		expect(fake.queriesAliveAtSyncStart()).toEqual([0, 0]);
		expect(fake.overlap()).toBeLessThanOrEqual(1);
	});

	it("makes a query with no sync pending wait for the queries still running from the first sync", async () => {
		const fake = writeFirstSyncFake({ syncMs: 200, queryMs: 600 });
		const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const first = method.sync();
		await untilFirstSyncOpened();
		const beside = method.retrieve("renewal beside", { topK: 1 });
		await first;
		// The first sync is over and no sync is pending, but the first query is still running.
		await expect(method.retrieve("renewal after", { topK: 1 })).resolves.toEqual([]);
		await beside;
		expect(fake.overlap()).toBe(1);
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

	it("lets a queued query run beside a normal sync of a built index, which still waits for the query before it starts", async () => {
		const fake = writeFirstSyncFake({ syncMs: 250, queryMs: 700 });
		const method = new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });
		const first = method.sync();
		await untilFirstSyncOpened();
		// Query one runs for a while beside the first sync; query two waits behind it.
		const one = method.retrieve("renewal one", { topK: 1 });
		const two = method.retrieve("renewal two", { topK: 1 });
		const settledTwo = Promise.allSettled([two]);
		await first;
		// The normal sync is registered while query two is still queued. It is a sync of a built index, so query two may run beside it,
		// but the sync itself holds its turn until every queued query is done and never starts under one.
		const later = method.sync();
		await one;
		const [outcomeTwo] = await settledTwo;
		await later;
		expect(outcomeTwo?.status).toBe("fulfilled");
		expect(fake.queriesAliveAtSyncStart()).toEqual([0, 0]);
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

	it("treats 0.7.8 as outdated: it predates the audio and video time windows", async () => {
		const windowless = versionedBinary(join(root, "windowless-bin"), "0.7.8");
		const windowing = versionedBinary(join(root, "windowing-bin"), "0.7.9");
		process.env.PATH = [dirname(windowless), dirname(windowing)].join(delimiter);

		await expect(resolveMinSyncBinary({ root, install: false })).resolves.toBe(windowing);
		expect(MINSYNC_VERSION).toBe("0.7.9");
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

describe("hits whose source file changed since the index", () => {
	const INDEXED = ["# Launch plan", "- Launch date is December 23.", "- Owner: Kim", "", "## Notes", "- Budget 120"];
	let planSource: string;
	let planOutput: string;

	const indexedEntry = (
		virtualPath: string,
		sourcePath: string,
		outputPath: string,
		parserName = "plain-text",
	): ParsedMirrorEntry => {
		const info = statSync(sourcePath, { bigint: true });
		return {
			virtualPath,
			sourcePath,
			outputPath,
			parserName,
			sourceMtimeNs: Number(info.mtimeNs),
			sourceSizeBytes: Number(info.size),
			updatedAt: "2026-01-01T00:00:00.000Z",
		};
	};

	const rewriteSource = (lines: readonly string[]): void => {
		writeFileSync(planSource, `${lines.join("\n")}\n`);
		const later = new Date(Date.now() + 5_000);
		utimesSync(planSource, later, later);
	};

	const planMethod = (): MinSyncVectorMethod =>
		new MinSyncVectorMethod({ binaryPath: minsyncBinary, root, workspacePath: minsyncWorkspace });

	beforeEach(async () => {
		planSource = join(source, "plan.md");
		planOutput = parsedOutputPath(root, "/docs/plan.md");
		writeFileSync(planSource, `${INDEXED.join("\n")}\n`);
		writeFileSync(planOutput, `${INDEXED.join("\n")}\n`);
		await seedMinSyncStage(root, {
			version: 1,
			entries: { "/docs/plan.md": indexedEntry("/docs/plan.md", planSource, planOutput) },
		});
		writeFakeMinSync(
			JSON.stringify({
				results: [
					{
						path: planOutput,
						score: 0.9,
						doc_id: "plan-1",
						heading_path: "files/docs/plan.md.md",
						text: "files/docs/plan.md.md\n# Launch plan\n- Launch date is December 23.\n- Owner: Kim",
					},
					{ path: planOutput, score: 0.5, doc_id: "plan-2", text: "## Notes\n- Budget 120" },
				],
			}),
		);
	});

	it("leaves hits alone while the source matches the index", async () => {
		const events: RetrievalSourceChangedEvent[] = [];

		const results = await planMethod().retrieve("launch", {
			topK: 2,
			onSourceChanged: (event) => events.push(event),
		});

		expect(results.map((result) => result.metadata.sourceChange)).toEqual([undefined, undefined]);
		expect(events).toEqual([]);
	});

	it("re-reads the passage of a changed text source and measures its lines on the current file", async () => {
		rewriteSource([
			"Updated on December 10.",
			"",
			...INDEXED.map((line) => line.replace("December 23", "December 30")),
		]);
		const events: RetrievalSourceChangedEvent[] = [];

		const results = await planMethod().retrieve("launch", {
			topK: 2,
			onSourceChanged: (event) => events.push(event),
		});

		const [edited, untouched] = results;
		expect(edited?.content).toBe("files/docs/plan.md.md\n# Launch plan\n- Launch date is December 30.\n- Owner: Kim");
		expect(edited?.metadata).toMatchObject({
			sourceChange: "reread",
			lineNumber: 3,
			lineEnd: 5,
			section: "Launch plan",
			sourceMtimeMs: Math.floor(Number(statSync(planSource, { bigint: true }).mtimeNs) / 1_000_000),
		});
		expect(untouched?.content).toBe("## Notes\n- Budget 120");
		expect(untouched?.metadata).toMatchObject({
			sourceChange: "unchanged",
			lineNumber: 7,
			lineEnd: 8,
			section: "Notes",
		});
		expect(events).toHaveLength(1);
		expect(events[0]?.changed.map((entry) => [entry.virtualPath, entry.outcome])).toEqual([
			["/docs/plan.md", "reread"],
			["/docs/plan.md", "unchanged"],
		]);
	});

	it("drops a hit whose passage is no longer in the source", async () => {
		rewriteSource(INDEXED.slice(0, 3));
		const events: RetrievalSourceChangedEvent[] = [];

		const results = await planMethod().retrieve("launch", {
			topK: 2,
			onSourceChanged: (event) => events.push(event),
		});

		expect(results.map((result) => result.metadata.minsyncChunkId)).toEqual(["minsync:/docs/plan.md:plan-1"]);
		expect(events[0]?.changed.map((entry) => entry.outcome)).toEqual(["unchanged", "removed"]);
	});

	it("keeps the indexed text and marks the hit for a source under a cloud root", async () => {
		rewriteSource(INDEXED.map((line) => line.replace("December 23", "December 30")));
		const method = new MinSyncVectorMethod({
			binaryPath: minsyncBinary,
			root,
			workspacePath: minsyncWorkspace,
			changedSources: createChangedSourceReader({
				cloudRoots: async () => [{ path: source, kind: "file-provider" }],
			}),
		});
		const events: RetrievalSourceChangedEvent[] = [];

		const results = await method.retrieve("launch", { topK: 1, onSourceChanged: (event) => events.push(event) });

		expect(results[0]?.content).toBe(
			"files/docs/plan.md.md\n# Launch plan\n- Launch date is December 23.\n- Owner: Kim",
		);
		expect(results[0]?.metadata).toMatchObject({ sourceChange: "kept", lineNumber: 1, lineEnd: 3 });
		expect(events[0]?.changed).toEqual([
			{
				virtualPath: "/docs/plan.md",
				sourcePath: realpathSync(planSource),
				outcome: "kept",
				reason: "cloud-source",
			},
		]);
	});

	it("keeps the indexed text when the lines now in the passage's place are too long to stand in for it", async () => {
		const replacement = Array.from({ length: 400 }, (_, index) => `- Rewritten clause ${index} of the launch plan.`);
		rewriteSource([...replacement, "", "## Notes", "- Budget 120"]);
		const events: RetrievalSourceChangedEvent[] = [];

		const results = await planMethod().retrieve("launch", {
			topK: 1,
			onSourceChanged: (event) => events.push(event),
		});

		expect(results[0]?.content).toBe(
			"files/docs/plan.md.md\n# Launch plan\n- Launch date is December 23.\n- Owner: Kim",
		);
		expect(results[0]?.metadata.sourceChange).toBe("kept");
		expect(events[0]?.changed.map((entry) => [entry.outcome, entry.reason])).toEqual([["kept", "unlocated"]]);
	});

	it("keeps the indexed text when the source was indexed by a different parser", async () => {
		await seedMinSyncStage(root, {
			version: 1,
			entries: { "/docs/plan.md": indexedEntry("/docs/plan.md", planSource, planOutput, "kordoc") },
		});
		rewriteSource(INDEXED.map((line) => line.replace("December 23", "December 30")));
		const events: RetrievalSourceChangedEvent[] = [];

		const results = await planMethod().retrieve("launch", {
			topK: 1,
			onSourceChanged: (event) => events.push(event),
		});

		expect(results[0]?.metadata.sourceChange).toBe("kept");
		expect(events[0]?.changed.map((entry) => entry.reason)).toEqual(["parser-changed"]);
	});

	describe("document formats", () => {
		const parseMirror = async (virtualPath: string, sourcePath: string, outputPath: string): Promise<string> => {
			const parser = createDefaultParserRegistry().getForVirtualPath(virtualPath);
			if (parser === undefined) throw new Error(`no parser for ${virtualPath}`);
			const parsed = await parser.parse({ virtualPath, sourcePath, bytes: readFileSync(sourcePath) });
			const markdown = normalizeMarkdown(parsed.markdown);
			writeFileSync(outputPath, markdown);
			writePagesSidecar(outputPath, markdown, parsed.pages);
			return markdown;
		};

		const indexDocument = async (name: string, parserName: string, bytes: Uint8Array, marker: string) => {
			const sourcePath = join(source, name);
			const virtualPath = `/docs/${name}`;
			const outputPath = parsedOutputPath(root, virtualPath);
			writeFileSync(sourcePath, bytes);
			const markdown = await parseMirror(virtualPath, sourcePath, outputPath);
			await seedMinSyncStage(root, {
				version: 1,
				entries: { [virtualPath]: indexedEntry(virtualPath, sourcePath, outputPath, parserName) },
			});
			const text = markdown.split("\n").find((line) => line.includes(marker));
			if (text === undefined) throw new Error(`${marker} is not in the parsed ${name}`);
			writeFakeMinSync(JSON.stringify({ results: [{ path: outputPath, score: 0.9, doc_id: "doc-1", text }] }));
			return { sourcePath, outputPath, text };
		};

		const edit = (sourcePath: string, bytes: Uint8Array): void => {
			writeFileSync(sourcePath, bytes);
			const later = new Date(Date.now() + 5_000);
			utimesSync(sourcePath, later, later);
		};

		it("replaces the hit of an edited DOCX with the passage parsed from the current file", async () => {
			const { sourcePath, outputPath } = await indexDocument(
				"sla.docx",
				"kordoc",
				await createDocxFixture("Escalation ticket code SLA-4409-OPS"),
				"SLA-4409-OPS",
			);
			const mirrorBefore = readFileSync(outputPath, "utf8");
			edit(sourcePath, await createDocxFixture("Escalation ticket code SLA-7755-OPS"));
			const events: RetrievalSourceChangedEvent[] = [];

			const results = await planMethod().retrieve("escalation", {
				topK: 1,
				onSourceChanged: (event) => events.push(event),
			});

			expect(results[0]?.content).toContain("SLA-7755-OPS");
			expect(results[0]?.content).not.toContain("SLA-4409-OPS");
			expect(results[0]?.metadata.sourceChange).toBe("reread");
			expect(events[0]?.changed.map((entry) => entry.outcome)).toEqual(["reread"]);
			expect(readFileSync(outputPath, "utf8")).toBe(mirrorBefore);
		});

		it("keeps an edited spreadsheet row hit to that row when a row is inserted above it", async () => {
			const rows = Array.from({ length: 12 }, (_, row) => `Staff ${row + 1},Team ${(row % 3) + 1}`);
			const { sourcePath } = await indexDocument(
				"staff.csv",
				"csv",
				Buffer.from(["name,team", ...rows].join("\n")),
				"Staff 9",
			);
			edit(sourcePath, Buffer.from(["name,team", "New hire,Team 9", ...rows].join("\n")));

			const results = await planMethod().retrieve("staff", { topK: 1 });

			expect(results[0]?.metadata.sourceChange).toBe("reread");
			expect(results[0]?.content.split("\n")).toHaveLength(1);
			expect(results[0]?.content).toContain("Staff 9");
			expect(results[0]?.metadata.lineNumber).toBe(results[0]?.metadata.lineEnd);
		});

		it("recomputes the page of a PDF passage when a page is added before it", async () => {
			const { sourcePath } = await indexDocument(
				"policy.pdf",
				"kordoc",
				createMultiPagePdfBuffer([["Refund Policy Overview"], ["Exception Code REF-7721-DIRECTOR"]]),
				"REF-7721-DIRECTOR",
			);
			const before = await planMethod().retrieve("exception", { topK: 1 });
			edit(
				sourcePath,
				createMultiPagePdfBuffer([
					["Refund Policy Overview"],
					["Notice added in December"],
					["Exception Code REF-7721-DIRECTOR"],
				]),
			);

			const after = await planMethod().retrieve("exception", { topK: 1 });

			expect(before[0]?.metadata).toMatchObject({ pageStart: 2, pageEnd: 2 });
			expect(after[0]?.metadata).toMatchObject({ sourceChange: "unchanged", pageStart: 3, pageEnd: 3 });
		});

		it("keeps the mirror text of a document while OCR is enabled and says why", async () => {
			const { sourcePath } = await indexDocument(
				"sla.docx",
				"kordoc",
				await createDocxFixture("Escalation ticket code SLA-4409-OPS"),
				"SLA-4409-OPS",
			);
			edit(sourcePath, await createDocxFixture("Escalation ticket code SLA-7755-OPS"));
			const changedSources = createChangedSourceReader({
				registry: createDefaultParserRegistry({ ocr: { enabled: true } }),
			});
			const events: RetrievalSourceChangedEvent[] = [];

			const results = await new MinSyncVectorMethod({
				binaryPath: minsyncBinary,
				root,
				workspacePath: minsyncWorkspace,
				changedSources,
			}).retrieve("escalation", { topK: 1, onSourceChanged: (event) => events.push(event) });

			expect(results[0]?.content).toContain("SLA-4409-OPS");
			expect(results[0]?.metadata.sourceChange).toBe("kept");
			expect(events[0]?.changed.map((entry) => [entry.outcome, entry.reason])).toEqual([["kept", "not-rereadable"]]);
		});
	});

	it("reports one retrieval-source-changed diagnostic through the shared retriever", async () => {
		rewriteSource(INDEXED.map((line) => line.replace("December 23", "December 30")));

		const { results, diagnostics } = await new ParallelRetriever().retrieveWithDiagnostics([planMethod()], "launch", {
			topK: 2,
		});

		expect(results.get("minsync")).toHaveLength(2);
		expect(diagnostics.map((diagnostic) => [diagnostic.code, diagnostic.severity])).toEqual([
			["retrieval-source-changed", "info"],
		]);
		expect(diagnostics[0]?.reason).toContain(realpathSync(planSource));
	});
});
