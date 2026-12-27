import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { resolveShellRunConcurrency } from "../../src/automation/dispatch.ts";
import { runLtr } from "../../src/cli/commands/ltr.ts";
import { acquireFileLock } from "../../src/filesystem/file-lock.ts";
import { RetrievalMemory } from "../../src/memory/memory.ts";
import {
	assertWorkspaceFreeDiskSpace,
	checkWorkspaceFreeDiskSpace,
	DEFAULT_MIN_FREE_DISK_BYTES,
} from "../../src/mirror/disk-space.ts";
import { MirrorWorkspaceError, syncParsedMirrors } from "../../src/mirror/sync.ts";
import { resolveVisualMirrorConcurrencyDefaults } from "../../src/mirror/visual-mirror.ts";
import { resolveDefaultAudioSegmentConcurrency } from "../../src/parser/audio-transcribe.ts";
import {
	IsolatedParseRunner,
	ParseWorkerReadError,
	resolveDefaultParseWorkerMaxHeapMb,
} from "../../src/parser/isolated.ts";
import { createDocxFixture } from "../fixtures/document-formats.ts";

const GIB = 1024 ** 3;
const MIB = 1024 ** 2;

let root: string;
const runners: IsolatedParseRunner[] = [];

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-lowspec-guard-"));
});

afterEach(async () => {
	await Promise.all(runners.splice(0).map((runner) => runner.close()));
	rmSync(root, { recursive: true, force: true });
});

describe("hardware-scaled concurrency and memory defaults", () => {
	it("scales visual, audio, shell, and parse worker defaults by RAM and CPU tier", () => {
		expect(resolveVisualMirrorConcurrencyDefaults(8 * GIB, 4)).toEqual({ page: 2, gate: 3, ocr: 1, file: 1 });
		expect(resolveVisualMirrorConcurrencyDefaults(16 * GIB, 8)).toEqual({ page: 4, gate: 6, ocr: 1, file: 2 });
		expect(resolveVisualMirrorConcurrencyDefaults(64 * GIB, 16)).toEqual({ page: 8, gate: 12, ocr: 2, file: 3 });

		expect(resolveDefaultAudioSegmentConcurrency(8 * GIB, 8)).toBe(1);
		expect(resolveDefaultAudioSegmentConcurrency(16 * GIB, 8)).toBe(2);
		expect(resolveDefaultAudioSegmentConcurrency(64 * GIB, 16)).toBe(3);

		expect(resolveDefaultParseWorkerMaxHeapMb(8 * GIB)).toBe(512);
		expect(resolveDefaultParseWorkerMaxHeapMb(16 * GIB)).toBe(1024);
		expect(resolveDefaultParseWorkerMaxHeapMb(64 * GIB)).toBe(1536);

		expect(resolveShellRunConcurrency(8 * GIB, 8)).toBe(2);
		expect(resolveShellRunConcurrency(32 * GIB, 4)).toBe(2);
		expect(resolveShellRunConcurrency(32 * GIB, 8)).toBe(4);
	});
});

describe("free disk space guard", () => {
	it("returns info and passes when free space meets threshold", async () => {
		const info = await checkWorkspaceFreeDiskSpace(root, 64 * MIB, async () => ({
			bavail: 100_000,
			bsize: 4096,
		}));
		expect(info).toEqual({ availableBytes: 100_000 * 4096, minFreeBytes: 64 * MIB });
		await expect(
			assertWorkspaceFreeDiskSpace(root, 64 * MIB, async () => ({ bavail: 100_000, bsize: 4096 })),
		).resolves.toBeUndefined();
	});

	it("throws ENOSPC when available space falls below minFreeBytes", async () => {
		await expect(
			assertWorkspaceFreeDiskSpace(root, DEFAULT_MIN_FREE_DISK_BYTES, async () => ({
				bavail: 1024,
				bsize: 4096,
			})),
		).rejects.toMatchObject({ code: "ENOSPC" });
	});

	it("fails open when statfs is unsupported", async () => {
		await expect(
			assertWorkspaceFreeDiskSpace(root, DEFAULT_MIN_FREE_DISK_BYTES, async () => {
				throw new Error("ENOTSUP");
			}),
		).resolves.toBeUndefined();
	});

	it("aborts syncParsedMirrors with MirrorWorkspaceError ENOSPC before writing mirrors", async () => {
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		writeFileSync(join(docs, "note.txt"), "hello world", "utf8");
		await expect(
			syncParsedMirrors({
				root,
				searchPaths: [docs],
				minFreeDiskBytes: Number.MAX_SAFE_INTEGER,
			}),
		).rejects.toSatisfy((error: unknown) => error instanceof MirrorWorkspaceError && error.code === "ENOSPC");
	});
});

describe("IsolatedParseRunner recycling, idle cleanup, and direct source read", () => {
	it("recycles worker after maxFilesPerWorker and terminates after idleTimeoutMs", async () => {
		const runner = new IsolatedParseRunner({
			parserOptions: {},
			fileTimeoutMs: 30_000,
			maxFilesPerWorker: 2,
			idleTimeoutMs: 80,
		});
		runners.push(runner);
		const docx = await createDocxFixture("Recycle marker");

		await runner.parse("kordoc", { virtualPath: "/docs/1.docx", bytes: docx });
		expect(runner.workerSpawnCount).toBe(1);
		expect(runner.hasLiveWorker).toBe(true);

		await runner.parse("kordoc", { virtualPath: "/docs/2.docx", bytes: docx });
		expect(runner.workerSpawnCount).toBe(1);
		expect(runner.hasLiveWorker).toBe(false);

		await runner.parse("kordoc", { virtualPath: "/docs/3.docx", bytes: docx });
		expect(runner.workerSpawnCount).toBe(2);
		expect(runner.hasLiveWorker).toBe(true);

		await expect.poll(() => runner.hasLiveWorker, { timeout: 2_000 }).toBe(false);
	});

	it("reads directly from sourcePath inside worker when readFromSourcePath is set", async () => {
		const runner = new IsolatedParseRunner({ parserOptions: {}, fileTimeoutMs: 30_000 });
		runners.push(runner);
		const filePath = join(root, "direct.docx");
		writeFileSync(filePath, await createDocxFixture("Direct worker read content"));

		const output = await runner.parse(
			"kordoc",
			{ virtualPath: "/docs/direct.docx", sourcePath: filePath, bytes: Buffer.alloc(0) },
			undefined,
			{ readFromSourcePath: true },
		);
		expect(output.markdown).toContain("Direct worker read content");

		await expect(
			runner.parse(
				"kordoc",
				{ virtualPath: "/docs/missing.docx", sourcePath: join(root, "missing.docx"), bytes: Buffer.alloc(0) },
				undefined,
				{ readFromSourcePath: true, transientRetries: 1, transientBackoffMs: 1 },
			),
		).rejects.toSatisfy((error: unknown) => error instanceof ParseWorkerReadError && error.code === "ENOENT");
	});

	it("does not resurrect evicted warnings across concurrent RetrievalMemory writers", () => {
		const memoryPath = join(root, "memory.json");
		const writerA = new RetrievalMemory({ storagePath: memoryPath });
		writerA.load();
		for (let i = 0; i < 50; i += 1) {
			writerA.getSchema().warnings.push({ code: `w-${i}`, message: `msg-${i}`, timestamp: 1000 + i });
		}
		writerA.save();

		const staleReader = new RetrievalMemory({ storagePath: memoryPath });
		staleReader.load();

		const writerB = new RetrievalMemory({ storagePath: memoryPath });
		writerB.load();
		writerB.getSchema().warnings.push({ code: "w-50", message: "msg-50", timestamp: 2000 });
		writerB.save();

		staleReader.recordCuratedResultsSession({
			sessionId: "s1",
			query: "test",
			results: [],
		});
		staleReader.save();

		const finalMem = new RetrievalMemory({ storagePath: memoryPath });
		finalMem.load();
		const codes = finalMem.getSchema().warnings.map((w) => w.code);
		expect(codes).not.toContain("w-0");
		expect(codes).toContain("w-50");
	});

	it("respects the config write lock during ltr config patches", async () => {
		const configPath = join(root, "config.json");
		writeFileSync(configPath, JSON.stringify({ workspacePath: root, memoryPath: join(root, "memory.json") }), "utf8");
		const lockPath = `${configPath}.lock`;
		const lock = acquireFileLock(lockPath, {
			timeoutMs: 1_000,
			staleMs: 30_000,
			retryMs: 5,
			timeoutError: () => new Error("lock held"),
		});
		const stderrLines: string[] = [];
		const stdoutLines: string[] = [];
		const releaser = spawn(
			process.execPath,
			[
				"-e",
				"setTimeout(() => require('node:fs').rmSync(process.argv[1], { recursive: true, force: true }), 120)",
				lockPath,
			],
			{ stdio: "ignore" },
		);
		try {
			const startedAt = Date.now();
			const code = await runLtr({
				positionals: ["enable"],
				flags: { config: configPath },
				repeatedFlags: {},
				cwd: root,
				json: true,
				debug: false,
				stdout: (line) => stdoutLines.push(line),
				stderr: (line) => stderrLines.push(line),
			});
			expect(Date.now() - startedAt).toBeGreaterThanOrEqual(80);
			expect(code).toBe(0);
			expect(stderrLines).toEqual([]);
			expect(stdoutLines.join("\n")).toContain('"enabled":true');
			expect(JSON.parse(readFileSync(configPath, "utf8")).ltr).toEqual({ enabled: true });
		} finally {
			await new Promise<void>((resolveExit) => {
				if (releaser.exitCode !== null) {
					resolveExit();
					return;
				}
				releaser.once("exit", () => resolveExit());
			});
			lock.release();
		}
	});
});
