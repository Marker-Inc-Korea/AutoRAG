import { chmodSync, mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import type { MinSyncStageInspectReport } from "../../src/minsync/stage.ts";
import {
	invalidateMirrorIndexCache,
	loadMirrorIndex,
	loadMirrorIndexAsync,
	mirrorIndexFromStage,
	mirrorStageKey,
} from "../../src/mirror/index-store.ts";
import { buildRetrievalScopeBindings } from "../../src/retrieval/scope.ts";

const tempDirs: string[] = [];

afterEach(() => {
	invalidateMirrorIndexCache();
	for (const dir of tempDirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

function createStageFixture(virtualPath: string, sourcePath: string, delayMs = 0) {
	const root = mkdtempSync(join(tmpdir(), "autorag-index-store-"));
	tempDirs.push(root);
	const stageDir = join(root, ".autorag", "parsed", "stage");
	mkdirSync(stageDir, { recursive: true });
	const snapshotPath = join(stageDir, "snapshot.json");
	const countPath = join(root, "spawn-count.txt");
	const makeReport = (vp: string, sp: string) =>
		JSON.stringify({
			op: "inspect",
			ok: true,
			items: [
				{
					key: mirrorStageKey(vp),
					version: JSON.stringify({
						virtualPath: vp,
						sourcePath: sp,
						parserName: "text",
						sourceMtimeNs: 1,
						sourceSizeBytes: 10,
					}),
					output: {
						path: `${vp.replace(/^\/+/, "")}.md`,
						size: 10,
						digest: "sha256:abc",
						mtime_ns: "1000",
					},
					updated_at: "2027-01-01T00:00:00.000Z",
					fingerprint: "fp-1",
				},
			],
			failed: [],
			skipped: [],
			known: [],
		});
	writeFileSync(snapshotPath, makeReport(virtualPath, sourcePath), "utf8");
	writeFileSync(join(stageDir, "lock"), "12345\n", "utf8");

	const fakeBin = join(root, "fake-minsync");
	const script = [
		"#!/usr/bin/env node",
		'const fs = require("node:fs");',
		`const countPath = ${JSON.stringify(countPath)};`,
		`const snapshotPath = ${JSON.stringify(snapshotPath)};`,
		`const delayMs = ${delayMs};`,
		'const prev = fs.existsSync(countPath) ? Number(fs.readFileSync(countPath, "utf8")) : 0;',
		'fs.writeFileSync(countPath, String(prev + 1), "utf8");',
		"const run = () => {",
		'  process.stdout.write(fs.readFileSync(snapshotPath, "utf8") + "\\n");',
		"  process.exit(0);",
		"};",
		"if (delayMs > 0) setTimeout(run, delayMs);",
		"else run();",
	].join("\n");
	writeFileSync(fakeBin, script, "utf8");
	chmodSync(fakeBin, 0o755);

	return {
		root,
		stageDir,
		snapshotPath,
		fakeBin,
		makeReport,
		spawnCount: () => (readFileSync(countPath, "utf8") ? Number(readFileSync(countPath, "utf8")) : 0),
	};
}

describe("mirrorIndexFromStage skip reasons", () => {
	it("keeps a needs-ocr skipped item in the index", () => {
		const source = {
			virtualPath: "/docs/scan.pdf",
			sourcePath: "/corpus/docs/scan.pdf",
			parserName: "kordoc",
			sourceMtimeNs: 1,
			sourceSizeBytes: 2,
		};
		const report: MinSyncStageInspectReport = {
			items: [],
			failed: [],
			skipped: [
				{
					key: mirrorStageKey(source.virtualPath),
					version: JSON.stringify(source),
					reason: "needs-ocr",
					fingerprint: "fp",
				},
			],
			known: [],
		};

		const index = mirrorIndexFromStage("/workspace", report);

		expect(index.entries).toEqual({});
		expect(index.skipped?.["/docs/scan.pdf"]).toEqual({
			...source,
			reason: "needs-ocr",
			parserFingerprint: "fp",
		});
	});
});

describe("loadMirrorIndex caching and single-flight deduplication", () => {
	it("caches repeated sync loads and ignores lock-only updates", () => {
		const fixture = createStageFixture("/docs/a.txt", "/corpus/docs/a.txt");

		const first = loadMirrorIndex(fixture.root, { minSyncBinaryPath: fixture.fakeBin });
		const second = loadMirrorIndex(fixture.root, { minSyncBinaryPath: fixture.fakeBin });
		writeFileSync(join(fixture.stageDir, "lock"), "99999999\n", "utf8");
		const third = loadMirrorIndex(fixture.root, { minSyncBinaryPath: fixture.fakeBin });

		expect(first).toBe(second);
		expect(third).toBe(first);
		expect(fixture.spawnCount()).toBe(1);
	});

	it("invalidates immediately when snapshot.json is atomically replaced or explicitly invalidated", () => {
		const fixture = createStageFixture("/docs/a.txt", "/corpus/docs/a.txt");

		const first = loadMirrorIndex(fixture.root, { minSyncBinaryPath: fixture.fakeBin });
		expect(Object.keys(first.entries)).toEqual(["/docs/a.txt"]);
		expect(fixture.spawnCount()).toBe(1);

		const tmpSnap = join(fixture.stageDir, "snapshot.json.tmp");
		writeFileSync(tmpSnap, fixture.makeReport("/docs/b.txt", "/corpus/docs/b.txt"), "utf8");
		renameSync(tmpSnap, fixture.snapshotPath);

		const second = loadMirrorIndex(fixture.root, { minSyncBinaryPath: fixture.fakeBin });
		expect(Object.keys(second.entries)).toEqual(["/docs/b.txt"]);
		expect(fixture.spawnCount()).toBe(2);

		invalidateMirrorIndexCache(fixture.root);
		const third = loadMirrorIndex(fixture.root, { minSyncBinaryPath: fixture.fakeBin });
		expect(Object.keys(third.entries)).toEqual(["/docs/b.txt"]);
		expect(fixture.spawnCount()).toBe(3);
	});

	it("deduplicates concurrent async loads into a single stage spawn", async () => {
		const fixture = createStageFixture("/docs/a.txt", "/corpus/docs/a.txt", 40);

		const results = await Promise.all(
			Array.from({ length: 6 }, () => loadMirrorIndexAsync(fixture.root, { minSyncBinaryPath: fixture.fakeBin })),
		);

		expect(fixture.spawnCount()).toBe(1);
		for (const res of results) {
			expect(res).toBe(results[0]);
			expect(Object.keys(res.entries)).toEqual(["/docs/a.txt"]);
		}
	});

	it("reuses cached index and derived scope roots across repeated buildRetrievalScopeBindings calls", () => {
		const fixture = createStageFixture("/docs/sub/a.txt", "/corpus/docs/sub/a.txt");

		const first = buildRetrievalScopeBindings(fixture.root, ["/corpus/docs"], ["/corpus/docs"], fixture.fakeBin);
		const second = buildRetrievalScopeBindings(fixture.root, ["/corpus/docs"], ["/corpus/docs"], fixture.fakeBin);
		const third = buildRetrievalScopeBindings(fixture.root, ["/corpus/docs"], ["/corpus/docs"], fixture.fakeBin);

		expect(fixture.spawnCount()).toBe(1);
		expect(first[0]?.virtualPrefix).toBe("/docs");
		expect(second).toEqual(first);
		expect(third).toEqual(first);
	});
});
