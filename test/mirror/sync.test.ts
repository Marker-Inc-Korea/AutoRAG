import {
	chmodSync,
	copyFileSync,
	existsSync,
	mkdirSync,
	mkdtempSync,
	readFileSync,
	renameSync,
	rmSync,
	unlinkSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
	detectMirrorStaleness,
	loadMirrorIndex,
	type ParsedMirrorIndex,
	type ParsedMirrorSyncOptions,
	type ParsedMirrorSyncResult,
	parsedMirrorRoot,
	resolveDefaultParseConcurrency,
	syncParsedMirrors,
} from "../../src/mirror/index.ts";
import {
	createDefaultParserRegistry,
	type ParseDiagnostic,
	ParseError,
	type ParseInput,
	type ParseOutput,
	Parser,
	ParserRegistry,
	PlainTextParser,
} from "../../src/parser/index.ts";
import { createDocxFixture, createXlsFixture } from "../fixtures/document-formats.ts";
import { seedMinSyncStage } from "../helpers/seed-minsync-stage.ts";

let root: string;
let source: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-mirror-test-"));
	source = join(root, "docs");
	mkdirSync(source, { recursive: true });
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

function outputPaths(index: ParsedMirrorIndex): string[] {
	return Object.values(index.entries).map((entry) => entry.outputPath);
}

function requireValue<T>(value: T | undefined, label: string): T {
	if (value === undefined) throw new Error(`missing ${label}`);
	return value;
}

/** Unlinks the next scanned file while the first text file is parsed. */
class DeleteNextFileParser extends PlainTextParser {
	async parse(input: ParseInput): Promise<ParseOutput> {
		if (input.virtualPath === "/docs/a.txt") unlinkSync(join(source, "b.txt"));
		return super.parse(input);
	}
}

describe("syncParsedMirrors", () => {
	it("writes legacy XLS worksheet text to the parsed mirror", async () => {
		writeFileSync(join(source, "legacy.xls"), createXlsFixture("Mirror legacy XLS marker"));

		const result = await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });
		const outputPath = requireValue(
			loadMirrorIndex(root).entries["/docs/legacy.xls"]?.outputPath,
			"legacy XLS output path",
		);
		const markdown = readFileSync(outputPath, "utf8");

		expect(result).toMatchObject({ scanned: 1, written: 1, skipped: 0 });
		expect(markdown).toContain("Mirror legacy XLS marker");
	});

	it("writes legacy HWP5 body and table text to the parsed mirror", async () => {
		copyFileSync(
			new URL("../fixtures/hwp5/minimal-body-table.hwp", import.meta.url),
			join(source, "minimal-body-table.hwp"),
		);

		const result = await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });
		const outputPath = requireValue(
			loadMirrorIndex(root).entries["/docs/minimal-body-table.hwp"]?.outputPath,
			"HWP5 output path",
		);
		const markdown = readFileSync(outputPath, "utf8");

		expect(result).toMatchObject({ scanned: 1, written: 1, skipped: 0 });
		expect(markdown).toContain("편집 탭 – 표");
		// kordoc writes real table markup instead of the retired "Row 1: a | b" flattening.
		expect(markdown).toContain("<td>셀 편집</td>");
		expect(markdown).toContain("| 제목 | 담당자 | 세부 내용 |");
	});

	it("creates real markdown files and an index for supported virtual files", async () => {
		writeFileSync(join(source, "note.txt"), "Alpha\n");
		writeFileSync(join(source, "skip.bin"), Buffer.from([0, 1]));

		const result = await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });
		const index = loadMirrorIndex(root);
		const paths = outputPaths(index);

		expect(result).toMatchObject({ scanned: 1, written: 1, deleted: 0 });
		expect(paths).toHaveLength(1);
		const outputPath = requireValue(paths[0], "output path");
		expect(outputPath).toContain(parsedMirrorRoot(root));
		expect(readFileSync(outputPath, "utf8")).toBe("Alpha\n");
		expect(index.entries["/docs/note.txt"]?.sourcePath).toBe(join(source, "note.txt"));
		expect(index.entries["/docs/skip.bin"]).toBeUndefined();
	});

	it("updates changed content in place", async () => {
		const file = join(source, "note.md");
		writeFileSync(file, "Alpha\n");
		await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });
		const first = loadMirrorIndex(root).entries["/docs/note.md"]?.outputPath;

		writeFileSync(file, "Beta\n");
		const result = await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });
		const second = loadMirrorIndex(root).entries["/docs/note.md"]?.outputPath;

		expect(result.written).toBe(1);
		expect(second).toBe(first);
		expect(readFileSync(requireValue(second, "updated output path"), "utf8")).toBe("Beta\n");
	});

	it("indexes directories outside the workspace root with stable source-root prefixes", async () => {
		const externalRoot = mkdtempSync(join(tmpdir(), "autorag-mirror-external-"));
		try {
			const externalDocs = join(externalRoot, "docs");
			mkdirSync(join(externalDocs, "sub"), { recursive: true });
			writeFileSync(join(externalDocs, "root.txt"), "External root\n");
			writeFileSync(join(externalDocs, "sub", "note.md"), "External nested\n");

			const result = await syncParsedMirrors({
				root,
				searchPaths: [externalDocs],
				registry: createDefaultParserRegistry(),
			});
			const index = loadMirrorIndex(root);

			expect(result.written).toBe(2);
			expect(Object.keys(index.entries).sort()).toEqual(["/docs/root.txt", "/docs/sub/note.md"]);
		} finally {
			rmSync(externalRoot, { recursive: true, force: true });
		}
	});

	it("removes stale parsed files and relinks moved files without stale entries", async () => {
		const keep = join(source, "keep.txt");
		const move = join(source, "move.txt");
		writeFileSync(keep, "Keep\n");
		writeFileSync(move, "Move\n");
		await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });
		const before = loadMirrorIndex(root);
		const deletedOutput = before.entries["/docs/keep.txt"]?.outputPath;
		const oldMoveOutput = before.entries["/docs/move.txt"]?.outputPath;

		unlinkSync(keep);
		renameSync(move, join(source, "moved.txt"));
		const result = await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });
		const after = loadMirrorIndex(root);

		expect(result.deleted).toBe(2);
		expect(result.written).toBe(1);
		expect(after.entries["/docs/keep.txt"]).toBeUndefined();
		expect(after.entries["/docs/move.txt"]).toBeUndefined();
		expect(after.entries["/docs/moved.txt"]?.outputPath).toBeDefined();
		expect(existsSync(requireValue(deletedOutput, "deleted output path"))).toBe(false);
		expect(existsSync(requireValue(oldMoveOutput, "old move output path"))).toBe(false);
		const movedOutput = requireValue(after.entries["/docs/moved.txt"]?.outputPath, "moved output path");
		expect(readFileSync(movedOutput, "utf8")).toBe("Move\n");
	});

	it("ignores poisoned index output paths when updating changed files", async () => {
		const file = join(source, "note.txt");
		const outside = join(root, "outside.md");
		writeFileSync(file, "Alpha\n");
		writeFileSync(outside, "do not touch\n");
		mkdirSync(join(root, ".autorag", "parsed"), { recursive: true });
		writeFileSync(
			join(root, ".autorag", "parsed", "index.json"),
			JSON.stringify({
				version: 1,
				entries: {
					"/docs/note.txt": { virtualPath: "/docs/note.txt", sourcePath: file, outputPath: outside },
				},
			}),
		);

		const result = await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });
		const safeOutput = requireValue(loadMirrorIndex(root).entries["/docs/note.txt"]?.outputPath, "safe output path");

		expect(result.written).toBe(1);
		expect(readFileSync(outside, "utf8")).toBe("do not touch\n");
		expect(safeOutput).not.toBe(outside);
		expect(safeOutput).toContain(parsedMirrorRoot(root));
		expect(readFileSync(safeOutput, "utf8")).toBe("Alpha\n");
	});

	it("ignores poisoned stale index output paths when deleting removed files", async () => {
		const outside = join(root, "outside-stale.md");
		writeFileSync(outside, "do not delete\n");
		writeFileSync(join(source, "present.txt"), "Still here\n");
		await seedMinSyncStage(root, {
			version: 1,
			entries: {
				"/docs/missing.txt": {
					virtualPath: "/docs/missing.txt",
					sourcePath: join(source, "missing.txt"),
					outputPath: outside,
					parserName: "plain-text",
					sourceMtimeNs: 0,
					sourceSizeBytes: 0,
					updatedAt: "2026-01-01T00:00:00.000Z",
				},
			},
		});

		const result = await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });
		const index = loadMirrorIndex(root);

		expect(result.deleted).toBe(1);
		expect(readFileSync(outside, "utf8")).toBe("do not delete\n");
		expect(index.entries["/docs/missing.txt"]).toBeUndefined();
	});

	it("drops stale unsupported index entries without following poisoned output paths", async () => {
		// Unsupported extensions are not re-scanned; residual index rows are swept on refresh.
		const unsupported = join(source, "skip.bin");
		const outside = join(root, "outside-unsupported.md");
		writeFileSync(unsupported, Buffer.from([0, 1]));
		writeFileSync(outside, "do not delete unsupported\n");
		await seedMinSyncStage(root, {
			version: 1,
			entries: {
				"/docs/skip.bin": {
					virtualPath: "/docs/skip.bin",
					sourcePath: unsupported,
					outputPath: outside,
					parserName: "plain-text",
					sourceMtimeNs: 0,
					sourceSizeBytes: 0,
					updatedAt: "2026-01-01T00:00:00.000Z",
				},
			},
		});

		const result = await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });
		const index = loadMirrorIndex(root);

		expect(result.deleted).toBe(1);
		expect(result.skipped).toBe(0);
		expect(readFileSync(outside, "utf8")).toBe("do not delete unsupported\n");
		expect(index.entries["/docs/skip.bin"]).toBeUndefined();
	});
	it("ignores unknown extensions instead of emitting unsupported-file diagnostics", async () => {
		// Scans only registered parser extensions, so bare binaries never enter the worklist.
		writeFileSync(join(source, "note.txt"), "Alpha\n");
		writeFileSync(join(source, "skip.bin"), Buffer.from([0, 1]));

		const result = await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });
		const diag = result.diagnostics.find((d) => d.code === "unsupported-file");

		expect(result.scanned).toBe(1);
		expect(result.written).toBe(1);
		expect(diag).toBeUndefined();
		expect(JSON.stringify(result.diagnostics)).not.toContain(root);
	});

	it("returns a parser-failed diagnostic when a routed parser throws", async () => {
		// .hwp is routed by extension but fails with a typed ParseError (legacy binary).
		writeFileSync(join(source, "legacy.hwp"), Buffer.from([1, 2, 3, 4]));

		const result = await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });
		const diag = result.diagnostics.find((d) => d.code === "parser-failed");

		expect(diag?.source).toBe("/docs/legacy.hwp");
		expect(JSON.stringify(result.diagnostics)).not.toContain(root);
	});

	it("returns deleted-mirror diagnostics when previously indexed files disappear", async () => {
		const file = join(source, "gone.txt");
		writeFileSync(file, "Bye\n");
		writeFileSync(join(source, "present.txt"), "Still here\n");
		await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });

		unlinkSync(file);
		const result = await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });
		const diag = result.diagnostics.find((d) => d.code === "deleted-mirror");

		expect(diag?.source).toBe("/docs/gone.txt");
	});

	it("returns an empty diagnostics array when everything parses cleanly", async () => {
		writeFileSync(join(source, "ok.txt"), "Fine\n");
		const result = await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });
		expect(result.diagnostics).toEqual([]);
	});

	it("excludes Office lock files (~$*) from staleness detection and refresh while processing normal documents", async () => {
		writeFileSync(join(source, "~$report.docx"), Buffer.from("lock owner metadata"));
		writeFileSync(join(source, "report.docx"), await createDocxFixture("Quarterly report body"));

		const staleBefore = await detectMirrorStaleness({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
		});
		expect(staleBefore.map((d) => d.source)).toEqual(["/docs/report.docx"]);

		const result = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
		});
		const index = loadMirrorIndex(root);
		const outputPath = requireValue(index.entries["/docs/report.docx"]?.outputPath, "report output path");

		expect(result).toMatchObject({ scanned: 1, written: 1, skipped: 0, diagnostics: [] });
		expect(index.entries["/docs/~$report.docx"]).toBeUndefined();
		expect(readFileSync(outputPath, "utf8")).toContain("Quarterly report body");

		const staleAfter = await detectMirrorStaleness({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
		});
		expect(staleAfter).toEqual([]);
	});
	it("skips a standalone image below 3 pixels and still indexes a sibling text file", async () => {
		// PNG signature + IHDR width 2, height 36.
		writeFileSync(
			join(source, "tiny.png"),
			Buffer.from([
				0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52, 0x00, 0x00,
				0x00, 0x02, 0x00, 0x00, 0x00, 0x24,
			]),
		);
		writeFileSync(join(source, "note.txt"), "Alpha\n");

		const result = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry({ ocr: { enabled: true } }),
		});
		const diagnostic = result.diagnostics.find((entry) => entry.code === "parser-skipped");
		const index = loadMirrorIndex(root);

		expect(result).toMatchObject({ written: 1, skipped: 1 });
		expect(diagnostic?.source).toBe("/docs/tiny.png");
		expect(diagnostic?.message).toContain("2");
		expect(diagnostic?.message).toContain("36");
		expect(JSON.stringify(result.diagnostics)).not.toContain(root);
		expect(index.entries["/docs/note.txt"]).toBeDefined();
		expect(index.entries["/docs/tiny.png"]).toBeUndefined();
		expect(index.skipped?.["/docs/tiny.png"]?.reason).toBe("parser-skipped");
	});

	it("skips sources larger than maxSourceBytes without writing a mirror", async () => {
		const file = join(source, "huge.txt");
		writeFileSync(file, "x".repeat(1024));
		const result = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			maxSourceBytes: 10,
		});
		const index = loadMirrorIndex(root);
		expect(result.written).toBe(0);
		expect(result.skipped).toBe(1);
		expect(index.entries["/docs/huge.txt"]).toBeUndefined();
		expect(result.diagnostics.some((d) => d.code === "parser-skipped")).toBe(true);
	});

	it("removes a user-excluded source and records the exclusion reason", async () => {
		const file = join(source, "private.txt");
		writeFileSync(file, "Private\n");
		await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });

		const result = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			userExcludedSourcePaths: new Set([file]),
		});
		const index = loadMirrorIndex(root);

		expect(result.skipped).toBe(1);
		expect(index.entries["/docs/private.txt"]).toBeUndefined();
		expect(index.skipped?.["/docs/private.txt"]?.reason).toBe("user-excluded");
	});

	it("excludes every source under an excluded directory and prunes it during walk", async () => {
		const dir = join(source, "private");
		mkdirSync(dir);
		writeFileSync(join(dir, "a.txt"), "A\n");
		writeFileSync(join(dir, "b.txt"), "B\n");
		writeFileSync(join(source, "keep.txt"), "Keep\n");
		await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });

		const result = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			userExcludedSourcePaths: new Set([dir]),
		});
		const index = loadMirrorIndex(root);

		expect(result.deleted).toBe(2);
		expect(index.entries["/docs/private/a.txt"]).toBeUndefined();
		expect(index.entries["/docs/private/b.txt"]).toBeUndefined();
		expect(index.entries["/docs/keep.txt"]).toBeDefined();

		const reIncluded = await detectMirrorStaleness({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
		});
		expect(reIncluded.map((d) => d.source).sort()).toEqual(["/docs/private/a.txt", "/docs/private/b.txt"]);
		expect(reIncluded.every((d) => d.reason === "source-added")).toBe(true);
	});

	it("prunes excluded directories before hitting maxScannedEntries and skips system directories", async () => {
		const excludedDir = join(source, "huge-excluded");
		const appDataDir = join(source, "AppData");
		const steamDir = join(source, "SteamLibrary");
		const userLibraryDir = join(source, "Library");
		mkdirSync(excludedDir);
		mkdirSync(appDataDir);
		mkdirSync(steamDir);
		mkdirSync(userLibraryDir);
		for (let i = 0; i < 20; i += 1) {
			writeFileSync(join(excludedDir, `noise-${i}.txt`), `Noise ${i}\n`);
			writeFileSync(join(appDataDir, `cache-${i}.txt`), `Cache ${i}\n`);
			writeFileSync(join(steamDir, `asset-${i}.txt`), `Asset ${i}\n`);
		}
		writeFileSync(join(userLibraryDir, "reference.txt"), "User reference\n");
		writeFileSync(join(source, "keep.txt"), "Keep\n");

		const result = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			userExcludedSourcePaths: new Set([excludedDir]),
			maxScannedEntries: 15,
		});
		const index = loadMirrorIndex(root);

		expect(result.diagnostics.some((d) => d.code === "walk-truncated")).toBe(false);
		expect(Object.keys(index.entries).sort()).toEqual(["/docs/Library/reference.txt", "/docs/keep.txt"]);
	});

	it("deletes mirrors under a newly excluded large directory without triggering mass-delete suppression", async () => {
		const bulk = join(source, "bulk");
		mkdirSync(bulk);
		for (let i = 0; i < 110; i += 1) {
			writeFileSync(join(bulk, `doc-${i}.txt`), `Doc ${i}\n`);
		}
		writeFileSync(join(source, "keep.txt"), "Keep\n");

		await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });
		const result = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			userExcludedSourcePaths: new Set([bulk]),
		});
		const index = loadMirrorIndex(root);

		expect(result.diagnostics.some((d) => d.code === "mass-delete-suppressed")).toBe(false);
		expect(result.deleted).toBe(110);
		expect(Object.keys(index.entries)).toEqual(["/docs/keep.txt"]);
	});

	it("excludes by glob: `**/scratch/**` skips that directory at any depth, and other files stay", async () => {
		const deep = join(source, "app", "scratch", "tmp");
		mkdirSync(deep, { recursive: true });
		writeFileSync(join(deep, "a.txt"), "A\n");
		writeFileSync(join(source, "app", "keep.txt"), "Keep\n");
		writeFileSync(join(source, "root.txt"), "Root\n");

		const result = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			userExcludedSourcePaths: new Set(["**/scratch/**"]),
		});
		const index = loadMirrorIndex(root);

		expect(index.entries["/docs/app/scratch/tmp/a.txt"]).toBeUndefined();
		expect(index.entries["/docs/app/keep.txt"]).toBeDefined();
		expect(index.entries["/docs/root.txt"]).toBeDefined();
		expect(result.written).toBe(2);
	});

	it("excludes by file glob: `**/*.draft.txt` skips matching files only", async () => {
		writeFileSync(join(source, "a.draft.txt"), "draft\n");
		writeFileSync(join(source, "a.txt"), "text\n");

		await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			userExcludedSourcePaths: new Set(["**/*.draft.txt"]),
		});
		const index = loadMirrorIndex(root);

		expect(index.entries["/docs/a.draft.txt"]).toBeUndefined();
		expect(index.entries["/docs/a.txt"]).toBeDefined();
	});

	it("a glob does not match a directory whose name merely contains the glob's directory name", async () => {
		mkdirSync(join(source, "my_scratch_notes"));
		writeFileSync(join(source, "my_scratch_notes", "n.txt"), "N\n");

		await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			userExcludedSourcePaths: new Set(["**/scratch/**"]),
		});
		const index = loadMirrorIndex(root);

		expect(index.entries["/docs/my_scratch_notes/n.txt"]).toBeDefined();
	});

	it("continues when a scanned source disappears while an earlier file is parsed", async () => {
		writeFileSync(join(source, "a.txt"), "Alpha\n");
		writeFileSync(join(source, "b.txt"), "Beta\n");
		writeFileSync(join(source, "c.txt"), "Gamma\n");

		const result = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: new ParserRegistry([new DeleteNextFileParser()]),
		});
		const index = loadMirrorIndex(root);
		const diag = result.diagnostics.find((d) => d.code === "source-vanished");

		expect(result.scanned).toBe(3);
		expect(result.written).toBe(2);
		expect(result.skipped).toBe(1);
		expect(diag?.severity).toBe("info");
		expect(diag?.source).toBe("/docs/b.txt");
		expect(index.entries["/docs/b.txt"]).toBeUndefined();
		expect(index.entries["/docs/c.txt"]).toBeDefined();
	});
});

/**
 * The staleness scan must not re-derive what refresh already decided. A file that
 * refresh deliberately skipped (excluded duplicate, oversize, unparseable) used to
 * be reported as a brand-new source forever, which made `lite retrieve` and
 * `autorag status` permanently report a corpus that never changed as stale.
 */
describe("mirror staleness decisions", () => {
	async function refreshWithDeliberateSkips(): Promise<void> {
		writeFileSync(join(source, "ok.txt"), "Fine\n");
		writeFileSync(join(source, "dup.txt"), "same content\n");
		writeFileSync(join(source, "dup-copy.txt"), "same content\n");
		writeFileSync(join(source, "huge.txt"), "x".repeat(1024));
		writeFileSync(join(source, "broken.hwp"), Buffer.from([1, 2, 3, 4]));
		writeFileSync(join(source, ".jikji_agent_map.md"), "# Jikji Agent Map\n");

		await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			maxSourceBytes: 100,
			excludeSourcePaths: new Set([join(source, "dup-copy.txt")]),
		});
	}

	function persistedSkipReasons(): Record<string, string> {
		return Object.fromEntries(
			Object.entries(loadMirrorIndex(root).skipped ?? {}).map(([path, entry]) => [path, entry.reason]),
		);
	}

	it("treats a refresh's deliberate skips as current instead of as new sources", async () => {
		await refreshWithDeliberateSkips();

		const diagnostics = await detectMirrorStaleness({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			maxSourceBytes: 100,
			excludeSourcePaths: new Set([join(source, "dup-copy.txt")]),
		});

		expect(diagnostics).toEqual([]);
	});

	it("reuses the last refresh's duplicate exclusions instead of needing a fresh duplicate scan", async () => {
		await refreshWithDeliberateSkips();

		const diagnostics = await detectMirrorStaleness({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			maxSourceBytes: 100,
			reuseRecordedDuplicateExclusions: true,
		});

		expect(diagnostics).toEqual([]);
	});

	it("still reports a recorded duplicate copy as stale once it changes", async () => {
		await refreshWithDeliberateSkips();
		writeFileSync(join(source, "dup-copy.txt"), "edited since the last refresh\n");

		const diagnostics = await detectMirrorStaleness({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			maxSourceBytes: 100,
			reuseRecordedDuplicateExclusions: true,
		});

		expect(diagnostics.map((diagnostic) => diagnostic.source)).toEqual(["/docs/dup-copy.txt"]);
	});

	it("never treats Jikji's product artifact as a corpus source", async () => {
		writeFileSync(join(source, "ok.txt"), "Fine\n");
		writeFileSync(join(source, ".jikji_agent_map.md"), "# Jikji Agent Map\n");

		const result = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
		});
		const index = loadMirrorIndex(root);

		expect(result.scanned).toBe(1);
		expect(index.entries["/docs/.jikji_agent_map.md"]).toBeUndefined();
		const diagnostics = await detectMirrorStaleness({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
		});
		expect(diagnostics).toEqual([]);
	});

	it("records each deliberate skip with its reason in the mirror index", async () => {
		await refreshWithDeliberateSkips();

		expect(persistedSkipReasons()).toEqual({
			"/docs/dup-copy.txt": "duplicate-excluded",
			"/docs/huge.txt": "parser-skipped",
			"/docs/broken.hwp": "parser-failed",
		});
	});

	it("reports a previously skipped source as stale again once it changes", async () => {
		await refreshWithDeliberateSkips();
		writeFileSync(join(source, "broken.hwp"), Buffer.from([9, 9, 9, 9, 9, 9]));

		const diagnostics = await detectMirrorStaleness({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			maxSourceBytes: 100,
			excludeSourcePaths: new Set([join(source, "dup-copy.txt")]),
		});

		expect(diagnostics).toHaveLength(1);
		expect(diagnostics[0]).toMatchObject({
			code: "stale-index",
			source: "/docs/broken.hwp",
			reason: "mtime-and-size-changed",
		});
	});

	it("stops reporting a skipped source once a later refresh indexes it", async () => {
		const file = join(source, "big.txt");
		writeFileSync(file, "x".repeat(1024));
		await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			maxSourceBytes: 100,
		});
		expect(persistedSkipReasons()["/docs/big.txt"]).toBe("parser-skipped");

		writeFileSync(file, "fits now\n");
		await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			maxSourceBytes: 100,
		});

		expect(persistedSkipReasons()["/docs/big.txt"]).toBeUndefined();
		expect(loadMirrorIndex(root).entries["/docs/big.txt"]).toBeDefined();
	});

	it("ignores changes to a still-excluded source", async () => {
		const file = join(source, "private.txt");
		writeFileSync(file, "Private\n");
		await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			userExcludedSourcePaths: new Set([file]),
		});
		expect(persistedSkipReasons()["/docs/private.txt"]).toBe("user-excluded");

		writeFileSync(file, "Private v2 — longer content\n");
		const diagnostics = await detectMirrorStaleness({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			userExcludedSourcePaths: new Set([file]),
		});

		expect(diagnostics).toEqual([]);
	});

	it("reports a re-included source as newly added even when its skip record still matches", async () => {
		const file = join(source, "private.txt");
		writeFileSync(file, "Private\n");
		await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			userExcludedSourcePaths: new Set([file]),
		});
		expect(persistedSkipReasons()["/docs/private.txt"]).toBe("user-excluded");

		// Exclusion removed, file untouched: the old skip record matches mtime/size
		// but must not mask the source — nothing indexes it until a refresh runs.
		const diagnostics = await detectMirrorStaleness({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
		});

		expect(diagnostics).toHaveLength(1);
		expect(diagnostics[0]).toMatchObject({
			code: "stale-index",
			source: "/docs/private.txt",
			reason: "source-added",
		});
	});
});

/**
 * Issue #1891: a source the last refresh could not parse (or read) must not be
 * read and parsed again on every refresh while nothing about it has changed.
 */
describe("skipped-source retry policy", () => {
	/** Fails every `.txt` it is handed with a typed ParseError and counts its attempts. */
	class FailingParser extends PlainTextParser {
		readonly attempted: string[] = [];
		failing = true;
		version = "1";

		async parse(input: ParseInput): Promise<ParseOutput> {
			this.attempted.push(input.virtualPath);
			if (this.failing && input.virtualPath.endsWith(".txt")) {
				throw new ParseError(this.name, input.virtualPath, new Error("corrupt"));
			}
			return super.parse(input);
		}
	}

	function refresh(parser: FailingParser, extra: { retrySkipped?: boolean; force?: boolean } = {}) {
		return syncParsedMirrors({ root, searchPaths: [source], registry: new ParserRegistry([parser]), ...extra });
	}

	function skipRecord(virtualPath: string) {
		return requireValue(loadMirrorIndex(root).skipped?.[virtualPath], `skip record ${virtualPath}`);
	}

	it("does not parse a parser-failed source again while it is unchanged", async () => {
		writeFileSync(join(source, "bad.txt"), "broken\n");
		const parser = new FailingParser();

		await refresh(parser);
		const second = await refresh(parser);

		expect(parser.attempted).toEqual(["/docs/bad.txt"]);
		expect(second).toMatchObject({ scanned: 1, written: 0, skipped: 1 });
		expect(second.diagnostics.filter((d) => d.code === "parser-failed").map((d) => d.source)).toEqual([
			"/docs/bad.txt",
		]);
		expect(skipRecord("/docs/bad.txt").reason).toBe("parser-failed");
	});

	it.skipIf(process.platform === "win32" || process.getuid?.() === 0)(
		"does not even read a parser-failed source while the skip is honored",
		async () => {
			const file = join(source, "bad.txt");
			writeFileSync(file, "broken\n");
			const parser = new FailingParser();
			await refresh(parser);

			chmodSync(file, 0o000);
			try {
				const second = await refresh(parser);
				expect(second.diagnostics.map((d) => d.code)).toEqual(["parser-failed"]);
			} finally {
				chmodSync(file, 0o644);
			}
		},
	);

	it("keeps indexing healthy siblings while a failed source is honored", async () => {
		writeFileSync(join(source, "bad.txt"), "broken\n");
		const parser = new FailingParser();
		await refresh(parser);
		writeFileSync(join(source, "good.md"), "# Good\n");

		const result = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: new ParserRegistry([parser]),
		});

		expect(parser.attempted.filter((path) => path === "/docs/bad.txt")).toHaveLength(1);
		expect(result).toMatchObject({ scanned: 2, written: 1, skipped: 1 });
		expect(loadMirrorIndex(root).entries["/docs/good.md"]).toBeDefined();
	});

	it("retries immediately when the source changed after it failed", async () => {
		const file = join(source, "bad.txt");
		writeFileSync(file, "broken\n");
		const parser = new FailingParser();
		await refresh(parser);

		writeFileSync(file, "still broken, but different\n");
		await refresh(parser);

		expect(parser.attempted).toHaveLength(2);
	});

	it("indexes a previously failed source once a retry succeeds and drops its skip record", async () => {
		writeFileSync(join(source, "bad.txt"), "recoverable\n");
		const parser = new FailingParser();
		await refresh(parser);

		parser.failing = false;
		const result = await refresh(parser, { retrySkipped: true });

		expect(result).toMatchObject({ written: 1, skipped: 0 });
		expect(loadMirrorIndex(root).skipped?.["/docs/bad.txt"]).toBeUndefined();
		expect(loadMirrorIndex(root).entries["/docs/bad.txt"]).toBeDefined();
	});

	it("re-parses previously skipped sources once with retrySkipped, and only those", async () => {
		writeFileSync(join(source, "bad.txt"), "broken\n");
		writeFileSync(join(source, "good.md"), "# Good\n");
		const parser = new FailingParser();
		await refresh(parser);
		const goodParsed = (): number => parser.attempted.filter((path) => path === "/docs/good.md").length;
		expect(parser.attempted).toEqual(["/docs/bad.txt", "/docs/good.md"]);

		await refresh(parser, { retrySkipped: true });
		expect(parser.attempted.filter((path) => path === "/docs/bad.txt")).toHaveLength(2);
		expect(goodParsed()).toBe(1);

		// The forced retry pass is one-shot: the next plain refresh honors the new record again.
		await refresh(parser);
		expect(parser.attempted.filter((path) => path === "/docs/bad.txt")).toHaveLength(2);
	});

	it("re-parses previously skipped sources with force", async () => {
		writeFileSync(join(source, "bad.txt"), "broken\n");
		const parser = new FailingParser();
		await refresh(parser);

		await refresh(parser, { force: true });

		expect(parser.attempted).toHaveLength(2);
	});

	it("retries a skipped source exactly once after the parser version changes", async () => {
		writeFileSync(join(source, "bad.txt"), "broken\n");
		const parser = new FailingParser();
		await refresh(parser);
		expect(parser.attempted).toHaveLength(1);

		parser.version = "2";
		await refresh(parser);
		expect(parser.attempted).toHaveLength(2);
		expect(skipRecord("/docs/bad.txt")).toMatchObject({ parserVersion: "2" });

		// Still failing at version 2: re-skipped, not retried again.
		await refresh(parser);
		expect(parser.attempted).toHaveLength(2);
	});

	it("keeps unchanged detectMirrorStaleness output for a honored failed source", async () => {
		writeFileSync(join(source, "bad.txt"), "broken\n");
		const parser = new FailingParser();
		await refresh(parser);
		await refresh(parser);

		const diagnostics = await detectMirrorStaleness({
			root,
			searchPaths: [source],
			registry: new ParserRegistry([parser]),
		});

		expect(diagnostics).toEqual([]);
	});

	describe.skipIf(process.platform === "win32" || process.getuid?.() === 0)("unreadable sources", () => {
		it("does not read an unreadable source again while it is unchanged", async () => {
			const file = join(source, "locked.txt");
			writeFileSync(file, "secret\n");
			chmodSync(file, 0o000);
			const parser = new FailingParser();
			parser.failing = false;
			try {
				const first = await refresh(parser);
				expect(first.diagnostics.map((d) => d.code)).toEqual(["source-unreadable"]);
				expect(skipRecord("/docs/locked.txt")).toMatchObject({ reason: "source-unreadable" });

				// Readable again but unchanged since the failure (chmod does not touch mtime/size): honored.
				chmodSync(file, 0o644);
				const second = await refresh(parser);
				expect(second).toMatchObject({ written: 0, skipped: 1 });
				expect(second.diagnostics.map((d) => d.code)).toEqual(["source-unreadable"]);
				expect(JSON.stringify(second.diagnostics)).not.toContain(root);

				const third = await refresh(parser, { retrySkipped: true });
				expect(third).toMatchObject({ written: 1, skipped: 0 });
				expect(loadMirrorIndex(root).skipped?.["/docs/locked.txt"]).toBeUndefined();
			} finally {
				chmodSync(file, 0o644);
			}
		});

		it("still reports an unreadable source as stale, as before skip records existed for it", async () => {
			const file = join(source, "locked.txt");
			writeFileSync(file, "secret\n");
			chmodSync(file, 0o000);
			const parser = new FailingParser();
			try {
				await refresh(parser);
				const diagnostics = await detectMirrorStaleness({
					root,
					searchPaths: [source],
					registry: new ParserRegistry([parser]),
				});
				expect(diagnostics).toHaveLength(1);
				expect(diagnostics[0]).toMatchObject({ code: "stale-index", reason: "source-added" });
			} finally {
				chmodSync(file, 0o644);
			}
		});
	});
});

describe("syncParsedMirrors: isolation, abort and progress", () => {
	it("turns a parse past fileTimeoutMs into one parser-failed skip and finishes the rest of the corpus", async () => {
		// A kordoc stub cannot cross the worker boundary, so this exercises the real default registry
		// with a worker entry that spins on `spin.bin`-style names is covered in test/parser; here a
		// real deadline of 1ms makes any worker parse of a real document time out deterministically.
		writeFileSync(join(source, "slow.docx"), await createDocxFixture("slow"));
		writeFileSync(join(source, "plain.txt"), "Plain survives\n");

		const result = await syncParsedMirrors({ root, searchPaths: [source], parserOptions: { fileTimeoutMs: 1 } });
		const index = loadMirrorIndex(root);

		expect(result).toMatchObject({ scanned: 2, written: 1, skipped: 1 });
		expect(result.diagnostics.filter((d) => d.code === "parser-failed")).toEqual([
			expect.objectContaining({ source: "/docs/slow.docx", severity: "warning" }),
		]);
		expect(result.diagnostics.find((d) => d.code === "parser-failed")?.message).toContain("1ms");
		expect(index.skipped?.["/docs/slow.docx"]?.reason).toBe("parser-failed");
		expect(index.entries["/docs/plain.txt"]).toBeDefined();
	});

	it("parses documents through the isolated worker by default", async () => {
		writeFileSync(join(source, "doc.docx"), await createDocxFixture("Worker default marker"));

		const result = await syncParsedMirrors({ root, searchPaths: [source] });
		const outputPath = requireValue(loadMirrorIndex(root).entries["/docs/doc.docx"]?.outputPath, "docx output");

		expect(result).toMatchObject({ scanned: 1, written: 1, skipped: 0 });
		expect(readFileSync(outputPath, "utf8")).toContain("Worker default marker");
	});

	it("rejects a non-positive fileTimeoutMs or maxHeapMb", async () => {
		await expect(
			syncParsedMirrors({ root, searchPaths: [source], parserOptions: { fileTimeoutMs: 0 } }),
		).rejects.toThrow(/fileTimeoutMs/);
		await expect(
			syncParsedMirrors({ root, searchPaths: [source], parserOptions: { maxHeapMb: -1 } }),
		).rejects.toThrow(/maxHeapMb/);
	});

	it("reports advancing processed/total progress during the parse phase", async () => {
		for (const name of ["a", "b", "c"]) writeFileSync(join(source, `${name}.txt`), `${name}\n`);
		const events: { processed: number; total: number; currentVirtualPath?: string }[] = [];

		await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			onProgress: (progress) => events.push({ ...progress }),
		});

		expect(events.every((event) => event.total === 3)).toBe(true);
		expect(events.map((event) => event.processed)).toEqual([0, 1, 2, 3]);
		expect(events.slice(0, 3).map((event) => event.currentVirtualPath)).toEqual([
			"/docs/a.txt",
			"/docs/b.txt",
			"/docs/c.txt",
		]);
		expect(events[3]?.currentVirtualPath).toBeUndefined();
	});

	it("counts skipped, unchanged and excluded files as processed", async () => {
		writeFileSync(join(source, "a.txt"), "a\n");
		writeFileSync(join(source, "b.txt"), "b\n");
		await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });
		const events: number[] = [];

		await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			userExcludedSourcePaths: new Set([join(source, "a.txt")]),
			onProgress: (progress) => events.push(progress.processed),
		});

		expect(events).toEqual([0, 1, 2]);
	});

	it("stops between files when the signal aborts, keeps finished work checkpointed, and rethrows the reason", async () => {
		for (const name of ["a", "b", "c"]) writeFileSync(join(source, `${name}.txt`), `${name}\n`);
		const controller = new AbortController();
		const reason = new Error("host cancelled");

		const run = syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			signal: controller.signal,
			onProgress: (progress) => {
				if (progress.processed === 1) controller.abort(reason);
			},
		});

		await expect(run).rejects.toBe(reason);
		const index = loadMirrorIndex(root);
		expect(Object.keys(index.entries)).toEqual(["/docs/a.txt"]);
		expect(existsSync(requireValue(index.entries["/docs/a.txt"]?.outputPath, "a output"))).toBe(true);
	});

	it("rejects without touching the mirror when the signal is already aborted", async () => {
		writeFileSync(join(source, "a.txt"), "a\n");
		await expect(
			syncParsedMirrors({
				root,
				searchPaths: [source],
				registry: createDefaultParserRegistry(),
				signal: AbortSignal.abort(),
			}),
		).rejects.toMatchObject({ name: "AbortError" });
		expect(existsSync(join(parsedMirrorRoot(root), "stage"))).toBe(false);
	});

	it("kills an in-flight isolated parse when the signal aborts", async () => {
		writeFileSync(join(source, "doc.docx"), await createDocxFixture("never finishes"));
		const controller = new AbortController();
		// Abort as soon as the file is announced, i.e. while its parse starts.
		const run = syncParsedMirrors({
			root,
			searchPaths: [source],
			signal: controller.signal,
			onProgress: (progress) => {
				if (progress.currentVirtualPath === "/docs/doc.docx") queueMicrotask(() => controller.abort());
			},
		});
		await expect(run).rejects.toMatchObject({ name: "AbortError" });
		expect(loadMirrorIndex(root).entries["/docs/doc.docx"]).toBeUndefined();
	});
});

const canChmod = process.platform !== "win32" && process.getuid?.() !== 0;

function writeFiles(directory: string, count: number): void {
	mkdirSync(directory, { recursive: true });
	for (let index = 0; index < count; index += 1) {
		writeFileSync(join(directory, `f${String(index).padStart(3, "0")}.txt`), `File ${index}\n`);
	}
}

function diagnosticsWith(result: ParsedMirrorSyncResult, code: string): ParsedMirrorSyncResult["diagnostics"] {
	return result.diagnostics.filter((diagnostic) => diagnostic.code === code);
}

describe("syncParsedMirrors search-root availability", () => {
	async function indexOnce(searchPaths: string[] = [source]) {
		return syncParsedMirrors({ root, searchPaths, registry: createDefaultParserRegistry() });
	}

	it("keeps every mirror when a previously populated root is emptied", async () => {
		writeFileSync(join(source, "a.txt"), "Alpha\n");
		writeFileSync(join(source, "b.txt"), "Beta\n");
		await indexOnce();
		const before = loadMirrorIndex(root);

		unlinkSync(join(source, "a.txt"));
		unlinkSync(join(source, "b.txt"));
		const result = await indexOnce();

		expect(result.deleted).toBe(0);
		expect(diagnosticsWith(result, "deleted-mirror")).toEqual([]);
		const unavailable = diagnosticsWith(result, "search-root-unavailable");
		expect(unavailable).toHaveLength(1);
		expect(unavailable[0]).toMatchObject({ severity: "warning", source: "/docs", reason: "empty" });
		expect(JSON.stringify(unavailable)).not.toContain(root);
		const after = loadMirrorIndex(root);
		expect(Object.keys(after.entries).sort()).toEqual(["/docs/a.txt", "/docs/b.txt"]);
		for (const entry of Object.values(before.entries)) expect(existsSync(entry.outputPath)).toBe(true);
	});

	it("keeps every mirror when the root directory disappeared", async () => {
		writeFileSync(join(source, "a.txt"), "Alpha\n");
		await indexOnce();

		rmSync(source, { recursive: true, force: true });
		const result = await indexOnce();

		expect(result.deleted).toBe(0);
		expect(diagnosticsWith(result, "search-root-unavailable")[0]).toMatchObject({
			severity: "warning",
			source: "/docs",
			reason: "gone",
		});
		expect(Object.keys(loadMirrorIndex(root).entries)).toEqual(["/docs/a.txt"]);
	});

	it("keeps every mirror when the root path is no longer a directory", async () => {
		writeFileSync(join(source, "a.txt"), "Alpha\n");
		await indexOnce();

		rmSync(source, { recursive: true, force: true });
		writeFileSync(source, "now a file\n");
		const result = await indexOnce();

		expect(result.deleted).toBe(0);
		expect(diagnosticsWith(result, "search-root-unavailable")[0]).toMatchObject({ reason: "not-a-directory" });
		expect(Object.keys(loadMirrorIndex(root).entries)).toEqual(["/docs/a.txt"]);
	});

	it.skipIf(!canChmod)("keeps every mirror when the root cannot be listed (chmod 000 and 111)", async () => {
		writeFileSync(join(source, "a.txt"), "Alpha\n");
		await indexOnce();

		try {
			for (const mode of [0o000, 0o111]) {
				chmodSync(source, mode);
				const result = await indexOnce();
				expect(result.deleted).toBe(0);
				expect(diagnosticsWith(result, "deleted-mirror")).toEqual([]);
				expect(diagnosticsWith(result, "search-root-unavailable")[0]).toMatchObject({
					severity: "warning",
					source: "/docs",
					reason: "unreadable",
				});
				expect(Object.keys(loadMirrorIndex(root).entries)).toEqual(["/docs/a.txt"]);
			}
		} finally {
			chmodSync(source, 0o755);
		}
	});

	it("still removes genuinely stale mirrors in healthy roots while an unavailable root keeps its own", async () => {
		const other = join(root, "other");
		mkdirSync(other, { recursive: true });
		writeFileSync(join(source, "a.txt"), "Alpha\n");
		writeFileSync(join(other, "x.txt"), "Ex\n");
		writeFileSync(join(other, "y.txt"), "Why\n");
		await indexOnce([source, other]);

		unlinkSync(join(source, "a.txt"));
		unlinkSync(join(other, "x.txt"));
		unlinkSync(join(other, "y.txt"));
		writeFileSync(join(source, "b.txt"), "Beta\n");
		const result = await indexOnce([source, other]);

		expect(result.deleted).toBe(1);
		expect(diagnosticsWith(result, "deleted-mirror").map((d) => d.source)).toEqual(["/docs/a.txt"]);
		expect(diagnosticsWith(result, "search-root-unavailable").map((d) => d.source)).toEqual(["/other"]);
		expect(Object.keys(loadMirrorIndex(root).entries).sort()).toEqual([
			"/docs/b.txt",
			"/other/x.txt",
			"/other/y.txt",
		]);
	});

	it("does not warn about a root that was never populated", async () => {
		const result = await indexOnce();

		expect(result.diagnostics).toEqual([]);
	});

	it("indexes the root again after it comes back and deletes nothing it still has", async () => {
		writeFileSync(join(source, "a.txt"), "Alpha\n");
		await indexOnce();
		unlinkSync(join(source, "a.txt"));
		await indexOnce();

		writeFileSync(join(source, "a.txt"), "Alpha\n");
		const result = await indexOnce();

		expect(result.deleted).toBe(0);
		expect(diagnosticsWith(result, "search-root-unavailable")).toEqual([]);
		expect(Object.keys(loadMirrorIndex(root).entries)).toEqual(["/docs/a.txt"]);
	});
});

describe("syncParsedMirrors deletion-ratio safety valve", () => {
	async function sync(extra: Partial<ParsedMirrorSyncOptions> = {}) {
		return syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry(), ...extra });
	}

	function removeFirst(count: number): void {
		for (let index = 0; index < count; index += 1) {
			unlinkSync(join(source, `f${String(index).padStart(3, "0")}.txt`));
		}
	}

	it("refuses to delete more than maxDeleteRatio above the 100-file floor", async () => {
		writeFiles(source, 150);
		await sync();

		removeFirst(120);
		const result = await sync();

		expect(result.deleted).toBe(0);
		expect(diagnosticsWith(result, "deleted-mirror")).toEqual([]);
		const suppressed = diagnosticsWith(result, "mass-delete-suppressed");
		expect(suppressed).toHaveLength(1);
		expect(suppressed[0]?.severity).toBe("warning");
		expect(suppressed[0]?.message).toContain("120");
		expect(Object.keys(loadMirrorIndex(root).entries)).toHaveLength(150);
		for (const entry of Object.values(loadMirrorIndex(root).entries)) expect(existsSync(entry.outputPath)).toBe(true);
	});

	it("keeps suppressing on the next refresh until force is set, then deletes", async () => {
		writeFiles(source, 150);
		await sync();
		removeFirst(120);
		await sync();

		const forced = await sync({ force: true });

		expect(forced.deleted).toBe(120);
		expect(diagnosticsWith(forced, "mass-delete-suppressed")).toEqual([]);
		expect(Object.keys(loadMirrorIndex(root).entries)).toHaveLength(30);
	});

	it("deletes at or below the ratio", async () => {
		writeFiles(source, 150);
		await sync();

		removeFirst(45);
		const result = await sync();

		expect(result.deleted).toBe(45);
		expect(diagnosticsWith(result, "mass-delete-suppressed")).toEqual([]);
		expect(Object.keys(loadMirrorIndex(root).entries)).toHaveLength(105);
	});

	it("honors a custom maxDeleteRatio", async () => {
		writeFiles(source, 150);
		await sync();

		removeFirst(120);
		const result = await sync({ maxDeleteRatio: 0.9 });

		expect(result.deleted).toBe(120);
		expect(diagnosticsWith(result, "mass-delete-suppressed")).toEqual([]);
	});

	it("prunes a removed search root with maxDeleteRatio 1 without re-parsing the kept root (#2181)", async () => {
		const removed = join(root, "old");
		writeFiles(removed, 120);
		writeFiles(source, 30);
		await syncParsedMirrors({ root, searchPaths: [source, removed], registry: createDefaultParserRegistry() });

		const suppressed = await sync();
		expect(suppressed.deleted).toBe(0);
		expect(diagnosticsWith(suppressed, "mass-delete-suppressed")).toHaveLength(1);

		const pruned = await sync({ maxDeleteRatio: 1 });

		expect(pruned.deleted).toBe(120);
		expect(pruned.written).toBe(0);
		expect(diagnosticsWith(pruned, "mass-delete-suppressed")).toEqual([]);
		expect(Object.keys(loadMirrorIndex(root).entries)).toHaveLength(30);
	});

	it("never suppresses deletions at or below the 100-file floor", async () => {
		writeFiles(source, 100);
		await sync();

		removeFirst(99);
		const result = await sync();

		expect(result.deleted).toBe(99);
		expect(diagnosticsWith(result, "mass-delete-suppressed")).toEqual([]);
	});
});

describe("syncParsedMirrors walk hardening", () => {
	it("reports walk-truncated and keeps unseen mirrors when maxScannedEntries is hit", async () => {
		writeFiles(source, 20);
		await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });

		const result = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			maxScannedEntries: 5,
		});

		expect(result.scanned).toBeLessThanOrEqual(5);
		expect(result.deleted).toBe(0);
		const truncated = diagnosticsWith(result, "walk-truncated");
		expect(truncated).toHaveLength(1);
		expect(truncated[0]).toMatchObject({ severity: "warning", source: "/docs", reason: "max-entries" });
		expect(JSON.stringify(truncated)).not.toContain(root);
		expect(Object.keys(loadMirrorIndex(root).entries)).toHaveLength(20);
	});

	it("reports walk-truncated and keeps deeper mirrors when maxDepth is hit", async () => {
		const deep = join(source, "a", "b", "c");
		mkdirSync(deep, { recursive: true });
		writeFileSync(join(source, "top.txt"), "Top\n");
		writeFileSync(join(source, "a", "mid.txt"), "Mid\n");
		writeFileSync(join(deep, "deep.txt"), "Deep\n");
		await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });

		const result = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			maxDepth: 2,
		});

		expect(result.deleted).toBe(0);
		expect(diagnosticsWith(result, "walk-truncated")[0]).toMatchObject({
			severity: "warning",
			source: "/docs",
			reason: "max-depth",
		});
		expect(Object.keys(loadMirrorIndex(root).entries).sort()).toEqual([
			"/docs/a/b/c/deep.txt",
			"/docs/a/mid.txt",
			"/docs/top.txt",
		]);
	});

	it("does not report truncation for a tree within the limits", async () => {
		writeFiles(source, 3);
		const result = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: createDefaultParserRegistry(),
			maxScannedEntries: 3,
			maxDepth: 1,
		});

		expect(result.diagnostics).toEqual([]);
		expect(result.scanned).toBe(3);
	});

	it.skipIf(!canChmod)("reports directory-unreadable for one subdirectory while siblings still index", async () => {
		const locked = join(source, "locked");
		const open = join(source, "open");
		mkdirSync(locked, { recursive: true });
		mkdirSync(open, { recursive: true });
		writeFileSync(join(locked, "secret.txt"), "Secret\n");
		writeFileSync(join(open, "one.txt"), "One\n");
		await syncParsedMirrors({ root, searchPaths: [source], registry: createDefaultParserRegistry() });

		writeFileSync(join(open, "two.txt"), "Two\n");
		try {
			chmodSync(locked, 0o000);
			const result = await syncParsedMirrors({
				root,
				searchPaths: [source],
				registry: createDefaultParserRegistry(),
			});

			expect(result.deleted).toBe(0);
			expect(diagnosticsWith(result, "deleted-mirror")).toEqual([]);
			const unreadable = diagnosticsWith(result, "directory-unreadable");
			expect(unreadable).toHaveLength(1);
			expect(unreadable[0]).toMatchObject({ severity: "warning", source: "/docs/locked" });
			expect(JSON.stringify(unreadable)).not.toContain(root);
			expect(Object.keys(loadMirrorIndex(root).entries).sort()).toEqual([
				"/docs/locked/secret.txt",
				"/docs/open/one.txt",
				"/docs/open/two.txt",
			]);
		} finally {
			chmodSync(locked, 0o755);
		}
	});
});

class FixturePdfParser extends Parser {
	readonly name = "fixture-pdf";
	readonly extensions = [".pdf"];
	readonly attempted: string[] = [];
	readonly #output: ParseOutput;

	constructor(output: ParseOutput) {
		super();
		this.#output = output;
	}

	async parse(input: ParseInput): Promise<ParseOutput> {
		this.attempted.push(input.virtualPath);
		return this.#output;
	}
}

describe("unreadable empty-body documents", () => {
	const needsOcrDiagnostic: ParseDiagnostic = {
		code: "parser-warning",
		severity: "warning",
		reason: "NEEDS_OCR",
		message: "NEEDS_OCR: 이미지 기반 PDF (1페이지, 텍스트 0자)",
	};

	function pdfRegistry(output: ParseOutput): ParserRegistry {
		return new ParserRegistry([new PlainTextParser(), new FixturePdfParser(output)]);
	}

	it("records an empty body with a NEEDS_OCR warning as a needs-ocr skip instead of an empty mirror", async () => {
		writeFileSync(join(source, "scan.pdf"), Buffer.from([1, 2, 3]));
		writeFileSync(join(source, "ok.txt"), "Fine\n");

		const result = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: pdfRegistry({ markdown: "", diagnostics: [needsOcrDiagnostic] }),
		});

		expect(result).toMatchObject({ scanned: 2, written: 1, skipped: 1 });
		const index = loadMirrorIndex(root);
		expect(index.entries["/docs/scan.pdf"]).toBeUndefined();
		expect(index.skipped?.["/docs/scan.pdf"]).toMatchObject({ reason: "needs-ocr" });
		const unreadable = diagnosticsWith(result, "needs-ocr");
		expect(unreadable).toHaveLength(1);
		expect(unreadable[0]).toMatchObject({
			code: "needs-ocr",
			severity: "warning",
			source: "/docs/scan.pdf",
		});
		expect(diagnosticsWith(result, "parser-warning")).toEqual([{ ...needsOcrDiagnostic, source: "/docs/scan.pdf" }]);
	});

	it("re-emits the needs-ocr warning on a plain refresh that does not reparse the file", async () => {
		writeFileSync(join(source, "scan.pdf"), Buffer.from([1, 2, 3]));
		const parser = new FixturePdfParser({ markdown: "", diagnostics: [needsOcrDiagnostic] });
		const registry = new ParserRegistry([new PlainTextParser(), parser]);

		const first = await syncParsedMirrors({ root, searchPaths: [source], registry });
		const second = await syncParsedMirrors({ root, searchPaths: [source], registry });

		expect(parser.attempted).toEqual(["/docs/scan.pdf"]);
		expect(second).toMatchObject({ scanned: 1, written: 0, skipped: 1 });
		const unreadable = diagnosticsWith(second, "needs-ocr");
		expect(unreadable).toHaveLength(1);
		expect(unreadable[0]).toMatchObject({
			code: "needs-ocr",
			severity: "warning",
			source: "/docs/scan.pdf",
		});
		expect(unreadable[0]?.message).toBe(diagnosticsWith(first, "needs-ocr")[0]?.message);
		expect(loadMirrorIndex(root).skipped?.["/docs/scan.pdf"]).toMatchObject({ reason: "needs-ocr" });
	});

	it("stops re-emitting the needs-ocr warning once the source is deleted", async () => {
		const file = join(source, "scan.pdf");
		writeFileSync(file, Buffer.from([1, 2, 3]));
		const registry = pdfRegistry({ markdown: "", diagnostics: [needsOcrDiagnostic] });
		await syncParsedMirrors({ root, searchPaths: [source], registry });

		unlinkSync(file);
		const second = await syncParsedMirrors({ root, searchPaths: [source], registry });

		expect(diagnosticsWith(second, "needs-ocr")).toEqual([]);
		expect(second).toMatchObject({ scanned: 0, skipped: 0 });
	});

	it("still indexes an empty body when no NEEDS_OCR warning was emitted", async () => {
		writeFileSync(join(source, "empty.pdf"), Buffer.from([1]));

		const result = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: pdfRegistry({ markdown: "" }),
		});

		expect(result).toMatchObject({ scanned: 1, written: 1, skipped: 0 });
		expect(loadMirrorIndex(root).entries["/docs/empty.pdf"]).toBeDefined();
		expect(diagnosticsWith(result, "needs-ocr")).toEqual([]);
	});

	it("still indexes a readable body that carries a NEEDS_OCR warning", async () => {
		writeFileSync(join(source, "mixed.pdf"), Buffer.from([1]));

		const result = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: pdfRegistry({ markdown: "readable body", diagnostics: [needsOcrDiagnostic] }),
		});

		expect(result).toMatchObject({ scanned: 1, written: 1, skipped: 0 });
		expect(loadMirrorIndex(root).entries["/docs/mixed.pdf"]).toBeDefined();
		expect(diagnosticsWith(result, "needs-ocr")).toEqual([]);
		expect(diagnosticsWith(result, "parser-warning")).toEqual([{ ...needsOcrDiagnostic, source: "/docs/mixed.pdf" }]);
	});
});

describe("syncParsedMirrors parseConcurrency", () => {
	it("sizes default parse concurrency safely by RAM and CPU cores", () => {
		const GIB = 1024 ** 3;
		expect(resolveDefaultParseConcurrency(8 * GIB, 8)).toBe(1);
		expect(resolveDefaultParseConcurrency(16 * GIB, 4)).toBe(1);
		expect(resolveDefaultParseConcurrency(16 * GIB, 8)).toBe(2);
		expect(resolveDefaultParseConcurrency(24 * GIB, 6)).toBe(2);
		expect(resolveDefaultParseConcurrency(32 * GIB, 12)).toBe(3);
	});

	it("overlaps local file parses up to parseConcurrency while preserving deterministic order", async () => {
		for (const name of ["a.txt", "b.txt", "c.txt", "d.txt"]) {
			writeFileSync(join(source, name), `body ${name}\n`);
		}
		let active = 0;
		let maxActive = 0;
		class SlowParser extends Parser {
			readonly name = "slow";
			readonly version = "1";
			readonly extensions = [".txt"];
			async parse(input: ParseInput): Promise<ParseOutput> {
				active += 1;
				maxActive = Math.max(maxActive, active);
				await new Promise((resolve) => setTimeout(resolve, 40));
				active -= 1;
				return { markdown: new TextDecoder().decode(input.bytes) };
			}
		}
		const seenProgress: string[] = [];
		const result = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: new ParserRegistry([new SlowParser()]),
			parseConcurrency: 2,
			onProgress: (p) => {
				if (p.currentVirtualPath) seenProgress.push(p.currentVirtualPath);
			},
		});
		expect(result).toMatchObject({ scanned: 4, written: 4, skipped: 0 });
		expect(maxActive).toBe(2);
		expect(seenProgress).toEqual(["/docs/a.txt", "/docs/b.txt", "/docs/c.txt", "/docs/d.txt"]);
	});
});
