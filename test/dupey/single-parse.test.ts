import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import {
	findByteExactDuplicates,
	loadExactDuplicateMap,
	scanMirrorsWithDupey,
	scanWithDupey,
	scanWorkspaceMirrorsWithDupey,
} from "../../src/dupey/index.ts";
import { loadMirrorIndex } from "../../src/mirror/index.ts";

let workspace: string;
let docsDir: string;

beforeEach(() => {
	workspace = realpathSync(mkdtempSync(join(tmpdir(), "autorag-single-parse-")));
	docsDir = join(workspace, "docs");
	mkdirSync(docsDir, { recursive: true });
});

afterEach(() => {
	rmSync(workspace, { recursive: true, force: true });
});

describe("single-parse exact duplicate detection and dupey mirror adapters", () => {
	it("groups byte-identical files by size and SHA-256 while keeping the newest copy", async () => {
		const older = join(docsDir, "a-old.txt");
		const newer = join(docsDir, "b-new.txt");
		const unique = join(docsDir, "c-unique.txt");
		writeFileSync(older, "exact same bytes\n");
		writeFileSync(newer, "exact same bytes\n");
		writeFileSync(unique, "completely different content\n");
		utimesSync(older, 100, 100);
		utimesSync(newer, 200, 200);

		const result = await findByteExactDuplicates([
			{ sourcePath: older, sizeBytes: 17, mtimeMs: 100_000 },
			{ sourcePath: newer, sizeBytes: 17, mtimeMs: 200_000 },
			{ sourcePath: unique, sizeBytes: 29, mtimeMs: 300_000 },
		]);

		expect([...result.excluded]).toEqual([older]);
		expect(result.records).toEqual([
			expect.objectContaining({ duplicatePath: older, keeperPath: newer, byteHash: expect.any(String) }),
		]);
	});

	it("passes --images-only when scanWithDupey is requested for images only", async () => {
		const captured: string[][] = [];
		await scanWithDupey(docsDir, {
			imagesOnly: true,
			run: async (args) => {
				captured.push([...args]);
				return JSON.stringify({ dir: docsDir, files: [], families: [], errors: [] });
			},
		});
		expect(captured).toEqual([["scan", resolve(docsDir), "--json", "--images-only"]]);
	});

	it("runs single-parse dedup without invoking dupey before parsing and passes mirrors + skipped exact duplicates to scan-mirrors", async () => {
		const older = join(docsDir, "report_old.txt");
		const newer = join(docsDir, "report_new.txt");
		const near = join(docsDir, "report_v2.md");
		writeFileSync(older, "quarterly revenue report 2026 Q4 summary\n");
		writeFileSync(newer, "quarterly revenue report 2026 Q4 summary\n");
		writeFileSync(near, "quarterly revenue report 2026 Q4 summary with appendix\n");
		utimesSync(older, 10, 10);
		utimesSync(newer, 20, 20);
		utimesSync(near, 30, 30);

		const agent = new AutoRAGAgent({
			searchPaths: [docsDir],
			memoryPath: join(workspace, "memory.json"),
			workspacePath: workspace,
			lightfind: false,
			minSync: { autoInstall: false },
			exactDuplicateMode: "single-parse",
		});

		const refreshed = await agent.refresh(true, { methods: ["parsed"] });
		expect(refreshed.scanned).toBe(3);
		const index = loadMirrorIndex(workspace);
		expect(index.entries["/docs/report_new.txt"]).toBeDefined();
		expect(index.entries["/docs/report_v2.md"]).toBeDefined();
		expect(index.entries["/docs/report_old.txt"]).toBeUndefined();
		expect(loadExactDuplicateMap(workspace)).toEqual([
			expect.objectContaining({ duplicatePath: older, keeperPath: newer }),
		]);

		let capturedManifest: { dir: string; entries: Array<{ source_path: string; text_path: string | null }> } | null =
			null;
		await scanWorkspaceMirrorsWithDupey(workspace, {
			run: async (args) => {
				expect(args[0]).toBe("scan-mirrors");
				expect(args[2]).toBe("--json");
				capturedManifest = JSON.parse(readFileSync(args[1] as string, "utf8"));
				return JSON.stringify({ dir: workspace, files: [], families: [], errors: [] });
			},
		});
		expect(capturedManifest).not.toBeNull();
		const entries = capturedManifest!.entries;
		expect(entries).toHaveLength(3);
		const oldEntry = entries.find((e) => e.source_path === older);
		const newEntry = entries.find((e) => e.source_path === newer);
		expect(oldEntry?.text_path).toBe(newEntry?.text_path);
		expect(oldEntry?.text_path).not.toBeNull();
	});

	it("returns empty scan result without spawning dupey when mirror list is empty", async () => {
		let called = false;
		const result = await scanMirrorsWithDupey(workspace, [], {
			run: async () => {
				called = true;
				return "{}";
			},
		});
		expect(called).toBe(false);
		expect(result.files).toEqual([]);
		expect(result.families).toEqual([]);
	});
});
