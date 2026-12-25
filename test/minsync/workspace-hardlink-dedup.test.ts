import {
	copyFileSync,
	existsSync,
	lstatSync,
	mkdirSync,
	mkdtempSync,
	readFileSync,
	rmSync,
	utimesSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { cleanupStaleMinSyncInstallDirs } from "../../src/minsync/installer.ts";
import { minSyncDocumentPath, minSyncImageDocumentPath, minSyncVisualDocumentPath } from "../../src/minsync/paths.ts";
import { syncMinSyncWorkspace } from "../../src/minsync/workspace.ts";
import { parsedOutputPath, parsedVisualOutputPath } from "../../src/mirror/paths.ts";
import { seedMinSyncStage } from "../helpers/seed-minsync-stage.ts";

let root: string;
let source: string;
let minsyncWorkspace: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-hardlink-dedup-"));
	source = join(root, "docs");
	minsyncWorkspace = join(root, ".autorag", "minsync");
	mkdirSync(source, { recursive: true });
	mkdirSync(minsyncWorkspace, { recursive: true });
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

describe("MinSync workspace lossless hardlink deduplication", () => {
	it("hardlinks text mirrors, visual mirrors, and standalone raw images on same filesystem", async () => {
		if (process.platform === "win32") return;
		const docSource = join(source, "report.txt");
		const imgSource = join(source, "chart.png");
		writeFileSync(docSource, "quarterly storage report\n");
		writeFileSync(imgSource, Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]));

		const docParsed = parsedOutputPath(root, "/docs/report.txt");
		const imgMetaParsed = parsedOutputPath(root, "/docs/chart.png");
		mkdirSync(join(docParsed, ".."), { recursive: true });
		writeFileSync(docParsed, "quarterly storage report\n");
		writeFileSync(imgMetaParsed, "image metadata\n");
		const visualPath = parsedVisualOutputPath(root, "/docs/report.txt");
		mkdirSync(join(visualPath, ".."), { recursive: true });
		writeFileSync(visualPath, "visual description\n");

		await seedMinSyncStage(root, {
			version: 1,
			entries: {
				"/docs/report.txt": {
					virtualPath: "/docs/report.txt",
					sourcePath: docSource,
					outputPath: docParsed,
					parserName: "plain-text",
					sourceMtimeNs: 1,
					sourceSizeBytes: 25,
					updatedAt: "2026-01-01T00:00:00.000Z",
				},
				"/docs/chart.png": {
					virtualPath: "/docs/chart.png",
					sourcePath: imgSource,
					outputPath: imgMetaParsed,
					parserName: "image-metadata",
					sourceMtimeNs: 1,
					sourceSizeBytes: 8,
					updatedAt: "2026-01-01T00:00:00.000Z",
				},
			},
		});

		const result = syncMinSyncWorkspace(root, {
			workspacePath: minsyncWorkspace,
			stageRawImages: true,
		});
		expect(result.stagingFailed).toEqual([]);

		const stagedDoc = minSyncDocumentPath(minsyncWorkspace, "/docs/report.txt");
		const stagedVisual = minSyncVisualDocumentPath(minsyncWorkspace, "/docs/report.txt");
		const stagedImg = minSyncImageDocumentPath(minsyncWorkspace, "/docs/chart.png");

		expect(lstatSync(stagedDoc).ino).toBe(lstatSync(docParsed).ino);
		expect(lstatSync(stagedDoc).nlink).toBe(2);
		expect(lstatSync(stagedVisual).ino).toBe(lstatSync(visualPath).ino);
		expect(lstatSync(stagedVisual).nlink).toBe(2);
		expect(lstatSync(stagedImg).ino).toBe(lstatSync(imgSource).ino);
		expect(lstatSync(stagedImg).nlink).toBe(2);
	});

	it("coalesces detached same-device copies back to hardlinks across both unchanged and rewritten mirrors", async () => {
		if (process.platform === "win32") return;
		const docA = join(source, "alpha.txt");
		const docB = join(source, "beta.txt");
		writeFileSync(docA, "alpha identical body\n");
		writeFileSync(docB, "beta identical body\n");

		const parsedA = parsedOutputPath(root, "/docs/alpha.txt");
		const parsedB = parsedOutputPath(root, "/docs/beta.txt");
		mkdirSync(join(parsedA, ".."), { recursive: true });
		writeFileSync(parsedA, "alpha identical body\n");
		writeFileSync(parsedB, "beta identical body\n");

		await seedMinSyncStage(root, {
			version: 1,
			entries: {
				"/docs/alpha.txt": {
					virtualPath: "/docs/alpha.txt",
					sourcePath: docA,
					outputPath: parsedA,
					parserName: "plain-text",
					sourceMtimeNs: 1,
					sourceSizeBytes: 21,
					updatedAt: "2026-01-01T00:00:00.000Z",
				},
				"/docs/beta.txt": {
					virtualPath: "/docs/beta.txt",
					sourcePath: docB,
					outputPath: parsedB,
					parserName: "plain-text",
					sourceMtimeNs: 1,
					sourceSizeBytes: 20,
					updatedAt: "2026-01-01T00:00:00.000Z",
				},
			},
		});

		syncMinSyncWorkspace(root, { workspacePath: minsyncWorkspace });
		const stagedA = join(minsyncWorkspace, "files", "docs", "alpha.txt.md");
		const stagedB = join(minsyncWorkspace, "files", "docs", "beta.txt.md");

		rmSync(stagedA);
		copyFileSync(parsedA, stagedA);
		expect(lstatSync(stagedA).ino).not.toBe(lstatSync(parsedA).ino);
		expect(lstatSync(stagedA).nlink).toBe(1);

		const tmpB = join(root, "beta.new.md");
		writeFileSync(tmpB, "beta identical body\n");
		rmSync(parsedB);
		copyFileSync(tmpB, parsedB);
		rmSync(tmpB);
		expect(lstatSync(stagedB).ino).not.toBe(lstatSync(parsedB).ino);

		await seedMinSyncStage(root, {
			version: 1,
			entries: {
				"/docs/alpha.txt": {
					virtualPath: "/docs/alpha.txt",
					sourcePath: docA,
					outputPath: parsedA,
					parserName: "plain-text",
					sourceMtimeNs: 1,
					sourceSizeBytes: 21,
					updatedAt: "2026-01-01T00:00:00.000Z",
				},
				"/docs/beta.txt": {
					virtualPath: "/docs/beta.txt",
					sourcePath: docB,
					outputPath: parsedB,
					parserName: "plain-text",
					sourceMtimeNs: 1,
					sourceSizeBytes: 20,
					updatedAt: "2026-01-02T00:00:00.000Z",
				},
			},
		});

		syncMinSyncWorkspace(root, { workspacePath: minsyncWorkspace });

		expect(lstatSync(stagedA).ino).toBe(lstatSync(parsedA).ino);
		expect(lstatSync(stagedA).nlink).toBe(2);
		expect(readFileSync(stagedA, "utf8")).toBe("alpha identical body\n");

		expect(lstatSync(stagedB).ino).toBe(lstatSync(parsedB).ino);
		expect(lstatSync(stagedB).nlink).toBe(2);
		expect(readFileSync(stagedB, "utf8")).toBe("beta identical body\n");
	});

	it("re-hardlinks multi-chunk detached files and replaces when a late byte differs", async () => {
		if (process.platform === "win32") return;
		const bigSource = join(source, "large.txt");
		const chunk = Buffer.alloc(160 * 1024, 0x61);
		writeFileSync(bigSource, chunk);
		const bigParsed = parsedOutputPath(root, "/docs/large.txt");
		mkdirSync(join(bigParsed, ".."), { recursive: true });
		writeFileSync(bigParsed, chunk);

		await seedMinSyncStage(root, {
			version: 1,
			entries: {
				"/docs/large.txt": {
					virtualPath: "/docs/large.txt",
					sourcePath: bigSource,
					outputPath: bigParsed,
					parserName: "plain-text",
					sourceMtimeNs: 1,
					sourceSizeBytes: chunk.length,
					updatedAt: "2026-01-01T00:00:00.000Z",
				},
			},
		});

		syncMinSyncWorkspace(root, { workspacePath: minsyncWorkspace });
		const stagedBig = minSyncDocumentPath(minsyncWorkspace, "/docs/large.txt");
		rmSync(stagedBig);
		writeFileSync(stagedBig, chunk);
		expect(lstatSync(stagedBig).ino).not.toBe(lstatSync(bigParsed).ino);

		syncMinSyncWorkspace(root, { workspacePath: minsyncWorkspace });
		expect(lstatSync(stagedBig).ino).toBe(lstatSync(bigParsed).ino);
		expect(lstatSync(stagedBig).nlink).toBe(2);

		rmSync(stagedBig);
		const mutated = Buffer.from(chunk);
		mutated[mutated.length - 1] = 0x62;
		writeFileSync(stagedBig, mutated);
		expect(lstatSync(stagedBig).ino).not.toBe(lstatSync(bigParsed).ino);

		const nextMtime = new Date(Date.now() + 5_000);
		utimesSync(bigParsed, nextMtime, nextMtime);
		await seedMinSyncStage(root, {
			version: 1,
			entries: {
				"/docs/large.txt": {
					virtualPath: "/docs/large.txt",
					sourcePath: bigSource,
					outputPath: bigParsed,
					parserName: "plain-text",
					sourceMtimeNs: 2,
					sourceSizeBytes: chunk.length,
					updatedAt: "2026-01-02T00:00:00.000Z",
				},
			},
		});

		syncMinSyncWorkspace(root, { workspacePath: minsyncWorkspace });
		expect(lstatSync(stagedBig).ino).toBe(lstatSync(bigParsed).ino);
		expect(lstatSync(stagedBig).nlink).toBe(2);
		expect(readFileSync(stagedBig).equals(chunk)).toBe(true);
	});

	it("removes stale .autorag-minsync-install-* directories without touching binaries or other folders", () => {
		const binDir = join(root, ".autorag", "bin");
		mkdirSync(join(binDir, ".autorag-minsync-install-abc123"), { recursive: true });
		mkdirSync(join(binDir, ".autorag-minsync-install-def456"), { recursive: true });
		mkdirSync(join(binDir, "keep-dir"), { recursive: true });
		writeFileSync(join(binDir, ".autorag-minsync-install-abc123", "minsync.tar.gz"), "stale");
		writeFileSync(join(binDir, "minsync"), "bin");

		const removed = cleanupStaleMinSyncInstallDirs(binDir);
		expect(removed).toBe(2);
		expect(existsSync(join(binDir, ".autorag-minsync-install-abc123"))).toBe(false);
		expect(existsSync(join(binDir, ".autorag-minsync-install-def456"))).toBe(false);
		expect(existsSync(join(binDir, "minsync"))).toBe(true);
		expect(existsSync(join(binDir, "keep-dir"))).toBe(true);
	});
});
