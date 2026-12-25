import { createHash } from "node:crypto";
import { mkdtempSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { runEvidence } from "../../src/cli/commands/evidence.ts";
import type { CommandContext } from "../../src/cli/commands/types.ts";
import { captureLocalSourceVersion } from "../../src/retrieval/source-provenance.ts";

let root: string;
let configPath: string;
let memoryPath: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-evidence-"));
	configPath = join(root, "config.json");
	memoryPath = join(root, "memory.json");
	writeFileSync(
		configPath,
		JSON.stringify({
			searchPaths: [root],
			workspacePath: root,
			memoryPath,
			minSync: { autoInstall: false },
		}),
	);
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

function makeCtx(positionals: string[], flags: Record<string, string | boolean> = {}, json = true) {
	const stdout: string[] = [];
	const stderr: string[] = [];
	const ctx: CommandContext = {
		positionals,
		flags: { config: configPath, ...flags },
		json,
		debug: false,
		cwd: root,
		stdout: (line) => stdout.push(line),
		stderr: (line) => stderr.push(line),
	};
	return { ctx, stdout, stderr };
}

describe("autorag evidence", () => {
	it("returns persisted raw chunks for a session and result", async () => {
		writeFileSync(
			memoryPath,
			JSON.stringify({
				version: 5,
				curatedResults: [
					{
						resultId: "session-1:1",
						sessionId: "session-1",
						number: 1,
						query: "alpha",
						title: "Alpha",
						summary: "summary",
						resultHash: "hash",
						evidenceIds: ["minsync:chunk-1"],
						createdAt: 1,
					},
				],
				evidenceChunks: [
					{
						stableEvidenceId: "minsync:chunk-1",
						method: "minsync",
						source: "/docs/alpha.md",
						content: "raw chunk body",
						excerptHash: "hash",
						firstSeenAt: 1,
						lastSeenAt: 1,
						chunkIndex: 3,
					},
				],
				judgedEvidence: [],
				insights: [],
				pendingInsightEntries: [],
				warnings: [],
			}),
		);
		const { ctx, stdout } = makeCtx(["session-1"], { result: "1" });
		expect(await runEvidence(ctx)).toBe(0);
		const output = JSON.parse(stdout[0]);
		expect(output.results[0].chunks[0]).toMatchObject({
			source: "/docs/alpha.md",
			content: "raw chunk body",
			chunkIndex: 3,
		});
	});

	it("shows the stored version and the current verification of a cited local source", async () => {
		const file = join(root, "fact.md");
		writeFileSync(file, "original body");
		const sourceVersion = captureLocalSourceVersion(file);
		writeFileSync(file, "changed body");
		writeFileSync(
			memoryPath,
			JSON.stringify({
				version: 5,
				curatedResults: [
					{
						resultId: "session-local:1",
						sessionId: "session-local",
						number: 1,
						query: "alpha",
						title: "Alpha",
						summary: "summary",
						resultHash: "hash",
						evidenceIds: ["minsync:chunk-local"],
						createdAt: 1,
					},
				],
				evidenceChunks: [
					{
						stableEvidenceId: "minsync:chunk-local",
						method: "minsync",
						source: file,
						content: "original body",
						excerptHash: "hash",
						firstSeenAt: 1,
						lastSeenAt: 1,
						sourceVersion,
					},
				],
				judgedEvidence: [],
				insights: [],
				pendingInsightEntries: [],
				warnings: [],
			}),
		);
		const { ctx, stdout } = makeCtx(["session-local"]);

		expect(await runEvidence(ctx)).toBe(0);
		const output = JSON.parse(stdout[0]);
		expect(output.results[0].chunks[0]).toMatchObject({
			source: file,
			sourceVersion,
			verification: {
				status: "modified",
				currentSha256: createHash("sha256").update("changed body").digest("hex"),
			},
		});
	});

	it("renders stored and current verification fields in plain text output", async () => {
		const unchangedFile = join(root, "unchanged.md");
		const changedFile = join(root, "changed.md");
		const excludedFile = join(root, "excluded.md");
		const deletedFile = join(root, "deleted.md");
		const unversionedFile = join(root, "unversioned.md");
		writeFileSync(unchangedFile, "unchanged body");
		writeFileSync(changedFile, "original body");
		writeFileSync(excludedFile, "excluded body");
		writeFileSync(deletedFile, "deleted body");
		writeFileSync(unversionedFile, "unversioned body");
		const unchangedVersion = captureLocalSourceVersion(unchangedFile);
		const changedVersion = captureLocalSourceVersion(changedFile);
		const excludedVersion = captureLocalSourceVersion(excludedFile);
		const deletedVersion = captureLocalSourceVersion(deletedFile);
		if (
			unchangedVersion === undefined ||
			changedVersion === undefined ||
			excludedVersion === undefined ||
			deletedVersion === undefined
		) {
			throw new Error("local source versions were not captured");
		}
		writeFileSync(changedFile, "changed body");
		rmSync(deletedFile);
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [root],
				excludePaths: [excludedFile],
				workspacePath: root,
				memoryPath,
				minSync: { autoInstall: false },
			}),
		);
		const changedStat = statSync(changedFile);
		const currentVersion = `${changedStat.size}:${changedStat.mtimeMs}`;
		const currentSha256 = createHash("sha256").update("changed body").digest("hex");
		writeFileSync(
			memoryPath,
			JSON.stringify({
				version: 5,
				curatedResults: [
					{
						resultId: "session-text:1",
						sessionId: "session-text",
						number: 1,
						query: "alpha",
						title: "Alpha",
						summary: "summary",
						resultHash: "hash",
						evidenceIds: [
							"minsync:chunk-unchanged",
							"minsync:chunk-changed",
							"minsync:chunk-excluded",
							"minsync:chunk-deleted",
							"minsync:chunk-unversioned",
						],
						createdAt: 1,
					},
				],
				evidenceChunks: [
					{
						stableEvidenceId: "minsync:chunk-unchanged",
						method: "minsync",
						source: unchangedFile,
						content: "unchanged body",
						excerptHash: "hash",
						firstSeenAt: 1,
						lastSeenAt: 1,
						sourceVersion: unchangedVersion,
					},
					{
						stableEvidenceId: "minsync:chunk-changed",
						method: "minsync",
						source: changedFile,
						content: "original body",
						excerptHash: "hash",
						firstSeenAt: 1,
						lastSeenAt: 1,
						sourceVersion: changedVersion,
					},
					{
						stableEvidenceId: "minsync:chunk-excluded",
						method: "minsync",
						source: excludedFile,
						content: "excluded body",
						excerptHash: "hash",
						firstSeenAt: 1,
						lastSeenAt: 1,
						sourceVersion: excludedVersion,
					},
					{
						stableEvidenceId: "minsync:chunk-deleted",
						method: "minsync",
						source: deletedFile,
						content: "deleted body",
						excerptHash: "hash",
						firstSeenAt: 1,
						lastSeenAt: 1,
						sourceVersion: deletedVersion,
					},
					{
						stableEvidenceId: "minsync:chunk-unversioned",
						method: "minsync",
						source: unversionedFile,
						content: "unversioned body",
						excerptHash: "hash",
						firstSeenAt: 1,
						lastSeenAt: 1,
					},
				],
				judgedEvidence: [],
				insights: [],
				pendingInsightEntries: [],
				warnings: [],
			}),
		);
		const { ctx, stdout } = makeCtx(["session-text"], {}, false);

		expect(await runEvidence(ctx)).toBe(0);
		const text = stdout.join("\n");
		const linesFor = (file: string): string[] => {
			const start = text.indexOf(`  source: ${file}\n`);
			expect(start).toBeGreaterThanOrEqual(0);
			const end = text.indexOf("\n  source: ", start + 1);
			return text.slice(start, end === -1 ? undefined : end).split("\n");
		};

		expect(linesFor(unchangedFile)).toEqual(
			expect.arrayContaining([
				`  sourceVersion: ${unchangedVersion.version}`,
				`  sourceSha256: ${unchangedVersion.sha256}`,
				"  verification: unchanged",
			]),
		);
		expect(linesFor(changedFile)).toEqual(
			expect.arrayContaining([
				`  sourceVersion: ${changedVersion.version}`,
				`  sourceSha256: ${changedVersion.sha256}`,
				"  verification: modified",
				`  currentVersion: ${currentVersion}`,
				`  currentSha256: ${currentSha256}`,
			]),
		);
		expect(linesFor(excludedFile)).toEqual(
			expect.arrayContaining([
				`  sourceVersion: ${excludedVersion.version}`,
				"  verification: access denied",
				"  verificationReason: excluded",
			]),
		);
		expect(linesFor(deletedFile)).toEqual(
			expect.arrayContaining([`  sourceVersion: ${deletedVersion.version}`, "  verification: deleted"]),
		);
		const unversionedLines = linesFor(unversionedFile);
		expect(unversionedLines).toContain("  verification: unverifiable (no recorded version)");
		expect(unversionedLines.some((line) => line.startsWith("  sourceVersion:"))).toBe(false);
	});

	it("returns usage error for an unknown session", async () => {
		const { ctx, stderr } = makeCtx(["missing"]);
		expect(await runEvidence(ctx)).toBe(2);
		expect(stderr.join("\n")).toContain("No evidence found");
	});
});
