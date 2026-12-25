import { mkdirSync, mkdtempSync, rmSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { recordStructuredResultsSession } from "../../src/agent/search-documents.ts";
import { evidenceFor } from "../../src/cli/commands/evidence.ts";
import { createAutoRAGLite } from "../../src/core.ts";
import { loadMemoryContext } from "../../src/memory/context.ts";
import type { JudgedEvidenceRecord } from "../../src/memory/judged-evidence.ts";
import { RetrievalMemory } from "../../src/memory/memory.ts";
import { captureLocalSourceVersion, SourceVerifier } from "../../src/retrieval/source-provenance.ts";

let root: string;
let docs: string;
let memoryPath: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-source-revalidation-"));
	docs = join(root, "docs");
	mkdirSync(docs, { recursive: true });
	memoryPath = join(root, "memory.json");
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

let counter = 0;

function record(overrides: Partial<JudgedEvidenceRecord> = {}): JudgedEvidenceRecord {
	counter += 1;
	const sessionId = overrides.sessionId ?? `session-${counter}`;
	return {
		id: `${sessionId}:posix:e${counter}`,
		sessionId,
		conversationId: "past",
		question: "budget memo owner",
		searchQuery: "budget memo owner",
		method: "minsync",
		source: join(docs, "fact.md"),
		stableEvidenceId: `minsync:e${counter}`,
		resultNumber: 1,
		title: `Title ${counter}`,
		excerpt: `Excerpt ${counter}`,
		probability: 0.9,
		createdAt: counter,
		...overrides,
	};
}

function memoryWith(records: readonly JudgedEvidenceRecord[]): RetrievalMemory {
	const memory = new RetrievalMemory({ storagePath: memoryPath });
	memory.load();
	memory.recordJudgedEvidence(records);
	return memory;
}

describe("reused local source revalidation in memory context", () => {
	it("omits modified, deleted, excluded and legacy records and reports each source once", async () => {
		const unchanged = join(docs, "unchanged.md");
		const modified = join(docs, "modified.md");
		const deleted = join(docs, "deleted.md");
		const excluded = join(docs, "excluded.md");
		const legacy = join(docs, "legacy.md");
		for (const [path, content] of [
			[unchanged, "unchanged content"],
			[modified, "original content"],
			[deleted, "deleted content"],
			[excluded, "excluded content"],
			[legacy, "legacy content"],
		] as const) {
			writeFileSync(path, content);
		}
		const unchangedVersion = captureLocalSourceVersion(unchanged);
		const modifiedVersion = captureLocalSourceVersion(modified);
		const deletedVersion = captureLocalSourceVersion(deleted);
		const excludedVersion = captureLocalSourceVersion(excluded);
		writeFileSync(modified, "modified content");
		unlinkSync(deleted);

		const memory = memoryWith([
			record({
				conversationId: "current",
				source: unchanged,
				title: "Visible unchanged",
				sourceVersion: unchangedVersion,
			}),
			record({
				conversationId: "current",
				source: modified,
				title: "Omitted modified A",
				sourceVersion: modifiedVersion,
			}),
			record({
				conversationId: "current",
				source: modified,
				title: "Omitted modified B",
				sourceVersion: modifiedVersion,
			}),
			record({ conversationId: "past", source: deleted, title: "Omitted deleted", sourceVersion: deletedVersion }),
			record({
				conversationId: "past",
				source: excluded,
				title: "Omitted excluded",
				sourceVersion: excludedVersion,
			}),
			record({ conversationId: "past", source: legacy, title: "Omitted legacy" }),
			record({ conversationId: "past", source: unchanged, title: "Visible past", sourceVersion: unchangedVersion }),
		]);
		const verifier = new SourceVerifier({
			scope: { searchPaths: [docs], excludePaths: [excluded] },
		});

		const context = await loadMemoryContext(memory, "budget memo owner", {
			conversationId: "current",
			verifySource: (candidate) => verifier.verify(candidate.source, candidate.sourceVersion),
		});

		expect(context.current.map((entry) => entry.title)).toEqual(["Visible unchanged"]);
		expect(context.similar.flatMap((question) => question.records.map((entry) => entry.title))).toEqual([
			"Visible past",
		]);
		expect(context.sourceIssues).toEqual(
			expect.arrayContaining([
				{ source: modified, status: "modified" },
				{ source: deleted, status: "deleted" },
				{ source: excluded, status: "access-denied" },
				{ source: legacy, status: "unverifiable" },
			]),
		);
		expect(context.sourceIssues).toHaveLength(4);
		expect(context.text).toContain("Visible unchanged");
		expect(context.text).toContain("Visible past");
		expect(context.text).not.toContain("Omitted modified");
		expect(context.text).not.toContain("Omitted deleted");
		expect(context.text).not.toContain("Omitted excluded");
		expect(context.text).not.toContain("Omitted legacy");
		expect(context.text).toContain("Omitted Reused Evidence");
		expect(context.text).toContain("unverifiable (no recorded version)");
		// Each source is read at most once: unchanged + modified are hashed; deleted, excluded and legacy are not read.
		expect(verifier.reads).toBe(2);
		expect(context.empty).toBe(false);
	});

	it("keeps the stored sourceVersion in judged evidence and evidence chunks", () => {
		const file = join(docs, "stored.md");
		writeFileSync(file, "stored content");
		const sourceVersion = captureLocalSourceVersion(file);
		const memory = memoryWith([record({ source: file, sourceVersion })]);
		recordStructuredResultsSession(
			"s1",
			"stored query",
			{
				answer: "Stored answer [1].",
				results: [
					{
						number: 1,
						title: "Stored result",
						summary: "Stored summary",
						evidence: [{ excerpt: "stored content" }],
					},
				],
				mapping: [
					{
						number: 1,
						source: file,
						method: "minsync",
						content: "stored content",
						evidenceRefs: [{ method: "minsync", source: file, excerpt: "stored content", sourceVersion }],
					},
				],
				warnings: [],
			},
			memory,
		);

		const reloaded = new RetrievalMemory({ storagePath: memoryPath });
		reloaded.load();
		expect(reloaded.getJudgedEvidence()[0]?.sourceVersion).toEqual(sourceVersion);
		expect(reloaded.getSchema().evidenceChunks[0]?.sourceVersion).toEqual(sourceVersion);

		writeFileSync(file, "changed stored content");
		const view = evidenceFor(reloaded.getSchema(), "s1", undefined, { scope: { searchPaths: [docs] } });
		expect(view.results[0]?.chunks[0]).toMatchObject({
			source: file,
			sourceVersion,
			verification: { status: "modified" },
		});
	});

	it("captures provenance when a fresh lite report is recorded and verifies it through evidenceFor", () => {
		const file = join(docs, "report.md");
		writeFileSync(file, "report body");
		const configPath = join(root, "config.json");
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [docs],
				workspacePath: root,
				memoryPath,
				minSync: { autoInstall: false },
				lightfind: false,
			}),
		);
		const lite = createAutoRAGLite({ flags: { config: configPath }, cwd: root });
		const response = lite.recordReport("report query", {
			answer: "Report answer [1].",
			results: [{ number: 1, title: "Report", summary: "Report summary", evidence: [{ excerpt: "report body" }] }],
			mapping: [
				{
					number: 1,
					source: file,
					method: "minsync",
					content: "report body",
					evidenceRefs: [{ method: "minsync", source: file, excerpt: "report body" }],
				},
			],
			warnings: [],
		});
		const scope = { scope: { searchPaths: [docs] } };
		const before = evidenceFor(lite.getMemorySchema(), response.sessionId, undefined, scope);
		expect(before.results[0]?.chunks[0]).toMatchObject({
			source: file,
			sourceVersion: { kind: "local-file" },
			verification: { status: "unchanged" },
		});

		writeFileSync(file, "changed report body");
		const after = evidenceFor(lite.getMemorySchema(), response.sessionId, undefined, scope);
		expect(after.results[0]?.chunks[0]).toMatchObject({ verification: { status: "modified" } });
	});
});
