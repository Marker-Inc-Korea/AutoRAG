import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { JudgedEvidenceRecord } from "../../src/memory/judged-evidence.ts";
import { RetrievalMemory, type SessionRecordInput } from "../../src/memory/memory.ts";
import { configureSecretRedaction } from "../../src/privacy/index.ts";

const RRN = "850314-1036308";
const PHONE = "010-2246-6025";

let root: string;
let storagePath: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-memory-redaction-"));
	storagePath = join(root, "memory.json");
});

afterEach(() => {
	configureSecretRedaction(undefined);
	rmSync(root, { recursive: true, force: true });
});

const session: SessionRecordInput = {
	sessionId: "session-1",
	query: `whose number is ${RRN}`,
	results: [
		{
			number: 1,
			title: "Onboarding",
			summary: `contact ${PHONE}`,
			content: `contact ${PHONE}`,
			method: "search",
			source: "/docs/a.md",
			evidenceRefs: [
				{ method: "search", source: "/docs/a.md", content: `resident ${RRN}`, stableEvidenceId: "search:1" },
			],
		},
	],
};

const judged: JudgedEvidenceRecord = {
	id: "session-1:search:1",
	sessionId: "session-1",
	conversationId: "conversation-1",
	question: `whose number is ${RRN}`,
	searchQuery: RRN,
	method: "search",
	source: "/docs/a.md",
	stableEvidenceId: "search:1",
	resultNumber: 1,
	title: "Onboarding",
	excerpt: `resident ${RRN}, contact ${PHONE}`,
	probability: 0.9,
	createdAt: 1,
};

function record(memory: RetrievalMemory): void {
	memory.recordCuratedResultsSession(session);
	memory.recordJudgedEvidence([judged]);
}

describe("RetrievalMemory save with PII masking", () => {
	it("writes the file as recorded when masking is off", () => {
		const memory = new RetrievalMemory({ storagePath });
		memory.load();
		record(memory);
		memory.save();
		const file = readFileSync(storagePath, "utf-8");
		expect(file).toContain(RRN);
		expect(file).toContain(PHONE);
	});

	it("masks the persisted file and keeps record ids", () => {
		configureSecretRedaction({ pii: true });
		const memory = new RetrievalMemory({ storagePath });
		memory.load();
		record(memory);
		memory.save();
		const file = readFileSync(storagePath, "utf-8");
		expect(file).not.toContain(RRN);
		expect(file).not.toContain(PHONE);

		const reloaded = new RetrievalMemory({ storagePath });
		reloaded.load();
		const schema = reloaded.getSchema();
		expect(schema.curatedResults.map((entry) => entry.resultId)).toEqual(
			memory.getSchema().curatedResults.map((entry) => entry.resultId),
		);
		expect(schema.evidenceChunks.map((entry) => entry.stableEvidenceId)).toEqual(["search:1"]);
		expect(reloaded.getJudgedEvidence().map((entry) => entry.id)).toEqual([judged.id]);
		expect(reloaded.getJudgedEvidence()[0]?.excerpt).toBe("resident [REDACTED:kr-rrn], contact [REDACTED:kr-phone]");
	});

	it("keeps sources and evidence ids that look like PII while masking the text beside them", () => {
		configureSecretRedaction({ pii: true });
		const source = "/docs/kim.minsu@example.com/010-2246-6025.md";
		const stableEvidenceId = `search:${source}:1`;
		const record = (memory: RetrievalMemory): void => {
			memory.recordCuratedResultsSession({
				sessionId: "session-2",
				query: `mail kim.minsu@example.com`,
				results: [
					{
						number: 1,
						title: "Contact",
						summary: `contact ${PHONE}`,
						content: `contact ${PHONE}`,
						method: "search",
						source,
						evidenceRefs: [{ method: "search", source, content: `contact ${PHONE}`, stableEvidenceId }],
					},
				],
			});
			memory.recordJudgedEvidence([{ ...judged, id: `session-2:${stableEvidenceId}`, source, stableEvidenceId }]);
		};
		const memory = new RetrievalMemory({ storagePath });
		memory.load();
		record(memory);
		memory.save();

		const again = new RetrievalMemory({ storagePath });
		again.load();
		record(again);
		again.save();

		const reloaded = new RetrievalMemory({ storagePath });
		reloaded.load();
		const schema = reloaded.getSchema();
		expect(schema.evidenceChunks.map((entry) => [entry.source, entry.stableEvidenceId])).toEqual([
			[source, stableEvidenceId],
		]);
		expect(reloaded.getJudgedEvidence().map((entry) => [entry.id, entry.source, entry.stableEvidenceId])).toEqual([
			[`session-2:${stableEvidenceId}`, source, stableEvidenceId],
		]);
		expect(schema.curatedResults).toHaveLength(1);
		expect(schema.curatedResults[0]?.summary).toBe("contact [REDACTED:kr-phone]");
	});

	it("does not duplicate records when the same evidence is recorded again after a masked save", () => {
		configureSecretRedaction({ pii: true });
		const first = new RetrievalMemory({ storagePath });
		first.load();
		record(first);
		first.save();
		record(first);
		first.save();

		const second = new RetrievalMemory({ storagePath });
		second.load();
		record(second);
		second.save();

		const reloaded = new RetrievalMemory({ storagePath });
		reloaded.load();
		const schema = reloaded.getSchema();
		expect(schema.curatedResults).toHaveLength(1);
		expect(schema.evidenceChunks).toHaveLength(1);
		expect(schema.judgedEvidence).toHaveLength(1);
		expect(readFileSync(storagePath, "utf-8")).not.toContain(RRN);
	});

	it("follows the secret switch too, so memory.json matches what the other boundaries store", () => {
		const key = `AKIA${"WXYZ".repeat(4)}`;
		configureSecretRedaction({ redact: true });
		const memory = new RetrievalMemory({ storagePath });
		memory.load();
		memory.recordJudgedEvidence([{ ...judged, excerpt: `rotate ${key} for ${RRN}` }]);
		memory.save();
		const file = readFileSync(storagePath, "utf-8");
		expect(file).not.toContain(key);
		expect(file).toContain(RRN);
	});

	it("masks records written before masking was turned on at the next save", () => {
		const before = new RetrievalMemory({ storagePath });
		before.load();
		record(before);
		before.save();
		expect(readFileSync(storagePath, "utf-8")).toContain(RRN);

		configureSecretRedaction({ pii: true });
		const after = new RetrievalMemory({ storagePath });
		after.load();
		after.save();
		const file = readFileSync(storagePath, "utf-8");
		expect(file).not.toContain(RRN);
		expect(file).not.toContain(PHONE);
	});
});
