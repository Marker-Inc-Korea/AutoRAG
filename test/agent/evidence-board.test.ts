import { describe, expect, it, vi } from "vitest";
import {
	cleanExcerptSnippet,
	type EvidenceBoardSnapshot,
	EvidenceBoardTracker,
	type ReadingFocusUpdate,
} from "../../src/agent/evidence-board.ts";
import type { VersionFamilyLookup } from "../../src/dupey/version-family-index.ts";

function fakeVersionLookup(entries: Record<string, Partial<VersionFamilyLookup>>) {
	return (sourcePath: string): VersionFamilyLookup | undefined => {
		const hit = entries[sourcePath];
		if (hit === undefined) return undefined;
		return {
			path: sourcePath,
			head: hit.head ?? sourcePath,
			isLatest: hit.isLatest ?? true,
			relation: hit.relation ?? "latest",
			familySize: hit.familySize ?? 2,
			others: hit.others ?? [],
			editedAfterHead: hit.editedAfterHead ?? false,
		};
	};
}

describe("cleanExcerptSnippet", () => {
	it("strips leading parsed-mirror headers, markdown table rules, and collapses whitespace", () => {
		const raw = "files/docs/budget.xlsx.md\n| Col A | Col B |\n|---|---|\n|   Total   |   1200   |\n\nExtra   line";
		const cleaned = cleanExcerptSnippet(raw);
		expect(cleaned).not.toContain("files/docs/budget.xlsx.md");
		expect(cleaned).not.toContain("---");
		expect(cleaned).not.toContain("\n");
		expect(cleaned).toContain("Total");
		expect(cleaned).toContain("1200");
	});
});

describe("EvidenceBoardTracker", () => {
	it("coalesces incremental discovery arrivals and flushes immediately on rerank with rank deltas and version tags", () => {
		let now = 1000;
		const boards: EvidenceBoardSnapshot[] = [];
		const focuses: ReadingFocusUpdate[] = [];
		const tracker = new EvidenceBoardTracker({
			now: () => now,
			throttleMs: 120,
			versionLookup: fakeVersionLookup({
				"/docs/contract_v3.md": { head: "/docs/contract_v3.md", isLatest: true, relation: "latest", familySize: 2 },
				"/docs/contract_v1.pdf": { head: "/docs/contract_v3.md", isLatest: false, relation: "near", familySize: 2 },
			}),
			onBoard: (board) => boards.push(board),
			onFocus: (focus) => focuses.push(focus),
		});

		tracker.addLightFindHits([
			{ path: "/docs/contract_v1.pdf", name: "contract_v1.pdf", score: 0.9 },
			{ path: "/docs/notes.md", name: "notes.md", score: 0.7 },
		]);
		expect(boards).toHaveLength(1);
		expect(boards[0]?.stage).toBe("discovering");
		expect(boards[0]?.candidates.map((c) => c.source)).toEqual(["/docs/contract_v1.pdf", "/docs/notes.md"]);

		now += 50;
		tracker.addRetrievalResults("minsync", [
			{
				id: "m1",
				source: "/docs/contract_v1.pdf",
				content: "Original penalty clause is 5%",
				score: 0.85,
				metadata: { method: "minsync", pageStart: 3 },
			},
			{
				id: "m2",
				source: "/docs/budget.xlsx",
				content: "Q3 budget allocation",
				score: 0.72,
				metadata: { method: "minsync" },
			},
			{
				id: "m3",
				source: "/docs/contract_v3.md",
				content: "Amendment 3 reduces penalty to 2%",
				score: 0.61,
				metadata: { method: "minsync", lineNumber: 14 },
			},
		]);
		expect(boards).toHaveLength(1);

		now += 100;
		tracker.flushIfDirty();
		expect(boards).toHaveLength(2);
		expect(boards[1]?.candidates.find((c) => c.source === "/docs/contract_v1.pdf")?.locator).toBe("p.3");

		now += 40;
		tracker.applyReranked([
			{
				id: "m3",
				source: "/docs/contract_v3.md",
				content: "Amendment 3 reduces penalty to 2%",
				score: 0.98,
				metadata: { method: "minsync", lineNumber: 14 },
			},
			{
				id: "m1",
				source: "/docs/contract_v1.pdf",
				content: "Original penalty clause is 5%",
				score: 0.81,
				metadata: { method: "minsync", pageStart: 3 },
			},
			{
				id: "m2",
				source: "/docs/budget.xlsx",
				content: "Q3 budget allocation",
				score: 0.65,
				metadata: { method: "minsync" },
			},
		]);

		expect(boards).toHaveLength(3);
		const reranked = boards[2];
		expect(reranked?.stage).toBe("reranking");
		const top = reranked?.candidates[0];
		expect(top?.source).toBe("/docs/contract_v3.md");
		expect(top?.rank).toBe(1);
		expect(top?.previousRank).toBe(4);
		expect(top?.versionRelation).toBe("latest");

		const older = reranked?.candidates[1];
		expect(older?.source).toBe("/docs/contract_v1.pdf");
		expect(older?.versionRelation).toBe("near-duplicate");
		expect(older?.activity).toBe("superseded");
		expect(focuses).toHaveLength(0);
	});

	it("tracks tool execution focus, code analysis action, dynamic file discovery, and final citation settlement", () => {
		let now = 2000;
		const boards: EvidenceBoardSnapshot[] = [];
		const focuses: ReadingFocusUpdate[] = [];
		const tracker = new EvidenceBoardTracker({
			now: () => now,
			throttleMs: 0,
			onBoard: (board) => boards.push(board),
			onFocus: (focus) => focuses.push(focus),
		});

		tracker.applyReranked([
			{
				id: "r1",
				source: "/docs/a.md",
				content: "Alpha",
				score: 0.9,
				metadata: { method: "minsync" },
			},
			{
				id: "r2",
				source: "/docs/numbers.xlsx",
				content: "Sheet 1",
				score: 0.8,
				metadata: { method: "minsync" },
			},
		]);

		now += 300;
		tracker.onToolStart("call-1", "read", { path: "/docs/numbers.xlsx" });
		expect(focuses[0]).toMatchObject({
			candidateId: "/docs/numbers.xlsx".normalize("NFC"),
			activity: "verifying-numbers",
		});

		now += 200;
		tracker.onToolEnd("call-1", "read", { path: "/docs/numbers.xlsx" }, "Total revenue is 420M");
		expect(focuses[1]).toMatchObject({
			candidateId: "/docs/numbers.xlsx".normalize("NFC"),
			activity: "verified",
		});

		now += 200;
		tracker.onToolStart("call-2", "inspect_document_versions", { path: "/docs/a.md" });
		expect(focuses[2]?.activity).toBe("comparing-versions");

		now += 200;
		tracker.onToolStart("call-3", "bash", { command: "python3 -c 'print(420 / 12)'" });
		const latestAfterBash = boards.at(-1);
		expect(latestAfterBash?.stage).toBe("analyzing");
		expect(latestAfterBash?.activeAction?.kind).toBe("code");

		now += 200;
		tracker.onToolStart("call-4", "read", { path: "/docs/newly-discovered.pdf" });
		const afterDiscovery = boards.at(-1);
		expect(afterDiscovery?.candidates.some((c) => c.source === "/docs/newly-discovered.pdf")).toBe(true);
		expect(afterDiscovery?.activeCandidateId).toBe("/docs/newly-discovered.pdf".normalize("NFC"));

		now += 200;
		tracker.onToolEnd("call-4", "read", { path: "/docs/newly-discovered.pdf" }, "Confirmed clause");

		now += 200;
		const settled = tracker.settle([
			{ number: 1, source: "/docs/newly-discovered.pdf" },
			{ number: 2, source: "/docs/numbers.xlsx" },
		]);
		expect(settled.stage).toBe("settled");
		expect(settled.activeAction).toBeUndefined();
		expect(settled.candidates[0]).toMatchObject({
			source: "/docs/newly-discovered.pdf",
			citationNumber: 1,
		});
		expect(settled.candidates[1]).toMatchObject({
			source: "/docs/numbers.xlsx",
			citationNumber: 2,
		});
	});

	it("normalizes NFC and NFD paths into the same candidate id", () => {
		const boards: EvidenceBoardSnapshot[] = [];
		const tracker = new EvidenceBoardTracker({
			throttleMs: 0,
			onBoard: (board) => boards.push(board),
			onFocus: vi.fn(),
		});
		const nfc = "/docs/계약서.pdf".normalize("NFC");
		const nfd = "/docs/계약서.pdf".normalize("NFD");

		tracker.addLightFindHits([{ path: nfd, name: "계약서.pdf", score: 0.8 }]);
		tracker.addRetrievalResults("minsync", [
			{ id: "k1", source: nfc, content: "계약 금액 500만원", score: 0.9, metadata: { method: "minsync" } },
		]);

		expect(boards.at(-1)?.candidates).toHaveLength(1);
		expect(boards.at(-1)?.candidates[0]?.id).toBe(nfc);
		expect(boards.at(-1)?.candidates[0]?.methods).toContain("lightfind");
		expect(boards.at(-1)?.candidates[0]?.methods).toContain("minsync");
	});

	it("retains up to 200 candidates by default so live source folders expose the full retrieval context", () => {
		const boards: EvidenceBoardSnapshot[] = [];
		const tracker = new EvidenceBoardTracker({
			throttleMs: 0,
			onBoard: (board) => boards.push(board),
			onFocus: vi.fn(),
		});

		const hits = Array.from({ length: 220 }, (_, index) => ({
			path: `/docs/doc_${String(index + 1).padStart(3, "0")}.md`,
			name: `doc_${String(index + 1).padStart(3, "0")}.md`,
			score: 1 - index * 0.001,
		}));
		tracker.addLightFindHits(hits);

		const latest = boards.at(-1);
		expect(latest?.totalScanned).toBe(220);
		expect(latest?.candidates).toHaveLength(200);
		expect(latest?.candidates[0]?.rank).toBe(1);
		expect(latest?.candidates[199]?.rank).toBe(200);
	});
});
