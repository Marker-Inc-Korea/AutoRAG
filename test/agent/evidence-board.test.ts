import { mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it, vi } from "vitest";
import {
	cleanExcerptSnippet,
	createWorkspaceMirrorSourceResolver,
	type EvidenceBoardSnapshot,
	EvidenceBoardTracker,
	type ReadingFocusUpdate,
} from "../../src/agent/evidence-board.ts";
import type { VersionFamilyLookup } from "../../src/dupey/version-family-index.ts";
import { MINSYNC_VISUAL_SUFFIX } from "../../src/minsync/paths.ts";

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
		expect(settled.totalScanned).toBe(3);
		expect(settled.candidates).toHaveLength(2);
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

	it("deduplicates multiple local chunks, symlinks, and parsed mirrors into one original file", () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-evidence-board-"));
		try {
			const workspaceRoot = join(root, "workspace");
			const docsRoot = join(root, "docs");
			const mirrorDir = join(workspaceRoot, ".autorag", "minsync", "files", "docs");
			mkdirSync(docsRoot, { recursive: true });
			mkdirSync(mirrorDir, { recursive: true });
			const originalFile = join(docsRoot, "사업계획서.hwp");
			const symlinkFile = join(docsRoot, "사업계획서-link.hwp");
			const stagedMirror = join(mirrorDir, "사업계획서.hwp.md");
			const visualMirror = join(mirrorDir, `사업계획서.hwp${MINSYNC_VISUAL_SUFFIX}`);
			const unmappedInternal = join(workspaceRoot, ".autorag", "parsed", "files", "deadbeef.md");
			writeFileSync(originalFile, "original binary");
			symlinkSync(originalFile, symlinkFile);
			writeFileSync(stagedMirror, "# parsed text");
			writeFileSync(visualMirror, "# visual text");
			mkdirSync(join(workspaceRoot, ".autorag", "parsed", "files"), { recursive: true });
			writeFileSync(unmappedInternal, "# orphan mirror");

			const canonicalOriginal = realpathSync(originalFile);
			const boards: EvidenceBoardSnapshot[] = [];
			const tracker = new EvidenceBoardTracker({
				throttleMs: 0,
				workspaceRoot,
				resolveMirrorSource: createWorkspaceMirrorSourceResolver({
					workspaceRoot,
					searchPaths: [docsRoot],
				}),
				onBoard: (board) => boards.push(board),
				onFocus: vi.fn(),
			});

			tracker.addRetrievalResults("minsync", [
				{
					id: "chunk-1",
					source: stagedMirror,
					content: "최종 목표 스타 1000개",
					score: 0.92,
					metadata: { method: "minsync-sparse", pageStart: 2 },
				},
				{
					id: "chunk-2",
					source: visualMirror,
					content: "표 2. 정량 목표",
					score: 0.88,
					metadata: { method: "minsync-visual", pageStart: 3 },
				},
				{
					id: "chunk-3",
					source: symlinkFile,
					content: "미달성 시 평가 기준",
					score: 0.85,
					metadata: { method: "minsync" },
				},
				{
					id: "chunk-4",
					source: unmappedInternal,
					content: "orphan mirror chunk",
					score: 0.7,
					metadata: { method: "minsync" },
				},
				{
					id: "chunk-5",
					source: "files/docs/사업계획서.hwp.md",
					content: "relative mirror hit",
					score: 0.8,
					metadata: { method: "minsync-bm25" },
				},
			]);

			tracker.onToolStart("call-read-mirror", "read", { path: stagedMirror });
			tracker.onToolStart("call-grep-dir", "grep", { pattern: "목표", path: docsRoot });
			tracker.onToolStart("call-ls-dir", "ls", { path: docsRoot });
			tracker.onToolEnd("call-read-mirror", "read", undefined, "verified original");

			const latest = boards.at(-1);
			expect(latest?.candidates).toHaveLength(1);
			expect(latest?.candidates[0]).toMatchObject({
				id: canonicalOriginal.normalize("NFC"),
				sourceKind: "file",
				title: "사업계획서.hwp",
				activity: "verified",
			});
			expect(realpathSync(latest?.candidates[0]?.source ?? "")).toBe(canonicalOriginal);
			expect(latest?.candidates[0]?.methods).toEqual(
				expect.arrayContaining(["minsync-sparse", "minsync-visual", "minsync", "minsync-bm25", "read"]),
			);

			const settled = tracker.settle([{ number: 1, source: stagedMirror }]);
			expect(settled.candidates).toHaveLength(1);
			expect(settled.candidates[0]?.citationNumber).toBe(1);
			expect(realpathSync(settled.candidates[0]?.source ?? "")).toBe(canonicalOriginal);
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("deduplicates datasource chunks into readable parent items and resolves file-backed datasources to real files", () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-evidence-ds-"));
		try {
			const obsidianNote = join(root, "OpenSource-Goals.md");
			writeFileSync(obsidianNote, "# Goals");
			const canonicalNote = realpathSync(obsidianNote);

			const boards: EvidenceBoardSnapshot[] = [];
			const tracker = new EvidenceBoardTracker({
				throttleMs: 0,
				onBoard: (board) => boards.push(board),
				onFocus: vi.fn(),
			});

			tracker.addRetrievalResults("datasource:wombat", [
				{
					id: "w1",
					source: "/wombat/default/chunks/3d93810516e82d982c54647242b6881739afa87f6da9f9a998a5ae33e6b0ca41",
					content: "chunk 1",
					score: 0.91,
					metadata: {
						method: "wombat-hybrid",
						datasourceId: "wombat",
						instanceId: "default",
						agent: "codex",
						sessionKey: "dazzi:01a1c4f0",
						title: "우리 오픈소스 개발과제 목표 확인",
						publishedAt: 1794305452026,
					},
				},
				{
					id: "w2",
					source: "/wombat/default/chunks/f1bb10695c0dcef4020d54a573ccb01f8b80cabe835140eab9ab7563feb7afef",
					content: "chunk 2 same session",
					score: 0.84,
					metadata: {
						method: "wombat-hybrid",
						datasourceId: "wombat",
						instanceId: "default",
						agent: "codex",
						sessionKey: "dazzi:01a1c4f0",
						title: "우리 오픈소스 개발과제 목표 확인",
						publishedAt: 1794305452026,
					},
				},
			]);

			tracker.addRetrievalResults("datasource:nomadamas", [
				{
					id: "d1",
					source: "/nomadamas/nomadamas/chunks/1537352398912094278",
					content: "msg 1",
					score: 0.8,
					metadata: {
						method: "nomadamas-hybrid",
						datasourceId: "discord",
						instanceId: "nomadamas",
						guildId: "g1",
						guildName: "NomaDamas",
						channelId: "c1",
						channelName: "general",
						publishedAt: 1795000000000,
					},
				},
				{
					id: "d2",
					source: "/nomadamas/nomadamas/chunks/1537343640635056229",
					content: "msg 2 same channel",
					score: 0.78,
					metadata: {
						method: "nomadamas-hybrid",
						datasourceId: "discord",
						instanceId: "nomadamas",
						guildId: "g1",
						guildName: "NomaDamas",
						channelId: "c1",
						channelName: "general",
					},
				},
			]);

			tracker.addRetrievalResults("datasource:mailcrawl", [
				{
					id: "e1",
					source: "/mailcrawl/default/chunks/mail-chunk-1",
					content: "mail part 1",
					score: 0.86,
					metadata: {
						method: "mailcrawl-hybrid",
						datasourceId: "mailcrawl",
						instanceId: "default",
						threadId: "thread-99",
						subject: "NIPA 협약 변경 안내",
						from: "nipa@nipa.kr",
					},
				},
				{
					id: "e2",
					source: "/mailcrawl/default/chunks/mail-chunk-2",
					content: "mail part 2",
					score: 0.79,
					metadata: {
						method: "mailcrawl-hybrid",
						datasourceId: "mailcrawl",
						instanceId: "default",
						threadId: "thread-99",
						subject: "NIPA 협약 변경 안내",
						from: "nipa@nipa.kr",
					},
				},
			]);

			tracker.addRetrievalResults("datasource:obsidian", [
				{
					id: "o1",
					source: "/obsidian/vault/notes/OpenSource-Goals.md",
					content: "obsidian note hit",
					score: 0.89,
					metadata: {
						method: "obsidian-semantic",
						datasourceId: "obsidian",
						instanceId: "vault",
						path: obsidianNote,
					},
				},
			]);

			tracker.addRetrievalResults("datasource:browser", [
				{
					id: "b1",
					source: "/browser/default/pages/github.com/abc123",
					content: "github page",
					score: 0.75,
					metadata: {
						method: "browser-hybrid",
						datasourceId: "browser",
						instanceId: "default",
						url: "https://github.com/Marker-Inc-Korea/AutoRAG",
						title: "Marker-Inc-Korea/AutoRAG",
					},
				},
			]);

			tracker.onToolStart("call-scope", "grep", { pattern: "스타", path: "/wombat" });

			const preSettle = tracker.snapshot();
			expect(preSettle.candidates).toHaveLength(5);
			const preTitles = preSettle.candidates.map((c) => c.title);
			expect(preTitles).not.toContain("3d93810516e82d982c54647242b6881739afa87f6da9f9a998a5ae33e6b0ca41");
			expect(preTitles).not.toContain("1537352398912094278");
			expect(preTitles).not.toContain("mail-chunk-1");
			expect(preSettle.candidates.find((c) => c.title === "NomaDamas / #general")).toMatchObject({
				sourceKind: "datasource",
			});
			expect(preSettle.candidates.find((c) => c.title === "NIPA 협약 변경 안내")).toMatchObject({
				sourceKind: "datasource",
			});
			expect(
				preSettle.candidates.find((c) => c.source === "https://github.com/Marker-Inc-Korea/AutoRAG"),
			).toMatchObject({
				sourceKind: "web",
				title: "Marker-Inc-Korea/AutoRAG",
			});

			const settled = tracker.settle([
				{
					number: 1,
					source: "/wombat/default/chunks/f1bb10695c0dcef4020d54a573ccb01f8b80cabe835140eab9ab7563feb7afef",
				},
				{ number: 2, source: "/obsidian/vault/notes/OpenSource-Goals.md" },
			]);

			expect(settled.totalScanned).toBe(5);
			expect(settled.candidates).toHaveLength(2);
			expect(settled.candidates[0]).toMatchObject({
				title: "우리 오픈소스 개발과제 목표 확인",
				sourceKind: "datasource",
				citationNumber: 1,
				timestampMs: 1794305452026,
			});
			expect(settled.candidates[1]).toMatchObject({
				id: canonicalNote.normalize("NFC"),
				sourceKind: "file",
				title: "OpenSource-Goals.md",
				citationNumber: 2,
			});
			expect(realpathSync(settled.candidates[1]?.source ?? "")).toBe(canonicalNote);
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("never misclassifies local files under OS paths named docs, notes, images, or messages as datasources", () => {
		const boards: EvidenceBoardSnapshot[] = [];
		const tracker = new EvidenceBoardTracker({
			throttleMs: 0,
			onBoard: (board) => boards.push(board),
			onFocus: vi.fn(),
		});

		tracker.addRetrievalResults("minsync", [
			{
				id: "f1",
				source: "/Users/jeffrey/docs/plan.pdf",
				content: "plan",
				score: 0.9,
				metadata: { method: "minsync" },
			},
			{
				id: "f2",
				source: "/Users/jeffrey/images/chart.png",
				content: "chart",
				score: 0.85,
				metadata: { method: "minsync" },
			},
			{ id: "f3", source: "/tmp/work/docs/spec.hwp", content: "spec", score: 0.8, metadata: { method: "minsync" } },
			{ id: "f4", source: "/home/dev/notes/todo.md", content: "todo", score: 0.75, metadata: { method: "minsync" } },
		]);

		const latest = boards.at(-1);
		expect(latest?.candidates).toHaveLength(4);
		for (const candidate of latest?.candidates ?? []) {
			expect(candidate.sourceKind).toBe("file");
		}
		expect(latest?.candidates.map((c) => c.title)).toEqual(["plan.pdf", "chart.png", "spec.hwp", "todo.md"]);
	});
});
