import { mkdtempSync, rmSync, unlinkSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
	convertDupeyScanToStoredFamilies,
	formatVersionBadge,
	refreshWorkspaceVersionFamilies,
	saveWorkspaceVersionFamilies,
	WorkspaceVersionFamilyCache,
	workspaceVersionFamiliesPath,
} from "../../src/dupey/index.ts";

describe("WorkspaceVersionFamilyCache", () => {
	let root: string;
	let docs: string;

	beforeEach(() => {
		root = mkdtempSync(join(tmpdir(), "dupey-family-idx-"));
		docs = join(root, "docs");
		const v1 = join(docs, "Proposal_v1_draft.md");
		const v2 = join(docs, "Proposal_v2_final.md");
		const exact = join(docs, "Proposal_v2_copy.md");
		const solo = join(docs, "Standalone.md");
		saveWorkspaceVersionFamilies(root, {
			version: 2,
			scannedAt: "2026-12-17T00:00:00.000Z",
			locations: [docs],
			families: [
				{
					head: v2,
					members: [
						{ path: v1, relation: "near" },
						{ path: exact, relation: "exact" },
					],
				},
			],
		});
		rmSync(docs, { recursive: true, force: true });
		const { mkdirSync } = require("node:fs") as typeof import("node:fs");
		mkdirSync(docs, { recursive: true });
		writeFileSync(v1, "Budget: $10,000");
		writeFileSync(v2, "Budget: $15,000");
		writeFileSync(exact, "Budget: $15,000");
		writeFileSync(solo, "Unrelated note");
		const earlier = new Date("2026-12-01T00:00:00Z");
		const later = new Date("2026-12-10T00:00:00Z");
		utimesSync(v1, earlier, earlier);
		utimesSync(v2, later, later);
		utimesSync(exact, earlier, earlier);
	});

	afterEach(() => {
		rmSync(root, { recursive: true, force: true });
	});

	it("annotates older versions, exact duplicates, latest copies, and ignores standalone files", () => {
		const cache = new WorkspaceVersionFamilyCache(root);
		const v1 = join(docs, "Proposal_v1_draft.md");
		const v2 = join(docs, "Proposal_v2_final.md");
		const exact = join(docs, "Proposal_v2_copy.md");
		const solo = join(docs, "Standalone.md");

		const v1Lookup = cache.lookup(v1);
		expect(v1Lookup?.isLatest).toBe(false);
		expect(v1Lookup?.head).toBe(v2);
		expect(v1Lookup?.familySize).toBe(3);
		expect(formatVersionBadge(v1Lookup!)).toContain("older version (near) — newer latest candidate:");
		expect(formatVersionBadge(v1Lookup!)).toContain(v2);

		const exactBadge = cache.formatBadge(exact);
		expect(exactBadge).toContain("exact duplicate (identical content) — canonical copy:");
		expect(exactBadge).toContain(v2);

		const latestBadge = cache.formatBadge(v2);
		expect(latestBadge).toContain("latest of 3 versions");
		expect(latestBadge).toContain("older: Proposal_v1_draft.md");
		expect(latestBadge).toContain("exact duplicate: Proposal_v2_copy.md");

		expect(cache.lookup(solo)).toBeUndefined();
		expect(cache.formatBadge(solo)).toBe("");
	});

	it("labels contains families as overlapping siblings instead of older versions", () => {
		const sheet = join(docs, "Tutorial1.pdf");
		const sol = join(docs, "Tutorial1_sol.pdf");
		writeFileSync(sheet, "Problem 1");
		writeFileSync(sol, "Problem 1\nSolution: 42");
		saveWorkspaceVersionFamilies(root, {
			version: 2,
			scannedAt: "2026-12-17T00:00:00.000Z",
			locations: [docs],
			families: [{ head: sheet, members: [{ path: sol, relation: "contains" }] }],
		});
		const cache = new WorkspaceVersionFamilyCache(root);
		expect(cache.formatBadge(sheet)).toContain("related overlapping family (2 files); sibling: Tutorial1_sol.pdf");
		expect(cache.formatBadge(sol)).toContain("related overlapping file (contains) — sibling:");
		expect(cache.formatBadge(sol)).not.toContain("older version");
	});

	it("flags when an older cached file was edited more recently than the cached head", () => {
		const cache = new WorkspaceVersionFamilyCache(root);
		const v1 = join(docs, "Proposal_v1_draft.md");
		const newest = new Date("2026-12-17T12:00:00Z");
		utimesSync(v1, newest, newest);

		const lookup = cache.lookup(v1);
		expect(lookup?.editedAfterHead).toBe(true);
		expect(cache.formatBadge(v1)).toContain("current file modified more recently");
	});

	it("drops stale families when the cached head was deleted on disk", () => {
		const cache = new WorkspaceVersionFamilyCache(root);
		const v1 = join(docs, "Proposal_v1_draft.md");
		const v2 = join(docs, "Proposal_v2_final.md");
		unlinkSync(v2);
		expect(cache.lookup(v1)).toBeUndefined();
		expect(cache.formatBadge(v1)).toBe("");
	});

	it("hot-reloads cache when version-families.json is updated on disk", () => {
		const cache = new WorkspaceVersionFamilyCache(root);
		const solo = join(docs, "Standalone.md");
		const soloV2 = join(docs, "Standalone_v2.md");
		writeFileSync(soloV2, "Unrelated note v2");
		expect(cache.lookup(solo)).toBeUndefined();

		const cachePath = workspaceVersionFamiliesPath(root);
		saveWorkspaceVersionFamilies(root, {
			version: 2,
			scannedAt: "2026-12-17T01:00:00.000Z",
			locations: [docs],
			families: [{ head: soloV2, members: [{ path: solo, relation: "near" }] }],
		});
		const future = new Date(Date.now() + 5_000);
		utimesSync(cachePath, future, future);

		expect(cache.lookup(solo)?.head).toBe(soloV2);
	});

	it("converts DupeyScanResult families into StoredVersionFamiliesPayload", () => {
		const v1 = join(docs, "Proposal_v1_draft.md");
		const v2 = join(docs, "Proposal_v2_final.md");
		const payload = convertDupeyScanToStoredFamilies(
			{
				dir: docs,
				files: [],
				families: [
					{
						id: 1,
						relation: "near",
						files: [v1, v2],
						members: [
							{ path: v1, relation: "near", exact_hash: "h1" },
							{ path: v2, relation: "near", exact_hash: "h2" },
						],
						edges: [],
						pick: {
							ranked: [
								{ path: v2, score: 10 },
								{ path: v1, score: 5 },
							],
						},
					},
				],
				errors: [],
			},
			[docs],
		);
		expect(payload.version).toBe(2);
		expect(payload.families).toHaveLength(1);
		expect(payload.families[0]?.head).toBe(v2);
		expect(payload.families[0]?.members).toEqual([{ path: v1, relation: "near" }]);
	});

	it("reports binary-missing gracefully when dupey executable is absent", async () => {
		const res = await refreshWorkspaceVersionFamilies(root, {
			run: async () => {
				throw new Error("Unable to run dupey: spawn dupey ENOENT");
			},
		});
		expect(res.ok).toBe(true);
	});
});
