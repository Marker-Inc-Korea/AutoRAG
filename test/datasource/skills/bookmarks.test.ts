import { chmodSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import { afterEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../../src/agent/agent.ts";
import {
	BookmarksConnector,
	BookmarksSkill,
	buildDatasourceSkills,
	DatasourceChunkStore,
	datasourceChunkStorePath,
	discoverBookmarkFiles,
	parseChromiumTimestampMs,
	resolveDefaultBrowserRoots,
	sanitizeIdSegment,
} from "../../../src/datasource/index.ts";
import { configureSecretRedaction } from "../../../src/privacy/index.ts";
import { RetrievalEngine } from "../../../src/retrieval/engine.ts";

const roots: string[] = [];

afterEach(() => {
	for (const dir of roots.splice(0)) {
		rmSync(dir, { recursive: true, force: true });
	}
});

function tempRoot(prefix = "autorag-bookmarks-"): string {
	const dir = mkdtempSync(join(tmpdir(), prefix));
	roots.push(dir);
	return dir;
}

function webkitMicros(isoDate: string): string {
	const epochMs = BigInt(Date.parse(isoDate));
	const webkitEpochUs = 11_644_473_600_000_000n;
	return String(epochMs * 1000n + webkitEpochUs);
}

function writeBookmarksFile(filePath: string, payload: unknown): void {
	mkdirSync(join(filePath, ".."), { recursive: true });
	writeFileSync(filePath, JSON.stringify(payload, null, 2), "utf8");
}

function sampleBookmarksPayload() {
	return {
		checksum: "abc123",
		version: 1,
		roots: {
			bookmark_bar: {
				id: "1",
				name: "Bookmarks-Bar",
				type: "folder",
				children: [
					{
						id: "2",
						guid: "guid-research-root",
						name: "Qwen3 Technical Report",
						type: "url",
						url: "https://qwenlm.github.io/blog/qwen3",
						date_added: webkitMicros("2026-05-01T10:00:00Z"),
						date_last_used: webkitMicros("2026-05-02T12:00:00Z"),
					},
					{
						id: "3",
						name: "Research",
						type: "folder",
						children: [
							{
								id: "4",
								guid: "guid-rag-paper",
								name: "Hybrid Retrieval Survey",
								type: "url",
								url: "https://arxiv.org/abs/2501.00001",
								date_added: webkitMicros("2026-06-10T08:30:00Z"),
							},
							{
								id: "5",
								name: "DeepDive",
								type: "folder",
								children: [
									{
										id: "6",
										guid: "guid-bm25",
										name: "BM25 Fusion Notes",
										type: "url",
										url: "https://docs.example.org/bm25-fusion",
										date_added: webkitMicros("2026-06-15T09:00:00Z"),
									},
								],
							},
						],
					},
					{
						id: "7",
						name: "Cooking",
						type: "folder",
						children: [
							{
								id: "8",
								guid: "guid-pasta",
								name: "Retrieval Pasta Recipe",
								type: "url",
								url: "https://recipes.example.com/pasta",
								date_added: webkitMicros("2026-04-01T09:00:00Z"),
							},
						],
					},
				],
			},
			other: {
				id: "9",
				name: "Other",
				type: "folder",
				children: [
					{
						id: "10",
						guid: "guid-other",
						name: "AutoRAG Docs",
						type: "url",
						url: "https://docs.autorag.dev/guide/overview",
						date_added: webkitMicros("2026-03-01T00:00:00Z"),
					},
				],
			},
			synced: {
				id: "11",
				name: "Mobile",
				type: "folder",
				children: [
					{
						id: "12",
						guid: "guid-synced",
						name: "Reading List Item",
						type: "url",
						url: "https://reading.example.net/article",
						date_added: webkitMicros("2026-07-01T15:00:00Z"),
					},
				],
			},
			sync_transaction_version: "42",
		},
	};
}

describe("parseChromiumTimestampMs", () => {
	it("converts WebKit microsecond strings and numbers into UTC epoch ms", () => {
		const iso = "2026-05-01T10:00:00.000Z";
		const expected = Date.parse(iso);
		const raw = webkitMicros(iso);
		expect(parseChromiumTimestampMs(raw)).toBe(expected);
		expect(parseChromiumTimestampMs(Number(raw))).toBe(expected);
	});

	it("returns undefined for zero, invalid, or pre-1970 timestamps", () => {
		expect(parseChromiumTimestampMs("0")).toBeUndefined();
		expect(parseChromiumTimestampMs(0)).toBeUndefined();
		expect(parseChromiumTimestampMs("1000000")).toBeUndefined();
		expect(parseChromiumTimestampMs("not-a-number")).toBeUndefined();
		expect(parseChromiumTimestampMs(-5)).toBeUndefined();
		expect(parseChromiumTimestampMs(undefined)).toBeUndefined();
	});
});

describe("discoverBookmarkFiles", () => {
	it("discovers Chrome, Arc, Brave, and Edge profiles on darwin, win32, and linux", () => {
		const darwinHome = tempRoot("autorag-bm-darwin-");
		const darwinEnv = { HOME: darwinHome };
		const darwinRoots = resolveDefaultBrowserRoots("darwin", darwinEnv);
		writeBookmarksFile(join(darwinRoots.chrome[0]!, "Default", "Bookmarks"), sampleBookmarksPayload());
		writeBookmarksFile(join(darwinRoots.chrome[0]!, "Profile 1", "Bookmarks"), sampleBookmarksPayload());
		writeBookmarksFile(join(darwinRoots.arc[0]!, "Default", "Bookmarks"), sampleBookmarksPayload());
		writeBookmarksFile(join(darwinRoots.brave[0]!, "Default", "Bookmarks"), sampleBookmarksPayload());
		writeBookmarksFile(join(darwinRoots.edge[0]!, "Default", "Bookmarks"), sampleBookmarksPayload());

		const darwinFound = discoverBookmarkFiles({ platform: "darwin", env: darwinEnv });
		expect(darwinFound.files.map((entry) => `${entry.browser}/${entry.profile}`)).toEqual([
			"chrome/Default",
			"chrome/Profile 1",
			"arc/Default",
			"brave/Default",
			"edge/Default",
		]);

		const winHome = tempRoot("autorag-bm-win-");
		const winEnv = { HOME: winHome, LOCALAPPDATA: join(winHome, "AppData", "Local") };
		const winRoots = resolveDefaultBrowserRoots("win32", winEnv);
		writeBookmarksFile(join(winRoots.chrome[0]!, "Default", "Bookmarks"), sampleBookmarksPayload());
		writeBookmarksFile(join(winRoots.arc[0]!, "Default", "Bookmarks"), sampleBookmarksPayload());
		writeBookmarksFile(join(winRoots.brave[0]!, "Default", "Bookmarks"), sampleBookmarksPayload());
		writeBookmarksFile(join(winRoots.edge[0]!, "Default", "Bookmarks"), sampleBookmarksPayload());

		const winFound = discoverBookmarkFiles({ platform: "win32", env: winEnv });
		expect(winFound.files.map((entry) => `${entry.browser}/${entry.profile}`)).toEqual([
			"chrome/Default",
			"arc/Default",
			"brave/Default",
			"edge/Default",
		]);

		const linuxHome = tempRoot("autorag-bm-linux-");
		const linuxEnv = { HOME: linuxHome, XDG_CONFIG_HOME: join(linuxHome, ".xdg") };
		const linuxRoots = resolveDefaultBrowserRoots("linux", linuxEnv);
		writeBookmarksFile(join(linuxRoots.chrome[0]!, "Default", "Bookmarks"), sampleBookmarksPayload());
		writeBookmarksFile(join(linuxRoots.brave[0]!, "Default", "Bookmarks"), sampleBookmarksPayload());
		writeBookmarksFile(join(linuxRoots.edge[0]!, "Default", "Bookmarks"), sampleBookmarksPayload());

		const linuxFound = discoverBookmarkFiles({ platform: "linux", env: linuxEnv });
		expect(linuxFound.files.map((entry) => `${entry.browser}/${entry.profile}`)).toEqual([
			"chrome/Default",
			"brave/Default",
			"edge/Default",
		]);
	});

	it("supports browsers, profiles, and explicit profilePath overrides", () => {
		const root = tempRoot("autorag-bm-override-");
		const env = { HOME: root };
		const darwinRoots = resolveDefaultBrowserRoots("darwin", env);
		writeBookmarksFile(join(darwinRoots.chrome[0]!, "Default", "Bookmarks"), sampleBookmarksPayload());
		writeBookmarksFile(join(darwinRoots.chrome[0]!, "Profile 2", "Bookmarks"), sampleBookmarksPayload());
		writeBookmarksFile(join(darwinRoots.brave[0]!, "Default", "Bookmarks"), sampleBookmarksPayload());

		const filtered = discoverBookmarkFiles({
			platform: "darwin",
			env,
			browsers: ["chrome"],
			profiles: ["Profile 2"],
		});
		expect(filtered.files.map((f) => `${f.browser}/${f.profile}`)).toEqual(["chrome/Profile 2"]);

		const customUserData = join(root, "CustomBrowser");
		const profileOneFile = join(customUserData, "Profile 1", "Bookmarks");
		const defaultFile = join(customUserData, "Default", "Bookmarks");
		writeBookmarksFile(defaultFile, sampleBookmarksPayload());
		writeBookmarksFile(profileOneFile, sampleBookmarksPayload());

		expect(discoverBookmarkFiles({ profilePath: profileOneFile }).files).toEqual([
			{ browser: "custom", profile: "Profile 1", filePath: profileOneFile },
		]);
		expect(discoverBookmarkFiles({ profilePath: join(customUserData, "Profile 1") }).files).toEqual([
			{ browser: "custom", profile: "Profile 1", filePath: profileOneFile },
		]);
		expect(discoverBookmarkFiles({ profilePath: customUserData }).files.map((f) => f.profile)).toEqual([
			"Default",
			"Profile 1",
		]);

		const missingPath = join(root, "does-not-exist", "Bookmarks");
		const missing = discoverBookmarkFiles({ profilePath: missingPath });
		expect(missing.files).toEqual([]);
		expect(missing.explicitError).toBe("missing");
	});
});

describe("BookmarksConnector", () => {
	it("parses nested folders, timestamps, and metadata without mutating the source file", async () => {
		const root = tempRoot("autorag-bm-connector-");
		const filePath = join(root, "Default", "Bookmarks");
		writeBookmarksFile(filePath, sampleBookmarksPayload());
		const before = readFileSync(filePath, "utf8");

		const connector = new BookmarksConnector({ profilePath: filePath });
		const result = await connector.fetch();

		expect(result.ok).toBe(true);
		if (result.ok) {
			expect(result.documents).toHaveLength(6);
			const deep = result.documents.find((doc) => doc.title === "BM25 Fusion Notes");
			expect(deep).toMatchObject({
				hierarchy: ["custom", "Default", "Bookmarks-Bar", "Research", "DeepDive"],
				publishedAt: Date.parse("2026-06-15T09:00:00Z"),
				metadata: {
					url: "https://docs.example.org/bm25-fusion",
					host: "docs.example.org",
					browser: "custom",
					profile: "Default",
					folderPath: "Bookmarks-Bar/Research/DeepDive",
					folders: ["Bookmarks-Bar", "Research", "DeepDive"],
					rootKey: "bookmark_bar",
					guid: "guid-bm25",
				},
			});
			expect(deep?.content).toContain("https://docs.example.org/bm25-fusion");
		}
		expect(readFileSync(filePath, "utf8")).toBe(before);
	});

	it("applies folders filter and maxDocuments cap", async () => {
		const root = tempRoot("autorag-bm-filter-");
		const filePath = join(root, "Default", "Bookmarks");
		writeBookmarksFile(filePath, sampleBookmarksPayload());

		const filtered = await new BookmarksConnector({
			profilePath: filePath,
			folders: ["Research"],
		}).fetch();
		expect(filtered.ok).toBe(true);
		if (filtered.ok) {
			expect(filtered.documents.map((d) => d.title)).toEqual(["Hybrid Retrieval Survey", "BM25 Fusion Notes"]);
		}

		const capped = await new BookmarksConnector({
			profilePath: filePath,
			maxDocuments: 2,
		}).fetch();
		expect(capped.ok).toBe(true);
		if (capped.ok) {
			expect(capped.documents).toHaveLength(2);
		}
	});

	it("reports unavailable when missing, invalid-data on total parse failure, and warnings on partial failure", async () => {
		const root = tempRoot("autorag-bm-errors-");
		const missing = await new BookmarksConnector({ profilePath: join(root, "missing") }).fetch();
		expect(missing).toMatchObject({ ok: false, reason: "unavailable" });

		const invalidFile = join(root, "Default", "Bookmarks");
		mkdirSync(join(invalidFile, ".."), { recursive: true });
		writeFileSync(invalidFile, "{broken-json", "utf8");
		const allInvalid = await new BookmarksConnector({ profilePath: invalidFile }).fetch();
		expect(allInvalid).toMatchObject({ ok: false, reason: "invalid-data" });

		const env = { HOME: root };
		const darwinRoots = resolveDefaultBrowserRoots("darwin", env);
		mkdirSync(join(darwinRoots.chrome[0]!, "Default"), { recursive: true });
		writeFileSync(join(darwinRoots.chrome[0]!, "Default", "Bookmarks"), "{broken-json", "utf8");
		writeBookmarksFile(join(darwinRoots.brave[0]!, "Default", "Bookmarks"), sampleBookmarksPayload());
		const partial = await new BookmarksConnector({ platform: "darwin", env }).fetch();
		expect(partial.ok).toBe(true);
		if (partial.ok) {
			expect(partial.documents).toHaveLength(6);
			expect(partial.warnings).toHaveLength(1);
		}

		const emptyFile = join(root, "Empty", "Bookmarks");
		writeBookmarksFile(emptyFile, { version: 1, roots: { bookmark_bar: { name: "Bar", children: [] } } });
		const empty = await new BookmarksConnector({ profilePath: emptyFile }).fetch();
		expect(empty).toEqual({ ok: true, documents: [] });
	});
});

describe("BookmarksSkill, RetrievalEngine, and factory", () => {
	it("indexes bookmarks, prevents OS path or # leakage, and narrows by browser and folder scope", async () => {
		const root = tempRoot("autorag-bm-skill-");
		const workspaceRoot = join(root, "workspace");
		const home = join(root, "home");
		const env = { HOME: home };
		const darwinRoots = resolveDefaultBrowserRoots("darwin", env);
		writeBookmarksFile(join(darwinRoots.chrome[0]!, "Default", "Bookmarks"), sampleBookmarksPayload());
		writeBookmarksFile(join(darwinRoots.arc[0]!, "Default", "Bookmarks"), {
			version: 1,
			roots: {
				bookmark_bar: {
					name: "Bookmarks-Bar",
					type: "folder",
					children: [
						{
							id: "99",
							guid: "guid-arc-research",
							name: "Arc Retrieval Notes",
							type: "url",
							url: "https://arc.example.org/retrieval",
							date_added: webkitMicros("2026-06-20T12:00:00Z"),
						},
					],
				},
			},
		});

		const skill = new BookmarksSkill({
			workspaceRoot,
			connectorOptions: { platform: "darwin", env },
		});
		expect(skill.describe()).toMatchObject({
			name: "bookmarks",
			type: "chromium-bookmarks",
			datasourceId: "bookmarks",
		});
		const indexed = await skill.index();
		expect(indexed).toMatchObject({ ok: true, chunkCount: 7 });

		const manifest = skill.skillManifest();
		expect(manifest.name).toBe("datasource-bookmarks");
		expect(manifest.content).not.toContain(home);
		expect(manifest.content).not.toContain(workspaceRoot);

		const sources = skill.describeSources();
		expect(sources.some((s) => s.source === "/bookmarks/default/chrome/Default/Bookmarks-Bar/Research")).toBe(true);
		for (const item of sources) {
			expect(item.source).not.toContain(home);
			expect(item.source).not.toContain("#");
		}

		const engine = new RetrievalEngine();
		engine.registerMany(skill.retrievalMethods());

		const allHits = await engine.retrieve("retrieval", { topK: 10 });
		expect(allHits.results.map((r) => r.metadata.title)).toEqual(
			expect.arrayContaining(["Hybrid Retrieval Survey", "Retrieval Pasta Recipe", "Arc Retrieval Notes"]),
		);
		for (const result of allHits.results) {
			expect(result.source).toMatch(/^\/bookmarks\/default\/[^#]+\/chunks\/[^#]+$/);
			expect(result.source).not.toContain(home);
		}

		const chromeOnly = await engine.retrieve("retrieval", {
			topK: 10,
			scope: "/bookmarks/default/chrome",
		});
		expect(chromeOnly.results.map((r) => r.metadata.title)).toEqual(
			expect.arrayContaining(["Hybrid Retrieval Survey", "Retrieval Pasta Recipe"]),
		);
		expect(chromeOnly.results.map((r) => r.metadata.title)).not.toContain("Arc Retrieval Notes");

		const researchOnly = await engine.retrieve("retrieval", {
			topK: 10,
			scope: "/bookmarks/default/chrome/Default/Bookmarks-Bar/Research",
		});
		expect(researchOnly.results.map((r) => r.metadata.title)).toEqual(["Hybrid Retrieval Survey"]);

		const deepHits = await engine.retrieve("BM25 fusion", {
			topK: 10,
			scope: "/bookmarks/default/chrome/Default/Bookmarks-Bar/Research",
		});
		expect(deepHits.results.map((r) => r.metadata.title)).toEqual(["BM25 Fusion Notes"]);

		const fragmentHits = await engine.retrieve("retrieval", {
			topK: 10,
			scope: "/bookmarks/default/chrome#frag",
		});
		expect(fragmentHits.results).toEqual([]);

		const windowed = await engine.retrieve("retrieval", {
			topK: 10,
			since: Date.parse("2026-06-01T00:00:00Z"),
			until: Date.parse("2026-07-01T00:00:00Z"),
		});
		expect(windowed.results.map((r) => r.metadata.title)).toHaveLength(2);
		expect(windowed.results.map((r) => r.metadata.title)).toEqual(
			expect.arrayContaining(["Hybrid Retrieval Survey", "Arc Retrieval Notes"]),
		);

		const grepHits = await skill.grep("arxiv.org", {
			scope: "/bookmarks/default/chrome/Default/Bookmarks-Bar/Research",
		});
		expect(grepHits).toHaveLength(1);
		expect(grepHits[0]?.label).toBe("Hybrid Retrieval Survey");
	});

	it("emits datasource-empty when bookmarks have zero entries and builds aliased skills via factory", async () => {
		const root = tempRoot("autorag-bm-factory-");
		const emptyFile = join(root, "Default", "Bookmarks");
		writeBookmarksFile(emptyFile, { version: 1, roots: { bookmark_bar: { name: "Bar", children: [] } } });

		const emptySkill = new BookmarksSkill({
			workspaceRoot: join(root, "ws-empty"),
			connectorOptions: { profilePath: emptyFile },
		});
		const emptyResult = await emptySkill.index();
		expect(emptyResult.ok).toBe(true);
		expect(emptyResult.diagnostics.map((d) => d.code)).toContain("datasource-empty");

		const profileFile = join(root, "Work", "Bookmarks");
		writeBookmarksFile(profileFile, sampleBookmarksPayload());
		const { skills, unknown } = buildDatasourceSkills(
			{
				"work-bookmarks": {
					type: "bookmarks",
					connector: { profilePath: profileFile, profileLabel: "Work" },
				},
			},
			join(root, "ws-alias"),
		);
		expect(unknown).toEqual([]);
		const aliased = skills.find((s) => s.describe().name === "work-bookmarks");
		expect(aliased?.describe().type).toBe("chromium-bookmarks");
		expect(await aliased?.index()).toMatchObject({ ok: true, chunkCount: 6 });
		const [method] = aliased?.retrievalMethods() ?? [];
		const hits = await method?.retrieve("BM25 fusion", {
			topK: 5,
			scope: "/work-bookmarks/work-bookmarks/custom/Work/Bookmarks-Bar/Research",
		});
		expect(hits).toHaveLength(1);
		expect(hits?.[0]?.source).toMatch(
			/^\/work-bookmarks\/work-bookmarks\/custom\/Work\/Bookmarks-Bar\/Research\/DeepDive\/chunks\//,
		);
	});
});

describe("bookmarks issue #1312 acceptance criteria", () => {
	it("keeps custom profile directories opaque so OS paths and usernames never leak", async () => {
		const root = tempRoot("autorag-bm-opaque-");
		const piiPath = join(root, "Users", "alice.smith", "private-dir", "Bookmarks");
		writeBookmarksFile(piiPath, sampleBookmarksPayload());

		const discovered = discoverBookmarkFiles({ profilePath: piiPath });
		expect(discovered.files).toEqual([{ browser: "custom", profile: "custom", filePath: piiPath }]);

		const skill = new BookmarksSkill({
			workspaceRoot: join(root, "ws"),
			connectorOptions: { profilePath: piiPath },
		});
		expect(await skill.index()).toMatchObject({ ok: true, chunkCount: 6 });
		expect(skill.skillManifest().content).not.toContain("alice.smith");
		expect(skill.skillManifest().content).not.toContain("private-dir");
		expect(skill.skillManifest().content).not.toContain(root);

		const sources = skill.describeSources();
		for (const item of sources) {
			expect(item.source).not.toContain("alice.smith");
			expect(item.source).not.toContain("private-dir");
			expect(item.source).not.toContain(root);
			expect(item.source).not.toContain("#");
		}

		const [method] = skill.retrievalMethods();
		const hits = await method?.retrieve("BM25 fusion", {
			topK: 5,
			since: Date.parse("2026-06-01T00:00:00Z"),
			until: Date.parse("2026-07-01T00:00:00Z"),
		});
		expect(hits).toHaveLength(1);
		expect(hits?.[0]?.source).toMatch(
			/^\/bookmarks\/default\/custom\/custom\/Bookmarks-Bar\/Research\/DeepDive\/chunks\//,
		);
		expect(hits?.[0]?.content).not.toContain("alice.smith");
		expect(hits?.[0]?.content).not.toContain("private-dir");
		expect(hits?.[0]?.metadata).toMatchObject({ profile: "custom" });
	});

	it("enforces default-deny, trusted allowedTags, trusted allowedScopes, and pre-merge user-scope intersection", async () => {
		const root = tempRoot("autorag-bm-acl-");
		const home = join(root, "home");
		const env = { HOME: home };
		const darwinRoots = resolveDefaultBrowserRoots("darwin", env);
		writeBookmarksFile(join(darwinRoots.chrome[0]!, "Default", "Bookmarks"), sampleBookmarksPayload());
		writeBookmarksFile(join(darwinRoots.arc[0]!, "Default", "Bookmarks"), {
			version: 1,
			roots: {
				bookmark_bar: {
					name: "Bookmarks-Bar",
					type: "folder",
					children: [
						{
							id: "99",
							guid: "guid-arc-research",
							name: "Arc Retrieval Notes",
							type: "url",
							url: "https://arc.example.org/retrieval",
							date_added: webkitMicros("2026-06-20T12:00:00Z"),
						},
					],
				},
			},
		});

		const defaultDenySkill = new BookmarksSkill({
			workspaceRoot: join(root, "ws-deny"),
			defaultDeny: true,
			connectorOptions: { platform: "darwin", env },
		});
		await defaultDenySkill.index();
		const [denyMethod] = defaultDenySkill.retrievalMethods();
		expect(await denyMethod?.retrieve("retrieval", { topK: 10 })).toEqual([]);
		expect(await defaultDenySkill.grep("retrieval")).toEqual([]);
		expect(defaultDenySkill.describeSources()).toEqual([]);

		const emptyTagsSkill = new BookmarksSkill({
			workspaceRoot: join(root, "ws-empty-tags"),
			allowedTags: [],
			connectorOptions: { platform: "darwin", env },
		});
		await emptyTagsSkill.index();
		expect(await emptyTagsSkill.retrievalMethods()[0]?.retrieve("retrieval", { topK: 10 })).toEqual([]);

		const wrongTagSkill = new BookmarksSkill({
			workspaceRoot: join(root, "ws-wrong-tag"),
			allowedTags: ["private-only"],
			connectorOptions: { platform: "darwin", env },
		});
		await wrongTagSkill.index();
		expect(await wrongTagSkill.retrievalMethods()[0]?.retrieve("retrieval", { topK: 10 })).toEqual([]);

		const emptyScopesSkill = new BookmarksSkill({
			workspaceRoot: join(root, "ws-empty-scopes"),
			allowedScopes: [],
			connectorOptions: { platform: "darwin", env },
		});
		await emptyScopesSkill.index();
		expect(await emptyScopesSkill.retrievalMethods()[0]?.retrieve("retrieval", { topK: 10 })).toEqual([]);
		expect(emptyScopesSkill.describeSources()).toEqual([]);

		const scopedSkill = new BookmarksSkill({
			workspaceRoot: join(root, "ws-scoped"),
			allowedTags: ["bookmarks"],
			allowedScopes: ["/bookmarks/default/chrome/Default/Bookmarks-Bar/Research"],
			connectorOptions: { platform: "darwin", env },
		});
		await scopedSkill.index();

		const engine = new RetrievalEngine();
		engine.registerMany(scopedSkill.retrievalMethods());

		const unscoped = await engine.retrieve("retrieval", { topK: 10 });
		expect(unscoped.results.map((r) => r.metadata.title)).toEqual(["Hybrid Retrieval Survey"]);

		const widenedAttempt = await engine.retrieve("retrieval", {
			topK: 10,
			scope: "/bookmarks/default",
		});
		expect(widenedAttempt.results.map((r) => r.metadata.title)).toEqual(["Hybrid Retrieval Survey"]);

		const narrowed = await engine.retrieve("BM25 fusion", {
			topK: 10,
			scope: "/bookmarks/default/chrome/Default/Bookmarks-Bar/Research/DeepDive",
		});
		expect(narrowed.results.map((r) => r.metadata.title)).toEqual(["BM25 Fusion Notes"]);

		const disjoint = await engine.retrieve("retrieval", {
			topK: 10,
			scope: "/bookmarks/default/chrome/Default/Bookmarks-Bar/Cooking",
		});
		expect(disjoint.results).toEqual([]);

		const grepHits = await scopedSkill.grep("https://", { limit: 2 });
		expect(grepHits.length).toBeGreaterThan(0);
		for (const hit of grepHits) {
			expect(hit.source).toMatch(/^\/bookmarks\/default\/chrome\/Default\/Bookmarks-Bar\/Research(?:\/|$)/);
		}
		expect(await scopedSkill.grep("pasta")).toEqual([]);
		expect(
			scopedSkill
				.describeSources()
				.filter((entry) => entry.metadata.hierarchy !== undefined)
				.every((entry) => entry.source.startsWith("/bookmarks/default/chrome/Default/Bookmarks-Bar/Research")),
		).toBe(true);
	});

	it("prevents privilege escalation through agent search tools", async () => {
		const root = tempRoot("autorag-bm-agent-");
		const workspace = join(root, "workspace");
		mkdirSync(workspace, { recursive: true });
		const home = join(root, "home");
		const env = { HOME: home };
		const darwinRoots = resolveDefaultBrowserRoots("darwin", env);
		writeBookmarksFile(join(darwinRoots.chrome[0]!, "Default", "Bookmarks"), sampleBookmarksPayload());
		writeBookmarksFile(join(darwinRoots.arc[0]!, "Default", "Bookmarks"), sampleBookmarksPayload());

		const unconfiguredAgent = new AutoRAGAgent({
			searchPaths: ["test/fixtures/sample-project"],
			workspacePath: workspace,
			minSync: { autoInstall: false },
			datasourceSkills: [],
		});
		expect(await unconfiguredAgent.searchSingleDatasourceDocuments("bookmarks", "retrieval")).toEqual({
			results: [],
			diagnostics: [],
		});

		const { skills, unknown } = buildDatasourceSkills(
			{
				bookmarks: {
					connector: {
						platform: "darwin",
						env,
						allowedTags: ["bookmarks"],
						allowedScopes: ["/bookmarks/default/chrome/Default/Bookmarks-Bar/Research"],
					},
				},
			},
			workspace,
		);
		expect(unknown).toEqual([]);
		const bookmarksSkill = skills[0]!;
		await bookmarksSkill.index();

		const agent = new AutoRAGAgent({
			searchPaths: ["test/fixtures/sample-project"],
			workspacePath: workspace,
			minSync: { autoInstall: false },
			datasourceSkills: skills,
		});
		const tools = (agent as unknown as { tools: readonly AgentTool[] }).tools;
		const names = tools.map((entry) => entry.name);
		expect(names).not.toContain("search_datasource_documents");
		expect(names).toContain("search_datasource_bookmarks");

		const tool = tools.find((entry) => entry.name === "search_datasource_bookmarks");
		const widenedCall = await tool?.execute("call-1", {
			query: "retrieval",
			scope: "/bookmarks/default",
			allowedScopes: ["/bookmarks"],
			allowedTags: ["bookmarks"],
			profilePath: join(darwinRoots.arc[0]!, "Default", "Bookmarks"),
			browsers: ["arc"],
		});
		const sources = (widenedCall?.details as { readonly sources?: readonly string[] } | undefined)?.sources ?? [];
		expect(sources.length).toBe(1);
		expect(sources[0]).toMatch(/^\/bookmarks\/default\/chrome\/Default\/Bookmarks-Bar\/Research\/chunks\//);

		const disjointCall = await tool?.execute("call-2", {
			query: "retrieval",
			scope: "/bookmarks/default/arc",
		});
		expect((disjointCall?.details as { readonly sources?: readonly string[] } | undefined)?.sources).toEqual([]);
	});

	it("returns path- and PII-opaque diagnostics on missing, malformed, and permission-denied stores", async () => {
		const root = tempRoot("autorag-bm-diag-");
		const missingPath = join(root, "Users", "alice.smith@corp.test", "Bookmarks");
		const missingFetch = await new BookmarksConnector({ profilePath: missingPath }).fetch();
		expect(missingFetch).toMatchObject({ ok: false, reason: "unavailable" });
		if (!missingFetch.ok) {
			expect(missingFetch.message).not.toContain(root);
			expect(missingFetch.message).not.toContain("alice.smith");
		}

		const missingSkill = new BookmarksSkill({
			workspaceRoot: join(root, "ws-missing"),
			connectorOptions: { profilePath: missingPath },
		});
		const missingIndex = await missingSkill.index();
		expect(missingIndex.ok).toBe(false);
		expect(missingIndex.diagnostics[0]?.code).toBe("datasource-unavailable");
		expect(JSON.stringify(missingIndex)).not.toContain(root);
		expect(JSON.stringify(missingIndex)).not.toContain("alice.smith");

		const badDir = join(root, "Users", "alice.smith", "BadProfile");
		const badFile = join(badDir, "Bookmarks");
		mkdirSync(badDir, { recursive: true });
		writeFileSync(badFile, "{invalid-json", "utf8");
		const badSkill = new BookmarksSkill({
			workspaceRoot: join(root, "ws-bad"),
			connectorOptions: { profilePath: badFile },
		});
		const badIndex = await badSkill.index();
		expect(badIndex.ok).toBe(false);
		expect(badIndex.diagnostics[0]?.code).toBe("datasource-index-failed");
		expect(JSON.stringify(badIndex)).not.toContain(root);
		expect(JSON.stringify(badIndex)).not.toContain("alice.smith");

		if (process.platform !== "win32" && process.getuid?.() !== 0) {
			const permDir = join(root, "Users", "bob.secret", "LockedProfile");
			const permFile = join(permDir, "Bookmarks");
			writeBookmarksFile(permFile, sampleBookmarksPayload());
			chmodSync(permFile, 0o000);
			try {
				const permFetch = await new BookmarksConnector({ profilePath: permFile }).fetch();
				expect(permFetch).toMatchObject({ ok: false, reason: "permission" });
				if (!permFetch.ok) {
					expect(permFetch.message).not.toContain(root);
					expect(permFetch.message).not.toContain("bob.secret");
				}

				const permSkill = new BookmarksSkill({
					workspaceRoot: join(root, "ws-perm"),
					connectorOptions: { profilePath: permFile },
				});
				const permIndex = await permSkill.index();
				expect(permIndex.ok).toBe(false);
				expect(permIndex.diagnostics[0]?.code).toBe("datasource-permission-denied");
				expect(JSON.stringify(permIndex)).not.toContain(root);
				expect(JSON.stringify(permIndex)).not.toContain("bob.secret");
			} finally {
				chmodSync(permFile, 0o644);
			}
		}
	});
});

function realisticBookmarksPayload(tag: string) {
	return {
		checksum: `chk-${tag}`,
		version: 1,
		roots: {
			bookmark_bar: {
				id: "1",
				name: "Bookmarks Bar",
				type: "folder",
				children: [
					{
						id: "2",
						name: "Research",
						type: "folder",
						children: [
							{
								id: "3",
								guid: `guid-${tag}-research`,
								name: `${tag} Retrieval Survey`,
								type: "url",
								url: `https://research.example.org/${tag}/survey`,
								date_added: webkitMicros("2026-06-10T08:30:00Z"),
							},
							{
								id: "4",
								name: "Deep Dive",
								type: "folder",
								children: [
									{
										id: "5",
										guid: `guid-${tag}-deep`,
										name: `${tag} BM25 Notes`,
										type: "url",
										url: `https://research.example.org/${tag}/deep-dive`,
										date_added: webkitMicros("2026-06-15T09:00:00Z"),
									},
								],
							},
						],
					},
					{
						id: "6",
						name: "R&D (2026)",
						type: "folder",
						children: [
							{
								id: "7",
								guid: `guid-${tag}-rnd`,
								name: `${tag} R&D Roadmap`,
								type: "url",
								url: `https://rnd.example.org/${tag}/roadmap`,
								date_added: webkitMicros("2026-06-16T09:00:00Z"),
							},
						],
					},
					{
						id: "8",
						name: "연구 자료",
						type: "folder",
						children: [
							{
								id: "9",
								guid: `guid-${tag}-unicode`,
								name: `${tag} Korean Retrieval`,
								type: "url",
								url: `https://unicode.example.org/${tag}/notes`,
								date_added: webkitMicros("2026-06-17T09:00:00Z"),
							},
						],
					},
					{
						id: "10",
						name: "Node.js",
						type: "folder",
						children: [
							{
								id: "11",
								guid: `guid-${tag}-nodejs`,
								name: `${tag} Runtime Retrieval`,
								type: "url",
								url: `https://nodejs.example.org/${tag}/runtime`,
								date_added: webkitMicros("2026-06-18T09:00:00Z"),
							},
						],
					},
					{
						id: "12",
						name: "Dr. Smith",
						type: "folder",
						children: [
							{
								id: "13",
								guid: `guid-${tag}-dr`,
								name: `${tag} Clinical Retrieval`,
								type: "url",
								url: `https://clinic.example.org/${tag}/notes`,
								date_added: webkitMicros("2026-06-19T09:00:00Z"),
							},
						],
					},
					{
						id: "14",
						name: "Personal",
						type: "folder",
						children: [
							{
								id: "15",
								guid: `guid-${tag}-personal`,
								name: `${tag} Private Retrieval`,
								type: "url",
								url: `https://personal.example.org/${tag}/private`,
								date_added: webkitMicros("2026-06-20T09:00:00Z"),
							},
						],
					},
				],
			},
			other: {
				id: "16",
				name: "Other Bookmarks",
				type: "folder",
				children: [
					{
						id: "17",
						guid: `guid-${tag}-other`,
						name: `${tag} Other Archive`,
						type: "url",
						url: `https://other.example.org/${tag}/archive`,
						date_added: webkitMicros("2026-06-21T09:00:00Z"),
					},
				],
			},
		},
	};
}

describe("PR #2382 regression: realistic Chromium scope normalization", () => {
	it("matches realistic profile and folder names via raw scopes, canonical scopes, RetrievalEngine, grep, and aliases", async () => {
		const root = tempRoot("autorag-bm-realistic-scope-");
		const workspace = join(root, "workspace");
		const home = join(root, "home");
		const env = { HOME: home };
		const darwinRoots = resolveDefaultBrowserRoots("darwin", env);

		const defaultPayload = realisticBookmarksPayload("default");
		defaultPayload.roots.bookmark_bar.children.push({
			id: "100",
			name: "Bookmarks-Bar",
			type: "folder",
			children: [
				{
					id: "101",
					name: "Research",
					type: "folder",
					children: [
						{
							id: "102",
							guid: "guid-literal-hyphen",
							name: "Literal Hyphenated Retrieval",
							type: "url",
							url: "https://literal-hyphen.example.org/item",
							date_added: webkitMicros("2026-06-22T09:00:00Z"),
						},
					],
				},
			],
		});
		writeBookmarksFile(join(darwinRoots.chrome[0]!, "Default", "Bookmarks"), defaultPayload);
		writeBookmarksFile(join(darwinRoots.chrome[0]!, "Profile 1", "Bookmarks"), realisticBookmarksPayload("p1"));
		writeBookmarksFile(join(darwinRoots.chrome[0]!, "Profile 2", "Bookmarks"), realisticBookmarksPayload("p2"));

		const skill = new BookmarksSkill({
			workspaceRoot: workspace,
			connectorOptions: { platform: "darwin", env },
		});
		await skill.index();

		const engine = new RetrievalEngine();
		engine.registerMany(skill.retrievalMethods());

		const profile1Hits = await engine.retrieve("Retrieval", {
			topK: 20,
			scope: "/bookmarks/default/chrome/Profile 1",
		});
		expect(profile1Hits.results.map((r) => r.metadata.title)).toEqual(
			expect.arrayContaining([
				"p1 Retrieval Survey",
				"p1 Korean Retrieval",
				"p1 Runtime Retrieval",
				"p1 Clinical Retrieval",
				"p1 Private Retrieval",
			]),
		);
		expect(profile1Hits.results.map((r) => r.metadata.title)).not.toContain("default Retrieval Survey");
		expect(profile1Hits.results.map((r) => r.metadata.title)).not.toContain("p2 Retrieval Survey");

		const canonicalProfile1 = sanitizeIdSegment("Profile 1");
		const canonicalBookmarksBar = sanitizeIdSegment("Bookmarks Bar");
		expect(canonicalProfile1).toBe("Profile-1-e7be810d");
		expect(canonicalBookmarksBar).toBe("Bookmarks-Bar-d6700cd2");

		const canonicalHits = await engine.retrieve("Retrieval", {
			topK: 20,
			scope: `/bookmarks/default/chrome/${canonicalProfile1}/${canonicalBookmarksBar}/Research`,
		});
		expect(canonicalHits.results.map((r) => r.metadata.title)).toEqual(["p1 Retrieval Survey"]);

		const rawBarResearch = await engine.retrieve("Retrieval", {
			topK: 20,
			scope: "/bookmarks/default/chrome/Default/Bookmarks Bar/Research",
		});
		expect(rawBarResearch.results.map((r) => r.metadata.title)).toEqual(["default Retrieval Survey"]);

		const nestedDeep = await engine.retrieve("BM25", {
			topK: 20,
			scope: "/bookmarks/default/chrome/Default/Bookmarks Bar/Research/Deep Dive",
		});
		expect(nestedDeep.results.map((r) => r.metadata.title)).toEqual(["default BM25 Notes"]);

		const otherHits = await engine.retrieve("Archive", {
			topK: 20,
			scope: "/bookmarks/default/chrome/Default/Other Bookmarks",
		});
		expect(otherHits.results.map((r) => r.metadata.title)).toEqual(["default Other Archive"]);

		const rndHits = await engine.retrieve("Roadmap", {
			topK: 20,
			scope: "/bookmarks/default/chrome/Default/Bookmarks Bar/R&D (2026)",
		});
		expect(rndHits.results.map((r) => r.metadata.title)).toEqual(["default R&D Roadmap"]);

		const unicodeHits = await engine.retrieve("Korean", {
			topK: 20,
			scope: "/bookmarks/default/chrome/Default/Bookmarks Bar/연구 자료",
		});
		expect(unicodeHits.results.map((r) => r.metadata.title)).toEqual(["default Korean Retrieval"]);

		const dotFolderHits = await engine.retrieve("Runtime", {
			topK: 20,
			scope: "/bookmarks/default/chrome/Default/Bookmarks Bar/Node.js",
		});
		expect(dotFolderHits.results.map((r) => r.metadata.title)).toEqual(["default Runtime Retrieval"]);

		const dotSpaceFolderHits = await engine.retrieve("Clinical", {
			topK: 20,
			scope: "/bookmarks/default/chrome/Default/Bookmarks Bar/Dr. Smith",
		});
		expect(dotSpaceFolderHits.results.map((r) => r.metadata.title)).toEqual(["default Clinical Retrieval"]);

		const hyphenGuessHits = await engine.retrieve("Retrieval", {
			topK: 20,
			scope: "/bookmarks/default/chrome/Default/Bookmarks-Bar/Research",
		});
		expect(hyphenGuessHits.results).toEqual([]);

		const hyphenNestedHits = await engine.retrieve("Literal", {
			topK: 20,
			scope: "/bookmarks/default/chrome/Default/Bookmarks Bar/Bookmarks-Bar/Research",
		});
		expect(hyphenNestedHits.results.map((r) => r.metadata.title)).toEqual(["Literal Hyphenated Retrieval"]);

		const wildcardProfile = await engine.retrieve("Retrieval Survey", {
			topK: 20,
			scope: "/bookmarks/default/chrome/*/Bookmarks Bar/Research/**",
		});
		expect(wildcardProfile.results.map((r) => r.metadata.title)).toEqual(
			expect.arrayContaining(["default Retrieval Survey", "p1 Retrieval Survey", "p2 Retrieval Survey"]),
		);

		const wildcardLiteralNoTrailingGlob = await engine.retrieve("Retrieval Survey", {
			topK: 20,
			scope: "/bookmarks/default/chrome/*/Bookmarks Bar/Research",
		});
		expect(wildcardLiteralNoTrailingGlob.results).toEqual([]);

		const wildcardProfilePrefix = await engine.retrieve("Retrieval Survey", {
			topK: 20,
			scope: "/bookmarks/default/chrome/Profile*/**",
		});
		expect(wildcardProfilePrefix.results.map((r) => r.metadata.title)).toEqual(
			expect.arrayContaining(["p1 Retrieval Survey", "p2 Retrieval Survey"]),
		);
		expect(wildcardProfilePrefix.results.map((r) => r.metadata.title)).not.toContain("default Retrieval Survey");

		const wildcardSubtree = await engine.retrieve("BM25", {
			topK: 20,
			scope: "/bookmarks/default/chrome/Profile 1/**",
		});
		expect(wildcardSubtree.results.map((r) => r.metadata.title)).toEqual(["p1 BM25 Notes"]);

		const grepHits = await skill.grep("research.example.org/p1", {
			scope: "/bookmarks/default/chrome/Profile 1/Bookmarks Bar/Research",
		});
		expect(grepHits).toHaveLength(2);

		for (const malformed of [
			"/bookmarks/default/chrome/Profile 1/../Profile 2",
			"/bookmarks/default/chrome/./Profile 1",
			"/bookmarks/default/chrome/Profile 1#frag",
			"/bookmarks/default/chrome/Profile 1\\..\\Profile 2",
		]) {
			const bad = await engine.retrieve("Retrieval", { topK: 10, scope: malformed });
			expect(bad.results).toEqual([]);
			expect(await skill.grep("example.org", { scope: malformed })).toEqual([]);
		}

		const { skills } = buildDatasourceSkills(
			{
				"work-bookmarks": {
					type: "bookmarks",
					connector: { platform: "darwin", env },
				},
			},
			join(root, "ws-alias"),
		);
		const aliased = skills[0]!;
		await aliased.index();
		const aliasEngine = new RetrievalEngine();
		aliasEngine.registerMany(aliased.retrievalMethods());
		const aliasHits = await aliasEngine.retrieve("Retrieval", {
			topK: 20,
			scope: "/work-bookmarks/work-bookmarks/chrome/Profile 1/Bookmarks Bar/Research",
		});
		expect(aliasHits.results.map((r) => r.metadata.title)).toEqual(["p1 Retrieval Survey"]);
	});

	it("enforces normalized allowedScopes without expanding access or permitting collisions", async () => {
		const root = tempRoot("autorag-bm-acl-realistic-");
		const home = join(root, "home");
		const env = { HOME: home };
		const darwinRoots = resolveDefaultBrowserRoots("darwin", env);

		writeBookmarksFile(join(darwinRoots.chrome[0]!, "Profile 1", "Bookmarks"), realisticBookmarksPayload("p1"));
		writeBookmarksFile(join(darwinRoots.chrome[0]!, "Profile 2", "Bookmarks"), realisticBookmarksPayload("p2"));
		writeBookmarksFile(join(darwinRoots.chrome[0]!, "Profile-1", "Bookmarks"), realisticBookmarksPayload("hyphen"));

		const skill = new BookmarksSkill({
			workspaceRoot: join(root, "ws"),
			allowedTags: ["bookmarks"],
			allowedScopes: ["/bookmarks/default/chrome/Profile 1/Bookmarks Bar/Research"],
			connectorOptions: { platform: "darwin", env },
		});
		await skill.index();

		const engine = new RetrievalEngine();
		engine.registerMany(skill.retrievalMethods());

		const unscoped = await engine.retrieve("Retrieval", { topK: 20 });
		expect(unscoped.results.map((r) => r.metadata.title)).toEqual(["p1 Retrieval Survey"]);

		const widened = await engine.retrieve("Retrieval", {
			topK: 20,
			scope: "/bookmarks/default",
		});
		expect(widened.results.map((r) => r.metadata.title)).toEqual(["p1 Retrieval Survey"]);

		const wildcardWidened = await engine.retrieve("Retrieval", {
			topK: 20,
			scope: "/bookmarks/default/chrome/**",
		});
		expect(wildcardWidened.results.map((r) => r.metadata.title)).toEqual(["p1 Retrieval Survey"]);

		const literalStarScope = await engine.retrieve("Retrieval", {
			topK: 20,
			scope: "/bookmarks/default/chrome/*",
		});
		expect(literalStarScope.results).toEqual([]);

		const sibling = await engine.retrieve("Private", {
			topK: 20,
			scope: "/bookmarks/default/chrome/Profile 1/Bookmarks Bar/Personal",
		});
		expect(sibling.results).toEqual([]);

		const collision = await engine.retrieve("Retrieval", {
			topK: 20,
			scope: "/bookmarks/default/chrome/Profile-1",
		});
		expect(collision.results).toEqual([]);

		const grepPrivate = await skill.grep("personal.example.org");
		expect(grepPrivate).toEqual([]);
		const grepHyphen = await skill.grep("research.example.org/hyphen");
		expect(grepHyphen).toEqual([]);
		const grepAllowed = await skill.grep("research.example.org");
		expect(grepAllowed.length).toBeGreaterThan(0);
		for (const hit of grepAllowed) {
			expect(hit.source).toContain(
				`/chrome/${sanitizeIdSegment("Profile 1")}/${sanitizeIdSegment("Bookmarks Bar")}/Research`,
			);
		}

		const described = skill.describeSources().filter((entry) => entry.metadata.hierarchy !== undefined);
		expect(described.length).toBeGreaterThan(0);
		for (const entry of described) {
			expect(entry.source).toContain(
				`/chrome/${sanitizeIdSegment("Profile 1")}/${sanitizeIdSegment("Bookmarks Bar")}/Research`,
			);
		}
	});
});

describe("PR #2382 regression: bookmark URL privacy, scheme filtering, and stale cache safety", () => {
	it("excludes unsafe schemes, strips credentials/sensitive query params/fragments independently of secretRedactionEnabled, and cleans stale caches", async () => {
		const root = tempRoot("autorag-bm-url-security-");
		const workspace = join(root, "workspace");
		const filePath = join(root, "Profile 1", "Bookmarks");
		const payload = {
			version: 1,
			roots: {
				bookmark_bar: {
					id: "1",
					name: "Bookmarks Bar",
					type: "folder",
					children: [
						{
							id: "2",
							guid: "guid-file-url",
							name: "Local Private PDF",
							type: "url",
							url: "file:///Users/synthetic-user/Documents/private.pdf",
							date_added: webkitMicros("2026-06-10T00:00:00Z"),
						},
						{
							id: "3",
							guid: "guid-cred-query",
							name: "Portal Dashboard",
							type: "url",
							url: "https://synth-user:synth-pass-999@portal.example.com/app?page=2&token=toksynthalpha&API_KEY=key_synth_2&%74oken=tok_synth_3&access%5Ftoken=tok_synth_4&token=tok_synth_5&code=code_synth_6&secret=sec_synth_7&password=pw_synth_8&auth=auth_synth_9&session=sess_synth_10&session_id=sid_synth_11&sig=sig_synth_12&signature=sign_synth_13&refresh_token=rt_synth_14&id_token=id_synth_15&client_secret=cs_synth_16&authorization=az_synth_17&apikey=ak_synth_18&key=k_synth_19&empty_secret=&SECRET=&user[password]=bracketpassalpha#access_token=frag_test_aaa",
							date_added: webkitMicros("2026-06-11T00:00:00Z"),
						},
						{
							id: "4",
							guid: "guid-title-url",
							name: "https://title-user:title-pass-888@copy.example.com/login?access_token=title_tok_synth#frag_secret_synth",
							type: "url",
							url: "https://title-user:title-pass-888@copy.example.com/login?access_token=title_tok_synth&view=full#frag_secret_synth",
							date_added: webkitMicros("2026-06-12T00:00:00Z"),
						},
						{
							id: "4b",
							guid: "guid-title-embedded-url",
							name: "Embedded Summary (https://emb-user:embpassalpha@embed.example.com/auth?token=embtokalpha#frag_emb)",
							type: "url",
							url: "https://embed.example.com/home?tab=overview",
							date_added: webkitMicros("2026-06-12T00:30:00Z"),
						},
						{
							id: "5",
							guid: "guid-js",
							name: "Bookmarklet",
							type: "url",
							url: "javascript:alert('synth-xss')",
							date_added: webkitMicros("2026-06-12T01:00:00Z"),
						},
						{
							id: "6",
							guid: "guid-chrome",
							name: "Chrome Passwords",
							type: "url",
							url: "chrome://settings/passwords",
							date_added: webkitMicros("2026-06-12T02:00:00Z"),
						},
						{
							id: "7",
							guid: "guid-edge",
							name: "Edge Privacy",
							type: "url",
							url: "edge://settings/privacy",
							date_added: webkitMicros("2026-06-12T03:00:00Z"),
						},
						{
							id: "8",
							guid: "guid-brave",
							name: "Brave Wallet",
							type: "url",
							url: "brave://wallet",
							date_added: webkitMicros("2026-06-12T04:00:00Z"),
						},
						{
							id: "9",
							guid: "guid-arc",
							name: "Arc Settings",
							type: "url",
							url: "arc://settings",
							date_added: webkitMicros("2026-06-12T05:00:00Z"),
						},
						{
							id: "10",
							guid: "guid-about",
							name: "About Blank",
							type: "url",
							url: "about:blank",
							date_added: webkitMicros("2026-06-12T06:00:00Z"),
						},
						{
							id: "11",
							guid: "guid-data",
							name: "Inline Data",
							type: "url",
							url: "data:text/html,<h1>synth-data</h1>",
							date_added: webkitMicros("2026-06-12T07:00:00Z"),
						},
						{
							id: "12",
							guid: "guid-malformed",
							name: "Broken Bookmark",
							type: "url",
							url: "not-a-valid-url-synth",
							date_added: webkitMicros("2026-06-12T08:00:00Z"),
						},
						{
							id: "13",
							guid: "guid-valid-http",
							name: "HTTP Guide",
							type: "url",
							url: "http://docs.example.org/guide?lang=en&page=3#section-2",
							date_added: webkitMicros("2026-06-13T00:00:00Z"),
						},
						{
							id: "14",
							guid: "guid-valid-https",
							name: "HTTPS Search",
							type: "url",
							url: "https://arxiv.org/search/?query=hybrid+retrieval&sort=date",
							date_added: webkitMicros("2026-06-14T00:00:00Z"),
						},
					],
				},
			},
		};
		writeBookmarksFile(filePath, payload);
		const originalBytes = readFileSync(filePath, "utf8");

		configureSecretRedaction({ redact: false });
		try {
			const connector = new BookmarksConnector({ profilePath: filePath });
			const fetched = await connector.fetch();
			expect(fetched.ok).toBe(true);
			if (fetched.ok) {
				expect(fetched.documents.map((d) => d.metadata?.guid)).toEqual([
					"guid-cred-query",
					"guid-title-url",
					"guid-title-embedded-url",
					"guid-valid-http",
					"guid-valid-https",
				]);
				const embeddedTitleDoc = fetched.documents.find((d) => d.metadata?.guid === "guid-title-embedded-url");
				expect(embeddedTitleDoc?.title).toBe("Embedded Summary (https://embed.example.com/auth)");
				const portal = fetched.documents.find((d) => d.metadata?.guid === "guid-cred-query");
				expect(portal?.metadata?.url).toBe("https://portal.example.com/app?page=2");
				expect(portal?.content).toContain("https://portal.example.com/app?page=2");
				const serializedFetched = JSON.stringify(fetched);
				for (const secretMarker of [
					"synthetic-user",
					"synth-user",
					"synth-pass-999",
					"toksynthalpha",
					"key_synth_2",
					"tok_synth_3",
					"tok_synth_4",
					"tok_synth_5",
					"code_synth_6",
					"sec_synth_7",
					"pw_synth_8",
					"auth_synth_9",
					"sess_synth_10",
					"sid_synth_11",
					"sig_synth_12",
					"sign_synth_13",
					"rt_synth_14",
					"id_synth_15",
					"cs_synth_16",
					"az_synth_17",
					"ak_synth_18",
					"k_synth_19",
					"frag_test_aaa",
					"title-user",
					"title-pass-888",
					"title_tok_synth",
					"frag_secret_synth",
					"bracketpassalpha",
					"emb-user",
					"embpassalpha",
					"embtokalpha",
					"frag_emb",
					"synth-xss",
					"synth-data",
					"not-a-valid-url-synth",
					"file://",
					"javascript:",
					"chrome://",
					"edge://",
					"brave://",
					"arc://",
					"about:",
					"data:",
				]) {
					expect(serializedFetched).not.toContain(secretMarker);
				}

				const httpDoc = fetched.documents.find((d) => d.metadata?.guid === "guid-valid-http");
				expect(httpDoc?.metadata?.url).toBe("http://docs.example.org/guide?lang=en&page=3");
				const httpsDoc = fetched.documents.find((d) => d.metadata?.guid === "guid-valid-https");
				expect(httpsDoc?.metadata?.url).toBe("https://arxiv.org/search/?query=hybrid+retrieval&sort=date");
			}

			const skill = new BookmarksSkill({
				workspaceRoot: workspace,
				connectorOptions: { profilePath: filePath },
			});
			const indexResult = await skill.index();
			expect(indexResult).toMatchObject({ ok: true, chunkCount: 5 });
			expect(JSON.stringify(indexResult.diagnostics)).not.toContain("synth");

			const engine = new RetrievalEngine();
			engine.registerMany(skill.retrievalMethods());

			const portalSearch = await engine.retrieve("Portal Dashboard", { topK: 10 });
			expect(portalSearch.results).toHaveLength(1);
			expect(portalSearch.results[0]?.metadata.url).toBe("https://portal.example.com/app?page=2");

			expect((await engine.retrieve("toksynthalpha", { topK: 10 })).results).toEqual([]);
			expect((await engine.retrieve("synth-pass-999", { topK: 10 })).results).toEqual([]);
			expect((await engine.retrieve("private.pdf", { topK: 10 })).results).toEqual([]);
			expect(await skill.grep("toksynthalpha")).toEqual([]);
			expect(await skill.grep("synth-pass-999")).toEqual([]);
			expect(await skill.grep("file://")).toEqual([]);

			const storePath = datasourceChunkStorePath(workspace, "bookmarks", "default");
			const persisted = readFileSync(storePath, "utf8");
			expect(persisted).not.toContain("synth-pass-999");
			expect(persisted).not.toContain("toksynthalpha");
			expect(persisted).not.toContain("file://");
		} finally {
			configureSecretRedaction({ redact: false });
		}

		configureSecretRedaction({ redact: true });
		try {
			const skillRedacted = new BookmarksSkill({
				workspaceRoot: join(root, "ws-redact-on"),
				connectorOptions: { profilePath: filePath },
			});
			await skillRedacted.index();
			const hits = await skillRedacted.retrievalMethods()[0]?.retrieve("Portal Dashboard", { topK: 5 });
			expect(hits?.[0]?.metadata.url).toBe("https://portal.example.com/app?page=2");
		} finally {
			configureSecretRedaction({ redact: false });
		}

		const staleWorkspace = join(root, "ws-stale");
		const staleStore = new DatasourceChunkStore({
			skillName: "bookmarks",
			instanceId: "default",
			workspaceRoot: staleWorkspace,
		});
		staleStore.replaceDocuments([
			...Array.from({ length: 30 }, (_, index) => ({
				docId: `legacy-file-${index}`,
				hierarchy: ["custom", "Profile 1", "Bookmarks Bar"],
				title: "Legacy Portal",
				content: `Legacy Portal\nURL: file:///Users/synthetic-user/staleprivateonly-${index}.pdf\nFolder: Bookmarks Bar`,
				metadata: { url: `file:///Users/synthetic-user/staleprivateonly-${index}.pdf` },
			})),
			{
				docId: "legacy-cred",
				hierarchy: ["custom", "Profile 1", "Bookmarks Bar"],
				title: "Legacy Portal (https://legacy-user:legacypasswordbeta@legacy.example.com/path?token=legacytokalpha)",
				content:
					"Legacy Portal (https://legacy-user:legacypasswordbeta@legacy.example.com/path?token=legacytokalpha)\nURL: https://legacy-user:legacypasswordbeta@legacy.example.com/path?ok=1&token=legacytokalpha#access_token=legacy_frag\nFolder: Bookmarks Bar",
				metadata: {
					url: "https://legacy-user:legacypasswordbeta@legacy.example.com/path?ok=1&token=legacytokalpha#access_token=legacy_frag",
				},
			},
		]);

		const cleanWorkspace = join(root, "ws-clean-compare");
		const cleanStore = new DatasourceChunkStore({
			skillName: "bookmarks",
			instanceId: "default",
			workspaceRoot: cleanWorkspace,
		});
		cleanStore.replaceDocuments([
			{
				docId: "legacy-cred",
				hierarchy: ["custom", "Profile 1", "Bookmarks Bar"],
				title: "Legacy Portal (https://legacy.example.com/path)",
				content:
					"Legacy Portal (https://legacy.example.com/path)\nURL: https://legacy.example.com/path?ok=1\nFolder: Bookmarks Bar",
				metadata: {
					url: "https://legacy.example.com/path?ok=1",
				},
			},
		]);
		const cleanSkill = new BookmarksSkill({
			workspaceRoot: cleanWorkspace,
			connectorOptions: { profilePath: filePath },
		});
		const cleanMethod = cleanSkill.retrievalMethods()[0]!;

		const staleSkill = new BookmarksSkill({
			workspaceRoot: staleWorkspace,
			connectorOptions: { profilePath: filePath },
		});
		const staleMethod = staleSkill.retrievalMethods()[0]!;
		expect(await staleMethod.retrieve("staleprivateonly", { topK: 10 })).toEqual([]);
		expect(await staleMethod.retrieve("legacytokalpha", { topK: 10 })).toEqual([]);
		expect(await staleMethod.retrieve("legacypasswordbeta", { topK: 10 })).toEqual([]);
		const topOneNoStarve = await staleMethod.retrieve("Legacy Portal", { topK: 1 });
		expect(topOneNoStarve).toHaveLength(1);
		expect(topOneNoStarve[0]?.metadata.chunkId).toBe("legacy-cred");
		const legacyPortalHits = await staleMethod.retrieve("Legacy Portal legacypasswordbeta", { topK: 10 });
		const cleanPortalHits = await cleanMethod.retrieve("Legacy Portal legacypasswordbeta", { topK: 10 });
		expect(legacyPortalHits).toHaveLength(1);
		expect(legacyPortalHits[0]?.score).toBe(cleanPortalHits[0]?.score);
		expect(legacyPortalHits[0]?.metadata.url).toBe("https://legacy.example.com/path?ok=1");
		expect(legacyPortalHits[0]?.metadata.title).toBe("Legacy Portal (https://legacy.example.com/path)");
		expect(legacyPortalHits[0]?.content).not.toContain("legacypasswordbeta");
		expect(legacyPortalHits[0]?.content).not.toContain("legacytokalpha");
		expect(await staleSkill.grep("legacytokalpha")).toEqual([]);
		expect(await staleSkill.grep("file://")).toEqual([]);

		await staleSkill.index();
		const staleDiskAfterRefresh = readFileSync(
			datasourceChunkStorePath(staleWorkspace, "bookmarks", "default"),
			"utf8",
		);
		expect(staleDiskAfterRefresh).not.toContain("legacypasswordbeta");
		expect(staleDiskAfterRefresh).not.toContain("legacytokalpha");
		expect(staleDiskAfterRefresh).not.toContain("file://");
		expect(readFileSync(filePath, "utf8")).toBe(originalBytes);
	});

	it("blocks canonical-looking raw folder and profile names from bypassing raw allowedScopes", async () => {
		const root = tempRoot("autorag-bm-spoof-");
		const home = join(root, "home");
		const env = { HOME: home };
		const darwinRoots = resolveDefaultBrowserRoots("darwin", env);

		const canonicalProfileSlug = sanitizeIdSegment("Profile 1");
		const canonicalFolderSlug = sanitizeIdSegment("R&D (2026)");

		writeBookmarksFile(join(darwinRoots.chrome[0]!, "Profile 1", "Bookmarks"), realisticBookmarksPayload("legit"));
		writeBookmarksFile(join(darwinRoots.chrome[0]!, canonicalProfileSlug, "Bookmarks"), {
			version: 1,
			roots: {
				bookmark_bar: {
					id: "1",
					name: "Bookmarks Bar",
					type: "folder",
					children: [
						{
							id: "2",
							name: canonicalFolderSlug,
							type: "folder",
							children: [
								{
									id: "3",
									guid: "guid-spoofed-profile",
									name: "Spoofed Profile R&D Roadmap",
									type: "url",
									url: "https://spoof.example.org/roadmap",
									date_added: webkitMicros("2026-06-16T09:00:00Z"),
								},
							],
						},
					],
				},
			},
		});

		const realPayload = realisticBookmarksPayload("real");
		realPayload.roots.bookmark_bar.children.push({
			id: "99",
			name: canonicalFolderSlug,
			type: "folder",
			children: [
				{
					id: "100",
					guid: "guid-spoofed-folder",
					name: "Spoofed Folder R&D Roadmap",
					type: "url",
					url: "https://spoof-folder.example.org/roadmap",
					date_added: webkitMicros("2026-06-16T09:00:00Z"),
				},
			],
		});
		writeBookmarksFile(join(darwinRoots.chrome[0]!, "Profile 1", "Bookmarks"), realPayload);

		const skill = new BookmarksSkill({
			workspaceRoot: join(root, "ws"),
			allowedScopes: ["/bookmarks/default/chrome/Profile 1/Bookmarks Bar/R&D (2026)"],
			connectorOptions: {
				platform: "darwin",
				env,
				profiles: ["Profile 1", canonicalProfileSlug],
			},
		});
		await skill.index();

		const engine = new RetrievalEngine();
		engine.registerMany(skill.retrievalMethods());

		const hits = await engine.retrieve("Roadmap", { topK: 10 });
		expect(hits.results.map((r) => r.metadata.guid)).toEqual(["guid-real-rnd"]);

		const spoofScopeAttempt = await engine.retrieve("Roadmap", {
			topK: 10,
			scope: `/bookmarks/default/chrome/${canonicalProfileSlug}/Bookmarks Bar/${canonicalFolderSlug}`,
		});
		expect(spoofScopeAttempt.results.map((r) => r.metadata.guid)).toEqual(["guid-real-rnd"]);

		const grepSpoof = await skill.grep("spoof");
		expect(grepSpoof).toEqual([]);
	});
});
