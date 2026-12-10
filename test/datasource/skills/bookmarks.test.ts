import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
	BookmarksConnector,
	BookmarksSkill,
	buildDatasourceSkills,
	discoverBookmarkFiles,
	parseChromiumTimestampMs,
	resolveDefaultBrowserRoots,
} from "../../../src/datasource/index.ts";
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
		expect(missing.explicitMissing).toBe(missingPath);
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
					connector: { profilePath: profileFile },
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
