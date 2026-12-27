import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { NotcrawlClient, NotionSkill } from "../../../src/datasource/skills/notion/index.ts";
import { applyTimeWindow } from "../../../src/retrieval/time-window.ts";

let root: string;
let binaryPath: string;
let logPath: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-notcrawl-"));
	const binDir = join(root, "bin");
	mkdirSync(binDir, { recursive: true });
	binaryPath = join(binDir, process.platform === "win32" ? "notcrawl.mjs" : "notcrawl");
	logPath = join(root, "calls.jsonl");
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

function writeFakeNotcrawl(): void {
	writeFileSync(
		binaryPath,
		`#!/usr/bin/env node
import { appendFileSync } from "node:fs";
appendFileSync(${JSON.stringify(logPath)}, JSON.stringify({
  args: process.argv.slice(2),
  openai: process.env.OPENAI_API_KEY ?? null,
  updateCheck: process.env.CRAWLKIT_NO_UPDATE_CHECK ?? null,
}) + "\\n");
process.stdout.write(process.env.NOTCRAWL_FAKE_OUTPUT ?? "{}");
`,
	);
	chmodSync(binaryPath, 0o755);
}

function calls(): readonly {
	readonly args: readonly string[];
	readonly openai: string | null;
	readonly updateCheck: string | null;
}[] {
	if (!existsSync(logPath)) return [];
	return readFileSync(logPath, "utf8")
		.trim()
		.split("\n")
		.filter((line) => line.length > 0)
		.map((line) => {
			const parsed: unknown = JSON.parse(line);
			if (!isCall(parsed)) throw new Error("unexpected fake notcrawl call");
			return parsed;
		});
}

describe("NotcrawlClient", () => {
	it("spawns sync and search with bounded private environment", async () => {
		writeFakeNotcrawl();
		const client = new NotcrawlClient({
			binaryPath,
			configPath: join(root, "notcrawl.yaml"),
			env: {
				NOTCRAWL_FAKE_OUTPUT: JSON.stringify({ synced: 7 }),
				OPENAI_API_KEY: "must-not-leak",
			},
		});

		const sync = await client.sync();
		if (!sync.ok) throw new Error(`sync failed: ${JSON.stringify(sync)}`);
		expect(sync).toMatchObject({ ok: true, count: 7 });
		const searchClient = new NotcrawlClient({
			binaryPath,
			env: {
				NOTCRAWL_FAKE_OUTPUT: JSON.stringify([
					{
						page_id: "page-1",
						title: "Onboarding",
						parent_title: "Team wiki",
						last_edited_time: "2026-08-16T01:02:03Z",
						snippet: "New hires meet their buddy on day one",
					},
				]),
			},
		});
		const search = await searchClient.search("onboarding", { topK: 5 });
		expect(search).toMatchObject({
			ok: true,
			hits: [{ id: "page-1", content: "New hires meet their buddy on day one", title: "Onboarding" }],
		});

		expect(calls()[0]?.args).toEqual(["--config", join(root, "notcrawl.yaml"), "sync"]);
		expect(calls()[1]?.args).toEqual(["search", "onboarding", "--limit", "5"]);
		expect(calls().every((call) => call.openai === null)).toBe(true);
		expect(calls().every((call) => call.updateCheck === "1")).toBe(true);
	});

	it("runs notcrawl against its own default store without a managed --db injection", async () => {
		writeFakeNotcrawl();
		const client = new NotcrawlClient({
			binaryPath,
			workspacePath: root,
			env: { NOTCRAWL_FAKE_OUTPUT: JSON.stringify({ synced: 2 }) },
		});

		expect(await client.sync()).toMatchObject({ ok: true, count: 2 });
		const args = calls()[0]?.args ?? [];
		expect(args).not.toContain("--db");
		expect(args.join(" ")).not.toContain(".autorag/datasources/notcrawl");
	});

	it("parses notcrawl 0.6 tab-separated search output without --json", async () => {
		writeFakeNotcrawl();
		const client = new NotcrawlClient({
			binaryPath,
			env: {
				NOTCRAWL_FAKE_OUTPUT:
					"page\tpage-1\tOnboarding\tNew hires meet their buddy on day one\ndatabase\tdb-2\tTeam wiki\tRollup of all team docs\n",
			},
		});
		const search = await client.search("onboarding", { topK: 5 });
		expect(search).toMatchObject({
			ok: true,
			hits: [
				{ id: "page-1", content: "New hires meet their buddy on day one", title: "Onboarding" },
				{ id: "db-2", content: "Rollup of all team docs", title: "Team wiki" },
			],
		});
		expect(calls()[0]?.args).toEqual(["search", "onboarding", "--limit", "5"]);
	});

	it("parses the notcrawl 0.6 sync text summary count", async () => {
		writeFakeNotcrawl();
		const client = new NotcrawlClient({
			binaryPath,
			env: { NOTCRAWL_FAKE_OUTPUT: "desktop: pages=3 blocks=40 teams=1 collections=2 comments=0 snapshot=\n" },
		});
		expect(await client.sync()).toMatchObject({ ok: true, count: 3 });
	});

	it("maps a missing binary and malformed output without throwing", async () => {
		const missing = new NotcrawlClient({ binaryPath: join(root, "missing") });
		expect(await missing.sync()).toMatchObject({ ok: false, reason: "binary-missing" });

		writeFakeNotcrawl();
		const malformed = new NotcrawlClient({
			binaryPath,
			env: { NOTCRAWL_FAKE_OUTPUT: "not-json" },
		});
		expect(await malformed.search("query")).toMatchObject({ ok: false, reason: "invalid-output" });
	});
});

describe("NotionSkill", () => {
	it("indexes and retrieves Notion pages through the notcrawl surface", async () => {
		writeFakeNotcrawl();
		const syncClient = new NotcrawlClient({
			binaryPath,
			env: { NOTCRAWL_FAKE_OUTPUT: JSON.stringify({ synced: 1 }) },
		});
		const skill = new NotionSkill({ client: syncClient, instanceId: "workspace" });
		expect(skill.describe()).toMatchObject({
			name: "notion",
			type: "notion-archive",
			requiresExternalCli: true,
		});
		expect(await skill.index()).toMatchObject({ ok: true, chunkCount: 1 });

		const searchClient = new NotcrawlClient({
			binaryPath,
			env: {
				NOTCRAWL_FAKE_OUTPUT: JSON.stringify([
					{ page_id: "page-2", title: "Runbook", parent_title: "Ops", content: "Restart cluster after drain" },
				]),
			},
		});
		const searchable = new NotionSkill({ client: searchClient, instanceId: "workspace" });
		const [method] = searchable.retrievalMethods();
		const results = await method?.retrieve("restart cluster", { topK: 5 });
		expect(results?.[0]?.source).toBe("/notion/workspace/chunks/page-2");
		expect(results?.[0]?.metadata).toMatchObject({ backend: "notcrawl", title: "Runbook" });
	});

	it("dates tab-separated notcrawl 0.6 hits from the archive and supports since/until windows", async () => {
		writeFakeNotcrawl();
		const dbPath = join(root, "notcrawl.db");
		const createdNov = Date.parse("2026-11-10T09:00:00.000Z");
		const editedDec = Date.parse("2026-12-05T12:00:00.000Z");
		const createdOct = Date.parse("2026-10-15T08:00:00.000Z");
		const editedNov = Date.parse("2026-11-12T10:00:00.000Z");
		const editedOnlyNov = Date.parse("2026-11-18T14:30:00.000Z");
		const db = new DatabaseSync(dbPath);
		db.exec(`
			CREATE TABLE pages (
				id TEXT PRIMARY KEY,
				title TEXT NOT NULL,
				created_time INTEGER,
				last_edited_time INTEGER,
				alive INTEGER NOT NULL
			);
		`);
		const insert = db.prepare(
			"INSERT INTO pages (id, title, created_time, last_edited_time, alive) VALUES (?, ?, ?, ?, 1)",
		);
		insert.run("page-nov", "Nov Meeting Notes", createdNov, editedDec);
		insert.run("page-oct", "Oct Meeting Notes", createdOct, editedNov);
		insert.run("page-edited-only", "Edited Only Notes", null, editedOnlyNov);
		db.close();

		const tsv = [
			"page\tpage-nov\tNov Meeting Notes\tKickoff agenda",
			"page\tpage-oct\tOct Meeting Notes\tOlder kickoff agenda",
			"page\tpage-edited-only\tEdited Only Notes\tFallback edited date",
			"page\tpage-missing\tMissing Page\tNot stored in archive",
		].join("\n");

		const skill = new NotionSkill({
			instanceId: "workspace",
			connectorOptions: {
				binaryPath,
				databasePath: dbPath,
				env: { NOTCRAWL_FAKE_OUTPUT: `${tsv}\n` },
			},
		});

		const [method] = skill.retrievalMethods();
		const results = await method!.retrieve("meeting notes", { topK: 10 });
		expect(results).toHaveLength(4);

		const byId = new Map(results.map((r) => [r.id, r]));
		expect(byId.get("notion:workspace:page-nov")?.metadata).toMatchObject({
			publishedAt: createdNov,
			createdTime: "2026-11-10T09:00:00.000Z",
			lastEditedTime: "2026-12-05T12:00:00.000Z",
		});
		expect(byId.get("notion:workspace:page-oct")?.metadata).toMatchObject({
			publishedAt: createdOct,
			createdTime: "2026-10-15T08:00:00.000Z",
			lastEditedTime: "2026-11-12T10:00:00.000Z",
		});
		expect(byId.get("notion:workspace:page-edited-only")?.metadata.publishedAt).toBe(editedOnlyNov);
		expect(byId.get("notion:workspace:page-edited-only")?.metadata.createdTime).toBeUndefined();
		expect(byId.get("notion:workspace:page-edited-only")?.metadata.lastEditedTime).toBe("2026-11-18T14:30:00.000Z");
		expect(byId.get("notion:workspace:page-missing")?.metadata.publishedAt).toBeUndefined();

		const windowed = applyTimeWindow(results, {
			since: Date.parse("2026-11-01T00:00:00.000Z"),
			until: Date.parse("2026-12-01T00:00:00.000Z"),
		});
		expect(windowed.kept.map((r) => r.source)).toEqual([
			"/notion/workspace/chunks/page-nov",
			"/notion/workspace/chunks/page-edited-only",
		]);
		expect(windowed.untimed).toBe(1);
	});

	it("leaves hits undated when the archive is missing and prefers created_time in JSON output", async () => {
		writeFakeNotcrawl();
		const missingDb = join(root, "absent-notcrawl.db");
		const tsvClient = new NotcrawlClient({
			binaryPath,
			databasePath: missingDb,
			env: { NOTCRAWL_FAKE_OUTPUT: "page\tpage-1\tNotes\tBody text\n" },
		});
		const tsvSearch = await tsvClient.search("notes", { topK: 5 });
		expect(tsvSearch.ok).toBe(true);
		if (tsvSearch.ok) {
			expect(tsvSearch.hits[0]?.publishedAt).toBeUndefined();
			expect(tsvSearch.hits[0]?.metadata?.createdTime).toBeUndefined();
			expect(tsvSearch.hits[0]?.metadata?.lastEditedTime).toBeUndefined();
		}

		const jsonClient = new NotcrawlClient({
			binaryPath,
			databasePath: missingDb,
			env: {
				NOTCRAWL_FAKE_OUTPUT: JSON.stringify([
					{
						page_id: "page-json-both",
						title: "Design Doc",
						created_time: "2026-11-03T07:00:00Z",
						last_edited_time: "2026-12-02T08:00:00Z",
						snippet: "Created in November",
					},
					{
						page_id: "page-json-edited",
						title: "Legacy Doc",
						last_edited_time: "2026-11-04T09:00:00Z",
						snippet: "Only edited time present",
					},
				]),
			},
		});
		const jsonSearch = await jsonClient.search("doc", { topK: 5 });
		expect(jsonSearch.ok).toBe(true);
		if (jsonSearch.ok) {
			expect(jsonSearch.hits[0]?.publishedAt).toBe(Date.parse("2026-11-03T07:00:00Z"));
			expect(jsonSearch.hits[0]?.metadata).toMatchObject({
				createdTime: "2026-11-03T07:00:00Z",
				lastEditedTime: "2026-12-02T08:00:00Z",
			});
			expect(jsonSearch.hits[1]?.publishedAt).toBe(Date.parse("2026-11-04T09:00:00Z"));
			expect(jsonSearch.hits[1]?.metadata?.createdTime).toBeUndefined();
			expect(jsonSearch.hits[1]?.metadata?.lastEditedTime).toBe("2026-11-04T09:00:00Z");
		}
	});

	it("enriches undated hits from custom clients using connectorOptions.databasePath", async () => {
		const dbPath = join(root, "custom-notcrawl.db");
		const createdAt = Date.parse("2026-11-20T15:00:00.000Z");
		const db = new DatabaseSync(dbPath);
		db.exec(`
			CREATE TABLE pages (
				id TEXT PRIMARY KEY,
				created_time TEXT,
				last_edited_time TEXT
			);
		`);
		db.prepare("INSERT INTO pages (id, created_time, last_edited_time) VALUES (?, ?, ?)").run(
			"page-custom",
			"2026-11-20T15:00:00.000Z",
			"2026-11-25T16:00:00.000Z",
		);
		db.close();

		const skill = new NotionSkill({
			instanceId: "workspace",
			connectorOptions: { databasePath: dbPath },
			client: {
				sync: async () => ({ ok: true, count: 1, stdout: "", stderr: "", code: 0 }),
				search: async () => ({
					ok: true,
					hits: [{ id: "page-custom", content: "Retro notes", score: 1, title: "Retro" }],
					stdout: "",
					stderr: "",
					code: 0,
				}),
			},
		});

		const [method] = skill.retrievalMethods();
		const results = await method!.retrieve("retro", { topK: 5 });
		expect(results[0]?.metadata).toMatchObject({
			publishedAt: createdAt,
			createdTime: "2026-11-20T15:00:00.000Z",
			lastEditedTime: "2026-11-25T16:00:00.000Z",
		});
	});

	it("dates comment hits from comments table with parent page fallback and resolves db_path from configPath", async () => {
		writeFakeNotcrawl();
		const configDir = join(root, "cfg");
		mkdirSync(configDir, { recursive: true });
		const dbPath = join(configDir, "custom-archive.db");
		const configPath = join(configDir, "config.toml");
		writeFileSync(configPath, 'db_path = "./custom-archive.db"\n');

		const parentCreated = Date.parse("2026-11-05T09:00:00.000Z");
		const commentCreated = Date.parse("2026-11-14T11:30:00.000Z");
		const commentEdited = Date.parse("2026-11-15T12:00:00.000Z");

		const db = new DatabaseSync(dbPath);
		db.exec(`
			PRAGMA journal_mode = WAL;
			CREATE TABLE pages (
				id TEXT PRIMARY KEY,
				title TEXT NOT NULL,
				created_time INTEGER,
				last_edited_time INTEGER,
				alive INTEGER NOT NULL
			);
			CREATE TABLE comments (
				id TEXT PRIMARY KEY,
				page_id TEXT NOT NULL,
				created_time INTEGER,
				last_edited_time INTEGER
			);
		`);
		db.prepare("INSERT INTO pages (id, title, created_time, last_edited_time, alive) VALUES (?, ?, ?, ?, 1)").run(
			"page-parent",
			"Design Review",
			parentCreated,
			parentCreated,
		);
		db.prepare("INSERT INTO comments (id, page_id, created_time, last_edited_time) VALUES (?, ?, ?, ?)").run(
			"comment-dated",
			"page-parent",
			commentCreated,
			commentEdited,
		);
		db.prepare("INSERT INTO comments (id, page_id, created_time, last_edited_time) VALUES (?, ?, ?, ?)").run(
			"comment-parent-fallback",
			"page-parent",
			null,
			0,
		);
		db.close();

		const tsv = [
			"comment\tcomment-dated\tDesign Review\tLooks good to ship",
			"comment\tcomment-parent-fallback\tDesign Review\tFollow up note",
		].join("\n");

		const skill = new NotionSkill({
			instanceId: "workspace",
			connectorOptions: {
				binaryPath,
				configPath,
				env: { NOTCRAWL_FAKE_OUTPUT: `${tsv}\n` },
			},
		});

		const [method] = skill.retrievalMethods();
		const results = await method!.retrieve("design review", { topK: 10 });
		const byId = new Map(results.map((r) => [r.id, r]));

		expect(byId.get("notion:workspace:comment-dated")?.metadata).toMatchObject({
			publishedAt: commentCreated,
			createdTime: "2026-11-14T11:30:00.000Z",
			lastEditedTime: "2026-11-15T12:00:00.000Z",
		});
		expect(byId.get("notion:workspace:comment-parent-fallback")?.metadata).toMatchObject({
			publishedAt: parentCreated,
			createdTime: "2026-11-05T09:00:00.000Z",
			lastEditedTime: "2026-11-05T09:00:00.000Z",
		});
	});
});

function isCall(
	value: unknown,
): value is { readonly args: readonly string[]; readonly openai: string | null; readonly updateCheck: string | null } {
	if (typeof value !== "object" || value === null) return false;
	if (!("args" in value) || !Array.isArray(value.args) || !value.args.every((arg) => typeof arg === "string"))
		return false;
	return (
		"openai" in value &&
		(value.openai === null || typeof value.openai === "string") &&
		"updateCheck" in value &&
		(value.updateCheck === null || typeof value.updateCheck === "string")
	);
}
