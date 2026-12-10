import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { NotcrawlClient, NotionSkill } from "../../../src/datasource/skills/notion/index.ts";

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

function writeNotcrawlArchive(rows: readonly { id: string; created: number | null; edited: number | null }[]): string {
	const dbPath = join(root, "notcrawl.db");
	const db = new DatabaseSync(dbPath);
	db.exec(
		"CREATE TABLE pages (id TEXT PRIMARY KEY, title TEXT NOT NULL, created_time INTEGER, last_edited_time INTEGER, alive INTEGER NOT NULL DEFAULT 1)",
	);
	const insert = db.prepare("INSERT INTO pages (id, title, created_time, last_edited_time) VALUES (?, ?, ?, ?)");
	for (const row of rows) insert.run(row.id, row.id, row.created, row.edited);
	db.close();
	return dbPath;
}

describe("Notion hit dates", () => {
	const created = Date.UTC(2026, 11, 1, 9);
	const edited = Date.UTC(2026, 11, 9, 18);
	const tsv = "page\tpage-1\tOnboarding\tNew hires\npage\tpage-2\tRunbook\tRestart\npage\tpage-3\tDraft\tTodo\n";

	it("dates tab-separated hits by the archive's creation time and keeps the edit time", async () => {
		writeFakeNotcrawl();
		const databasePath = writeNotcrawlArchive([
			{ id: "page-1", created, edited },
			{ id: "page-2", created: null, edited },
		]);
		const client = new NotcrawlClient({ binaryPath, databasePath, env: { NOTCRAWL_FAKE_OUTPUT: tsv } });
		const search = await client.search("q", { topK: 5 });
		if (!search.ok) throw new Error(`search failed: ${JSON.stringify(search)}`);
		expect(search.hits.map((hit) => [hit.id, hit.publishedAt])).toEqual([
			["page-1", created],
			["page-2", edited],
			["page-3", undefined],
		]);
		expect(search.hits[0]?.metadata).toMatchObject({
			createdTime: new Date(created).toISOString(),
			lastEditedTime: new Date(edited).toISOString(),
		});
	});

	it("leaves hits undated when the archive is missing", async () => {
		writeFakeNotcrawl();
		const client = new NotcrawlClient({
			binaryPath,
			databasePath: join(root, "missing.db"),
			env: { NOTCRAWL_FAKE_OUTPUT: tsv },
		});
		const search = await client.search("q", { topK: 5 });
		if (!search.ok) throw new Error(`search failed: ${JSON.stringify(search)}`);
		expect(search.hits.every((hit) => hit.publishedAt === undefined)).toBe(true);
	});

	it("prefers created_time over last_edited_time in JSON output", async () => {
		writeFakeNotcrawl();
		const client = new NotcrawlClient({
			binaryPath,
			databasePath: join(root, "missing.db"),
			env: {
				NOTCRAWL_FAKE_OUTPUT: JSON.stringify([
					{
						page_id: "p",
						snippet: "s",
						created_time: "2026-12-01T09:00:00Z",
						last_edited_time: "2026-12-09T18:00:00Z",
					},
					{ page_id: "q", snippet: "s", last_edited_time: "2026-12-09T18:00:00Z" },
				]),
			},
		});
		const search = await client.search("q", { topK: 5 });
		if (!search.ok) throw new Error(`search failed: ${JSON.stringify(search)}`);
		expect(search.hits.map((hit) => hit.publishedAt)).toEqual([created, edited]);
	});

	it("passes the creation date through to retrieval results for time windows", async () => {
		writeFakeNotcrawl();
		const databasePath = writeNotcrawlArchive([{ id: "page-1", created, edited }]);
		const client = new NotcrawlClient({ binaryPath, databasePath, env: { NOTCRAWL_FAKE_OUTPUT: tsv } });
		const [method] = new NotionSkill({ client, instanceId: "workspace" }).retrievalMethods();
		const results = await method?.retrieve("q", { topK: 5 });
		expect(results?.find((result) => result.source.endsWith("/page-1"))?.metadata.publishedAt).toBe(created);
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
