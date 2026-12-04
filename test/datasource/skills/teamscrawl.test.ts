import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { buildDatasourceSkills } from "../../../src/datasource/skills/factory.ts";
import { TeamscrawlClient, type TeamscrawlSkill } from "../../../src/datasource/skills/teamscrawl/index.ts";
import type { Embedder } from "../../../src/embedding/embedder.ts";

let root: string;
let binaryPath: string;
let logPath: string;
const opened: { close?(): void }[] = [];

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-teamscrawl-"));
	const binDir = join(root, "bin");
	mkdirSync(binDir, { recursive: true });
	binaryPath = join(binDir, "teamscrawl");
	logPath = join(root, "calls.jsonl");
});

afterEach(() => {
	for (const resource of opened.splice(0)) resource.close?.();
	rmSync(root, { recursive: true, force: true });
});

function writeFakeTeamscrawl(): void {
	writeFileSync(
		binaryPath,
		`#!/usr/bin/env node
import { appendFileSync } from "node:fs";
appendFileSync(${JSON.stringify(logPath)}, JSON.stringify({
  args: process.argv.slice(2),
  openai: process.env.OPENAI_API_KEY ?? null,
  teamsEnv: process.env.TEAMSCRAWL_TEST_MARKER ?? null,
}) + "\\n");
process.stdout.write(process.env.TEAMSCRAWL_FAKE_OUTPUT ?? "{}");
`,
	);
	chmodSync(binaryPath, 0o755);
}

function calls(): readonly {
	readonly args: readonly string[];
	readonly openai: string | null;
	readonly teamsEnv: string | null;
}[] {
	if (!existsSync(logPath)) return [];
	return readFileSync(logPath, "utf8")
		.trim()
		.split("\n")
		.filter((line) => line.length > 0)
		.map((line) => JSON.parse(line) as { args: string[]; openai: string | null; teamsEnv: string | null });
}

interface SeedRow {
	readonly eventId: string;
	readonly accountKey?: string;
	readonly chatJid: string;
	readonly chatName: string;
	readonly senderName: string;
	readonly text: string;
	readonly contentType?: string;
	readonly ts?: number;
	readonly deletedAt?: number | null;
}

function seedTeamsArchive(dbPath: string, rows: readonly SeedRow[]): void {
	const db = new DatabaseSync(dbPath);
	try {
		db.exec(`
			pragma journal_mode = wal;
			create table if not exists messages (
				event_id text not null unique,
				account_key text not null default '',
				chat_jid text not null,
				chat_name text not null default '',
				reply_chain_id text not null default '',
				message_id text not null default '',
				sender_name text not null default '',
				text text not null default '',
				content_type text not null default '',
				timestamp text not null default '',
				ts integer not null default 0,
				deleted_at integer,
				first_seen_at integer not null default 0,
				updated_at integer not null default 0
			);
			create virtual table if not exists messages_fts using fts5(
				text, chat_name, sender_name,
				content='messages', content_rowid='rowid', tokenize='unicode61'
			);
			create trigger if not exists messages_ai after insert on messages begin
				insert into messages_fts(rowid, text, chat_name, sender_name)
				values (new.rowid, new.text, new.chat_name, new.sender_name);
			end;
		`);
		const insert = db.prepare(`
			insert into messages (
				event_id, account_key, chat_jid, chat_name, message_id, sender_name, text, content_type, ts, deleted_at
			) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		`);
		for (const [index, row] of rows.entries()) {
			insert.run(
				row.eventId,
				row.accountKey ?? "tenant-1:user-1",
				row.chatJid,
				row.chatName,
				`m-${index}`,
				row.senderName,
				row.text,
				row.contentType ?? "Text",
				row.ts ?? 1764849600 + index,
				row.deletedAt ?? null,
			);
		}
	} finally {
		db.close();
	}
}

function createCountingEmbedder(): { readonly embedder: Embedder; readonly embeddedTexts: string[] } {
	const embeddedTexts: string[] = [];
	const vectorFor = (text: string): readonly number[] => {
		const lower = text.toLowerCase();
		const raw = [
			lower.includes("budget") || lower.includes("finance") ? 1 : 0.05,
			lower.includes("deploy") || lower.includes("release") ? 1 : 0.05,
			lower.includes("hiring") || lower.includes("interview") ? 1 : 0.05,
			0.1,
		];
		const norm = Math.hypot(...raw);
		return raw.map((x) => x / norm);
	};
	const embedder: Embedder = {
		async identity() {
			return { provider: "test", model: "test-teams-embedder", dimension: 4 };
		},
		async embed(texts: readonly string[]): Promise<readonly (readonly number[])[]> {
			embeddedTexts.push(...texts);
			return texts.map(vectorFor);
		},
	};
	return { embedder, embeddedTexts };
}

describe("TeamscrawlClient", () => {
	it("spawns sync and search with bounded private environment and flags", async () => {
		writeFakeTeamscrawl();
		const client = new TeamscrawlClient({
			binaryPath,
			databasePath: join(root, "teamscrawl.db"),
			leveldbPath: join(root, "cache.leveldb"),
			account: "tenant-1:user-1",
			env: {
				TEAMSCRAWL_FAKE_OUTPUT: JSON.stringify({ messages: 3, imported: 3 }),
				TEAMSCRAWL_TEST_MARKER: "allowed",
				OPENAI_API_KEY: "must-not-leak",
			},
		});

		expect(await client.sync()).toMatchObject({ ok: true, count: 3 });

		const searchClient = new TeamscrawlClient({
			binaryPath,
			env: {
				TEAMSCRAWL_FAKE_OUTPUT: JSON.stringify([
					{
						event_id: "tenant-1:user-1|c1|m1",
						chat_jid: "c1",
						chat_name: "Project Alpha",
						sender_name: "Ann Lee",
						account_key: "tenant-1:user-1",
						timestamp: "2026-12-04T09:00:00Z",
						snippet: "Budget draft is ready for review",
					},
				]),
			},
		});
		const search = await searchClient.search("budget", { topK: 5 });
		expect(search).toMatchObject({
			ok: true,
			hits: [{ id: "tenant-1:user-1|c1|m1", content: "Budget draft is ready for review", title: "Project Alpha" }],
		});

		expect(calls()[0]?.args).toEqual([
			"--json",
			"--db",
			join(root, "teamscrawl.db"),
			"--leveldb",
			join(root, "cache.leveldb"),
			"--account",
			"tenant-1:user-1",
			"sync",
		]);
		expect(calls()[1]?.args).toEqual(["--json", "search", "--limit", "5", "budget"]);
		expect(calls().every((c) => c.openai === null)).toBe(true);
		expect(calls()[0]?.teamsEnv).toBe("allowed");
	});

	it("returns non-throwing failures for missing binary and malformed JSON", async () => {
		const missing = new TeamscrawlClient({ binaryPath: join(root, "missing-teamscrawl") });
		expect(await missing.sync()).toMatchObject({ ok: false, reason: "binary-missing" });

		writeFakeTeamscrawl();
		const malformed = new TeamscrawlClient({
			binaryPath,
			env: { TEAMSCRAWL_FAKE_OUTPUT: "not-json" },
		});
		expect(await malformed.search("budget")).toMatchObject({ ok: false, reason: "invalid-output" });
	});
});

describe("TeamscrawlSkill + CrawlerSidecar incremental indexing", () => {
	it("incrementally embeds only new rows across refreshes, retrieves with opaque sources, and supports grep", async () => {
		writeFakeTeamscrawl();
		const dbPath = join(root, "teamscrawl.db");
		seedTeamsArchive(dbPath, [
			{
				eventId: "t1|c1|m1",
				chatJid: "c1",
				chatName: "Finance",
				senderName: "Ann",
				text: "Quarterly budget approval confirmed",
			},
			{
				eventId: "t1|c2|m2",
				chatJid: "c2",
				chatName: "Releases",
				senderName: "Bob",
				text: "Production deploy window starts Friday",
			},
		]);

		const { embedder, embeddedTexts } = createCountingEmbedder();
		const built = buildDatasourceSkills(
			{
				teams: {
					type: "teams",
					instanceId: "work",
					connector: {
						binaryPath,
						databasePath: dbPath,
						env: { TEAMSCRAWL_FAKE_OUTPUT: JSON.stringify({ imported: 2, messages: 2 }) },
					},
				},
			},
			root,
			{ embedder },
		);

		expect(built.unknown).toEqual([]);
		expect(built.skills).toHaveLength(1);
		const skill = built.skills[0] as TeamscrawlSkill;
		opened.push(skill);

		const firstIndex = await skill.index();
		expect(firstIndex.ok).toBe(true);
		expect(embeddedTexts).toHaveLength(2);
		expect(existsSync(join(root, ".autorag", "datasources", "teams", "work", "sidecar.sqlite"))).toBe(true);

		seedTeamsArchive(dbPath, [
			{
				eventId: "t1|c1|m3",
				chatJid: "c1",
				chatName: "Finance",
				senderName: "Chris",
				text: "Updated hiring headcount plan",
			},
			{
				eventId: "t1|c1|m-sys",
				chatJid: "c1",
				chatName: "Finance",
				senderName: "",
				text: '{"eventtime":1785396638826}',
				contentType: "ThreadActivity/MemberJoined",
			},
		]);
		const secondIndex = await skill.index();
		expect(secondIndex.ok).toBe(true);
		expect(embeddedTexts).toHaveLength(3);
		expect(await skill.grep("eventtime")).toEqual([]);

		const semanticMethod = skill.retrievalMethods().find((m) => m.describe().capabilities.includes("semantic"));
		expect(semanticMethod).toBeDefined();
		const results = await semanticMethod!.retrieve("budget", { topK: 5 });
		expect(results.length).toBeGreaterThan(0);
		expect(results[0]?.content).toContain("Quarterly budget approval");
		expect(results[0]?.source).toBe("/teams/work/chunks/t1|c1|m1");
		expect(results[0]?.source).not.toContain("#");

		const narrowed = await semanticMethod!.retrieve("deploy", { topK: 5, scope: "/teams/work" });
		expect(narrowed.every((r) => r.source.startsWith("/teams/work/"))).toBe(true);
		const emptyScope = await semanticMethod!.retrieve("deploy", { topK: 5, scope: "/teams/other" });
		expect(emptyScope).toEqual([]);

		const grepHits = await skill.grep("headcount");
		expect(grepHits).toHaveLength(1);
		expect(grepHits[0]?.content).toContain("Updated hiring headcount plan");
	});

	it("enforces channel allowlist and returns diagnostic on missing binary without throwing", async () => {
		const dbPath = join(root, "teamscrawl.db");
		seedTeamsArchive(dbPath, [
			{ eventId: "t1|c1|m1", chatJid: "c1", chatName: "Allowed", senderName: "Ann", text: "alpha secret" },
			{ eventId: "t1|c2|m2", chatJid: "c2", chatName: "Blocked", senderName: "Bob", text: "alpha secret" },
		]);

		const built = buildDatasourceSkills(
			{
				teams: {
					type: "teams",
					channels: { ids: ["c1"] },
					connector: {
						binaryPath: join(root, "nonexistent-teamscrawl"),
						databasePath: dbPath,
					},
				},
			},
			root,
		);
		const skill = built.skills[0] as TeamscrawlSkill;
		opened.push(skill);

		const indexResult = await skill.index();
		expect(indexResult.ok).toBe(false);
		expect(indexResult.diagnostics[0]?.code).toBe("datasource-unavailable");

		const grepHits = await skill.grep("alpha secret");
		expect(grepHits).toHaveLength(1);
		expect(grepHits[0]?.source).toBe("/teams/teams/chunks/t1|c1|m1");
		expect(grepHits[0]?.label).toBe("chats/Allowed | Ann");
	});
});
