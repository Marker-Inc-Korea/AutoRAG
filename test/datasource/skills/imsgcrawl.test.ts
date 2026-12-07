import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { buildDatasourceSkills } from "../../../src/datasource/skills/factory.ts";
import { ImsgcrawlClient, type ImsgcrawlSkill } from "../../../src/datasource/skills/imsgcrawl/index.ts";
import type { Embedder } from "../../../src/embedding/embedder.ts";
import { withPlatform } from "../../helpers/platform.ts";

let root: string;
let binaryPath: string;
let logPath: string;
const opened: { close?(): void }[] = [];

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-imsgcrawl-"));
	const binDir = join(root, "bin");
	mkdirSync(binDir, { recursive: true });
	binaryPath = join(binDir, "imsgcrawl");
	logPath = join(root, "calls.jsonl");
});

afterEach(() => {
	for (const resource of opened.splice(0)) resource.close?.();
	rmSync(root, { recursive: true, force: true });
});

function writeFakeImsgcrawl(): void {
	writeFileSync(
		binaryPath,
		`#!/usr/bin/env node
import { appendFileSync } from "node:fs";
appendFileSync(${JSON.stringify(logPath)}, JSON.stringify({
  args: process.argv.slice(2),
  openai: process.env.OPENAI_API_KEY ?? null,
  imsgEnv: process.env.IMSGCRAWL_TEST_MARKER ?? null,
}) + "\\n");
process.stdout.write(process.env.IMSGCRAWL_FAKE_OUTPUT ?? "{}");
`,
	);
	chmodSync(binaryPath, 0o755);
}

function calls(): readonly {
	readonly args: readonly string[];
	readonly openai: string | null;
	readonly imsgEnv: string | null;
}[] {
	if (!existsSync(logPath)) return [];
	return readFileSync(logPath, "utf8")
		.trim()
		.split("\n")
		.filter((line) => line.length > 0)
		.map((line) => JSON.parse(line) as { args: string[]; openai: string | null; imsgEnv: string | null });
}

interface SeedMessage {
	readonly sourceRowid: number;
	readonly guid?: string;
	readonly chatRowid: number;
	readonly chatDisplayName?: string;
	readonly chatIdentifier?: string;
	readonly handleRowid?: number;
	readonly handle?: string;
	readonly isFromMe?: boolean;
	readonly service?: string;
	/** Apple Core Data timestamp (nanoseconds, microseconds, or seconds since 2001-01-01T00:00:00Z). */
	readonly date?: bigint | number;
	readonly text: string;
	readonly dateRetracted?: number;
	readonly deletedAt?: string | null;
	/** Optional second chat rowid to verify multi-chat join deduplication. */
	readonly extraChatRowid?: number;
}

/** Seeds an SQLite archive matching openclaw/imsgcrawl's exact schema v2. */
function seedImsgcrawlArchive(dbPath: string, rows: readonly SeedMessage[]): void {
	const db = new DatabaseSync(dbPath);
	try {
		db.exec(`
			pragma journal_mode = wal;
			create table if not exists handles (
				source_rowid integer primary key,
				handle text not null,
				service text not null,
				uncanonicalized_id text,
				deleted_at text,
				deletion_reason text
			);
			create table if not exists chats (
				source_rowid integer primary key,
				guid text not null,
				chat_identifier text,
				service_name text,
				display_name text,
				room_name text,
				is_archived integer not null default 0,
				deleted_at text,
				deletion_reason text
			);
			create table if not exists chat_participants (
				chat_rowid integer not null,
				handle_rowid integer not null,
				deleted_at text,
				deletion_reason text,
				primary key (chat_rowid, handle_rowid)
			);
			create table if not exists chat_messages (
				chat_rowid integer not null,
				message_rowid integer not null,
				deleted_at text,
				deletion_reason text,
				primary key (chat_rowid, message_rowid)
			);
			create table if not exists messages (
				source_rowid integer primary key,
				guid text not null,
				handle_rowid integer not null default 0,
				date integer not null default 0,
				service text,
				is_from_me integer not null default 0,
				text text,
				has_attachments integer not null default 0,
				date_edited integer not null default 0,
				date_retracted integer not null default 0,
				revision_data blob,
				deleted_at text,
				deletion_reason text
			);
			create virtual table if not exists messages_fts using fts5(source_rowid unindexed, text);
			create table if not exists sync_state (key text primary key, value text not null);
		`);
		const upsertHandle = db.prepare(
			"insert or ignore into handles (source_rowid, handle, service, uncanonicalized_id) values (?, ?, ?, ?)",
		);
		const upsertChat = db.prepare(
			"insert or ignore into chats (source_rowid, guid, chat_identifier, service_name, display_name) values (?, ?, ?, ?, ?)",
		);
		const upsertChatMessage = db.prepare(
			"insert or ignore into chat_messages (chat_rowid, message_rowid) values (?, ?)",
		);
		const upsertMessage = db.prepare(`
			insert or replace into messages (
				source_rowid, guid, handle_rowid, date, service, is_from_me, text, date_retracted, deleted_at
			) values (?, ?, ?, ?, ?, ?, ?, ?, ?)
		`);
		const deleteFts = db.prepare("delete from messages_fts where source_rowid = ?");
		const insertFts = db.prepare("insert into messages_fts (source_rowid, text) values (?, ?)");

		for (const row of rows) {
			const service = row.service ?? "iMessage";
			const handleRowid = row.handleRowid ?? (row.isFromMe ? 0 : row.chatRowid);
			if (handleRowid > 0) {
				const handle = row.handle ?? `+1555000000${handleRowid}`;
				upsertHandle.run(handleRowid, handle, service, handle);
			}
			const identifier = row.chatIdentifier ?? row.handle ?? `+1555000000${row.chatRowid}`;
			upsertChat.run(row.chatRowid, `${service};-;${identifier}`, identifier, service, row.chatDisplayName ?? "");
			upsertChatMessage.run(row.chatRowid, row.sourceRowid);
			if (row.extraChatRowid !== undefined) {
				upsertChat.run(
					row.extraChatRowid,
					`${service};-;extra-${row.extraChatRowid}`,
					`extra-${row.extraChatRowid}`,
					service,
					`Extra ${row.extraChatRowid}`,
				);
				upsertChatMessage.run(row.extraChatRowid, row.sourceRowid);
			}
			// 2026-12-04T00:00:00Z in Apple Core Data nanoseconds (~786,499,200s since 2001-01-01)
			const dateValue = row.date ?? 786_499_200_000_000_000n + BigInt(row.sourceRowid) * 1_000_000_000n;
			upsertMessage.run(
				row.sourceRowid,
				row.guid ?? `msg-guid-${row.sourceRowid}`,
				handleRowid,
				dateValue,
				service,
				row.isFromMe ? 1 : 0,
				row.text,
				row.dateRetracted ?? 0,
				row.deletedAt ?? null,
			);
			deleteFts.run(row.sourceRowid);
			if (row.deletedAt == null && (row.dateRetracted ?? 0) === 0 && row.text.trim().length > 0) {
				insertFts.run(row.sourceRowid, row.text);
			}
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
			return { provider: "test", model: "test-imsgcrawl-embedder", dimension: 4 };
		},
		async embed(texts: readonly string[]): Promise<readonly (readonly number[])[]> {
			embeddedTexts.push(...texts);
			return texts.map(vectorFor);
		},
	};
	return { embedder, embeddedTexts };
}

describe("ImsgcrawlClient", () => {
	it("spawns sync and search with bounded private environment, --archive/--db flags, and -- query separator", async () => {
		writeFakeImsgcrawl();
		const archivePath = join(root, "archive.db");
		const sourceDbPath = join(root, "chat.db");
		const client = new ImsgcrawlClient({
			binaryPath,
			databasePath: archivePath,
			sourcePath: sourceDbPath,
			env: {
				IMSGCRAWL_FAKE_OUTPUT: JSON.stringify({
					archive_path: archivePath,
					source_path: sourceDbPath,
					handles: 2,
					chats: 1,
					messages: 4,
				}),
				IMSGCRAWL_TEST_MARKER: "allowed",
				OPENAI_API_KEY: "must-not-leak",
			},
		});

		expect(await client.sync()).toMatchObject({ ok: true, count: 4 });

		const searchClient = new ImsgcrawlClient({
			binaryPath,
			databasePath: archivePath,
			sourcePath: sourceDbPath,
			env: {
				IMSGCRAWL_FAKE_OUTPUT: JSON.stringify({
					schema_version: "crawlkit.control.v1",
					app_id: "imsgcrawl",
					command: "search",
					returned: 1,
					total: 1,
					limit: 5,
					complete: true,
					query: "--budget",
					items: [
						{
							message_id: "10",
							guid: "msg-guid-10",
							chat_id: "1",
							chat_title: "Family",
							chat_kind: "group",
							sender_handle: "+821012345678",
							sender_label: "Alice",
							date: 786_499_200_000_000_000,
							service: "iMessage",
							from_me: false,
							text: "Quarterly budget draft is ready",
							snippet: "Quarterly [budget] draft is ready",
						},
					],
				}),
			},
		});
		const search = await searchClient.search("--budget", { topK: 5 });
		expect(search).toMatchObject({
			ok: true,
			hits: [
				{
					id: "10",
					content: "Quarterly budget draft is ready",
					title: "Family",
					hierarchy: ["chats", "Family"],
					metadata: {
						chatId: "1",
						chatName: "Family",
						senderName: "Alice",
						service: "iMessage",
					},
				},
			],
		});
		if (search.ok) {
			expect(search.hits[0]?.publishedAt).toBe(1764806400000);
		}

		expect(calls()[0]?.args).toEqual(["--json", "--db", sourceDbPath, "--archive", archivePath, "sync"]);
		expect(calls()[1]?.args).toEqual([
			"--json",
			"--archive",
			archivePath,
			"search",
			"--limit",
			"5",
			"--",
			"--budget",
		]);
		expect(calls().every((c) => c.openai === null)).toBe(true);
		expect(calls()[0]?.imsgEnv).toBe("allowed");
	});

	it("returns non-throwing failures for missing binary and malformed JSON", async () => {
		const missing = new ImsgcrawlClient({ binaryPath: join(root, "missing-imsgcrawl") });
		expect(await missing.sync()).toMatchObject({ ok: false, reason: "binary-missing" });

		writeFakeImsgcrawl();
		const malformed = new ImsgcrawlClient({
			binaryPath,
			env: { IMSGCRAWL_FAKE_OUTPUT: "not-json" },
		});
		expect(await malformed.search("budget")).toMatchObject({ ok: false, reason: "invalid-output" });
	});
});

describe("ImsgcrawlSkill + CrawlerSidecar incremental indexing", () => {
	it("incrementally embeds only new rows, handles 64-bit Apple ns dates, filters deleted/retracted, deduplicates multi-chat links, and supports grep + time window", async () => {
		writeFakeImsgcrawl();
		const archivePath = join(root, "archive.db");
		const dec1Ns = BigInt(Date.parse("2026-12-01T00:00:00Z") / 1000 - 978_307_200) * 1_000_000_000n;
		const dec5Ns = BigInt(Date.parse("2026-12-05T00:00:00Z") / 1000 - 978_307_200) * 1_000_000_000n;
		seedImsgcrawlArchive(archivePath, [
			{
				sourceRowid: 10,
				chatRowid: 1,
				chatDisplayName: "Finance",
				handle: "+821011112222",
				date: dec1Ns,
				text: "Quarterly budget approval confirmed",
				extraChatRowid: 99,
			},
			{
				sourceRowid: 11,
				chatRowid: 2,
				chatDisplayName: "Releases",
				isFromMe: true,
				date: dec5Ns,
				text: "Production deploy window starts Friday",
			},
			{
				sourceRowid: 12,
				chatRowid: 1,
				chatDisplayName: "Finance",
				text: "Unsent secret note",
				dateRetracted: 786_585_700,
			},
			{
				sourceRowid: 13,
				chatRowid: 1,
				chatDisplayName: "Finance",
				text: "Tombstoned deleted message",
				deletedAt: "2026-12-05T00:00:00Z",
			},
		]);

		const { embedder, embeddedTexts } = createCountingEmbedder();
		const built = withPlatform("darwin", () =>
			buildDatasourceSkills(
				{
					imessage: {
						type: "imessage",
						instanceId: "personal",
						connector: {
							binaryPath,
							databasePath: archivePath,
							env: { IMSGCRAWL_FAKE_OUTPUT: JSON.stringify({ messages: 2 }) },
						},
					},
				},
				root,
				{ embedder },
			),
		);

		expect(built.unknown).toEqual([]);
		expect(built.skills).toHaveLength(1);
		const skill = built.skills[0] as ImsgcrawlSkill;
		opened.push(skill);

		const firstIndex = await skill.index();
		expect(firstIndex.ok).toBe(true);
		expect(embeddedTexts).toHaveLength(2);
		expect(existsSync(join(root, ".autorag", "datasources", "imessage", "personal", "sidecar.sqlite"))).toBe(true);

		seedImsgcrawlArchive(archivePath, [
			{
				sourceRowid: 14,
				chatRowid: 1,
				chatDisplayName: "Finance",
				handle: "+821033334444",
				date: dec5Ns + 200_000_000_000n,
				text: "Updated hiring headcount plan",
			},
		]);
		const secondIndex = await skill.index();
		expect(secondIndex.ok).toBe(true);
		expect(embeddedTexts).toHaveLength(3);

		// Retracted and deleted rows stay excluded from grep and search
		expect(await skill.grep("Unsent secret")).toEqual([]);
		expect(await skill.grep("Tombstoned deleted")).toEqual([]);

		const hybridMethod = skill.retrievalMethods().find((m) => m.describe().capabilities.includes("semantic"));
		expect(hybridMethod).toBeDefined();
		const results = await hybridMethod!.retrieve("budget", { topK: 5 });
		expect(results.length).toBeGreaterThan(0);
		expect(results[0]?.content).toContain("Quarterly budget approval");
		expect(results[0]?.source).toBe("/imessage/personal/chunks/10");
		expect(results[0]?.source).not.toContain("#");
		expect(results[0]?.metadata?.publishedAt).toBe(Date.parse("2026-12-01T00:00:00Z"));
		expect(results[0]?.metadata?.timestamp).toBe("2026-12-01T00:00:00Z");

		// Time window narrows natively in SQL via Apple Core Data -> Unix epoch conversion
		const recentOnly = await hybridMethod!.retrieve("deploy", {
			topK: 5,
			since: Date.parse("2026-12-04T00:00:00Z"),
		});
		expect(recentOnly.some((r) => r.source === "/imessage/personal/chunks/11")).toBe(true);
		expect(recentOnly.some((r) => r.source === "/imessage/personal/chunks/10")).toBe(false);

		// Scope narrowing
		const narrowed = await hybridMethod!.retrieve("deploy", { topK: 5, scope: "/imessage/personal" });
		expect(narrowed.every((r) => r.source.startsWith("/imessage/personal/"))).toBe(true);
		expect(await hybridMethod!.retrieve("deploy", { topK: 5, scope: "/imessage/other" })).toEqual([]);

		// Exact grep
		const grepHits = await skill.grep("headcount");
		expect(grepHits).toHaveLength(1);
		expect(grepHits[0]?.content).toContain("Updated hiring headcount plan");
	});

	it("enforces channel allowlist and returns diagnostic on missing binary without throwing", async () => {
		const archivePath = join(root, "archive.db");
		seedImsgcrawlArchive(archivePath, [
			{
				sourceRowid: 1,
				chatRowid: 101,
				chatDisplayName: "Allowed Chat",
				handle: "+821011111111",
				text: "alpha secret",
			},
			{
				sourceRowid: 2,
				chatRowid: 202,
				chatDisplayName: "Blocked Chat",
				handle: "+821022222222",
				text: "alpha secret",
			},
		]);

		const built = withPlatform("darwin", () =>
			buildDatasourceSkills(
				{
					imessage: {
						type: "imessage",
						channels: { ids: ["101"] },
						connector: {
							binaryPath: join(root, "nonexistent-imsgcrawl"),
							databasePath: archivePath,
						},
					},
				},
				root,
			),
		);
		const skill = built.skills[0] as ImsgcrawlSkill;
		opened.push(skill);

		const indexResult = await skill.index();
		expect(indexResult.ok).toBe(false);
		expect(indexResult.diagnostics[0]?.code).toBe("datasource-unavailable");

		const grepHits = await skill.grep("alpha secret");
		expect(grepHits).toHaveLength(1);
		expect(grepHits[0]?.source).toBe("/imessage/imessage/chunks/1");
		expect(grepHits[0]?.label).toBe("chats/Allowed Chat | +821011111111");
	});
});
