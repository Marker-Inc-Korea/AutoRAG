import { existsSync, mkdirSync, mkdtempSync, rmSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { EvidenceBoardTracker } from "../../src/agent/evidence-board.ts";
import { AliasedDatasourceSkill } from "../../src/datasource/aliased-skill.ts";
import { AttachmentRootsSkill } from "../../src/datasource/attachments.ts";
import { CrawlerDatasourceSkill } from "../../src/datasource/crawler-skill.ts";
import { DescribedDatasourceSkill } from "../../src/datasource/described-skill.ts";
import { openReadOnlySqlite } from "../../src/datasource/preview.ts";
import { CRAWLER_DESCRIPTORS, type CrawlerDescriptor } from "../../src/datasource/sidecar/descriptors.ts";
import { DiscrawlSkill } from "../../src/datasource/skills/discrawl/skill.ts";
import { ImsgcrawlSkill } from "../../src/datasource/skills/imsgcrawl/index.ts";
import { LazykatokSkill } from "../../src/datasource/skills/lazykatok/skill.ts";
import { MailcrawlSkill } from "../../src/datasource/skills/mailcrawl/skill.ts";
import { ObsidianSkill } from "../../src/datasource/skills/obsidian/skill.ts";
import { SlackSkill } from "../../src/datasource/skills/slack/index.ts";
import { WombatSkill } from "../../src/datasource/skills/wombat/skill.ts";
import { createSessionMemoryService } from "../../src/memory/session-memory.ts";

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
	const dir = mkdtempSync(join(tmpdir(), prefix));
	tempDirs.push(dir);
	return dir;
}

afterEach(() => {
	while (tempDirs.length > 0) {
		const dir = tempDirs.pop();
		if (dir !== undefined) rmSync(dir, { recursive: true, force: true });
	}
});

describe("datasource preview contract", () => {
	it("previews a brand-new custom CrawlerDescriptor without any platform hardcoding", async () => {
		const dir = makeTempDir("autorag-preview-mattermost-");
		const dbPath = join(dir, "mattermost.db");
		const db = new DatabaseSync(dbPath);
		db.exec(`
			CREATE TABLE posts (
				id TEXT PRIMARY KEY,
				channel_id TEXT,
				channel_name TEXT,
				team_name TEXT,
				author TEXT,
				is_me INTEGER,
				created_at INTEGER,
				body TEXT
			);
			INSERT INTO posts VALUES
				('p1', 'ch1', 'releases', 'Acme', 'Alice', 0, 1700000100, 'Build is green'),
				('p2', 'ch1', 'releases', 'Acme', 'Jeffrey', 1, 1700000200, 'Shipping v2 now'),
				('p3', 'ch1', 'releases', 'Acme', 'Bob', 0, 1700000300, 'Confirmed live');
		`);
		db.close();

		const mattermostDescriptor: CrawlerDescriptor = {
			id: "mattermost",
			fromClause: "posts p",
			keyExpression: "p.id",
			textExpression: "p.body",
			channelIdExpression: "p.channel_id",
			channelNameExpression: "p.channel_name",
			liveWhere: "1 = 1",
			epochSecondsExpression: "p.created_at",
			metadata: [
				{ key: "senderName", sql: "p.author" },
				{ key: "timestamp", sql: "p.created_at" },
			],
			fts: {
				table: "posts_fts",
				joinOn: "posts_fts.rowid = p.rowid",
			},
			chunkId: (key) => key,
			hierarchy: () => ["releases"],
			preview: {
				subtitleExpression: "p.team_name",
				fromMeExpression: () => "p.is_me",
			},
		};

		const skill = new CrawlerDatasourceSkill(
			{
				datasourceId: "mattermost",
				skillType: "mattermost-archive",
				description: "Mattermost archive",
				defaultTags: ["mattermost", "chat"],
				contentType: "chat",
				manifestDescription: "Search Mattermost",
				backendName: "mmcrawl",
				nativeCliSearchExample: "mmcrawl search",
			},
			{
				client: {
					sync: async () => ({ ok: true, count: 0, stdout: "", stderr: "", code: 0 }),
					search: async () => ({ ok: true, hits: [], data: { hits: [] }, stdout: "", stderr: "", code: 0 }),
				},
				archiveDbPath: dbPath,
				archiveDescriptor: mattermostDescriptor,
			},
		);

		const agent = new AutoRAGAgent({
			memoryPath: join(dir, "memory.json"),
			searchPaths: [dir],
			datasourceSkills: [skill],
			pastChatsMemory: false,
		});

		expect(agent.listDatasources().find((entry) => entry.datasourceId === "mattermost")?.contentType).toBe("chat");

		const preview = await agent.previewDatasource("/mattermost/default/chunks/p2");
		expect(preview).not.toBeNull();
		expect(preview?.kind).toBe("chat");
		if (preview?.kind === "chat") {
			expect(preview.platform).toBe("mattermost");
			expect(preview.platformLabel).toBe("Mattermost");
			expect(preview.title).toBe("releases");
			expect(preview.subtitle).toBe("Acme");
			expect(preview.messages).toHaveLength(3);
			expect(preview.messages[1]?.role).toBe("self");
			expect(preview.messages[1]?.highlighted).toBe(true);
			expect(preview.messages[1]?.text).toBe("Shipping v2 now");
		}
	});

	it("previews Slack with mrkdwn cleanup, integer timestamps, and system messages", async () => {
		const dir = makeTempDir("autorag-preview-slack-");
		const dbPath = join(dir, "slacrawl.db");
		const db = new DatabaseSync(dbPath);
		db.exec(`
			CREATE TABLE channels (workspace_id TEXT, id TEXT, name TEXT);
			CREATE TABLE users (workspace_id TEXT, id TEXT, real_name TEXT, name TEXT);
			CREATE TABLE messages (
				workspace_id TEXT,
				channel_id TEXT,
				ts TEXT,
				user_id TEXT,
				subtype TEXT,
				text TEXT,
				normalized_text TEXT,
				deleted_ts TEXT
			);
			INSERT INTO channels VALUES ('T1', 'C1', 'general');
			INSERT INTO users VALUES ('T1', 'U1', 'Jeffrey Kim', 'jeffrey');
			INSERT INTO users VALUES ('T1', 'U2', 'Bobb Kim', 'bobb');
			INSERT INTO messages VALUES
				('T1', 'C1', '1700000100', 'U1', 'channel_join', 'joined', 'joined', NULL),
				('T1', 'C1', '1700000200.000500', 'U2', '', 'Ping <@U1> in <#C1|general> see <https://dazziapp.com|Dazzi>', '[thread-reply] dup', NULL);
		`);
		db.close();

		const skill = new SlackSkill({
			client: {
				sync: async () => ({ ok: true, count: 0, stdout: "", stderr: "", code: 0 }),
				search: async () => ({ ok: true, hits: [], data: { hits: [] }, stdout: "", stderr: "", code: 0 }),
			},
			archiveDbPath: dbPath,
			archiveDescriptor: CRAWLER_DESCRIPTORS.slack,
		});

		const preview = await skill.preview("/slack/default/chunks/C1-1700000200-000500");
		expect(preview?.kind).toBe("chat");
		if (preview?.kind === "chat") {
			expect(preview.platform).toBe("slack");
			expect(preview.title).toBe("#general");
			expect(preview.messages).toHaveLength(2);
			expect(preview.messages[0]?.role).toBe("system");
			expect(preview.messages[1]?.text).toBe("Ping @Jeffrey Kim in #general see Dazzi");
			expect(preview.messages[1]?.highlighted).toBe(true);
		}

		const integerPreview = await skill.preview("/slack/default/chunks/C1-1700000100");
		expect(integerPreview?.kind).toBe("chat");
		if (integerPreview?.kind === "chat") {
			expect(integerPreview.messages[0]?.highlighted).toBe(true);
		}
	});

	it("previews Discord through AttachmentRoots, Described, and Aliased wrappers", async () => {
		const dir = makeTempDir("autorag-preview-discord-");
		const dbPath = join(dir, "discrawl.db");
		const db = new DatabaseSync(dbPath);
		db.exec(`
			CREATE TABLE guilds (id TEXT PRIMARY KEY, name TEXT);
			CREATE TABLE channels (id TEXT PRIMARY KEY, guild_id TEXT, name TEXT);
			CREATE TABLE messages (
				id TEXT PRIMARY KEY,
				guild_id TEXT,
				channel_id TEXT,
				author_id TEXT,
				created_at TEXT,
				deleted_at TEXT,
				content TEXT,
				normalized_content TEXT,
				raw_json TEXT
			);
			INSERT INTO guilds VALUES ('G1', 'Discord Desktop Guild 123456');
			INSERT INTO channels VALUES ('CH1', 'G1', 'dev-chat');
			INSERT INTO messages VALUES
				('101', 'G1', 'CH1', 'A1', '2026-06-01T10:00:00Z', NULL, 'First message', 'First message', '{"author":{"global_name":"Bobb","username":"bobb"}}'),
				('102', 'G1', 'CH1', 'A1', '2026-06-01T10:05:00Z', NULL, 'Target message', 'Target message', '{"author":{"global_name":"Bobb","username":"bobb"}}');
		`);
		db.close();

		const base = new DiscrawlSkill({
			instanceId: "nomadamas",
			archiveDbPath: dbPath,
			client: {
				doctor: async () => ({
					ok: true,
					data: { ready: true, configOk: true, databaseOk: true, ftsOk: true, embeddingsOk: false },
					stdout: "",
					stderr: "",
					code: 0,
				}),
				sync: async () => ({ ok: true, data: { messages: 0 }, stdout: "", stderr: "", code: 0 }),
				embed: async () => ({
					ok: true,
					data: { processed: 0, succeeded: 0, failed: 0, remainingBacklog: 0 },
					stdout: "",
					stderr: "",
					code: 0,
				}),
				search: async () => ({ ok: true, hits: [], data: { hits: [] }, stdout: "", stderr: "", code: 0 }),
			},
		});
		const wrapped = new AttachmentRootsSkill(
			new DescribedDatasourceSkill(
				new AliasedDatasourceSkill(base, { alias: "nomadamas" }),
				"NomaDamas team Discord",
			),
			[],
		);

		const agent = new AutoRAGAgent({
			memoryPath: join(dir, "memory.json"),
			searchPaths: [dir],
			datasourceSkills: [wrapped],
			pastChatsMemory: false,
		});

		const preview = await agent.previewDatasource("/nomadamas/nomadamas/chunks/102");
		expect(preview?.kind).toBe("chat");
		if (preview?.kind === "chat") {
			expect(preview.platform).toBe("discord");
			expect(preview.title).toBe("#dev-chat");
			expect(preview.subtitle).toBeUndefined();
			expect(preview.messages).toHaveLength(2);
			expect(preview.messages[1]?.highlighted).toBe(true);
			expect(preview.messages[1]?.sender).toBe("Bobb");
		}
	});

	it("previews KakaoTalk with dynamic direct-chat owner sender detection", async () => {
		const dir = makeTempDir("autorag-preview-kakao-");
		const dbPath = join(dir, "archive.sqlite3");
		const db = new DatabaseSync(dbPath);
		db.exec(`
			CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, chat_id TEXT, chat_name TEXT, started_at TEXT, ended_at TEXT);
			CREATE TABLE messages (
				message_id TEXT PRIMARY KEY,
				chat_id TEXT,
				chat_type TEXT,
				sender_id TEXT,
				sender_nickname TEXT,
				timestamp TEXT,
				text TEXT
			);
			INSERT INTO chunks VALUES ('chk-1', 'g1', 'Team Room', '2026-06-01T10:02:00Z', '2026-06-01T10:02:00Z');
			INSERT INTO messages VALUES
				('m1', 'd1', 'direct', 'owner-1', 'Jeffrey', '2026-06-01T09:00:01Z', 'hi alice'),
				('m2', 'd1', 'direct', 'alice-1', 'Alice', '2026-06-01T09:00:02Z', 'hey'),
				('m3', 'd2', 'direct', 'owner-1', 'Jeffrey', '2026-06-01T09:00:03Z', 'hi bob'),
				('m4', 'd2', 'direct', 'bob-1', 'Bob', '2026-06-01T09:00:04Z', 'yo'),
				('m5', 'g1', 'group', 'alice-1', 'Alice', '2026-06-01T10:01:00Z', 'Before msg'),
				('m6', 'g1', 'group', 'owner-1', 'Jeffrey', '2026-06-01T10:02:00Z', 'My highlighted reply'),
				('m7', 'g1', 'group', 'bob-1', 'Bob', '2026-06-01T10:03:00Z', 'After msg');
		`);
		db.close();

		const skill = new LazykatokSkill({
			archiveDbPath: dbPath,
			client: {
				doctor: async () => ({ ok: true, data: { ready: true }, stdout: "", stderr: "", code: 0 }),
				sync: async () => ({ ok: true, data: { synced: true }, stdout: "", stderr: "", code: 0 }),
				index: async () => ({ ok: true, data: { chunkCount: 0 }, stdout: "", stderr: "", code: 0 }),
				search: async () => ({ ok: true, hits: [], data: { hits: [] }, stdout: "", stderr: "", code: 0 }),
			},
		});

		const preview = await skill.preview("/kakao/default/chunks/chk-1");
		expect(preview?.kind).toBe("chat");
		if (preview?.kind === "chat") {
			expect(preview.platform).toBe("kakao");
			expect(preview.title).toBe("Team Room");
			expect(preview.messages).toHaveLength(3);
			expect(preview.messages[0]?.role).toBe("other");
			expect(preview.messages[1]?.role).toBe("self");
			expect(preview.messages[1]?.highlighted).toBe(true);
			expect(preview.messages[2]?.role).toBe("other");
		}
	});

	it("previews iMessage with Apple Core Data nanosecond timestamps", async () => {
		const dir = makeTempDir("autorag-preview-imessage-");
		const dbPath = join(dir, "archive.db");
		const db = new DatabaseSync(dbPath);
		db.exec(`
			CREATE TABLE chats (
				source_rowid INTEGER PRIMARY KEY,
				guid TEXT,
				display_name TEXT,
				room_name TEXT,
				chat_identifier TEXT,
				deleted_at TEXT
			);
			CREATE TABLE handles (
				source_rowid INTEGER PRIMARY KEY,
				handle TEXT,
				deleted_at TEXT
			);
			CREATE TABLE chat_messages (
				message_rowid INTEGER,
				chat_rowid INTEGER,
				deleted_at TEXT
			);
			CREATE TABLE messages (
				source_rowid INTEGER PRIMARY KEY,
				handle_rowid INTEGER,
				is_from_me INTEGER,
				date INTEGER,
				date_retracted INTEGER,
				deleted_at TEXT,
				service TEXT,
				text TEXT
			);
			INSERT INTO chats VALUES (1, 'iMessage;-;+821012345678', 'Mom', '', '+821012345678', NULL);
			INSERT INTO handles VALUES (1, '+821012345678', NULL);
			INSERT INTO chat_messages VALUES (10, 1, NULL), (11, 1, NULL);
			INSERT INTO messages VALUES
				(10, 1, 0, 780000000000000000, 0, NULL, 'iMessage', 'Did you eat?'),
				(11, 1, 1, 780000060000000000, 0, NULL, 'iMessage', 'Yes just finished!');
		`);
		db.close();

		const skill = new ImsgcrawlSkill({
			client: {
				sync: async () => ({ ok: true, count: 0, stdout: "", stderr: "", code: 0 }),
				search: async () => ({ ok: true, hits: [], data: { hits: [] }, stdout: "", stderr: "", code: 0 }),
			},
			archiveDbPath: dbPath,
			archiveDescriptor: CRAWLER_DESCRIPTORS.imessage,
		});

		const preview = await skill.preview("/imessage/default/chunks/11");
		expect(preview?.kind).toBe("chat");
		if (preview?.kind === "chat") {
			expect(preview.platform).toBe("imessage");
			expect(preview.title).toBe("Mom");
			expect(preview.messages).toHaveLength(2);
			expect(preview.messages[0]?.role).toBe("other");
			expect(preview.messages[1]?.role).toBe("self");
			expect(preview.messages[1]?.highlighted).toBe(true);
			expect(preview.messages[1]?.timestamp).toMatch(/^2025-/u);
		}
	});

	it("previews Wombat AI sessions and Past Chats session memory", async () => {
		const dir = makeTempDir("autorag-preview-wombat-");
		const wombatDir = join(dir, "wombat");
		const pastDir = join(dir, "past");
		mkdirSync(wombatDir, { recursive: true });
		mkdirSync(pastDir, { recursive: true });

		for (const targetDir of [wombatDir, pastDir]) {
			const db = new DatabaseSync(join(targetDir, "catalog.sqlite3"));
			db.exec(`
				CREATE TABLE sessions (catalog_key TEXT PRIMARY KEY, agent TEXT, title TEXT, cwd TEXT);
				CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, catalog_key TEXT, start_turn INTEGER, end_turn INTEGER);
				CREATE TABLE turns (catalog_key TEXT, turn_index INTEGER, role TEXT, timestamp TEXT, text TEXT);
				INSERT INTO sessions VALUES ('codex:s1', 'codex', 'Refactor Quick Look', '/Users/jeffrey/autorag-5');
				INSERT INTO chunks VALUES ('wchk-1', 'codex:s1', 2, 2);
				INSERT INTO turns VALUES
					('codex:s1', 1, 'user', '2026-12-26T09:00:00Z', 'Can we remove hardcoding?'),
					('codex:s1', 2, 'assistant', '2026-12-26T09:01:00Z', 'Yes, via DatasourceSkill.preview.');
			`);
			db.close();
		}

		const wombatSkill = new WombatSkill({ dataDir: wombatDir });
		const pastMemory = createSessionMemoryService({ sessionDir: join(dir, "sessions"), dataDir: pastDir });
		const agent = new AutoRAGAgent({
			memoryPath: join(dir, "memory.json"),
			searchPaths: [dir],
			datasourceSkills: [wombatSkill],
			pastChatsMemory: pastMemory,
		});

		const wombatPreview = await agent.previewDatasource("/wombat/default/chunks/wchk-1");
		expect(wombatPreview?.kind).toBe("chat");
		if (wombatPreview?.kind === "chat") {
			expect(wombatPreview.platform).toBe("wombat");
			expect(wombatPreview.platformLabel).toBe("AI Session");
			expect(wombatPreview.title).toBe("Refactor Quick Look");
			expect(wombatPreview.messages[1]?.highlighted).toBe(true);
		}

		const grepPreview = await agent.previewDatasource("/wombat/default/chunks/grep:codex:s1:L12");
		expect(grepPreview?.kind).toBe("chat");
		if (grepPreview?.kind === "chat") {
			expect(grepPreview.messages).toHaveLength(2);
		}

		const pastPreview = await agent.previewDatasource("/past_chats/chunks/wchk-1");
		expect(pastPreview?.kind).toBe("chat");
		if (pastPreview?.kind === "chat") {
			expect(pastPreview.platform).toBe("past_chats");
			expect(pastPreview.platformLabel).toBe("Past Chat");
			expect(pastPreview.messages[1]?.highlighted).toBe(true);
		}
	});

	it("previews aliased Mailcrawl emails with attachments and handles idle WAL DBs without -shm", async () => {
		const dir = makeTempDir("autorag-preview-mail-");
		const dbPath = join(dir, "archive.sqlite");
		const db = new DatabaseSync(dbPath);
		db.exec("PRAGMA journal_mode = WAL;");
		db.exec(`
			CREATE TABLE messages (
				message_id TEXT PRIMARY KEY,
				subject TEXT,
				from_address TEXT,
				to_addresses TEXT,
				cc_addresses TEXT,
				date TEXT,
				latest_text TEXT,
				quoted_text TEXT
			);
			CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, message_id TEXT);
			CREATE TABLE attachments (message_id TEXT, name TEXT, mime_type TEXT, size INTEGER);
			INSERT INTO messages VALUES (
				'msg-100',
				'Q4 Investor Update',
				'ceo@markr.ai',
				'["team@markr.ai"]',
				'[]',
				'2026-12-20T08:00:00Z',
				'Revenue grew 3x.',
				'Previous quarter note.'
			);
			INSERT INTO chunks VALUES ('mchk-100', 'msg-100');
			INSERT INTO attachments VALUES ('msg-100', 'deck.pdf', 'application/pdf', 4096);
		`);
		db.close();
		if (existsSync(`${dbPath}-shm`)) unlinkSync(`${dbPath}-shm`);

		const ro = openReadOnlySqlite(dbPath);
		expect(ro).not.toBeNull();
		ro?.close();

		const skill = new AliasedDatasourceSkill(new MailcrawlSkill({ dataDir: dir, instanceId: "markr" }), {
			alias: "markr_mail",
		});
		const agent = new AutoRAGAgent({
			memoryPath: join(dir, "memory.json"),
			searchPaths: [dir],
			datasourceSkills: [skill],
			pastChatsMemory: false,
		});

		const preview = await agent.previewDatasource("/markr_mail/markr/chunks/mchk-100");
		expect(preview?.kind).toBe("mail");
		if (preview?.kind === "mail") {
			expect(preview.subject).toBe("Q4 Investor Update");
			expect(preview.from).toEqual(["ceo@markr.ai"]);
			expect(preview.to).toEqual(["team@markr.ai"]);
			expect(preview.text).toContain("Revenue grew 3x.");
			expect(preview.text).toContain("Previous quarter note.");
			expect(preview.attachments).toEqual([{ name: "deck.pdf", type: "application/pdf", size: 4096 }]);
		}
	});

	it("previews Obsidian notes as local file paths and blocks traversal", async () => {
		const dir = makeTempDir("autorag-preview-obsidian-");
		const vaultDir = join(dir, "vault");
		mkdirSync(join(vaultDir, "Daily"), { recursive: true });
		const notePath = join(vaultDir, "Daily", "2026-12-26.md");
		writeFileSync(notePath, "# Daily Note\nHello", "utf8");

		const skill = new ObsidianSkill({ vaultPath: vaultDir, instanceId: "default" });
		const preview = await skill.preview("/obsidian/default/Daily/2026-12-26.md");
		expect(preview).toEqual({ kind: "file", path: notePath });

		const escaped = await skill.preview("/obsidian/default/../../etc/passwd");
		expect(escaped).toBeNull();
	});

	it("propagates datasource contentType onto EvidenceBoardCandidate for arbitrary datasources", () => {
		const boards: ReturnType<EvidenceBoardTracker["snapshot"]>[] = [];
		const tracker = new EvidenceBoardTracker({
			datasourceContentTypes: new Map([["mattermost", "chat"]]),
			onBoard: (board) => boards.push(board),
			onFocus: () => {},
		});

		tracker.addRetrievalResults("mattermost-fts", [
			{
				id: "mattermost:default:p2",
				content: "Shipping v2 now",
				source: "/mattermost/default/chunks/p2",
				score: 0.9,
				metadata: {
					datasourceId: "mattermost",
					instanceId: "default",
					channelId: "ch1",
					channelName: "releases",
				},
			},
		]);

		const latest = boards.at(-1);
		expect(latest?.candidates[0]?.sourceKind).toBe("datasource");
		expect(latest?.candidates[0]?.contentType).toBe("chat");
	});
});
