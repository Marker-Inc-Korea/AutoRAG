import { chmodSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AliasedDatasourceSkill } from "../../../../src/datasource/aliased-skill.ts";
import { discordDescriptor } from "../../../../src/datasource/sidecar/descriptors.ts";
import { CrawlerSidecar } from "../../../../src/datasource/sidecar/index.ts";
import { DiscordAttachmentStore } from "../../../../src/datasource/skills/discrawl/attachments.ts";
import { DiscrawlClient } from "../../../../src/datasource/skills/discrawl/client.ts";
import type { DiscrawlSkill } from "../../../../src/datasource/skills/discrawl/skill.ts";
import { loadDiscordThreadParentsFromFile } from "../../../../src/datasource/skills/discrawl/threads.ts";
import { buildDatasourceSkills } from "../../../../src/datasource/skills/factory.ts";
import { RetrievalEngine } from "../../../../src/retrieval/engine.ts";
import { unwrapAttachments } from "../../../helpers/attachments.ts";

let root: string;
let archive: string;
let sidecarDb: string;
const opened: { close(): void }[] = [];

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-discord-threads-"));
	archive = join(root, "discrawl.db");
	sidecarDb = join(root, "sidecar.sqlite");
});

afterEach(() => {
	vi.restoreAllMocks();
	for (const resource of opened.splice(0)) resource.close();
	rmSync(root, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

function seedThreadArchive(path = archive): void {
	const db = new DatabaseSync(path);
	try {
		db.exec(`
			pragma journal_mode = wal;
			create table guilds (id text primary key, name text not null);
			create table channels (
				id text primary key,
				guild_id text not null,
				parent_id text,
				kind text not null,
				name text not null,
				thread_parent_id text
			);
			create table messages (
				id text primary key,
				guild_id text not null,
				channel_id text not null,
				author_id text,
				message_type integer not null,
				created_at text not null,
				edited_at text,
				deleted_at text,
				content text not null,
				normalized_content text not null,
				raw_json text not null,
				updated_at text not null
			);
			create virtual table message_fts using fts5(
				message_id unindexed, guild_id unindexed, channel_id unindexed, author_id unindexed,
				author_name, channel_name, content
			);
			insert into guilds values ('G1', 'NomaDamas'), ('G2', 'Other');
			insert into channels values
				('P1', 'G1', null, 'text', 'conference', null),
				('P2', 'G1', null, 'text', 'random', null),
				('P3', 'G2', null, 'text', 'conference', null),
				('T_EXPLICIT', 'G1', 'P1', 'thread_public', 'explicit-thread', 'P1'),
				('T_HINT_UNKNOWN', 'G1', 'P1', 'unknown', 'hint-unknown-thread', 'P1'),
				('T_STARTER', 'G1', '', 'thread_public', 'starter-thread', ''),
				('T_TYPE18', 'G1', '', 'thread_public', 'type18-thread', ''),
				('T_DISALLOWED', 'G1', 'P2', 'thread_public', 'random-thread', 'P2'),
				('T_OTHER_GUILD', 'G2', 'P3', 'thread_public', 'other-guild-thread', 'P3');
		`);
		const insertMessage = db.prepare(`insert into messages
			(id, guild_id, channel_id, author_id, message_type, created_at, deleted_at, content, normalized_content, raw_json, updated_at)
			values (?, ?, ?, 'U1', ?, ?, null, ?, ?, ?, ?)`);
		const insertFts = db.prepare("insert into message_fts values (?, ?, ?, 'U1', 'Alice', ?, ?)");
		const add = (
			id: string,
			guild: string,
			channel: string,
			channelName: string,
			type: number,
			content: string,
			raw: Record<string, unknown> = {},
		): void => {
			const ts = "2026-12-11T09:23:00.000Z";
			const payload = JSON.stringify({ author: { global_name: "Alice" }, ...raw });
			insertMessage.run(id, guild, channel, type, ts, content, content, payload, ts);
			insertFts.run(id, guild, channel, channelName, content);
		};
		add("M_PARENT", "G1", "P1", "conference", 0, "deck outline parent post");
		add("T_STARTER", "G1", "P1", "conference", 0, "starter message for slide deck");
		add("M_TYPE18_NOTICE", "G1", "P1", "conference", 18, "type18-thread", {
			message_reference: { channel_id: "T_TYPE18", guild_id: "G1", type: 0 },
		});
		add("M_IN_EXPLICIT", "G1", "T_EXPLICIT", "explicit-thread", 0, "keycap handout at 16:40 in explicit thread");
		add(
			"M_IN_HINT_UNKNOWN",
			"G1",
			"T_HINT_UNKNOWN",
			"hint-unknown-thread",
			0,
			"keycap handout at 16:40 in unknown-kind hint thread",
		);
		add("M_IN_STARTER", "G1", "T_STARTER", "starter-thread", 0, "keycap handout at 16:40 in starter thread");
		add("M_IN_TYPE18", "G1", "T_TYPE18", "type18-thread", 0, "keycap handout at 16:40 in type18 thread");
		add("M_IN_DISALLOWED", "G1", "T_DISALLOWED", "random-thread", 0, "keycap handout in disallowed parent");
		add("M_IN_OTHER_GUILD", "G2", "T_OTHER_GUILD", "other-guild-thread", 0, "keycap handout in other guild");
	} finally {
		db.close();
	}
}

describe("Discord thread inheritance under channel allowlists", () => {
	it.each([{ channelIds: ["P1"] }, { channelNames: ["conference"] }])(
		"includes child thread replies in sidecar BM25 and grep for %j while excluding disallowed parents and other guilds",
		(allowlist) => {
			seedThreadArchive();
			const sidecar = new CrawlerSidecar({
				descriptor: discordDescriptor,
				crawlerDbPath: archive,
				sidecarDbPath: sidecarDb,
				workspaceId: "G1",
				...allowlist,
			});
			opened.push(sidecar);

			const lexical = sidecar.searchLexical("keycap", 10);
			expect(lexical.map((hit) => hit.key).sort()).toEqual([
				"M_IN_EXPLICIT",
				"M_IN_HINT_UNKNOWN",
				"M_IN_STARTER",
				"M_IN_TYPE18",
			]);
			for (const hit of lexical) {
				expect(hit.metadata.parentChannelId).toBe("P1");
				expect(hit.metadata.parentChannelName).toBe("conference");
			}

			const grepped = sidecar.grepExact("keycap", { literal: true, limit: 10 });
			expect(grepped.map((hit) => hit.key).sort()).toEqual([
				"M_IN_EXPLICIT",
				"M_IN_HINT_UNKNOWN",
				"M_IN_STARTER",
				"M_IN_TYPE18",
			]);
		},
	);

	it("picks up newly imported threads in WAL without reopening the sidecar", () => {
		seedThreadArchive();
		const sidecar = new CrawlerSidecar({
			descriptor: discordDescriptor,
			crawlerDbPath: archive,
			sidecarDbPath: sidecarDb,
			workspaceId: "G1",
			channelIds: ["P1"],
		});
		opened.push(sidecar);

		expect(sidecar.searchLexical("latearrival", 10)).toEqual([]);

		const writer = new DatabaseSync(archive);
		try {
			writer.exec(`
				insert into channels values ('T_LATE', 'G1', 'P1', 'thread_public', 'late-thread', 'P1');
				insert into messages (id, guild_id, channel_id, author_id, message_type, created_at, deleted_at, content, normalized_content, raw_json, updated_at)
				values ('M_LATE', 'G1', 'T_LATE', 'U1', 0, '2026-12-12T10:00:00Z', null, 'latearrival thread feedback', 'latearrival thread feedback', '{"author":{"global_name":"Bob"}}', '2026-12-12T10:00:00Z');
				insert into message_fts values ('M_LATE', 'G1', 'T_LATE', 'U1', 'Bob', 'late-thread', 'latearrival thread feedback');
			`);
		} finally {
			writer.close();
		}

		const hits = sidecar.searchLexical("latearrival", 10);
		expect(hits.map((hit) => hit.key)).toEqual(["M_LATE"]);
		expect(hits[0]?.metadata.parentChannelId).toBe("P1");
	});

	it("keeps thread hits from BM25, native FTS, semantic search, and grep through an aliased channel-filtered Discord skill", async () => {
		seedThreadArchive();
		vi.spyOn(DiscrawlClient.prototype, "search").mockImplementation(async (mode) => ({
			ok: true,
			code: 0,
			stdout: "",
			stderr: "",
			hits:
				mode === "semantic"
					? [
							{
								messageId: "M_SEMANTIC_ONLY",
								content: "promo qr code reply in starter thread",
								score: 0.95,
								guildId: "G1",
								channelId: "T_STARTER",
								channelName: "starter-thread",
							},
							{
								messageId: "M_SEMANTIC_DISALLOWED",
								content: "promo qr code in disallowed thread",
								score: 0.99,
								guildId: "G1",
								channelId: "T_DISALLOWED",
								channelName: "random-thread",
							},
						]
					: [
							{
								messageId: "M_IN_TYPE18",
								content: "keycap handout at 16:40 in type18 thread",
								score: 10,
								guildId: "G1",
								channelId: "T_TYPE18",
								channelName: "type18-thread",
							},
						],
			data: { hits: [] },
		}));

		const { skills } = buildDatasourceSkills(
			{
				nomadamas: {
					type: "discord",
					instanceId: "nomadamas",
					connector: { guildId: "G1", databasePath: archive },
					channels: { ids: ["P1"] },
				},
			},
			root,
		);
		const aliased = unwrapAttachments(skills[0]);
		if (!(aliased instanceof AliasedDatasourceSkill)) throw new Error("Expected AliasedDatasourceSkill");
		opened.push((aliased as unknown as { skill: DiscrawlSkill }).skill);

		const engine = new RetrievalEngine();
		engine.registerMany(aliased.retrievalMethods());
		const retrieved = await engine.retrieveSelected("keycap", { datasourceIds: ["nomadamas"] }, { topK: 10 });
		const messageIds = retrieved.results.map((hit) => hit.metadata.messageId);
		expect(messageIds).toContain("M_IN_EXPLICIT");
		expect(messageIds).toContain("M_IN_HINT_UNKNOWN");
		expect(messageIds).toContain("M_IN_STARTER");
		expect(messageIds).toContain("M_IN_TYPE18");
		expect(messageIds).toContain("M_SEMANTIC_ONLY");
		expect(messageIds).not.toContain("M_IN_DISALLOWED");
		expect(messageIds).not.toContain("M_SEMANTIC_DISALLOWED");
		expect(messageIds).not.toContain("M_IN_OTHER_GUILD");

		const grepped = await aliased.grep?.("keycap", { literal: true, limit: 10 });
		expect(grepped?.map((hit) => hit.metadata?.messageId).sort()).toEqual([
			"M_IN_EXPLICIT",
			"M_IN_HINT_UNKNOWN",
			"M_IN_STARTER",
			"M_IN_TYPE18",
		]);
	});

	it("includes attachments posted in child threads of allowed parent channels", async () => {
		seedThreadArchive();
		const statePath = join(root, "fake-state.json");
		const binaryPath = join(root, "fake-discrawl");
		const attachmentsRoot = join(root, "attachments");
		const expiresAt = Math.floor((Date.now() + 12 * 3_600_000) / 1000).toString(16);
		writeFileSync(
			statePath,
			JSON.stringify({
				dbPath: archive,
				rows: [
					{
						attachment_id: "att-thread-allowed",
						message_id: "M_IN_STARTER",
						guild_id: "G1",
						guild_name: "NomaDamas",
						channel_id: "T_STARTER",
						channel_name: "starter-thread",
						filename: "slides.pdf",
						size: 4,
						url: `https://cdn.discordapp.com/attachments/1/att-thread-allowed/slides.pdf?ex=${expiresAt}&is=1&hm=a`,
						created_at: "2026-12-11T09:23:00.000Z",
					},
					{
						attachment_id: "att-thread-disallowed",
						message_id: "M_IN_DISALLOWED",
						guild_id: "G1",
						guild_name: "NomaDamas",
						channel_id: "T_DISALLOWED",
						channel_name: "random-thread",
						filename: "secret.pdf",
						size: 4,
						url: `https://cdn.discordapp.com/attachments/1/att-thread-disallowed/secret.pdf?ex=${expiresAt}&is=1&hm=b`,
						created_at: "2026-12-11T09:23:00.000Z",
					},
				],
			}),
		);
		writeFileSync(
			binaryPath,
			`#!/usr/bin/env node
const fs = require("node:fs");
const state = JSON.parse(fs.readFileSync(process.env.DISCRAWL_FAKE_STATE, "utf8"));
const args = process.argv.slice(2);
const rest = args.filter((arg, index) => !(arg === "--config" || args[index - 1] === "--config") && arg !== "--json");
if (rest[0] === "status") {
	process.stdout.write(JSON.stringify({ database_path: state.dbPath, counts: [{ id: "messages", value: 1 }] }));
} else if (rest[0] === "attachments") {
	process.stdout.write(JSON.stringify(state.rows));
} else {
	process.exit(2);
}
`,
		);
		chmodSync(binaryPath, 0o755);

		const client = new DiscrawlClient({ binaryPath, env: { DISCRAWL_FAKE_STATE: statePath } });
		const store = new DiscordAttachmentStore({
			client,
			root: attachmentsRoot,
			guildId: "G1",
			channelIds: ["P1"],
		});
		const result = await store.sync({ download: false });
		expect(result.ok).toBe(true);
		if (!result.ok) return;
		expect(result.records.map((record) => record.attachmentId)).toEqual(["att-thread-allowed"]);
		const saved = JSON.parse(readFileSync(result.statusPath, "utf8")) as { attachments: { attachmentId: string }[] };
		expect(saved.attachments.map((record) => record.attachmentId)).toEqual(["att-thread-allowed"]);
	});

	it("loads thread parents from an on-disk archive via read-only sqlite and returns empty for missing files", () => {
		seedThreadArchive();
		const parents = loadDiscordThreadParentsFromFile(archive);
		expect(parents.get("T_EXPLICIT")).toEqual({ parentId: "P1", parentName: "conference" });
		expect(parents.get("T_STARTER")).toEqual({ parentId: "P1", parentName: "conference" });
		expect(parents.get("T_TYPE18")).toEqual({ parentId: "P1", parentName: "conference" });
		expect(loadDiscordThreadParentsFromFile(join(root, "missing.db")).size).toBe(0);
	});
});
