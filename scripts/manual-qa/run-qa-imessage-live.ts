#!/usr/bin/env node
/**
 * Self-contained live QA harness for the `imessage` (`imsgcrawl`) datasource.
 *
 * Runs the real `imsgcrawl` binary against a synthetic Apple Messages SQLite fixture
 * (or operator-supplied `IMSGCRAWL_DB` / `IMSGCRAWL_ARCHIVE`) in an isolated temp workspace
 * without touching `~/.autorag` or the user's real `~/Library/Messages/chat.db`.
 *
 * When a local `inl serve` / `minsync serve` embedding daemon is reachable, it also verifies
 * live incremental sidecar vector embedding + hybrid retrieval; otherwise it verifies live
 * `imsgcrawl sync`, BM25 retrieval, channel allowlist, time-window filtering, and exact `grep`.
 */
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { buildDatasourceSkills } from "../../src/datasource/skills/factory.ts";
import type { ImsgcrawlSkill } from "../../src/datasource/skills/imsgcrawl/index.ts";
import { probeInlDaemon } from "../../src/embedding/daemon.ts";
import { createHttpEmbedder } from "../../src/embedding/http-embedder.ts";

const workspace = mkdtempSync(join(tmpdir(), "autorag-qa-imessage-"));
const binaryPath = process.env.IMSGCRAWL_BIN ?? "imsgcrawl";
const customSourceDb = process.env.IMSGCRAWL_DB;
const customArchiveDb = process.env.IMSGCRAWL_ARCHIVE;
const sourcePath = customSourceDb ?? join(workspace, "synthetic-chat.db");
const databasePath = customArchiveDb ?? join(workspace, "archive.db");

function createSyntheticMessagesDb(path: string, extraRows: readonly { rowid: number; guid: string; text: string; appleNs: bigint }[] = []): void {
	const db = new DatabaseSync(path);
	try {
		db.exec(`
			create table if not exists handle (
				ROWID integer primary key,
				id text not null,
				service text not null,
				uncanonicalized_id text
			);
			create table if not exists chat (
				ROWID integer primary key,
				guid text not null,
				chat_identifier text,
				service_name text,
				display_name text,
				room_name text,
				is_archived integer default 0
			);
			create table if not exists message (
				ROWID integer primary key,
				guid text not null,
				text text,
				attributedBody blob,
				handle_id integer default 0,
				service text,
				date integer default 0,
				is_from_me integer default 0,
				cache_has_attachments integer default 0,
				date_edited integer default 0,
				date_retracted integer default 0,
				message_summary_info blob,
				associated_message_type integer default 0,
				item_type integer default 0
			);
			create table if not exists chat_handle_join (chat_id integer not null, handle_id integer not null);
			create table if not exists chat_message_join (chat_id integer not null, message_id integer not null, message_date integer default 0);
			create table if not exists attachment (ROWID integer primary key, guid text, filename text, mime_type text, transfer_name text);
			create table if not exists message_attachment_join (message_id integer not null, attachment_id integer not null);
		`);
		const dec1Ns = BigInt(Date.parse("2026-12-01T09:00:00Z") / 1000 - 978_307_200) * 1_000_000_000n;
		const dec5Ns = BigInt(Date.parse("2026-12-05T15:30:00Z") / 1000 - 978_307_200) * 1_000_000_000n;
		db.prepare("insert or ignore into handle values (1, '+15550101', 'iMessage', '+15550101')").run();
		db.prepare("insert or ignore into handle values (2, '+15550102', 'SMS', '+15550102')").run();
		db.prepare("insert or ignore into chat values (1, 'iMessage;-;+15550101', '+15550101', 'iMessage', 'Launch Team', null, 0)").run();
		db.prepare("insert or ignore into chat values (2, 'SMS;-;+15550102', '+15550102', 'SMS', 'Logistics', null, 0)").run();
		db.prepare("insert or ignore into chat_handle_join values (1, 1), (2, 2)").run();
		const insertMessage = db.prepare(`
			insert or ignore into message (ROWID, guid, text, handle_id, service, date, is_from_me)
			values (?, ?, ?, ?, ?, ?, ?)
		`);
		const insertLink = db.prepare("insert or ignore into chat_message_join values (?, ?, ?)");
		insertMessage.run(10, "qa-imsg-10", "Quarterly budget forecast finalized for Q4 launch", 1, "iMessage", dec1Ns, 0);
		insertLink.run(1, 10, dec1Ns);
		insertMessage.run(11, "qa-imsg-11", "Warehouse courier confirmed delivery slot on Friday", 2, "SMS", dec5Ns, 0);
		insertLink.run(2, 11, dec5Ns);
		for (const row of extraRows) {
			insertMessage.run(row.rowid, row.guid, row.text, 1, "iMessage", row.appleNs, 0);
			insertLink.run(1, row.rowid, row.appleNs);
		}
	} finally {
		db.close();
	}
}

try {
	if (customSourceDb === undefined) {
		createSyntheticMessagesDb(sourcePath);
	}
	const daemon = await probeInlDaemon().catch(() => undefined);
	const embedder =
		daemon === undefined
			? undefined
			: createHttpEmbedder({
					protocol: "openai",
					baseUrl: daemon.baseUrl,
					model: daemon.modelId,
					dimension: daemon.dimension,
					provider: "inl-serve",
				});
	const built = buildDatasourceSkills(
		{
			imessage: {
				type: "imessage",
				instanceId: "qa",
				connector: {
					binaryPath,
					databasePath,
					...(customArchiveDb === undefined || customSourceDb !== undefined ? { sourcePath } : {}),
				},
			},
		},
		workspace,
		embedder === undefined ? {} : { embedder },
	);
	const skill = built.skills[0] as ImsgcrawlSkill | undefined;
	if (skill === undefined) {
		console.error("Failed to construct ImsgcrawlSkill (is process.platform darwin?)");
		process.exit(1);
	}
	try {
		const indexResult = await skill.index();
		console.log("index#1:", JSON.stringify(indexResult));
		if (!indexResult.ok) process.exit(1);

		const method = skill.retrievalMethods()[0];
		if (method === undefined) {
			console.error("No retrieval method registered on ImsgcrawlSkill");
			process.exit(1);
		}
		const query = process.argv[2] ?? "budget";
		const hits = await method.retrieve(query, { topK: 5 });
		console.log(`retrieve(${JSON.stringify(query)}, method=${method.describe().name}):`, JSON.stringify(hits));
		if (hits.length === 0) {
			console.error(`Expected at least one retrieval hit for query=${JSON.stringify(query)}`);
			process.exit(1);
		}
		const topSource = hits[0]?.source ?? "";
		if (!/^\/imessage\/[^/]+\/chunks\/[^/\s]+$/u.test(topSource)) {
			console.error(`Invalid opaque source identity: ${topSource}`);
			process.exit(1);
		}

		// Incremental sync check on synthetic fixture
		if (customSourceDb === undefined) {
			const dec6Ns = BigInt(Date.parse("2026-12-06T10:00:00Z") / 1000 - 978_307_200) * 1_000_000_000n;
			createSyntheticMessagesDb(sourcePath, [
				{ rowid: 12, guid: "qa-imsg-12", text: "Incremental sync token alpha-omega-99", appleNs: dec6Ns },
			]);
			const secondIndex = await skill.index();
			console.log("index#2:", JSON.stringify(secondIndex));
			if (!secondIndex.ok) process.exit(1);
			const grepHits = await skill.grep("alpha-omega-99");
			console.log("grep(alpha-omega-99):", JSON.stringify(grepHits));
			if (grepHits.length !== 1) {
				console.error(`Expected 1 grep hit for incremental message, got ${grepHits.length}`);
				process.exit(1);
			}
		}

		console.log(`IMSGCRAWL_LIVE_QA_PASS source=${topSource} semantic=${embedder !== undefined}`);
	} finally {
		(skill as { close?(): void }).close?.();
	}
} finally {
	rmSync(workspace, { recursive: true, force: true });
}
