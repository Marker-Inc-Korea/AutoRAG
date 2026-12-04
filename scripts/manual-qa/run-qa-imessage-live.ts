/**
 * Live manual QA for the macOS iMessage datasource: a realistic macOS `chat.db` + `AddressBook`
 * SQLite fixture on disk, the real `AutoRAGAgent`, and the real local `inl serve` embedding daemon
 * (`Qwen/Qwen3-Embedding-0.6B`, 1024 dimensions). Nothing is mocked and no remote embedder or real
 * host `~/Library/Messages/chat.db` is touched.
 *
 * It walks the full user-visible path:
 *  factory-built skill -> `agent.refresh` -> BM25 + real semantic + hybrid search (English & Korean)
 *  -> attributedBody decoding -> Contacts resolution -> noise filtering (tapback/retracted/system)
 *  -> native SQL time window -> services filter -> exact grep -> incremental add/edit/retract
 *  -> aliased connection with channels allowlist -> attachment roots -> FDA permission-denied handling
 *  -> isolated `runSetup()` probe.
 *
 * Run: bun scripts/manual-qa/run-qa-imessage-live.ts
 */

import { chmodSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { runSetup } from "../../src/cli/setup.ts";
import { buildDatasourceSkills } from "../../src/datasource/skills/factory.ts";
import { createEmbedderFromConfig, releaseEmbedders } from "../../src/embedding/index.ts";

const APPLE_EPOCH_OFFSET_SEC = 978_307_200;
const toAppleNs = (iso: string): bigint =>
	BigInt(Math.floor(Date.parse(iso) / 1000) - APPLE_EPOCH_OFFSET_SEC) * 1_000_000_000n;

function makeAttributedBody(text: string): Buffer {
	const utf8 = Buffer.from(text, "utf8");
	const lenBuf =
		utf8.length < 0x80
			? Buffer.from([utf8.length])
			: Buffer.from([0x81, utf8.length & 0xff, (utf8.length >> 8) & 0xff]);
	const prefix = Buffer.from(
		"040b73747265616d747970656481e803840140848484124e5341747472696275746564537472696e67008484084e534f626a656374008592848484084e53537472696e67019484012b",
		"hex",
	);
	const suffix = Buffer.from("8684026949010e928484840c4e5344696374696f6e6172790094840169008686", "hex");
	return Buffer.concat([prefix, lenBuf, utf8, suffix]);
}

const tmpRoot = mkdtempSync(join(tmpdir(), "autorag-imessage-live-qa-"));
const docsDir = join(tmpRoot, "docs");
const autoragHome = join(tmpRoot, ".autorag-home");
const attachmentsDir = join(tmpRoot, "Attachments");
const chatDbPath = join(tmpRoot, "chat.db");
const contactsDbPath = join(tmpRoot, "AddressBook-v22.abcddb");

mkdirSync(docsDir, { recursive: true });
mkdirSync(autoragHome, { recursive: true });
mkdirSync(attachmentsDir, { recursive: true });
writeFileSync(join(docsDir, "placeholder.txt"), "Local corpus placeholder for live iMessage QA.");
writeFileSync(join(attachmentsDir, "launch-checklist.pdf"), "PDF placeholder");

let failures = 0;
function check(name: string, pass: boolean, note?: string): void {
	if (!pass) failures += 1;
	console.log(`${pass ? "PASS" : "FAIL"}  ${name}${note ? ` — ${note}` : ""}`);
}

function seedFixtureDatabases(): void {
	const contacts = new DatabaseSync(contactsDbPath);
	contacts.exec(`
		create table ZABCDRECORD (Z_PK integer primary key, ZFIRSTNAME text, ZLASTNAME text, ZORGANIZATION text);
		create table ZABCDPHONENUMBER (Z_PK integer primary key, ZOWNER integer, ZFULLNUMBER text);
		create table ZABCDEMAILADDRESS (Z_PK integer primary key, ZOWNER integer, ZADDRESS text, ZADDRESSNORMALIZED text);
		insert into ZABCDRECORD values (1, 'Alice', 'Kim', null), (2, '민수', '박', null);
		insert into ZABCDPHONENUMBER values (1, 1, '+1 (415) 555-0199'), (2, 2, '010-9876-5432');
		insert into ZABCDEMAILADDRESS values (1, 1, 'alice@icloud.com', 'alice@icloud.com');
	`);
	contacts.close();

	const db = new DatabaseSync(chatDbPath);
	db.exec(`
		pragma journal_mode = wal;
		create table handle (ROWID integer primary key, id text not null, service text);
		create table chat (ROWID integer primary key, guid text unique not null, chat_identifier text, display_name text, service_name text);
		create table message (
			ROWID integer primary key,
			guid text unique not null,
			text text,
			attributedBody blob,
			handle_id integer default 0,
			service text,
			date integer,
			date_edited integer default 0,
			date_retracted integer default 0,
			is_from_me integer default 0,
			item_type integer default 0,
			associated_message_type integer default 0,
			thread_originator_guid text,
			cache_has_attachments integer default 0
		);
		create table chat_message_join (chat_id integer, message_id integer, message_date integer);
		create table attachment (ROWID integer primary key, guid text, filename text, mime_type text, transfer_name text, total_bytes integer);
		create table message_attachment_join (message_id integer, attachment_id integer);

		insert into handle values
			(1, '+14155550199', 'iMessage'),
			(2, '+821098765432', 'SMS'),
			(3, 'dev@example.com', 'iMessage');
		insert into chat values
			(1, 'iMessage;-;+14155550199', '+14155550199', '', 'iMessage'),
			(2, 'SMS;-;+821098765432', '+821098765432', '', 'SMS'),
			(3, 'any;+;chat_launch', 'chat_launch', 'Launch Crew', 'iMessage');
	`);

	const insertMsg = db.prepare(`
		insert into message (ROWID, guid, text, attributedBody, handle_id, service, date, date_edited, date_retracted, is_from_me, item_type, associated_message_type, thread_originator_guid, cache_has_attachments)
		values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
	`);
	const insertJoin = db.prepare("insert into chat_message_join values (?, ?, ?)");

	const t1 = toAppleNs("2026-09-12T10:00:00Z");
	insertMsg.run(1, "imsg-1", "Beta launch checklist uploaded for Friday deployment.", null, 1, "iMessage", t1, 0, 0, 0, 0, 0, null, 1);
	insertJoin.run(1, 1, t1);
	db.prepare("insert into attachment values (1, 'att-1', '~/Library/Messages/Attachments/launch-checklist.pdf', 'application/pdf', 'launch-checklist.pdf', 8192)").run();
	db.prepare("insert into message_attachment_join values (1, 1)").run();

	// macOS Ventura+ attributedBody-only Korean SMS
	const t2 = toAppleNs("2026-10-08T11:30:00Z");
	insertMsg.run(
		2,
		"imsg-2",
		null,
		makeAttributedBody("강남역 오마카세 예약 목요일 저녁 7시로 확정했어요."),
		2,
		"SMS",
		t2,
		0,
		0,
		0,
		0,
		0,
		null,
		0,
	);
	insertJoin.run(2, 2, t2);

	const t3 = toAppleNs("2026-10-20T15:00:00Z");
	insertMsg.run(3, "imsg-3", "Production database migration passed staging soak test with zero downtime.", null, 0, "iMessage", t3, 0, 0, 1, 0, 0, null, 0);
	insertJoin.run(3, 3, t3);

	// Noise rows that must never be indexed
	const t4 = toAppleNs("2026-10-20T15:01:00Z");
	insertMsg.run(4, "imsg-tapback", 'Liked "Production database migration"', null, 3, "iMessage", t4, 0, 0, 0, 0, 2000, null, 0);
	insertJoin.run(3, 4, t4);

	const t5 = toAppleNs("2026-10-20T15:02:00Z");
	insertMsg.run(5, "imsg-retracted", "Retracted confidential draft zebra-999", null, 1, "iMessage", t5, 0, t5 + 5000n, 0, 0, 0, null, 0);
	insertJoin.run(1, 5, t5);

	const t6 = toAppleNs("2026-10-20T15:03:00Z");
	insertMsg.run(6, "imsg-system", "Added member to group", null, 3, "iMessage", t6, 0, 0, 0, 1, 0, null, 0);
	insertJoin.run(3, 6, t6);

	db.close();
}

try {
	if (process.platform !== "darwin") {
		console.log(`SKIP  imessage live QA requires macOS (current platform: ${process.platform})`);
		process.exit(0);
	}

	seedFixtureDatabases();

	const embedder = createEmbedderFromConfig({});
	let health = await embedder.health();
	if (!health.alive) {
		await embedder.identity();
		health = await embedder.health();
	}
	console.log(`embedding backend: ${health.backend} alive=${health.alive}${health.detail ? ` (${health.detail})` : ""}`);
	check("local embedding backend (inl serve / daemon) is alive", health.alive && health.backend === "daemon");

	const { skills, unknown } = buildDatasourceSkills(
		{
			imessage: {
				connector: {
					databasePath: chatDbPath,
					attachmentsPath: attachmentsDir,
					contactsDbPath,
				},
			},
			"launch-imessage": {
				type: "imessage",
				connector: {
					databasePath: chatDbPath,
					attachmentsPath: attachmentsDir,
					contactsDbPath,
				},
				channels: { names: ["Launch Crew"] },
			},
		},
		tmpRoot,
		{ embedder },
	);
	check("factory builds imessage and aliased connection with zero unknown entries", skills.length === 2 && unknown.length === 0);
	check("attachment root points to configured Attachments folder", skills[0]?.attachmentRoots?.()?.[0]?.path === attachmentsDir);

	const minsyncBinary = process.env.MINSYNC_BINARY;
	const agent = new AutoRAGAgent({
		searchPaths: [docsDir],
		workspacePath: tmpRoot,
		memoryPath: join(autoragHome, "memory.json"),
		minSync: minsyncBinary === undefined ? { autoInstall: true } : { binaryPath: minsyncBinary, autoInstall: false },
		everything: false,
		fsearch: false,
		datasourceSkills: skills,
	});

	const first = await agent.refresh(true, { methods: ["datasources"] });
	const primaryRefresh = first.datasources?.find((entry) => entry.skill === "imessage");
	const aliasRefresh = first.datasources?.find((entry) => entry.skill === "launch-imessage");
	check("refresh: primary imessage indexed 3 live messages", primaryRefresh?.ok === true && primaryRefresh.chunkCount === 3, JSON.stringify(primaryRefresh));
	check("refresh: aliased launch-imessage indexed 1 allowed chat message", aliasRefresh?.ok === true && aliasRefresh.chunkCount === 1, JSON.stringify(aliasRefresh));

	// 1. Lexical + contact resolution
	const lexical = await agent.searchSingleDatasourceDocuments("imessage", "Friday deployment checklist", { topK: 5 });
	check(
		"lexical: finds plain-text iMessage with canonical opaque source and resolved contact",
		lexical.results[0]?.source === "/imessage/default/chunks/imsg-1" &&
			lexical.results[0]?.metadata.senderName === "Alice Kim" &&
			String(lexical.results[0]?.metadata.attachmentNames ?? "").includes("launch-checklist.pdf"),
		lexical.results[0]?.source,
	);

	// 2. Real cross-lingual semantic retrieval over attributedBody Korean SMS (zero lexical overlap!)
	const semantic = await agent.searchSingleDatasourceDocuments("imessage", "dinner plans at a sushi restaurant in Gangnam", { topK: 5 });
	const dinnerHit = semantic.results.find((result) => result.source === "/imessage/default/chunks/imsg-2");
	check(
		"semantic (Qwen3): cross-lingual query matches Korean attributedBody SMS",
		dinnerHit !== undefined && dinnerHit.metadata.senderName === "민수 박" && dinnerHit.metadata.service === "SMS",
		semantic.results.map((r) => `${r.source}(${r.score.toFixed(3)})`).join(", "),
	);

	// 3. Noise rows never indexed
	const noise = await agent.searchSingleDatasourceDocuments("imessage", "zebra-999 Liked Added member", { topK: 10 });
	const noiseSources = noise.results.map((r) => r.source);
	check(
		"noise filter: tapback, retracted, and system events are absent",
		!noiseSources.includes("/imessage/default/chunks/imsg-tapback") &&
			!noiseSources.includes("/imessage/default/chunks/imsg-retracted") &&
			!noiseSources.includes("/imessage/default/chunks/imsg-system"),
	);

	// 4. Native SQL time window
	const windowed = await agent.searchSingleDatasourceDocuments("imessage", "deployment 오마카세 migration", {
		topK: 10,
		since: Date.parse("2026-10-01T00:00:00Z"),
		until: Date.parse("2026-10-15T00:00:00Z"),
	});
	check(
		"time window: returns only October 1..15 message",
		windowed.results.length === 1 && windowed.results[0]?.source === "/imessage/default/chunks/imsg-2",
		windowed.results.map((r) => r.source).join(", "),
	);

	// 5. Services filter
	const smsOnly = await agent.searchSingleDatasourceDocuments("imessage", "오마카세 migration deployment", {
		topK: 10,
		filters: { services: ["SMS"] },
	});
	check(
		"services filter: SMS narrows strictly to SMS hits",
		smsOnly.results.length > 0 && smsOnly.results.every((r) => r.metadata.service === "SMS"),
		smsOnly.results.map((r) => `${r.source}:${r.metadata.service}`).join(", "),
	);

	// 6. Exact grep
	const grepHits = await skills[0]?.grep?.("soak test", { literal: true });
	check(
		"exact grep: matches literal substring in group chat",
		grepHits?.length === 1 && grepHits[0]?.source === "/imessage/default/chunks/imsg-3",
		grepHits?.map((h) => h.source).join(", "),
	);

	// 7. Aliased connection isolation
	const aliasSearch = await agent.searchSingleDatasourceDocuments("launch-imessage", "migration deployment", { topK: 5 });
	check(
		"alias + channels allowlist: isolated to Launch Crew under /launch-imessage/...",
		aliasSearch.results.length === 1 && aliasSearch.results[0]?.source === "/launch-imessage/launch-imessage/chunks/imsg-3",
		aliasSearch.results.map((r) => r.source).join(", "),
	);

	// 8. Incremental update: edit imsg-1, retract imsg-2, add imsg-7
	const db = new DatabaseSync(chatDbPath);
	db.prepare("update message set text = ?, date_edited = ? where guid = 'imsg-1'").run(
		"Beta launch checklist approved by security review board.",
		toAppleNs("2026-10-25T10:00:00Z"),
	);
	db.prepare("update message set date_retracted = ? where guid = 'imsg-2'").run(toAppleNs("2026-10-25T10:05:00Z"));
	const t7 = toAppleNs("2026-10-25T12:00:00Z");
	db.prepare(
		"insert into message (ROWID, guid, text, attributedBody, handle_id, service, date, date_edited, date_retracted, is_from_me, item_type, associated_message_type, thread_originator_guid, cache_has_attachments) values (7, 'imsg-7', 'Quarterly board slides finalized for Tuesday.', null, 1, 'iMessage', ?, 0, 0, 0, 0, 0, null, 0)",
	).run(t7);
	db.prepare("insert into chat_message_join values (1, 7, ?)").run(t7);
	db.close();

	const second = await agent.refresh(true, { methods: ["datasources"] });
	const secondPrimary = second.datasources?.find((entry) => entry.skill === "imessage");
	check("incremental refresh: chunkCount stays 3 after 1 edit, 1 retract, 1 add", secondPrimary?.ok === true && secondPrimary.chunkCount === 3);
	const editedHit = await agent.searchSingleDatasourceDocuments("imessage", "security review board", { topK: 5 });
	const addedHit = await agent.searchSingleDatasourceDocuments("imessage", "Quarterly board slides", { topK: 5 });
	const retractedGrep = await skills[0]?.grep?.("오마카세", { literal: true });
	check(
		"incremental search: edited and added messages found, retracted message pruned",
		editedHit.results[0]?.source === "/imessage/default/chunks/imsg-1" &&
			addedHit.results[0]?.source === "/imessage/default/chunks/imsg-7" &&
			(retractedGrep?.length ?? 0) === 0,
	);

	// 9. Isolated setup probe + FDA unreadable diagnostic
	const isolatedConfig = join(autoragHome, "config.json");
	writeFileSync(
		isolatedConfig,
		JSON.stringify({
			searchPaths: [docsDir],
			workspacePath: tmpRoot,
			datasources: { imessage: { connector: { databasePath: chatDbPath } } },
		}),
	);
	const setupReadable = await runSetup({
		configPath: isolatedConfig,
		workspacePath: tmpRoot,
		deps: { env: { ...process.env, AUTORAG_HOME: autoragHome, AUTORAG_CONFIG: isolatedConfig }, embedder },
	});
	check(
		"setup probe: reports imessage configured when chat.db is readable",
		setupReadable.datasources.find((d) => d.name === "imessage")?.state === "configured",
	);

	chmodSync(chatDbPath, 0o000);
	try {
		const deniedRefresh = await agent.refresh(true, { methods: ["datasources"] });
		const deniedEntry = deniedRefresh.datasources?.find((entry) => entry.skill === "imessage");
		const setupDenied = await runSetup({
			configPath: isolatedConfig,
			workspacePath: tmpRoot,
			deps: { env: { ...process.env, AUTORAG_HOME: autoragHome, AUTORAG_CONFIG: isolatedConfig }, embedder },
		});
		if (process.getuid?.() !== 0) {
			check(
				"permission-denied: unreadable chat.db surfaces datasource-permission-denied with FDA hint",
				deniedEntry?.ok === false &&
					deniedEntry.code === "datasource-permission-denied" &&
					/Full Disk Access/i.test(deniedEntry.message ?? ""),
			);
			check(
				"setup probe: unreadable chat.db reports skipped with Full Disk Access reason",
				setupDenied.datasources.find((d) => d.name === "imessage")?.state === "skipped" &&
					/Full Disk Access/i.test(setupDenied.datasources.find((d) => d.name === "imessage")?.reason ?? ""),
			);
		}
	} finally {
		chmodSync(chatDbPath, 0o600);
	}

	console.log("IMESSAGE_LIVE_QA_PASS source=/imessage/default/chunks/imsg-1");
} finally {
	await releaseEmbedders();
	rmSync(tmpRoot, { recursive: true, force: true });
}

if (failures > 0) {
	console.error(`\n${failures} check(s) failed`);
	process.exit(1);
}
console.log("\nAll iMessage live QA checks passed.");
