import { chmodSync, existsSync, mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, describe, expect, it } from "vitest";
import { buildDatasourceSkills } from "../../../../src/datasource/skills/factory.ts";
import { IMessageSkill } from "../../../../src/datasource/skills/imessage/index.ts";
import type { Embedder, EmbeddingIdentity } from "../../../../src/embedding/embedder.ts";
import { configureSecretRedaction } from "../../../../src/privacy/index.ts";
import { withPlatform } from "../../../helpers/platform.ts";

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

function createChatDb(dbPath: string, options?: { legacy?: boolean }): DatabaseSync {
	const db = new DatabaseSync(dbPath);
	db.exec("pragma journal_mode = wal");
	if (options?.legacy) {
		db.exec(`
			create table handle (ROWID integer primary key, id text not null, service text);
			create table chat (ROWID integer primary key, guid text unique not null, chat_identifier text, display_name text, service_name text);
			create table message (
				ROWID integer primary key,
				guid text unique not null,
				text text,
				handle_id integer default 0,
				service text,
				date integer,
				is_from_me integer default 0
			);
			create table chat_message_join (chat_id integer, message_id integer, message_date integer);
		`);
		return db;
	}
	db.exec(`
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
		create table attachment (
			ROWID integer primary key,
			guid text,
			filename text,
			mime_type text,
			transfer_name text,
			total_bytes integer
		);
		create table message_attachment_join (message_id integer, attachment_id integer);
	`);
	return db;
}

function createContactsDb(dbPath: string): void {
	const db = new DatabaseSync(dbPath);
	db.exec(`
		create table ZABCDRECORD (Z_PK integer primary key, ZFIRSTNAME text, ZLASTNAME text, ZORGANIZATION text);
		create table ZABCDPHONENUMBER (Z_PK integer primary key, ZOWNER integer, ZFULLNUMBER text);
		create table ZABCDEMAILADDRESS (Z_PK integer primary key, ZOWNER integer, ZADDRESS text, ZADDRESSNORMALIZED text);
		insert into ZABCDRECORD values (1, 'Alice', 'Kim', null), (2, '민수', '박', null);
		insert into ZABCDPHONENUMBER values (1, 1, '+1 (415) 555-0199'), (2, 2, '010-9876-5432');
		insert into ZABCDEMAILADDRESS values (1, 1, 'alice@icloud.com', 'alice@icloud.com');
	`);
	db.close();
}

function seedRichChatDb(dbPath: string): void {
	const db = createChatDb(dbPath);
	db.exec(`
		insert into handle (ROWID, id, service) values
			(1, '+14155550199', 'iMessage'),
			(2, '+821098765432', 'SMS'),
			(3, 'bob@example.com', 'iMessage');
		insert into chat (ROWID, guid, chat_identifier, display_name, service_name) values
			(1, 'iMessage;-;+14155550199', '+14155550199', '', 'iMessage'),
			(2, 'SMS;-;+821098765432', '+821098765432', '', 'SMS'),
			(3, 'any;+;chat_launch_team', 'chat_launch_team', 'Launch Team', 'iMessage');
	`);

	const insertMsg = db.prepare(`
		insert into message (ROWID, guid, text, attributedBody, handle_id, service, date, date_edited, date_retracted, is_from_me, item_type, associated_message_type, thread_originator_guid, cache_has_attachments)
		values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
	`);
	const insertJoin = db.prepare("insert into chat_message_join values (?, ?, ?)");

	// 1. Plain text iMessage in 1:1 chat with Alice
	const t1 = toAppleNs("2026-09-10T10:00:00Z");
	insertMsg.run(
		1,
		"msg-guid-1",
		"Let's finalize the Q4 pricing deck before Friday.",
		null,
		1,
		"iMessage",
		t1,
		0,
		0,
		0,
		0,
		0,
		null,
		0,
	);
	insertJoin.run(1, 1, t1);

	// 2. macOS Ventura+ attributedBody-only message (text = NULL) in Korean with Minsu
	const t2 = toAppleNs("2026-10-05T08:30:00Z");
	insertMsg.run(
		2,
		"msg-guid-2",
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

	// 3. Group chat message sent by Me with attachment
	const t3 = toAppleNs("2026-10-20T15:00:00Z");
	insertMsg.run(
		3,
		"msg-guid-3",
		"Uploaded the release checklist PDF.",
		null,
		0,
		"iMessage",
		t3,
		0,
		0,
		1,
		0,
		0,
		null,
		1,
	);
	insertJoin.run(3, 3, t3);
	db.prepare(
		"insert into attachment values (1, 'att-1', '~/Library/Messages/Attachments/ab/release-checklist.pdf', 'application/pdf', 'release-checklist.pdf', 12000)",
	).run();
	db.prepare("insert into message_attachment_join values (3, 1)").run();

	// 4. Tapback reaction (must be excluded!)
	const t4 = toAppleNs("2026-10-20T15:01:00Z");
	insertMsg.run(
		4,
		"msg-guid-4",
		'Loved "Uploaded the release checklist PDF."',
		null,
		3,
		"iMessage",
		t4,
		0,
		0,
		0,
		0,
		2000,
		null,
		0,
	);
	insertJoin.run(3, 4, t4);

	// 5. Retracted / unsent message (must be excluded!)
	const t5 = toAppleNs("2026-10-20T15:02:00Z");
	insertMsg.run(
		5,
		"msg-guid-5",
		"Secret retracted draft that should never appear",
		null,
		1,
		"iMessage",
		t5,
		0,
		t5 + 1000n,
		0,
		0,
		0,
		null,
		0,
	);
	insertJoin.run(1, 5, t5);

	// 6. Group system event item_type = 1 (must be excluded!)
	const t6 = toAppleNs("2026-10-20T15:03:00Z");
	insertMsg.run(6, "msg-guid-6", "System member change event", null, 3, "iMessage", t6, 0, 0, 0, 1, 0, null, 0);
	insertJoin.run(3, 6, t6);

	// 7. Attachment-only message (no text, U+FFFC in attributedBody)
	const t7 = toAppleNs("2026-10-21T09:00:00Z");
	insertMsg.run(7, "msg-guid-7", null, makeAttributedBody("\uFFFC"), 1, "iMessage", t7, 0, 0, 0, 0, 0, null, 1);
	insertJoin.run(1, 7, t7);
	db.prepare(
		"insert into attachment values (2, 'att-2', '~/Library/Messages/Attachments/cd/boarding-pass.pkpass', 'application/vnd.apple.pkpass', 'boarding-pass.pkpass', 4096)",
	).run();
	db.prepare("insert into message_attachment_join values (7, 2)").run();

	db.close();
}

/** Deterministic bag-of-concept stub embedder for unit tests. */
function createTopicEmbedder(
	identity: EmbeddingIdentity = { provider: "stub", model: "test-v1", dimension: 3 },
): Embedder {
	const vectorFor = (text: string): number[] => {
		const lower = text.toLowerCase();
		const pricing = /pricing|revenue|deck|비용|가격/u.test(lower) ? 1 : 0;
		const dinner = /dinner|restaurant|sushi|오마카세|저녁|예약/u.test(lower) ? 1 : 0;
		const release = /release|launch|checklist|출시|배포/u.test(lower) ? 1 : 0;
		return [pricing, dinner, release];
	};
	return {
		identity: async () => identity,
		embed: async (texts) => texts.map(vectorFor),
	};
}

const tempDirs: string[] = [];
function makeTmpDir(): string {
	const dir = mkdtempSync(join(tmpdir(), "autorag-imessage-test-"));
	tempDirs.push(dir);
	return dir;
}

afterEach(() => {
	configureSecretRedaction(undefined);
	for (const dir of tempDirs.splice(0)) {
		try {
			rmSync(dir, { recursive: true, force: true });
		} catch {
			// Best effort cleanup
		}
	}
});

describe("IMessageSkill", () => {
	it("creates nothing on disk during construction (lazy initialization)", () => {
		const root = makeTmpDir();
		const dbPath = join(root, "chat.db");
		const skill = new IMessageSkill({
			workspaceRoot: root,
			databasePath: dbPath,
			contactsDbPath: false,
		});
		expect(existsSync(join(root, ".autorag"))).toBe(false);
		expect(skill.describe().requiresExternalCli).toBeUndefined();
		expect(skill.describe().name).toBe("imessage");
		expect(skill.describe().capabilities).toContain("bm25");
		skill.close();
	});

	it("returns datasource-unavailable when chat.db is missing and never throws", async () => {
		const root = makeTmpDir();
		const skill = new IMessageSkill({
			workspaceRoot: root,
			databasePath: join(root, "does-not-exist.db"),
			contactsDbPath: false,
		});
		const result = await skill.index();
		expect(result.ok).toBe(false);
		if (!result.ok) {
			expect(result.code).toBe("datasource-unavailable");
		}
		skill.close();
	});

	it("returns datasource-permission-denied with Full Disk Access hint on unreadable chat.db", async () => {
		const root = makeTmpDir();
		const dbPath = join(root, "chat.db");
		seedRichChatDb(dbPath);
		chmodSync(dbPath, 0o000);
		try {
			const skill = new IMessageSkill({
				workspaceRoot: root,
				databasePath: dbPath,
				contactsDbPath: false,
			});
			const result = await skill.index();
			// Note: running as root ignores chmod 000; on normal macOS/Linux user it fails with EACCES.
			if (process.getuid?.() !== 0) {
				expect(result.ok).toBe(false);
				if (!result.ok) {
					expect(result.code).toBe("datasource-permission-denied");
					expect(result.message).toMatch(/Full Disk Access/i);
				}
			}
			skill.close();
		} finally {
			chmodSync(dbPath, 0o600);
		}
	});

	it("indexes text, attributedBody, attachments, resolves contacts, and excludes tapbacks/retracted/system rows", async () => {
		const root = makeTmpDir();
		const dbPath = join(root, "chat.db");
		const contactsPath = join(root, "AddressBook.abcddb");
		seedRichChatDb(dbPath);
		createContactsDb(contactsPath);

		const skill = new IMessageSkill({
			workspaceRoot: root,
			databasePath: dbPath,
			contactsDbPath: contactsPath,
			embedder: createTopicEmbedder(),
		});
		const indexed = await skill.index();
		expect(indexed.ok).toBe(true);
		if (indexed.ok) {
			// 4 valid messages: msg-guid-1, msg-guid-2 (attributedBody), msg-guid-3 (attachment+text), msg-guid-7 (attachment-only)
			expect(indexed.chunkCount).toBe(4);
		}

		const methods = skill.retrievalMethods();
		expect(methods).toHaveLength(1);
		expect(methods[0]?.describe().type).toBe("hybrid");
		expect(methods[0]?.describe().name).toBe("imessage-hybrid");

		// 1. Lexical English search + contact resolution
		const pricing = await methods[0]!.retrieve("pricing deck", { topK: 5 });
		expect(pricing[0]?.source).toBe("/imessage/default/chunks/msg-guid-1");
		expect(pricing[0]?.metadata.senderName).toBe("Alice Kim");
		expect(pricing[0]?.metadata.chatName).toBe("Alice Kim");
		expect(pricing[0]?.metadata.service).toBe("iMessage");
		expect(pricing[0]?.metadata.publishedAt).toBe(Date.parse("2026-09-10T10:00:00Z"));

		// 2. Korean attributedBody message + semantic query with zero lexical overlap ("sushi dinner")
		const semanticDinner = await methods[0]!.retrieve("sushi dinner", { topK: 5 });
		expect(semanticDinner.map((r) => r.source)).toContain("/imessage/default/chunks/msg-guid-2");
		const dinnerHit = semanticDinner.find((r) => r.source === "/imessage/default/chunks/msg-guid-2");
		expect(dinnerHit?.content).toContain("오마카세");
		expect(dinnerHit?.metadata.senderName).toBe("민수 박");
		expect(dinnerHit?.metadata.service).toBe("SMS");

		// 3. Attachment-only message discoverable by filename
		const boarding = await methods[0]!.retrieve("boarding-pass", { topK: 5 });
		expect(boarding[0]?.source).toBe("/imessage/default/chunks/msg-guid-7");
		expect(boarding[0]?.metadata.attachmentNames).toContain("boarding-pass.pkpass");

		// 4. Retracted, tapback, and system rows are never indexed
		const excluded = await methods[0]!.retrieve("retracted Loved System", { topK: 10 });
		const excludedSources = excluded.map((r) => r.source);
		expect(excludedSources).not.toContain("/imessage/default/chunks/msg-guid-4");
		expect(excludedSources).not.toContain("/imessage/default/chunks/msg-guid-5");
		expect(excludedSources).not.toContain("/imessage/default/chunks/msg-guid-6");

		// 5. Native SQL time window [since, until)
		const octOnly = await methods[0]!.retrieve("pricing deck 오마카세 release", {
			topK: 10,
			since: Date.parse("2026-10-01T00:00:00Z"),
			until: Date.parse("2026-10-15T00:00:00Z"),
		});
		expect(octOnly.map((r) => r.source)).toEqual(["/imessage/default/chunks/msg-guid-2"]);

		// 6. Per-search services filter
		const smsOnly = await methods[0]!.retrieve("pricing 오마카세 release", {
			topK: 10,
			filters: { services: ["SMS"] },
		});
		expect(smsOnly.every((r) => r.metadata.service === "SMS")).toBe(true);
		expect(smsOnly.map((r) => r.source)).toContain("/imessage/default/chunks/msg-guid-2");

		const filters = await skill.searchFilters();
		expect(filters[0]?.name).toBe("services");
		expect(filters[0]?.values.map((v) => v.id).sort()).toEqual(["SMS", "iMessage"]);

		skill.close();
	});

	it("supports incremental updates: additions, edits, and retractions", async () => {
		const root = makeTmpDir();
		const dbPath = join(root, "chat.db");
		seedRichChatDb(dbPath);
		const skill = new IMessageSkill({
			workspaceRoot: root,
			databasePath: dbPath,
			contactsDbPath: false,
			embedder: createTopicEmbedder(),
		});

		const first = await skill.index();
		expect(first.ok && first.chunkCount).toBe(4);

		// Mutate chat.db: edit msg-guid-1, retract msg-guid-2, add msg-guid-8
		const db = new DatabaseSync(dbPath);
		db.prepare("update message set text = ?, date_edited = ? where guid = 'msg-guid-1'").run(
			"Updated Q4 pricing deck with enterprise tier.",
			toAppleNs("2026-10-22T10:00:00Z"),
		);
		db.prepare("update message set date_retracted = ? where guid = 'msg-guid-2'").run(
			toAppleNs("2026-10-22T10:05:00Z"),
		);
		const t8 = toAppleNs("2026-10-22T11:00:00Z");
		db.prepare(
			"insert into message (ROWID, guid, text, attributedBody, handle_id, service, date, date_edited, date_retracted, is_from_me, item_type, associated_message_type, thread_originator_guid, cache_has_attachments) values (?, ?, ?, null, 1, 'iMessage', ?, 0, 0, 0, 0, 0, null, 0)",
		).run(8, "msg-guid-8", "Quantum telemetry prototype is ready.", t8);
		db.prepare("insert into chat_message_join values (1, 8, ?)").run(t8);
		db.close();

		const second = await skill.index();
		expect(second.ok && second.chunkCount).toBe(4); // 4 - 1 retracted + 1 added = 4

		const method = skill.retrievalMethods()[0]!;
		const edited = await method.retrieve("enterprise tier", { topK: 5 });
		expect(edited[0]?.source).toBe("/imessage/default/chunks/msg-guid-1");
		const retracted = await method.retrieve("오마카세", { topK: 5 });
		expect(retracted.map((r) => r.source)).not.toContain("/imessage/default/chunks/msg-guid-2");
		const added = await method.retrieve("Quantum telemetry", { topK: 5 });
		expect(added[0]?.source).toBe("/imessage/default/chunks/msg-guid-8");

		skill.close();
	});

	it("handles legacy chat.db schemas without attributedBody or date_retracted", async () => {
		const root = makeTmpDir();
		const dbPath = join(root, "legacy-chat.db");
		const db = createChatDb(dbPath, { legacy: true });
		db.exec(`
			insert into handle values (1, '+14155550100', 'iMessage');
			insert into chat values (1, 'iMessage;-;+14155550100', '+14155550100', '', 'iMessage');
			insert into message values (1, 'legacy-1', 'Legacy macOS message still searchable', 1, 'iMessage', ${Math.floor(Date.parse("2016-05-01T00:00:00Z") / 1000) - APPLE_EPOCH_OFFSET_SEC}, 0);
			insert into chat_message_join values (1, 1, 0);
		`);
		db.close();

		const skill = new IMessageSkill({
			workspaceRoot: root,
			databasePath: dbPath,
			contactsDbPath: false,
		});
		const indexed = await skill.index();
		expect(indexed.ok && indexed.chunkCount).toBe(1);
		const hits = await skill.retrievalMethods()[0]!.retrieve("Legacy macOS", { topK: 5 });
		expect(hits[0]?.source).toBe("/imessage/default/chunks/legacy-1");
		expect(hits[0]?.metadata.publishedAt).toBe(Date.parse("2016-05-01T00:00:00Z"));
		skill.close();
	});

	it("enforces channels.ids / channels.names allowlists and supports exact grep", async () => {
		const root = makeTmpDir();
		const dbPath = join(root, "chat.db");
		seedRichChatDb(dbPath);

		const skill = new IMessageSkill({
			workspaceRoot: root,
			databasePath: dbPath,
			contactsDbPath: false,
			channelNames: ["Launch Team"],
		});
		const indexed = await skill.index();
		expect(indexed.ok && indexed.chunkCount).toBe(1);

		const grepHits = await skill.grep("release checklist", { literal: true, ignoreCase: true });
		expect(grepHits).toHaveLength(1);
		expect(grepHits[0]?.source).toBe("/imessage/default/chunks/msg-guid-3");
		expect(grepHits[0]?.label).toContain("Launch Team");

		// Excluded chat is absent even from grep
		const excludedGrep = await skill.grep("pricing deck", { literal: true });
		expect(excludedGrep).toHaveLength(0);

		skill.close();
	});

	it("redacts OTP codes and API keys when secret redaction is enabled", async () => {
		const root = makeTmpDir();
		const dbPath = join(root, "chat.db");
		const db = createChatDb(dbPath);
		const t1 = toAppleNs("2026-10-25T10:00:00Z");
		db.exec(`
			insert into handle values (1, 'BankSMS', 'SMS');
			insert into chat values (1, 'SMS;-;BankSMS', 'BankSMS', '', 'SMS');
		`);
		db.prepare(
			"insert into message (ROWID, guid, text, attributedBody, handle_id, service, date, date_edited, date_retracted, is_from_me, item_type, associated_message_type, thread_originator_guid, cache_has_attachments) values (1, 'otp-1', ?, null, 1, 'SMS', ?, 0, 0, 0, 0, 0, null, 0)",
		).run("Your verification code is 482910. 인증번호 [918273] Token ghp_A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8", t1);
		db.prepare("insert into chat_message_join values (1, 1, ?)").run(t1);
		db.close();

		configureSecretRedaction({ redact: true });
		const skill = new IMessageSkill({
			workspaceRoot: root,
			databasePath: dbPath,
			contactsDbPath: false,
		});
		await skill.index();
		const hits = await skill.retrievalMethods()[0]!.retrieve("verification code", { topK: 5 });
		expect(hits).toHaveLength(1);
		expect(hits[0]?.content).not.toContain("482910");
		expect(hits[0]?.content).not.toContain("918273");
		expect(hits[0]?.content).not.toContain("ghp_A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8");
		skill.close();
	});

	it("degrades gracefully when the embedder fails during index while keeping BM25 searchable", async () => {
		const root = makeTmpDir();
		const dbPath = join(root, "chat.db");
		seedRichChatDb(dbPath);
		const brokenEmbedder: Embedder = {
			identity: async () => {
				throw new Error("daemon offline");
			},
			embed: async () => {
				throw new Error("daemon offline");
			},
		};
		const skill = new IMessageSkill({
			workspaceRoot: root,
			databasePath: dbPath,
			contactsDbPath: false,
			embedder: brokenEmbedder,
		});
		const indexed = await skill.index();
		expect(indexed.ok).toBe(true);
		if (indexed.ok) {
			expect(indexed.diagnostics.some((d) => d.message.includes("semantic-unavailable"))).toBe(true);
		}
		// Retrieval still works via BM25 even though embedder is offline
		const hits = await skill.retrievalMethods()[0]!.retrieve("pricing deck", { topK: 5 });
		expect(hits[0]?.source).toBe("/imessage/default/chunks/msg-guid-1");
		skill.close();
	});

	it("builds through factory on darwin with aliases, attachment roots, and grep, and is excluded on linux/win32", async () => {
		const root = makeTmpDir();
		const dbPath = join(root, "chat.db");
		const attachmentsDir = join(root, "Attachments");
		mkdirSync(attachmentsDir, { recursive: true });
		seedRichChatDb(dbPath);

		const darwinBuilt = withPlatform("darwin", () =>
			buildDatasourceSkills(
				{
					"personal-imessage": {
						type: "imessage",
						connector: { databasePath: dbPath, attachmentsPath: attachmentsDir, contactsDbPath: false },
						channels: { names: ["Launch Team"] },
					},
				},
				root,
				{ embedder: createTopicEmbedder() },
			),
		);
		expect(darwinBuilt.unknown).toEqual([]);
		expect(darwinBuilt.skills).toHaveLength(1);
		const skill = darwinBuilt.skills[0]!;
		expect(skill.describe().name).toBe("personal-imessage");
		expect(skill.attachmentRoots?.()?.[0]?.path).toBe(attachmentsDir);
		expect(skill.skillManifest().content).toContain("search_datasource_personal_imessage");
		expect(skill.skillManifest().content).not.toContain("## Native CLI");

		const indexed = await skill.index();
		expect(indexed.ok).toBe(true);
		const hits = await skill.retrievalMethods()[0]!.retrieve("release checklist", { topK: 5 });
		expect(hits[0]?.source).toBe("/personal-imessage/personal-imessage/chunks/msg-guid-3");
		const grepHits = await skill.grep?.("release checklist", { literal: true });
		expect(grepHits?.[0]?.source).toBe("/personal-imessage/personal-imessage/chunks/msg-guid-3");

		for (const platform of ["linux", "win32"] as const) {
			const built = withPlatform(platform, () =>
				buildDatasourceSkills({ imessage: true, "personal-imessage": { type: "imessage" } }, root),
			);
			expect(built.skills).toHaveLength(0);
			expect(built.unknown).toEqual(["imessage", "personal-imessage"]);
		}
	});
});
