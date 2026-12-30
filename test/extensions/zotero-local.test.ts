import { spawn, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { once } from "node:events";
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, relative, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, describe, expect, it } from "vitest";
import {
	buildExtensionDatasourceSkills,
	configureExtension,
	createExtensionSecretManager,
	createMemorySecretStore,
	healthcheckExtension,
	installExtensionFromLocal,
} from "../../src/extensions/index.ts";
import { RetrievalEngine } from "../../src/retrieval/engine.ts";

interface ZoteroDocument {
	readonly docId: string;
	readonly hierarchy: readonly string[];
	readonly title: string;
	readonly content: string;
	readonly publishedAt?: number;
	readonly metadata: Readonly<Record<string, unknown>>;
}

interface ZoteroResponse {
	readonly ok: boolean;
	readonly reason?: string;
	readonly message?: string;
	readonly documents?: readonly ZoteroDocument[];
	readonly warnings?: readonly string[];
}

const EXTENSION_DIR = resolve("extensions/zotero-local");
const SCHEMA = `
CREATE TABLE libraries (libraryID INTEGER PRIMARY KEY, type TEXT);
CREATE TABLE groups (groupID INTEGER PRIMARY KEY, libraryID INT, name TEXT);
CREATE TABLE itemTypes (itemTypeID INTEGER PRIMARY KEY, typeName TEXT);
CREATE TABLE items (itemID INTEGER PRIMARY KEY, itemTypeID INT, dateModified TEXT, libraryID INT, key TEXT);
CREATE TABLE fields (fieldID INTEGER PRIMARY KEY, fieldName TEXT UNIQUE);
CREATE TABLE itemDataValues (valueID INTEGER PRIMARY KEY, value);
CREATE TABLE itemData (itemID INT, fieldID INT, valueID INT);
CREATE TABLE creators (creatorID INTEGER PRIMARY KEY, firstName TEXT, lastName TEXT, fieldMode INT);
CREATE TABLE creatorTypes (creatorTypeID INTEGER PRIMARY KEY, creatorType TEXT);
CREATE TABLE itemCreators (itemID INT, creatorID INT, creatorTypeID INT, orderIndex INT);
CREATE TABLE tags (tagID INTEGER PRIMARY KEY, name TEXT UNIQUE);
CREATE TABLE itemTags (itemID INT, tagID INT, type INT);
CREATE TABLE collections (collectionID INTEGER PRIMARY KEY, collectionName TEXT, parentCollectionID INT, libraryID INT, key TEXT);
CREATE TABLE collectionItems (collectionID INT, itemID INT);
CREATE TABLE itemNotes (itemID INTEGER PRIMARY KEY, parentItemID INT, note TEXT, title TEXT);
CREATE TABLE itemAttachments (itemID INTEGER PRIMARY KEY, parentItemID INT, contentType TEXT, path TEXT);
CREATE TABLE itemAnnotations (itemID INTEGER PRIMARY KEY, parentItemID INT, type INT, authorName TEXT, text TEXT, comment TEXT, color TEXT, pageLabel TEXT, sortIndex TEXT, position TEXT);
CREATE TABLE fulltextItems (itemID INTEGER PRIMARY KEY, indexedPages INT, totalPages INT);
CREATE TABLE deletedItems (itemID INTEGER PRIMARY KEY);
CREATE TABLE deletedCollections (collectionID INTEGER PRIMARY KEY);
INSERT INTO libraries VALUES (1, 'user'), (2, 'group'), (3, 'feed');
INSERT INTO groups VALUES (4242, 2, 'Fictional Lab');
INSERT INTO itemTypes VALUES (1, 'journalArticle'), (2, 'note'), (3, 'attachment'), (4, 'annotation'), (5, 'book');
INSERT INTO creatorTypes VALUES (1, 'author'), (2, 'editor');
`;

const tempDirs: string[] = [];
const databases: DatabaseSync[] = [];

afterEach(() => {
	while (databases.length > 0) databases.pop()!.close();
	while (tempDirs.length > 0) rmSync(tempDirs.pop()!, { recursive: true, force: true });
});

function makeTempDir(prefix: string): string {
	const dir = mkdtempSync(join(tmpdir(), prefix));
	tempDirs.push(dir);
	return dir;
}

function createDatabase(dir: string): DatabaseSync {
	const db = new DatabaseSync(join(dir, "zotero.sqlite"));
	databases.push(db);
	db.exec(SCHEMA);
	return db;
}

function closeDatabase(db: DatabaseSync): void {
	databases.splice(databases.indexOf(db), 1);
	db.close();
}

function addItem(db: DatabaseSync, id: number, key: string, type: number, libraryID = 1): void {
	db.prepare("INSERT INTO items VALUES (?, ?, ?, ?, ?)").run(id, type, "2026-01-02 03:04:05", libraryID, key);
}

function setField(db: DatabaseSync, itemID: number, name: string, value: string): void {
	db.prepare("INSERT OR IGNORE INTO fields (fieldName) VALUES (?)").run(name);
	const { lastInsertRowid } = db.prepare("INSERT INTO itemDataValues (value) VALUES (?)").run(value);
	db.prepare("INSERT INTO itemData SELECT ?, fieldID, ? FROM fields WHERE fieldName = ?").run(
		itemID,
		lastInsertRowid,
		name,
	);
}

function addTag(db: DatabaseSync, itemID: number, name: string): void {
	db.prepare("INSERT OR IGNORE INTO tags (name) VALUES (?)").run(name);
	db.prepare("INSERT INTO itemTags SELECT ?, tagID, 0 FROM tags WHERE name = ?").run(itemID, name);
}

function addAnnotation(
	db: DatabaseSync,
	id: number,
	key: string,
	attachmentID: number,
	values: { type: number; text?: string; comment?: string; pageLabel?: string; position?: string },
): void {
	addItem(db, id, key, 4);
	db.prepare("INSERT INTO itemAnnotations VALUES (?, ?, ?, 'Private Person', ?, ?, '#ffd400', ?, ?, ?)").run(
		id,
		attachmentID,
		values.type,
		values.text ?? null,
		values.comment ?? null,
		values.pageLabel ?? "",
		String(id),
		values.position ?? '{"pageIndex":4}',
	);
}

function seedLibrary(db: DatabaseSync): void {
	addItem(db, 1, "PAPER001", 1);
	setField(db, 1, "title", "검색 증강 생성에서 재순위화의 효과");
	setField(db, 1, "abstractNote", "가상의 초록이다.");
	setField(db, 1, "date", "2025-03-14 March 14, 2025");
	setField(db, 1, "DOI", "10.0000/fictional");
	db.exec(`
		INSERT INTO creators VALUES (1, '가온', '김', 0), (2, '', 'Fictional Lab', 1), (3, 'Ada', 'Example', 0);
		INSERT INTO itemCreators VALUES (1, 1, 1, 0), (1, 2, 1, 1), (2, 3, 2, 0);
		INSERT INTO collections VALUES (1, '학위논문', NULL, 1, 'COLL0001'), (2, '관련 연구', 1, 1, 'COLL0002');
		INSERT INTO collections VALUES (3, 'Discarded', NULL, 1, 'COLL0003'), (4, 'Nested', 3, 1, 'COLL0004');
		INSERT INTO deletedCollections VALUES (3);
		INSERT INTO collectionItems VALUES (2, 1), (4, 1), (4, 2);
	`);
	addTag(db, 1, "to-read");
	addItem(db, 2, "BOOK0001", 5);
	setField(db, 2, "title", "Imaginary Handbook");
	setField(db, 2, "date", "2019-00-00 2019");

	addItem(db, 3, "PDF00001", 3);
	db.exec("INSERT INTO itemAttachments VALUES (3, 1, 'application/pdf', 'storage:paper.pdf')");
	addAnnotation(db, 4, "HIGH0001", 3, {
		type: 1,
		text: "재순위화는 정확도를 높인다",
		comment: "인용할 것",
		pageLabel: "57",
	});
	addAnnotation(db, 5, "UNDER001", 3, { type: 5, text: "second finding" });
	addAnnotation(db, 6, "INK00001", 3, { type: 4 });
	addAnnotation(db, 7, "EPUB0001", 3, { type: 1, text: "reflowable text", position: '{"type":"FragmentSelector"}' });
	addTag(db, 4, "evidence");

	addItem(db, 8, "NOTE0001", 2);
	db.prepare("INSERT INTO itemNotes VALUES (8, 1, ?, ?)").run(
		'<div class="zotero-note znv1"><p>재<b>순위</b>화 &lt;k&gt; &amp;lt; &#44032;</p><ul><li>one</li><li>two</li></ul></div>',
		"읽은 메모",
	);
	addItem(db, 9, "NOTE0002", 2);
	db.exec("INSERT INTO itemNotes VALUES (9, NULL, '<p>lighthouse idea</p>', 'Lighthouse')");
	addItem(db, 10, "ORPHAN01", 3);
	db.exec("INSERT INTO itemAttachments VALUES (10, NULL, 'application/pdf', 'storage:orphan.pdf')");
	addAnnotation(db, 11, "HIGH0002", 10, { type: 1, text: "orphan passage" });

	addItem(db, 20, "TRASH001", 1);
	setField(db, 20, "title", "TRASHED paper");
	addItem(db, 21, "TRASH002", 2);
	db.exec("INSERT INTO itemNotes VALUES (21, 20, '<p>TRASHED child</p>', 'TRASHED')");
	addItem(db, 22, "TRASH003", 3);
	db.exec("INSERT INTO itemAttachments VALUES (22, 1, 'application/pdf', 'storage:TRASHED.pdf')");
	addAnnotation(db, 23, "TRASH004", 22, { type: 1, text: "TRASHED passage" });
	db.exec("INSERT INTO deletedItems VALUES (20), (22)");

	addItem(db, 30, "GROUP001", 1, 2);
	setField(db, 30, "title", "Shared group paper");
	addItem(db, 31, "FEED0001", 1, 3);
	setField(db, 31, "title", "Feed entry");
}

function runExtension(op: string, config: Record<string, unknown>, scratch = makeTempDir("zotero-scratch-")) {
	const result = spawnSync(process.execPath, [join(EXTENSION_DIR, "index.mjs")], {
		input: `${JSON.stringify({ op, config, params: {} })}\n`,
		encoding: "utf8",
		env: { ...process.env, AUTORAG_EXT_SCRATCH: scratch },
		maxBuffer: 64 * 1024 * 1024,
	});
	expect(readdirSync(scratch)).toEqual([]);
	return { response: JSON.parse(result.stdout) as ZoteroResponse, bytes: Buffer.byteLength(result.stdout) };
}

function fetchDocuments(config: Record<string, unknown>): Map<string, ZoteroDocument> {
	const { response } = runExtension("fetch", config);
	expect(response.message).toBeUndefined();
	expect(response.ok).toBe(true);
	return new Map((response.documents ?? []).map((document) => [document.hierarchy.at(-1)!, document]));
}

function addPdf(db: DatabaseSync, id: number, key: string, parentID: number, path = "storage:paper.pdf"): void {
	addItem(db, id, key, 3);
	db.prepare("INSERT INTO itemAttachments VALUES (?, ?, 'application/pdf', ?)").run(id, parentID, path);
}

function writePdfText(zoteroDir: string, key: string, text: string, name = ".zotero-ft-cache"): void {
	mkdirSync(join(zoteroDir, "storage", key), { recursive: true });
	writeFileSync(join(zoteroDir, "storage", key, name), text);
}

function hashFiles(dir: string): Record<string, string> {
	return Object.fromEntries(
		readdirSync(dir, { recursive: true, withFileTypes: true })
			.filter((entry) => entry.isFile())
			.map((entry) => relative(dir, join(entry.parentPath, entry.name)))
			.sort()
			.map((name) => [
				name,
				createHash("sha256")
					.update(readFileSync(join(dir, name)))
					.digest("hex"),
			]),
	);
}

describe("zotero-local extension", () => {
	it("maps papers, notes, and annotations and skips trash, feeds, and groups", () => {
		const zoteroDir = makeTempDir("zotero-data-");
		const db = createDatabase(zoteroDir);
		seedLibrary(db);
		closeDatabase(db);
		const before = hashFiles(zoteroDir);

		const documents = fetchDocuments({ zoteroDir });
		expect([...documents.keys()].sort()).toEqual(
			[
				"PAPER001",
				"BOOK0001",
				"ORPHAN01",
				"NOTE0001",
				"NOTE0002",
				"HIGH0001",
				"UNDER001",
				"EPUB0001",
				"HIGH0002",
			].sort(),
		);
		expect(hashFiles(zoteroDir)).toEqual(before);

		const paper = documents.get("PAPER001")!;
		expect(paper.hierarchy).toEqual(["library", "items", "PAPER001"]);
		expect(paper.title).toBe("검색 증강 생성에서 재순위화의 효과");
		expect(paper.publishedAt).toBe(Date.UTC(2026, 0, 2, 3, 4, 5));
		expect(paper.metadata).toMatchObject({
			kind: "item",
			itemType: "journalArticle",
			creators: ["김가온", "Fictional Lab"],
			collections: ["학위논문 / 관련 연구"],
			tags: ["to-read"],
			year: "2025",
			doi: "10.0000/fictional",
			url: "zotero://select/library/items/PAPER001",
		});
		expect(paper.content).toContain("paper.pdf");
		expect(paper.content).not.toContain("TRASHED");
		expect(documents.get("BOOK0001")!.metadata).toMatchObject({
			creators: ["Ada Example"],
			collections: [],
			year: "2019",
		});
		expect(documents.get("ORPHAN01")!.title).toBe("orphan.pdf");

		const note = documents.get("NOTE0001")!;
		expect(note.hierarchy).toEqual(["library", "items", "PAPER001", "notes", "NOTE0001"]);
		expect(note.content).toContain("재순위화 <k> &lt; 가\n- one\n- two");
		expect(note.metadata).toMatchObject({ kind: "note", tags: ["to-read"], collections: ["학위논문 / 관련 연구"] });
		expect(documents.get("NOTE0002")!.hierarchy).toEqual(["library", "items", "NOTE0002"]);

		const highlight = documents.get("HIGH0001")!;
		expect(highlight.hierarchy).toEqual(["library", "items", "PAPER001", "annotations", "HIGH0001"]);
		expect(highlight.content).toContain("재순위화는 정확도를 높인다");
		expect(highlight.content).toContain("인용할 것");
		expect(highlight.metadata).toMatchObject({
			kind: "annotation",
			annotationType: "highlight",
			page: "57",
			tags: ["evidence", "to-read"],
			url: "zotero://open-pdf/library/items/PDF00001?page=5&annotation=HIGH0001",
		});
		expect(documents.get("UNDER001")!.metadata).toMatchObject({ annotationType: "underline", page: "5" });
		expect(documents.get("EPUB0001")!.metadata.page).toBeUndefined();
		expect(documents.get("HIGH0002")!.hierarchy).toEqual(["library", "items", "ORPHAN01", "annotations", "HIGH0002"]);
		expect(JSON.stringify([...documents.values()])).not.toContain("Private Person");
	});

	it("honors the note, annotation, and group switches", () => {
		const zoteroDir = makeTempDir("zotero-data-");
		seedLibrary(createDatabase(zoteroDir));
		const documents = fetchDocuments({
			zoteroDir,
			includeNotes: false,
			includeAnnotations: false,
			includeGroups: true,
		});
		expect([...documents.keys()].sort()).toEqual(["BOOK0001", "GROUP001", "ORPHAN01", "PAPER001"]);
		expect(documents.get("GROUP001")!.hierarchy).toEqual(["groups", "4242", "items", "GROUP001"]);
		expect(documents.get("GROUP001")!.metadata).toMatchObject({
			library: "Fictional Lab",
			url: "zotero://select/groups/4242/items/GROUP001",
		});
	});

	it("reads uncheckpointed changes while another connection holds an exclusive lock", () => {
		const zoteroDir = makeTempDir("zotero-data-");
		const db = createDatabase(zoteroDir);
		db.exec("PRAGMA locking_mode = EXCLUSIVE; PRAGMA journal_mode = WAL; PRAGMA wal_autocheckpoint = 0;");
		seedLibrary(db);
		expect(() => {
			const other = new DatabaseSync(join(zoteroDir, "zotero.sqlite"), { readOnly: true });
			try {
				other.prepare("SELECT count(*) FROM items").get();
			} finally {
				other.close();
			}
		}).toThrow();
		const before = hashFiles(zoteroDir);
		expect(fetchDocuments({ zoteroDir }).has("PAPER001")).toBe(true);
		expect(hashFiles(zoteroDir)).toEqual(before);
	});

	it("ignores an uncommitted rollback-journal transaction", () => {
		const zoteroDir = makeTempDir("zotero-data-");
		const db = createDatabase(zoteroDir);
		seedLibrary(db);
		db.exec("PRAGMA cache_size = 1; PRAGMA cache_spill = 1; BEGIN IMMEDIATE");
		addItem(db, 50, "UNSAVED1", 1);
		setField(db, 50, "title", "x".repeat(200_000));
		const documents = fetchDocuments({ zoteroDir });
		expect(documents.has("PAPER001")).toBe(true);
		expect(documents.has("UNSAVED1")).toBe(false);
		db.exec("ROLLBACK");
	});

	it("reports missing, corrupt, and unknown databases with distinct reasons", () => {
		const missing = join(makeTempDir("zotero-missing-"), "nowhere");
		const absent = runExtension("healthcheck", { zoteroDir: missing }).response;
		expect(absent).toMatchObject({ ok: false, reason: "not-configured" });
		expect(absent.message).toContain(missing);

		const corruptDir = makeTempDir("zotero-corrupt-");
		writeFileSync(join(corruptDir, "zotero.sqlite"), "not a database ".repeat(500));
		expect(runExtension("fetch", { zoteroDir: corruptDir }).response).toMatchObject({
			ok: false,
			reason: "invalid-data",
		});

		const unknownDir = makeTempDir("zotero-unknown-");
		const db = new DatabaseSync(join(unknownDir, "zotero.sqlite"));
		db.exec("CREATE TABLE something (id INTEGER)");
		db.close();
		const unknown = runExtension("fetch", { zoteroDir: unknownDir }).response;
		expect(unknown).toMatchObject({ ok: false, reason: "invalid-data" });
		expect(unknown.message).toContain("no such table");
	});

	it("indexes the text Zotero extracted from each PDF page and reports PDFs without it", () => {
		const zoteroDir = makeTempDir("zotero-data-");
		const db = createDatabase(zoteroDir);
		seedLibrary(db);
		addPdf(db, 40, "LINKED01", 2, "/nowhere/outside.pdf");
		addPdf(db, 41, "SYNCED01", 2);
		addPdf(db, 42, "SCANNED1", 2);
		addPdf(db, 43, "LONGPDF1", 2);
		db.exec("INSERT INTO fulltextItems VALUES (3, 3, 3), (43, 100, 130)");
		writePdfText(zoteroDir, "PDF00001", "첫 쪽\f\f후보를  서른두 개로 줄이면\r\n\r\n응답이 빨라진다\f");
		writePdfText(zoteroDir, "LINKED01", "copper lantern protocol");
		writePdfText(zoteroDir, "SYNCED01", JSON.stringify({ text: "one\fsynced passage" }), ".zotero-ft-unprocessed");
		writePdfText(zoteroDir, "SCANNED1", "\f \n\f");
		writePdfText(zoteroDir, "LONGPDF1", "word ".repeat(1000));
		writePdfText(zoteroDir, "TRASH003", "TRASHED text");
		const before = hashFiles(zoteroDir);

		const { response } = runExtension("fetch", { zoteroDir });
		expect(hashFiles(zoteroDir)).toEqual(before);
		const pages = new Map(
			response
				.documents!.filter((document) => document.metadata.kind === "fulltext")
				.map((document) => [document.hierarchy.slice(-2).join("/"), document]),
		);
		expect([...pages.keys()].sort()).toEqual([
			"LINKED01/1",
			"LONGPDF1/1",
			"PDF00001/1",
			"PDF00001/3",
			"SYNCED01/1",
			"SYNCED01/2",
		]);
		const page = pages.get("PDF00001/3")!;
		expect(page.hierarchy).toEqual(["library", "items", "PAPER001", "fulltext", "PDF00001", "3"]);
		expect(page.content).toContain("후보를 서른두 개로 줄이면\n응답이 빨라진다");
		expect(page.content).toContain("검색 증강 생성에서 재순위화의 효과");
		expect(page.content).toContain("김가온");
		expect(page.metadata).toMatchObject({
			page: "3",
			year: "2025",
			creators: ["김가온", "Fictional Lab"],
			collections: ["학위논문 / 관련 연구"],
			url: "zotero://open-pdf/library/items/PDF00001?page=3",
		});
		expect(pages.get("SYNCED01/2")!.content).toContain("synced passage");
		const passages = pages.get("LONGPDF1/1")!.content.split("\n\n");
		expect(passages.length).toBeGreaterThan(2);
		for (const passage of passages) {
			expect(passage.length).toBeLessThanOrEqual(2000);
			expect(passage).toContain("Imaginary Handbook");
		}
		expect(passages.join(" ").match(/\bword\b/gu)).toHaveLength(1000);
		expect(response.warnings).toHaveLength(2);
		expect(response.warnings![0]).toMatch(/^2 of 6 /u);
		expect(response.warnings![1]).toMatch(/^1 of 6 /u);

		const withoutText = runExtension("fetch", { zoteroDir, includeFullText: false }).response;
		expect(withoutText.documents!.some((document) => document.metadata.kind === "fulltext")).toBe(false);
		expect(withoutText.warnings).toBeUndefined();
	});

	it("does not follow PDF text that leads outside the data folder", () => {
		const zoteroDir = makeTempDir("zotero-data-");
		const outside = makeTempDir("zotero-outside-");
		const db = createDatabase(zoteroDir);
		addItem(db, 1, "PAPER001", 1);
		for (const [index, key] of ["LINKFILE", "LINKDIR1", "../../XX"].entries()) addPdf(db, 2 + index, key, 1);
		writeFileSync(join(outside, ".zotero-ft-cache"), "OUTSIDE");
		mkdirSync(join(zoteroDir, "storage", "LINKFILE"), { recursive: true });
		symlinkSync(join(outside, ".zotero-ft-cache"), join(zoteroDir, "storage", "LINKFILE", ".zotero-ft-cache"));
		symlinkSync(outside, join(zoteroDir, "storage", "LINKDIR1"));
		const { response } = runExtension("fetch", { zoteroDir });
		expect(response.ok).toBe(true);
		expect(JSON.stringify(response.documents)).not.toContain("OUTSIDE");
		expect(response.warnings).toHaveLength(1);
		expect(response.warnings![0]).toContain("3 of 3");
	});

	it("keeps papers and notes ahead of PDF text and counts the PDFs left out", () => {
		const zoteroDir = makeTempDir("zotero-data-");
		const db = createDatabase(zoteroDir);
		seedLibrary(db);
		for (let index = 0; index < 20; index += 1) {
			const key = `BIGPDF${String(index).padStart(2, "0")}`;
			addPdf(db, 100 + index, key, 2);
			db.prepare("UPDATE items SET dateModified = ? WHERE itemID = ?").run(
				`2026-02-01 00:00:${String(index).padStart(2, "0")}`,
				100 + index,
			);
			writePdfText(zoteroDir, key, "가".repeat(400_000));
		}
		db.exec("UPDATE items SET dateModified = '2020-01-01 00:00:00' WHERE itemID IN (1, 8)");
		const { response, bytes } = runExtension("fetch", { zoteroDir });
		expect(bytes).toBeLessThan(16 * 1024 * 1024);
		const keys = response.documents!.map((document) => document.hierarchy.at(-1));
		expect(keys).toEqual(expect.arrayContaining(["PAPER001", "NOTE0001", "HIGH0001"]));
		const kept = new Set(
			response.documents!.filter((document) => document.metadata.kind === "fulltext").map((d) => d.hierarchy[4]),
		);
		expect(kept.has("BIGPDF19")).toBe(true);
		expect(kept.has("BIGPDF00")).toBe(false);
		expect(response.warnings![0]).toContain(`${20 - kept.size} of 22`);
	});

	it("copies the database while another process keeps appending to its log", async () => {
		const zoteroDir = makeTempDir("zotero-data-");
		const db = createDatabase(zoteroDir);
		seedLibrary(db);
		closeDatabase(db);
		const writer = spawn(
			process.execPath,
			[
				"-e",
				`const { DatabaseSync } = require("node:sqlite");
				const db = new DatabaseSync(process.argv[1]);
				db.exec("PRAGMA journal_mode = WAL; PRAGMA wal_autocheckpoint = 0; PRAGMA synchronous = OFF");
				const insert = db.prepare("INSERT INTO tags (name) VALUES (?)");
				insert.run("first");
				console.log("ready");
				let index = 0;
				setInterval(() => insert.run("tag " + (index += 1)), 1);`,
				join(zoteroDir, "zotero.sqlite"),
			],
			{ stdio: ["ignore", "pipe", "inherit"] },
		);
		try {
			await once(writer.stdout, "data");
			for (let round = 0; round < 3; round += 1) {
				expect(fetchDocuments({ zoteroDir }).has("PAPER001")).toBe(true);
			}
		} finally {
			writer.kill("SIGKILL");
			await once(writer, "exit");
		}
	});

	it("returns no documents for an empty library", () => {
		const zoteroDir = makeTempDir("zotero-data-");
		createDatabase(zoteroDir);
		expect(fetchDocuments({ zoteroDir }).size).toBe(0);
	});

	it("keeps the newest entries within the output limit and warns about the rest", () => {
		const zoteroDir = makeTempDir("zotero-data-");
		const db = createDatabase(zoteroDir);
		db.exec("BEGIN");
		for (let index = 0; index < 60; index += 1) {
			const key = `BIG${String(index).padStart(5, "0")}`;
			addItem(db, 100 + index, key, 1);
			setField(db, 100 + index, "title", key);
			setField(db, 100 + index, "abstractNote", "가".repeat(100_000));
			db.prepare("UPDATE items SET dateModified = ? WHERE itemID = ?").run(
				`2026-01-01 00:00:${String(index).padStart(2, "0")}`,
				100 + index,
			);
		}
		db.exec("COMMIT");
		const { response, bytes } = runExtension("fetch", { zoteroDir });
		expect(bytes).toBeLessThan(16 * 1024 * 1024);
		expect(response.documents!.length).toBeLessThan(60);
		expect(response.documents![0]!.title).toBe("BIG00059");
		expect(response.warnings).toHaveLength(1);
	});

	it("installs, indexes, filters, scopes, and previews through the extension host", async () => {
		const home = makeTempDir("autorag-zotero-home-");
		const workspaceRoot = makeTempDir("autorag-zotero-ws-");
		const zoteroDir = join(makeTempDir("zotero-data-"), "내 Zotero");
		mkdirSync(zoteroDir);
		seedLibrary(createDatabase(zoteroDir));
		writePdfText(
			zoteroDir,
			"PDF00001",
			`intro\f${"filler words\n".repeat(300)}The copper lantern needs nine warm-up queries.`,
		);
		const secrets = createExtensionSecretManager(createMemorySecretStore());
		await installExtensionFromLocal(EXTENSION_DIR, { home });
		configureExtension("zotero-local", { zoteroDir, includeGroups: true }, { home });
		expect((await healthcheckExtension("zotero-local", { home, secrets })).ok).toBe(true);

		const skill = buildExtensionDatasourceSkills({ home, workspaceRoot, secrets }).skills[0]!;
		expect((await skill.index()).ok).toBe(true);
		const [method] = skill.retrievalMethods();
		const keysFor = async (query: string, options: Record<string, unknown>) =>
			(await method!.retrieve(query, { topK: 20, ...options })).map((hit) => hit.source);

		const highlights = await keysFor("재순위화는 정확도를", { filters: { kind: ["annotation"] } });
		expect(highlights[0]).toBe("/zotero-local/default/chunks/library-items-PAPER001-annotations-HIGH0001");
		expect(await keysFor("재순위화", { filters: { tag: ["evidence"] } })).toHaveLength(1);
		expect((await keysFor("재순위화", { filters: { collection: ["관련 연구"] } })).length).toBeGreaterThan(0);
		expect(await keysFor("handbook", { filters: { creator: ["김가온"] } })).toEqual([]);
		expect(await keysFor("handbook", { filters: { year: ["2019"] } })).toHaveLength(1);
		const shared = await keysFor("paper", { scope: "/zotero-local/default/groups/4242" });
		expect(shared).toHaveLength(1);
		expect(shared[0]).toContain("GROUP001");

		const passages = await keysFor("copper lantern warm-up", { filters: { kind: ["fulltext"] } });
		expect(passages[0]).toMatch(
			/^\/zotero-local\/default\/chunks\/library-items-PAPER001-fulltext-PDF00001-2-p\d+$/u,
		);
		expect(await skill.preview!(passages[0]!)).toMatchObject({
			url: "zotero://open-pdf/library/items/PDF00001?page=2",
		});

		const filters = await skill.searchFilters!();
		expect(filters.find((filter) => filter.name === "library")!.values!.map((value) => value.id)).toEqual([
			"/zotero-local/default/chunks/library-*",
			"/zotero-local/default/chunks/groups-4242-*",
		]);
		const engine = new RetrievalEngine({});
		engine.registerMany(skill.retrievalMethods());
		for (const { id } of filters.find((filter) => filter.name === "library")!.values!) {
			const scoped = await engine.retrieve("paper", { topK: 20, scope: id });
			expect(scoped.results.length).toBeGreaterThan(0);
			expect(scoped.results.every((hit) => hit.source.startsWith(id.slice(0, -1)))).toBe(true);
		}
		expect(await skill.preview!(highlights[0]!)).toMatchObject({
			kind: "web",
			url: "zotero://open-pdf/library/items/PDF00001?page=5&annotation=HIGH0001",
		});
		for (const source of ["chunks/library-items-PAPER001-p2", "library/items/PAPER001"]) {
			expect(await skill.preview!(`/zotero-local/default/${source}`)).toMatchObject({
				url: "zotero://select/library/items/PAPER001",
			});
		}
		expect(await skill.preview!("/zotero-local/default/library/items/MISSING1")).toBeNull();
	});
});
