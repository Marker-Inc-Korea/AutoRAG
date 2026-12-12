import { createHash } from "node:crypto";
import { chmodSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { gzipSync } from "node:zlib";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
	AppleNotesConnector,
	AppleNotesSkill,
	decodeNoteBody,
	defaultAppleNotesDatabasePath,
} from "../../../src/datasource/skills/apple-notes/index.ts";
import { buildDatasourceSkills } from "../../../src/datasource/skills/factory.ts";
import type { Embedder } from "../../../src/embedding/embedder.ts";
import { withPlatform } from "../../helpers/platform.ts";

const CORE_DATA_EPOCH_OFFSET_SECONDS = 978_307_200;
const TRASH_FOLDER_TYPE = 1;

const workspaces: string[] = [];

afterEach(() => {
	vi.unstubAllEnvs();
	for (const dir of workspaces.splice(0)) {
		try {
			chmodSync(join(dir, "NoteStore.sqlite"), 0o644);
		} catch {}
		rmSync(dir, { recursive: true, force: true });
	}
});

function tempWorkspace(): string {
	const dir = mkdtempSync(join(tmpdir(), "autorag-apple-notes-test-"));
	workspaces.push(dir);
	return dir;
}

function varint(value: number): number[] {
	const bytes: number[] = [];
	let rest = value;
	while (rest >= 0x80) {
		bytes.push((rest % 0x80) | 0x80);
		rest = Math.floor(rest / 0x80);
	}
	bytes.push(rest);
	return bytes;
}

function lengthDelimited(field: number, payload: Uint8Array): Uint8Array {
	return Uint8Array.from([...varint(field * 8 + 2), ...varint(payload.length), ...payload]);
}

function varintField(field: number, value: number): Uint8Array {
	return Uint8Array.from([...varint(field * 8), ...varint(value)]);
}

function concat(...parts: readonly Uint8Array[]): Uint8Array {
	return Uint8Array.from(parts.flatMap((part) => [...part]));
}

function noteBody(text: string): Uint8Array {
	const note = concat(varintField(1, 7), lengthDelimited(2, Buffer.from(text, "utf8")), varintField(5, 1));
	const document = concat(varintField(1, 0), varintField(2, 0), lengthDelimited(3, note));
	return gzipSync(concat(varintField(1, 0), lengthDelimited(2, document)));
}

interface FakeNote {
	readonly pk: number;
	readonly id: string;
	readonly title?: string;
	readonly text?: string;
	readonly body?: Uint8Array | null;
	readonly modified: number;
	readonly folder: number;
	readonly locked?: boolean;
	readonly markedForDeletion?: boolean;
}

interface FakeFolder {
	readonly pk: number;
	readonly title: string;
	readonly parent?: number;
	readonly type?: number;
}

const FOLDERS: readonly FakeFolder[] = [
	{ pk: 100, title: "업무" },
	{ pk: 101, title: "회의", parent: 100 },
	{ pk: 102, title: "Recently Deleted", type: TRASH_FOLDER_TYPE },
];

const NOTES: readonly FakeNote[] = [
	{
		pk: 1,
		id: "NOTE-A",
		title: "주간 회의록",
		text: "주간 회의록\n출시일은 12월 18일로 확정￼",
		modified: 800_000_000,
		folder: 101,
	},
	{ pk: 2, id: "NOTE-B", title: "장보기", text: "장보기\n우유, 계란", modified: 800_000_100, folder: 100 },
	{
		pk: 3,
		id: "NOTE-LOCKED",
		title: "비밀",
		body: Uint8Array.from([0x62, 0x70]),
		modified: 1,
		folder: 100,
		locked: true,
	},
	{ pk: 4, id: "NOTE-TRASH", title: "지운 메모", text: "지운 메모\n출시일 옛 값", modified: 2, folder: 102 },
	{
		pk: 5,
		id: "NOTE-MARKED",
		title: "삭제 표시",
		text: "삭제 표시",
		modified: 3,
		folder: 100,
		markedForDeletion: true,
	},
	{ pk: 6, id: "NOTE-NOBODY", title: "", body: null, modified: 4, folder: 100 },
];

function writeNoteStore(path: string, notes: readonly FakeNote[], folders: readonly FakeFolder[] = FOLDERS): void {
	const db = new DatabaseSync(path);
	db.exec(`create table ZICCLOUDSYNCINGOBJECT (
		Z_PK integer primary key, ZIDENTIFIER varchar, ZTITLE1 varchar, ZTITLE2 varchar, ZMODIFICATIONDATE1 timestamp,
		ZISPASSWORDPROTECTED integer, ZMARKEDFORDELETION integer, ZFOLDER integer, ZFOLDERTYPE integer,
		ZPARENT integer, ZNOTEDATA integer)`);
	db.exec("create table ZICNOTEDATA (Z_PK integer primary key, ZNOTE integer, ZDATA blob)");
	const folderInsert = db.prepare(
		"insert into ZICCLOUDSYNCINGOBJECT (Z_PK, ZTITLE2, ZPARENT, ZFOLDERTYPE, ZMARKEDFORDELETION) values (?, ?, ?, ?, 0)",
	);
	for (const folder of folders) folderInsert.run(folder.pk, folder.title, folder.parent ?? null, folder.type ?? 0);
	insertNotes(db, notes);
	db.close();
}

function insertNotes(db: DatabaseSync, notes: readonly FakeNote[]): void {
	const noteInsert = db.prepare(
		`insert into ZICCLOUDSYNCINGOBJECT (Z_PK, ZIDENTIFIER, ZTITLE1, ZMODIFICATIONDATE1, ZISPASSWORDPROTECTED,
		ZMARKEDFORDELETION, ZFOLDER, ZNOTEDATA) values (?, ?, ?, ?, ?, ?, ?, ?)`,
	);
	const bodyInsert = db.prepare("insert into ZICNOTEDATA (Z_PK, ZNOTE, ZDATA) values (?, ?, ?)");
	for (const note of notes) {
		const dataPk = 1000 + note.pk;
		noteInsert.run(
			note.pk,
			note.id,
			note.title ?? null,
			note.modified,
			note.locked === true ? 1 : 0,
			note.markedForDeletion === true ? 1 : 0,
			note.folder,
			dataPk,
		);
		const body = note.body !== undefined ? note.body : noteBody(note.text ?? "");
		bodyInsert.run(dataPk, note.pk, body);
	}
}

function noteStore(notes: readonly FakeNote[] = NOTES): { dir: string; databasePath: string; statePath: string } {
	const dir = tempWorkspace();
	const databasePath = join(dir, "NoteStore.sqlite");
	writeNoteStore(databasePath, notes);
	return { dir, databasePath, statePath: join(dir, "state.json") };
}

function rewriteNoteStore(databasePath: string, notes: readonly FakeNote[]): void {
	rmSync(databasePath, { force: true });
	writeNoteStore(databasePath, notes);
}

function sha256(path: string): string {
	return createHash("sha256").update(readFileSync(path)).digest("hex");
}

describe("decodeNoteBody", () => {
	it("extracts the note text from the gzipped protobuf and drops attachment placeholders", () => {
		expect(decodeNoteBody(noteBody("제목\n본문￼ 끝"))).toEqual({ ok: true, text: "제목\n본문 끝" });
	});

	it("separates a body it cannot decode from a note that has no text", () => {
		expect(decodeNoteBody(Uint8Array.from([0x62, 0x70, 0x6c]))).toEqual({ ok: false, reason: "undecodable" });
		expect(decodeNoteBody(gzipSync(Uint8Array.from([0x12, 0x7f, 0x01])))).toEqual({
			ok: false,
			reason: "undecodable",
		});
		expect(decodeNoteBody(gzipSync(varintField(1, 3)))).toEqual({ ok: false, reason: "undecodable" });
		expect(decodeNoteBody(noteBody("￼"))).toEqual({ ok: false, reason: "no-text" });
	});
});

describe("AppleNotesConnector", () => {
	it("maps readable notes to documents with folder hierarchy and Core Data timestamps", async () => {
		const { databasePath, statePath } = noteStore();
		const result = await new AppleNotesConnector({ databasePath, statePath }).fetch();
		expect(result.ok).toBe(true);
		if (!result.ok) return;
		expect(result.documents.map((document) => document.docId).sort()).toEqual(["NOTE-A", "NOTE-B"]);
		const meeting = result.documents.find((document) => document.docId === "NOTE-A");
		expect(meeting).toMatchObject({
			title: "주간 회의록",
			content: "주간 회의록\n출시일은 12월 18일로 확정",
			hierarchy: ["folders", "업무", "회의"],
			publishedAt: (800_000_000 + CORE_DATA_EPOCH_OFFSET_SECONDS) * 1000,
			metadata: { noteId: "NOTE-A", folder: "업무/회의" },
		});
		expect(result.changed).toBe(true);
		expect(result.deletedDocIds).toEqual([]);
	});

	it("never indexes locked, trashed, deletion-marked, or body-less notes and reports the unreadable ones", async () => {
		const { databasePath } = noteStore();
		const result = await new AppleNotesConnector({ databasePath }).fetch();
		expect(result.ok).toBe(true);
		if (!result.ok) return;
		const ids = result.documents.map((document) => document.docId);
		for (const excluded of ["NOTE-LOCKED", "NOTE-TRASH", "NOTE-MARKED", "NOTE-NOBODY"]) {
			expect(ids).not.toContain(excluded);
		}
		expect(result.warnings).toHaveLength(2);
	});

	it.skipIf(process.platform === "win32")(
		"reads a note that is only in the write-ahead log and leaves the live database files untouched",
		async () => {
			const { databasePath } = noteStore([]);
			const liveFiles = [databasePath, `${databasePath}-wal`, `${databasePath}-shm`];
			const writer = new DatabaseSync(databasePath);
			try {
				writer.exec("pragma journal_mode = wal");
				insertNotes(writer, NOTES.slice(0, 1));
				const before = liveFiles.map(sha256);
				const result = await new AppleNotesConnector({ databasePath }).fetch();
				expect(result.ok).toBe(true);
				if (!result.ok) return;
				expect(result.documents.map((document) => document.docId)).toEqual(["NOTE-A"]);
				expect(liveFiles.map(sha256)).toEqual(before);
			} finally {
				writer.close();
			}
		},
	);

	it("re-reads only notes whose modification date changed and reports removed notes", async () => {
		const { databasePath, statePath } = noteStore();
		const connector = new AppleNotesConnector({ databasePath, statePath });
		await connector.fetch();

		const unchanged = await connector.fetch();
		expect(unchanged).toMatchObject({ ok: true, changed: false, documents: [], deletedDocIds: [] });

		const [meeting, shopping] = NOTES;
		rewriteNoteStore(databasePath, [
			{ ...meeting!, text: "주간 회의록\n출시일은 12월 30일로 변경", modified: 800_000_500 },
			...NOTES.slice(2),
		]);
		const edited = await connector.fetch();
		expect(edited.ok).toBe(true);
		if (!edited.ok) return;
		expect(edited.documents.map((document) => document.docId)).toEqual(["NOTE-A"]);
		expect(edited.documents[0]?.content).toBe("주간 회의록\n출시일은 12월 30일로 변경");
		expect(edited.deletedDocIds).toEqual([shopping!.id]);
	});

	it("drops a note from the index when its text is emptied", async () => {
		const { databasePath, statePath } = noteStore();
		const connector = new AppleNotesConnector({ databasePath, statePath });
		await connector.fetch();
		const [meeting, ...rest] = NOTES;
		rewriteNoteStore(databasePath, [{ ...meeting!, text: "￼", modified: 800_000_900 }, ...rest]);
		const result = await connector.fetch();
		expect(result).toMatchObject({ ok: true, changed: true, documents: [], deletedDocIds: ["NOTE-A"] });
	});

	it("keeps an indexed note and warns when its body stops decoding", async () => {
		const { databasePath, statePath } = noteStore();
		const connector = new AppleNotesConnector({ databasePath, statePath });
		await connector.fetch();
		const [meeting, ...rest] = NOTES;
		rewriteNoteStore(databasePath, [
			{ ...meeting!, body: gzipSync(varintField(1, 3)), modified: 800_000_900 },
			...rest,
		]);
		const result = await connector.fetch();
		expect(result).toMatchObject({ ok: true, changed: false, documents: [], deletedDocIds: [] });
		if (!result.ok) return;
		expect(result.warnings).toHaveLength(3);
	});

	it("re-reads a note that moved to another folder without a new modification date", async () => {
		const { databasePath, statePath } = noteStore();
		const connector = new AppleNotesConnector({ databasePath, statePath });
		await connector.fetch();
		const [meeting, ...rest] = NOTES;
		rewriteNoteStore(databasePath, [{ ...meeting!, folder: 100 }, ...rest]);
		const result = await connector.fetch();
		expect(result.ok).toBe(true);
		if (!result.ok) return;
		expect(result.documents.map((document) => [document.docId, document.hierarchy])).toEqual([
			["NOTE-A", ["folders", "업무"]],
		]);
	});

	it.skipIf(process.platform === "win32")(
		"returns a failure instead of throwing when the snapshot directory cannot be created",
		async () => {
			const { dir, databasePath } = noteStore();
			vi.stubEnv("TMPDIR", join(dir, "missing-tmp"));
			expect(await new AppleNotesConnector({ databasePath }).fetch()).toMatchObject({
				ok: false,
				reason: "unavailable",
			});
		},
	);

	it("reports a missing database as unavailable with the real path", async () => {
		const databasePath = join(tempWorkspace(), "missing", "NoteStore.sqlite");
		const result = await new AppleNotesConnector({ databasePath }).fetch();
		expect(result).toMatchObject({ ok: false, reason: "unavailable" });
		if (result.ok) return;
		expect(result.message).toContain(databasePath);
	});

	it.skipIf(process.platform === "win32" || process.getuid?.() === 0)(
		"maps an unreadable database to a permission failure",
		async () => {
			const { databasePath } = noteStore();
			chmodSync(databasePath, 0o000);
			const result = await new AppleNotesConnector({ databasePath }).fetch();
			expect(result).toMatchObject({ ok: false, reason: "permission" });
		},
	);

	it("rejects a database without the Notes tables as invalid data", async () => {
		const databasePath = join(tempWorkspace(), "NoteStore.sqlite");
		const db = new DatabaseSync(databasePath);
		db.exec("create table unrelated (id integer)");
		db.close();
		expect(await new AppleNotesConnector({ databasePath }).fetch()).toMatchObject({
			ok: false,
			reason: "invalid-data",
			message: expect.stringContaining(databasePath),
		});
	});

	it("defaults to the Notes group container under the user's home", () => {
		expect(defaultAppleNotesDatabasePath("/Users/someone")).toBe(
			join("/Users/someone", "Library", "Group Containers", "group.com.apple.notes", "NoteStore.sqlite"),
		);
	});
});

function stubEmbedder(): Embedder {
	return {
		identity: async () => ({ provider: "stub", model: "stub-model", dimension: 3 }),
		async embed(texts: readonly string[]): Promise<readonly (readonly number[])[]> {
			return texts.map((text) => [text.includes("출시") ? 1 : 0, text.includes("우유") ? 1 : 0, 0.1]);
		},
	};
}

describe("AppleNotesSkill", () => {
	function skillFor(semantic?: { embedder: Embedder }) {
		const { dir, databasePath } = noteStore();
		return new AppleNotesSkill({
			workspaceRoot: dir,
			connectorOptions: { databasePath },
			semantic: semantic ?? { enabled: false },
		});
	}

	it("indexes notes and retrieves them lexically with opaque, fragment-free sources", async () => {
		const skill = skillFor();
		const result = await skill.index();
		expect(result).toMatchObject({ ok: true, chunkCount: 2 });
		const lexical = skill.retrievalMethods().find((method) => method.describe().name === "apple-notes-lexical");
		expect(lexical).toBeDefined();
		const hits = await lexical!.retrieve("출시일은", { topK: 5 });
		expect(hits.length).toBeGreaterThan(0);
		expect(hits[0]?.source).toBe("/apple-notes/default/chunks/NOTE-A");
		for (const hit of hits) expect(hit.source.includes("#")).toBe(false);
	});

	it("keeps chunks on a no-op reindex and drops deleted notes", async () => {
		const { dir, databasePath } = noteStore();
		const skill = new AppleNotesSkill({
			workspaceRoot: dir,
			connectorOptions: { databasePath },
			semantic: { enabled: false },
		});
		expect(await skill.index()).toMatchObject({ ok: true, chunkCount: 2 });
		expect(await skill.index()).toMatchObject({ ok: true, chunkCount: 2 });

		rewriteNoteStore(databasePath, NOTES.slice(1));
		expect(await skill.index()).toMatchObject({ ok: true, chunkCount: 1 });
		const lexical = skill.retrievalMethods().find((method) => method.describe().name === "apple-notes-lexical");
		expect(await lexical!.retrieve("출시일은", { topK: 5 })).toEqual([]);
	});

	it("narrows retrieval by scope", async () => {
		const skill = skillFor();
		await skill.index();
		const lexical = skill.retrievalMethods().find((method) => method.describe().name === "apple-notes-lexical");
		expect(await lexical!.retrieve("출시일은", { topK: 5, scope: "/other-datasource" })).toEqual([]);
		expect(await lexical!.retrieve("출시일은", { topK: 5, scope: "/apple-notes" })).not.toEqual([]);
	});

	it("adds a semantic method that ranks by meaning when an embedder is configured", async () => {
		const skill = skillFor({ embedder: stubEmbedder() });
		await skill.index();
		const semantic = skill.retrievalMethods().find((method) => method.describe().name === "apple-notes-semantic");
		expect(semantic?.describe().type).toBe("vector");
		const hits = await semantic!.retrieve("우유 샀나", { topK: 1 });
		expect(hits[0]?.source).toBe("/apple-notes/default/chunks/NOTE-B");
	});

	it("degrades with a semantic-unavailable diagnostic when embedding fails", async () => {
		const failing: Embedder = {
			identity: async () => ({ provider: "stub", model: "stub-model", dimension: 3 }),
			async embed() {
				throw new Error("gateway down");
			},
		};
		const skill = skillFor({ embedder: failing });
		const result = await skill.index();
		expect(result).toMatchObject({ ok: true, chunkCount: 2 });
		expect(result.diagnostics.some((diagnostic) => diagnostic.message.includes("semantic-unavailable"))).toBe(true);
		const semantic = skill.retrievalMethods().find((method) => method.describe().name === "apple-notes-semantic");
		expect(await semantic!.retrieve("anything", { topK: 5 })).toEqual([]);
	});

	it("surfaces a permission failure as a non-throwing datasource diagnostic", async () => {
		const skill = new AppleNotesSkill({
			semantic: { enabled: false },
			connector: {
				fetch: async () => ({ ok: false as const, reason: "permission" as const, message: "EPERM" }),
			} as unknown as AppleNotesConnector,
		});
		const result = await skill.index();
		expect(result.ok).toBe(false);
		if (result.ok) return;
		expect(result.diagnostics.map((diagnostic) => diagnostic.code)).toContain("datasource-permission-denied");
	});
});

describe("apple-notes factory wiring", () => {
	it("builds apple-notes on darwin with lexical and semantic methods", () => {
		const embedder = stubEmbedder();
		const { skills, unknown } = withPlatform("darwin", () =>
			buildDatasourceSkills({ "apple-notes": { connector: { databasePath: "/tmp/NoteStore.sqlite" } } }, "/ws", {
				embedder,
			}),
		);
		expect(unknown).toEqual([]);
		expect(skills.map((skill) => skill.describe().name)).toEqual(["apple-notes"]);
		expect(skills[0]?.retrievalMethods().map((method) => method.describe().type)).toEqual(["bm25", "vector"]);
	});

	it("stays lexical-only when connector.semantic is false", () => {
		const { skills } = withPlatform("darwin", () =>
			buildDatasourceSkills({ "apple-notes": { connector: { semantic: false } } }, "/ws", {
				embedder: stubEmbedder(),
			}),
		);
		expect(skills[0]?.retrievalMethods().map((method) => method.describe().type)).toEqual(["bm25"]);
	});

	it.each(["linux", "win32"] as const)("does not build apple-notes on %s", (platform) => {
		const { skills, unknown } = withPlatform(platform, () => buildDatasourceSkills({ "apple-notes": {} }, "/ws"));
		expect(skills).toEqual([]);
		expect(unknown).toEqual(["apple-notes"]);
	});
});
