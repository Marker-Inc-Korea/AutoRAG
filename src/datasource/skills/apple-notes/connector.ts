import {
	constants,
	copyFileSync,
	existsSync,
	mkdirSync,
	mkdtempSync,
	readFileSync,
	rmSync,
	writeFileSync,
} from "node:fs";
import { homedir, tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { ConnectorDocument, ConnectorFetchResult, DatasourceConnector } from "../../connector.ts";
import { decodeNoteBody } from "./note-body.ts";

export interface AppleNotesConnectorOptions {
	readonly databasePath?: string;
	readonly statePath?: string;
}

const CORE_DATA_EPOCH_OFFSET_SECONDS = 978_307_200;
const TRASH_FOLDER_TYPE = 1;
const STATE_VERSION = 1;
const NOTE_TABLE = "ZICCLOUDSYNCINGOBJECT";
const BODY_TABLE = "ZICNOTEDATA";
const NOTE_ROWS_SQL = `select n.ZIDENTIFIER as identifier, n.ZTITLE1 as title, n.ZMODIFICATIONDATE1 as modified,
	n.ZISPASSWORDPROTECTED as locked, n.ZMARKEDFORDELETION as markedForDeletion, n.ZFOLDER as folderPk,
	f.ZFOLDERTYPE as folderType, n.ZNOTEDATA as bodyPk, length(d.ZDATA) as bodyLength
	from ${NOTE_TABLE} n
	left join ${BODY_TABLE} d on d.Z_PK = n.ZNOTEDATA
	left join ${NOTE_TABLE} f on f.Z_PK = n.ZFOLDER
	where n.ZNOTEDATA is not null and n.ZIDENTIFIER is not null`;
const NOTE_BODY_SQL = `select ZDATA as body from ${BODY_TABLE} where Z_PK = ?`;
const FOLDER_ROWS_SQL = `select Z_PK as pk, ZTITLE2 as title, ZPARENT as parent
	from ${NOTE_TABLE} where ZTITLE2 is not null`;

export function defaultAppleNotesDatabasePath(home: string = homedir()): string {
	return join(home, "Library", "Group Containers", "group.com.apple.notes", "NoteStore.sqlite");
}

interface NoteRow {
	readonly identifier: string;
	readonly title: string | null;
	readonly modified: number | null;
	readonly locked: number | null;
	readonly markedForDeletion: number | null;
	readonly folderPk: number | null;
	readonly folderType: number | null;
	readonly bodyPk: number;
	readonly bodyLength: number | null;
}

interface FolderRow {
	readonly pk: number;
	readonly title: string;
	readonly parent: number | null;
}

interface NotesSyncState {
	readonly version: number;
	readonly notes: Record<string, string>;
}

interface SkipCounts {
	locked: number;
	noBody: number;
	undecodable: number;
}

export class AppleNotesConnector implements DatasourceConnector {
	private readonly options: AppleNotesConnectorOptions;

	constructor(options: AppleNotesConnectorOptions = {}) {
		this.options = options;
	}

	async fetch(): Promise<ConnectorFetchResult> {
		const databasePath = this.options.databasePath ?? defaultAppleNotesDatabasePath();
		let snapshotDir: string | undefined;
		try {
			snapshotDir = mkdtempSync(join(tmpdir(), "autorag-apple-notes-"));
			const snapshotPath = join(snapshotDir, "NoteStore.sqlite");
			copyFileSync(databasePath, snapshotPath, constants.COPYFILE_FICLONE);
			if (existsSync(`${databasePath}-wal`)) {
				copyFileSync(`${databasePath}-wal`, `${snapshotPath}-wal`, constants.COPYFILE_FICLONE);
			}
			return this.readSnapshot(snapshotPath, databasePath);
		} catch (error) {
			const code = (error as NodeJS.ErrnoException).code;
			const denied = code === "EPERM" || code === "EACCES";
			return {
				ok: false,
				reason: denied ? "permission" : "unavailable",
				message: `cannot read Apple Notes database ${databasePath}: ${errorText(error)}${
					denied ? " (grant Full Disk Access to the app running AutoRAG)" : ""
				}`,
			};
		} finally {
			if (snapshotDir !== undefined) rmSync(snapshotDir, { recursive: true, force: true });
		}
	}

	private readSnapshot(snapshotPath: string, databasePath: string): ConnectorFetchResult {
		let db: DatabaseSync | undefined;
		try {
			db = new DatabaseSync(snapshotPath, { readOnly: true });
			return this.toFetchResult(db);
		} catch (error) {
			return {
				ok: false,
				reason: "invalid-data",
				message: `cannot read Apple Notes database ${databasePath}: ${errorText(error)}`,
			};
		} finally {
			db?.close();
		}
	}

	private toFetchResult(db: DatabaseSync): ConnectorFetchResult {
		const folders = readFolderPaths(db);
		const rows = db.prepare(NOTE_ROWS_SQL).all() as unknown as NoteRow[];
		const readBody = db.prepare(NOTE_BODY_SQL);
		const previous = this.loadState();
		const listed = new Map<string, string>();
		const documents: ConnectorDocument[] = [];
		const emptied: string[] = [];
		const skipped: SkipCounts = { locked: 0, noBody: 0, undecodable: 0 };
		for (const row of rows) {
			if (row.markedForDeletion === 1 || row.folderType === TRASH_FOLDER_TYPE) continue;
			if (row.locked === 1) {
				skipped.locked += 1;
				continue;
			}
			if (row.bodyLength === null || row.bodyLength === 0) {
				skipped.noBody += 1;
				continue;
			}
			const noteId = row.identifier;
			const folderPath = row.folderPk === null ? [] : (folders.get(row.folderPk) ?? []);
			const signature = `${row.modified}:${folderPath.join("/")}`;
			const known = previous.notes[noteId];
			if (known === signature) {
				listed.set(noteId, signature);
				continue;
			}
			const body = decodeNoteBody((readBody.get(row.bodyPk) as { body: Uint8Array }).body);
			if (body.ok) {
				listed.set(noteId, signature);
				documents.push(toDocument(row, body.text, folderPath));
			} else if (body.reason === "no-text") {
				listed.set(noteId, signature);
				if (known !== undefined) emptied.push(noteId);
			} else {
				skipped.undecodable += 1;
				if (known !== undefined) listed.set(noteId, known);
			}
		}
		const deletedDocIds = [...Object.keys(previous.notes).filter((id) => !listed.has(id)), ...emptied];
		this.saveState({ version: STATE_VERSION, notes: Object.fromEntries(listed) });
		const warnings = skipWarnings(skipped);
		return {
			ok: true,
			documents,
			changed: documents.length > 0 || deletedDocIds.length > 0,
			deletedDocIds,
			...(warnings.length > 0 ? { warnings } : {}),
		};
	}

	private loadState(): NotesSyncState {
		const statePath = this.options.statePath;
		if (statePath === undefined || !existsSync(statePath)) return { version: STATE_VERSION, notes: {} };
		try {
			const parsed = JSON.parse(readFileSync(statePath, "utf8")) as NotesSyncState;
			if (parsed.version !== STATE_VERSION || typeof parsed.notes !== "object" || parsed.notes === null) {
				return { version: STATE_VERSION, notes: {} };
			}
			return parsed;
		} catch {
			return { version: STATE_VERSION, notes: {} };
		}
	}

	private saveState(state: NotesSyncState): void {
		const statePath = this.options.statePath;
		if (statePath === undefined) return;
		try {
			mkdirSync(dirname(statePath), { recursive: true });
			writeFileSync(statePath, `${JSON.stringify(state)}\n`, "utf8");
		} catch {}
	}
}

function readFolderPaths(db: DatabaseSync): ReadonlyMap<number, readonly string[]> {
	const rows = db.prepare(FOLDER_ROWS_SQL).all() as unknown as FolderRow[];
	const byPk = new Map(rows.map((row) => [row.pk, row]));
	const paths = new Map<number, readonly string[]>();
	for (const row of rows) {
		const path: string[] = [];
		const visited = new Set<number>();
		let current: FolderRow | undefined = row;
		while (current !== undefined && !visited.has(current.pk)) {
			visited.add(current.pk);
			if (current.title.length > 0) path.unshift(current.title);
			current = current.parent === null ? undefined : byPk.get(current.parent);
		}
		paths.set(row.pk, path);
	}
	return paths;
}

function toDocument(row: NoteRow, text: string, folderPath: readonly string[]): ConnectorDocument {
	const title = row.title?.trim() ?? "";
	const modifiedAt =
		row.modified !== null && row.modified > 0
			? Math.round((row.modified + CORE_DATA_EPOCH_OFFSET_SECONDS) * 1000)
			: undefined;
	return {
		docId: row.identifier,
		hierarchy: ["folders", ...folderPath],
		...(title.length > 0 ? { title } : {}),
		content: text,
		...(modifiedAt !== undefined ? { publishedAt: modifiedAt } : {}),
		metadata: {
			noteId: row.identifier,
			...(folderPath.length > 0 ? { folder: folderPath.join("/") } : {}),
		},
	};
}

function skipWarnings(skipped: SkipCounts): string[] {
	const warnings: string[] = [];
	if (skipped.locked > 0) warnings.push(`skipped ${skipped.locked} locked note(s); locked notes are never read`);
	if (skipped.noBody > 0) {
		warnings.push(`skipped ${skipped.noBody} note(s) with no body in the local Notes database`);
	}
	if (skipped.undecodable > 0) {
		warnings.push(`skipped ${skipped.undecodable} note(s) whose body format could not be decoded`);
	}
	return warnings;
}

function errorText(error: unknown): string {
	return error instanceof Error ? error.message : String(error);
}
