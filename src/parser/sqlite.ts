import { closeSync, copyFileSync, mkdtempSync, openSync, readSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { toImmutableSqliteUri } from "../sqlite-uri.ts";
import { ParseError, SourceBusyError } from "./errors.ts";
import { estimateLineTokens, MAX_HEADER_TOKENS, MAX_LINE_TOKENS } from "./spreadsheet-render.ts";
import { normalizeMarkdown } from "./text.ts";
import { type ParseDiagnostic, type ParseInput, type ParseOutput, Parser } from "./types.ts";

export const SQLITE_EXTENSIONS = [".sqlite", ".sqlite3", ".db"] as const;

const SQLITE_MAGIC = Buffer.from("SQLite format 3\0", "latin1");
const ACTIVE_JOURNAL_MAGIC = Buffer.from("d9d505f920a163d7", "hex");
const DATABASE_HEADER_BYTES = 100;
const WAL_HEADER_BYTES = 32;
const WAL_SNAPSHOT_ATTEMPTS = 3;
const COLUMN_SEPARATOR_TOKENS = 2;
const ROWID_ALIASES = ["rowid", "_rowid_", "oid"] as const;
const VIRTUAL_TABLE_COLUMN = 1;
const VIRTUAL_GENERATED_COLUMN = 2;

export interface SqliteParserOptions {
	readonly maxTables?: number;
	readonly maxColumns?: number;
	readonly maxNameChars?: number;
	readonly maxRowsPerTable?: number;
	readonly maxCellChars?: number;
	readonly maxCountedRows?: number;
	readonly maxTableRowChars?: number;
	readonly maxChars?: number;
	readonly maxSnapshotBytes?: number;
}

const DEFAULT_LIMITS: Required<SqliteParserOptions> = {
	maxTables: 200,
	maxColumns: 100,
	maxNameChars: 100,
	maxRowsPerTable: 500,
	maxCellChars: 300,
	maxCountedRows: 1_000_000,
	maxTableRowChars: 64_000,
	maxChars: 512_000,
	maxSnapshotBytes: 50 * 1024 * 1024,
};

interface OpenedDatabase {
	readonly db: DatabaseSync;
	assertUnchanged(): void;
	close(): void;
}

interface TableSection {
	readonly table: TableEntry;
	readonly columns: TableColumns;
	readonly schema: string;
	readonly total: number | undefined;
	readonly previewed: readonly TableColumn[];
}

interface TableEntry {
	readonly name: string;
	readonly hasRowid: boolean;
}

interface TableColumn {
	readonly name: string;
	readonly type: string;
	readonly primaryKey: boolean;
	readonly generated: boolean;
	readonly references?: string;
}

interface Bounded<T> {
	readonly items: readonly T[];
	readonly truncated: boolean;
}

interface TableColumns extends Bounded<TableColumn> {
	readonly rowidAlias: string | undefined;
}

export class SqliteParser extends Parser {
	readonly name = "sqlite";
	readonly extensions = SQLITE_EXTENSIONS;
	override readonly readsBytes = false;
	override readonly previewOnly = true;
	readonly #limits: Required<SqliteParserOptions>;

	constructor(options: SqliteParserOptions = {}) {
		super();
		this.#limits = { ...DEFAULT_LIMITS, ...options };
	}

	async parse(input: ParseInput): Promise<ParseOutput> {
		let opened: OpenedDatabase | undefined;
		try {
			if (!readHeader(input).subarray(0, SQLITE_MAGIC.length).equals(SQLITE_MAGIC)) {
				return {
					markdown: "",
					metadata: { parser: this.name, tableCount: 0 },
					diagnostics: [
						warning(
							`"${basename(input.virtualPath)}" is not a readable SQLite database (another format, or encrypted)`,
							"NOT_SQLITE",
						),
					],
				};
			}
			opened = openDatabase(input, this.#limits.maxSnapshotBytes);
			try {
				return this.#render(input, opened.db);
			} finally {
				opened.assertUnchanged();
			}
		} catch (error) {
			if (error instanceof SourceBusyError) throw error;
			throw new ParseError(this.name, input.virtualPath, error);
		} finally {
			opened?.close();
		}
	}

	#render(input: ParseInput, db: DatabaseSync): ParseOutput {
		const { maxTables, maxChars, maxCountedRows } = this.#limits;
		const tables = listTables(db, maxTables);
		const diagnostics: ParseDiagnostic[] = [];
		let firstFailure: unknown;
		const attempt = <T>(table: TableEntry, read: () => T): T | undefined => {
			try {
				return read();
			} catch (error) {
				firstFailure ??= error;
				diagnostics.push(
					warning(
						`table "${this.#label(table.name)}" could not be read: ${error instanceof Error ? error.message : String(error)}`,
						"TABLE_UNREADABLE",
					),
				);
				return undefined;
			}
		};
		const sections: TableSection[] = [];
		let chars = 0;
		let truncated = tables.truncated;
		for (const table of tables.items) {
			const columns = attempt(table, () => listColumns(db, table.name, this.#limits.maxColumns));
			if (columns === undefined) continue;
			const schema = `## ${this.#label(table.name)}\n\n${this.#renderSchema(columns)}`;
			if (chars + schema.length > maxChars) {
				truncated = true;
				break;
			}
			chars += schema.length;
			const total = attempt(table, () => countRows(db, table.name, maxCountedRows));
			const previewed = total
				? columns.items.filter((column) => !column.generated && !isSensitive(table.name, column.name))
				: [];
			sections.push({ table, columns, schema, total, previewed });
		}
		if (sections.length === 0 && !truncated && firstFailure !== undefined) throw firstFailure;
		const blocks = [`# SQLite database: ${this.#label(basename(input.virtualPath))}`];
		let remaining = sections.filter((section) => section.previewed.length > 0).length;
		for (const { table, columns, schema, total, previewed } of sections) {
			blocks.push(schema);
			if (total === undefined) continue;
			const budget = previewed.length === 0 ? 0 : Math.floor((maxChars - chars) / remaining);
			if (previewed.length > 0) remaining--;
			const preview = attempt(table, () => this.#renderPreview(db, table, columns, previewed, budget)) ?? {
				text: "",
				rowCount: 0,
			};
			chars += preview.text.length;
			const count = total > maxCountedRows ? `more than ${maxCountedRows}` : String(total);
			const scope = preview.rowCount < total ? ` (showing ${preview.rowCount} only)` : "";
			blocks.push(`Rows: ${count}${scope}`, ...(preview.text === "" ? [] : [preview.text]));
		}
		if (truncated) blocks.push("More tables exist in this database but are not shown.");
		return {
			markdown: normalizeMarkdown(blocks.join("\n\n")),
			metadata: { parser: this.name, tableCount: sections.length, truncated },
			...(diagnostics.length > 0 ? { diagnostics } : {}),
		};
	}

	#renderPreview(
		db: DatabaseSync,
		table: TableEntry,
		columns: TableColumns,
		previewed: readonly TableColumn[],
		budget: number,
	): { readonly text: string; readonly rowCount: number } {
		if (budget <= 0) return { text: "", rowCount: 0 };
		const rows = this.#readRows(db, table, columns, previewed);
		return renderTables(
			previewed.map((column) => this.#label(column.name)),
			rows,
			budget,
			table.hasRowid && columns.rowidAlias !== undefined,
		);
	}

	#renderSchema(columns: TableColumns): string {
		const lines = columns.items.map((column) =>
			[
				`- ${this.#label(column.name)}`,
				...(column.type === "" ? [] : [this.#label(column.type)]),
				...(column.primaryKey ? ["PRIMARY KEY"] : []),
				...(column.generated ? ["GENERATED"] : []),
				...(column.references === undefined ? [] : [`REFERENCES ${this.#label(column.references)}`]),
			].join(" "),
		);
		return ["Columns:", ...lines, ...(columns.truncated ? ["- (more columns are not shown)"] : [])].join("\n");
	}

	#readRows(
		db: DatabaseSync,
		table: TableEntry,
		columns: TableColumns,
		previewed: readonly TableColumn[],
	): string[][] {
		const { maxRowsPerTable, maxCellChars, maxTableRowChars } = this.#limits;
		const rowid = table.hasRowid ? columns.rowidAlias : undefined;
		const selected = previewed.map((column, index) => {
			const name = quoteIdentifier(column.name);
			return `CASE typeof(${name}) WHEN 'blob' THEN '[BLOB ' || length(${name}) || ' bytes]' WHEN 'text' THEN substr(${name}, 1, ${maxCellChars}) || iif(length(${name}) > ${maxCellChars}, '…', '') ELSE ${name} END AS c${index}`;
		});
		const statement = db.prepare(
			`SELECT ${selected.join(", ")} FROM ${quoteIdentifier(table.name)}${rowid === undefined ? "" : ` ORDER BY ${rowid} DESC`} LIMIT ${maxRowsPerTable}`,
		);
		statement.setReadBigInts(true);
		const rows: string[][] = [];
		let chars = 0;
		for (const row of statement.iterate()) {
			const cells = previewed.map((_, index) => renderCell(row[`c${index}`]));
			chars += cells.reduce((sum, cell) => sum + cell.length, 0);
			if (rows.length > 0 && chars > maxTableRowChars) break;
			rows.push(cells);
		}
		return rows;
	}

	#label(name: string): string {
		const { maxNameChars } = this.#limits;
		return inline(name.length > maxNameChars ? `${name.slice(0, maxNameChars)}…` : name);
	}
}

function warning(message: string, reason: string): ParseDiagnostic {
	return { code: "parser-warning", severity: "warning", message, reason };
}

function readHeader(input: ParseInput): Buffer {
	return input.sourcePath === undefined
		? Buffer.from(input.bytes.subarray(0, DATABASE_HEADER_BYTES))
		: readPrefix(input.sourcePath, DATABASE_HEADER_BYTES);
}

function readPrefix(path: string, length: number): Buffer {
	let descriptor: number;
	try {
		descriptor = openSync(path, "r");
	} catch (error) {
		if ((error as NodeJS.ErrnoException).code === "ENOENT") return Buffer.alloc(0);
		throw error;
	}
	try {
		const buffer = Buffer.alloc(length);
		return buffer.subarray(0, readSync(descriptor, buffer, 0, length, 0));
	} finally {
		closeSync(descriptor);
	}
}

function hasActiveJournal(sourcePath: string): boolean {
	return readPrefix(`${sourcePath}-journal`, ACTIVE_JOURNAL_MAGIC.length).equals(ACTIVE_JOURNAL_MAGIC);
}

function openDatabase(input: ParseInput, maxSnapshotBytes: number): OpenedDatabase {
	const { sourcePath } = input;
	if (sourcePath === undefined) {
		return openSnapshot(input.scratchRoot, (target) => writeFileSync(target, input.bytes));
	}
	if (hasActiveJournal(sourcePath)) {
		throw new SourceBusyError("The database has an unfinished transaction.");
	}
	if (readPrefix(`${sourcePath}-wal`, WAL_HEADER_BYTES).length > 0) {
		return openSnapshot(input.scratchRoot, (target) => copyWithWal(sourcePath, target, maxSnapshotBytes));
	}
	const header = readPrefix(sourcePath, DATABASE_HEADER_BYTES);
	const before = statSync(sourcePath, { bigint: true });
	const db = connect(toImmutableSqliteUri(sourcePath), true);
	return {
		db,
		assertUnchanged: () => {
			const after = statSync(sourcePath, { bigint: true });
			if (
				before.size !== after.size ||
				before.mtimeNs !== after.mtimeNs ||
				!header.equals(readPrefix(sourcePath, DATABASE_HEADER_BYTES)) ||
				hasActiveJournal(sourcePath) ||
				readPrefix(`${sourcePath}-wal`, 1).length > 0
			) {
				throw new SourceBusyError("The database changed while it was being read.");
			}
		},
		close: () => db.close(),
	};
}

function copyWithWal(sourcePath: string, target: string, maxSnapshotBytes: number): void {
	const walPath = `${sourcePath}-wal`;
	for (let attempt = 0; attempt < WAL_SNAPSHOT_ATTEMPTS; attempt += 1) {
		const walHeader = readPrefix(walPath, WAL_HEADER_BYTES);
		if (walHeader.length === 0) break;
		const bytes = fileSize(sourcePath) + fileSize(walPath);
		if (bytes > maxSnapshotBytes) {
			throw new SourceBusyError(
				`The database is in use and its ${bytes} bytes exceed the ${maxSnapshotBytes}-byte limit for reading a copy.`,
			);
		}
		copyFileSync(sourcePath, target);
		try {
			copyFileSync(walPath, `${target}-wal`);
		} catch (error) {
			if ((error as NodeJS.ErrnoException).code === "ENOENT") break;
			throw error;
		}
		if (walHeader.equals(readPrefix(`${target}-wal`, WAL_HEADER_BYTES))) return;
	}
	throw new SourceBusyError("The database kept changing while it was being copied.");
}

function openSnapshot(root: string | undefined, write: (target: string) => void): OpenedDatabase {
	const directory = mkdtempSync(join(root ?? tmpdir(), "autorag-sqlite-"));
	const discard = (): void => rmSync(directory, { recursive: true, force: true });
	try {
		const target = join(directory, "snapshot.db");
		write(target);
		const db = connect(target, false);
		return {
			db,
			assertUnchanged: () => {},
			close: () => {
				try {
					db.close();
				} finally {
					discard();
				}
			},
		};
	} catch (error) {
		discard();
		throw error;
	}
}

function connect(location: string, readOnly: boolean): DatabaseSync {
	const db = new DatabaseSync(location, { readOnly });
	try {
		db.exec("PRAGMA query_only = ON; PRAGMA trusted_schema = OFF;");
		return db;
	} catch (error) {
		db.close();
		throw error;
	}
}

function fileSize(path: string): number {
	return statSync(path, { throwIfNoEntry: false })?.size ?? 0;
}

function takeBounded<T>(rows: Iterable<T>, limit: number): Bounded<T> {
	const items: T[] = [];
	for (const row of rows) {
		if (items.length === limit) return { items, truncated: true };
		items.push(row);
	}
	return { items, truncated: false };
}

function* userTables(db: DatabaseSync): Generator<TableEntry> {
	for (const row of db.prepare("PRAGMA main.table_list").iterate()) {
		const name = String(row.name);
		if (row.type === "table" && !name.toLowerCase().startsWith("sqlite_")) yield { name, hasRowid: row.wr === 0 };
	}
}

function listTables(db: DatabaseSync, limit: number): Bounded<TableEntry> {
	const { items, truncated } = takeBounded(userTables(db), limit);
	return { items: [...items].sort((a, b) => (a.name < b.name ? -1 : 1)), truncated };
}

function listColumns(db: DatabaseSync, table: string, limit: number): TableColumns {
	const references = new Map(
		takeBounded(db.prepare(`PRAGMA main.foreign_key_list(${quoteIdentifier(table)})`).iterate(), limit).items.map(
			(row) => [String(row.from), row.to === null ? String(row.table) : `${row.table}(${row.to})`],
		),
	);
	const unshadowed = new Set<string>(ROWID_ALIASES);
	const items: Record<string, unknown>[] = [];
	let truncated = false;
	for (const row of db.prepare(`PRAGMA main.table_xinfo(${quoteIdentifier(table)})`).iterate()) {
		unshadowed.delete(String(row.name).toLowerCase());
		if (items.length < limit) items.push(row);
		else truncated = true;
	}
	return {
		truncated,
		rowidAlias: [...unshadowed][0],
		items: items
			.filter((row) => row.hidden !== VIRTUAL_TABLE_COLUMN)
			.map((row) => {
				const name = String(row.name);
				const target = references.get(name);
				return {
					name,
					type: String(row.type ?? ""),
					primaryKey: Number(row.pk) > 0,
					generated: row.hidden === VIRTUAL_GENERATED_COLUMN,
					...(target === undefined ? {} : { references: target }),
				};
			}),
	};
}

function isSensitive(table: string, column: string): boolean {
	const key = column.toLowerCase().replace(/[_ -]/gu, "");
	if (key === "value" && /^(?:moz_)?cookies?$/iu.test(table)) return true;
	return /^(?:password|passwd|passwordhash|token|accesstoken|refreshtoken|authtoken|idtoken|sessiontoken|sessionid|secret|clientsecret|apikey|cookie|cookievalue|sessioncookie|privatekey)$/u.test(
		key,
	);
}

function countRows(db: DatabaseSync, table: string, limit: number): number {
	const row = db
		.prepare(`SELECT count(*) AS total FROM (SELECT 1 FROM ${quoteIdentifier(table)} LIMIT ${limit + 1})`)
		.get();
	return Number(row?.total ?? 0);
}

function quoteIdentifier(name: string): string {
	return `"${name.replaceAll('"', '""')}"`;
}

function renderCell(value: unknown): string {
	return value === null || value === undefined ? "" : inline(String(value));
}

function inline(text: string): string {
	return text.replace(/\s+/gu, " ").trim();
}

function escapeCell(text: string): string {
	return text.replaceAll("|", "\\|");
}

function renderTables(
	names: readonly string[],
	rows: readonly (readonly string[])[],
	budget: number,
	reverse: boolean,
) {
	const labels = names.map(escapeCell);
	const cells = rows.map((row) => row.map(escapeCell));
	const groups = groupColumns(labels, cells).map((group) => {
		const line = (values: readonly string[]): string => `| ${group.map((index) => values[index]).join(" | ")} |`;
		return { header: `${line(labels)}\n|${"---|".repeat(group.length)}`, line };
	});
	let chars = groups.map(({ header }) => header).join("\n\n").length;
	let rowCount = 0;
	for (const row of cells) {
		for (const group of groups) chars += group.line(row).length + 1;
		if (chars > budget) break;
		rowCount++;
	}
	if (rowCount === 0) return { text: "", rowCount };
	const selected = cells.slice(0, rowCount);
	if (reverse) selected.reverse();
	const text = groups.map(({ header, line }) => [header, ...selected.map(line)].join("\n")).join("\n\n");
	return { text, rowCount };
}

function groupColumns(labels: readonly string[], rows: readonly (readonly string[])[]): number[][] {
	const headerTokens = labels.map((label) => estimateLineTokens(label) + COLUMN_SEPARATOR_TOKENS);
	const lineTokens = labels.map((_, index) =>
		rows.reduce(
			(widest, row) => Math.max(widest, estimateLineTokens(row[index] ?? "") + COLUMN_SEPARATOR_TOKENS),
			headerTokens[index] ?? 0,
		),
	);
	const fits = (group: readonly number[]): boolean =>
		group.reduce((sum, index) => sum + (headerTokens[index] ?? 0), 0) <= MAX_HEADER_TOKENS &&
		group.reduce((sum, index) => sum + (lineTokens[index] ?? 0), 0) <= MAX_LINE_TOKENS;
	const groups: number[][] = [];
	let group: number[] = [];
	for (let index = 0; index < labels.length; index += 1) {
		if (group.length === 0 || fits([...group, index])) {
			group.push(index);
			continue;
		}
		groups.push(group);
		group = fits([0, index]) ? [0, index] : [index];
	}
	return group.length > 0 ? [...groups, group] : groups;
}
