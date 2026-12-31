import {
	appendFileSync,
	existsSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	rmSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { compareDocumentVersions } from "../../src/dupey/version-diff.ts";
import { parseDocumentOnDemand, syncParsedMirrors } from "../../src/mirror/index.ts";
import { createDefaultParserRegistry } from "../../src/parser/defaults.ts";
import { ParseError, SourceBusyError } from "../../src/parser/errors.ts";
import { IsolatedParseRunner } from "../../src/parser/isolated.ts";
import { estimateLineTokens, MAX_LINE_TOKENS } from "../../src/parser/spreadsheet-render.ts";
import { SqliteParser, type SqliteParserOptions } from "../../src/parser/sqlite.ts";
import { toImmutableSqliteUri } from "../../src/sqlite-uri.ts";

let directory: string;

beforeEach(() => {
	directory = mkdtempSync(join(tmpdir(), "autorag-sqlite-test-"));
});

afterEach(() => {
	rmSync(directory, { recursive: true, force: true });
});

function createDatabase(name: string, sql: string): string {
	const path = join(directory, name);
	const db = new DatabaseSync(path);
	db.exec(sql);
	db.close();
	return path;
}

function parse(path: string, options?: SqliteParserOptions) {
	return new SqliteParser(options).parse({ virtualPath: path, sourcePath: path, bytes: new Uint8Array() });
}

function tableRows(markdown: string): string[] {
	return markdown.split("\n").filter((line) => line.startsWith("| "));
}

function snapshot(path: string): Record<string, string> {
	return Object.fromEntries(
		readdirSync(path).map((name) => [name, readFileSync(join(path, name)).toString("base64")]),
	);
}

const HISTORY = `
	CREATE TABLE sites (id TEXT PRIMARY KEY, name TEXT);
	CREATE TABLE history (id INTEGER PRIMARY KEY, site TEXT REFERENCES sites(id), title TEXT, seconds REAL);
	INSERT INTO sites VALUES ('example.com', '예제 사이트');
	INSERT INTO history VALUES (1, 'example.com', '여행 준비물 목록', 93.5), (2, 'example.com', NULL, 4);
`;

describe("SqliteParser", () => {
	it.each([".sqlite", ".sqlite3", ".db", ".DB"])("is registered for %s", (extension) => {
		expect(createDefaultParserRegistry().getForVirtualPath(`/data/history${extension}`)?.name).toBe("sqlite");
	});

	it("renders the schema and rows of every table", async () => {
		const output = await parse(createDatabase("history.db", HISTORY));
		expect(output.metadata).toEqual({ parser: "sqlite", tableCount: 2, truncated: false });
		expect(output.markdown).toContain("## history");
		expect(output.markdown).toContain("- id INTEGER PRIMARY KEY");
		expect(output.markdown).toContain("- site TEXT REFERENCES sites(id)");
		expect(tableRows(output.markdown)).toEqual([
			"| id | site | title | seconds |",
			"| 1 | example.com | 여행 준비물 목록 | 93.5 |",
			"| 2 | example.com |  | 4 |",
			"| id | name |",
			"| example.com | 예제 사이트 |",
		]);
	});

	it("previews the latest rows and reports the full count", async () => {
		const path = createDatabase(
			"log.db",
			"CREATE TABLE log (n INTEGER); WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 1500) INSERT INTO log SELECT x FROM c;",
		);
		const output = await parse(path, { maxRowsPerTable: 3 });
		expect(tableRows(output.markdown)).toEqual(["| n |", "| 1498 |", "| 1499 |", "| 1500 |"]);
		expect(output.markdown).toContain("Rows: 1500");
		const capped = await parse(path, { maxRowsPerTable: 1, maxCountedRows: 1000 });
		expect(capped.markdown).not.toContain("Rows: 1500");
	});

	it("keeps large integers exact and never copies binary or oversized values", async () => {
		const path = createDatabase(
			"values.db",
			"CREATE TABLE v (big INTEGER, bin BLOB, long TEXT, pipe TEXT); INSERT INTO v VALUES (9007199254740993, zeroblob(2048), printf('%.*c', 5000, 'x'), 'a|b' || char(10) || 'c');",
		);
		const output = await parse(path, { maxCellChars: 10 });
		expect(tableRows(output.markdown)[1]).toBe("| 9007199254740993 | [BLOB 2048 bytes] | xxxxxxxxxx… | a\\|b c |");
	});

	it("skips views, virtual tables, and their shadow tables", async () => {
		const path = createDatabase(
			"kinds.db",
			"CREATE TABLE real (a); CREATE VIEW seen AS SELECT a FROM real; CREATE VIRTUAL TABLE docs USING fts5(body);",
		);
		const output = await parse(path);
		expect(output.metadata).toEqual({ parser: "sqlite", tableCount: 1, truncated: false });
	});

	it("reads quoted names and tables without a rowid", async () => {
		const path = createDatabase(
			"names.db",
			`CREATE TABLE "독서 ""기록""" ("책 번호" TEXT PRIMARY KEY) WITHOUT ROWID; INSERT INTO "독서 ""기록""" VALUES ('B-1');`,
		);
		const output = await parse(path);
		expect(tableRows(output.markdown)).toEqual(["| 책 번호 |", "| B-1 |"]);
	});

	it.each([{ maxTables: 1 }, { maxChars: 120 }])("stops and reports truncation at %j", async (limits) => {
		const output = await parse(createDatabase("many.db", HISTORY), limits);
		expect(output.metadata).toEqual({ parser: "sqlite", tableCount: 1, truncated: true });
		expect(output.markdown).not.toContain("## sites");
	});

	it("keeps every table structure and the previews that fit when the file budget runs out", async () => {
		const path = createDatabase(
			"budgeted.db",
			"CREATE TABLE a (v TEXT); CREATE TABLE b (v TEXT); CREATE TABLE c (v TEXT); INSERT INTO a VALUES ('first'); INSERT INTO b VALUES (printf('%.*c', 250, 'x')); INSERT INTO c VALUES ('last');",
		);
		const output = await parse(path, { maxChars: 200 });
		expect(output.metadata).toEqual({ parser: "sqlite", tableCount: 3, truncated: false });
		expect(output.markdown.match(/^## .+$/gmu)).toEqual(["## a", "## b", "## c"]);
		expect(tableRows(output.markdown)).toEqual(["| v |", "| first |", "| v |", "| last |"]);
	});

	it("shares space between populated tables and preserves the newest complete rows", async () => {
		const path = createDatabase(
			"shared.db",
			["a", "b", "c"]
				.map(
					(name) =>
						`CREATE TABLE ${name}(v TEXT); WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x<600) INSERT INTO ${name} SELECT '${name}' || x FROM c;`,
				)
				.join(""),
		);
		const rows = tableRows((await parse(path, { maxChars: 360 })).markdown);
		for (const name of ["a", "b", "c"]) {
			expect(rows).toContain(`| ${name}600 |`);
			expect(rows).toContain(`| ${name}599 |`);
			expect(rows).not.toContain(`| ${name}101 |`);
		}
	});

	it("omits credential values while preserving schema and unrelated columns", async () => {
		const path = createDatabase(
			"account.db",
			`
			CREATE TABLE users(password TEXT, accessToken TEXT, api_key TEXT, token_count INTEGER, password_changed_at TEXT);
			INSERT INTO users VALUES ('hidden1','hidden2','hidden3',17,'today');
			CREATE TABLE cookies(value TEXT, host TEXT);
			INSERT INTO cookies VALUES ('hidden4','example.invalid');
			CREATE TABLE secrets(secret TEXT);
			INSERT INTO secrets VALUES ('hidden5');
			CREATE TABLE notes(value TEXT);
			INSERT INTO notes VALUES ('visible');
		`,
		);
		const { markdown } = await parse(path);
		expect(markdown).not.toContain("hidden");
		expect(markdown).toContain("- password TEXT\n");
		expect(tableRows(markdown)).toEqual([
			"| host |",
			"| example.invalid |",
			"| value |",
			"| visible |",
			"| token_count | password_changed_at |",
			"| 17 | today |",
		]);
	});

	it.each(["SELECT count", "SELECT CASE"])("retains schema when %s fails", async (prefix) => {
		const path = createDatabase("partial.db", "CREATE TABLE pages(id INTEGER); INSERT INTO pages VALUES(42)");
		const original = DatabaseSync.prototype.prepare;
		const prepare = vi.spyOn(DatabaseSync.prototype, "prepare").mockImplementation(function (
			this: DatabaseSync,
			sql: string,
		) {
			if (sql.startsWith(prefix)) throw new Error("injected");
			return original.call(this, sql);
		});
		try {
			const output = await parse(path);
			expect(output.metadata?.tableCount).toBe(1);
			expect(output.markdown).toContain("- id INTEGER");
			expect(tableRows(output.markdown)).toEqual([]);
			expect(output.diagnostics?.map((d) => d.reason)).toEqual(["TABLE_UNREADABLE"]);
		} finally {
			prepare.mockRestore();
		}
	});

	it("previews 500 rows by default", async () => {
		const path = createDatabase(
			"default.db",
			"CREATE TABLE log (n INTEGER); WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 1500) INSERT INTO log SELECT x FROM c;",
		);
		const rows = tableRows((await parse(path)).markdown).slice(1);
		expect(rows).toHaveLength(500);
		expect(rows[0]).toBe("| 1001 |");
	});

	it("bounds hostile identifiers and total output", async () => {
		const long = "n".repeat(200_000);
		const path = createDatabase(
			"long.db",
			`CREATE TABLE "${long}" ("${long}" TEXT); INSERT INTO "${long}" VALUES ('x');`,
		);
		expect((await parse(path)).markdown.length).toBeLessThan(2_000);
	});

	it("lists virtual generated columns without evaluating them", async () => {
		const path = createDatabase(
			"generated.db",
			"CREATE TABLE g (a INTEGER, b TEXT GENERATED ALWAYS AS (hex(zeroblob(a))) VIRTUAL); INSERT INTO g (a) VALUES (3);",
		);
		const output = await parse(path);
		expect(output.markdown).toContain("- b TEXT GENERATED");
		expect(tableRows(output.markdown)).toEqual(["| a |", "| 3 |"]);
	});

	it("orders by the internal row id when a column is named rowid", async () => {
		const path = createDatabase(
			"rowid.db",
			"CREATE TABLE t (rowid TEXT, v TEXT); INSERT INTO t VALUES ('z', 'old'), ('a', 'new');",
		);
		expect(tableRows((await parse(path, { maxRowsPerTable: 1 })).markdown)).toEqual(["| rowid | v |", "| a | new |"]);
	});

	it.each(["v", "RowID"])("previews the last row of a 101-column table whose last column is %s", async (last) => {
		const names = [...Array.from({ length: 100 }, (_, index) => `c${index}`), last];
		const path = createDatabase(
			"columns.db",
			`CREATE TABLE t (${names.join(", ")}); INSERT INTO t (c0, ${last}) VALUES ('old', 'z'), ('new', 'a');`,
		);
		const output = await parse(path, { maxRowsPerTable: 1 });
		expect(output.markdown).toContain("| new |");
		expect(output.markdown).not.toContain("| old |");
	});

	it.each([
		{ newest: 32_000, shown: 2 },
		{ newest: 32_001, shown: 1 },
	])("fits $shown rows in the default table budget when the newest has $newest characters", async (budget) => {
		const path = createDatabase(
			"budget.db",
			`CREATE TABLE t (v TEXT); INSERT INTO t VALUES (printf('%.*c', 32000, 'a')), (printf('%.*c', ${budget.newest}, 'b'));`,
		);
		const output = await parse(path, { maxCellChars: 40_000 });
		expect(tableRows(output.markdown).slice(1)).toHaveLength(budget.shown);
	});

	it("keeps the whole newest row even when it alone exceeds the table budget", async () => {
		const path = createDatabase(
			"oversized.db",
			"CREATE TABLE t (v TEXT); INSERT INTO t VALUES ('old'), (printf('%.*c', 70000, 'x'));",
		);
		const output = await parse(path, { maxCellChars: 70_000 });
		expect(tableRows(output.markdown).slice(1)).toEqual([`| ${"x".repeat(70_000)} |`]);
	});

	it.each([
		{ changes: true, expected: SourceBusyError },
		{ changes: false, expected: ParseError },
	])("classifies a failed read by whether the source changed: $changes", async ({ changes, expected }) => {
		const path = createDatabase("failing.db", HISTORY);
		const failure = new Error("injected read failure");
		const prepare = vi.spyOn(DatabaseSync.prototype, "prepare").mockImplementation(() => {
			if (changes) appendFileSync(path, Buffer.alloc(1));
			throw failure;
		});
		try {
			const error = await parse(path).catch((caught: unknown) => caught);
			expect(error).toBeInstanceOf(expected);
			if (!changes) expect(error).toHaveProperty("cause", failure);
		} finally {
			prepare.mockRestore();
		}
	});

	it("reads a table named like a SQLite metadata function", async () => {
		const path = createDatabase(
			"meta.db",
			"CREATE TABLE pragma_table_list (a); INSERT INTO pragma_table_list VALUES (1);",
		);
		expect(tableRows((await parse(path)).markdown)).toEqual(["| a |", "| 1 |"]);
	});

	it("splits wide tables into groups that repeat the first column and fit one line budget", async () => {
		const names = Array.from({ length: 60 }, (_, index) => `설정항목_${index}`);
		const path = createDatabase(
			"wide.db",
			`CREATE TABLE wide (${names.map((name) => `"${name}" TEXT`).join(", ")}); INSERT INTO wide VALUES (${names.map((name) => `'${name}${"값".repeat(60)}'`).join(", ")});`,
		);
		const rows = tableRows((await parse(path)).markdown);
		expect(rows.length).toBeGreaterThan(2);
		for (const row of rows) {
			expect(estimateLineTokens(row)).toBeLessThanOrEqual(MAX_LINE_TOKENS);
			expect(row.startsWith("| 설정항목_0")).toBe(true);
		}
		for (const name of names) expect(rows.some((row) => row.includes(`| ${name} |`))).toBe(true);
	});

	it("reads changes still in the write-ahead log without touching the source directory", async () => {
		const sources = join(directory, "내 자료 #1 100%");
		mkdirSync(sources);
		const path = join(sources, "live.db");
		const writer = new DatabaseSync(path);
		try {
			writer.exec("PRAGMA journal_mode = WAL; CREATE TABLE t (v TEXT); PRAGMA wal_checkpoint(TRUNCATE);");
			writer.exec("INSERT INTO t VALUES ('newest')");
			const before = snapshot(sources);
			expect(tableRows((await parse(path)).markdown)).toEqual(["| v |", "| newest |"]);
			await expect(parse(path, { maxSnapshotBytes: 0 })).rejects.toBeInstanceOf(SourceBusyError);
			expect(snapshot(sources)).toEqual(before);
		} finally {
			writer.close();
		}
		expect(tableRows((await parse(path)).markdown)).toEqual(["| v |", "| newest |"]);
		expect(readdirSync(sources)).toEqual(["live.db"]);
	});

	it.each<[NodeJS.Platform, string, string]>([
		["win32", "C:\\data\\notes #3.db", "file:///C:/data/notes %233.db"],
		["win32", "\\\\server\\share\\100%.db", "file:////server/share/100%25.db"],
		["linux", "/srv/notes?.db", "file:///srv/notes%3F.db"],
		["linux", "/srv/a\\b.db", "file:///srv/a\\b.db"],
	])("builds a URI SQLite can open in place on %s for %s", (platform, path, uri) => {
		expect(toImmutableSqliteUri(path, platform)).toBe(`${uri}?mode=ro&immutable=1`);
	});

	it("parses bytes when there is no source file", async () => {
		const bytes = readFileSync(createDatabase("bytes.db", HISTORY));
		const output = await new SqliteParser().parse({ virtualPath: "/remote/bytes.db", bytes });
		expect(output.metadata).toEqual({ parser: "sqlite", tableCount: 2, truncated: false });
	});

	it.each(["", "plain text that is not a database"])("reports a .db file in another format: %j", async (content) => {
		const path = join(directory, "Thumbs.db");
		writeFileSync(path, content);
		const output = await parse(path);
		expect(output.markdown).toBe("");
		expect(output.diagnostics?.map((diagnostic) => diagnostic.reason)).toEqual(["NOT_SQLITE"]);
	});

	it("rejects a corrupt database with a ParseError", async () => {
		const path = join(directory, "corrupt.db");
		writeFileSync(path, Buffer.concat([Buffer.from("SQLite format 3\0", "latin1"), Buffer.alloc(4096, 7)]));
		await expect(parse(path)).rejects.toBeInstanceOf(ParseError);
	});

	it("leaves no snapshot behind", async () => {
		const leftovers = () => readdirSync(tmpdir()).filter((name) => /^autorag-sqlite-(?!test-)/u.test(name));
		const before = leftovers();
		const bytes = readFileSync(createDatabase("clean.db", HISTORY));
		await new SqliteParser().parse({ virtualPath: "/remote/clean.db", bytes });
		const broken = Buffer.concat([bytes.subarray(0, 100), Buffer.alloc(bytes.length - 100, 9)]);
		await expect(
			new SqliteParser().parse({ virtualPath: "/remote/broken.db", bytes: broken }),
		).rejects.toBeInstanceOf(ParseError);
		expect(leftovers()).toEqual(before);
	});

	it.each(["abort", "timeout"])("removes a worker snapshot after %s", async (mode) => {
		const marker = join(directory, "snapshot-path");
		const workerUrl = new URL("../fixtures/parse-workers/hostile-worker.ts", import.meta.url);
		const runner = new IsolatedParseRunner({
			parserOptions: {},
			workerUrl,
			fileTimeoutMs: mode === "timeout" ? 3000 : 15000,
		});
		const controller = new AbortController();
		const result = runner
			.parse("sqlite", { virtualPath: marker, bytes: new Uint8Array() }, controller.signal)
			.catch((error: unknown) => error);
		try {
			await vi.waitFor(() => expect(readFileSync(marker, "utf8")).not.toBe(""), { timeout: 10000 });
			const snapshot = readFileSync(marker, "utf8");
			if (mode === "abort") controller.abort();
			if (mode === "timeout") expect(await result).toMatchObject({ cause: { code: "PARSE_TIMEOUT" } });
			else expect(await result).toBe(controller.signal.reason);
			await runner.close();
			expect(existsSync(snapshot)).toBe(false);
		} finally {
			await runner.close();
		}
	});

	it("runs in the isolated parse worker", async () => {
		const path = createDatabase("worker.db", HISTORY);
		const runner = new IsolatedParseRunner({ parserOptions: {} });
		try {
			const output = await runner.parse("sqlite", { virtualPath: path, sourcePath: path, bytes: new Uint8Array() });
			expect(output.metadata).toEqual({ parser: "sqlite", tableCount: 2, truncated: false });
		} finally {
			await runner.close();
		}
	});

	it("refuses a database with an unfinished transaction and accepts a finished journal", async () => {
		const path = createDatabase("journal.db", HISTORY);
		writeFileSync(`${path}-journal`, Buffer.concat([Buffer.from("d9d505f920a163d7", "hex"), Buffer.alloc(504)]));
		await expect(parse(path)).rejects.toBeInstanceOf(SourceBusyError);
		writeFileSync(`${path}-journal`, Buffer.alloc(512));
		expect((await parse(path)).metadata).toMatchObject({ tableCount: 2 });
	});

	it.each([true, false])("keeps the last good mirror while the database is busy (isolated: %s)", async (isolated) => {
		const sources = join(directory, "docs");
		mkdirSync(sources);
		const path = createDatabase("docs/history.db", HISTORY);
		const sync = () =>
			syncParsedMirrors({
				root: directory,
				searchPaths: [sources],
				...(isolated ? {} : { registry: createDefaultParserRegistry() }),
			});
		expect(await sync()).toMatchObject({ written: 1 });
		const db = new DatabaseSync(path);
		db.exec("INSERT INTO sites VALUES ('example.org', 'x')");
		db.close();
		writeFileSync(`${path}-journal`, Buffer.concat([Buffer.from("d9d505f920a163d7", "hex"), Buffer.alloc(504)]));
		const busy = await sync();
		expect(busy).toMatchObject({ written: 0, deleted: 0 });
		expect(busy.diagnostics).toContainEqual(expect.objectContaining({ code: "source-read-failed", reason: "EBUSY" }));
		rmSync(`${path}-journal`);
		expect(await sync()).toMatchObject({ written: 1 });
		expect(await sync()).toMatchObject({ written: 0 });
	});

	it("never treats equal previews of different databases as equal documents", async () => {
		const log = (first: number) =>
			`CREATE TABLE log (n INTEGER); INSERT INTO log VALUES (${first}); WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 600) INSERT INTO log SELECT x FROM c;`;
		for (const name of ["a", "b"]) mkdirSync(join(directory, "docs", name), { recursive: true });
		const a = createDatabase("docs/a/log.db", log(-1));
		const b = createDatabase("docs/b/log.db", log(-2));
		expect((await parse(a)).markdown).toBe((await parse(b)).markdown);
		const result = await syncParsedMirrors({
			root: directory,
			searchPaths: [join(directory, "docs")],
			singleParseExactDedup: true,
		});
		expect(result).toMatchObject({ scanned: 2, written: 2 });
		expect(await compareDocumentVersions(a, b)).toMatchObject({ status: "unsupported" });
	});

	it("is not parsed on demand on the main thread", async () => {
		const sourcePath = createDatabase("demand.db", HISTORY);
		expect(await parseDocumentOnDemand({ sourcePath }, { workspaceRoot: directory })).toMatchObject({
			ok: false,
			reason: "unsupported",
		});
	});
});
