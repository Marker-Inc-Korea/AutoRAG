import { existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { RetrievalResult } from "../../src/retrieval/types.ts";
import { SlipboxStore, slipboxPath } from "../../src/slipbox/store.ts";

let root: string;
let docs: string;
let dbPath: string;
let pdf: string;
let note: string;
let other: string;
let hidden: Set<string>;

const MESSAGE = "/slack/work/chunks/C1-10-000001";
const SECOND_MESSAGE = "/slack/work/chunks/C2-10-000009";
const CHANNEL = "/slack/work#channel=C1";
const INSTANCE = "/slack/work";
const URL = "https://example.com/sla-guide";

beforeEach(() => {
	root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-slipbox-")));
	docs = join(root, "docs");
	mkdirSync(docs, { recursive: true });
	dbPath = slipboxPath(join(root, "memory.json"));
	pdf = join(docs, "sla.pdf");
	note = join(docs, "203.md");
	other = join(docs, "204.md");
	for (const file of [pdf, note, other]) writeFileSync(file, "x");
	hidden = new Set();
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

function store(): SlipboxStore {
	return new SlipboxStore({
		path: dbPath,
		isDatasourceAddress: (address) => address.startsWith("/slack/"),
		isVisible: (address) => !hidden.has(address),
	});
}

function hit(source: string, metadata: Record<string, unknown> = {}): RetrievalResult {
	return { id: `${source}|${JSON.stringify(metadata)}`, source, content: "body", score: 1, metadata };
}

function withDb<T>(fn: (db: DatabaseSync) => T): T {
	const db = new DatabaseSync(dbPath);
	try {
		return fn(db);
	} finally {
		db.close();
	}
}

function seed(): void {
	if (!existsSync(dbPath)) store().recordRun([pdf], "seed");
}

function addLink(
	status: string,
	reason: string,
	members: readonly { address: string; cutReason?: string }[],
	lastRun = 1,
): number {
	seed();
	return withDb((db) => {
		const id = Number(
			db
				.prepare("INSERT INTO links (status, reason, title, rev, last_run) VALUES (?, ?, NULL, 1, ?)")
				.run(status, reason, lastRun).lastInsertRowid,
		);
		const insert = db.prepare("INSERT INTO members (link, address, cut_reason) VALUES (?, ?, ?)");
		for (const member of members) insert.run(id, member.address, member.cutReason ?? null);
		return id;
	});
}

function linkMembers(id: number): string[] {
	return withDb((db) =>
		db
			.prepare("SELECT address FROM members WHERE link = ? ORDER BY address")
			.all(id)
			.map((row) => String(row.address)),
	);
}

function links(): { id: number; status: string; reason: string; last_run: number }[] {
	return withDb((db) => db.prepare("SELECT id, status, reason, last_run FROM links ORDER BY id").all() as never);
}

function lines(results: readonly RetrievalResult[], index: number): string[] | undefined {
	return results[index]?.metadata.slipbox as string[] | undefined;
}

describe("recordRun", () => {
	it("sources used in one answer become one candidate link", () => {
		const record = store().recordRun([pdf, note, URL], "they answer the same SLA question");
		expect(record?.run).toBe(1);
		expect(record?.link).toBe(1);
		expect(linkMembers(1)).toStrictEqual([note, pdf, URL].sort());
		expect(links()[0]?.status).toBe("candidate");
	});

	it("the same sources with the same reason update one link", () => {
		const first = store().recordRun([pdf, note], "same context");
		const second = store().recordRun([note, pdf], "same context");
		expect(second?.link).toBe(first?.link);
		expect(links()).toHaveLength(1);
		expect(links()[0]?.last_run).toBe(second?.run);
	});

	it("the same sources with a different reason make a second link", () => {
		store().recordRun([pdf, note], "first reason");
		const second = store().recordRun([pdf, note], "second reason");
		expect(links()).toHaveLength(2);
		expect(second?.link).toBe(2);
	});

	it("sources covered by a confirmed link create no candidate", () => {
		const id = addLink("confirmed", "the contract is the source of truth", [{ address: CHANNEL }, { address: pdf }]);
		const record = store().recordRun([MESSAGE, pdf], "asked again");
		expect(record?.link).toBe(id);
		expect(links()).toHaveLength(1);
		expect(links()[0]?.last_run).toBe(record?.run);
	});

	it("a narrower confirmed member does not cover a file-level source", () => {
		addLink("confirmed", "page four is the clause", [{ address: `${pdf}#page=4` }, { address: note }]);
		const record = store().recordRun([pdf, note], "read the whole contract");
		expect(record?.link).toBe(2);
		expect(links()).toHaveLength(2);
	});

	it("the same set needs equal member count and mutual covering", () => {
		addLink("candidate", "r", [{ address: pdf }, { address: note }, { address: other }]);
		const subset = store().recordRun([pdf, note], "r");
		expect(subset?.link).toBe(2);
		addLink("candidate", "r2", [{ address: `${pdf}#page=4` }, { address: MESSAGE }]);
		const widened = store().recordRun([pdf, MESSAGE], "r2");
		expect(widened?.link).toBe(4);
	});

	it("a single source records a use and no link", () => {
		const record = store().recordRun([pdf], "only one");
		expect(record?.link).toBeUndefined();
		expect(links()).toHaveLength(0);
		expect(
			withDb((db) =>
				db
					.prepare("SELECT source FROM uses")
					.all()
					.map((row) => row.source),
			),
		).toStrictEqual([pdf]);
	});

	it("recording sources that a cut pair covers still creates a candidate", () => {
		const cut = addLink("cut", "unrelated customer", [{ address: pdf }, { address: CHANNEL }]);
		const record = store().recordRun([`${pdf}#page=4`, MESSAGE], "used together anyway");
		expect(record?.link).toBe(cut + 1);
		expect(links().map((link) => link.status)).toStrictEqual(["cut", "candidate"]);
	});

	it("keeps the narrow address when a wide one covers it", () => {
		const record = store().recordRun([pdf, `${pdf}#page=4`, `${pdf}#page=9`, note], "mixed units");
		expect(record?.link).toBe(1);
		expect(linkMembers(1)).toStrictEqual([`${pdf}#page=4`, `${pdf}#page=9`, note].sort());
	});

	it("returns undefined when there are no addresses", () => {
		expect(store().recordRun([], "nothing")).toBeUndefined();
		expect(store().recordRun(["  "], "nothing")).toBeUndefined();
		expect(existsSync(dbPath)).toBe(false);
	});

	it("collapses whitespace and cuts the reason at 180 characters", () => {
		const reason = `${"가".repeat(100)}\n\n   ${"나".repeat(200)}`;
		store().recordRun([pdf, note], reason);
		const stored = String(links()[0]?.reason);
		expect(stored).toHaveLength(180);
		expect(stored.includes("\n")).toBe(false);
	});

	it("recognises a stored reason that was cut at a space", () => {
		const first = store().recordRun([pdf, note], `${"가".repeat(179)} 나머지`);
		const stored = links()[0]?.reason ?? "";
		expect(store().recordRun([pdf, note], stored.trim())?.link).toBe(first?.link);
	});

	it("writes one history row for a new link and none for a refresh", () => {
		const id = store().recordRun([pdf, note], "same context")?.link;
		store().recordRun([pdf, note], "same context");
		const rows = withDb((db) => db.prepare("SELECT link, rev, content FROM history").all());
		expect(rows.map(({ link, rev }) => ({ link, rev }))).toEqual([{ link: id, rev: 1 }]);
		expect(JSON.parse(String(rows[0]?.content))).toEqual({
			status: "candidate",
			reason: "same context",
			members: [note, pdf].sort().map((address) => ({ address })),
		});
	});

	it("cuts the reason without splitting a surrogate pair", () => {
		store().recordRun([pdf, note], `${"a".repeat(179)}😀tail`);
		const stored = String(links()[0]?.reason);
		expect(stored).toHaveLength(179);
		expect([...stored]).toHaveLength(179);
	});

	it("a failed transaction rolls back and leaves the db usable", () => {
		expect(store().recordRun([pdf, note], "first")?.run).toBe(1);
		withDb((db) =>
			db.exec("CREATE TRIGGER block_members BEFORE INSERT ON members BEGIN SELECT RAISE(ABORT, 'no'); END"),
		);
		expect(() => store().recordRun([pdf, other], "second")).toThrow();
		expect(withDb((db) => Number(db.prepare("SELECT COUNT(*) AS n FROM runs").get()?.n))).toBe(1);
		withDb((db) => db.exec("DROP TRIGGER block_members"));
		expect(store().recordRun([pdf, other], "third")?.link).toBe(2);
	});

	it("two connections recording at once never share a run", () => {
		const a = store();
		const b = store();
		const first = a.recordRun([pdf, note], "a");
		const second = b.recordRun([pdf, other], "b");
		const third = a.recordRun([note, other], "c");
		expect(new Set([first?.run, second?.run, third?.run]).size).toBe(3);
		const uses = withDb((db) =>
			db
				.prepare("SELECT run, source FROM uses ORDER BY run, source")
				.all()
				.map((row) => [Number(row.run), String(row.source)] as const),
		);
		expect(uses.filter(([run]) => run === second?.run).map(([, source]) => source)).toStrictEqual(
			[other, pdf].sort(),
		);
	});
});

describe("addressOf", () => {
	it("keeps a web url as it is", () => {
		expect(store().addressOf({ source: `${URL}?token=1#intro`, pageStart: 4 })).toBe(`${URL}?token=1#intro`);
	});

	it("never passes a datasource address to the filesystem", () => {
		const alias = join(docs, "aliased");
		symlinkSync(pdf, alias);
		const aliasStore = new SlipboxStore({
			path: dbPath,
			isDatasourceAddress: (address) => address === alias,
			isVisible: () => true,
		});
		expect(aliasStore.addressOf({ source: alias, pageStart: 4, section: "Intro" })).toBe(alias);
		aliasStore.recordRun([alias, note], "datasource stays opaque");
		expect(linkMembers(1)).toStrictEqual([alias, note].sort());
	});

	it("uses the start page for a retrieved chunk", () => {
		expect(store().addressOf({ source: pdf, method: "semantic", pageStart: 3, pageEnd: 5 })).toBe(`${pdf}#page=3`);
	});

	it("records a multi-page read as the bare file", () => {
		expect(store().addressOf({ source: pdf, method: "read", pageStart: 1, pageEnd: 12, section: "Intro" })).toBe(pdf);
		expect(store().addressOf({ source: pdf, method: "read", pageStart: 4, pageEnd: 4 })).toBe(`${pdf}#page=4`);
	});

	it("records a read without page information as the bare file", () => {
		expect(store().addressOf({ source: note, method: "read", section: "Intro" })).toBe(note);
	});

	it("falls back to the section and then to the bare file", () => {
		expect(store().addressOf({ source: note, section: "제1조 (목적)" })).toBe(
			`${note}#section=${encodeURIComponent("제1조 (목적)")}`,
		);
		expect(store().addressOf({ source: note })).toBe(note);
	});

	it("falls back to the bare file when the section cannot be encoded", () => {
		expect(store().addressOf({ source: note, section: "\ud800" })).toBe(note);
	});

	it("resolves a symlinked path to its real path", () => {
		const alias = join(root, "alias.pdf");
		symlinkSync(pdf, alias);
		expect(store().addressOf({ source: alias, pageStart: 4 })).toBe(`${pdf}#page=4`);
	});

	it("treats a symlinked path and its real path as one", () => {
		const aliasDir = join(root, "mirror");
		symlinkSync(docs, aliasDir);
		const record = store().recordRun([join(aliasDir, "sla.pdf"), pdf, note], "same file twice");
		expect(linkMembers(Number(record?.link))).toStrictEqual([note, pdf].sort());
	});
});

describe("matches and covers", () => {
	it("matches a file, a page and a section", () => {
		const s = store();
		const chunk = hit(pdf, { pageStart: 3, pageEnd: 5, section: "제1조 (목적)" });
		expect(s.matches(pdf, chunk)).toBe(true);
		expect(s.matches(`${pdf}#page=4`, chunk)).toBe(true);
		expect(s.matches(`${pdf}#page=9`, chunk)).toBe(false);
		expect(s.matches(`${pdf}#section=${encodeURIComponent("제1조 (목적)")}`, chunk)).toBe(true);
		expect(s.matches(`${pdf}#page=4`, hit(pdf, {}))).toBe(false);
		expect(s.matches(docs, chunk)).toBe(true);
		expect(s.matches(`${docs}x`, chunk)).toBe(false);
	});

	it("matches a slack instance, a channel and one message", () => {
		const s = store();
		const message = hit(MESSAGE, { channelId: "C1" });
		expect(s.matches(INSTANCE, message)).toBe(true);
		expect(s.matches(CHANNEL, message)).toBe(true);
		expect(s.matches(MESSAGE, message)).toBe(true);
		expect(s.matches("/slack/work#channel=C2", message)).toBe(false);
		expect(s.matches("/slack/wo", message)).toBe(false);
		expect(s.matches(SECOND_MESSAGE, message)).toBe(false);
	});

	it("a web URL matches only the identical string", () => {
		const s = store();
		expect(s.matches(URL, hit(URL))).toBe(true);
		expect(s.matches("https://site", hit("https://site/doc"))).toBe(false);
		expect(s.matches(`${URL}#intro`, hit(`${URL}#intro`))).toBe(true);
		expect(s.matches(`${URL}#page=3`, hit(URL, { pageStart: 3, pageEnd: 3 }))).toBe(false);
		expect(s.matches(pdf, hit(URL))).toBe(false);
	});

	it("a wider address covers a narrower one and never the reverse", () => {
		const s = store();
		const pairs = [
			[pdf, `${pdf}#page=4`],
			[docs, pdf],
			[CHANNEL, MESSAGE],
			[INSTANCE, MESSAGE],
		] as const;
		for (const [wide, narrow] of pairs) {
			expect(s.covers(wide, narrow)).toBe(true);
			expect(s.covers(narrow, wide)).toBe(false);
		}
		expect(s.covers(`${pdf}#page=4`, `${pdf}#page=9`)).toBe(false);
		expect(s.covers(`${pdf}#page=4`, `${pdf}#page=4`)).toBe(true);
		expect(s.covers(CHANNEL, SECOND_MESSAGE)).toBe(false);
		expect(s.covers(URL, URL)).toBe(true);
		expect(s.covers("https://site", "https://site/doc")).toBe(false);
	});

	it("canonicalises a zero-padded page and rejects a non-integer one", () => {
		const s = store();
		const record = s.recordRun([`${pdf}#page=04`, note], "padded page");
		expect(linkMembers(Number(record?.link))).toContain(`${pdf}#page=4`);
		expect(s.matches(`${pdf}#page=04`, hit(pdf, { pageStart: 4, pageEnd: 4 }))).toBe(true);
		expect(s.matches(`${pdf}#page=4x`, hit(pdf, { pageStart: 4, pageEnd: 4 }))).toBe(false);
	});

	it("keeps a file name that contains #page= whole", () => {
		const weird = join(docs, "weird#page=4");
		writeFileSync(weird, "x");
		const s = store();
		const record = s.recordRun([weird, note], "odd name");
		expect(linkMembers(Number(record?.link))).toContain(weird);
		expect(s.matches(weird, hit(weird))).toBe(true);
		expect(s.matches(weird, hit(join(docs, "weird"), { pageStart: 4, pageEnd: 4 }))).toBe(false);
	});
});

describe("candidateReasons", () => {
	it("needs no reason sentence for fewer than two addresses", () => {
		expect(store().candidateReasons([pdf])).toBeUndefined();
		expect(store().candidateReasons([pdf, `${pdf}`])).toBeUndefined();
		expect(existsSync(dbPath)).toBe(false);
	});

	it("needs no reason sentence when one confirmed link covers the sources", () => {
		addLink("confirmed", "settled", [{ address: pdf }, { address: CHANNEL }]);
		expect(store().candidateReasons([pdf, MESSAGE])).toBeUndefined();
	});

	it("returns the in-window candidate reasons most recent first", () => {
		addLink("candidate", "older", [{ address: pdf }, { address: note }], 1);
		addLink("candidate", "newer", [{ address: pdf }, { address: note }], 2);
		expect(store().candidateReasons([pdf, note])).toStrictEqual(["newer", "older"]);
	});

	it("returns an empty list with no db file and no candidates", () => {
		expect(store().candidateReasons([pdf, note])).toStrictEqual([]);
		expect(existsSync(dbPath)).toBe(false);
		addLink("candidate", "different set", [{ address: other }, { address: note }]);
		expect(store().candidateReasons([pdf, URL])).toStrictEqual([]);
	});

	it("shows a candidate through the nineteenth later run, hides it at the twentieth and revives it on reuse", () => {
		const s = store();
		const id = s.recordRun([pdf, note], "windowed")?.link;
		const visible = () => [
			s.candidateReasons([pdf, note])?.length,
			lines(s.annotate([hit(pdf)]), 0)?.filter((line) => line.startsWith(`candidate #${id}:`)).length ?? 0,
		];
		for (let index = 0; index < 19; index++) s.recordRun([other], "filler");
		expect(visible()).toEqual([1, 1]);
		s.recordRun([other], "filler");
		expect(visible()).toEqual([0, 0]);
		expect(s.recordRun([pdf, note], "windowed")?.link).toBe(id);
		expect(visible()).toEqual([1, 1]);
	});
});

describe("annotate", () => {
	it("returns new objects, keeps order and discards an earlier slipbox", () => {
		addLink("candidate", "linked up", [{ address: pdf }, { address: note }]);
		const input = [hit(note, { slipbox: ["stale"] }), hit(pdf), hit(other)];
		const frozen = input.map((result) => ({ ...result, metadata: { ...result.metadata } }));
		const out = store().annotate(input);
		expect(out.map((result) => result.source)).toStrictEqual([note, pdf, other]);
		expect(out[0]).not.toBe(input[0]);
		expect(input.map((result) => result.metadata)).toStrictEqual(frozen.map((result) => result.metadata));
		expect(lines(out, 0)).toHaveLength(1);
		expect(lines(out, 0)?.[0]).toContain("candidate #1:");
		expect(lines(out, 2)).toBeUndefined();
	});

	it("returns results without lines and creates no db when the file is missing", () => {
		const out = store().annotate([hit(pdf, { slipbox: ["stale"] })]);
		expect(lines(out, 0)).toBeUndefined();
		expect(existsSync(dbPath)).toBe(false);
	});

	it("skips web url results", () => {
		addLink("confirmed", "web and file", [{ address: URL }, { address: pdf }]);
		const out = store().annotate([hit(URL), hit(pdf)]);
		expect(lines(out, 0)).toBeUndefined();
		expect(lines(out, 1)?.[0]).toContain(URL);
	});

	it("orders lines confirmed, cut, candidate and most recent first", () => {
		addLink("candidate", "older candidate", [{ address: pdf }, { address: note }], 1);
		addLink("cut", "cut reason", [{ address: pdf }, { address: other }], 2);
		addLink("confirmed", "confirmed reason", [{ address: pdf }, { address: URL }], 3);
		addLink("candidate", "newer candidate", [{ address: pdf }, { address: INSTANCE }], 4);
		const out = store().annotate([hit(pdf)]);
		expect(lines(out, 0)?.map((line) => line.split(" ").slice(0, 2).join(" "))).toStrictEqual([
			"linked #3",
			"cut #2:",
			"candidate #4:",
			"candidate #1:",
		]);
	});

	it("a cut link shows a cut line with its reason", () => {
		const id = addLink("cut", "that note is another customer", [{ address: note }, { address: pdf }]);
		const out = store().annotate([hit(note)]);
		expect(lines(out, 0)).toStrictEqual([`cut #${id}: ${pdf} — reason: that note is another customer`]);
	});

	it("a cut member shows a cut line on its own results only", () => {
		const id = addLink("confirmed", "live reason", [
			{ address: note, cutReason: "dropped this one" },
			{ address: pdf },
			{ address: other },
		]);
		expect(lines(store().annotate([hit(note)]), 0)).toStrictEqual([
			`cut #${id}: ${pdf}, ${other} — reason: dropped this one`,
		]);
		expect(lines(store().annotate([hit(pdf)]), 0)).toStrictEqual([`linked #${id} — live reason · with: ${other}`]);
	});

	it("a cut on a page matches only results on that page", () => {
		addLink("cut", "page four is wrong", [{ address: `${pdf}#page=4` }, { address: note }]);
		expect(lines(store().annotate([hit(pdf, { pageStart: 4, pageEnd: 4 })]), 0)).toHaveLength(1);
		expect(lines(store().annotate([hit(pdf, { pageStart: 9, pageEnd: 9 })]), 0)).toBeUndefined();
		expect(lines(store().annotate([hit(pdf)]), 0)).toBeUndefined();
	});

	it("hides a link completely when any member is not visible", () => {
		addLink("candidate", "has a hidden member", [{ address: pdf }, { address: other }]);
		addLink("confirmed", "has a hidden cut member", [
			{ address: pdf },
			{ address: note },
			{ address: other, cutReason: "cut away" },
		]);
		hidden.add(other);
		expect(lines(store().annotate([hit(pdf)]), 0)).toBeUndefined();
		hidden.clear();
		expect(lines(store().annotate([hit(pdf)]), 0)).toHaveLength(2);
	});

	it("never asks about the visibility of a web url", () => {
		const asked: string[] = [];
		const s = new SlipboxStore({
			path: dbPath,
			isDatasourceAddress: (address) => address.startsWith("/slack/"),
			isVisible: (address) => {
				asked.push(address);
				return true;
			},
		});
		addLink("confirmed", "web member", [{ address: URL }, { address: pdf }]);
		s.annotate([hit(pdf)]);
		expect(asked).toStrictEqual([pdf]);
	});

	it("keeps full addresses in lines", () => {
		const long = join(docs, `${"deep-".repeat(20)}contract.pdf`);
		writeFileSync(long, "x");
		const id = addLink("candidate", "long path", [{ address: pdf }, { address: long }]);
		expect(lines(store().annotate([hit(pdf)]), 0)).toStrictEqual([`candidate #${id}: ${long} — long path`]);
	});

	it("shows at most two partner addresses then the rest as a count", () => {
		const id = addLink("candidate", "many partners", [
			{ address: pdf },
			{ address: note },
			{ address: other },
			{ address: MESSAGE },
			{ address: URL },
		]);
		expect(lines(store().annotate([hit(pdf)]), 0)).toStrictEqual([
			`candidate #${id}: ${note}, ${other} +2 more — many partners`,
		]);
	});

	it("decodes condition values containing commas and hashes", () => {
		const section = "제1조 (목적), #1 50% 적용";
		const address = `${note}#section=${encodeURIComponent(section)}`;
		const id = addLink("candidate", "encoded section", [{ address: pdf }, { address }]);
		const shown = lines(store().annotate([hit(pdf)]), 0)?.[0] ?? "";
		const displayed = shown.slice(`candidate #${id}: `.length, shown.indexOf(" — "));
		expect(displayed.includes("\n")).toBe(false);
		const fragment = /^(.+)#section=([^#]*)$/su.exec(displayed) ?? [];
		expect(fragment[1]).toBe(note);
		expect(decodeURIComponent(String(fragment[2]))).toBe(section);
		expect(store().matches(address, hit(note, { section }))).toBe(true);
	});

	it("shows the reason up to 100 characters and keeps the stored one", () => {
		const reason = "ㄱ".repeat(180);
		store().recordRun([pdf, note], reason);
		const shown = lines(store().annotate([hit(pdf)]), 0)?.[0] ?? "";
		expect(shown.endsWith(`${"ㄱ".repeat(100)}…`)).toBe(true);
		expect(String(links()[0]?.reason)).toHaveLength(180);
	});

	it("attaches a link's line once per annotate call", () => {
		addLink("candidate", "file level", [{ address: pdf }, { address: note }]);
		const out = store().annotate([
			hit(pdf, { pageStart: 1, pageEnd: 1 }),
			hit(pdf, { pageStart: 2, pageEnd: 2 }),
			hit(pdf, { pageStart: 3, pageEnd: 3 }),
		]);
		expect(lines(out, 0)).toHaveLength(1);
		expect(lines(out, 1)).toBeUndefined();
		expect(lines(out, 2)).toBeUndefined();
	});

	it("annotating twice leaves the same lines", () => {
		addLink("candidate", "stable", [{ address: pdf }, { address: note }]);
		const s = store();
		const once = s.annotate([hit(pdf), hit(note)]);
		const twice = s.annotate(once);
		expect(twice.map((result) => result.metadata.slipbox)).toStrictEqual(
			once.map((result) => result.metadata.slipbox),
		);
	});

	it("keeps one address when a section arrives both raw and encoded", () => {
		const encoded = `${note}#section=${encodeURIComponent("환불 규정")}`;
		expect(store().recordRun([`${note}#section=환불 규정`, encoded, other], "r")?.link).toBeDefined();
		const members = withDb((db) => db.prepare("SELECT address FROM members ORDER BY address").all());
		expect(members.map((row) => row.address)).toEqual([encoded, other].sort());
	});

	it("caps a result at ten lines and reports the rest", () => {
		for (let index = 0; index < 15; index++) {
			addLink("candidate", `r${index}`, [{ address: pdf }, { address: `${note}#page=${index + 1}` }], index + 1);
		}
		const shown = lines(store().annotate([hit(pdf)]), 0) ?? [];
		expect(shown).toHaveLength(11);
		expect(shown[10]).toBe("+5 more");
		expect(shown.slice(0, 10).map((line) => Number(/^candidate #(\d+):/u.exec(line)?.[1]))).toStrictEqual([
			15, 14, 13, 12, 11, 10, 9, 8, 7, 6,
		]);
	});

	it("caps the lines one annotate call attaches", () => {
		const files: string[] = [];
		for (let index = 0; index < 60; index++) {
			const file = join(docs, `chunk-${index}.md`);
			writeFileSync(file, "x");
			files.push(file);
			addLink("candidate", "ㄴ".repeat(120), [{ address: file }, { address: note }], index + 1);
		}
		const out = store().annotate(files.map((file) => hit(file)));
		const all = out.flatMap((result) => (result.metadata.slipbox as string[] | undefined) ?? []);
		expect(all.join("").length).toBeLessThanOrEqual(2_000);
		expect(out[0]?.metadata.slipbox).toBeUndefined();
		const overflow = all.find((line) => /^\+\d+ more slipbox lines$/u.test(line)) ?? "";
		expect(Number(/^\+(\d+) more slipbox lines$/u.exec(overflow)?.[1])).toBe(60 - (all.length - 1));
	});

	it("drops a line too long for the budget without losing the others", () => {
		const long = addLink("confirmed", "long", [{ address: pdf }, { address: `${URL}?${"q".repeat(2_100)}` }], 3);
		const confirmed = addLink("confirmed", "short", [{ address: pdf }, { address: note }], 2);
		const candidate = addLink("candidate", "short", [{ address: pdf }, { address: other }], 1);
		const shown = lines(store().annotate([hit(pdf)]), 0) ?? [];
		expect(shown.map((line) => Number(/#(\d+)/u.exec(line)?.[1] ?? 0))).toEqual([confirmed, candidate, 0]);
		expect(shown.some((line) => line.includes(`#${long}`))).toBe(false);
		expect(Number(/^\+(\d+) /u.exec(shown[2] ?? "")?.[1])).toBe(1);
	});

	it("shows one linked line and one cut line for the same link in one call", () => {
		const id = addLink("confirmed", "live reason", [
			{ address: note, cutReason: "dropped this one" },
			{ address: pdf },
			{ address: other },
		]);
		const out = store().annotate([hit(pdf), hit(note), hit(other)]);
		expect(lines(out, 0)).toStrictEqual([`linked #${id} — live reason · with: ${other}`]);
		expect(lines(out, 1)).toStrictEqual([`cut #${id}: ${pdf}, ${other} — reason: dropped this one`]);
		expect(lines(out, 2)).toBeUndefined();
	});

	it("skips a line the remaining budget cannot hold and keeps a later short one", () => {
		const long = `${URL}?${"q".repeat(1_800)}`;
		addLink("confirmed", "first long", [{ address: pdf }, { address: long }], 3);
		addLink("confirmed", "second long", [{ address: pdf }, { address: `${long}x` }], 2);
		const short = addLink("confirmed", "short", [{ address: pdf }, { address: note }], 1);
		const shown = lines(store().annotate([hit(pdf)]), 0) ?? [];
		expect(shown).toHaveLength(3);
		expect(shown[1]).toBe(`linked #${short} — short · with: ${note}`);
		expect(shown[2]).toBe("+1 more slipbox lines");
	});

	it("shows the link reason when a link with a cut member is cut as a whole", () => {
		addLink("cut", "whole-reason", [{ address: pdf }, { address: note, cutReason: "member-reason" }]);
		const shown = lines(store().annotate([hit(note)]), 0)?.[0] ?? "";
		expect(shown).toContain("whole-reason");
		expect(shown).not.toContain("member-reason");
	});

	it("spends the budget on confirmed lines before candidate lines", () => {
		const files: string[] = [];
		for (let index = 0; index < 40; index++) {
			const file = join(docs, `budget-${index}.md`);
			writeFileSync(file, "x");
			files.push(file);
			addLink(index % 2 === 0 ? "candidate" : "confirmed", "ㄷ".repeat(150), [{ address: file }, { address: note }]);
		}
		const out = store().annotate(files.map((file) => hit(file)));
		const all = out.flatMap((result) => (result.metadata.slipbox as string[] | undefined) ?? []);
		const kinds = all.filter((line) => !line.startsWith("+")).map((line) => line.split(" ")[0]);
		expect(new Set(kinds)).toStrictEqual(new Set(["linked"]));
	});
});
