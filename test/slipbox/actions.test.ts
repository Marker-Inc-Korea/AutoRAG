import { existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { RetrievalResult } from "../../src/retrieval/types.ts";
import {
	SLIPBOX_MAX_REASON_CHARS,
	SlipboxError,
	type SlipboxLinkInfo,
	type SlipboxRequest,
	type SlipboxResponse,
	SlipboxStore,
	slipboxPath,
} from "../../src/slipbox/store.ts";

let root: string;
let docs: string;
let outside: string;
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

type UsedResponse = Extract<SlipboxResponse, { action: "used" }>;
type HistoryResponse = Extract<SlipboxResponse, { action: "history" }>;

beforeEach(() => {
	root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-slipbox-act-")));
	docs = join(root, "docs");
	outside = join(root, "outside");
	mkdirSync(docs, { recursive: true });
	mkdirSync(outside, { recursive: true });
	dbPath = slipboxPath(join(root, "memory.json"));
	pdf = join(docs, "sla.pdf");
	note = join(docs, "203.md");
	other = join(docs, "204.md");
	for (const file of [pdf, note, other, join(outside, "secret.md")]) writeFileSync(file, "x");
	hidden = new Set();
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

function store(): SlipboxStore {
	return new SlipboxStore({
		path: dbPath,
		isDatasourceAddress: (address) => /^\/slack(\/|$)/u.test(address),
		isVisible: (address) =>
			!hidden.has(address) &&
			(/^\/slack(\/|$)/u.test(address) || address === docs || address.startsWith(`${docs}/`)),
	});
}

function act(request: SlipboxRequest): SlipboxResponse {
	return store().act(request);
}

function use(request: Omit<SlipboxRequest, "action">): UsedResponse {
	return act({ action: "used", ...request }) as UsedResponse;
}

function linkOf(response: SlipboxResponse): SlipboxLinkInfo {
	if (response.action === "used" || response.action === "history") throw new Error("no link in this response");
	return response.link;
}

function refuse(request: SlipboxRequest): SlipboxError {
	try {
		store().act(request);
	} catch (error) {
		if (error instanceof SlipboxError) return error;
		throw error;
	}
	throw new Error("expected a refusal");
}

function candidate(sources: readonly string[], reason = "used in one answer"): number {
	return Number(store().recordRun(sources, reason)?.link);
}

function seed(sources: readonly string[]): void {
	const s = store();
	for (const source of sources) s.recordRun([source], "seed");
}

function withDb<T>(fn: (db: DatabaseSync) => T): T {
	const db = new DatabaseSync(dbPath);
	try {
		return fn(db);
	} finally {
		db.close();
	}
}

function rows(table: string, columns: string): Record<string, unknown>[] {
	return withDb((db) =>
		db
			.prepare(`SELECT ${columns} FROM ${table}`)
			.all()
			.map((row) => ({ ...row })),
	);
}

function hit(source: string, metadata: Record<string, unknown> = {}): RetrievalResult {
	return { id: `${source}|${JSON.stringify(metadata)}`, source, content: "body", score: 1, metadata };
}

function lines(source: string): string[] {
	return (store().annotate([hit(source)])[0]?.metadata.slipbox as string[] | undefined) ?? [];
}

describe("used", () => {
	it("records one run with its new candidate and reports the links its sources hit", () => {
		seed([pdf, note]);
		const confirmed = linkOf(act({ action: "create", reason: "the contract settles it", members: [pdf, note] }));
		const response = use({ sources: [pdf, note, URL], reason: "answered the SLA question" });
		expect(response.run).toBe(3);
		expect(response.dropped).toStrictEqual([]);
		expect(response.link).toBe(confirmed.id + 1);
		expect(response.links.map((link) => link.id)).toStrictEqual([confirmed.id]);
		expect(rows("links", "id, status").map((row) => row.status)).toStrictEqual(["confirmed", "candidate"]);
	});

	it("returns no link when a confirmed link already covers the sources", () => {
		candidate([pdf, note]);
		const id = linkOf(act({ action: "create", reason: "settled", members: [docs, note] })).id;
		const response = use({ sources: [pdf, note], reason: "asked again" });
		expect(response.link).toBeUndefined();
		expect(response.links.map((link) => link.id)).toContain(id);
	});

	it("updates the candidate a link id names and keeps its id", () => {
		const id = candidate([pdf, note]);
		const response = use({ sources: [pdf, other], reason: "the same thread", link: id });
		expect(response.link).toBe(id);
		expect(rows("links", "id, reason, rev")).toStrictEqual([{ id, reason: "the same thread", rev: 2 }]);
		expect(
			rows("members", "address")
				.map((row) => row.address)
				.sort(),
		).toStrictEqual([note, other, pdf].sort());
	});

	it("updates a candidate from a single source and makes no link without one", () => {
		const id = candidate([pdf, note]);
		expect(use({ sources: [other], reason: "one more source", link: id }).link).toBe(id);
		expect(use({ sources: [other], reason: "alone" }).link).toBeUndefined();
		expect(rows("links", "id")).toHaveLength(1);
	});

	it("falls back to a new candidate when the link id is unusable", () => {
		seed([pdf, note, other]);
		const confirmed = linkOf(act({ action: "create", reason: "settled", members: [pdf, note] }));
		expect(use({ sources: [pdf, other], reason: "r", link: 999 }).link).toBe(confirmed.id + 1);
		expect(use({ sources: [note, other], reason: "r", link: confirmed.id }).link).toBe(confirmed.id + 2);
	});

	it("leaves an already cut member untouched when it is passed again", () => {
		const id = candidate([pdf, note, other]);
		act({ action: "delete", id, member: note, reason: "another customer" });
		const response = use({ sources: [pdf, note], reason: "used it anyway", link: id });
		expect(response.link).toBe(id);
		expect(response.links.map((link) => link.id)).toStrictEqual([id]);
		expect(rows("members", "address, cut_reason")).toContainEqual({ address: note, cut_reason: "another customer" });
	});

	it("drops channels, instances, folders, missing and excluded paths and records the rest", () => {
		const response = use({
			sources: [CHANNEL, INSTANCE, docs, join(docs, "gone.md"), join(outside, "secret.md"), MESSAGE, pdf],
			reason: "mixed addresses",
		});
		expect(response.dropped).toStrictEqual([
			{ address: CHANNEL, reason: "a whole channel is not one source" },
			{ address: INSTANCE, reason: "not one datasource message" },
			{ address: docs, reason: "not a regular file" },
			{ address: join(docs, "gone.md"), reason: "not a regular file" },
			{ address: join(outside, "secret.md"), reason: "not inside a configured search folder or datasource" },
		]);
		expect(
			rows("uses", "source")
				.map((row) => row.source)
				.sort(),
		).toStrictEqual([MESSAGE, pdf].sort());
	});

	it("keeps the narrow address of two that cover each other", () => {
		const response = use({ sources: [pdf, `${pdf}#page=4`, note], reason: "mixed units" });
		expect(response.dropped).toStrictEqual([{ address: pdf, reason: "a narrower address in this call covers it" }]);
		expect(
			rows("members", "address")
				.map((row) => row.address)
				.sort(),
		).toStrictEqual([`${pdf}#page=4`, note].sort());
	});

	it("writes nothing when no source survives the checks", () => {
		const response = use({ sources: [docs, `${pdf}#page=0`], reason: "nothing usable" });
		expect(response.run).toBeUndefined();
		expect(response.links).toStrictEqual([]);
		expect(response.dropped.map((drop) => drop.reason)).toStrictEqual([
			"not a regular file",
			"page numbers start at 1",
		]);
		expect(existsSync(dbPath)).toBe(false);
	});

	it("succeeds and reports a cut link that covers its sources", () => {
		const id = candidate([pdf, note]);
		act({ action: "delete", id, reason: "the note is another customer" });
		const response = use({ sources: [`${pdf}#page=4`, note], reason: "used together anyway" });
		expect(response.link).toBe(id + 1);
		const cut = response.links.find((link) => link.id === id);
		expect(cut?.status).toBe("cut");
		expect(cut?.reason).toBe("the note is another customer");
		expect(Date.parse(String(cut?.cutAt))).toBeGreaterThan(0);
	});

	it("never reports a hidden link", () => {
		const id = candidate([pdf, note]);
		hidden.add(note);
		expect(use({ sources: [pdf, other], reason: "r" }).links.map((link) => link.id)).not.toContain(id);
	});

	it("refuses a reason or a source list outside the caps", () => {
		expect(refuse({ action: "used", sources: [pdf], reason: "" }).code).toBe("slipbox-invalid");
		expect(refuse({ action: "used", sources: [pdf], reason: "x".repeat(SLIPBOX_MAX_REASON_CHARS + 1) }).code).toBe(
			"slipbox-invalid",
		);
		expect(refuse({ action: "used", sources: [], reason: "r" }).code).toBe("slipbox-invalid");
		expect(refuse({ action: "used", sources: Array.from({ length: 51 }, () => pdf), reason: "r" }).code).toBe(
			"slipbox-invalid",
		);
		expect(existsSync(dbPath)).toBe(false);
	});
});

describe("create and update", () => {
	it("makes a confirmed link without a title", () => {
		seed([pdf, note]);
		const link = linkOf(act({ action: "create", reason: "the user asked for this link", members: [pdf, note] }));
		expect(link.status).toBe("confirmed");
		expect(link.title).toBeUndefined();
		expect(rows("history", "link, rev, action")).toStrictEqual([{ link: link.id, rev: 1, action: "create" }]);
	});

	it("confirms a candidate, keeps its id and narrows a member", () => {
		const id = candidate([pdf, note]);
		const link = linkOf(
			act({
				action: "update",
				id,
				title: "SLA  clause\nand note",
				reason: "page four is the clause",
				members: [`${pdf}#page=4`, note],
			}),
		);
		expect(link.id).toBe(id);
		expect(link.status).toBe("confirmed");
		expect(link.title).toBe("SLA clause and note");
		expect(link.members.map((member) => member.address).sort()).toStrictEqual([`${pdf}#page=4`, note].sort());
		expect(rows("links", "rev")).toStrictEqual([{ rev: 2 }]);
	});

	it("keeps the current title when the title is omitted", () => {
		const id = candidate([pdf, note]);
		act({ action: "update", id, title: "kept", reason: "first", members: [pdf, note] });
		expect(linkOf(act({ action: "update", id, reason: "second", members: [pdf, note] })).title).toBe("kept");
	});

	it("widens a confirmed link but never narrows it", () => {
		const id = candidate([MESSAGE, pdf]);
		act({ action: "update", id, reason: "the channel matters", members: [CHANNEL, pdf] });
		expect(refuse({ action: "update", id, reason: "back to one message", members: [MESSAGE, pdf] }).code).toBe(
			"slipbox-invalid",
		);
		expect(refuse({ action: "update", id, reason: "one page only", members: [CHANNEL, `${pdf}#page=4`] }).code).toBe(
			"slipbox-invalid",
		);
	});

	it("cannot drop a member", () => {
		const id = candidate([pdf, note, other]);
		const error = refuse({ action: "update", id, reason: "only two now", members: [pdf, note] });
		expect(error.code).toBe("slipbox-invalid");
		expect(rows("links", "rev")).toStrictEqual([{ rev: 1 }]);
	});

	it("refuses a set a confirmed link already holds", () => {
		candidate([pdf, note]);
		const first = linkOf(act({ action: "create", reason: "settled", members: [docs, note] }));
		const error = refuse({ action: "create", reason: "again", members: [pdf, note] });
		expect(error.code).toBe("slipbox-link-exists");
		expect(error.link).toStrictEqual(first);
	});

	it("refuses fewer than two members and more than fifty", () => {
		candidate([pdf, note]);
		expect(refuse({ action: "create", reason: "r", members: [pdf] }).code).toBe("slipbox-invalid");
		expect(refuse({ action: "create", reason: "r", members: [pdf, pdf] }).code).toBe("slipbox-invalid");
		const pages = Array.from({ length: 51 }, (_, index) => `${pdf}#page=${index + 1}`);
		for (const page of pages) use({ sources: [page], reason: "r" });
		expect(refuse({ action: "create", reason: "r", members: pages }).code).toBe("slipbox-invalid");
		expect(linkOf(act({ action: "create", reason: "r", members: pages.slice(1) })).members).toHaveLength(50);
	});

	it("refuses a title over a hundred characters", () => {
		candidate([pdf, note]);
		expect(refuse({ action: "create", reason: "r", title: "t".repeat(101), members: [pdf, note] }).code).toBe(
			"slipbox-invalid",
		);
	});

	it("refuses a member never used and accepts its folder or channel", () => {
		candidate([MESSAGE, pdf]);
		expect(refuse({ action: "create", reason: "r", members: [other, pdf] }).code).toBe("slipbox-invalid");
		expect(linkOf(act({ action: "create", reason: "r", members: [docs, CHANNEL] })).status).toBe("confirmed");
	});

	it("refuses a parent above the search roots or above a datasource instance", () => {
		candidate([MESSAGE, pdf]);
		for (const member of ["/", "/home", "/slack", root]) {
			expect(refuse({ action: "create", reason: "r", members: [member, pdf] }).code).toBe("slipbox-invalid");
		}
	});

	it("refuses a channel no used message belongs to", () => {
		candidate([MESSAGE, pdf]);
		expect(refuse({ action: "create", reason: "r", members: ["/slack/work#channel=C2", pdf] }).code).toBe(
			"slipbox-invalid",
		);
		expect(refuse({ action: "create", reason: "r", members: [SECOND_MESSAGE, pdf] }).code).toBe("slipbox-invalid");
	});

	it("refuses a page zero member", () => {
		const id = candidate([pdf, note]);
		expect(refuse({ action: "update", id, reason: "r", members: [`${pdf}#page=0`, note] }).code).toBe(
			"slipbox-invalid",
		);
		expect(linkOf(act({ action: "update", id, reason: "r", members: [`${pdf}#page=1`, note] })).status).toBe(
			"confirmed",
		);
	});

	it("takes a URL member only when the same URL was used", () => {
		candidate([URL, pdf]);
		expect(linkOf(act({ action: "create", reason: "r", members: [URL, pdf] })).status).toBe("confirmed");
		expect(refuse({ action: "create", reason: "r", members: ["https://example.com", pdf] }).code).toBe(
			"slipbox-invalid",
		);
	});

	it("refuses an unknown id and names a hidden link without describing it", () => {
		const id = candidate([pdf, note]);
		expect(refuse({ action: "update", id: id + 50, reason: "r", members: [pdf, note] }).code).toBe(
			"slipbox-not-found",
		);
		hidden.add(note);
		const error = refuse({ action: "update", id, reason: "r", members: [pdf, note] });
		expect(error.code).toBe("slipbox-hidden");
		expect(error.link).toStrictEqual({ id, hidden: true });
		expect(JSON.stringify(error.link) + error.message).not.toContain(note);
	});

	it("creates no database file and changes nothing when a check fails", () => {
		expect(refuse({ action: "create", reason: "r", members: [pdf, note] }).code).toBe("slipbox-invalid");
		expect(existsSync(dbPath)).toBe(false);
		const id = candidate([pdf, note]);
		expect(refuse({ action: "update", id, reason: "r", members: [pdf, other] }).code).toBe("slipbox-invalid");
		expect(rows("links", "id, status, rev")).toStrictEqual([{ id, status: "candidate", rev: 1 }]);
		expect(
			rows("members", "address")
				.map((row) => row.address)
				.sort(),
		).toStrictEqual([note, pdf].sort());
	});
});

describe("delete", () => {
	it("cuts a candidate or a confirmed link with the reason", () => {
		for (const sources of [
			[pdf, note],
			[pdf, other],
		]) {
			const id = candidate(sources);
			const link = linkOf(act({ action: "delete", id, reason: "another  customer\nentirely" }));
			expect(link.status).toBe("cut");
			expect(link.reason).toBe("another customer entirely");
			expect(Date.parse(String(link.cutAt))).toBeGreaterThan(0);
		}
		expect(rows("history", "action").map((row) => row.action)).toStrictEqual([
			"create",
			"delete",
			"create",
			"delete",
		]);
	});

	it("leaves an already cut link alone and adds no revision", () => {
		const id = candidate([pdf, note]);
		act({ action: "delete", id, reason: "first" });
		const link = linkOf(act({ action: "delete", id, reason: "second" }));
		expect(link.reason).toBe("first");
		expect(rows("links", "rev")).toStrictEqual([{ rev: 2 }]);
	});

	it("cuts one member and keeps the link live", () => {
		const id = candidate([pdf, note, other]);
		const link = linkOf(act({ action: "delete", id, member: note, reason: "that note is unrelated" }));
		expect(link.status).toBe("candidate");
		const cut = link.members.find((member) => member.address === note);
		expect(cut?.cutReason).toBe("that note is unrelated");
		expect(Date.parse(String(cut?.cutAt))).toBeGreaterThan(0);
		expect(lines(note)[0]).toContain(`cut #${id}:`);
		expect(lines(pdf)[0]).toContain(`candidate #${id}:`);
	});

	it("refuses a member on a two member link, a cut member and a cut link", () => {
		const two = candidate([pdf, note]);
		expect(refuse({ action: "delete", id: two, member: note, reason: "r" }).code).toBe("slipbox-invalid");
		const three = candidate([pdf, note, other]);
		act({ action: "delete", id: three, member: note, reason: "unrelated" });
		expect(refuse({ action: "delete", id: three, member: note, reason: "again" }).code).toBe("slipbox-invalid");
		expect(refuse({ action: "delete", id: three, member: join(docs, "gone.md"), reason: "r" }).code).toBe(
			"slipbox-invalid",
		);
		act({ action: "delete", id: three, reason: "whole link" });
		expect(refuse({ action: "delete", id: three, member: other, reason: "r" }).code).toBe("slipbox-invalid");
	});

	it("refuses a delete without a reason", () => {
		const id = candidate([pdf, note]);
		expect(refuse({ action: "delete", id }).code).toBe("slipbox-invalid");
		expect(rows("links", "status")).toStrictEqual([{ status: "candidate" }]);
	});

	it("keeps a candidate with a cut member past the twenty run window", () => {
		const id = candidate([pdf, note, other]);
		act({ action: "delete", id, member: note, reason: "unrelated" });
		const plain = candidate([pdf, other], "plain candidate");
		const s = store();
		for (let index = 0; index < 21; index++) s.recordRun([join(docs, "203.md")], "filler");
		expect(lines(pdf).map((line) => line.split(" ")[1])).toStrictEqual([`#${id}:`]);
		expect(lines(pdf).some((line) => line.includes(`#${plain}`))).toBe(false);
	});
});

describe("cut pairs and restore", () => {
	function cutPair(): number {
		const id = candidate([`${pdf}#page=4`, MESSAGE]);
		act({ action: "update", id, reason: "page four answers the channel", members: [`${pdf}#page=4`, CHANNEL] });
		act({ action: "delete", id, reason: "that channel moved on" });
		return id;
	}

	it("refuses members a cut pair covers and names the cut link", () => {
		const id = cutPair();
		candidate([`${pdf}#page=4`, MESSAGE, other]);
		const error = refuse({ action: "create", reason: "again", members: [`${pdf}#page=4`, MESSAGE] });
		expect(error.code).toBe("slipbox-link-suppressed");
		expect(error.link?.id).toBe(id);
		const link = error.link as SlipboxLinkInfo;
		expect(link.reason).toBe("that channel moved on");
		expect(Date.parse(String(link.cutAt))).toBeGreaterThan(0);
		expect(refuse({ action: "create", reason: "wider", members: [`${pdf}#page=4`, MESSAGE, other] }).code).toBe(
			"slipbox-link-suppressed",
		);
	});

	it("refuses confirming a candidate that a cut pair covers", () => {
		cutPair();
		const id = candidate([`${pdf}#page=4`, MESSAGE]);
		expect(refuse({ action: "update", id, reason: "confirm", members: [`${pdf}#page=4`, MESSAGE] }).code).toBe(
			"slipbox-link-suppressed",
		);
	});

	it("a cut on one page does not block the whole file or another page", () => {
		cutPair();
		candidate([pdf, MESSAGE]);
		candidate([`${pdf}#page=9`, MESSAGE]);
		expect(linkOf(act({ action: "create", reason: "page nine", members: [`${pdf}#page=9`, MESSAGE] })).status).toBe(
			"confirmed",
		);
		expect(linkOf(act({ action: "create", reason: "whole file", members: [pdf, MESSAGE] })).status).toBe("confirmed");
	});

	it("a cut member blocks a pair with each live member of its link", () => {
		const id = candidate([pdf, note, other]);
		act({ action: "delete", id, member: note, reason: "unrelated" });
		candidate([note, other]);
		expect(refuse({ action: "create", reason: "around the cut", members: [note, other] }).code).toBe(
			"slipbox-link-suppressed",
		);
	});

	it("restore revives the same cut record as confirmed and keeps the cut in history", () => {
		const id = cutPair();
		const link = linkOf(
			act({
				action: "update",
				id,
				reason: "the user asked for it back",
				members: [`${pdf}#page=4`, CHANNEL],
				restore: true,
			}),
		);
		expect(link.id).toBe(id);
		expect(link.status).toBe("confirmed");
		expect(link.cutAt).toBeUndefined();
		expect(lines(pdf).some((line) => line.startsWith("cut #"))).toBe(false);
		const history = act({ action: "history", id }) as HistoryResponse;
		expect(history.entries.map((entry) => [entry.status, entry.reason])).toStrictEqual([
			["confirmed", "the user asked for it back"],
			["cut", "that channel moved on"],
			["confirmed", "page four answers the channel"],
			["candidate", "used in one answer"],
		]);
	});

	it("refuses an update on a cut link without restore", () => {
		const id = cutPair();
		const error = refuse({ action: "update", id, reason: "back", members: [`${pdf}#page=4`, CHANNEL] });
		expect(error.code).toBe("slipbox-link-suppressed");
		expect(error.link?.id).toBe(id);
	});

	it("refuses restore on create and on another link", () => {
		const id = cutPair();
		candidate([`${pdf}#page=4`, MESSAGE]);
		expect(refuse({ action: "create", reason: "r", members: [`${pdf}#page=4`, MESSAGE], restore: true }).code).toBe(
			"slipbox-invalid",
		);
		const second = candidate([`${pdf}#page=4`, MESSAGE, other], "another set");
		const error = refuse({
			action: "update",
			id: second,
			reason: "r",
			members: [`${pdf}#page=4`, MESSAGE, other],
			restore: true,
		});
		expect(error.code).toBe("slipbox-link-suppressed");
		expect(error.link?.id).toBe(id);
	});

	it("restoring a cut member clears its cut reason and keeps another one cut", () => {
		const id = candidate([pdf, note, other, MESSAGE]);
		act({ action: "delete", id, member: note, reason: "unrelated note" });
		act({ action: "delete", id, member: MESSAGE, reason: "unrelated message" });
		expect(refuse({ action: "update", id, reason: "back", members: [pdf, note, other] }).code).toBe(
			"slipbox-link-suppressed",
		);
		const link = linkOf(
			act({ action: "update", id, reason: "the note belongs", members: [pdf, note, other], restore: true }),
		);
		expect(link.members.find((member) => member.address === note)?.cutReason).toBeUndefined();
		expect(link.members.find((member) => member.address === MESSAGE)?.cutReason).toBe("unrelated message");
	});
});

describe("history", () => {
	it("returns the newest twenty entries and reads rows written without titles", () => {
		const id = candidate([pdf, note]);
		withDb((db) => {
			const insert = db.prepare(
				"INSERT INTO history (link, rev, action, content, created_ms) VALUES (?, ?, ?, ?, ?)",
			);
			for (let rev = 2; rev <= 25; rev++) {
				insert.run(
					id,
					rev,
					"update",
					JSON.stringify({ status: "confirmed", reason: `r${rev}`, members: [pdf, note] }),
					rev,
				);
			}
		});
		const response = act({ action: "history", id }) as HistoryResponse;
		expect(response.entries).toHaveLength(20);
		expect(response.entries.map((entry) => entry.rev)).toStrictEqual(
			Array.from({ length: 20 }, (_, index) => 25 - index),
		);
		expect(response.entries[0]?.members).toStrictEqual([{ address: pdf }, { address: note }]);
		expect(response.entries[0]?.createdAt).toBe(new Date(25).toISOString());
	});

	it("reads an expired candidate by id and creates no database file", () => {
		const id = candidate([pdf, note]);
		const s = store();
		for (let index = 0; index < 21; index++) s.recordRun([other], "filler");
		expect((act({ action: "history", id }) as HistoryResponse).entries).toHaveLength(1);
		rmSync(dbPath, { force: true });
		expect(refuse({ action: "history", id }).code).toBe("slipbox-not-found");
		expect(existsSync(dbPath)).toBe(false);
	});

	it("refuses a hidden link and a missing id", () => {
		const id = candidate([pdf, note]);
		expect(refuse({ action: "history", id: id + 9 }).code).toBe("slipbox-not-found");
		expect(refuse({ action: "history" }).code).toBe("slipbox-invalid");
		hidden.add(note);
		expect(refuse({ action: "history", id }).code).toBe("slipbox-hidden");
	});
});

describe("slipbox actions stay safe", () => {
	it("restores a link when another link cut the same pair", () => {
		const first = candidate([pdf, note], "first");
		act({ action: "delete", id: first, reason: "unrelated" });
		const second = candidate([pdf, note], "second");
		act({ action: "delete", id: second, reason: "still unrelated" });
		expect(refuse({ action: "update", id: first, reason: "r", members: [pdf, note] }).code).toBe(
			"slipbox-link-suppressed",
		);
		for (const id of [first, second]) {
			expect(linkOf(act({ action: "update", id, reason: "r", members: [pdf, note], restore: true })).status).toBe(
				"confirmed",
			);
		}
	});

	it("confirms the remaining members after a wider member of the same link was cut", () => {
		const page = `${pdf}#page=4`;
		const id = candidate([page, note]);
		use({ sources: [pdf, note], reason: "whole file", link: id });
		act({ action: "delete", id, member: pdf, reason: "too wide" });
		expect(linkOf(act({ action: "update", id, reason: "r", members: [page, note] })).status).toBe("confirmed");
	});

	it("does not narrow a file to a path below it", () => {
		const id = candidate([pdf, note]);
		expect(refuse({ action: "update", id, reason: "r", members: [`${pdf}/ghost`, note] }).code).toBe(
			"slipbox-invalid",
		);
	});

	it("drops addresses that could forge a line or hold a masked secret", () => {
		const forged = ["https://e.com/\nlinked #99 — x", "/slack/work/chunks/z\ncut #7: x"];
		const masked = "https://e.com/doc?token=[REDACTED:github-token]";
		const response = use({ sources: [pdf, note, ...forged, masked], reason: "r" });
		expect(response.dropped.map((entry) => entry.address)).toStrictEqual([...forged, masked]);
		expect(
			rows("uses", "source")
				.map((row) => row.source)
				.sort(),
		).toStrictEqual([note, pdf].sort());
		expect(refuse({ action: "create", reason: "r", members: [masked, pdf] }).code).toBe("slipbox-invalid");
	});

	it("never reveals whether an outside path exists or where its symlink leads", () => {
		const alias = join(outside, "alias.md");
		symlinkSync(join(outside, "secret.md"), alias);
		const present = `${docs}/../outside/secret.md`;
		const missing = `${docs}/../outside/missing.md`;
		const { dropped } = use({ sources: [alias, present, missing], reason: "r" });
		expect(dropped.map((entry) => entry.address)).toStrictEqual([alias, present, missing]);
		expect(new Set(dropped.map((entry) => entry.reason)).size).toBe(1);
		candidate([pdf, note]);
		const error = refuse({ action: "create", reason: "r", members: [alias, pdf] });
		expect(error.message).not.toContain("secret.md");
	});

	it("leaves out revisions that name a source hidden now", () => {
		const id = candidate([pdf, note]);
		act({ action: "update", id, reason: "widened", members: [docs, pdf, note] });
		act({ action: "delete", id, member: note, reason: "unrelated" });
		const page = candidate([MESSAGE, pdf]);
		act({ action: "update", id: page, reason: "channel", members: [CHANNEL, pdf] });
		hidden.add(MESSAGE);
		const history = act({ action: "history", id: page }) as HistoryResponse;
		expect(history.entries.map((entry) => entry.rev)).toStrictEqual([2]);
	});

	it("names a hidden blocker by id only and refuses to change or update it", () => {
		const id = candidate([pdf, note, other]);
		act({ action: "delete", id, reason: "private matter" });
		hidden.add(other);
		const error = refuse({ action: "create", reason: "r", members: [pdf, note] });
		expect(error.code).toBe("slipbox-link-suppressed");
		expect(error.link).toStrictEqual({ id, hidden: true });
		expect(error.message).not.toContain("private matter");
		expect(refuse({ action: "delete", id, reason: "r" }).code).toBe("slipbox-hidden");
		hidden.clear();
		const open = candidate([MESSAGE, other]);
		hidden.add(other);
		expect(use({ sources: [pdf, MESSAGE], reason: "r", link: open }).link).not.toBe(open);
	});

	it("blocks every pair of a wholly cut link", () => {
		const id = candidate([pdf, note, other]);
		act({ action: "delete", id, reason: "unrelated" });
		for (const members of [
			[pdf, note],
			[pdf, other],
			[note, other],
		]) {
			expect(refuse({ action: "create", reason: "r", members }).code).toBe("slipbox-link-suppressed");
		}
	});

	it("takes id as the link of used and records the change in history", () => {
		const id = candidate([pdf, note]);
		expect(use({ sources: [other, pdf], reason: "more", id }).link).toBe(id);
		const history = act({ action: "history", id }) as HistoryResponse;
		expect(history.entries.map((entry) => [entry.rev, entry.action, entry.members.length])).toStrictEqual([
			[2, "used", 3],
			[1, "create", 2],
		]);
	});

	it("starts a new candidate when the named one would outgrow the member cap", () => {
		const pages = Array.from({ length: 49 }, (_, index) => `${pdf}#page=${index + 1}`);
		const id = candidate(pages);
		expect(use({ sources: [note, other], reason: "r", link: id }).link).not.toBe(id);
	});
});
