import { existsSync, mkdirSync, realpathSync } from "node:fs";
import { dirname } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { splitReadFragment } from "../agent/parsed-mirror-tools.ts";
import type { RetrievalResult } from "../retrieval/types.ts";

export interface SlipboxEvidence {
	readonly source: string;
	readonly method?: string;
	readonly pageStart?: number;
	readonly pageEnd?: number;
	readonly section?: string;
}

export interface SlipboxStoreOptions {
	readonly path: string;
	readonly isDatasourceAddress: (address: string) => boolean;
	readonly isVisible: (address: string) => boolean;
}

export interface SlipboxRecord {
	readonly run: number;
	readonly link?: number;
}

export function slipboxPath(memoryPath: string): string {
	return `${memoryPath}.slipbox.db`;
}

export const SLIPBOX_CANDIDATE_WINDOW = 20;
export const SLIPBOX_MAX_REASON_CHARS = 180;

const LINE_REASON_CHARS = 100;
const LINE_PARTNERS = 2;
const LINES_PER_RESULT = 10;
const LINE_BUDGET = 2_000;
const OVERFLOW_RESERVE = 48;
const CAP_NOTE_COST = 12;

const WEB_ADDRESS = /^https?:\/\//iu;
const CHANNEL_FRAGMENT = /^(.+)#channel=([^#]*)$/su;
const DECIMAL_INTEGER = /^\d+$/u;
const CHUNK_CHANNEL = /^(?:\/[^/]+){2}\/chunks\/([^/-]+)-[^/]*$/u;
const DISPLAY_UNSAFE = /[%#\r\n]/gu;
const DISPLAY_ESCAPES: Readonly<Record<string, string>> = {
	"%": "%25",
	"#": "%23",
	"\n": "%0A",
	"\r": "%0D",
};
const WHITESPACE_RUN = /\s+/gu;

const SCHEMA = `PRAGMA busy_timeout = 5000;
PRAGMA journal_mode = WAL;
CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY AUTOINCREMENT, created_ms INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS uses (run INTEGER NOT NULL, source TEXT NOT NULL, PRIMARY KEY (run, source));
CREATE INDEX IF NOT EXISTS uses_source ON uses (source, run);
CREATE TABLE IF NOT EXISTS links (
  id INTEGER PRIMARY KEY AUTOINCREMENT, status TEXT NOT NULL, reason TEXT NOT NULL, title TEXT,
  rev INTEGER NOT NULL, last_run INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS members (
  link INTEGER NOT NULL, address TEXT NOT NULL, cut_reason TEXT, PRIMARY KEY (link, address));
CREATE TABLE IF NOT EXISTS history (link INTEGER NOT NULL, rev INTEGER NOT NULL, action TEXT NOT NULL,
  content TEXT NOT NULL, created_ms INTEGER NOT NULL, PRIMARY KEY (link, rev));`;

type SlipboxCondition = "page" | "section" | "channel";

interface ParsedAddress {
	readonly base: string;
	readonly key?: SlipboxCondition;
	readonly value?: string;
}

export interface SlipboxTarget {
	readonly source: string;
	readonly metadata: Readonly<Record<string, unknown>>;
}

interface SlipboxMember {
	readonly address: string;
	readonly cutReason?: string;
}

interface SlipboxLink {
	readonly id: number;
	readonly status: string;
	readonly reason: string;
	readonly lastRun: number;
	readonly members: readonly SlipboxMember[];
}

type LineKind = "confirmed" | "cut" | "candidate";

const KIND_ORDER: Readonly<Record<LineKind, number>> = { confirmed: 0, cut: 1, candidate: 2 };

interface LineEntry {
	readonly index: number;
	readonly order: number;
	readonly lastRun: number;
	readonly id: number;
	readonly line: string;
}

function isWebAddress(address: string): boolean {
	return WEB_ADDRESS.test(address);
}

function decodeValue(value: string): string | undefined {
	try {
		return decodeURIComponent(value);
	} catch {
		return undefined;
	}
}

function canonicalValue(value: string): string {
	return encodeURIComponent(decodeValue(value) ?? value);
}

function collapse(text: string): string {
	return text.replace(WHITESPACE_RUN, " ").trim();
}

function clip(text: string, max: number, ellipsis = ""): string {
	if (text.length <= max) return text;
	const head = text.slice(0, max);
	const code = head.charCodeAt(max - 1);
	return `${code >= 0xd800 && code <= 0xdbff ? head.slice(0, -1) : head}${ellipsis}`;
}

function joinLine(parts: readonly (string | undefined)[]): string {
	return parts.filter((part): part is string => part !== undefined && part.length > 0).join(" ");
}

function splitCondition(address: string): ParsedAddress | undefined {
	const fragment = splitReadFragment(address);
	if (fragment !== undefined) {
		if (fragment.key !== "page") {
			return { base: fragment.path, key: "section", value: canonicalValue(fragment.value) };
		}
		return DECIMAL_INTEGER.test(fragment.value)
			? { base: fragment.path, key: "page", value: String(Number(fragment.value)) }
			: undefined;
	}
	const [, base, value] = CHANNEL_FRAGMENT.exec(address) ?? [];
	return base === undefined || value === undefined
		? undefined
		: { base, key: "channel", value: canonicalValue(value) };
}

function conditionAddress({ base, key, value }: ParsedAddress): string {
	return key === undefined ? base : `${base}#${key}=${value}`;
}

export class SlipboxStore {
	private readonly options: SlipboxStoreOptions;

	private readonly parsed = new Map<string, ParsedAddress>();

	constructor(options: SlipboxStoreOptions) {
		this.options = options;
	}

	addressOf(evidence: SlipboxEvidence): string {
		const source = evidence.source.trim();
		try {
			if (isWebAddress(source)) return source;
			if (this.options.isDatasourceAddress(source)) return source;
			const base = this.realPath(source) ?? source;
			const { method, pageStart, pageEnd, section } = evidence;
			if (method === "read" && pageStart !== undefined && pageEnd !== undefined && pageEnd > pageStart) return base;
			if (pageStart !== undefined) return `${base}#page=${pageStart}`;
			return section === undefined ? base : `${base}#section=${encodeURIComponent(section)}`;
		} catch {
			return source;
		}
	}

	matches(member: string, target: SlipboxTarget): boolean {
		const { base, key, value } = this.parse(member);
		if (isWebAddress(base)) return target.source === base;
		if (isWebAddress(target.source)) return false;
		if (target.source !== base && !target.source.startsWith(`${base}/`)) return false;
		if (key === undefined || value === undefined) return true;
		const wanted = decodeValue(value);
		if (wanted === undefined) return false;
		if (key === "page") {
			const { pageStart, pageEnd } = target.metadata;
			const page = Number(wanted);
			return typeof pageStart === "number" && typeof pageEnd === "number" && pageStart <= page && page <= pageEnd;
		}
		return key === "section" ? target.metadata.section === wanted : target.metadata.channelId === wanted;
	}

	covers(wide: string, narrow: string): boolean {
		return this.matches(wide, this.selfTarget(narrow));
	}

	candidateReasons(sources: readonly string[]): readonly string[] | undefined {
		const addresses = this.prepare(sources);
		if (addresses.length < 2) return undefined;
		if (!existsSync(this.options.path)) return [];
		const db = this.open();
		try {
			const floor = this.windowFloor(db);
			const links = this.loadLinks(db);
			if (links.some((link) => link.status === "confirmed" && this.coveredBy(addresses, live(link)))) {
				return undefined;
			}
			return links
				.filter(
					(link) => link.status === "candidate" && link.lastRun > floor && this.sameSet(addresses, live(link)),
				)
				.map((link) => link.reason);
		} finally {
			db.close();
		}
	}

	recordRun(sources: readonly string[], reason: string): SlipboxRecord | undefined {
		const addresses = this.prepare(sources);
		if (addresses.length === 0) return undefined;
		const text = clip(collapse(reason), SLIPBOX_MAX_REASON_CHARS);
		const db = this.open();
		try {
			db.exec("BEGIN IMMEDIATE");
			try {
				const now = Date.now();
				const run = Number(db.prepare("INSERT INTO runs (created_ms) VALUES (?)").run(now).lastInsertRowid);
				const use = db.prepare("INSERT OR IGNORE INTO uses (run, source) VALUES (?, ?)");
				for (const address of addresses) use.run(run, address);
				const link = addresses.length < 2 ? undefined : this.linkFor(db, addresses, text, run, now);
				db.exec("COMMIT");
				return link === undefined ? { run } : { run, link };
			} catch (error) {
				db.exec("ROLLBACK");
				throw error;
			}
		} finally {
			db.close();
		}
	}

	annotate(results: readonly RetrievalResult[]): RetrievalResult[] {
		const out = results.map((result) => {
			const metadata = { ...result.metadata };
			delete metadata.slipbox;
			return { ...result, metadata };
		});
		if (!existsSync(this.options.path)) return out;
		const db = this.open();
		let floor: number;
		let links: readonly SlipboxLink[];
		try {
			floor = this.windowFloor(db);
			links = this.loadLinks(db);
		} finally {
			db.close();
		}
		for (const [index, lines] of this.spend(this.entries(out, links, floor))) {
			const result = out[index];
			if (result !== undefined) result.metadata.slipbox = lines;
		}
		return out;
	}

	private entries(results: readonly RetrievalResult[], links: readonly SlipboxLink[], floor: number): LineEntry[] {
		const entries: LineEntry[] = [];
		for (const link of links) {
			if (link.status === "candidate" && link.lastRun <= floor) continue;
			if (!link.members.every((member) => this.visible(member.address))) continue;
			for (const [index, result] of results.entries()) {
				if (isWebAddress(result.source)) continue;
				const hit = this.line(link, result);
				if (hit === undefined) continue;
				entries.push({ index, order: KIND_ORDER[hit.kind], lastRun: link.lastRun, id: link.id, line: hit.line });
				break;
			}
		}
		entries.sort((a, b) => a.order - b.order || b.lastRun - a.lastRun || b.id - a.id);
		return entries;
	}

	private line(link: SlipboxLink, result: RetrievalResult): { kind: LineKind; line: string } | undefined {
		const matched = link.members.filter((member) => this.matches(member.address, result));
		if (matched.length === 0) return undefined;
		const partners = this.partners(
			link.members.filter((member) => member.cutReason === undefined && !matched.includes(member)),
		);
		const cutMember = matched.find((member) => member.cutReason !== undefined);
		const cutReason = cutMember?.cutReason ?? (link.status === "cut" ? link.reason : undefined);
		if (cutReason !== undefined) {
			const reason = clip(cutReason, LINE_REASON_CHARS, "…");
			return { kind: "cut", line: joinLine([`cut #${link.id}:`, partners, "—", `reason: ${reason}`]) };
		}
		const reason = clip(link.reason, LINE_REASON_CHARS, "…");
		if (link.status === "confirmed") {
			const with_ = partners.length === 0 ? undefined : `· with: ${partners}`;
			return { kind: "confirmed", line: joinLine([`linked #${link.id}`, "—", reason, with_]) };
		}
		return { kind: "candidate", line: joinLine([`candidate #${link.id}:`, partners, "—", reason]) };
	}

	private partners(members: readonly SlipboxMember[]): string {
		const shown = members.slice(0, LINE_PARTNERS).map((member) => this.display(member.address));
		const rest = members.length - shown.length;
		return rest > 0 ? `${shown.join(", ")} +${rest} more` : shown.join(", ");
	}

	private spend(entries: readonly LineEntry[]): Map<number, string[]> {
		const lines = new Map<number, string[]>();
		const capped = new Map<number, number>();
		let used = 0;
		let dropped = 0;
		let last: number | undefined;
		for (const [position, entry] of entries.entries()) {
			const bucket = lines.get(entry.index) ?? [];
			if (bucket.length >= LINES_PER_RESULT) {
				const seen = capped.get(entry.index) ?? 0;
				if (seen === 0) {
					if (used + CAP_NOTE_COST > LINE_BUDGET - OVERFLOW_RESERVE) {
						dropped = entries.length - position;
						break;
					}
					used += CAP_NOTE_COST;
				}
				capped.set(entry.index, seen + 1);
				continue;
			}
			if (used + entry.line.length > LINE_BUDGET - OVERFLOW_RESERVE) {
				dropped = entries.length - position;
				break;
			}
			used += entry.line.length;
			bucket.push(entry.line);
			lines.set(entry.index, bucket);
			last = entry.index;
		}
		for (const [index, count] of capped) lines.get(index)?.push(`+${count} more`);
		if (dropped > 0 && last !== undefined) lines.get(last)?.push(`+${dropped} more slipbox lines`);
		return lines;
	}

	private linkFor(
		db: DatabaseSync,
		addresses: readonly string[],
		reason: string,
		run: number,
		now: number,
	): number | undefined {
		const links = this.loadLinks(db);
		const bump =
			links.find((link) => link.status === "confirmed" && this.coveredBy(addresses, live(link))) ??
			links.find(
				(link) => link.status === "candidate" && link.reason === reason && this.sameSet(addresses, live(link)),
			);
		if (bump !== undefined) {
			db.prepare("UPDATE links SET last_run = ? WHERE id = ?").run(run, bump.id);
			return bump.id;
		}
		const created = db
			.prepare("INSERT INTO links (status, reason, title, rev, last_run) VALUES ('candidate', ?, NULL, 1, ?)")
			.run(reason, run);
		const id = Number(created.lastInsertRowid);
		const member = db.prepare("INSERT INTO members (link, address, cut_reason) VALUES (?, ?, NULL)");
		for (const address of addresses) member.run(id, address);
		db.prepare("INSERT INTO history (link, rev, action, content, created_ms) VALUES (?, 1, 'create', ?, ?)").run(
			id,
			JSON.stringify({ status: "candidate", reason, members: addresses }),
			now,
		);
		return id;
	}

	private coveredBy(addresses: readonly string[], members: readonly string[]): boolean {
		return addresses.every((address) => members.some((member) => this.covers(member, address)));
	}

	private sameSet(addresses: readonly string[], members: readonly string[]): boolean {
		const mutual = (a: string, b: string): boolean => this.covers(a, b) && this.covers(b, a);
		return (
			members.length === addresses.length &&
			addresses.every((address) => members.some((member) => mutual(member, address))) &&
			members.every((member) => addresses.some((address) => mutual(member, address)))
		);
	}

	private prepare(sources: readonly string[]): string[] {
		const unique: string[] = [];
		for (const source of sources) {
			const address = this.normalize(source);
			if (address !== undefined && !unique.includes(address)) unique.push(address);
		}
		return unique.filter((address) => !unique.some((other) => other !== address && this.covers(address, other)));
	}

	private normalize(source: string): string | undefined {
		const address = source.trim();
		if (address.length === 0) return undefined;
		if (isWebAddress(address)) return address;
		const split = splitCondition(address);
		const base = split?.base ?? address;
		if (this.options.isDatasourceAddress(base)) return split === undefined ? address : conditionAddress(split);
		const whole = this.realPath(address);
		if (whole !== undefined) return whole;
		if (split === undefined) return address;
		return conditionAddress({ ...split, base: this.realPath(split.base) ?? split.base });
	}

	private realPath(path: string): string | undefined {
		try {
			return existsSync(path) ? realpathSync(path) : undefined;
		} catch {
			return undefined;
		}
	}

	private visible(address: string): boolean {
		const { base } = this.parse(address);
		return isWebAddress(base) || this.options.isVisible(base);
	}

	private display(address: string): string {
		const { base, key, value } = this.parse(address);
		if (key !== "section" || value === undefined) return address;
		const text = decodeValue(value);
		if (text === undefined) return address;
		return `${base}#section=${text.replaceAll(DISPLAY_UNSAFE, (char) => DISPLAY_ESCAPES[char] ?? char)}`;
	}

	private parse(address: string): ParsedAddress {
		const cached = this.parsed.get(address);
		if (cached !== undefined) return cached;
		const result = this.parseAddress(address);
		this.parsed.set(address, result);
		return result;
	}

	private parseAddress(address: string): ParsedAddress {
		if (isWebAddress(address)) return { base: address };
		const split = splitCondition(address);
		if (split === undefined) return { base: address };
		if (this.options.isDatasourceAddress(split.base)) return split;
		return this.realPath(address) === undefined ? split : { base: address };
	}

	private selfTarget(address: string): SlipboxTarget {
		const { base, key, value } = this.parse(address);
		if (isWebAddress(base)) return { source: base, metadata: {} };
		const metadata: Record<string, unknown> = {};
		const decoded = value === undefined ? undefined : decodeValue(value);
		if (key === "page" && decoded !== undefined) {
			metadata.pageStart = Number(decoded);
			metadata.pageEnd = Number(decoded);
		}
		if (key === "section" && decoded !== undefined) metadata.section = decoded;
		const channel = key === "channel" ? decoded : CHUNK_CHANNEL.exec(base)?.[1];
		if (channel !== undefined) metadata.channelId = channel;
		return { source: base, metadata };
	}

	private open(): DatabaseSync {
		mkdirSync(dirname(this.options.path), { recursive: true });
		const db = new DatabaseSync(this.options.path);
		try {
			db.exec(SCHEMA);
		} catch (error) {
			db.close();
			throw error;
		}
		return db;
	}

	private windowFloor(db: DatabaseSync): number {
		const row = db.prepare("SELECT COALESCE(MAX(id), 0) AS newest FROM runs").get();
		return Number(row?.newest ?? 0) - SLIPBOX_CANDIDATE_WINDOW;
	}

	private loadLinks(db: DatabaseSync): readonly SlipboxLink[] {
		const members = new Map<number, SlipboxMember[]>();
		for (const row of db.prepare("SELECT link, address, cut_reason FROM members").all()) {
			const link = Number(row.link);
			const bucket = members.get(link) ?? [];
			bucket.push({
				address: String(row.address),
				...(typeof row.cut_reason === "string" ? { cutReason: row.cut_reason } : {}),
			});
			members.set(link, bucket);
		}
		return db
			.prepare("SELECT id, status, reason, last_run FROM links ORDER BY last_run DESC, id DESC")
			.all()
			.map((row) => ({
				id: Number(row.id),
				status: String(row.status),
				reason: String(row.reason),
				lastRun: Number(row.last_run),
				members: members.get(Number(row.id)) ?? [],
			}));
	}
}

function live(link: SlipboxLink): string[] {
	return link.members.filter((member) => member.cutReason === undefined).map((member) => member.address);
}
