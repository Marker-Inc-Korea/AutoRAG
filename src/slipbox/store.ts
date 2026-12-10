import { existsSync, mkdirSync, realpathSync } from "node:fs";
import { dirname, normalize, sep } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { isRegularFile } from "../agent/evidence-ledger.ts";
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

export type SlipboxErrorCode =
	| "slipbox-invalid"
	| "slipbox-not-found"
	| "slipbox-hidden"
	| "slipbox-link-exists"
	| "slipbox-link-suppressed";

export interface SlipboxMemberInfo {
	readonly address: string;
	readonly cutReason?: string;
	readonly cutAt?: string;
}

export interface SlipboxLinkInfo {
	readonly id: number;
	readonly status: "candidate" | "confirmed" | "cut";
	readonly title?: string;
	readonly reason: string;
	readonly members: readonly SlipboxMemberInfo[];
	readonly cutAt?: string;
}

export interface SlipboxHiddenLink {
	readonly id: number;
	readonly hidden: true;
}

export class SlipboxError extends Error {
	readonly code: SlipboxErrorCode;
	readonly link?: SlipboxLinkInfo | SlipboxHiddenLink;

	constructor(code: SlipboxErrorCode, message: string, link?: SlipboxLinkInfo | SlipboxHiddenLink) {
		super(message);
		this.name = "SlipboxError";
		this.code = code;
		if (link !== undefined) this.link = link;
	}
}

export interface SlipboxRequest {
	readonly action: "used" | "create" | "update" | "delete" | "history";
	readonly id?: number;
	readonly link?: number;
	readonly sources?: readonly string[];
	readonly members?: readonly string[];
	readonly member?: string;
	readonly reason?: string;
	readonly title?: string;
	readonly restore?: boolean;
}

export interface SlipboxHistoryEntry {
	readonly rev: number;
	readonly action: string;
	readonly createdAt: string;
	readonly status: string;
	readonly title?: string;
	readonly reason: string;
	readonly members: readonly SlipboxMemberInfo[];
}

export type SlipboxResponse =
	| {
			readonly action: "used";
			readonly run?: number;
			readonly link?: number;
			readonly links: readonly SlipboxLinkInfo[];
			readonly dropped: readonly { readonly address: string; readonly reason: string }[];
	  }
	| { readonly action: "create" | "update" | "delete"; readonly link: SlipboxLinkInfo }
	| { readonly action: "history"; readonly id: number; readonly entries: readonly SlipboxHistoryEntry[] };

export function slipboxPath(memoryPath: string): string {
	return `${memoryPath}.slipbox.db`;
}

export const SLIPBOX_CANDIDATE_WINDOW = 20;
export const SLIPBOX_MAX_REASON_CHARS = 180;

const MAX_TITLE_CHARS = 100;
const MAX_MEMBERS = 50;
const MAX_SOURCES = 50;
const HISTORY_ENTRIES = 20;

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
const CHUNK_ADDRESS = /^(?:\/[^/]+){2}\/chunks\/[^/]+$/u;
const DATASOURCE_INSTANCE = /^(?:\/[^/]+){2}(?:\/|$)/u;
const DISPLAY_UNSAFE = /[%#\r\n]/gu;
const MASKED_SECRET = /\[REDACTED:/u;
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
	readonly title?: string;
	readonly members: readonly SlipboxMember[];
}

const IN_WINDOW =
	"(status != 'candidate' OR last_run > ? OR EXISTS (SELECT 1 FROM members gone WHERE gone.link = links.id AND gone.cut_reason IS NOT NULL))";

type LineKind = "confirmed" | "cut" | "candidate";

const KIND_ORDER: Readonly<Record<LineKind, number>> = { confirmed: 0, cut: 1, candidate: 2 };

interface LineEntry {
	readonly index: number;
	readonly order: number;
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
			if (method === "read" && (pageStart === undefined || pageStart !== pageEnd)) return base;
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
		if (target.source !== base && !target.source.startsWith(`${base}/`) && !target.source.startsWith(base + sep)) {
			return false;
		}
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
			const links = this.loadLinks(db, this.windowFloor(db));
			if (links.some((link) => link.status === "confirmed" && this.coveredBy(addresses, live(link)))) {
				return undefined;
			}
			return links
				.filter((link) => link.status === "candidate" && sameSet(addresses, live(link)))
				.map((link) => link.reason);
		} finally {
			db.close();
		}
	}

	recordRun(sources: readonly string[], reason: string): SlipboxRecord | undefined {
		const addresses = this.prepare(sources);
		if (addresses.length === 0) return undefined;
		const text = clip(collapse(reason), SLIPBOX_MAX_REASON_CHARS).trimEnd();
		return this.transact((db) => {
			const { run, link } = this.record(db, addresses, text, undefined);
			return link === undefined ? { run } : { run, link: link.id };
		});
	}

	act(request: SlipboxRequest): SlipboxResponse {
		switch (request.action) {
			case "used":
				return this.used(request);
			case "create":
				return this.change(undefined, (db) => this.save(db, "create", request, undefined));
			case "history": {
				const id = requireId(request.id);
				return this.change(id, (db) => this.readHistory(db, id));
			}
			case "update": {
				const id = requireId(request.id);
				return this.change(id, (db) => this.save(db, "update", request, this.visibleLink(db, id)));
			}
			case "delete": {
				const id = requireId(request.id);
				return this.change(id, (db) => this.remove(db, this.visibleLink(db, id), request));
			}
		}
		throw new SlipboxError("slipbox-invalid", "Unknown slipbox action.");
	}

	private used(request: SlipboxRequest): SlipboxResponse {
		const reason = requireText(request.reason, SLIPBOX_MAX_REASON_CHARS, "reason");
		const sources = request.sources;
		if (!Array.isArray(sources) || sources.length === 0 || sources.length > MAX_SOURCES) {
			throw new SlipboxError("slipbox-invalid", `sources must hold between 1 and ${MAX_SOURCES} addresses.`);
		}
		const given = request.link ?? request.id;
		const requested = given === undefined ? undefined : requireId(given);
		const dropped: { address: string; reason: string }[] = [];
		const seen: string[] = [];
		for (const source of sources) {
			const address = typeof source === "string" ? this.normalize(source) : undefined;
			if (address === undefined) {
				dropped.push({ address: String(source), reason: "not an address" });
				continue;
			}
			const why = this.unusable(address);
			if (why !== undefined) dropped.push({ address: source, reason: why });
			else if (!seen.includes(address)) seen.push(address);
		}
		const kept = seen.filter((address) => !seen.some((other) => other !== address && this.covers(address, other)));
		for (const address of seen) {
			if (!kept.includes(address)) dropped.push({ address, reason: "a narrower address in this call covers it" });
		}
		if (kept.length === 0) return { action: "used", links: [], dropped };
		return this.transact((db) => {
			const candidate = requested === undefined ? undefined : this.usableCandidate(db, requested, kept.length);
			const { run, link } = this.record(db, kept, reason, candidate);
			const created = link?.candidate === true ? link.id : undefined;
			return {
				action: "used",
				run,
				...(created !== undefined ? { link: created } : {}),
				links: this.hitLinks(db, kept, created),
				dropped,
			};
		});
	}

	private usableCandidate(db: DatabaseSync, id: number, adding: number): SlipboxLink | undefined {
		const link = this.loadLink(db, id);
		if (link?.status !== "candidate" || this.hidden(link)) return undefined;
		return link.members.length + adding <= MAX_MEMBERS ? link : undefined;
	}

	private hitLinks(db: DatabaseSync, addresses: readonly string[], exclude: number | undefined): SlipboxLinkInfo[] {
		return this.loadLinks(db, this.windowFloor(db))
			.filter(
				(link) =>
					(link.id !== exclude ||
						link.members.some(
							(member) =>
								member.cutReason !== undefined &&
								addresses.some((address) => this.covers(member.address, address)),
						)) &&
					!this.hidden(link) &&
					link.members.some((member) => addresses.some((address) => this.covers(member.address, address))),
			)
			.map((link) => this.describe(db, link));
	}

	private unusable(address: string): string | undefined {
		const { base, key, value } = this.parse(address);
		if (MASKED_SECRET.test(address)) return "a masked secret makes this address unusable";
		if (isWebAddress(base)) return undefined;
		if (key === "channel") return "a whole channel is not one source";
		if (key === "page" && value === "0") return "page numbers start at 1";
		if (this.options.isDatasourceAddress(base)) {
			return CHUNK_ADDRESS.test(base) ? undefined : "not one datasource message";
		}
		if (!this.visible(address)) return "not inside a configured search folder or datasource";
		return isRegularFile(base) ? undefined : "not a regular file";
	}

	private readHistory(db: DatabaseSync, id: number): SlipboxResponse {
		this.visibleLink(db, id);
		const entries = db
			.prepare("SELECT rev, action, content, created_ms FROM history WHERE link = ? ORDER BY rev DESC LIMIT ?")
			.all(id, HISTORY_ENTRIES)
			.map((row) => ({
				rev: Number(row.rev),
				action: String(row.action),
				createdAt: new Date(Number(row.created_ms)).toISOString(),
				...snapshotOf(row.content),
			}))
			.filter((entry) => entry.members.every((member) => this.visible(member.address)));
		return { action: "history", id, entries };
	}

	private save(
		db: DatabaseSync,
		action: "create" | "update",
		request: SlipboxRequest,
		link: SlipboxLink | undefined,
	): SlipboxResponse {
		const reason = requireText(request.reason, SLIPBOX_MAX_REASON_CHARS, "reason");
		const title = request.title === undefined ? undefined : requireText(request.title, MAX_TITLE_CHARS, "title");
		const restore = request.restore === true;
		if (restore && link === undefined) {
			throw new SlipboxError("slipbox-invalid", "create cannot restore; call update on the cut link instead.");
		}
		const members = this.resolve(request.members);
		const confirming = link?.status === "candidate";
		for (const address of members) this.requireMember(db, address, link, confirming);
		if (link !== undefined) this.requireContinuity(link, members, confirming);
		if (link === undefined) {
			const same = this.loadLinks(db).find(
				(other) => other.status === "confirmed" && this.coveredBy(members, live(other)),
			);
			if (same !== undefined) {
				throw new SlipboxError(
					"slipbox-link-exists",
					this.hidden(same)
						? hiddenMessage(same.id)
						: `Link #${same.id} already holds these sources; update it instead.`,
					this.report(db, same),
				);
			}
		}
		if (link !== undefined && !restore) {
			const revived =
				link.status === "cut" ||
				link.members.some((member) => member.cutReason !== undefined && members.includes(member.address));
			if (revived) {
				throw new SlipboxError(
					"slipbox-link-suppressed",
					link.status === "cut"
						? `Link #${link.id} is cut; ask the user first, then call update with restore.`
						: `members include a source that was cut from link #${link.id}; leave it out, or ask the user and call update with restore.`,
					this.report(db, link),
				);
			}
		}
		const blocker = this.blocked(db, members, link, restore);
		if (blocker !== undefined) {
			throw new SlipboxError(
				"slipbox-link-suppressed",
				this.hidden(blocker)
					? hiddenMessage(blocker.id)
					: `Link #${blocker.id} cut these sources apart; ask the user first, then restore that link.`,
				this.report(db, blocker),
			);
		}
		const now = Date.now();
		const run = maxRun(db);
		let id = link?.id;
		if (id === undefined) {
			id = Number(
				db
					.prepare("INSERT INTO links (status, reason, title, rev, last_run) VALUES ('confirmed', ?, ?, 1, ?)")
					.run(reason, title ?? null, run).lastInsertRowid,
			);
		} else {
			db.prepare(
				"UPDATE links SET status = 'confirmed', reason = ?, title = COALESCE(?, title), rev = rev + 1, last_run = ? WHERE id = ?",
			).run(reason, title ?? null, run, id);
			db.prepare(
				`DELETE FROM members WHERE link = ? AND cut_reason IS NULL AND address NOT IN (${members.map(() => "?").join(", ")})`,
			).run(id, ...members);
		}
		const insert = db.prepare("INSERT OR REPLACE INTO members (link, address, cut_reason) VALUES (?, ?, NULL)");
		for (const address of members) insert.run(id, address);
		this.log(db, id, action, now);
		return { action, link: this.describe(db, this.loadLink(db, id) as SlipboxLink) };
	}

	private remove(db: DatabaseSync, link: SlipboxLink, request: SlipboxRequest): SlipboxResponse {
		const reason = requireText(request.reason, SLIPBOX_MAX_REASON_CHARS, "reason");
		const now = Date.now();
		if (request.member !== undefined) this.cutMember(db, link, request.member, reason);
		else if (link.status !== "cut")
			db.prepare("UPDATE links SET status = 'cut', reason = ? WHERE id = ?").run(reason, link.id);
		else return { action: "delete", link: this.describe(db, link) };
		db.prepare("UPDATE links SET rev = rev + 1, last_run = ? WHERE id = ?").run(maxRun(db), link.id);
		this.log(db, link.id, "delete", now);
		return { action: "delete", link: this.describe(db, this.loadLink(db, link.id) as SlipboxLink) };
	}

	private cutMember(db: DatabaseSync, link: SlipboxLink, requested: string, reason: string): void {
		if (link.status === "cut") {
			throw new SlipboxError("slipbox-invalid", `Link #${link.id} is already cut, so one member cannot be cut.`);
		}
		const address = this.normalize(requested);
		const member = link.members.find((other) => other.address === address);
		if (member === undefined) {
			throw new SlipboxError("slipbox-invalid", `That address is not a member of link #${link.id}.`);
		}
		if (member.cutReason !== undefined) {
			throw new SlipboxError("slipbox-invalid", `${member.address} is already cut from link #${link.id}.`);
		}
		if (live(link).length < 3) {
			throw new SlipboxError(
				"slipbox-invalid",
				`Link #${link.id} has two live members; delete the whole link instead of one member.`,
			);
		}
		db.prepare("UPDATE members SET cut_reason = ? WHERE link = ? AND address = ?").run(
			reason,
			link.id,
			member.address,
		);
	}

	private resolve(requested: readonly string[] | undefined): string[] {
		if (!Array.isArray(requested) || requested.length > MAX_MEMBERS) {
			throw new SlipboxError("slipbox-invalid", `members must hold between 2 and ${MAX_MEMBERS} addresses.`);
		}
		const members: string[] = [];
		for (const raw of requested) {
			const address = typeof raw === "string" ? this.normalize(raw) : undefined;
			if (address === undefined) throw new SlipboxError("slipbox-invalid", "members must hold addresses.");
			if (!members.includes(address)) members.push(address);
		}
		if (members.length < 2) {
			throw new SlipboxError("slipbox-invalid", "A link needs at least two different members.");
		}
		return members;
	}

	private requireMember(db: DatabaseSync, address: string, link: SlipboxLink | undefined, confirming: boolean): void {
		const { base, key, value } = this.parse(address);
		if (key === "page" && value === "0") throw new SlipboxError("slipbox-invalid", "page numbers start at 1.");
		if (MASKED_SECRET.test(address)) {
			throw new SlipboxError("slipbox-invalid", "A masked secret makes a member address unusable.");
		}
		if (!isWebAddress(base) && this.options.isDatasourceAddress(base) && !DATASOURCE_INSTANCE.test(base)) {
			throw new SlipboxError("slipbox-invalid", `${address} is wider than one datasource instance.`);
		}
		if (!this.visible(address)) {
			throw new SlipboxError("slipbox-invalid", "A member is not inside a configured search folder or datasource.");
		}
		if (link?.members.some((member) => member.address === address) === true) return;
		if (
			confirming &&
			link?.members.some(
				(member) =>
					member.cutReason === undefined &&
					this.parse(member.address).base === base &&
					this.covers(member.address, address),
			) === true
		) {
			return;
		}
		if (this.wasUsed(db, address)) return;
		throw new SlipboxError(
			"slipbox-invalid",
			`${address} has not been recorded as a used source. With autorag.slipbox, call used with it and this link first, then delete a replaced member, then update. With manage_slipbox_memo, cite it in an answer first and update the new candidate next turn.`,
		);
	}

	private requireContinuity(link: SlipboxLink, members: readonly string[], confirming: boolean): void {
		for (const address of live(link)) {
			const kept = members.some(
				(member) => this.covers(member, address) || (confirming && this.covers(address, member)),
			);
			if (!kept) {
				throw new SlipboxError(
					"slipbox-invalid",
					`update cannot drop ${address} from link #${link.id}; call delete with member and reason instead.`,
				);
			}
		}
	}

	private wasUsed(db: DatabaseSync, address: string): boolean {
		const { base } = this.parse(address);
		return db
			.prepare("SELECT DISTINCT source FROM uses WHERE substr(source, 1, length(?)) = ?")
			.all(base, base)
			.some((row) => this.covers(address, String(row.source)));
	}

	private blocked(
		db: DatabaseSync,
		members: readonly string[],
		target: SlipboxLink | undefined,
		restore: boolean,
	): SlipboxLink | undefined {
		const revived = restore && target !== undefined ? cutPairs(target) : [];
		return this.loadLinks(db).find((link) => {
			const kept = link.id === target?.id ? live(link) : [];
			const allowed = (one: string, other: string): boolean =>
				(kept.includes(one) && kept.includes(other)) ||
				revived.some((pair) => pair.includes(one) && pair.includes(other));
			return cutPairs(link).some(([one, other]) => {
				const first = members.filter((member) => this.covers(one, member));
				const second = members.filter((member) => this.covers(other, member));
				return first.some((member) => second.some((partner) => partner !== member && !allowed(member, partner)));
			});
		});
	}

	private change<T>(id: number | undefined, body: (db: DatabaseSync) => T): T {
		if (existsSync(this.options.path)) return this.transact(body);
		throw id === undefined
			? new SlipboxError("slipbox-invalid", "No sources have been recorded yet, so there is nothing to link.")
			: new SlipboxError("slipbox-not-found", `Link #${id} does not exist.`);
	}

	private record(
		db: DatabaseSync,
		addresses: readonly string[],
		reason: string,
		candidate: SlipboxLink | undefined,
	): { run: number; link?: { id: number; candidate: boolean } } {
		const now = Date.now();
		const run = Number(db.prepare("INSERT INTO runs (created_ms) VALUES (?)").run(now).lastInsertRowid);
		const use = db.prepare("INSERT OR IGNORE INTO uses (run, source) VALUES (?, ?)");
		for (const address of addresses) use.run(run, address);
		if (candidate !== undefined) {
			const insert = db.prepare("INSERT OR IGNORE INTO members (link, address, cut_reason) VALUES (?, ?, NULL)");
			for (const address of addresses) {
				if (!candidate.members.some((member) => this.covers(member.address, address)))
					insert.run(candidate.id, address);
			}
			db.prepare("UPDATE links SET reason = ?, rev = rev + 1, last_run = ? WHERE id = ?").run(
				reason,
				run,
				candidate.id,
			);
			this.log(db, candidate.id, "used", now);
			return { run, link: { id: candidate.id, candidate: true } };
		}
		if (addresses.length < 2) return { run };
		return { run, link: this.linkFor(db, addresses, reason, run, now) };
	}

	annotate(results: readonly RetrievalResult[]): RetrievalResult[] {
		const out = results.map((result) => {
			const metadata = { ...result.metadata };
			delete metadata.slipbox;
			return { ...result, metadata };
		});
		if (!existsSync(this.options.path)) return out;
		const db = this.open();
		let links: readonly SlipboxLink[];
		try {
			links = this.loadLinks(db, this.windowFloor(db));
		} finally {
			db.close();
		}
		for (const [index, lines] of this.spend(this.entries(out, links))) {
			const result = out[index];
			if (result !== undefined) result.metadata.slipbox = lines;
		}
		return out;
	}

	private entries(results: readonly RetrievalResult[], links: readonly SlipboxLink[]): LineEntry[] {
		const entries: LineEntry[] = [];
		for (const link of links) {
			if (this.hidden(link)) continue;
			const kinds = new Set<LineKind>();
			for (const [index, result] of results.entries()) {
				if (isWebAddress(result.source)) continue;
				const hit = this.line(link, result);
				if (hit === undefined || kinds.has(hit.kind)) continue;
				kinds.add(hit.kind);
				entries.push({ index, order: KIND_ORDER[hit.kind], line: hit.line });
			}
		}
		entries.sort((a, b) => a.order - b.order);
		return entries;
	}

	private line(link: SlipboxLink, result: RetrievalResult): { kind: LineKind; line: string } | undefined {
		const matched = link.members.filter((member) => this.matches(member.address, result));
		if (matched.length === 0) return undefined;
		const partners = this.partners(
			link.members.filter((member) => member.cutReason === undefined && !matched.includes(member)),
		);
		const cutMember = matched.find((member) => member.cutReason !== undefined);
		const cutReason = link.status === "cut" ? link.reason : cutMember?.cutReason;
		if (cutReason !== undefined) {
			const reason = clip(collapse(cutReason), LINE_REASON_CHARS, "…");
			return { kind: "cut", line: joinLine([`cut #${link.id}:`, partners, "—", `reason: ${reason}`]) };
		}
		const reason = clip(collapse(link.reason), LINE_REASON_CHARS, "…");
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
		const fitting = entries.filter((entry) => entry.line.length <= LINE_BUDGET - OVERFLOW_RESERVE);
		let dropped = entries.length - fitting.length;
		let last: number | undefined;
		for (const entry of fitting) {
			const bucket = lines.get(entry.index) ?? [];
			if (bucket.length >= LINES_PER_RESULT) {
				const seen = capped.get(entry.index) ?? 0;
				if (seen === 0) {
					if (used + CAP_NOTE_COST > LINE_BUDGET - OVERFLOW_RESERVE) {
						dropped += 1;
						continue;
					}
					used += CAP_NOTE_COST;
				}
				capped.set(entry.index, seen + 1);
				continue;
			}
			if (used + entry.line.length > LINE_BUDGET - OVERFLOW_RESERVE) {
				dropped += 1;
				continue;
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
	): { id: number; candidate: boolean } {
		const links = this.loadLinks(db);
		const bump =
			links.find((link) => link.status === "confirmed" && this.coveredBy(addresses, live(link))) ??
			links.find((link) => link.status === "candidate" && link.reason === reason && sameSet(addresses, live(link)));
		if (bump !== undefined) {
			db.prepare("UPDATE links SET last_run = ? WHERE id = ?").run(run, bump.id);
			return { id: bump.id, candidate: bump.status === "candidate" };
		}
		const created = db
			.prepare("INSERT INTO links (status, reason, title, rev, last_run) VALUES ('candidate', ?, NULL, 1, ?)")
			.run(reason, run);
		const id = Number(created.lastInsertRowid);
		const member = db.prepare("INSERT INTO members (link, address, cut_reason) VALUES (?, ?, NULL)");
		for (const address of addresses) member.run(id, address);
		this.log(db, id, "create", now);
		return { id, candidate: true };
	}

	private coveredBy(addresses: readonly string[], members: readonly string[]): boolean {
		return addresses.every((address) => members.some((member) => this.covers(member, address)));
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
		if (address.length === 0 || /[\p{Cc}\u2028\u2029]/u.test(address)) return undefined;
		if (isWebAddress(address)) return address;
		const split = splitCondition(address);
		const base = split?.base ?? address;
		if (this.options.isDatasourceAddress(base)) return split === undefined ? address : conditionAddress(split);
		const whole = this.realPath(address);
		if (whole !== undefined) return whole;
		if (split === undefined) return normalize(address);
		return conditionAddress({ ...split, base: this.realPath(split.base) ?? normalize(split.base) });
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
		return `${base}#section=${text.replaceAll(DISPLAY_UNSAFE, encodeURIComponent)}`;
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
		return maxRun(db) - SLIPBOX_CANDIDATE_WINDOW;
	}

	private loadLinks(db: DatabaseSync, floor = 0): readonly SlipboxLink[] {
		const members = new Map<number, SlipboxMember[]>();
		for (const row of db
			.prepare(
				`SELECT link, address, cut_reason FROM members JOIN links ON links.id = members.link WHERE ${IN_WINDOW}`,
			)
			.all(floor)) {
			const link = Number(row.link);
			const bucket = members.get(link) ?? [];
			bucket.push(memberOf(row));
			members.set(link, bucket);
		}
		return db
			.prepare(`SELECT id, status, reason, title FROM links WHERE ${IN_WINDOW} ORDER BY last_run DESC, id DESC`)
			.all(floor)
			.map((row) => ({ ...linkOf(row), members: members.get(Number(row.id)) ?? [] }));
	}

	private loadLink(db: DatabaseSync, id: number): SlipboxLink | undefined {
		const row = db.prepare("SELECT id, status, reason, title FROM links WHERE id = ?").get(id);
		if (row === undefined) return undefined;
		const members = db.prepare("SELECT address, cut_reason FROM members WHERE link = ?").all(id).map(memberOf);
		return { ...linkOf(row), members };
	}

	private visibleLink(db: DatabaseSync, id: number): SlipboxLink {
		const link = this.loadLink(db, id);
		if (link === undefined) throw new SlipboxError("slipbox-not-found", `Link #${id} does not exist.`);
		if (this.hidden(link)) {
			throw new SlipboxError("slipbox-hidden", hiddenMessage(id), {
				id,
				hidden: true,
			});
		}
		return link;
	}

	private hidden(link: SlipboxLink): boolean {
		return !link.members.every((member) => this.visible(member.address));
	}

	private describe(db: DatabaseSync, link: SlipboxLink): SlipboxLinkInfo {
		const cut = link.status === "cut" || link.members.some((member) => member.cutReason !== undefined);
		const times = cut ? this.cutTimes(db, link.id) : undefined;
		return {
			id: link.id,
			status: link.status as SlipboxLinkInfo["status"],
			...(link.title !== undefined ? { title: link.title } : {}),
			reason: link.reason,
			members: link.members.map((member) => {
				const at = member.cutReason === undefined ? undefined : times?.members.get(member.address);
				return {
					address: member.address,
					...(member.cutReason !== undefined ? { cutReason: member.cutReason } : {}),
					...(at !== undefined ? { cutAt: new Date(at).toISOString() } : {}),
				};
			}),
			...(link.status === "cut" && times?.link !== undefined ? { cutAt: new Date(times.link).toISOString() } : {}),
		};
	}

	private report(db: DatabaseSync, link: SlipboxLink): SlipboxLinkInfo | SlipboxHiddenLink {
		return this.hidden(link) ? { id: link.id, hidden: true } : this.describe(db, link);
	}

	private cutTimes(db: DatabaseSync, id: number): { link?: number; members: Map<string, number> } {
		const members = new Map<string, number>();
		let link: number | undefined;
		for (const row of db.prepare("SELECT content, created_ms FROM history WHERE link = ? ORDER BY rev").all(id)) {
			const snapshot = snapshotOf(row.content);
			const at = Number(row.created_ms);
			link = snapshot.status === "cut" ? (link ?? at) : undefined;
			const now = new Set(
				snapshot.members.filter((member) => member.cutReason !== undefined).map((member) => member.address),
			);
			for (const address of members.keys()) if (!now.has(address)) members.delete(address);
			for (const address of now) if (!members.has(address)) members.set(address, at);
		}
		return { ...(link !== undefined ? { link } : {}), members };
	}

	private log(db: DatabaseSync, id: number, action: string, now: number): void {
		const { id: _id, ...content } = this.loadLink(db, id) as SlipboxLink;
		db.prepare(
			"INSERT INTO history (link, rev, action, content, created_ms) VALUES (?, (SELECT rev FROM links WHERE id = ?), ?, ?, ?)",
		).run(id, id, action, JSON.stringify(content), now);
	}

	private transact<T>(body: (db: DatabaseSync) => T): T {
		const db = this.open();
		try {
			db.exec("BEGIN IMMEDIATE");
			const result = body(db);
			db.exec("COMMIT");
			return result;
		} finally {
			db.close();
		}
	}
}

function memberOf(row: Record<string, unknown>): SlipboxMember {
	return {
		address: String(row.address),
		...(typeof row.cut_reason === "string" ? { cutReason: row.cut_reason } : {}),
	};
}

function linkOf(row: Record<string, unknown>): Omit<SlipboxLink, "members"> {
	return {
		id: Number(row.id),
		status: String(row.status),
		reason: String(row.reason),
		...(typeof row.title === "string" ? { title: row.title } : {}),
	};
}

type Snapshot = Omit<SlipboxLink, "id">;

function snapshotOf(content: unknown): Snapshot {
	let parsed: Record<string, unknown> = {};
	try {
		parsed = JSON.parse(String(content)) as Record<string, unknown>;
	} catch {
		parsed = {};
	}
	const members = Array.isArray(parsed.members) ? parsed.members : [];
	return {
		status: String(parsed.status ?? ""),
		reason: String(parsed.reason ?? ""),
		...(typeof parsed.title === "string" ? { title: parsed.title } : {}),
		members: members.map((member: unknown) => {
			if (typeof member === "string") return { address: member };
			const row = (member ?? {}) as Record<string, unknown>;
			return {
				address: String(row.address),
				...(typeof row.cutReason === "string" ? { cutReason: row.cutReason } : {}),
			};
		}),
	};
}

function hiddenMessage(id: number): string {
	return `Link #${id} is hidden by the current configuration.`;
}

function maxRun(db: DatabaseSync): number {
	return Number(db.prepare("SELECT COALESCE(MAX(id), 0) AS newest FROM runs").get()?.newest ?? 0);
}

function requireId(id: unknown): number {
	if (typeof id !== "number" || !Number.isInteger(id) || id <= 0) {
		throw new SlipboxError("slipbox-invalid", "A link id is required.");
	}
	return id;
}

function requireText(value: unknown, max: number, field: string): string {
	const text = typeof value === "string" ? collapse(value) : "";
	if (text.length === 0 || text.length > max) {
		throw new SlipboxError("slipbox-invalid", `${field} must be between 1 and ${max} characters.`);
	}
	return text;
}

function pairsOf(addresses: readonly string[]): (readonly [string, string])[] {
	return addresses.flatMap((address, index) => addresses.slice(index + 1).map((other) => [address, other] as const));
}

function cutPairs(link: SlipboxLink): (readonly [string, string])[] {
	if (link.status === "cut") return pairsOf(link.members.map((member) => member.address));
	return link.members
		.filter((member) => member.cutReason !== undefined)
		.flatMap((gone) => live(link).map((kept) => [gone.address, kept] as const));
}

function live(link: SlipboxLink): string[] {
	return link.members.filter((member) => member.cutReason === undefined).map((member) => member.address);
}

function sameSet(addresses: readonly string[], members: readonly string[]): boolean {
	return addresses.length === members.length && addresses.every((address) => members.includes(address));
}
