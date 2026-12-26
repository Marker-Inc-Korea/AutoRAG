import { createHash } from "node:crypto";
import { mkdirSync, statSync } from "node:fs";
import { dirname } from "node:path";
import { DatabaseSync, type SQLInputValue } from "node:sqlite";
import { pathToFileURL } from "node:url";
import type { Embedder, EmbeddingIdentity } from "../../embedding/embedder.ts";
import type { TimeWindow } from "../../retrieval/time-window.ts";
import { compileGrepPattern, escapeSqlLike, matchLinesInText } from "../grep.ts";
import type { CrawlerDescriptor } from "./descriptors.ts";
import {
	decodeVector,
	encodeVector,
	type KeyedVector,
	reciprocalRankFusion,
	type ScoredKey,
	topKByCosine,
} from "./fusion.ts";

export interface SidecarHit {
	readonly key: string;
	readonly content: string;
	readonly score: number;
	readonly title?: string;
	readonly publishedAt?: number;
	readonly metadata: Readonly<Record<string, string>>;
}

export interface SidecarGrepOptions {
	readonly literal?: boolean;
	readonly ignoreCase?: boolean;
	readonly context?: number;
	readonly limit?: number;
	readonly maxPerMessage?: number;
	readonly window?: TimeWindow;
}

export interface SidecarGrepHit extends SidecarHit {
	readonly lineNumber: number;
	readonly lineEnd: number;
	readonly line: string;
}

export type SidecarSyncResult =
	| {
			readonly ok: true;
			readonly embedded: number;
			readonly skipped: number;
			readonly pruned: number;
			readonly remaining: number;
	  }
	| { readonly ok: false; readonly message: string };

export interface CrawlerSidecarOptions {
	readonly descriptor: CrawlerDescriptor;
	readonly crawlerDbPath: string;
	readonly sidecarDbPath: string;
	readonly workspaceId?: string;
	readonly channelIds?: readonly string[];
	readonly channelNames?: readonly string[];
	readonly embedder?: Embedder;
	readonly batchSize?: number;
	readonly maxEmbedPerSync?: number;
}

const DEFAULT_BATCH_SIZE = 256;
const DEFAULT_MAX_EMBED_PER_SYNC = 16_384;
/**
 * Characters of one message sent to the embedder. The gateway rejects a request over 262,144 characters
 * (HTTP 413) and the embedder sends 32 inputs per request, so 8192 keeps any full request under the cap.
 * A longer message is embedded by its head; BM25 still indexes all of it.
 */
const MAX_EMBED_INPUT_CHARS = 8192;
const BUSY_TIMEOUT_MS = 5000;
const POOL_FACTOR = 3;
const WINDOW_POOL_FACTOR = 5;
const SEMANTIC_REUSE_MS = 10_000;
const IDENTITY_KEY = "identity";

type Row = Record<string, unknown>;

interface SemanticRanking {
	readonly query: string;
	readonly at: number;
	readonly vector: Promise<readonly number[] | undefined>;
	ranked: { readonly pool: number; readonly keys: ScoredKey[] } | undefined;
}

interface SidecarRow {
	readonly key: string;
	readonly content: string;
	readonly title: string | undefined;
	readonly epoch: number | undefined;
	readonly metadata: Record<string, string>;
	readonly input: string;
	readonly hash: string;
}

interface ResolvedWhere {
	readonly where: string;
	readonly params: SQLInputValue[];
	readonly enrichMetadata?: (metadata: Readonly<Record<string, string>>) => Readonly<Record<string, string>>;
}

export class CrawlerSidecar {
	readonly descriptor: CrawlerDescriptor;
	private readonly options: CrawlerSidecarOptions;
	private readonly select: string;
	private readonly staticWhere: string;
	private opened: DatabaseSync | undefined;
	private attached: { readonly dev: number; readonly ino: number } | undefined;
	private ftsTables: readonly { readonly table: string; readonly joinOn: string }[];
	private lastSemantic: SemanticRanking | undefined;

	constructor(options: CrawlerSidecarOptions) {
		this.options = options;
		const { descriptor } = options;
		this.descriptor = descriptor;
		this.ftsTables = [{ table: descriptor.fts.table, joinOn: descriptor.fts.joinOn }];
		const metadataColumns = descriptor.metadata.map((column, index) => `${column.sql} as m${index}`);
		this.select = [
			`${descriptor.keyExpression} as k`,
			`${descriptor.textExpression} as content`,
			`${descriptor.titleExpression ?? "null"} as title`,
			`${descriptor.epochSecondsExpression ?? "null"} as epoch`,
			...metadataColumns,
		].join(", ");
		this.staticWhere = this.buildWhereClause(options.channelIds ?? [], options.channelNames ?? []);
	}

	private buildWhereClause(channelIds: readonly string[], channelNames: readonly string[]): string {
		const { descriptor, workspaceId } = this.options;
		const scope = descriptor.scopeExpression !== undefined && workspaceId !== undefined;
		const allowlist = [
			...(channelIds.length > 0
				? [`${descriptor.channelIdExpression} in (${channelIds.map(() => "?").join(", ")})`]
				: []),
			...(channelNames.length > 0
				? [`${descriptor.channelNameExpression} in (${channelNames.map(() => "?").join(", ")})`]
				: []),
		];
		return [
			descriptor.liveWhere,
			...(scope ? [`${descriptor.scopeExpression} = ?`] : []),
			...(allowlist.length > 0 ? [`(${allowlist.join(" or ")})`] : []),
		].join(" and ");
	}

	private resolveWhere(): ResolvedWhere {
		const { descriptor, channelIds = [], channelNames = [] } = this.options;
		if (descriptor.resolveChannelFilter === undefined) {
			return {
				where: this.staticWhere,
				params: this.buildWhereParams(channelIds, channelNames),
			};
		}
		const resolved = descriptor.resolveChannelFilter(this.db, channelIds, channelNames);
		return {
			where: this.buildWhereClause(resolved.channelIds, channelNames),
			params: this.buildWhereParams(resolved.channelIds, channelNames),
			...(resolved.enrichMetadata === undefined ? {} : { enrichMetadata: resolved.enrichMetadata }),
		};
	}

	private buildWhereParams(channelIds: readonly string[], channelNames: readonly string[]): SQLInputValue[] {
		const { descriptor, workspaceId } = this.options;
		return [
			...(descriptor.scopeExpression !== undefined && workspaceId !== undefined ? [workspaceId] : []),
			...channelIds,
			...channelNames,
		];
	}

	private get db(): DatabaseSync {
		if (this.opened !== undefined) return this.opened;
		mkdirSync(dirname(this.options.sidecarDbPath), { recursive: true });
		const db = new DatabaseSync(this.options.sidecarDbPath);
		db.exec(`pragma busy_timeout = ${BUSY_TIMEOUT_MS}`);
		db.exec("pragma journal_mode = wal");
		db.exec(`
			create table if not exists sidecar_meta (k text primary key, v text not null);
			create table if not exists sidecar_vec (message_key text primary key, hash text not null, vec blob not null);
		`);
		this.opened = db;
		return db;
	}

	private attachCrawler(): boolean {
		let file: { dev: number; ino: number };
		try {
			const { dev, ino } = statSync(this.options.crawlerDbPath);
			file = { dev, ino };
		} catch (error) {
			this.detachCrawler();
			if ((error as NodeJS.ErrnoException).code === "ENOENT") return false;
			throw error;
		}
		if (this.attached !== undefined) {
			if (this.attached.dev === file.dev && this.attached.ino === file.ino) return true;
			this.detachCrawler();
		}
		const crawlerUri = toReadOnlySqliteAttachUri(this.options.crawlerDbPath).replaceAll("'", "''");
		this.db.exec(`attach database '${crawlerUri}' as crawler`);
		const { descriptor } = this.options;
		try {
			this.db
				.prepare(`select ${this.select} from ${descriptor.fromClause} where ${this.staticWhere} limit 0`)
				.all(...this.buildWhereParams(this.options.channelIds ?? [], this.options.channelNames ?? []));
			this.db.prepare(`select 1 from ${descriptor.fts.table} limit 0`).all();
			this.ftsTables = [
				{ table: descriptor.fts.table, joinOn: descriptor.fts.joinOn },
				...this.presentExtraTables(descriptor.fts.extraTables ?? []),
			];
		} catch (error) {
			this.db.exec("detach database crawler");
			throw error;
		}
		this.attached = file;
		this.lastSemantic = undefined;
		return true;
	}

	private detachCrawler(): void {
		if (this.attached === undefined) return;
		this.attached = undefined;
		this.lastSemantic = undefined;
		try {
			this.opened?.exec("detach database crawler");
		} catch {}
	}

	get semanticEnabled(): boolean {
		return this.options.embedder !== undefined;
	}

	get crawlerDbPath(): string {
		return this.options.crawlerDbPath;
	}

	readCrawler<T>(reader: (db: DatabaseSync) => T): T | undefined {
		if (!this.attachCrawler()) return undefined;
		return reader(this.db);
	}

	close(): void {
		this.opened?.close();
		this.opened = undefined;
		this.attached = undefined;
		this.lastSemantic = undefined;
	}

	private windowPredicate(window: TimeWindow | undefined): { readonly sql: string; readonly params: SQLInputValue[] } {
		const expression = this.options.descriptor.epochSecondsExpression;
		if (window === undefined || expression === undefined) return { sql: "", params: [] };
		const clauses: string[] = [];
		const params: SQLInputValue[] = [];
		if (window.since !== undefined) {
			clauses.push(`(${expression}) >= ?`);
			params.push(window.since / 1000);
		}
		if (window.until !== undefined) {
			clauses.push(`(${expression}) < ?`);
			params.push(window.until / 1000);
		}
		return { sql: clauses.length === 0 ? "" : ` and ${clauses.join(" and ")}`, params };
	}

	grepExact(pattern: string, options: SidecarGrepOptions = {}): SidecarGrepHit[] {
		if (pattern.length === 0) return [];
		const limit = Math.max(1, Math.floor(options.limit ?? 100));
		const maxPerMessage = Math.max(1, Math.floor(options.maxPerMessage ?? 10));
		const context = Math.min(20, Math.max(0, Math.floor(options.context ?? 0)));
		if (!this.attachCrawler()) return [];
		const matcher = compileGrepPattern(pattern, {
			literal: options.literal,
			ignoreCase: options.ignoreCase,
		});
		const { descriptor } = this.options;
		const filter = this.resolveWhere();
		const windowed = this.windowPredicate(options.window);
		const likeClauses: string[] = [];
		const likeParams: SQLInputValue[] = [];
		if (options.literal) {
			likeClauses.push(`(${descriptor.textExpression}) like ? escape '\\'`);
			likeParams.push(`%${escapeSqlLike(pattern)}%`);
		}
		const extraWhere = likeClauses.length > 0 ? ` and ${likeClauses.join(" and ")}` : "";
		const orderSql =
			descriptor.epochSecondsExpression !== undefined ? ` order by (${descriptor.epochSecondsExpression}) desc` : "";
		const rows = this.db
			.prepare(
				`select ${this.select} from ${descriptor.fromClause}
				where ${filter.where}${windowed.sql}${extraWhere}${orderSql}`,
			)
			.iterate(...filter.params, ...windowed.params, ...likeParams) as Iterable<Row>;

		const hits: SidecarGrepHit[] = [];
		for (const raw of rows) {
			const parsed = this.toRow(raw, filter.enrichMetadata);
			const matched = matchLinesInText(
				parsed.content,
				matcher,
				context,
				Math.min(maxPerMessage, limit - hits.length),
			);
			for (const item of matched) {
				hits.push({
					...this.toHit(parsed, 1 / (hits.length + 1)),
					content: item.snippet,
					lineNumber: item.lineNumber,
					lineEnd: item.lineEnd,
					line: item.line,
				});
				if (hits.length >= limit) return hits;
			}
		}
		return hits;
	}

	searchLexical(query: string, topK: number, window?: TimeWindow): SidecarHit[] {
		const match = toMatchQuery(query);
		if (match === undefined || topK <= 0 || !this.attachCrawler()) return [];
		const { descriptor } = this.options;
		const filter = this.resolveWhere();
		const tables = this.ftsTables;
		const byKey = new Map<string, { readonly row: Row; readonly bm25: number }>();
		const rankings: string[][] = [];
		const windowed = this.windowPredicate(window);
		for (const { table, joinOn } of tables) {
			const rows = this.db
				.prepare(
					`select ${this.select}, bm25(${table}) as rank
					from ${descriptor.fromClause} join ${table} on ${joinOn}
					where ${table} match ? and ${filter.where}${windowed.sql}
					order by rank limit ?`,
				)
				.all(match, ...filter.params, ...windowed.params, topK) as Row[];
			const keys: string[] = [];
			for (const row of rows) {
				const key = String(row.k);
				keys.push(key);
				if (!byKey.has(key)) byKey.set(key, { row, bm25: Number(row.rank) });
			}
			rankings.push(keys);
		}
		if (rankings.length === 1) {
			return rankings[0]!.map((key) => {
				const entry = byKey.get(key)!;
				return this.toHit(this.toRow(entry.row, filter.enrichMetadata), -entry.bm25);
			});
		}
		return reciprocalRankFusion(rankings)
			.slice(0, topK)
			.map(({ key, score }) => this.toHit(this.toRow(byKey.get(key)!.row, filter.enrichMetadata), score));
	}

	private presentExtraTables(
		extraTables: readonly { readonly table: string; readonly joinOn: string }[],
	): { readonly table: string; readonly joinOn: string }[] {
		if (extraTables.length === 0) return [];
		const rows = this.db
			.prepare(
				`select name from crawler.sqlite_master where type = 'table' and name in (${extraTables
					.map(() => "?")
					.join(", ")})`,
			)
			.all(...extraTables.map((entry) => entry.table)) as Row[];
		const found = new Set(rows.map((row) => String(row.name)));
		return extraTables.filter((entry) => found.has(entry.table));
	}

	async searchSemantic(query: string, topK: number, window?: TimeWindow): Promise<SidecarHit[]> {
		const trimmed = query.trim();
		if (this.options.embedder === undefined || trimmed.length === 0 || topK <= 0 || !this.attachCrawler()) return [];
		const ranked = await this.rankSemantic(
			trimmed,
			topK * POOL_FACTOR * (window === undefined ? 1 : WINDOW_POOL_FACTOR),
		);
		if (ranked.length === 0) return [];
		const live = this.hydrate(
			ranked.map((entry) => entry.key),
			window,
		);
		const hits: SidecarHit[] = [];
		for (const entry of ranked) {
			const row = live.get(entry.key);
			if (row !== undefined) hits.push(this.toHit(row, entry.score));
			if (hits.length >= topK) break;
		}
		return hits;
	}

	private async rankSemantic(query: string, pool: number): Promise<ScoredKey[]> {
		const now = Date.now();
		let cached = this.lastSemantic;
		if (cached === undefined || cached.query !== query || now - cached.at > SEMANTIC_REUSE_MS) {
			const embedder = this.options.embedder;
			if (embedder === undefined) return [];
			cached = {
				query,
				at: now,
				vector: embedder.embed([query], { role: "query" }).then(
					(vectors) => vectors[0],
					() => undefined,
				),
				ranked: undefined,
			};
			this.lastSemantic = cached;
		}
		const vector = await cached.vector;
		if (vector === undefined) {
			if (this.lastSemantic === cached) this.lastSemantic = undefined;
			return [];
		}
		if (cached.ranked === undefined || cached.ranked.pool < pool) {
			const wide = pool * POOL_FACTOR;
			cached.ranked = { pool: wide, keys: topKByCosine(vector, this.storedVectors(), wide) };
		}
		return cached.ranked.keys.slice(0, pool);
	}

	async searchHybrid(query: string, topK: number, window?: TimeWindow): Promise<SidecarHit[]> {
		if (topK <= 0) return [];
		const pool = topK * POOL_FACTOR;
		const lexical = this.searchLexical(query, pool, window);
		const semantic = await this.searchSemantic(query, pool, window);
		if (semantic.length === 0) return lexical.slice(0, topK);
		const byKey = new Map<string, SidecarHit>();
		for (const hit of [...semantic, ...lexical]) byKey.set(hit.key, hit);
		const fused: SidecarHit[] = [];
		for (const entry of reciprocalRankFusion([lexical.map((hit) => hit.key), semantic.map((hit) => hit.key)])) {
			const hit = byKey.get(entry.key);
			if (hit !== undefined) fused.push({ ...hit, score: entry.score });
			if (fused.length >= topK) break;
		}
		return fused;
	}

	async sync(): Promise<SidecarSyncResult> {
		const { embedder } = this.options;
		if (embedder === undefined) return { ok: false, message: "no embedder configured" };
		if (!this.attachCrawler()) return { ok: false, message: "crawler archive not available yet" };
		let identity: EmbeddingIdentity;
		try {
			identity = await embedder.identity();
		} catch (error) {
			return { ok: false, message: errorMessage(error) };
		}
		this.adoptIdentity(identity);
		const pruned = this.prune();
		const pending = this.pendingKeys();
		const batchSize = Math.max(1, this.options.batchSize ?? DEFAULT_BATCH_SIZE);
		const budget = Math.max(1, this.options.maxEmbedPerSync ?? DEFAULT_MAX_EMBED_PER_SYNC);
		const target = Math.min(pending.length, budget);
		const embed = async (rows: readonly SidecarRow[]): Promise<readonly (readonly number[])[]> => {
			const vectors = await embedder.embed(
				rows.map((row) => row.input),
				{ role: "document" },
			);
			if (vectors.length !== rows.length) {
				throw new Error(`embedder returned ${vectors.length} vectors for ${rows.length} messages`);
			}
			const wrong = vectors.find((vector) => vector.length !== identity.dimension);
			if (wrong !== undefined) {
				throw new Error(`embedder returned a ${wrong.length}-dimension vector, expected ${identity.dimension}`);
			}
			return vectors;
		};
		let embedded = 0;
		let skipped = 0;
		for (let offset = 0; offset < target; offset += batchSize) {
			const rows = [...this.hydrate(pending.slice(offset, Math.min(offset + batchSize, target))).values()];
			if (rows.length === 0) continue;
			try {
				this.store(rows, await embed(rows));
				embedded += rows.length;
			} catch (batchError) {
				const rejected: SidecarRow[] = [];
				let lastError: unknown = batchError;
				for (const row of rows) {
					try {
						this.store([row], await embed([row]));
						embedded += 1;
					} catch (error) {
						rejected.push(row);
						lastError = error;
					}
				}
				if (rejected.length === 0) continue;
				if (embedded === 0) return { ok: false, message: errorMessage(lastError) };
				this.store(rejected, undefined);
				skipped += rejected.length;
			}
		}
		return { ok: true, embedded, skipped, pruned, remaining: pending.length - embedded - skipped };
	}

	private adoptIdentity(identity: EmbeddingIdentity): void {
		const serialized = JSON.stringify(identity);
		const current = this.db.prepare("select v from sidecar_meta where k = ?").get(IDENTITY_KEY) as Row | undefined;
		if (current?.v === serialized) return;
		this.transaction(() => {
			this.db.exec("delete from sidecar_vec");
			this.db.prepare("insert or replace into sidecar_meta (k, v) values (?, ?)").run(IDENTITY_KEY, serialized);
		});
		this.lastSemantic = undefined;
	}

	private prune(): number {
		const { descriptor } = this.options;
		const filter = this.resolveWhere();
		const result = this.db
			.prepare(
				`delete from sidecar_vec where message_key not in (
					select ${descriptor.keyExpression} from ${descriptor.fromClause} where ${filter.where}
				)`,
			)
			.run(...filter.params);
		if (Number(result.changes) > 0) this.lastSemantic = undefined;
		return Number(result.changes);
	}

	private pendingKeys(): string[] {
		const { descriptor } = this.options;
		const filter = this.resolveWhere();
		const rows = this.db
			.prepare(
				`select ${this.select}, v.hash as stored_hash
				from ${descriptor.fromClause}
				left join sidecar_vec v on v.message_key = ${descriptor.keyExpression}
				where ${filter.where}`,
			)
			.iterate(...filter.params) as Iterable<Row>;
		const pending: string[] = [];
		for (const row of rows) {
			if (row.stored_hash !== this.toRow(row, filter.enrichMetadata).hash) pending.push(String(row.k));
		}
		return pending;
	}

	private hydrate(keys: readonly string[], window?: TimeWindow): Map<string, SidecarRow> {
		const { descriptor } = this.options;
		const out = new Map<string, SidecarRow>();
		if (keys.length === 0) return out;
		const filter = this.resolveWhere();
		const windowed = this.windowPredicate(window);
		const rows = this.db
			.prepare(
				`select ${this.select} from ${descriptor.fromClause}
				where ${descriptor.keyExpression} in (${keys.map(() => "?").join(", ")}) and ${filter.where}${windowed.sql}`,
			)
			.all(...keys, ...filter.params, ...windowed.params) as Row[];
		const byKey = new Map(rows.map((row) => [String(row.k), this.toRow(row, filter.enrichMetadata)]));
		for (const key of keys) {
			const row = byKey.get(key);
			if (row !== undefined) out.set(key, row);
		}
		return out;
	}

	private store(rows: readonly SidecarRow[], vectors: readonly (readonly number[])[] | undefined): void {
		const upsert = this.db.prepare("insert or replace into sidecar_vec (message_key, hash, vec) values (?, ?, ?)");
		this.transaction(() => {
			for (const [index, row] of rows.entries()) {
				upsert.run(row.key, row.hash, encodeVector(vectors?.[index] ?? []));
			}
		});
		this.lastSemantic = undefined;
	}

	private *storedVectors(): Generator<KeyedVector> {
		const rows = this.db
			.prepare("select message_key, vec from sidecar_vec where length(vec) > 0")
			.iterate() as Iterable<Row>;
		for (const row of rows) {
			const vector = row.vec instanceof Uint8Array ? decodeVector(row.vec) : undefined;
			if (vector !== undefined) yield { key: String(row.message_key), vector };
		}
	}

	private transaction(work: () => void): void {
		this.db.exec("begin immediate");
		try {
			work();
			this.db.exec("commit");
		} catch (error) {
			this.db.exec("rollback");
			throw error;
		}
	}

	private toRow(
		row: Row,
		enrichMetadata?: (metadata: Readonly<Record<string, string>>) => Readonly<Record<string, string>>,
	): SidecarRow {
		const rawMetadata: Record<string, string> = {};
		for (const [index, column] of this.options.descriptor.metadata.entries()) {
			const value = row[`m${index}`];
			if ((typeof value === "string" && value.length > 0) || typeof value === "number")
				rawMetadata[column.key] = String(value);
		}
		const metadata = enrichMetadata === undefined ? rawMetadata : { ...enrichMetadata(rawMetadata) };
		const title = typeof row.title === "string" && row.title.length > 0 ? row.title : undefined;
		const epoch = typeof row.epoch === "number" && Number.isFinite(row.epoch) ? row.epoch : undefined;
		const content = String(row.content ?? "");
		const input = `${title ?? ""}\n${content}`.slice(0, MAX_EMBED_INPUT_CHARS);
		return {
			key: String(row.k),
			content,
			title,
			epoch,
			metadata,
			input,
			hash: createHash("sha1").update(input).digest("hex"),
		};
	}

	private toHit(row: SidecarRow, score: number): SidecarHit {
		return {
			key: row.key,
			content: row.content,
			score,
			...(row.title !== undefined ? { title: row.title } : {}),
			...(row.epoch !== undefined ? { publishedAt: Math.round(row.epoch * 1000) } : {}),
			metadata: row.metadata,
		};
	}
}

function encodeSqliteUriPath(rest: string): string {
	return rest
		.split(/[\\/]+/u)
		.filter((segment) => segment.length > 0)
		.map((segment) => encodeURIComponent(segment))
		.join("/");
}

export function toReadOnlySqliteAttachUri(dbPath: string): string {
	const extendedUnc = /^\\\\\?\\UNC\\([^\\/]+)[\\/](.*)$/iu.exec(dbPath);
	if (extendedUnc !== null) {
		const host = encodeURIComponent(extendedUnc[1] ?? "");
		const rest = encodeSqliteUriPath(extendedUnc[2] ?? "");
		return `file:////${host}/${rest}?mode=ro`;
	}
	const extendedDrive = /^\\\\\?\\([A-Za-z]:)[\\/](.*)$/u.exec(dbPath);
	if (extendedDrive !== null) {
		const drive = extendedDrive[1] ?? "";
		const rest = encodeSqliteUriPath(extendedDrive[2] ?? "");
		return `file:///${drive}/${rest}?mode=ro`;
	}
	const unc = /^\\\\([^\\/?][^\\/]*)[\\/](.*)$/u.exec(dbPath);
	if (unc !== null) {
		const host = encodeURIComponent(unc[1] ?? "");
		const rest = encodeSqliteUriPath(unc[2] ?? "");
		return `file:////${host}/${rest}?mode=ro`;
	}
	const drive = /^([A-Za-z]:)[\\/](.*)$/u.exec(dbPath);
	if (drive !== null) {
		const letter = drive[1] ?? "";
		const rest = encodeSqliteUriPath(drive[2] ?? "");
		return `file:///${letter}/${rest}?mode=ro`;
	}
	const href = pathToFileURL(dbPath).href;
	if (href.startsWith("file://") && !href.startsWith("file:///") && !href.startsWith("file://localhost/")) {
		return `file:////${href.slice("file://".length)}?mode=ro`;
	}
	return `${href}?mode=ro`;
}

export function toMatchQuery(text: string): string | undefined {
	const terms = [...new Set(text.match(/[\p{L}\p{N}_]+/gu) ?? [])];
	return terms.length === 0 ? undefined : terms.map((term) => `"${term}"`).join(" OR ");
}

function errorMessage(error: unknown): string {
	return error instanceof Error ? error.message : String(error);
}
