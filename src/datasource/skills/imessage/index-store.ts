/**
 * Workspace-local SQLite FTS5 + vector index for macOS iMessage/SMS/RCS messages.
 *
 * Apple's `~/Library/Messages/chat.db` has no FTS5 table and stores many modern messages in
 * binary `attributedBody` (`typedstream`) blobs, so AutoRAG maintains this compact workspace-local
 * index at `<workspace>/.autorag/datasources/<name>/<instance>/imessage.sqlite` while keeping
 * `chat.db` strictly read-only.
 *
 * Invariants:
 *  - Lazy: construction and read queries against an unindexed workspace create nothing on disk.
 *  - Incremental: only new or edited messages are updated and embedded; deleted/retracted or
 *    out-of-allowlist messages are pruned from both FTS5 and vectors.
 *  - Privacy: when `secretRedactionEnabled()` is true, OTP codes and API keys are redacted before
 *    storage and before embedding.
 */

import { createHash } from "node:crypto";
import { existsSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { DatabaseSync, type SQLInputValue } from "node:sqlite";
import type { EmbeddingIdentity } from "../../../embedding/embedder.ts";
import { redactSecrets, secretRedactionEnabled } from "../../../privacy/index.ts";
import type { TimeWindow } from "../../../retrieval/time-window.ts";
import { compileGrepPattern, escapeSqlLike, matchLinesInText } from "../../grep.ts";
import {
	decodeVector,
	encodeVector,
	type KeyedVector,
	reciprocalRankFusion,
	type ScoredKey,
	topKByCosine,
} from "../../sidecar/fusion.ts";
import { toMatchQuery } from "../../sidecar/index.ts";
import type { IMessageGrepHit, IMessageIndexStoreOptions, IMessageRecord, IMessageSearchHit } from "./types.ts";

const DEFAULT_BATCH_SIZE = 256;
const DEFAULT_MAX_EMBED_PER_SYNC = 16_384;
const MAX_EMBED_INPUT_CHARS = 8192;
const BUSY_TIMEOUT_MS = 5000;
const POOL_FACTOR = 3;
const WINDOW_POOL_FACTOR = 5;
const SEMANTIC_REUSE_MS = 10_000;
const IDENTITY_KEY = "identity";

type Row = Record<string, unknown>;

export interface IMessageSemanticSyncResult {
	readonly ok: boolean;
	readonly embedded: number;
	readonly skipped: number;
	readonly pruned: number;
	readonly remaining: number;
	readonly message?: string;
}

export interface IMessageSyncOutcome {
	readonly messageCount: number;
	readonly semantic?: IMessageSemanticSyncResult;
}

export interface IMessageQueryOptions {
	readonly window?: TimeWindow;
	readonly services?: readonly string[];
}

export interface IMessageGrepOptions {
	readonly literal?: boolean;
	readonly ignoreCase?: boolean;
	readonly context?: number;
	readonly limit?: number;
	readonly maxPerMessage?: number;
	readonly window?: TimeWindow;
	readonly services?: readonly string[];
}

interface SemanticRanking {
	readonly query: string;
	readonly at: number;
	readonly vector: Promise<readonly number[] | undefined>;
	ranked: { readonly pool: number; readonly keys: ScoredKey[] } | undefined;
}

interface IndexedRow {
	readonly key: string;
	readonly chunkId: string;
	readonly content: string;
	readonly title: string | undefined;
	readonly publishedAt: number | undefined;
	readonly metadata: Record<string, string>;
	readonly embedInput: string;
	readonly contentHash: string;
}

export class IMessageIndexStore {
	private readonly options: IMessageIndexStoreOptions;
	private opened: DatabaseSync | undefined;
	private lastSemantic: SemanticRanking | undefined;

	constructor(options: IMessageIndexStoreOptions) {
		this.options = options;
	}

	/** True when an embedder is wired in and semantic indexing/search is active. */
	get semanticEnabled(): boolean {
		return this.options.embedder !== undefined;
	}

	/** Release the SQLite handle. Safe to call repeatedly. */
	close(): void {
		this.opened?.close();
		this.opened = undefined;
		this.lastSemantic = undefined;
	}

	private openForRead(): DatabaseSync | undefined {
		if (this.opened !== undefined) return this.opened;
		if (!existsSync(this.options.indexDbPath)) return undefined;
		return this.ensureDb();
	}

	private ensureDb(): DatabaseSync {
		if (this.opened !== undefined) return this.opened;
		mkdirSync(dirname(this.options.indexDbPath), { recursive: true });
		const db = new DatabaseSync(this.options.indexDbPath);
		db.exec(`pragma busy_timeout = ${BUSY_TIMEOUT_MS}`);
		db.exec("pragma journal_mode = wal");
		db.exec(`
			create table if not exists imessage_meta (
				k text primary key,
				v text not null
			);
			create table if not exists imessage_messages (
				message_key text primary key,
				chunk_id text not null,
				content text not null,
				title text,
				chat_guid text,
				chat_id text not null,
				chat_name text,
				sender_id text not null,
				sender_name text not null,
				is_from_me integer not null,
				service text not null,
				published_at integer,
				timestamp text,
				attachment_names text,
				content_hash text not null
			);
			create index if not exists idx_imessage_published_at on imessage_messages(published_at);
			create index if not exists idx_imessage_service on imessage_messages(service);
			create virtual table if not exists imessage_fts using fts5(
				content,
				title,
				sender_name,
				chat_name,
				content='imessage_messages',
				content_rowid='rowid',
				tokenize='unicode61'
			);
			create trigger if not exists imessage_ai after insert on imessage_messages begin
				insert into imessage_fts(rowid, content, title, sender_name, chat_name)
				values (new.rowid, new.content, coalesce(new.title, ''), new.sender_name, coalesce(new.chat_name, ''));
			end;
			create trigger if not exists imessage_ad after delete on imessage_messages begin
				insert into imessage_fts(imessage_fts, rowid, content, title, sender_name, chat_name)
				values ('delete', old.rowid, old.content, coalesce(old.title, ''), old.sender_name, coalesce(old.chat_name, ''));
			end;
			create trigger if not exists imessage_au after update on imessage_messages begin
				insert into imessage_fts(imessage_fts, rowid, content, title, sender_name, chat_name)
				values ('delete', old.rowid, old.content, coalesce(old.title, ''), old.sender_name, coalesce(old.chat_name, ''));
				insert into imessage_fts(rowid, content, title, sender_name, chat_name)
				values (new.rowid, new.content, coalesce(new.title, ''), new.sender_name, coalesce(new.chat_name, ''));
			end;
			create table if not exists imessage_vec (
				message_key text primary key,
				hash text not null,
				vec blob not null
			);
		`);
		this.opened = db;
		return db;
	}

	/** Incrementally sync parsed records into FTS5 and, when an embedder is configured, into vectors. */
	async sync(records: readonly IMessageRecord[], signal?: AbortSignal): Promise<IMessageSyncOutcome> {
		signal?.throwIfAborted();
		const db = this.ensureDb();
		const redact = secretRedactionEnabled();

		const existingHashes = new Map<string, string>();
		for (const row of db
			.prepare("select message_key, content_hash from imessage_messages")
			.iterate() as Iterable<Row>) {
			existingHashes.set(String(row.message_key), String(row.content_hash));
		}

		const incomingKeys = new Set<string>();
		const toUpsert: Array<{
			readonly record: IMessageRecord;
			readonly content: string;
			readonly title: string | undefined;
			readonly attachmentNames: string;
			readonly hash: string;
		}> = [];

		for (const record of records) {
			incomingKeys.add(record.key);
			const content = redact ? redactSecrets(record.content) : record.content;
			const title = record.chatName ?? record.chatId;
			const attachmentNames = record.attachmentNames.join(", ");
			const embedInput = buildEmbedInput(title, record.senderName, content);
			const hash = createHash("sha1")
				.update(
					`${embedInput}\0${record.chatGuid}\0${record.service}\0${record.publishedAt ?? ""}\0${attachmentNames}`,
				)
				.digest("hex");
			if (existingHashes.get(record.key) !== hash) {
				toUpsert.push({ record, content, title, attachmentNames, hash });
			}
		}

		const toDelete: string[] = [];
		for (const key of existingHashes.keys()) {
			if (!incomingKeys.has(key)) toDelete.push(key);
		}

		if (toDelete.length > 0 || toUpsert.length > 0) {
			const deleteMsg = db.prepare("delete from imessage_messages where message_key = ?");
			const deleteVec = db.prepare("delete from imessage_vec where message_key = ?");
			const upsertMsg = db.prepare(`
				insert into imessage_messages (
					message_key, chunk_id, content, title, chat_guid, chat_id, chat_name,
					sender_id, sender_name, is_from_me, service, published_at, timestamp,
					attachment_names, content_hash
				) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
				on conflict(message_key) do update set
					chunk_id = excluded.chunk_id,
					content = excluded.content,
					title = excluded.title,
					chat_guid = excluded.chat_guid,
					chat_id = excluded.chat_id,
					chat_name = excluded.chat_name,
					sender_id = excluded.sender_id,
					sender_name = excluded.sender_name,
					is_from_me = excluded.is_from_me,
					service = excluded.service,
					published_at = excluded.published_at,
					timestamp = excluded.timestamp,
					attachment_names = excluded.attachment_names,
					content_hash = excluded.content_hash
			`);
			this.transaction(db, () => {
				for (const key of toDelete) {
					deleteMsg.run(key);
					deleteVec.run(key);
				}
				for (const item of toUpsert) {
					const { record, content, title, attachmentNames, hash } = item;
					upsertMsg.run(
						record.key,
						record.chunkId,
						content,
						title ?? null,
						record.chatGuid || null,
						record.chatId,
						record.chatName ?? null,
						record.senderId,
						record.senderName,
						record.isFromMe ? 1 : 0,
						record.service,
						record.publishedAt ?? null,
						record.timestamp ?? null,
						attachmentNames.length > 0 ? attachmentNames : null,
						hash,
					);
				}
			});
			this.lastSemantic = undefined;
		}

		if (this.options.embedder === undefined) {
			return { messageCount: records.length };
		}

		const semantic = await this.syncVectors(db, signal);
		return { messageCount: records.length, semantic };
	}

	private async syncVectors(db: DatabaseSync, signal?: AbortSignal): Promise<IMessageSemanticSyncResult> {
		const { embedder } = this.options;
		if (embedder === undefined) {
			return { ok: false, embedded: 0, skipped: 0, pruned: 0, remaining: 0, message: "no embedder configured" };
		}
		let identity: EmbeddingIdentity;
		try {
			identity = await embedder.identity();
		} catch (error) {
			return {
				ok: false,
				embedded: 0,
				skipped: 0,
				pruned: 0,
				remaining: 0,
				message: error instanceof Error ? error.message : String(error),
			};
		}
		this.adoptIdentity(db, identity);

		const prunedResult = db
			.prepare("delete from imessage_vec where message_key not in (select message_key from imessage_messages)")
			.run();
		const pruned = Number(prunedResult.changes);
		if (pruned > 0) this.lastSemantic = undefined;

		const pendingRows = db
			.prepare(
				`select m.message_key as k
				from imessage_messages m
				left join imessage_vec v on v.message_key = m.message_key
				where v.hash is null or v.hash <> m.content_hash`,
			)
			.all() as Row[];
		const pendingKeys = pendingRows.map((row) => String(row.k));

		const batchSize = Math.max(1, this.options.batchSize ?? DEFAULT_BATCH_SIZE);
		const budget = Math.max(1, this.options.maxEmbedPerSync ?? DEFAULT_MAX_EMBED_PER_SYNC);
		const target = Math.min(pendingKeys.length, budget);

		const embedBatch = async (rows: readonly IndexedRow[]): Promise<readonly (readonly number[])[]> => {
			signal?.throwIfAborted();
			const vectors = await embedder.embed(
				rows.map((row) => row.embedInput),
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
			signal?.throwIfAborted();
			const slice = pendingKeys.slice(offset, Math.min(offset + batchSize, target));
			const rows = [...this.hydrate(db, slice).values()];
			if (rows.length === 0) continue;
			try {
				this.storeVectors(db, rows, await embedBatch(rows));
				embedded += rows.length;
			} catch (batchError) {
				const rejected: IndexedRow[] = [];
				let lastError: unknown = batchError;
				for (const row of rows) {
					try {
						this.storeVectors(db, [row], await embedBatch([row]));
						embedded += 1;
					} catch (error) {
						rejected.push(row);
						lastError = error;
					}
				}
				if (rejected.length === 0) continue;
				if (embedded === 0) {
					return {
						ok: false,
						embedded,
						skipped,
						pruned,
						remaining: pendingKeys.length,
						message: lastError instanceof Error ? lastError.message : String(lastError),
					};
				}
				this.storeVectors(db, rejected, undefined);
				skipped += rejected.length;
			}
		}

		return {
			ok: true,
			embedded,
			skipped,
			pruned,
			remaining: pendingKeys.length - embedded - skipped,
		};
	}

	private adoptIdentity(db: DatabaseSync, identity: EmbeddingIdentity): void {
		const serialized = JSON.stringify(identity);
		const current = db.prepare("select v from imessage_meta where k = ?").get(IDENTITY_KEY) as Row | undefined;
		if (current?.v === serialized) return;
		this.transaction(db, () => {
			db.exec("delete from imessage_vec");
			db.prepare("insert or replace into imessage_meta (k, v) values (?, ?)").run(IDENTITY_KEY, serialized);
		});
		this.lastSemantic = undefined;
	}

	private storeVectors(
		db: DatabaseSync,
		rows: readonly IndexedRow[],
		vectors: readonly (readonly number[])[] | undefined,
	): void {
		const upsert = db.prepare("insert or replace into imessage_vec (message_key, hash, vec) values (?, ?, ?)");
		this.transaction(db, () => {
			for (const [index, row] of rows.entries()) {
				upsert.run(row.key, row.contentHash, encodeVector(vectors?.[index] ?? []));
			}
		});
		this.lastSemantic = undefined;
	}

	/** Distinct message services currently indexed (e.g. `["iMessage", "SMS"]`). */
	distinctServices(): string[] {
		const db = this.openForRead();
		if (db === undefined) return [];
		const rows = db
			.prepare("select distinct service from imessage_messages where service <> '' order by service asc")
			.all() as Row[];
		return rows.map((row) => String(row.service));
	}

	/** BM25-ranked FTS5 lexical search with native SQL window and service filtering before `topK`. */
	searchLexical(query: string, topK: number, options: IMessageQueryOptions = {}): IMessageSearchHit[] {
		const match = toMatchQuery(query);
		if (match === undefined || topK <= 0) return [];
		const db = this.openForRead();
		if (db === undefined) return [];
		const filter = buildFilterPredicate(options);
		const rows = db
			.prepare(
				`select m.*, bm25(imessage_fts) as rank
				from imessage_messages m
				join imessage_fts on imessage_fts.rowid = m.rowid
				where imessage_fts match ?${filter.sql}
				order by rank asc
				limit ?`,
			)
			.all(match, ...filter.params, topK) as Row[];
		return rows.map((row) => this.toHit(this.toRow(row), -Number(row.rank)));
	}

	/** Cosine search over embedded messages with native window/service hydration filtering. */
	async searchSemantic(query: string, topK: number, options: IMessageQueryOptions = {}): Promise<IMessageSearchHit[]> {
		const trimmed = query.trim();
		if (this.options.embedder === undefined || trimmed.length === 0 || topK <= 0) return [];
		const db = this.openForRead();
		if (db === undefined) return [];
		const needsWiderPool = options.window !== undefined || (options.services?.length ?? 0) > 0;
		const ranked = await this.rankSemantic(
			db,
			trimmed,
			topK * POOL_FACTOR * (needsWiderPool ? WINDOW_POOL_FACTOR : 1),
		);
		if (ranked.length === 0) return [];
		const live = this.hydrate(
			db,
			ranked.map((entry) => entry.key),
			options,
		);
		const hits: IMessageSearchHit[] = [];
		for (const entry of ranked) {
			const row = live.get(entry.key);
			if (row !== undefined) hits.push(this.toHit(row, entry.score));
			if (hits.length >= topK) break;
		}
		return hits;
	}

	/** Reciprocal-rank fusion of lexical BM25 and semantic cosine search; falls back to BM25 when semantic is unavailable. */
	async searchHybrid(query: string, topK: number, options: IMessageQueryOptions = {}): Promise<IMessageSearchHit[]> {
		if (topK <= 0) return [];
		const pool = topK * POOL_FACTOR;
		const lexical = this.searchLexical(query, pool, options);
		const semantic = await this.searchSemantic(query, pool, options);
		if (semantic.length === 0) return lexical.slice(0, topK);
		const byKey = new Map<string, IMessageSearchHit>();
		for (const hit of [...semantic, ...lexical]) byKey.set(hit.key, hit);
		const fused: IMessageSearchHit[] = [];
		for (const entry of reciprocalRankFusion([lexical.map((hit) => hit.key), semantic.map((hit) => hit.key)])) {
			const hit = byKey.get(entry.key);
			if (hit !== undefined) fused.push({ ...hit, score: entry.score });
			if (fused.length >= topK) break;
		}
		return fused;
	}

	/** Exact substring or regex grep over indexed messages without invoking embedding or ranking models. */
	grepExact(pattern: string, options: IMessageGrepOptions = {}): IMessageGrepHit[] {
		if (pattern.length === 0) return [];
		const db = this.openForRead();
		if (db === undefined) return [];
		const limit = Math.max(1, Math.floor(options.limit ?? 100));
		const maxPerMessage = Math.max(1, Math.floor(options.maxPerMessage ?? 10));
		const context = Math.min(20, Math.max(0, Math.floor(options.context ?? 0)));
		const matcher = compileGrepPattern(pattern, {
			literal: options.literal,
			ignoreCase: options.ignoreCase,
		});
		const filter = buildFilterPredicate(options);
		const likeClauses: string[] = [];
		const likeParams: SQLInputValue[] = [];
		if (options.literal) {
			likeClauses.push("m.content like ? escape '\\'");
			likeParams.push(`%${escapeSqlLike(pattern)}%`);
		}
		const extraLike = likeClauses.length > 0 ? ` and ${likeClauses.join(" and ")}` : "";
		const rows = db
			.prepare(
				`select m.* from imessage_messages m
				where 1 = 1${filter.sql}${extraLike}
				order by coalesce(m.published_at, 0) desc`,
			)
			.iterate(...filter.params, ...likeParams) as Iterable<Row>;

		const hits: IMessageGrepHit[] = [];
		for (const raw of rows) {
			const parsed = this.toRow(raw);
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

	private async rankSemantic(db: DatabaseSync, query: string, pool: number): Promise<ScoredKey[]> {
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
			cached.ranked = { pool: wide, keys: topKByCosine(vector, this.storedVectors(db), wide) };
		}
		return cached.ranked.keys.slice(0, pool);
	}

	private *storedVectors(db: DatabaseSync): Generator<KeyedVector> {
		const rows = db
			.prepare("select message_key, vec from imessage_vec where length(vec) > 0")
			.iterate() as Iterable<Row>;
		for (const row of rows) {
			const vector = row.vec instanceof Uint8Array ? decodeVector(row.vec) : undefined;
			if (vector !== undefined) yield { key: String(row.message_key), vector };
		}
	}

	private hydrate(
		db: DatabaseSync,
		keys: readonly string[],
		options: IMessageQueryOptions = {},
	): Map<string, IndexedRow> {
		const out = new Map<string, IndexedRow>();
		if (keys.length === 0) return out;
		const filter = buildFilterPredicate(options);
		const rows = db
			.prepare(
				`select m.* from imessage_messages m
				where m.message_key in (${keys.map(() => "?").join(", ")})${filter.sql}`,
			)
			.all(...keys, ...filter.params) as Row[];
		const byKey = new Map(rows.map((row) => [String(row.message_key), this.toRow(row)]));
		for (const key of keys) {
			const row = byKey.get(key);
			if (row !== undefined) out.set(key, row);
		}
		return out;
	}

	private transaction(db: DatabaseSync, work: () => void): void {
		db.exec("begin immediate");
		try {
			work();
			db.exec("commit");
		} catch (error) {
			db.exec("rollback");
			throw error;
		}
	}

	private toRow(row: Row): IndexedRow {
		const content = String(row.content ?? "");
		const title = typeof row.title === "string" && row.title.length > 0 ? row.title : undefined;
		const publishedAt =
			typeof row.published_at === "number" && Number.isFinite(row.published_at) ? row.published_at : undefined;
		const senderName = String(row.sender_name ?? "");
		const metadata: Record<string, string> = {
			chatId: String(row.chat_id ?? ""),
			senderId: String(row.sender_id ?? ""),
			senderName,
			isFromMe: Number(row.is_from_me) === 1 ? "true" : "false",
			service: String(row.service ?? "iMessage"),
		};
		if (typeof row.chat_guid === "string" && row.chat_guid.length > 0) metadata.chatGuid = row.chat_guid;
		if (typeof row.chat_name === "string" && row.chat_name.length > 0) metadata.chatName = row.chat_name;
		if (typeof row.timestamp === "string" && row.timestamp.length > 0) metadata.timestamp = row.timestamp;
		if (typeof row.attachment_names === "string" && row.attachment_names.length > 0) {
			metadata.attachmentNames = row.attachment_names;
		}
		return {
			key: String(row.message_key),
			chunkId: String(row.chunk_id),
			content,
			title,
			publishedAt,
			metadata,
			embedInput: buildEmbedInput(title, senderName, content),
			contentHash: String(row.content_hash),
		};
	}

	private toHit(row: IndexedRow, score: number): IMessageSearchHit {
		return {
			key: row.key,
			chunkId: row.chunkId,
			content: row.content,
			score,
			...(row.title !== undefined ? { title: row.title } : {}),
			...(row.publishedAt !== undefined ? { publishedAt: row.publishedAt } : {}),
			metadata: row.metadata,
		};
	}
}

function buildEmbedInput(title: string | undefined, senderName: string, content: string): string {
	const header = [title, senderName]
		.filter((part): part is string => typeof part === "string" && part.length > 0)
		.join(" — ");
	return (header.length > 0 ? `${header}\n${content}` : content).slice(0, MAX_EMBED_INPUT_CHARS);
}

function buildFilterPredicate(options: IMessageQueryOptions): {
	readonly sql: string;
	readonly params: SQLInputValue[];
} {
	const clauses: string[] = [];
	const params: SQLInputValue[] = [];
	if (options.window?.since !== undefined) {
		clauses.push("m.published_at >= ?");
		params.push(options.window.since);
	}
	if (options.window?.until !== undefined) {
		clauses.push("m.published_at < ?");
		params.push(options.window.until);
	}
	if (options.services !== undefined && options.services.length > 0) {
		const normalized = [...new Set(options.services.map((service) => service.trim().toLowerCase()).filter(Boolean))];
		if (normalized.length > 0) {
			clauses.push(`lower(m.service) in (${normalized.map(() => "?").join(", ")})`);
			params.push(...normalized);
		}
	}
	return { sql: clauses.length === 0 ? "" : ` and ${clauses.join(" and ")}`, params };
}
