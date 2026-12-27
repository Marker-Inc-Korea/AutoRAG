import { createHash } from "node:crypto";
import { mkdirSync, rmSync } from "node:fs";
import { dirname } from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { Embedder, EmbeddingIdentity } from "../embedding/embedder.ts";
import { bm25Scores } from "../retrieval/bm25.ts";
import type { JudgedEvidenceRecord } from "./judged-evidence.ts";

export const SIMILAR_QUESTION_LIMIT = 25;

export const VECTOR_MIN_SIMILARITY = 0.5;

const RRF_K = 60;
const VECTOR_STORE_VERSION = 1;

export interface SimilarQuestion {
	readonly question: string;
	readonly score: number;
	readonly records: readonly JudgedEvidenceRecord[];
}

export interface SimilarQuestionsOptions {
	readonly limit?: number;
	readonly embedder?: Embedder;
	readonly vectorStorePath?: string;
}

export interface SimilarQuestionsResult {
	readonly questions: readonly SimilarQuestion[];
	readonly fallbackReason?: string;
}

export function memoryVectorStorePath(memoryPath: string): string {
	return `${memoryPath}.vectors.db`;
}

function questionKey(question: string): string {
	return createHash("sha256").update(question).digest("hex");
}

function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
	let dot = 0;
	let normA = 0;
	let normB = 0;
	for (let index = 0; index < Math.min(a.length, b.length); index++) {
		const x = a[index] ?? 0;
		const y = b[index] ?? 0;
		dot += x * y;
		normA += x * x;
		normB += y * y;
	}
	return normA === 0 || normB === 0 ? 0 : dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

const VECTOR_QUERY_BATCH_SIZE = 500;

class VectorStore {
	private readonly db: DatabaseSync;
	private wrote = false;

	private constructor(db: DatabaseSync) {
		this.db = db;
	}

	static open(path: string, identity: EmbeddingIdentity): VectorStore {
		mkdirSync(dirname(path), { recursive: true });
		try {
			return VectorStore.init(new DatabaseSync(path), identity);
		} catch {
			for (const suffix of ["", "-wal", "-shm"]) rmSync(`${path}${suffix}`, { force: true });
			return VectorStore.init(new DatabaseSync(path), identity);
		}
	}

	private static init(db: DatabaseSync, identity: EmbeddingIdentity): VectorStore {
		try {
			db.exec(`PRAGMA busy_timeout = 5000;
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA journal_size_limit = 8388608;
PRAGMA cache_size = -4000;
PRAGMA temp_store = MEMORY;
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB NOT NULL) WITHOUT ROWID;`);
			const wanted = JSON.stringify([VECTOR_STORE_VERSION, identity.provider, identity.model, identity.dimension]);
			const stored = db.prepare("SELECT value FROM meta WHERE key = 'identity'").get() as
				| { value: string }
				| undefined;
			const store = new VectorStore(db);
			if (stored?.value !== wanted) {
				db.exec("BEGIN IMMEDIATE");
				db.exec("DELETE FROM vectors");
				db.prepare("INSERT OR REPLACE INTO meta (key, value) VALUES ('identity', ?)").run(wanted);
				db.exec("COMMIT");
				store.wrote = true;
			}
			return store;
		} catch (error) {
			db.close();
			throw error;
		}
	}

	load(dimension: number, keys?: readonly string[]): Map<string, Float32Array> {
		const vectors = new Map<string, Float32Array>();
		const expectedBytes = dimension * Float32Array.BYTES_PER_ELEMENT;
		const collect = (rows: readonly { key: string; vector: Uint8Array }[]): void => {
			for (const row of rows) {
				if (row.vector.byteLength !== expectedBytes) continue;
				const copy = new Float32Array(dimension);
				new Uint8Array(copy.buffer).set(row.vector);
				vectors.set(row.key, copy);
			}
		};
		if (keys === undefined) {
			collect(this.db.prepare("SELECT key, vector FROM vectors").all() as { key: string; vector: Uint8Array }[]);
			return vectors;
		}
		if (keys.length === 0) return vectors;
		for (let offset = 0; offset < keys.length; offset += VECTOR_QUERY_BATCH_SIZE) {
			const batch = keys.slice(offset, offset + VECTOR_QUERY_BATCH_SIZE);
			const placeholders = batch.map(() => "?").join(", ");
			const rows = this.db
				.prepare(`SELECT key, vector FROM vectors WHERE key IN (${placeholders})`)
				.all(...batch) as { key: string; vector: Uint8Array }[];
			collect(rows);
		}
		return vectors;
	}

	save(entries: readonly (readonly [string, Float32Array])[]): void {
		const insert = this.db.prepare("INSERT OR REPLACE INTO vectors (key, vector) VALUES (?, ?)");
		this.db.exec("BEGIN IMMEDIATE");
		try {
			for (const [key, vector] of entries) {
				insert.run(key, new Uint8Array(vector.buffer, vector.byteOffset, vector.byteLength));
			}
			this.db.exec("COMMIT");
			this.wrote = true;
		} catch (error) {
			this.db.exec("ROLLBACK");
			throw error;
		}
	}

	close(): void {
		if (this.wrote) {
			try {
				this.db.exec("PRAGMA wal_checkpoint(PASSIVE);");
			} catch {}
		}
		this.db.close();
	}
}

async function rankByVector(
	questions: readonly string[],
	query: string,
	embedder: Embedder,
	vectorStorePath: string | undefined,
): Promise<number[]> {
	const identity = await embedder.identity();
	let store: VectorStore | undefined;
	if (vectorStorePath !== undefined) {
		try {
			store = VectorStore.open(vectorStorePath, identity);
		} catch {}
	}
	try {
		const keyedQuestions = questions.map((question) => ({ question, key: questionKey(question) }));
		const vectors =
			store?.load(
				identity.dimension,
				keyedQuestions.map((entry) => entry.key),
			) ?? new Map<string, Float32Array>();
		const missing = keyedQuestions.filter((entry) => !vectors.has(entry.key));
		const embedded = await embedder.embed([query, ...missing.map((entry) => entry.question)], { role: "document" });
		const queryVector = embedded[0];
		if (queryVector === undefined || embedded.length !== missing.length + 1) {
			throw new Error("embedder returned a different number of vectors than texts");
		}
		const fresh: [string, Float32Array][] = [];
		for (const [index, entry] of missing.entries()) {
			const vector = embedded[index + 1];
			if (vector === undefined || vector.length !== identity.dimension) continue;
			const pair: [string, Float32Array] = [entry.key, Float32Array.from(vector)];
			vectors.set(pair[0], pair[1]);
			fresh.push(pair);
		}
		try {
			if (fresh.length > 0) store?.save(fresh);
		} catch {}
		return keyedQuestions
			.map((entry, index) => ({
				index,
				similarity: cosine(queryVector, vectors.get(entry.key) ?? []),
			}))
			.filter((entry) => entry.similarity >= VECTOR_MIN_SIMILARITY)
			.sort((a, b) => b.similarity - a.similarity || a.index - b.index)
			.map((entry) => entry.index);
	} finally {
		store?.close();
	}
}

export async function findSimilarQuestions(
	records: readonly JudgedEvidenceRecord[],
	query: string,
	options: SimilarQuestionsOptions = {},
): Promise<SimilarQuestionsResult> {
	const groups = new Map<string, JudgedEvidenceRecord[]>();
	for (const record of records) {
		const group = groups.get(record.question);
		if (group === undefined) groups.set(record.question, [record]);
		else group.push(record);
	}
	const questions = [...groups.keys()];
	if (questions.length === 0 || query.trim().length === 0) return { questions: [] };

	let vectorRanking: number[] = [];
	let fallbackReason: string | undefined;
	if (options.embedder !== undefined) {
		try {
			vectorRanking = await rankByVector(questions, query, options.embedder, options.vectorStorePath);
		} catch (error) {
			fallbackReason = `Semantic matching of similar questions was unavailable; ranked by keywords only. ${error instanceof Error ? error.message : String(error)}`;
		}
	}

	const scores = new Map<number, number>();
	const keywordRanking = bm25Scores(query, questions)
		.map((score, index) => ({ index, score }))
		.filter((entry) => entry.score > 0)
		.sort((a, b) => b.score - a.score || a.index - b.index)
		.map((entry) => entry.index);
	for (const ranking of [keywordRanking, vectorRanking]) {
		for (const [rank, index] of ranking.entries()) {
			scores.set(index, (scores.get(index) ?? 0) + 1 / (RRF_K + rank + 1));
		}
	}
	const ranked: { entry: SimilarQuestion; newestAt: number }[] = [];
	for (const [index, score] of scores) {
		const question = questions[index];
		const group = question === undefined ? undefined : groups.get(question);
		if (question === undefined || group === undefined) continue;
		const records = [...group].sort((a, b) => b.probability - a.probability || b.createdAt - a.createdAt);
		ranked.push({
			entry: { question, score, records },
			newestAt: Math.max(...records.map((record) => record.createdAt)),
		});
	}
	ranked.sort((a, b) => b.entry.score - a.entry.score || b.newestAt - a.newestAt);
	return {
		questions: ranked.slice(0, options.limit ?? SIMILAR_QUESTION_LIMIT).map(({ entry }) => entry),
		...(fallbackReason !== undefined ? { fallbackReason } : {}),
	};
}
