import { createHash } from "node:crypto";
import { existsSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { z } from "zod";
import { bm25Scores, tokenize } from "../retrieval/bm25.ts";
import { evidenceChunkKey } from "../retrieval/evidence-id.ts";
import type { RetrievalResult } from "../retrieval/types.ts";
import type { JudgedEvidenceRecord } from "./judged-evidence.ts";
import type { SimilarQuestion } from "./similar-queries.ts";

export const RANKING_LOG_SCHEMA_VERSION = 1;

export function rankingLogPath(memoryPath: string): string {
	return `${memoryPath}.ranking.db`;
}

const observationSchema = z.object({
	stage: z.enum(["prefetch", "tool"]),
	surface: z.string(),
	method: z.string(),
	query: z.string(),
	rank: z.number().int().positive(),
	score: z.number(),
	rerankScore: z.number().optional(),
	retrievalMethodCount: z.number().optional(),
	sourceChunkCount: z.number().optional(),
	duplicateHitCount: z.number().optional(),
});

const exposureSchema = z.object({
	surface: z.string(),
	query: z.string(),
	position: z.number().int().positive(),
});

const labelsSchema = z.object({
	citedFinal: z.boolean(),
	modelCited: z.boolean(),
	relevance: z.number().optional(),
	support: z.number().optional(),
});

const candidateSchema = z.object({
	chunkId: z.string(),
	source: z.string(),
	origin: z.string().optional(),
	contentChars: z.number().int().nonnegative(),
	observations: z.array(observationSchema),
	rerank: z.object({ rank: z.number().int().positive(), score: z.number() }).optional(),
	exposures: z.array(exposureSchema),
	text: z.object({
		bm25: z.number(),
		questionCoverage: z.number(),
	}),
	memory: z.object({
		priorSupport: z.number().int().nonnegative(),
		similarQuestionSupport: z.number().int().nonnegative().nullable(),
	}),
	labels: labelsSchema,
});

const judgmentStateSchema = z.enum(["judged", "unavailable", "not-run"]);

const runSchema = z.object({
	schemaVersion: z.literal(RANKING_LOG_SCHEMA_VERSION),
	runId: z.string(),
	conversationId: z.string(),
	question: z.string(),
	startedAt: z.number(),
	finishedAt: z.number(),
	searchQueries: z.array(z.string()),
	datasources: z.array(z.string()),
	web: z.boolean(),
	reranker: z.object({ provider: z.string(), model: z.string() }).optional(),
	ltr: z.object({ modelId: z.string() }).optional(),
	judgments: z.object({ citationRelevance: judgmentStateSchema, support: judgmentStateSchema }),
	candidates: z.array(candidateSchema),
});

export type RankingObservation = z.infer<typeof observationSchema>;
export type RankingExposure = z.infer<typeof exposureSchema>;
export type RankingLabels = z.infer<typeof labelsSchema>;
export type RankingCandidate = z.infer<typeof candidateSchema>;
export type RankingRunRecord = z.infer<typeof runSchema>;
export type RankingJudgmentState = z.infer<typeof judgmentStateSchema>;

interface PendingCandidate {
	readonly key: string;
	readonly source: string;
	readonly content: string;
	readonly contentChars: number;
	readonly observations: RankingObservation[];
	readonly exposures: RankingExposure[];
	rerank?: { readonly rank: number; readonly score: number };
}

export interface RankingRunStart {
	readonly runId: string;
	readonly conversationId: string;
	readonly question: string;
	readonly startedAt: number;
}

export interface RankingRunFinish {
	readonly finalCitationKeys: readonly string[];
	readonly finishedAt: number;
	readonly priorEvidence?: readonly JudgedEvidenceRecord[];
	readonly similarQuestions?: readonly SimilarQuestion[];
	readonly origin?: (evidence: { readonly source: string; readonly method: string }) => string | undefined;
}

function metadataNumber(metadata: Record<string, unknown>, key: string): number | undefined {
	const value = metadata[key];
	return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

export class RankingRunRecorder {
	private readonly start: RankingRunStart;
	private readonly candidates = new Map<string, PendingCandidate>();
	private searchQueries: readonly string[];
	private datasources: readonly string[] = [];
	private web = false;
	private reranker: { provider: string; model: string } | undefined;
	private readonly modelCited = new Set<string>();
	private readonly relevance = new Map<string, number>();
	private relevanceState: RankingJudgmentState = "not-run";
	private support: ReadonlyMap<string, number> | undefined;
	private supportState: RankingJudgmentState = "not-run";

	constructor(start: RankingRunStart) {
		this.start = start;
		this.searchQueries = [start.question];
	}

	plan(plan: {
		readonly searchQueries: readonly string[];
		readonly datasources: readonly string[];
		readonly web: boolean;
	}): void {
		this.searchQueries = [...plan.searchQueries];
		this.datasources = [...plan.datasources];
		this.web = plan.web;
	}

	retrieved(event: {
		readonly surface: string;
		readonly query: string;
		readonly results: readonly RetrievalResult[];
	}): void {
		this.observe("prefetch", event.surface, event.query, event.results);
	}

	tool(event: {
		readonly surface: string;
		readonly query: string;
		readonly results: readonly RetrievalResult[];
	}): void {
		this.observe("tool", event.surface, event.query, event.results);
		this.exposed(event);
	}

	reranked(event: {
		readonly provider: string;
		readonly model: string;
		readonly results: readonly RetrievalResult[];
	}): void {
		this.reranker = { provider: event.provider, model: event.model };
		for (const [index, result] of event.results.entries()) {
			const candidate = this.candidate(result);
			candidate.rerank ??= { rank: index + 1, score: result.score };
		}
	}

	exposed(event: {
		readonly surface: string;
		readonly query: string;
		readonly results: readonly RetrievalResult[];
	}): void {
		for (const [index, result] of event.results.entries()) {
			this.candidate(result).exposures.push({ surface: event.surface, query: event.query, position: index + 1 });
		}
	}

	cited(keys: readonly string[], relevance: ReadonlyMap<string, number> | undefined): void {
		for (const key of keys) this.modelCited.add(key);
		if (relevance === undefined) {
			if (this.relevanceState === "not-run") this.relevanceState = "unavailable";
			return;
		}
		this.relevanceState = "judged";
		for (const [key, probability] of relevance) this.relevance.set(key, probability);
	}

	supported(support: ReadonlyMap<string, number> | undefined): void {
		this.supportState = support === undefined ? "unavailable" : "judged";
		this.support = support;
	}

	private ltrModelId: string | undefined;

	servedBy(modelId: string): void {
		this.ltrModelId = modelId;
	}

	snapshot(options: { readonly finishedAt: number }): RankingRunRecord {
		return this.finish({ finalCitationKeys: [], finishedAt: options.finishedAt });
	}

	finish(finish: RankingRunFinish): RankingRunRecord {
		const final = new Set(finish.finalCitationKeys);
		const pending = [...this.candidates.values()];
		const bm25 = bm25Scores(
			this.start.question,
			pending.map((candidate) => candidate.content),
		);
		const questionTerms = [...new Set(tokenize(this.start.question))];
		const before = (record: JudgedEvidenceRecord): boolean => record.createdAt < this.start.startedAt;
		const priorBySource = new Map<string, number>();
		for (const record of finish.priorEvidence ?? []) {
			if (before(record)) priorBySource.set(record.source, (priorBySource.get(record.source) ?? 0) + 1);
		}
		let similarBySource: Map<string, number> | undefined;
		if (finish.similarQuestions !== undefined) {
			similarBySource = new Map();
			for (const question of finish.similarQuestions) {
				for (const record of question.records) {
					if (before(record)) similarBySource.set(record.source, (similarBySource.get(record.source) ?? 0) + 1);
				}
			}
		}
		const candidates = pending.map((candidate, index): RankingCandidate => {
			const tokens = tokenize(candidate.content);
			const covered = questionTerms.filter((term) =>
				tokens.some((token) => token === term || (term.length >= 2 && token.startsWith(term))),
			).length;
			const relevance = this.relevance.get(candidate.key);
			const support = this.support?.get(candidate.key);
			const citedFinal = final.has(candidate.key);
			const origin = finish.origin?.({
				source: candidate.source,
				method: candidate.observations[0]?.method ?? candidate.exposures[0]?.surface ?? "",
			});
			return {
				chunkId: chunkIdOf(candidate.source, candidate.content),
				source: candidate.source,
				...(origin !== undefined ? { origin } : {}),
				contentChars: candidate.contentChars,
				observations: candidate.observations,
				...(candidate.rerank !== undefined ? { rerank: candidate.rerank } : {}),
				exposures: candidate.exposures,
				text: {
					bm25: bm25[index] ?? 0,
					questionCoverage: questionTerms.length === 0 ? 0 : covered / questionTerms.length,
				},
				memory: {
					priorSupport: priorBySource.get(candidate.source) ?? 0,
					similarQuestionSupport:
						similarBySource === undefined ? null : (similarBySource.get(candidate.source) ?? 0),
				},
				labels: {
					citedFinal,
					modelCited: citedFinal || this.modelCited.has(candidate.key),
					...(relevance !== undefined ? { relevance } : {}),
					...(support !== undefined ? { support } : {}),
				},
			};
		});
		return {
			schemaVersion: RANKING_LOG_SCHEMA_VERSION,
			runId: this.start.runId,
			conversationId: this.start.conversationId,
			question: this.start.question,
			startedAt: this.start.startedAt,
			finishedAt: finish.finishedAt,
			searchQueries: [...this.searchQueries],
			datasources: [...this.datasources],
			web: this.web,
			...(this.reranker !== undefined ? { reranker: this.reranker } : {}),
			...(this.ltrModelId !== undefined ? { ltr: { modelId: this.ltrModelId } } : {}),
			judgments: { citationRelevance: this.relevanceState, support: this.supportState },
			candidates,
		};
	}

	private observe(
		stage: RankingObservation["stage"],
		surface: string,
		query: string,
		results: readonly RetrievalResult[],
	): void {
		for (const [index, result] of results.entries()) {
			const metadata = result.metadata;
			const method = typeof metadata.method === "string" ? metadata.method : surface;
			const rerankScore = metadataNumber(metadata, "rerankScore");
			const methods = metadata.retrievalMethods;
			const sourceChunkCount = metadataNumber(metadata, "sourceChunkCount");
			const duplicateHitCount = metadataNumber(metadata, "duplicateHitCount");
			this.candidate(result).observations.push({
				stage,
				surface,
				method,
				query,
				rank: index + 1,
				score: result.score,
				...(rerankScore !== undefined ? { rerankScore } : {}),
				...(Array.isArray(methods) ? { retrievalMethodCount: methods.length } : {}),
				...(sourceChunkCount !== undefined ? { sourceChunkCount } : {}),
				...(duplicateHitCount !== undefined ? { duplicateHitCount } : {}),
			});
		}
	}

	private candidate(result: RetrievalResult): PendingCandidate {
		const key = evidenceChunkKey(result.source, result.content);
		let candidate = this.candidates.get(key);
		if (candidate === undefined) {
			candidate = {
				key,
				source: result.source,
				content: result.content,
				contentChars: result.content.length,
				observations: [],
				exposures: [],
			};
			this.candidates.set(key, candidate);
		}
		return candidate;
	}
}

export interface RankingLogListing {
	readonly runs: readonly RankingRunRecord[];
	readonly skipped: number;
}

const DEFAULT_MAX_RANKING_RUNS = 5_000;
const RANKING_PRUNE_INTERVAL = 50;

export interface RankingLogStoreOptions {
	readonly maxRuns?: number;
}

export class RankingLogStore {
	private readonly db: DatabaseSync;
	private readonly maxRuns: number;
	private wrote = false;
	private appendsSincePrune = 0;

	constructor(path: string, options: RankingLogStoreOptions = {}) {
		mkdirSync(dirname(path), { recursive: true });
		this.maxRuns = Math.max(1, Math.floor(options.maxRuns ?? DEFAULT_MAX_RANKING_RUNS));
		const db = new DatabaseSync(path);
		try {
			db.exec(`PRAGMA busy_timeout = 5000;
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA journal_size_limit = 8388608;
PRAGMA cache_size = -4000;
PRAGMA temp_store = MEMORY;
CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, started_at INTEGER NOT NULL, record TEXT NOT NULL) WITHOUT ROWID;`);
		} catch (error) {
			db.close();
			throw new Error(
				`Ranking log ${path} could not be opened: ${error instanceof Error ? error.message : String(error)}`,
			);
		}
		this.db = db;
	}

	append(record: RankingRunRecord): void {
		this.db
			.prepare("INSERT OR IGNORE INTO runs (run_id, started_at, record) VALUES (?, ?, ?)")
			.run(record.runId, record.startedAt, JSON.stringify(record));
		this.wrote = true;
		this.appendsSincePrune += 1;
		if (this.appendsSincePrune >= Math.min(RANKING_PRUNE_INTERVAL, this.maxRuns)) {
			this.appendsSincePrune = 0;
			this.prune();
		}
	}

	prune(): void {
		const total = this.count();
		if (total <= this.maxRuns) return;
		const excess = total - this.maxRuns;
		this.db
			.prepare(
				"DELETE FROM runs WHERE run_id IN (SELECT run_id FROM runs ORDER BY started_at ASC, run_id ASC LIMIT ?)",
			)
			.run(excess);
	}

	list(): RankingLogListing {
		const rows = this.db.prepare("SELECT record FROM runs ORDER BY started_at, run_id").all() as {
			record: string;
		}[];
		const runs: RankingRunRecord[] = [];
		let skipped = 0;
		for (const row of rows) {
			let raw: unknown;
			try {
				raw = JSON.parse(row.record);
			} catch {
				skipped += 1;
				continue;
			}
			const parsed = runSchema.safeParse(raw);
			if (parsed.success) runs.push(parsed.data);
			else skipped += 1;
		}
		return { runs, skipped };
	}

	count(): number {
		const row = this.db.prepare("SELECT COUNT(*) AS n FROM runs").get() as { n: number };
		return row.n;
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

export function chunkIdOf(source: string, content: string): string {
	return createHash("sha256").update(evidenceChunkKey(source, content)).digest("hex").slice(0, 24);
}

export function countLoggedRuns(path: string): number {
	if (!existsSync(path)) return 0;
	const store = new RankingLogStore(path);
	try {
		return store.count();
	} finally {
		store.close();
	}
}
