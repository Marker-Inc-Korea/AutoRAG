import { createHash, randomUUID } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, unlinkSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { z } from "zod";
import { acquireFileLock, type FileLockHandle } from "../filesystem/file-lock.ts";
import { renameWithRetry } from "../mirror/atomic-write.ts";
import {
	isPathOpaqueIdentifier,
	type NormalizedEvidenceRef,
	normalizeEvidenceRef,
	normalizeEvidenceText,
} from "../retrieval/evidence-id.ts";
import type { JudgedEvidenceRecord } from "./judged-evidence.ts";

export interface EvidenceContext {
	readonly retrieverMix?: readonly string[];
	readonly parserType?: string;
	readonly documentType?: string;
	readonly documentArea?: string;
	readonly evidenceType?: string;
	readonly lineEnd?: number;
	readonly pageStart?: number;
	readonly pageEnd?: number;
	readonly section?: string;
	readonly confidence?: number;
}

export interface EvidenceChunkRecord extends NormalizedEvidenceRef, EvidenceContext {
	readonly excerptHash: string;
	readonly firstSeenAt: number;
	readonly lastSeenAt: number;
	readonly metadata?: Record<string, unknown>;
}

export interface CuratedResultRecord {
	readonly resultId: string;
	readonly sessionId: string;
	readonly number: number;
	readonly query: string;
	readonly title: string;
	readonly summary: string;
	readonly resultHash: string;
	readonly evidenceIds: readonly string[];
	readonly confidence?: number;
	readonly createdAt: number;
}

export interface RetrievalInsight {
	readonly id: string;
	readonly clusterKey: string;
	readonly domain: string;
	readonly recommendedSources: string[];
	readonly recommendedMethods: string[];
	readonly rationale: string;
	supportingEvidenceCount: number;
	confidence: number;
	readonly createdAt: number;
	updatedAt: number;
}

export type InsightExtractor = (records: readonly JudgedEvidenceRecord[], now: number) => RetrievalInsight[];

export interface MemoryWarning {
	readonly code: string;
	readonly message: string;
	readonly timestamp: number;
}

export interface MemorySchema {
	readonly version: 5;
	curatedResults: CuratedResultRecord[];
	evidenceChunks: EvidenceChunkRecord[];
	judgedEvidence: JudgedEvidenceRecord[];
	warnings: MemoryWarning[];
	insights: RetrievalInsight[];
	pendingInsightEntries: string[];
}

export interface RetrievalMemoryOptions {
	storagePath: string;
	insightExtractor?: InsightExtractor;
	readonly maxCuratedResults?: number;
	readonly maxEvidenceChunks?: number;
	readonly maxJudgedEvidence?: number;
}

export interface SessionEvidenceRef extends NormalizedEvidenceRef, EvidenceContext {
	readonly metadata?: Record<string, unknown>;
}

export interface SessionCuratedResultInput {
	readonly number: number;
	readonly title: string;
	readonly summary: string;
	readonly content: string;
	readonly method: string;
	readonly source: string;
	readonly confidence?: number;
	readonly evidenceRefs: readonly SessionEvidenceRef[];
}

export interface SessionRecordInput {
	readonly sessionId: string;
	readonly query: string;
	readonly results: readonly SessionCuratedResultInput[];
}

const MAX_WARNINGS = 50;
const DEFAULT_MAX_CURATED_RESULTS = 2_000;
const DEFAULT_MAX_EVIDENCE_CHUNKS = 4_000;
const DEFAULT_MAX_JUDGED_EVIDENCE = 4_000;
const INSIGHT_BATCH_SIZE = 100;
const MIN_INSIGHT_SUPPORT = 5;
const MIN_INSIGHT_RUNS = 2;
const MAX_CONTEXT_LABEL_LENGTH = 120;
const MAX_RETRIEVER_LABEL_LENGTH = 64;
const MAX_RETRIEVER_MIX = 8;
const INSIGHT_WARNING = "[AutoRAG] Retrieval memory insight extraction failed; continuing without insights";
const RESET_WARNING = "[AutoRAG] Retrieval memory is not v4/v5-compatible; starting fresh";
const LOCK_WAIT_TIMEOUT_MS = 5_000;
const LOCK_STALE_MS = 30_000;
const LOCK_RETRY_MS = 10;

class RetrievalMemoryLockTimeoutError extends Error {
	constructor() {
		super("Timed out waiting for retrieval memory lock");
		this.name = "RetrievalMemoryLockTimeoutError";
	}
}

function emptyMemory(): MemorySchema {
	return {
		version: 5,
		curatedResults: [],
		evidenceChunks: [],
		judgedEvidence: [],
		warnings: [],
		insights: [],
		pendingInsightEntries: [],
	};
}

function warningKey(warning: MemoryWarning): string {
	return `${warning.timestamp}\0${warning.code}\0${warning.message}`;
}

const warningSchema = z.object({ code: z.string(), message: z.string(), timestamp: z.number() });

const curatedResultSchema = z.object({
	resultId: z.string(),
	sessionId: z.string(),
	number: z.number(),
	query: z.string(),
	title: z.string(),
	summary: z.string(),
	resultHash: z.string(),
	evidenceIds: z.array(z.string()),
	confidence: z.number().optional(),
	createdAt: z.number(),
});

const evidenceChunkSchema = z
	.object({
		stableEvidenceId: z.string(),
		method: z.string(),
		source: z.string(),
		excerptHash: z.string(),
		firstSeenAt: z.number(),
		lastSeenAt: z.number(),
	})
	.passthrough();

const judgedEvidenceSchema = z.object({
	id: z.string(),
	sessionId: z.string(),
	conversationId: z.string(),
	question: z.string(),
	searchQuery: z.string(),
	method: z.string(),
	source: z.string(),
	stableEvidenceId: z.string(),
	resultNumber: z.number(),
	title: z.string(),
	excerpt: z.string(),
	probability: z.number(),
	createdAt: z.number(),
});

const insightSchema = z
	.object({
		id: z.string(),
		clusterKey: z.string(),
		domain: z.string(),
		recommendedSources: z.array(z.string()),
		recommendedMethods: z.array(z.string()),
		rationale: z.string(),
		supportingEvidenceCount: z.number().optional(),
		supportingSignalCount: z.number().optional(),
		confidence: z.number(),
		createdAt: z.number(),
		updatedAt: z.number(),
	})
	.transform(({ supportingSignalCount, supportingEvidenceCount, ...rest }, ctx): RetrievalInsight => {
		const count = supportingEvidenceCount ?? supportingSignalCount;
		if (count === undefined) {
			ctx.addIssue({ code: "custom", message: "insight has no supporting count" });
			return z.NEVER;
		}
		return { ...rest, supportingEvidenceCount: count };
	});

const persistedSchema = z.object({
	version: z.union([z.literal(4), z.literal(5)]),
	curatedResults: z.array(z.unknown()),
	evidenceChunks: z.array(z.unknown()),
	warnings: z.array(z.unknown()),
	insights: z.array(z.unknown()).optional(),
	judgedEvidence: z.array(z.unknown()).optional(),
	pendingInsightEntries: z.array(z.unknown()).optional(),
});

function parseItems<T>(schema: z.ZodType<T>, items: readonly unknown[] = []): T[] {
	return items.flatMap((item) => {
		const parsed = schema.safeParse(item);
		return parsed.success ? [parsed.data] : [];
	});
}

function parsePersisted(raw: unknown): MemorySchema | undefined {
	const file = persistedSchema.safeParse(raw);
	if (!file.success) return undefined;
	const data = file.data;
	return {
		version: 5,
		curatedResults: parseItems(curatedResultSchema, data.curatedResults),
		evidenceChunks: parseItems(evidenceChunkSchema, data.evidenceChunks).map((chunk) =>
			normalizeEvidenceChunkRecord(chunk as unknown as EvidenceChunkRecord),
		),
		judgedEvidence: parseItems(judgedEvidenceSchema, data.judgedEvidence),
		warnings: parseItems(warningSchema, data.warnings),
		insights: parseItems(insightSchema, data.insights),
		pendingInsightEntries: parseItems(z.string(), data.pendingInsightEntries),
	};
}

function normalizeContextLabel(value: string | undefined, maxLength = MAX_CONTEXT_LABEL_LENGTH): string | undefined {
	if (value === undefined) return undefined;
	let withoutControls = "";
	for (const character of value) {
		const code = character.charCodeAt(0);
		withoutControls += code < 32 || code === 127 ? " " : character;
	}
	const normalized = withoutControls.replace(/\s+/gu, " ").trim().slice(0, maxLength);
	if (!normalized || !isPathOpaqueIdentifier(normalized)) return undefined;
	return normalized;
}

function validPage(value: number | undefined): number | undefined {
	return value !== undefined && Number.isInteger(value) && value > 0 ? value : undefined;
}

function normalizeEvidenceContext(context: EvidenceContext): EvidenceContext {
	const retrieverMix = Array.from(
		new Set(
			(context.retrieverMix ?? [])
				.map((value) => normalizeContextLabel(value, MAX_RETRIEVER_LABEL_LENGTH))
				.filter((value): value is string => value !== undefined),
		),
	).slice(0, MAX_RETRIEVER_MIX);
	const parserType = normalizeContextLabel(context.parserType);
	const documentType = normalizeContextLabel(context.documentType);
	const documentArea = normalizeContextLabel(context.documentArea);
	const evidenceType = normalizeContextLabel(context.evidenceType);
	const section = normalizeContextLabel(context.section);
	const lineEnd =
		context.lineEnd !== undefined && Number.isInteger(context.lineEnd) && context.lineEnd > 0
			? context.lineEnd
			: undefined;
	const pageStart = validPage(context.pageStart);
	const pageEnd = validPage(context.pageEnd);
	const pages = pageStart !== undefined && pageEnd !== undefined && pageEnd >= pageStart;
	const confidence =
		context.confidence !== undefined && Number.isFinite(context.confidence)
			? Math.max(0, Math.min(1, context.confidence))
			: undefined;
	return {
		...(retrieverMix.length > 0 ? { retrieverMix } : {}),
		...(parserType !== undefined ? { parserType } : {}),
		...(documentType !== undefined ? { documentType } : {}),
		...(documentArea !== undefined ? { documentArea } : {}),
		...(evidenceType !== undefined ? { evidenceType } : {}),
		...(lineEnd !== undefined ? { lineEnd } : {}),
		...(pages ? { pageStart, pageEnd } : {}),
		...(section !== undefined ? { section } : {}),
		...(confidence !== undefined ? { confidence } : {}),
	};
}

function normalizeEvidenceChunkRecord(record: EvidenceChunkRecord): EvidenceChunkRecord {
	const {
		retrieverMix: _retrieverMix,
		parserType: _parserType,
		documentType: _documentType,
		documentArea: _documentArea,
		evidenceType: _evidenceType,
		lineEnd: _lineEnd,
		pageStart: _pageStart,
		pageEnd: _pageEnd,
		section: _section,
		confidence: _confidence,
		evidenceLocation: _evidenceLocation,
		...base
	} = record as EvidenceChunkRecord & { readonly evidenceLocation?: unknown };
	return { ...base, ...normalizeEvidenceContext(record) };
}

function hashText(value: string): string {
	return createHash("sha256").update(value).digest("hex");
}

function resultId(sessionId: string, number: number): string {
	return `${sessionId}:${number}`;
}

function resultHash(query: string, title: string, summary: string, evidenceIds: readonly string[]): string {
	return hashText([query, title, summary, ...evidenceIds].join("\0"));
}

function normalizeInsightDomain(query: string): string {
	return query
		.toLowerCase()
		.replace(/[^\p{L}\p{N}]+/gu, " ")
		.trim()
		.split(/\s+/u)
		.filter((token) => token.length > 1)
		.slice(0, 5)
		.join(" ");
}

function insightMatches(insight: RetrievalInsight, query: string): boolean {
	const domain = normalizeInsightDomain(query);
	if (domain.length === 0) return false;
	if (insight.clusterKey === domain || insight.domain === domain) return true;
	const insightTokens = new Set(insight.clusterKey.split(" ").filter(Boolean));
	const queryTokens = domain.split(" ").filter(Boolean);
	if (insightTokens.size < 2 || queryTokens.length < 2) return false;
	let overlap = 0;
	for (const token of queryTokens) if (insightTokens.has(token)) overlap++;
	return overlap >= Math.min(2, insightTokens.size) && overlap / insightTokens.size >= 0.6;
}

function defaultInsightExtractor(records: readonly JudgedEvidenceRecord[], now: number): RetrievalInsight[] {
	const clusters = new Map<
		string,
		{
			support: number;
			probabilitySum: number;
			runs: Set<string>;
			methods: Map<string, number>;
			sources: Map<string, number>;
		}
	>();
	for (const record of records) {
		const domain = normalizeInsightDomain(record.question);
		if (domain.length === 0) continue;
		const cluster = clusters.get(domain) ?? {
			support: 0,
			probabilitySum: 0,
			runs: new Set<string>(),
			methods: new Map<string, number>(),
			sources: new Map<string, number>(),
		};
		cluster.support++;
		cluster.probabilitySum += record.probability;
		cluster.runs.add(record.sessionId);
		cluster.methods.set(record.method, (cluster.methods.get(record.method) ?? 0) + 1);
		cluster.sources.set(record.source, (cluster.sources.get(record.source) ?? 0) + 1);
		clusters.set(domain, cluster);
	}
	const byCount = (a: [string, number], b: [string, number]): number => b[1] - a[1] || a[0].localeCompare(b[0]);
	return Array.from(clusters.entries())
		.filter(([, cluster]) => cluster.support >= MIN_INSIGHT_SUPPORT && cluster.runs.size >= MIN_INSIGHT_RUNS)
		.map(([domain, cluster]): RetrievalInsight => {
			const methods = Array.from(cluster.methods.entries()).sort(byCount);
			const sources = Array.from(cluster.sources.entries()).sort(byCount);
			const methodConsistency = (methods[0]?.[1] ?? 0) / cluster.support;
			return {
				id: `insight:${hashText(domain).slice(0, 24)}`,
				clusterKey: domain,
				domain,
				recommendedSources: sources.slice(0, 3).map(([source]) => source),
				recommendedMethods: methods.slice(0, 3).map(([method]) => method),
				rationale: `${cluster.support} judged evidence record(s) from ${cluster.runs.size} search run(s) mostly came from ${methods[0]?.[0] ?? "unknown"}; advisory only, not a method disable rule`,
				supportingEvidenceCount: cluster.support,
				confidence: Math.min(1, (cluster.probabilitySum / cluster.support) * methodConsistency),
				createdAt: now,
				updatedAt: now,
			};
		})
		.sort(
			(a, b) =>
				b.confidence - a.confidence ||
				b.supportingEvidenceCount - a.supportingEvidenceCount ||
				a.domain.localeCompare(b.domain),
		);
}

export class RetrievalMemory {
	private readonly storagePath: string;
	private readonly insightExtractor: InsightExtractor;
	private readonly maxCuratedResults: number;
	private readonly maxEvidenceChunks: number;
	private readonly maxJudgedEvidence: number;
	private data: MemorySchema = emptyMemory();
	private curatedIndex = new Map<string, number>();
	private evidenceIndex = new Map<string, number>();
	private judgedIds = new Set<string>();
	private dirtyCuratedIds = new Set<string>();
	private dirtyEvidenceIds = new Set<string>();
	private dirtyJudgedIds = new Set<string>();
	private dirtyPendingIds = new Set<string>();
	private loadedWarningKeys = new Set<string>();

	constructor(options: RetrievalMemoryOptions) {
		this.storagePath = options.storagePath;
		this.insightExtractor = options.insightExtractor ?? defaultInsightExtractor;
		this.maxCuratedResults = Math.max(1, Math.floor(options.maxCuratedResults ?? DEFAULT_MAX_CURATED_RESULTS));
		this.maxEvidenceChunks = Math.max(1, Math.floor(options.maxEvidenceChunks ?? DEFAULT_MAX_EVIDENCE_CHUNKS));
		this.maxJudgedEvidence = Math.max(1, Math.floor(options.maxJudgedEvidence ?? DEFAULT_MAX_JUDGED_EVIDENCE));
	}

	load(): void {
		this.data = this.readPersistedData();
		this.rebuildIndices();
		this.clearDirty();
	}

	save(): void {
		const dir = dirname(this.storagePath);
		if (!existsSync(dir)) mkdirSync(dir, { recursive: true });
		const lock = this.acquireLock();
		const localData = this.data;
		let tmpPath: string | undefined;
		try {
			this.data = this.mergeWithPersisted(this.readPersistedData());
			this.summarizeCompleteBatches();
			this.pruneRetention();
			this.data.warnings = this.data.warnings.slice(-MAX_WARNINGS);
			tmpPath = `${this.storagePath}.${randomUUID()}.tmp`;
			writeFileSync(tmpPath, `${JSON.stringify(this.data)}\n`, "utf-8");
			lock.assertOwned();
			renameWithRetry(tmpPath, this.storagePath);
			this.rebuildIndices();
			this.clearDirty();
		} catch (error) {
			this.data = localData;
			this.rebuildIndices();
			throw error;
		} finally {
			try {
				if (tmpPath && existsSync(tmpPath)) unlinkSync(tmpPath);
			} finally {
				lock.release();
			}
		}
	}

	getSchema(): MemorySchema {
		return this.data;
	}

	getJudgedEvidence(): readonly JudgedEvidenceRecord[] {
		return this.data.judgedEvidence;
	}

	getConversationEvidence(conversationId: string): JudgedEvidenceRecord[] {
		return this.data.judgedEvidence
			.filter((record) => record.conversationId === conversationId)
			.sort((a, b) => a.createdAt - b.createdAt);
	}

	recordCuratedResultsSession(input: SessionRecordInput): void {
		const now = Date.now();
		for (const result of input.results) {
			const evidenceIds: string[] = [];
			for (const ref of result.evidenceRefs) {
				this.upsertEvidence(ref, now);
				evidenceIds.push(ref.stableEvidenceId);
			}
			const id = resultId(input.sessionId, result.number);
			const record: CuratedResultRecord = {
				resultId: id,
				sessionId: input.sessionId,
				number: result.number,
				query: input.query,
				title: result.title,
				summary: result.summary,
				resultHash: resultHash(input.query, result.title, result.summary, evidenceIds),
				evidenceIds,
				...(result.confidence !== undefined ? { confidence: result.confidence } : {}),
				createdAt: now,
			};
			const existingIndex = this.curatedIndex.get(id);
			if (existingIndex !== undefined) {
				this.data.curatedResults[existingIndex] = record;
			} else {
				this.curatedIndex.set(id, this.data.curatedResults.length);
				this.data.curatedResults.push(record);
			}
			this.dirtyCuratedIds.add(id);
		}
	}

	recordJudgedEvidence(records: readonly JudgedEvidenceRecord[]): void {
		for (const record of records) {
			if (this.judgedIds.has(record.id)) continue;
			this.judgedIds.add(record.id);
			this.data.judgedEvidence.push(record);
			this.data.pendingInsightEntries.push(record.id);
			this.dirtyJudgedIds.add(record.id);
			this.dirtyPendingIds.add(record.id);
		}
	}

	getInsights(query: string): RetrievalInsight[] {
		return this.data.insights
			.filter((insight) => insightMatches(insight, query))
			.sort(
				(a, b) =>
					b.confidence - a.confidence ||
					b.supportingEvidenceCount - a.supportingEvidenceCount ||
					b.updatedAt - a.updatedAt ||
					a.domain.localeCompare(b.domain),
			);
	}

	private rebuildIndices(): void {
		this.curatedIndex = new Map();
		for (let i = 0; i < this.data.curatedResults.length; i += 1) {
			this.curatedIndex.set(this.data.curatedResults[i]!.resultId, i);
		}
		this.evidenceIndex = new Map();
		for (let i = 0; i < this.data.evidenceChunks.length; i += 1) {
			this.evidenceIndex.set(this.data.evidenceChunks[i]!.stableEvidenceId, i);
		}
		this.judgedIds = new Set(this.data.judgedEvidence.map((record) => record.id));
	}

	private clearDirty(): void {
		this.dirtyCuratedIds.clear();
		this.dirtyEvidenceIds.clear();
		this.dirtyJudgedIds.clear();
		this.dirtyPendingIds.clear();
		this.loadedWarningKeys = new Set(this.data.warnings.map(warningKey));
	}

	private readPersistedData(): MemorySchema {
		if (!existsSync(this.storagePath)) return emptyMemory();
		try {
			const parsed: unknown = JSON.parse(readFileSync(this.storagePath, "utf-8"));
			const persisted = parsePersisted(parsed);
			if (persisted !== undefined) return persisted;
		} catch (error) {
			if (!(error instanceof Error)) throw error;
		}
		return this.incompatibleMemory();
	}

	private incompatibleMemory(): MemorySchema {
		console.warn(RESET_WARNING);
		const data = emptyMemory();
		data.warnings.push({
			code: "memory-reset",
			message: "Retrieval memory was reset because it was not v4/v5-compatible",
			timestamp: Date.now(),
		});
		return data;
	}

	private acquireLock(): FileLockHandle {
		return acquireFileLock(`${this.storagePath}.lock`, {
			timeoutMs: LOCK_WAIT_TIMEOUT_MS,
			staleMs: LOCK_STALE_MS,
			retryMs: LOCK_RETRY_MS,
			timeoutError: () => new RetrievalMemoryLockTimeoutError(),
		});
	}

	private mergeWithPersisted(persisted: MemorySchema): MemorySchema {
		const merged = persisted;

		if (this.dirtyCuratedIds.size > 0) {
			const mergedIndex = new Map<string, number>();
			for (let i = 0; i < merged.curatedResults.length; i += 1) {
				mergedIndex.set(merged.curatedResults[i]!.resultId, i);
			}
			for (const id of this.dirtyCuratedIds) {
				const localIdx = this.curatedIndex.get(id);
				if (localIdx === undefined) continue;
				const record = this.data.curatedResults[localIdx]!;
				const existingIndex = mergedIndex.get(id);
				if (existingIndex === undefined) {
					mergedIndex.set(id, merged.curatedResults.length);
					merged.curatedResults.push(record);
				} else if (record.createdAt >= merged.curatedResults[existingIndex]!.createdAt) {
					merged.curatedResults[existingIndex] = record;
				}
			}
		}

		if (this.dirtyEvidenceIds.size > 0) {
			const mergedIndex = new Map<string, number>();
			for (let i = 0; i < merged.evidenceChunks.length; i += 1) {
				mergedIndex.set(merged.evidenceChunks[i]!.stableEvidenceId, i);
			}
			for (const id of this.dirtyEvidenceIds) {
				const localIdx = this.evidenceIndex.get(id);
				if (localIdx === undefined) continue;
				const record = this.data.evidenceChunks[localIdx]!;
				const existingIndex = mergedIndex.get(id);
				if (existingIndex === undefined) {
					mergedIndex.set(id, merged.evidenceChunks.length);
					merged.evidenceChunks.push(record);
					continue;
				}
				const existing = merged.evidenceChunks[existingIndex]!;
				const latest = record.lastSeenAt >= existing.lastSeenAt ? record : existing;
				merged.evidenceChunks[existingIndex] = {
					...latest,
					firstSeenAt: Math.min(existing.firstSeenAt, record.firstSeenAt),
					lastSeenAt: Math.max(existing.lastSeenAt, record.lastSeenAt),
				};
			}
		}

		if (this.dirtyJudgedIds.size > 0) {
			const judgedIds = new Set(merged.judgedEvidence.map((record) => record.id));
			for (const record of this.data.judgedEvidence) {
				if (!this.dirtyJudgedIds.has(record.id) || judgedIds.has(record.id)) continue;
				judgedIds.add(record.id);
				merged.judgedEvidence.push(record);
			}
		}

		if (this.dirtyPendingIds.size > 0) {
			const pending = new Set(merged.pendingInsightEntries);
			for (const id of this.data.pendingInsightEntries) {
				if (!this.dirtyPendingIds.has(id) || pending.has(id)) continue;
				pending.add(id);
				merged.pendingInsightEntries.push(id);
			}
		}

		if (this.data.warnings.length > 0) {
			const warningKeys = new Set(merged.warnings.map(warningKey));
			for (const warning of this.data.warnings) {
				const key = warningKey(warning);
				if (this.loadedWarningKeys.has(key) || warningKeys.has(key)) continue;
				warningKeys.add(key);
				merged.warnings.push(warning);
			}
		}

		return merged;
	}

	private pruneRetention(): void {
		if (this.data.curatedResults.length > this.maxCuratedResults) {
			this.data.curatedResults = this.data.curatedResults.slice(-this.maxCuratedResults);
		}
		if (this.data.evidenceChunks.length > this.maxEvidenceChunks) {
			const referenced = new Set<string>();
			for (const item of this.data.curatedResults) {
				for (const id of item.evidenceIds) referenced.add(id);
			}
			const kept: EvidenceChunkRecord[] = [];
			const unreferenced: EvidenceChunkRecord[] = [];
			for (const chunk of this.data.evidenceChunks) {
				if (referenced.has(chunk.stableEvidenceId)) kept.push(chunk);
				else unreferenced.push(chunk);
			}
			const remaining = Math.max(0, this.maxEvidenceChunks - kept.length);
			const tail = remaining > 0 ? unreferenced.slice(-remaining) : [];
			this.data.evidenceChunks =
				kept.length > this.maxEvidenceChunks ? kept.slice(-this.maxEvidenceChunks) : [...kept, ...tail];
		}
		if (this.data.judgedEvidence.length > this.maxJudgedEvidence) {
			const pendingSet = new Set(this.data.pendingInsightEntries);
			const kept = this.data.judgedEvidence.slice(-this.maxJudgedEvidence);
			const keptIds = new Set(kept.map((record) => record.id));
			const pinned: JudgedEvidenceRecord[] = [];
			for (const record of this.data.judgedEvidence) {
				if (pendingSet.has(record.id) && !keptIds.has(record.id)) {
					pinned.push(record);
					keptIds.add(record.id);
				}
			}
			this.data.judgedEvidence = pinned.length === 0 ? kept : [...pinned, ...kept];
		}
	}

	private summarizeCompleteBatches(): void {
		const pending = this.data.pendingInsightEntries;
		const completeBatchCount = Math.floor(pending.length / INSIGHT_BATCH_SIZE);
		if (completeBatchCount === 0) return;
		this.data.pendingInsightEntries = pending.slice(completeBatchCount * INSIGHT_BATCH_SIZE);
		const recordsById = new Map(this.data.judgedEvidence.map((record) => [record.id, record]));
		const now = Date.now();
		try {
			for (let index = 0; index < completeBatchCount; index++) {
				const batch = pending
					.slice(index * INSIGHT_BATCH_SIZE, (index + 1) * INSIGHT_BATCH_SIZE)
					.map((id) => recordsById.get(id))
					.filter((record): record is JudgedEvidenceRecord => record !== undefined);
				this.mergeInsights(this.insightExtractor(batch, now));
			}
		} catch (error) {
			console.warn(INSIGHT_WARNING);
			this.data.warnings.push({
				code: "insight-extraction-failed",
				message: `Retrieval insight extraction failed; memory save continued without insights: ${error instanceof Error ? error.message : String(error)}`,
				timestamp: now,
			});
		}
	}

	private mergeInsights(insights: readonly RetrievalInsight[]): void {
		const byCluster = new Map<string, number>();
		for (let i = 0; i < this.data.insights.length; i += 1) {
			byCluster.set(this.data.insights[i]!.clusterKey, i);
		}
		for (const insight of insights) {
			const existingIndex = byCluster.get(insight.clusterKey);
			if (existingIndex === undefined) {
				byCluster.set(insight.clusterKey, this.data.insights.length);
				this.data.insights.push(insight);
				continue;
			}
			const existing = this.data.insights[existingIndex]!;
			const sources = Array.from(new Set([...existing.recommendedSources, ...insight.recommendedSources])).slice(
				0,
				3,
			);
			const methods = Array.from(new Set([...existing.recommendedMethods, ...insight.recommendedMethods])).slice(
				0,
				3,
			);
			const support = existing.supportingEvidenceCount + insight.supportingEvidenceCount;
			this.data.insights[existingIndex] = {
				...existing,
				recommendedSources: sources,
				recommendedMethods: methods,
				rationale: insight.rationale,
				supportingEvidenceCount: support,
				confidence: Math.max(existing.confidence, insight.confidence, Math.min(1, support / 100)),
				updatedAt: Math.max(existing.updatedAt, insight.updatedAt),
			};
		}
	}

	private upsertEvidence(ref: SessionEvidenceRef, timestamp: number): void {
		const excerpt = ref.excerpt ?? ref.content ?? "";
		const record: EvidenceChunkRecord = {
			...ref,
			excerptHash: hashText(normalizeEvidenceText(excerpt)),
			firstSeenAt: timestamp,
			lastSeenAt: timestamp,
		};
		const existingIndex = this.evidenceIndex.get(ref.stableEvidenceId);
		if (existingIndex !== undefined) {
			const existing = this.data.evidenceChunks[existingIndex]!;
			this.data.evidenceChunks[existingIndex] = {
				...record,
				firstSeenAt: existing.firstSeenAt,
				lastSeenAt: timestamp,
			};
		} else {
			this.evidenceIndex.set(ref.stableEvidenceId, this.data.evidenceChunks.length);
			this.data.evidenceChunks.push(record);
		}
		this.dirtyEvidenceIds.add(ref.stableEvidenceId);
	}
}

export function normalizeSessionEvidenceRef(
	input: Omit<SessionEvidenceRef, "stableEvidenceId"> & { readonly stableEvidenceId?: string },
): SessionEvidenceRef {
	const context = normalizeEvidenceContext(input);
	const {
		retrieverMix: _retrieverMix,
		parserType: _parserType,
		documentType: _documentType,
		documentArea: _documentArea,
		evidenceType: _evidenceType,
		lineEnd: _lineEnd,
		pageStart: _pageStart,
		pageEnd: _pageEnd,
		section: _section,
		confidence: _confidence,
		...base
	} = input;
	if (base.stableEvidenceId && isPathOpaqueIdentifier(base.stableEvidenceId)) {
		return { ...base, stableEvidenceId: base.stableEvidenceId, ...context };
	}
	return { ...normalizeEvidenceRef(base), ...context };
}
