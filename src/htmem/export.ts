import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { ltrLabel } from "../memory/ltr-export.ts";
import { RankingLogStore, rankingLogPath } from "../memory/ranking-log.ts";
import { MINSYNC_SUBDIR } from "../minsync/paths.ts";
import type { HtMemExportManifest, HtMemExportResult, HtMemPositiveEvidence, HtMemTrainingExample } from "./types.ts";

export const HTMEM_EXPORT_SCHEMA_VERSION = 1;

export interface ExportHtMemTrainingDataOptions {
	readonly memoryPath: string;
	readonly workspacePath: string;
	readonly outputDir: string;
	readonly validFraction?: number;
	readonly minLabel?: number;
	readonly pureDocMix?: boolean;
}

function normalizeQueryKey(query: string): string {
	return query.trim().toLowerCase().replace(/\s+/g, " ");
}

interface MemoryJudgedRow {
	readonly question?: string;
	readonly source?: string;
	readonly excerpt?: string;
	readonly createdAt?: number;
}

interface MemoryCuratedRow {
	readonly query?: string;
	readonly evidenceIds?: readonly string[];
	readonly createdAt?: number;
}

interface MemoryEvidenceChunkRow {
	readonly stableEvidenceId?: string;
	readonly source?: string;
	readonly excerpt?: string;
}

interface MemorySnapshot {
	readonly judgedEvidence?: readonly MemoryJudgedRow[];
	readonly curatedResults?: readonly MemoryCuratedRow[];
	readonly evidenceChunks?: readonly MemoryEvidenceChunkRow[];
}

function collectMemoryExamples(memoryPath: string): Map<
	string,
	{
		query: string;
		sources: Set<string>;
		evidence: HtMemPositiveEvidence[];
		startedAt: number;
	}
> {
	const byQuery = new Map<
		string,
		{
			query: string;
			sources: Set<string>;
			evidence: HtMemPositiveEvidence[];
			startedAt: number;
		}
	>();
	if (!existsSync(memoryPath)) return byQuery;

	let snap: MemorySnapshot;
	try {
		snap = JSON.parse(readFileSync(memoryPath, "utf8")) as MemorySnapshot;
	} catch {
		return byQuery;
	}

	const addRow = (question: string, source: string, excerpt: string, createdAt: number) => {
		const q = question.trim();
		const src = source.trim();
		if (q.length === 0 || src.length === 0) return;
		const key = normalizeQueryKey(q);
		let entry = byQuery.get(key);
		if (entry === undefined) {
			entry = { query: q, sources: new Set<string>(), evidence: [], startedAt: createdAt };
			byQuery.set(key, entry);
		}
		entry.sources.add(src);
		entry.evidence.push({
			source: src,
			...(excerpt.trim().length > 0 ? { excerpt: excerpt.trim() } : {}),
		});
		if (createdAt > 0 && (entry.startedAt === 0 || createdAt < entry.startedAt)) {
			entry.startedAt = createdAt;
		}
	};

	for (const row of snap.judgedEvidence ?? []) {
		addRow(row.question ?? "", row.source ?? "", row.excerpt ?? "", Number(row.createdAt ?? 0));
	}

	const chunkMap = new Map<string, MemoryEvidenceChunkRow>();
	for (const chunk of snap.evidenceChunks ?? []) {
		if (typeof chunk.stableEvidenceId === "string" && chunk.stableEvidenceId.length > 0) {
			chunkMap.set(chunk.stableEvidenceId, chunk);
		}
	}
	for (const curated of snap.curatedResults ?? []) {
		for (const eid of curated.evidenceIds ?? []) {
			const chunk = chunkMap.get(eid);
			if (chunk === undefined) continue;
			addRow(curated.query ?? "", chunk.source ?? "", chunk.excerpt ?? "", Number(curated.createdAt ?? 0));
		}
	}

	return byQuery;
}

export function exportHtMemTrainingData(options: ExportHtMemTrainingDataOptions): HtMemExportResult {
	const validFraction = options.validFraction ?? 0.2;
	if (!Number.isFinite(validFraction) || validFraction < 0 || validFraction >= 1) {
		throw new Error(`validFraction must be in [0, 1); got ${validFraction}`);
	}
	const minLabel = options.minLabel ?? 2;
	if (!Number.isInteger(minLabel) || minLabel < 1 || minLabel > 3) {
		throw new Error(`minLabel must be an integer in [1, 3]; got ${minLabel}`);
	}

	const dbPath = rankingLogPath(options.memoryPath);
	const hasRankingDb = existsSync(dbPath);
	const memoryByQuery = collectMemoryExamples(options.memoryPath);
	if (!hasRankingDb && memoryByQuery.size === 0) {
		throw new Error(`Ranking log not found at ${dbPath}; run searches first before exporting HT-MEM training data.`);
	}

	let totalRuns = 0;
	const examples: HtMemTrainingExample[] = [];
	const seenFromRanking = new Set<string>();
	let skippedNoPositives = 0;

	if (hasRankingDb) {
		const store = new RankingLogStore(dbPath);
		const listing = store.list();
		store.close();
		totalRuns = listing.runs.length;

		for (const run of listing.runs) {
			const query = run.question.trim();
			if (query.length === 0) {
				skippedNoPositives += 1;
				continue;
			}
			const positiveSources = new Set<string>();
			const positiveChunkIds = new Set<string>();
			const positiveEvidence: HtMemPositiveEvidence[] = [];
			let maxLabel = 0;

			for (const candidate of run.candidates) {
				const label = ltrLabel(candidate.labels);
				if (label < minLabel) continue;
				if (label > maxLabel) maxLabel = label;
				positiveSources.add(candidate.source);
				positiveChunkIds.add(candidate.chunkId);
				positiveEvidence.push({ chunk_id: candidate.chunkId, source: candidate.source });
			}

			const qKey = normalizeQueryKey(query);
			const memEntry = memoryByQuery.get(qKey);
			if (memEntry !== undefined) {
				for (const src of memEntry.sources) positiveSources.add(src);
				for (const ev of memEntry.evidence) positiveEvidence.push(ev);
				if (maxLabel < 3) maxLabel = 3;
			}

			if (positiveSources.size === 0) {
				skippedNoPositives += 1;
				continue;
			}

			seenFromRanking.add(qKey);
			const chunkIdsSorted = [...positiveChunkIds].sort();
			examples.push({
				qid: `run_${run.runId}`,
				runId: run.runId,
				query,
				positiveSources: [...positiveSources].sort(),
				positiveChunkIds: chunkIdsSorted,
				positives: chunkIdsSorted,
				positive_evidence: positiveEvidence,
				maxLabel,
				startedAt: run.startedAt,
			});
		}
	}

	let memIndex = 0;
	for (const [qKey, memEntry] of memoryByQuery.entries()) {
		if (seenFromRanking.has(qKey)) continue;
		memIndex += 1;
		examples.push({
			qid: `mem_${String(memIndex).padStart(4, "0")}`,
			runId: `mem_${String(memIndex).padStart(4, "0")}`,
			query: memEntry.query,
			positiveSources: [...memEntry.sources].sort(),
			positiveChunkIds: [],
			positives: [],
			positive_evidence: memEntry.evidence,
			maxLabel: 3,
			startedAt: memEntry.startedAt,
		});
	}

	examples.sort((a, b) => a.startedAt - b.startedAt || a.runId.localeCompare(b.runId));

	const validCountTarget =
		validFraction === 0 || examples.length < 2 ? 0 : Math.max(1, Math.round(examples.length * validFraction));
	const splitIndex = examples.length - validCountTarget;
	const validExamples = examples.slice(splitIndex);
	const validQueryKeys = new Set(validExamples.map((example) => normalizeQueryKey(example.query)));

	const trainExamples: HtMemTrainingExample[] = [];
	let skippedLeakage = 0;
	for (const example of examples.slice(0, splitIndex)) {
		if (validQueryKeys.has(normalizeQueryKey(example.query))) {
			skippedLeakage += 1;
			continue;
		}
		trainExamples.push(example);
	}

	mkdirSync(options.outputDir, { recursive: true });
	const trainPath = join(options.outputDir, "train.jsonl");
	const validPath = join(options.outputDir, "valid.jsonl");
	const manifestPath = join(options.outputDir, "manifest.json");

	writeFileSync(
		trainPath,
		trainExamples.map((row) => JSON.stringify(row)).join("\n") + (trainExamples.length > 0 ? "\n" : ""),
		"utf8",
	);
	writeFileSync(
		validPath,
		validExamples.map((row) => JSON.stringify(row)).join("\n") + (validExamples.length > 0 ? "\n" : ""),
		"utf8",
	);

	const manifest: HtMemExportManifest = {
		schemaVersion: HTMEM_EXPORT_SCHEMA_VERSION,
		minLabel,
		validFraction,
		pureDocMix: options.pureDocMix ?? true,
		totalRuns,
		eligibleRuns: examples.length,
		skippedNoPositives,
		skippedLeakage,
		trainCount: trainExamples.length,
		validCount: validExamples.length,
		workspacePath: options.workspacePath,
		minSyncDir: join(options.workspacePath, MINSYNC_SUBDIR),
	};
	writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`, "utf8");

	return {
		outputDir: options.outputDir,
		trainPath,
		validPath,
		manifestPath,
		manifest,
	};
}
