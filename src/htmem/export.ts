import { existsSync, mkdirSync, writeFileSync } from "node:fs";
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
	if (!existsSync(dbPath)) {
		throw new Error(`Ranking log not found at ${dbPath}; run searches first before exporting HT-MEM training data.`);
	}

	const store = new RankingLogStore(dbPath);
	const listing = store.list();
	store.close();
	const totalRuns = listing.runs.length;
	const examples: HtMemTrainingExample[] = [];
	let skippedNoPositives = 0;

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

		if (positiveSources.size === 0) {
			skippedNoPositives += 1;
			continue;
		}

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
