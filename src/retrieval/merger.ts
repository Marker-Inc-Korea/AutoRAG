import { MinSyncRequiredError } from "../minsync/errors.ts";
import { changedSourceDiagnostic, mergeChangedSources } from "./changed-source.ts";
import type { RecordCut } from "./record-cut.ts";
import { describeRetrievalError, groupUnsearchedSurfaces, type RetrievalSkip, retrievalSurfaceFor } from "./skip.ts";
import { applyTimeWindow, describeTimeWindow, expandedWindowTopK, windowFromOptions } from "./time-window.ts";
import type {
	RetrievalChangedSource,
	RetrievalDiagnostic,
	RetrievalMethod,
	RetrievalOptions,
	RetrievalResult,
	RetrievalWindowReport,
	RetrievalWithDiagnostics,
} from "./types.ts";

export interface MergeOptions {
	topK: number;
	dedup: boolean;
	recordCut?: RecordCut;
}

const SAME_SOURCE_CORROBORATION_BONUS = 0.15;
const MAX_CORROBORATION_BONUS = 0.3;

interface MethodResult {
	readonly method: string;
	readonly result: RetrievalResult;
}

export class ResultMerger {
	merge(results: Map<string, RetrievalResult[]>, options: MergeOptions): RetrievalResult[] {
		const { topK } = options;
		if (results.size === 0) return [];

		const normalized = new Map<string, RetrievalResult[]>();
		for (const [method, methodResults] of results) {
			if (methodResults.length === 0) {
				normalized.set(method, []);
				continue;
			}
			const scores = methodResults.map((r) => r.score);
			const min = Math.min(...scores);
			const max = Math.max(...scores);
			const range = max - min;
			normalized.set(
				method,
				methodResults.map((r) => ({
					...r,
					score: range > 0 ? (r.score - min) / range : 1.0,
				})),
			);
		}

		const allResults: MethodResult[] = [];
		for (const [method, methodResults] of normalized) {
			allResults.push(...methodResults.map((result) => ({ method, result })));
		}

		const ranked = collateDistinctEvidence(allResults);
		return options.recordCut === undefined
			? ranked.slice(0, topK)
			: options.recordCut.cut(ranked, topK, (result) => result.source);
	}
}

function collateDistinctEvidence(results: readonly MethodResult[]): RetrievalResult[] {
	interface Entry {
		readonly order: number;
		readonly method: string;
		readonly result: RetrievalResult;
		methods: Set<string>;
		duplicateHits: number;
	}

	const byEvidence = new Map<string, Entry>();
	for (const hit of results) {
		const evidenceKey = `${hit.result.source}\0${hit.result.id}`;
		const existing = byEvidence.get(evidenceKey);
		if (existing === undefined) {
			byEvidence.set(evidenceKey, {
				order: byEvidence.size,
				method: hit.method,
				result: hit.result,
				methods: new Set([hit.method]),
				duplicateHits: 1,
			});
			continue;
		}
		existing.methods.add(hit.method);
		existing.duplicateHits += 1;
	}

	const entries = [...byEvidence.values()];

	const chunksPerSource = new Map<string, number>();
	const methodsPerSource = new Map<string, Set<string>>();
	for (const entry of entries) {
		const source = entry.result.source;
		chunksPerSource.set(source, (chunksPerSource.get(source) ?? 0) + 1);
		const methods = methodsPerSource.get(source);
		if (methods === undefined) methodsPerSource.set(source, new Set(entry.methods));
		else for (const method of entry.methods) methods.add(method);
	}

	const ranked = entries
		.map((entry) => {
			const source = entry.result.source;
			const sourceChunks = chunksPerSource.get(source) ?? 1;
			const sourceMethods = methodsPerSource.get(source) ?? entry.methods;
			const corroboration = sourceChunks - 1 + (sourceMethods.size - 1);
			const bonus =
				corroboration > 0
					? Math.min(MAX_CORROBORATION_BONUS, Math.log1p(corroboration) * SAME_SOURCE_CORROBORATION_BONUS)
					: 0;
			const metadata: Record<string, unknown> = {
				...entry.result.metadata,
				retrievalMethods: [...sourceMethods].sort(),
				sourceChunkCount: sourceChunks,
			};
			if (entry.duplicateHits > 1) metadata.duplicateHitCount = entry.duplicateHits;
			return {
				order: entry.order,
				result: { ...entry.result, score: entry.result.score + bonus, metadata },
			};
		})
		.sort((a, b) => b.result.score - a.result.score || a.order - b.order);

	const scores = ranked.map(({ result }) => result.score);
	const min = Math.min(...scores);
	const max = Math.max(...scores);
	const range = max - min;
	return ranked.map(({ result }) => ({
		...result,
		score: range > 0 ? (result.score - min) / range : 1,
	}));
}

export class ParallelRetriever {
	async retrieve(
		methods: RetrievalMethod[],
		query: string,
		options: RetrievalOptions,
	): Promise<Map<string, RetrievalResult[]>> {
		const results = new Map<string, RetrievalResult[]>();
		for (const method of methods) results.set(method.describe().name, []);
		await Promise.all(
			methods.map(async (method) => {
				const name = method.describe().name;
				try {
					results.set(name, await method.retrieve(query, options));
				} catch (error) {
					if (error instanceof MinSyncRequiredError) throw error;
					results.set(name, []);
				}
			}),
		);
		return results;
	}

	async retrieveWithDiagnostics(
		methods: RetrievalMethod[],
		query: string,
		options: RetrievalOptions,
	): Promise<RetrievalWithDiagnostics> {
		const results = new Map<string, RetrievalResult[]>();
		for (const method of methods) results.set(method.describe().name, []);
		const diagnostics: RetrievalDiagnostic[] = [];
		const skips: RetrievalSkip[] = [];
		const window = windowFromOptions(options);
		const fetchDepth = window === undefined ? undefined : expandedWindowTopK(options.topK);
		const report: { examined: number; matched: number; untimed: number; ceilingHit: boolean } = {
			examined: 0,
			matched: 0,
			untimed: 0,
			ceilingHit: false,
		};
		await Promise.all(
			methods.map(async (method) => {
				const descriptor = method.describe();
				const name = descriptor.name;
				const changedSources = new Map<string, RetrievalChangedSource>();
				try {
					const candidates = await method.retrieve(query, {
						...options,
						...(fetchDepth === undefined ? {} : { topK: fetchDepth }),
						onFallback: ({ method: failed, fallback, reason }) => {
							skips.push({ method: failed, surface: retrievalSurfaceFor(descriptor), reason });
							diagnostics.push({
								code: "retrieval-method-failed",
								severity: "warning",
								message: `Retrieval method "${failed}" failed and was answered by its fallback "${fallback}": ${reason}`,
								source: failed,
								reason,
							});
						},
						onSourceMissing: ({ method: skipped, missing }) => {
							const listed = missing.map((entry) => `${entry.sourcePath} (${entry.code})`).join(", ");
							diagnostics.push({
								code: "retrieval-source-missing",
								severity: "warning",
								message: `Retrieval method "${skipped}" skipped ${missing.length} hit(s) whose source file no longer exists; the remaining hits were used. Refresh the index to drop the stale entries: ${listed}`,
								source: skipped,
								reason: listed,
							});
						},
						onSourceChanged: ({ changed }) => mergeChangedSources(changedSources, changed),
					});
					if (changedSources.size > 0)
						diagnostics.push(changedSourceDiagnostic(name, [...changedSources.values()]));
					if (window === undefined || fetchDepth === undefined) {
						results.set(name, candidates);
						return;
					}
					const { kept, untimed } = applyTimeWindow(candidates, window);
					results.set(name, kept);
					report.examined += candidates.length;
					report.matched += kept.length;
					report.untimed += untimed;
					if (candidates.length >= fetchDepth) report.ceilingHit = true;
					if (untimed > 0) {
						const reason = `${untimed} of ${candidates.length} result(s) from "${name}" were excluded from the time window ${describeTimeWindow(window)}: they have neither metadata.publishedAt nor a source mtime, so their time cannot be judged.`;
						skips.push({ method: name, surface: retrievalSurfaceFor(descriptor), reason });
						diagnostics.push({
							code: "time-window-untimed",
							severity: "warning",
							message: reason,
							source: name,
							reason,
						});
					}
				} catch (error) {
					if (error instanceof MinSyncRequiredError) throw error;
					results.set(name, []);
					const reason = describeRetrievalError(error);
					skips.push({ method: name, surface: retrievalSurfaceFor(descriptor), reason });
					diagnostics.push({
						code: "retrieval-method-failed",
						severity: "warning",
						message: `Retrieval method "${name}" failed and was skipped; partial results from other methods were used: ${reason}`,
						source: name,
						reason,
					});
				}
			}),
		);
		const windowReport: RetrievalWindowReport | undefined =
			window === undefined || fetchDepth === undefined ? undefined : { ...window, ...report, fetchDepth };
		if (windowReport?.ceilingHit === true) {
			diagnostics.push({
				code: "time-window-ceiling",
				severity: "info",
				message: `A method returned as many candidates as the over-fetch depth of ${fetchDepth}, so matches inside ${describeTimeWindow(window ?? {})} may rank below it and be unexamined; an empty or thin result is not proof that nothing exists in the range. Narrow the query or the window.`,
			});
		}
		return {
			results,
			diagnostics,
			unsearched: groupUnsearchedSurfaces(skips),
			...(windowReport === undefined ? {} : { window: windowReport }),
		};
	}
}
