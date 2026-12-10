import { performance } from "node:perf_hooks";
import type { RetrievalDiagnostic, RetrievalUnsearchedSurface } from "../../retrieval/types.ts";
import type { CollectProjectCandidatesInput, ExecutionOptions, RelationsRepository } from "../ports.ts";
import type {
	Candidate,
	CandidateBatch,
	Clue,
	ClueKind,
	Excerpt,
	Project,
	RelationDiagnostic,
	Resource,
} from "../types.ts";
import { prepareAnchorSources } from "./anchors.ts";
import { METADATA_VIEW_ID } from "./excerpts.ts";
import { type ChunkHit, chunkHit, excerptsForHits } from "./hits.ts";
import {
	detectSourceKind,
	errorMessage,
	extractResource,
	fileSourceReader,
	HitLocator,
	type ProjectRetrievalDeps,
	type ResourceExtraction,
	registerSource,
} from "./sources.ts";
import { resolveTuning } from "./tuning.ts";

export const DEFAULT_MAX_CANDIDATES = 10;
export const MAX_ADDITIONAL_SEARCHES = 1;
const ADDITIONAL_QUERY_CLUES: readonly ClueKind[] = ["attachment_name", "file_reference", "identifier"];

type QuerySource =
	| { readonly origin: "user-query" }
	| { readonly origin: "project-profile"; readonly fields: readonly string[] }
	| {
			readonly origin: "clue";
			readonly kind: ClueKind;
			readonly value: string;
			readonly excerptId: string;
			readonly quote: string;
	  };

interface PendingCandidate {
	readonly locator: string;
	readonly hits: ChunkHit[];
}

export async function collectProjectCandidates(
	input: CollectProjectCandidatesInput,
	repository: RelationsRepository,
	deps: ProjectRetrievalDeps,
	options: ExecutionOptions = {},
): Promise<CandidateBatch> {
	const started = performance.now();
	const reader = deps.reader ?? fileSourceReader;
	const tuning = resolveTuning(deps.tuning);
	const diagnostics: RelationDiagnostic[] = [];
	const locator = new HitLocator(input.workspacePath, deps, diagnostics);
	const maxCandidates = Math.max(1, Math.floor(input.limits.maxCandidates));
	const requestedAdditional = Math.max(0, Math.floor(input.limits.maxAdditionalSearches));
	const additionalSearches = Math.min(MAX_ADDITIONAL_SEARCHES, requestedAdditional);
	if (requestedAdditional > MAX_ADDITIONAL_SEARCHES) {
		diagnostics.push({
			code: "additional-search-limit-capped",
			severity: "warning",
			message: `requested ${requestedAdditional} additional searches; at most ${MAX_ADDITIONAL_SEARCHES} runs`,
		});
	}

	const snapshot = await repository.readProjectSnapshot(input.project.projectId);
	const resources = new Map(snapshot.resources.map((resource) => [resource.resourceId, resource]));
	const anchorSources = input.project.anchors.map((anchor) => {
		const resource = resources.get(anchor.resourceId);
		if (resource === undefined) {
			throw new Error(`anchor resource ${anchor.resourceId} is missing from project ${input.project.projectId}`);
		}
		return {
			sourceKind: resource.sourceKind,
			locator: resource.locator,
			...(anchor.selection === undefined ? {} : { selection: anchor.selection }),
		};
	});
	const prepared = await prepareAnchorSources(anchorSources, repository, deps, options);
	diagnostics.push(...prepared.diagnostics);
	const anchorIds = new Set(prepared.anchors.map((anchor) => anchor.resourceId));
	const registry = await repository.listResources();

	const pending = new Map<string, PendingCandidate>();
	const order: string[] = [];
	let truncated = false;
	let retrievalCalls = 0;

	const search = async (stage: "initial" | "additional", query: string, sources: QuerySource[]): Promise<void> => {
		options.signal?.throwIfAborted();
		diagnostics.push({
			code: "retrieval-query",
			severity: "info",
			message: JSON.stringify({ stage, query, sources }),
		});
		retrievalCalls++;
		const response = await deps.engine.retrieve(query, {
			topK: Math.min(tuning.maxFetchDepth, maxCandidates * tuning.chunksPerCandidate),
			...(options.signal === undefined ? {} : { signal: options.signal }),
		});
		diagnostics.push(...engineDiagnostics(response.diagnostics, response.unsearched));
		for (const [index, result] of response.results.entries()) {
			const located = locator.locate(result);
			if (located.kind !== "file") continue;
			const registered = await locator.match(located.locator, registry);
			if (registered === "ambiguous") continue;
			if (registered !== undefined && anchorIds.has(registered.resourceId)) continue;
			const key = registered?.locator ?? located.locator;
			let entry = pending.get(key);
			if (entry === undefined) {
				if (order.length >= maxCandidates) {
					truncated = true;
					continue;
				}
				entry = { locator: key, hits: [] };
				pending.set(key, entry);
				order.push(key);
			}
			if (!entry.hits.some((hit) => hit.chunkId === result.id)) entry.hits.push(chunkHit(result, index + 1));
		}
	};

	const initial = initialQuery(input.project, input.query);
	await search("initial", initial.query, initial.sources);

	const loaded = new Map<string, { resource: Resource; extraction: ResourceExtraction }>();
	const failed = new Set<string>();
	const loadPending = async (): Promise<void> => {
		for (const key of order) {
			if (loaded.has(key) || failed.has(key)) continue;
			const locator = pending.get(key)!.locator;
			let bytes: Uint8Array;
			try {
				bytes = await reader.read(locator);
			} catch (error) {
				failed.add(key);
				diagnostics.push({ code: "candidate-read-failed", severity: "error", message: errorMessage(error) });
				continue;
			}
			const resource = await registerSource(repository, locator, bytes, detectSourceKind(locator, bytes));
			const extraction = await extractResource(resource, bytes, deps.parsers);
			diagnostics.push(...extraction.diagnostics);
			loaded.set(key, { resource, extraction });
		}
	};
	await loadPending();

	if (additionalSearches > 0) {
		const observed = [...prepared.clues, ...[...loaded.values()].flatMap((item) => item.extraction.clues)];
		const additional = additionalQuery(observed, initial.query, tuning.maxAdditionalQueryTerms);
		if (additional === undefined) {
			diagnostics.push({
				code: "additional-search-skipped",
				severity: "info",
				message: "no attachment, file, or identifier clue was observed beyond the initial query",
			});
		} else {
			await search("additional", additional.query, additional.sources);
			await loadPending();
		}
	}

	const candidates: Candidate[] = [];
	for (const key of order) {
		const item = loaded.get(key);
		if (item === undefined) continue;
		candidates.push(candidateFor(item.resource, item.extraction, pending.get(key)!.hits, tuning.hitProbeChars));
	}

	return {
		anchors: prepared.anchors,
		anchorExcerpts: prepared.excerpts,
		anchorClues: prepared.clues,
		candidates,
		diagnostics,
		retrievalCalls,
		durationMs: performance.now() - started,
		truncated,
	};
}

function candidateFor(
	resource: Resource,
	extraction: ResourceExtraction,
	hits: readonly ChunkHit[],
	probeChars: number,
): Candidate {
	const matched = new Set(excerptsForHits(hits, extraction.excerpts, probeChars).map((excerpt) => excerpt.excerptId));
	const withClues = new Set(extraction.clues.map((item) => item.excerptId));
	const excerpts: Excerpt[] = extraction.excerpts.filter(
		(excerpt) =>
			excerpt.location.viewId === METADATA_VIEW_ID ||
			matched.has(excerpt.excerptId) ||
			withClues.has(excerpt.excerptId),
	);
	const kept = new Set(excerpts.map((excerpt) => excerpt.excerptId));
	const clues: Clue[] = extraction.clues.filter((item) => kept.has(item.excerptId));
	return { resource, excerpts, clues };
}

function initialQuery(project: Project, query: string | undefined): { query: string; sources: QuerySource[] } {
	const trimmed = query?.trim();
	if (trimmed !== undefined && trimmed.length > 0) return { query: trimmed, sources: [{ origin: "user-query" }] };
	const fields: string[] = ["label"];
	const terms: string[] = [project.label];
	const add = (field: string, value: string | undefined): void => {
		if (value === undefined || value.trim().length === 0) return;
		fields.push(field);
		terms.push(value.trim());
	};
	add("customer", project.profile.customer);
	add("task", project.profile.task);
	add("period", project.profile.period);
	for (const identifier of project.profile.identifiers ?? []) add("identifiers", identifier);
	return { query: terms.join(" "), sources: [{ origin: "project-profile", fields: [...new Set(fields)] }] };
}

function additionalQuery(
	clues: readonly Clue[],
	initial: string,
	maxTerms: number,
): { query: string; sources: QuerySource[] } | undefined {
	const terms: string[] = [];
	const sources: QuerySource[] = [];
	for (const item of clues) {
		if (terms.length >= maxTerms) break;
		if (!ADDITIONAL_QUERY_CLUES.includes(item.kind)) continue;
		if (initial.includes(item.value) || terms.includes(item.value)) continue;
		terms.push(item.value);
		sources.push({
			origin: "clue",
			kind: item.kind,
			value: item.value,
			excerptId: item.excerptId,
			quote: item.quote,
		});
	}
	return terms.length === 0 ? undefined : { query: terms.join(" "), sources };
}

export function engineDiagnostics(
	diagnostics: readonly RetrievalDiagnostic[],
	unsearched: readonly RetrievalUnsearchedSurface[],
): RelationDiagnostic[] {
	return [
		...diagnostics.map((diagnostic) => ({
			code: diagnostic.code,
			severity: diagnostic.severity,
			message: diagnostic.message,
		})),
		...unsearched.map((surface) => ({
			code: "retrieval-unsearched",
			severity: "warning" as const,
			message: `${surface.surface} (${surface.methods.join(", ")}): ${surface.reason}`,
		})),
	];
}
