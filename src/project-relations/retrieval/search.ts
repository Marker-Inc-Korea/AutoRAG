import { performance } from "node:perf_hooks";
import type { ExecutionOptions, RelationsRepository, SearchProjectInput } from "../ports.ts";
import type {
	AnchorReference,
	Excerpt,
	OperationResult,
	ProjectSearchData,
	ProjectSearchItem,
	RelationDiagnostic,
	ResourceObservation,
	ScopeEntry,
	SourceLocation,
} from "../types.ts";
import { createContentVersion, createContextVersion } from "../versions.ts";
import { engineDiagnostics } from "./candidates.ts";
import { type ChunkHit, chunkHit, excerptsForHits } from "./hits.ts";
import { parseKakaoExport, renderKakaoView, segmentKakaoMessages } from "./kakao-view.ts";
import {
	errorMessage,
	extractResource,
	fileSourceReader,
	isMissingFileError,
	localFileSourceOf,
	matchKey,
	type ProjectRetrievalDeps,
	viewIdsFor,
} from "./sources.ts";

export const DEFAULT_PROJECT_SEARCH_TOP_K = 10;
export const PROJECT_SEARCH_FETCH_DEPTH = 100;

export async function searchProject(
	input: SearchProjectInput,
	repository: RelationsRepository,
	deps: ProjectRetrievalDeps,
	options: ExecutionOptions = {},
): Promise<OperationResult<ProjectSearchData>> {
	const started = performance.now();
	const reader = deps.reader ?? fileSourceReader;
	const fileSourceOf = deps.fileSourceOf ?? localFileSourceOf;
	const diagnostics: RelationDiagnostic[] = [];
	const snapshot = await repository.readProjectSnapshot(input.projectId);

	const bytesById = new Map<string, Uint8Array>();
	const observations: ResourceObservation[] = [];
	for (const resource of snapshot.resources) {
		options.signal?.throwIfAborted();
		try {
			const bytes = await reader.read(resource.locator);
			bytesById.set(resource.resourceId, bytes);
			observations.push({
				resourceId: resource.resourceId,
				status: "present",
				contentVersion: createContentVersion(bytes),
				viewIds: viewIdsFor(resource.sourceKind),
			});
		} catch (error) {
			observations.push({
				resourceId: resource.resourceId,
				status: isMissingFileError(error) ? "missing" : "unreadable",
				message: errorMessage(error),
			});
		}
	}

	const observed = new Map(observations.map((observation) => [observation.resourceId, observation]));
	const currentAnchors: AnchorReference[] = snapshot.project.anchors.map((anchor) => {
		const observation = observed.get(anchor.resourceId);
		return observation?.status === "present" ? { ...anchor, contentVersion: observation.contentVersion } : anchor;
	});
	const contextVersion = createContextVersion({
		label: snapshot.project.label,
		profile: snapshot.project.profile,
		anchors: currentAnchors,
	});
	const scope = await repository.resolveProjectScope({ projectId: input.projectId, contextVersion, observations });
	diagnostics.push(...scope.diagnostics);

	const included = scope.entries.filter((entry) => entry.included);
	const staleResourceIds = scope.entries
		.filter((entry) => entry.freshness !== "current")
		.map((entry) => entry.resource.resourceId);
	const excludedResourceIds = scope.entries
		.filter((entry) => !entry.included)
		.map((entry) => entry.resource.resourceId);
	const query = input.query?.trim();

	if (query === undefined || query.length === 0) {
		return {
			data: {
				projectId: input.projectId,
				items: included.map((entry) => previewItem(entry)),
				staleResourceIds,
				excludedResourceIds,
				scopeComplete: true,
			},
			diagnostics,
			stats: { durationMs: performance.now() - started, retrievalCalls: 0, modelCalls: 0 },
		};
	}

	const byKey = new Map<string, ScopeEntry>();
	for (const entry of included) byKey.set(await matchKey(entry.resource.locator), entry);

	const response = await deps.engine.retrieve(query, {
		topK: PROJECT_SEARCH_FETCH_DEPTH,
		...(options.signal === undefined ? {} : { signal: options.signal }),
	});
	diagnostics.push(...engineDiagnostics(response.diagnostics, response.unsearched));
	const hitsById = new Map<string, ChunkHit[]>();
	const order: string[] = [];
	let outOfScope = 0;
	for (const [index, result] of response.results.entries()) {
		const source = fileSourceOf(result);
		const entry = source === undefined ? undefined : byKey.get(await matchKey(source));
		if (entry === undefined) {
			outOfScope++;
			continue;
		}
		const id = entry.resource.resourceId;
		if (!hitsById.has(id)) {
			hitsById.set(id, []);
			order.push(id);
		}
		hitsById.get(id)!.push(chunkHit(result, index + 1));
	}

	const topK = Math.max(1, input.topK ?? DEFAULT_PROJECT_SEARCH_TOP_K);
	const entriesById = new Map(included.map((entry) => [entry.resource.resourceId, entry]));
	const items: ProjectSearchItem[] = [];
	for (const id of order) {
		if (items.length >= topK) break;
		const entry = entriesById.get(id)!;
		const bytes = bytesById.get(id);
		if (bytes === undefined) continue;
		const hits = hitsById.get(id)!;
		const extraction = await extractResource(entry.resource, bytes, deps.parsers);
		const matched = excerptsForHits(hits, extraction.excerpts);
		if (matched.length === 0) {
			diagnostics.push({
				code: "search-hit-unlocated",
				severity: "warning",
				message: `${hits.length} retrieval chunk(s) for ${entry.resource.locator} did not match the readable view`,
				resourceId: id,
			});
		}
		const scoped = scopeExcerpts(entry, bytes, matched);
		if (scoped.limitation !== undefined) {
			diagnostics.push({
				code: "project-scope-resource-only",
				severity: "warning",
				message: scoped.limitation,
				resourceId: id,
			});
		}
		if (scoped.excerpts.length === 0 && scoped.scopeApplied === "excerpt") continue;
		items.push({
			resource: entry.resource,
			...(entry.decision === undefined ? {} : { relation: entry.decision.relation }),
			override: entry.override,
			freshness: entry.freshness,
			scopeApplied: scoped.scopeApplied,
			excerpts: scoped.excerpts,
			evidence: entry.permittedEvidence,
			score: hits[0]!.score,
		});
	}
	diagnostics.push({
		code: "project-search-post-filtered",
		severity: "warning",
		message: `searched the global top ${PROJECT_SEARCH_FETCH_DEPTH} chunks and kept saved-scope matches; ${outOfScope} of ${response.results.length} chunks fell outside the scope, so scoped material ranked lower was not searched`,
	});

	return {
		data: {
			projectId: input.projectId,
			query,
			items,
			staleResourceIds,
			excludedResourceIds,
			scopeComplete: false,
		},
		diagnostics,
		stats: { durationMs: performance.now() - started, retrievalCalls: 1, modelCalls: 0 },
	};
}

function previewItem(entry: ScopeEntry): ProjectSearchItem {
	return {
		resource: entry.resource,
		...(entry.decision === undefined ? {} : { relation: entry.decision.relation }),
		override: entry.override,
		freshness: entry.freshness,
		scopeApplied: "resource",
		excerpts: [],
		evidence: entry.permittedEvidence,
	};
}

interface ScopedExcerpts {
	readonly scopeApplied: "excerpt" | "resource";
	readonly excerpts: readonly Excerpt[];
	readonly limitation?: string;
}

function scopeExcerpts(entry: ScopeEntry, bytes: Uint8Array, matched: readonly Excerpt[]): ScopedExcerpts {
	if (entry.resource.sourceKind !== "kakao_txt") return { scopeApplied: "resource", excerpts: matched };
	const ranges = evidenceSegments(
		bytes,
		entry.permittedEvidence.map((item) => item.location),
	);
	if (ranges.length === 0) {
		return {
			scopeApplied: "resource",
			excerpts: matched,
			limitation: `${entry.resource.locator} has no current permitted evidence, so messages from other projects in this chat were not excluded`,
		};
	}
	return {
		scopeApplied: "excerpt",
		excerpts: matched.filter((excerpt) =>
			ranges.some(
				(range) =>
					excerpt.location.viewId === range.viewId &&
					excerpt.location.startLine <= range.endLine &&
					range.startLine <= excerpt.location.endLine,
			),
		),
	};
}

function evidenceSegments(bytes: Uint8Array, evidence: readonly SourceLocation[]): SourceLocation[] {
	const segments = segmentKakaoMessages(parseKakaoExport(renderKakaoView(bytes)).messages);
	return evidence.flatMap((location) =>
		segments
			.filter((segment) => segment.startLine <= location.endLine && location.startLine <= segment.endLine)
			.map((segment) => ({ viewId: location.viewId, startLine: segment.startLine, endLine: segment.endLine })),
	);
}
