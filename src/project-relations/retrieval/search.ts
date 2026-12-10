import { performance } from "node:perf_hooks";
import type { ExecutionOptions, RelationsRepository, SearchProjectInput } from "../ports.ts";
import type {
	Excerpt,
	OperationResult,
	ProjectSearchData,
	ProjectSearchItem,
	RelationDiagnostic,
	Resource,
	ResourceObservation,
	ScopeEntry,
} from "../types.ts";
import { observeProjectContext } from "../versions.ts";
import { engineDiagnostics } from "./candidates.ts";
import { overlapsSelection } from "./excerpts.ts";
import { type ChunkHit, chunkHit, excerptsForHits } from "./hits.ts";
import { extractResource, HitLocator, observeSource, type ProjectRetrievalDeps } from "./sources.ts";
import { resolveTuning } from "./tuning.ts";

export const DEFAULT_PROJECT_SEARCH_TOP_K = 10;

export async function searchProject(
	input: SearchProjectInput,
	repository: RelationsRepository,
	deps: ProjectRetrievalDeps,
	options: ExecutionOptions = {},
): Promise<OperationResult<ProjectSearchData>> {
	const started = performance.now();
	const tuning = resolveTuning(deps.tuning);
	const diagnostics: RelationDiagnostic[] = [];
	const snapshot = await repository.readProjectSnapshot(input.projectId);

	const bytesById = new Map<string, Uint8Array>();
	const currentById = new Map<string, Resource>();
	const observations: ResourceObservation[] = [];
	for (const resource of snapshot.resources) {
		const observed = await observeSource(resource, deps, options);
		const observation = observed.observation;
		observations.push(observation);
		if (observed.bytes !== undefined) bytesById.set(resource.resourceId, observed.bytes);
		if (observation.status !== "present") continue;
		currentById.set(resource.resourceId, { ...resource, contentVersion: observation.contentVersion });
		if (observation.contentVersion !== resource.contentVersion) {
			diagnostics.push({
				code: "resource-content-changed",
				severity: "warning",
				message: `${resource.locator} changed since registration (registered ${resource.contentVersion}, observed ${observation.contentVersion}); returned text uses the observed version`,
				resourceId: resource.resourceId,
			});
		}
	}
	const current = (entry: ScopeEntry): Resource => currentById.get(entry.resource.resourceId) ?? entry.resource;

	const context = observeProjectContext(snapshot.project, observations);
	diagnostics.push(...context.diagnostics);
	const scope = await repository.resolveProjectScope({
		projectId: input.projectId,
		contextVersion: context.contextVersion,
		contextVerified: context.contextVerified,
		observations,
	});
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
				items: included.map((entry) => previewItem(entry, current(entry))),
				staleResourceIds,
				excludedResourceIds,
				scopeComplete: true,
			},
			diagnostics,
			stats: { durationMs: performance.now() - started, retrievalCalls: 0, modelCalls: 0 },
		};
	}

	const locator = new HitLocator(input.workspacePath, deps, diagnostics);
	const scoped = scope.entries.map((entry) => entry.resource);
	const includedIds = new Set(included.map((entry) => entry.resource.resourceId));

	const response = await deps.engine.retrieve(query, {
		topK: tuning.maxFetchDepth,
		...(options.signal === undefined ? {} : { signal: options.signal }),
	});
	diagnostics.push(...engineDiagnostics(response.diagnostics, response.unsearched));
	const hitsById = new Map<string, ChunkHit[]>();
	const order: string[] = [];
	let outOfScope = 0;
	for (const [index, result] of response.results.entries()) {
		const located = locator.locate(result);
		const matched = located.kind === "file" ? await locator.match(located.locator, scoped) : undefined;
		if (matched === undefined || matched === "ambiguous" || !includedIds.has(matched.resourceId)) {
			outOfScope++;
			continue;
		}
		const id = matched.resourceId;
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
		const resource = current(entry);
		const extraction = await extractResource(resource, bytes, deps.parsers);
		const matched = excerptsForHits(hits, extraction.excerpts, tuning.hitProbeChars);
		if (matched.length === 0) {
			diagnostics.push({
				code: "search-hit-unlocated",
				severity: "warning",
				message: `${hits.length} retrieval chunk(s) for ${entry.resource.locator} did not match the readable view`,
				resourceId: id,
			});
		}
		const scoped = scopeExcerpts(entry, matched);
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
			resource,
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
		message: `searched the global top ${tuning.maxFetchDepth} chunks and kept saved-scope matches; ${outOfScope} of ${response.results.length} chunks fell outside the scope, so scoped material ranked lower was not searched`,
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

function previewItem(entry: ScopeEntry, resource: Resource): ProjectSearchItem {
	return {
		resource,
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

function scopeExcerpts(entry: ScopeEntry, matched: readonly Excerpt[]): ScopedExcerpts {
	if (entry.resource.sourceKind !== "kakao_txt") return { scopeApplied: "resource", excerpts: matched };
	const ranges = entry.permittedEvidence.map((item) => item.location);
	if (ranges.length === 0) {
		return {
			scopeApplied: "resource",
			excerpts: matched,
			limitation: `${entry.resource.locator} has no current permitted evidence, so messages from other projects in this chat were not excluded`,
		};
	}
	return {
		scopeApplied: "excerpt",
		excerpts: matched.filter((excerpt) => ranges.some((range) => overlapsSelection(excerpt.location, range))),
	};
}
