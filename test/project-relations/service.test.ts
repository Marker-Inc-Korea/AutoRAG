import { describe, expect, it, vi } from "vitest";
import type {
	ExecutionOptions,
	RelationsRepository,
	RelationsServiceDependencies,
	SaveAutoDecisionsInput,
} from "../../src/project-relations/ports.ts";
import { createRelationsServices } from "../../src/project-relations/service.ts";
import type {
	CandidateBatch,
	JudgeBatch,
	OperationResult,
	ProjectSearchData,
	ProjectSnapshot,
	Resource,
} from "../../src/project-relations/types.ts";
import { createContextVersion } from "../../src/project-relations/versions.ts";
import {
	addProjectInput,
	anchorExcerpt,
	anchorResource,
	autoDecisions,
	candidates,
	excludedOverride,
	modelDecisions,
	project,
} from "./contract-examples.ts";

const now = "2026-12-10T06:00:00.000Z";
const workspace = { workspacePath: addProjectInput.workspacePath };
const buildInput = { ...workspace, projectId: project.projectId };
const retrievalDiagnostic = { code: "retrieval-fixture", severity: "info", message: "synthetic" } as const;
const modelDiagnostic = { code: "model-fixture", severity: "info", message: "synthetic" } as const;

function fixture() {
	const state: {
		snapshot: ProjectSnapshot;
		batch: CandidateBatch;
		judged: JudgeBatch;
		resources: readonly Resource[];
	} = {
		resources: structuredClone([anchorResource, ...candidates.map((candidate) => candidate.resource)]),
		snapshot: structuredClone({
			project,
			resources: [anchorResource, ...candidates.map((candidate) => candidate.resource)],
			autoDecisions: [],
			overrides: [excludedOverride],
		}),
		batch: structuredClone({
			anchors: project.anchors,
			anchorExcerpts: [anchorExcerpt],
			anchorClues: [],
			candidates,
			diagnostics: [retrievalDiagnostic],
			retrievalCalls: 2,
			durationMs: 4,
			truncated: false,
		}),
		judged: structuredClone({
			decisions: modelDecisions,
			model: { provider: "fixture", modelId: "fixture-judge" },
			diagnostics: [modelDiagnostic],
			modelCalls: 3,
			durationMs: 7,
			usage: { inputTokens: 20, outputTokens: 8 },
		}),
	};
	const repository = {
		registerResource: vi.fn<RelationsRepository["registerResource"]>(),
		listResources: vi.fn<RelationsRepository["listResources"]>(async () => state.resources),
		saveProject: vi.fn<RelationsRepository["saveProject"]>(async (value) => {
			state.snapshot = { ...state.snapshot, project: structuredClone(value) };
		}),
		listProjects: vi.fn<RelationsRepository["listProjects"]>(async () => [state.snapshot.project]),
		readProjectSnapshot: vi.fn<RelationsRepository["readProjectSnapshot"]>(async () =>
			structuredClone(state.snapshot),
		),
		saveAutoDecisions: vi.fn<RelationsRepository["saveAutoDecisions"]>(async (value) => ({
			savedCount: value.decisions.length,
		})),
		setOverride: vi.fn<RelationsRepository["setOverride"]>(async (value) => ({ ...value, updatedAt: now })),
		resolveProjectScope: vi.fn<RelationsRepository["resolveProjectScope"]>(),
	} satisfies RelationsRepository;
	const searchResult: OperationResult<ProjectSearchData> = {
		data: {
			projectId: project.projectId,
			items: [],
			staleResourceIds: [],
			excludedResourceIds: [],
			scopeComplete: true,
		},
		diagnostics: [retrievalDiagnostic],
		stats: { durationMs: 5, retrievalCalls: 2, modelCalls: 0 },
	};
	const dependencies = {
		repositoryFactory: vi.fn<RelationsServiceDependencies["repositoryFactory"]>(() => repository),
		retrieval: {
			prepareAnchors: vi.fn<RelationsServiceDependencies["retrieval"]["prepareAnchors"]>(async () => ({
				anchors: state.batch.anchors,
				excerpts: state.batch.anchorExcerpts,
				clues: [],
				diagnostics: [retrievalDiagnostic],
			})),
			collectProjectCandidates: vi.fn<RelationsServiceDependencies["retrieval"]["collectProjectCandidates"]>(
				async () => state.batch,
			),
			searchProject: vi.fn<RelationsServiceDependencies["retrieval"]["searchProject"]>(async () => searchResult),
			observeResources: vi.fn<RelationsServiceDependencies["retrieval"]["observeResources"]>(async ({ resources }) =>
				resources.map((resource) => ({
					resourceId: resource.resourceId,
					status: "present" as const,
					contentVersion: resource.contentVersion,
					viewIds: [
						...new Set(
							[
								...state.batch.anchorExcerpts,
								...state.batch.candidates.flatMap((candidate) => candidate.excerpts),
							]
								.filter((excerpt) => excerpt.resourceId === resource.resourceId)
								.map((excerpt) => excerpt.location.viewId),
						),
					],
				})),
			),
		},
		judge: vi.fn<RelationsServiceDependencies["judge"]>(async () => state.judged),
		now: vi.fn(() => now),
		createProjectId: vi.fn(() => "00000000-0000-4000-8000-000000000010"),
	} satisfies RelationsServiceDependencies;
	return { state, repository, dependencies, searchResult, services: createRelationsServices(dependencies) };
}

describe("project relation service ports", () => {
	it("creates services without opening a repository or resolving a model", () => {
		const { dependencies } = fixture();
		expect(dependencies.repositoryFactory).not.toHaveBeenCalled();
		expect(dependencies.judge).not.toHaveBeenCalled();
		expect(dependencies.now).not.toHaveBeenCalled();
	});

	it("prepares input anchors before generating and saving a project", async () => {
		const { services, dependencies, repository } = fixture();
		const options = { signal: new AbortController().signal };
		const result = await services.addProject(addProjectInput, options);
		expect(dependencies.repositoryFactory).toHaveBeenCalledExactlyOnceWith(workspace);
		expect(dependencies.retrieval.prepareAnchors).toHaveBeenCalledExactlyOnceWith(
			{ ...workspace, anchors: addProjectInput.draft.anchors },
			repository,
			options,
		);
		expect(dependencies.retrieval.prepareAnchors.mock.invocationCallOrder[0]).toBeLessThan(
			dependencies.createProjectId.mock.invocationCallOrder[0]!,
		);
		expect(dependencies.createProjectId.mock.invocationCallOrder[0]).toBeLessThan(
			dependencies.now.mock.invocationCallOrder[0]!,
		);
		expect(dependencies.now.mock.invocationCallOrder[0]).toBeLessThan(
			repository.saveProject.mock.invocationCallOrder[0]!,
		);
		expect(repository.saveProject).toHaveBeenCalledExactlyOnceWith(result.data);
		expect(result.data).toMatchObject({
			projectId: dependencies.createProjectId(),
			anchors: project.anchors,
			createdAt: now,
			updatedAt: now,
		});
		expect(result.data.contextVersion).toBe(createContextVersion(result.data));
		expect(result.diagnostics).toEqual([retrievalDiagnostic]);
		expect(result.stats.modelCalls).toBe(0);
		expect(dependencies.judge).not.toHaveBeenCalled();
	});

	it.each(["", "  "])("rejects an empty project label before preparation", async (label) => {
		const { services, dependencies, repository } = fixture();
		await expect(
			services.addProject({ ...addProjectInput, draft: { ...addProjectInput.draft, label } }),
		).rejects.toBeInstanceOf(TypeError);
		expect(dependencies.retrieval.prepareAnchors).not.toHaveBeenCalled();
		expect(dependencies.createProjectId).not.toHaveBeenCalled();
		expect(repository.saveProject).not.toHaveBeenCalled();
	});

	it("rejects a project without input anchors before preparation", async () => {
		const { services, dependencies, repository } = fixture();
		await expect(
			services.addProject({ ...addProjectInput, draft: { ...addProjectInput.draft, anchors: [] } }),
		).rejects.toBeInstanceOf(TypeError);
		expect(dependencies.retrieval.prepareAnchors).not.toHaveBeenCalled();
		expect(repository.saveProject).not.toHaveBeenCalled();
	});

	it("rejects empty prepared anchors before generating project identity or writing", async () => {
		const { services, dependencies, repository, state } = fixture();
		state.batch = { ...state.batch, anchors: [] };
		await expect(services.addProject(addProjectInput)).rejects.toBeInstanceOf(TypeError);
		expect(dependencies.createProjectId).not.toHaveBeenCalled();
		expect(dependencies.now).not.toHaveBeenCalled();
		expect(repository.saveProject).not.toHaveBeenCalled();
	});

	it("lists through storage and searches through retrieval without model calls", async () => {
		const { services, dependencies, repository, searchResult } = fixture();
		const listed = await services.listProjects(workspace);
		expect(listed.data).toEqual([project]);
		expect(repository.listProjects).toHaveBeenCalledExactlyOnceWith();
		const input = { ...buildInput, query: "estimate", topK: 3 };
		const options = { signal: new AbortController().signal };
		expect(await services.searchProject(input, options)).toBe(searchResult);
		expect(dependencies.retrieval.searchProject).toHaveBeenCalledExactlyOnceWith(input, repository, options);
		expect(dependencies.retrieval.collectProjectCandidates).not.toHaveBeenCalled();
		expect(dependencies.judge).not.toHaveBeenCalled();
	});

	it("sets only the requested override without rebuilding or altering automatic decisions", async () => {
		const { services, dependencies, repository, state } = fixture();
		const input = { ...buildInput, resourceId: candidates[0].resource.resourceId, state: "auto" as const };
		const result = await services.setOverride(input);
		expect(repository.setOverride).toHaveBeenCalledExactlyOnceWith({
			projectId: input.projectId,
			resourceId: input.resourceId,
			state: "auto",
		});
		expect(result.data).toMatchObject({ state: "auto", updatedAt: now });
		expect(repository.saveAutoDecisions).not.toHaveBeenCalled();
		expect(repository.saveProject).not.toHaveBeenCalled();
		expect(state.snapshot.overrides).toEqual([excludedOverride]);
		expect(dependencies.retrieval.collectProjectCandidates).not.toHaveBeenCalled();
		expect(dependencies.judge).not.toHaveBeenCalled();
	});

	it.each(["add", "list", "build", "search", "override"])(
		"rejects a relative workspace before opening storage for %s",
		async (operation) => {
			const { services, dependencies } = fixture();
			const relative = { workspacePath: "relative" };
			const calls: Record<string, () => Promise<unknown>> = {
				add: () => services.addProject({ ...addProjectInput, ...relative }),
				list: () => services.listProjects(relative),
				build: () => services.buildRelations({ ...buildInput, ...relative }),
				search: () => services.searchProject({ ...buildInput, ...relative }),
				override: () =>
					services.setOverride({
						...buildInput,
						...relative,
						resourceId: candidates[0].resource.resourceId,
						state: "include",
					}),
			};
			await expect(calls[operation]!()).rejects.toBeInstanceOf(TypeError);
			expect(dependencies.repositoryFactory).not.toHaveBeenCalled();
			expect(dependencies.judge).not.toHaveBeenCalled();
		},
	);
});

describe("project relation builds", () => {
	it("collects with default bounds, validates evidence, and saves automatic decisions without touching overrides", async () => {
		const { services, dependencies, repository, state } = fixture();
		const options = { signal: new AbortController().signal };
		const result = await services.buildRelations(buildInput, options);
		expect(dependencies.retrieval.collectProjectCandidates).toHaveBeenCalledExactlyOnceWith(
			{ ...workspace, project, query: undefined, limits: { maxCandidates: 10, maxAdditionalSearches: 1 } },
			repository,
			options,
		);
		expect(dependencies.judge).toHaveBeenCalledExactlyOnceWith(
			{ project, anchorExcerpts: [anchorExcerpt], anchorClues: [], candidates },
			options,
		);
		expect(result.data).toMatchObject({
			projectId: project.projectId,
			contextVersion: project.contextVersion,
			candidateCount: 4,
			decisionCount: 4,
			storedCount: 4,
			invalidEvidenceCount: 0,
			truncated: false,
		});
		expect(result.data.decisions[0]).toMatchObject({
			projectId: project.projectId,
			contextVersion: project.contextVersion,
			contentVersion: candidates[0].resource.contentVersion,
			judgedAt: now,
			model: state.judged.model,
			validationStatus: "valid",
		});
		expect(result.data.decisions[0]?.evidence[0]).toMatchObject({
			status: "valid",
			resourceId: candidates[0].resource.resourceId,
			contentVersion: candidates[0].resource.contentVersion,
		});
		expect(repository.saveAutoDecisions).toHaveBeenCalledExactlyOnceWith({
			projectId: project.projectId,
			contextVersion: project.contextVersion,
			decisions: result.data.decisions,
		});
		expect(repository.readProjectSnapshot).toHaveBeenCalledTimes(2);
		expect(repository.setOverride).not.toHaveBeenCalled();
		expect(state.snapshot.overrides).toEqual([excludedOverride]);
		expect(result.diagnostics).toEqual([retrievalDiagnostic, modelDiagnostic]);
		expect(result.stats).toMatchObject({
			retrievalCalls: 2,
			modelCalls: 3,
			usage: { inputTokens: 20, outputTokens: 8 },
		});
		expect(result.stats.durationMs).toBeGreaterThanOrEqual(0);
		expect(result.stats.usage).not.toHaveProperty("totalTokens");
	});

	it("checks the global registry when new candidates are not yet associated with the project", async () => {
		const { services, dependencies, repository, state } = fixture();
		state.snapshot = { ...state.snapshot, resources: [anchorResource] };
		const options = { signal: new AbortController().signal };
		const result = await services.buildRelations(buildInput, options);
		expect(result.data.storedCount).toBe(candidates.length);
		expect(repository.listResources).toHaveBeenCalledExactlyOnceWith();
		expect(dependencies.retrieval.observeResources).toHaveBeenCalledExactlyOnceWith(
			{ ...workspace, resources: state.resources },
			options,
		);
		expect(dependencies.judge.mock.invocationCallOrder[0]).toBeLessThan(
			dependencies.retrieval.observeResources.mock.invocationCallOrder[0]!,
		);
		expect(dependencies.retrieval.observeResources.mock.invocationCallOrder[0]).toBeLessThan(
			repository.saveAutoDecisions.mock.invocationCallOrder[0]!,
		);
	});

	it.each(["removed", "added", "replaced"])(
		"rejects %s anchor resources from candidate collection before context writes or judging",
		async (change) => {
			const { services, dependencies, repository, state } = fixture();
			const extra = { ...project.anchors[0]!, resourceId: "unapproved-anchor" };
			state.batch = {
				...state.batch,
				anchors: change === "removed" ? [] : change === "added" ? [...project.anchors, extra] : [extra],
			};
			await expect(services.buildRelations(buildInput)).rejects.toBeInstanceOf(Error);
			expect(repository.saveProject).not.toHaveBeenCalled();
			expect(dependencies.judge).not.toHaveBeenCalled();
			expect(repository.saveAutoDecisions).not.toHaveBeenCalled();
		},
	);

	it("refreshes changed anchor references and context before judging", async () => {
		const { services, dependencies, repository, state } = fixture();
		const newVersion = "changed-anchor-version";
		state.batch = {
			...state.batch,
			anchors: [{ ...project.anchors[0]!, contentVersion: newVersion }],
			anchorExcerpts: [{ ...anchorExcerpt, contentVersion: newVersion }],
		};
		state.resources = state.resources.map((resource) =>
			resource.resourceId === anchorResource.resourceId ? { ...resource, contentVersion: newVersion } : resource,
		);
		const result = await services.buildRelations(buildInput);
		expect(repository.saveProject).toHaveBeenCalledTimes(1);
		const updated = repository.saveProject.mock.calls[0]![0];
		expect(updated.contextVersion).toBe(createContextVersion(updated));
		expect(updated.contextVersion).not.toBe(project.contextVersion);
		expect(updated.updatedAt).toBe(now);
		expect(repository.saveProject.mock.invocationCallOrder[0]).toBeLessThan(
			dependencies.judge.mock.invocationCallOrder[0]!,
		);
		expect(dependencies.judge.mock.calls[0]?.[0].project).toEqual(updated);
		expect(result.data.contextVersion).toBe(updated.contextVersion);
		expect(result.data.decisions.every((decision) => decision.contextVersion === updated.contextVersion)).toBe(true);
	});

	it("returns an empty build without loading or calling the judge", async () => {
		const { services, dependencies, repository, state } = fixture();
		state.batch = { ...state.batch, candidates: [], truncated: true };
		const result = await services.buildRelations(buildInput);
		expect(result.data).toMatchObject({
			candidateCount: 0,
			decisionCount: 0,
			storedCount: 0,
			decisions: [],
			truncated: true,
		});
		expect(result.stats).toMatchObject({ retrievalCalls: 2, modelCalls: 0 });
		expect(result.stats).not.toHaveProperty("usage");
		expect(dependencies.judge).not.toHaveBeenCalled();
		expect(dependencies.now).not.toHaveBeenCalled();
		expect(repository.saveAutoDecisions).not.toHaveBeenCalled();
	});

	it.each([false, true])(
		"revalidates existing decisions for rejudge=%s without claiming cache reuse",
		async (rejudge) => {
			const { services, dependencies, state } = fixture();
			state.snapshot = { ...state.snapshot, autoDecisions };
			const result = await services.buildRelations({ ...buildInput, rejudge });
			expect(dependencies.judge).toHaveBeenCalledTimes(1);
			expect(result.diagnostics.some((diagnostic) => diagnostic.code === "relations-cache-bypassed")).toBe(!rejudge);
		},
	);

	it("counts invalid quotations separately and retains evidence validation diagnostics", async () => {
		const { services, state } = fixture();
		state.judged = {
			...state.judged,
			decisions: state.judged.decisions.map((decision, index) =>
				index === 0 ? { ...decision, evidence: [{ excerptId: "unprovided", quote: "invented" }] } : decision,
			),
		};
		const result = await services.buildRelations(buildInput);
		expect(result.data.invalidEvidenceCount).toBe(1);
		expect(result.data.decisions[0]?.validationStatus).toBe("invalid");
		expect(result.diagnostics.some((diagnostic) => diagnostic.code === "unknown_excerpt")).toBe(true);
		expect(result.diagnostics.some((diagnostic) => diagnostic.code === "relations-candidate-evidence-missing")).toBe(
			true,
		);
	});

	it("uses the actual repository saved count", async () => {
		const { services, repository } = fixture();
		repository.saveAutoDecisions.mockResolvedValue({ savedCount: 2 });
		expect((await services.buildRelations(buildInput)).data.storedCount).toBe(2);
	});

	it("does not synthesize absent model usage", async () => {
		const { services, state } = fixture();
		state.judged = { ...state.judged, usage: undefined };
		expect((await services.buildRelations(buildInput)).stats).not.toHaveProperty("usage");
	});

	it.each([0, -1, 101, 1.5, Number.NaN, Number.POSITIVE_INFINITY])(
		"rejects invalid candidate limit %s before storage or judging",
		async (maxCandidates) => {
			const { services, dependencies } = fixture();
			await expect(services.buildRelations({ ...buildInput, limits: { maxCandidates } })).rejects.toBeInstanceOf(
				RangeError,
			);
			expect(dependencies.repositoryFactory).not.toHaveBeenCalled();
			expect(dependencies.judge).not.toHaveBeenCalled();
		},
	);

	it.each([-1, 2, 0.5, Number.NaN, Number.POSITIVE_INFINITY])(
		"rejects invalid additional search limit %s",
		async (maxAdditionalSearches) => {
			const { services, dependencies } = fixture();
			await expect(
				services.buildRelations({ ...buildInput, limits: { maxAdditionalSearches } }),
			).rejects.toBeInstanceOf(RangeError);
			expect(dependencies.repositoryFactory).not.toHaveBeenCalled();
		},
	);

	it("forwards custom limits and query", async () => {
		const { services, dependencies } = fixture();
		const limits = { maxCandidates: 100, maxAdditionalSearches: 0 };
		await services.buildRelations({ ...buildInput, query: "floor", limits });
		expect(dependencies.retrieval.collectProjectCandidates.mock.calls[0]?.[0]).toMatchObject({
			limits,
			query: "floor",
		});
	});

	it("rejects duplicate candidates before judging or writing", async () => {
		const { services, dependencies, repository, state } = fixture();
		state.batch = { ...state.batch, candidates: [candidates[0], candidates[0]] };
		await expect(services.buildRelations(buildInput)).rejects.toBeInstanceOf(Error);
		expect(dependencies.judge).not.toHaveBeenCalled();
		expect(repository.saveAutoDecisions).not.toHaveBeenCalled();
	});

	it("rejects a retrieval batch exceeding its requested candidate bound", async () => {
		const { services, dependencies, repository } = fixture();
		await expect(services.buildRelations({ ...buildInput, limits: { maxCandidates: 2 } })).rejects.toBeInstanceOf(
			RangeError,
		);
		expect(dependencies.judge).not.toHaveBeenCalled();
		expect(repository.saveAutoDecisions).not.toHaveBeenCalled();
	});

	it("rejects missing project IDs before opening storage", async () => {
		const { services, dependencies } = fixture();
		await expect(services.buildRelations({ ...buildInput, projectId: " " })).rejects.toBeInstanceOf(TypeError);
		expect(dependencies.repositoryFactory).not.toHaveBeenCalled();
	});

	it("rejects a snapshot for a different project before retrieval", async () => {
		const { services, dependencies, state } = fixture();
		state.snapshot = { ...state.snapshot, project: { ...project, projectId: "different" } };
		await expect(services.buildRelations(buildInput)).rejects.toBeInstanceOf(Error);
		expect(dependencies.retrieval.collectProjectCandidates).not.toHaveBeenCalled();
	});
});

describe("project relation stale writes and failures", () => {
	it.each(["candidate-version", "candidate-missing", "anchor-version", "anchor-view", "context", "profile"])(
		"refuses an automatic write after %s changes while judging",
		async (change) => {
			const { services, dependencies, repository, state } = fixture();
			dependencies.judge.mockImplementation(async () => {
				if (change === "candidate-version" || change === "anchor-version") {
					const resourceId =
						change === "candidate-version" ? candidates[0].resource.resourceId : anchorResource.resourceId;
					state.resources = state.resources.map((resource) =>
						resource.resourceId === resourceId ? { ...resource, contentVersion: "changed" } : resource,
					);
				} else if (change === "candidate-missing") {
					state.resources = state.resources.filter(
						(resource) => resource.resourceId !== candidates[0].resource.resourceId,
					);
				} else if (change === "anchor-view") {
					state.snapshot = {
						...state.snapshot,
						project: { ...project, anchors: [{ ...project.anchors[0]!, viewId: "eml:v2" }] },
					};
				} else if (change === "context") {
					state.snapshot = { ...state.snapshot, project: { ...project, contextVersion: "changed" } };
				} else {
					state.snapshot = { ...state.snapshot, project: { ...project, profile: { customer: "changed" } } };
				}
				return state.judged;
			});
			await expect(services.buildRelations(buildInput)).rejects.toMatchObject({ code: "relations-stale-input" });
			expect(repository.saveAutoDecisions).not.toHaveBeenCalled();
			expect(repository.setOverride).not.toHaveBeenCalled();
		},
	);

	it("keeps original input versions when repository and retrieval return mutable shared objects", async () => {
		const { services, dependencies, repository, state } = fixture();
		const shared = structuredClone(candidates[0]);
		state.batch = { ...state.batch, candidates: [shared] };
		state.snapshot = { ...state.snapshot, resources: [anchorResource, shared.resource] };
		state.resources = [anchorResource, shared.resource];
		repository.readProjectSnapshot.mockImplementation(async () => state.snapshot);
		dependencies.judge.mockImplementation(async () => {
			Object.assign(shared.resource, { contentVersion: "mutated-in-place" });
			return { ...state.judged, decisions: [modelDecisions[0]!] };
		});
		await expect(services.buildRelations(buildInput)).rejects.toMatchObject({ code: "relations-stale-input" });
		expect(repository.saveAutoDecisions).not.toHaveBeenCalled();
	});

	it.each([
		"changed-content",
		"missing",
		"unreadable",
		"unreported",
		"unknown",
		"duplicate",
		"anchor-view",
		"candidate-view",
	])("rejects %s observations even when registry versions remain unchanged", async (change) => {
		const { services, dependencies, repository, state } = fixture();
		const observe = dependencies.retrieval.observeResources.getMockImplementation()!;
		dependencies.retrieval.observeResources.mockImplementation(async (input, options) => {
			const observations = await observe(input, options);
			const candidateId = candidates[0].resource.resourceId;
			if (change === "unreported")
				return observations.filter((observation) => observation.resourceId !== candidateId);
			if (change === "unknown")
				return [
					...observations,
					{ resourceId: "unknown", status: "present" as const, contentVersion: "unknown", viewIds: [] },
				];
			if (change === "duplicate") return [...observations, observations[0]!];
			return observations.map((observation) => {
				if (change === "anchor-view" && observation.resourceId === anchorResource.resourceId)
					return { ...observation, viewIds: [] };
				if (observation.resourceId !== candidateId) return observation;
				if (change === "missing" || change === "unreadable")
					return { resourceId: candidateId, status: change, message: "/synthetic/raw-source" };
				if (change === "candidate-view") return { ...observation, viewIds: [] };
				return { ...observation, contentVersion: "raw-bytes-changed-after-judging" };
			});
		});
		await expect(services.buildRelations(buildInput)).rejects.toMatchObject({ code: "relations-stale-input" });
		expect(state.resources[1]?.contentVersion).toBe(candidates[0].resource.contentVersion);
		expect(dependencies.judge).toHaveBeenCalledTimes(1);
		expect(repository.saveAutoDecisions).not.toHaveBeenCalled();
	});

	it("checks project context again after source observation completes", async () => {
		const { services, dependencies, repository, state } = fixture();
		const observe = dependencies.retrieval.observeResources.getMockImplementation()!;
		dependencies.retrieval.observeResources.mockImplementation(async (input, options) => {
			const observations = await observe(input, options);
			state.snapshot = { ...state.snapshot, project: { ...project, contextVersion: "changed-during-observation" } };
			return observations;
		});
		await expect(services.buildRelations(buildInput)).rejects.toMatchObject({ code: "relations-stale-input" });
		expect(repository.saveAutoDecisions).not.toHaveBeenCalled();
	});

	it.each(["registry", "observation"])("preserves %s failures before saving", async (stage) => {
		const { services, dependencies, repository } = fixture();
		const failure = new Error(`/synthetic/${stage}: exit 29`);
		if (stage === "registry") repository.listResources.mockRejectedValue(failure);
		else dependencies.retrieval.observeResources.mockRejectedValue(failure);
		await expect(services.buildRelations(buildInput)).rejects.toBe(failure);
		expect(repository.saveAutoDecisions).not.toHaveBeenCalled();
	});

	it.each(["registry", "observation"])("preserves aborts after %s resolves", async (stage) => {
		const { services, dependencies, repository, state } = fixture();
		const controller = new AbortController();
		const failure = new Error(`synthetic ${stage} abort`);
		if (stage === "registry")
			repository.listResources.mockImplementation(async () => {
				controller.abort(failure);
				return state.resources;
			});
		else {
			const observe = dependencies.retrieval.observeResources.getMockImplementation()!;
			dependencies.retrieval.observeResources.mockImplementation(async (input, options) => {
				const observations = await observe(input, options);
				controller.abort(failure);
				return observations;
			});
		}
		await expect(services.buildRelations(buildInput, { signal: controller.signal })).rejects.toBe(failure);
		expect(repository.saveAutoDecisions).not.toHaveBeenCalled();
	});

	it("does not overwrite a concurrent project change while refreshing anchor context", async () => {
		const { services, dependencies, repository, state } = fixture();
		dependencies.retrieval.collectProjectCandidates.mockImplementation(async () => {
			state.snapshot = { ...state.snapshot, project: { ...project, label: "concurrent" } };
			return { ...state.batch, anchors: [{ ...project.anchors[0]!, contentVersion: "changed" }] };
		});
		await expect(services.buildRelations(buildInput)).rejects.toMatchObject({ code: "relations-stale-input" });
		expect(repository.saveProject).not.toHaveBeenCalled();
		expect(dependencies.judge).not.toHaveBeenCalled();
	});

	it.each(["snapshot", "retrieval", "judge", "write"])("preserves the exact %s error object", async (stage) => {
		const { services, dependencies, repository } = fixture();
		const failure = new Error(`/synthetic/${stage}: exit 17`);
		if (stage === "snapshot") repository.readProjectSnapshot.mockRejectedValue(failure);
		if (stage === "retrieval") dependencies.retrieval.collectProjectCandidates.mockRejectedValue(failure);
		if (stage === "judge") dependencies.judge.mockRejectedValue(failure);
		if (stage === "write") repository.saveAutoDecisions.mockRejectedValue(failure);
		await expect(services.buildRelations(buildInput)).rejects.toBe(failure);
		if (stage !== "write") expect(repository.saveAutoDecisions).not.toHaveBeenCalled();
	});

	it("preserves failures from add, list, search, and override ports", async () => {
		const { services, dependencies, repository } = fixture();
		const failure = new Error("synthetic port failure");
		dependencies.retrieval.prepareAnchors.mockRejectedValue(failure);
		repository.listProjects.mockRejectedValue(failure);
		dependencies.retrieval.searchProject.mockRejectedValue(failure);
		repository.setOverride.mockRejectedValue(failure);
		await expect(services.addProject(addProjectInput)).rejects.toBe(failure);
		await expect(services.listProjects(workspace)).rejects.toBe(failure);
		await expect(services.searchProject(buildInput)).rejects.toBe(failure);
		await expect(
			services.setOverride({ ...buildInput, resourceId: candidates[0].resource.resourceId, state: "exclude" }),
		).rejects.toBe(failure);
		expect(dependencies.judge).not.toHaveBeenCalled();
	});

	it("preserves clock failures and rejects invalid timestamps before writes", async () => {
		const { services, dependencies, repository } = fixture();
		const failure = new Error("synthetic clock failure");
		dependencies.now.mockImplementation(() => {
			throw failure;
		});
		await expect(services.buildRelations(buildInput)).rejects.toBe(failure);
		expect(repository.saveAutoDecisions).not.toHaveBeenCalled();
		dependencies.now.mockReturnValue("invalid-time");
		await expect(services.addProject(addProjectInput)).rejects.toBeInstanceOf(TypeError);
		expect(repository.saveProject).not.toHaveBeenCalled();
	});

	it("preserves an existing abort reason before opening any port", async () => {
		const { services, dependencies } = fixture();
		const failure = new Error("synthetic abort");
		const options = { signal: AbortSignal.abort(failure) };
		await expect(services.buildRelations(buildInput, options)).rejects.toBe(failure);
		expect(dependencies.repositoryFactory).not.toHaveBeenCalled();
	});

	it.each(["retrieval", "judge", "freshness"])(
		"stops before writing when aborted after %s resolves",
		async (stage) => {
			const { services, dependencies, repository, state } = fixture();
			const controller = new AbortController();
			const failure = new Error("synthetic deferred abort");
			const abort = () => controller.abort(failure);
			if (stage === "retrieval")
				dependencies.retrieval.collectProjectCandidates.mockImplementation(async () => {
					abort();
					return state.batch;
				});
			if (stage === "judge")
				dependencies.judge.mockImplementation(async () => {
					abort();
					return state.judged;
				});
			if (stage === "freshness")
				repository.readProjectSnapshot
					.mockResolvedValueOnce(structuredClone(state.snapshot))
					.mockImplementationOnce(async () => {
						abort();
						return structuredClone(state.snapshot);
					});
			await expect(services.buildRelations(buildInput, { signal: controller.signal })).rejects.toBe(failure);
			expect(repository.saveAutoDecisions).not.toHaveBeenCalled();
		},
	);

	it("passes the exact abort signal to anchor preparation", async () => {
		const { services, dependencies, repository } = fixture();
		const controller = new AbortController();
		const failure = new Error("synthetic anchor abort");
		dependencies.retrieval.prepareAnchors.mockImplementation(
			async (_input, _repository, options?: ExecutionOptions) => {
				controller.abort(failure);
				options?.signal?.throwIfAborted();
				throw new Error("unreachable");
			},
		);
		await expect(services.addProject(addProjectInput, { signal: controller.signal })).rejects.toBe(failure);
		expect(repository.saveProject).not.toHaveBeenCalled();
	});

	it("retains unknown-decision validation failures before storage", async () => {
		const { services, repository, state } = fixture();
		state.judged = {
			...state.judged,
			decisions: [...state.judged.decisions, { ...modelDecisions[0]!, resourceId: "unknown" }],
		};
		await expect(services.buildRelations(buildInput)).rejects.toBeInstanceOf(Error);
		expect(repository.saveAutoDecisions).not.toHaveBeenCalled();
	});

	it("does not call override storage while validating and writing a build", async () => {
		const { services, repository } = fixture();
		let received: SaveAutoDecisionsInput | undefined;
		repository.saveAutoDecisions.mockImplementation(async (input) => {
			received = input;
			return { savedCount: input.decisions.length };
		});
		await services.buildRelations(buildInput);
		expect(received).toBeDefined();
		expect(received).not.toHaveProperty("overrides");
		expect(repository.setOverride).not.toHaveBeenCalled();
	});
});
