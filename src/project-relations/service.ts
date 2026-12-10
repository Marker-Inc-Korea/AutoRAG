import { isAbsolute } from "node:path";
import { validateJudgeBatch } from "./evidence.ts";
import type {
	BuildRelationsInput,
	CandidateLimits,
	ExecutionOptions,
	RelationsRepository,
	RelationsServiceDependencies,
	RelationsServices,
	WorkspaceInput,
} from "./ports.ts";
import type {
	AnchorReference,
	AutoDecision,
	CandidateBatch,
	JudgeInput,
	OperationStats,
	Project,
	ProjectSnapshot,
	RelationDiagnostic,
	Resource,
	ResourceObservation,
} from "./types.ts";
import { createContextVersion } from "./versions.ts";

function requireId(value: string, name: string): void {
	if (typeof value !== "string" || value.trim().length === 0) throw new TypeError(`Invalid ${name}`);
}

function checkAbort(options?: ExecutionOptions): void {
	options?.signal?.throwIfAborted();
}

function timestamp(dependencies: RelationsServiceDependencies): string {
	const value = dependencies.now();
	if (typeof value !== "string" || !Number.isFinite(Date.parse(value)))
		throw new TypeError("Invalid relation timestamp");
	return value;
}

function stats(started: number, retrievalCalls = 0, modelCalls = 0): OperationStats {
	return { durationMs: performance.now() - started, retrievalCalls, modelCalls };
}

function limitsFor(input: BuildRelationsInput): CandidateLimits {
	const maxCandidates = input.limits?.maxCandidates ?? 10;
	const maxAdditionalSearches = input.limits?.maxAdditionalSearches ?? 1;
	if (!Number.isInteger(maxCandidates) || maxCandidates < 1 || maxCandidates > 100) {
		throw new RangeError("maxCandidates must be an integer from 1 to 100");
	}
	if (!Number.isInteger(maxAdditionalSearches) || maxAdditionalSearches < 0 || maxAdditionalSearches > 1) {
		throw new RangeError("maxAdditionalSearches must be an integer from 0 to 1");
	}
	return { maxCandidates, maxAdditionalSearches };
}

function stale(projectId: string): never {
	throw Object.assign(new Error(`Project relation input became stale: ${projectId}`), {
		code: "relations-stale-input",
	});
}

function sameProject(actual: Project, expected: Project): boolean {
	return (
		actual.projectId === expected.projectId &&
		actual.contextVersion === expected.contextVersion &&
		createContextVersion(actual) === createContextVersion(expected)
	);
}

function requireSnapshotProject(snapshot: ProjectSnapshot, projectId: string): void {
	if (snapshot.project.projectId !== projectId) throw new Error(`Project snapshot identity mismatch: ${projectId}`);
}

function validateCandidates(batch: CandidateBatch, limits: CandidateLimits): void {
	if (batch.candidates.length > limits.maxCandidates) throw new RangeError("Candidate batch exceeds maxCandidates");
	const seen = new Set<string>();
	for (const { resource } of batch.candidates) {
		requireId(resource.resourceId, "candidate resourceId");
		if (seen.has(resource.resourceId)) throw new Error(`Duplicate candidate resourceId: ${resource.resourceId}`);
		seen.add(resource.resourceId);
	}
}

function requireFreshResources(registry: readonly Resource[], input: JudgeInput): readonly Resource[] {
	const resources = new Map<string, Resource>();
	for (const resource of registry) {
		if (resources.has(resource.resourceId)) stale(input.project.projectId);
		resources.set(resource.resourceId, resource);
	}
	for (const anchor of input.project.anchors) {
		if (resources.get(anchor.resourceId)?.contentVersion !== anchor.contentVersion) stale(input.project.projectId);
	}
	for (const candidate of input.candidates) {
		const current = resources.get(candidate.resource.resourceId);
		if (
			current === undefined ||
			current.contentVersion !== candidate.resource.contentVersion ||
			current.locator !== candidate.resource.locator ||
			current.sourceKind !== candidate.resource.sourceKind
		) {
			stale(input.project.projectId);
		}
	}
	const requiredIds = new Set([
		...input.project.anchors.map((anchor) => anchor.resourceId),
		...input.candidates.map((candidate) => candidate.resource.resourceId),
	]);
	return [...requiredIds].map((resourceId) => resources.get(resourceId)!);
}

function requireFreshObservations(
	observations: readonly ResourceObservation[],
	resources: readonly Resource[],
	input: JudgeInput,
	decisions: readonly AutoDecision[],
): void {
	const expected = new Map(resources.map((resource) => [resource.resourceId, resource]));
	const observed = new Map<string, Extract<ResourceObservation, { status: "present" }>>();
	for (const observation of observations) {
		const resource = expected.get(observation.resourceId);
		if (
			resource === undefined ||
			observed.has(observation.resourceId) ||
			observation.status !== "present" ||
			observation.contentVersion !== resource.contentVersion
		)
			stale(input.project.projectId);
		observed.set(observation.resourceId, observation);
	}
	if (observed.size !== expected.size) stale(input.project.projectId);
	const requireView = (resourceId: string, viewId: string) => {
		if (!observed.get(resourceId)?.viewIds.includes(viewId)) stale(input.project.projectId);
	};
	for (const anchor of input.project.anchors) {
		requireView(anchor.resourceId, anchor.viewId);
		if (anchor.selection !== undefined) requireView(anchor.resourceId, anchor.selection.viewId);
	}
	for (const decision of decisions) {
		for (const evidence of decision.evidence) {
			if (evidence.status === "valid") requireView(evidence.resourceId, evidence.location.viewId);
		}
	}
}

function requireAnchorResourceSet(project: Project, anchors: readonly AnchorReference[]): void {
	const expected = new Set(project.anchors.map((anchor) => anchor.resourceId));
	const actual = new Set(anchors.map((anchor) => anchor.resourceId));
	if (
		expected.size === 0 ||
		actual.size !== expected.size ||
		[...actual].some((resourceId) => !expected.has(resourceId))
	) {
		throw new Error(`Candidate batch changed project anchor resources: ${project.projectId}`);
	}
}

async function refreshProject(
	repository: RelationsRepository,
	project: Project,
	anchors: readonly AnchorReference[],
	dependencies: RelationsServiceDependencies,
	options?: ExecutionOptions,
): Promise<Project> {
	const basis = { ...project, anchors };
	const contextVersion = createContextVersion(basis);
	if (project.contextVersion === contextVersion) return basis;
	const current = await repository.readProjectSnapshot(project.projectId);
	checkAbort(options);
	requireSnapshotProject(current, project.projectId);
	if (!sameProject(current.project, project)) stale(project.projectId);
	const updated = { ...basis, contextVersion, updatedAt: timestamp(dependencies) };
	checkAbort(options);
	await repository.saveProject(updated);
	checkAbort(options);
	return updated;
}

export function createRelationsServices(dependencies: RelationsServiceDependencies): RelationsServices {
	function repositoryFor(input: WorkspaceInput, options?: ExecutionOptions): RelationsRepository {
		checkAbort(options);
		if (typeof input.workspacePath !== "string" || !isAbsolute(input.workspacePath)) {
			throw new TypeError("workspacePath must be absolute");
		}
		return dependencies.repositoryFactory({ workspacePath: input.workspacePath });
	}

	return {
		async addProject(input, options) {
			const started = performance.now();
			requireId(input.draft.label, "project label");
			if (input.draft.anchors.length === 0) throw new TypeError("Project requires at least one anchor");
			const repository = repositoryFor(input, options);
			const prepared = await dependencies.retrieval.prepareAnchors(
				{ workspacePath: input.workspacePath, anchors: input.draft.anchors },
				repository,
				options,
			);
			checkAbort(options);
			if (prepared.anchors.length === 0) throw new TypeError("Prepared project requires at least one anchor");
			const projectId = dependencies.createProjectId();
			requireId(projectId, "projectId");
			const now = timestamp(dependencies);
			const basis = { label: input.draft.label, profile: input.draft.profile, anchors: prepared.anchors };
			const project: Project = {
				...basis,
				projectId,
				contextVersion: createContextVersion(basis),
				createdAt: now,
				updatedAt: now,
			};
			checkAbort(options);
			await repository.saveProject(project);
			checkAbort(options);
			return { data: project, diagnostics: prepared.diagnostics, stats: stats(started) };
		},
		async listProjects(input, options) {
			const started = performance.now();
			const repository = repositoryFor(input, options);
			const projects = await repository.listProjects();
			checkAbort(options);
			return { data: projects, diagnostics: [], stats: stats(started) };
		},
		async buildRelations(input, options) {
			const started = performance.now();
			requireId(input.projectId, "projectId");
			const limits = limitsFor(input);
			const repository = repositoryFor(input, options);
			const snapshot = structuredClone(await repository.readProjectSnapshot(input.projectId));
			checkAbort(options);
			requireSnapshotProject(snapshot, input.projectId);
			const batch = structuredClone(
				await dependencies.retrieval.collectProjectCandidates(
					{
						workspacePath: input.workspacePath,
						project: structuredClone(snapshot.project),
						query: input.query,
						limits,
					},
					repository,
					options,
				),
			);
			checkAbort(options);
			validateCandidates(batch, limits);
			requireAnchorResourceSet(snapshot.project, batch.anchors);
			const project = await refreshProject(repository, snapshot.project, batch.anchors, dependencies, options);
			const judgeInput: JudgeInput = {
				project,
				anchorExcerpts: batch.anchorExcerpts,
				anchorClues: batch.anchorClues,
				candidates: batch.candidates,
			};
			const diagnostics: RelationDiagnostic[] = [...batch.diagnostics];
			if (batch.candidates.length === 0) {
				return {
					data: {
						projectId: project.projectId,
						contextVersion: project.contextVersion,
						candidateCount: 0,
						decisionCount: 0,
						storedCount: 0,
						invalidEvidenceCount: 0,
						truncated: batch.truncated,
						decisions: [],
					},
					diagnostics,
					stats: stats(started, batch.retrievalCalls),
				};
			}
			if (
				input.rejudge !== true &&
				snapshot.autoDecisions.some((decision) =>
					batch.candidates.some((candidate) => candidate.resource.resourceId === decision.resourceId),
				)
			) {
				diagnostics.push({
					code: "relations-cache-bypassed",
					severity: "info",
					message: "Existing decisions are judged again because fresh evidence cache reuse is unavailable.",
				});
			}
			checkAbort(options);
			const judged = await dependencies.judge(structuredClone(judgeInput), options);
			checkAbort(options);
			const decisions = validateJudgeBatch(judgeInput, judged, timestamp(dependencies));
			diagnostics.push(...judged.diagnostics);
			let invalidEvidenceCount = 0;
			for (const decision of decisions) {
				diagnostics.push(...(decision.diagnostics ?? []));
				for (const evidence of decision.evidence) {
					if (evidence.status === "invalid") {
						invalidEvidenceCount += 1;
						diagnostics.push({
							code: evidence.code,
							severity: "warning",
							message: evidence.message,
							resourceId: decision.resourceId,
						});
					}
				}
			}
			const registry = structuredClone(await repository.listResources());
			checkAbort(options);
			const resources = requireFreshResources(registry, judgeInput);
			const observations = await dependencies.retrieval.observeResources(
				{ workspacePath: input.workspacePath, resources: structuredClone(resources) },
				options,
			);
			checkAbort(options);
			requireFreshObservations(observations, resources, judgeInput, decisions);
			const current = await repository.readProjectSnapshot(input.projectId);
			checkAbort(options);
			requireSnapshotProject(current, input.projectId);
			if (!sameProject(current.project, project)) stale(input.projectId);
			checkAbort(options);
			const stored = await repository.saveAutoDecisions({
				projectId: project.projectId,
				contextVersion: project.contextVersion,
				decisions,
			});
			checkAbort(options);
			return {
				data: {
					projectId: project.projectId,
					contextVersion: project.contextVersion,
					candidateCount: batch.candidates.length,
					decisionCount: decisions.length,
					storedCount: stored.savedCount,
					invalidEvidenceCount,
					truncated: batch.truncated,
					decisions,
				},
				diagnostics,
				stats: {
					...stats(started, batch.retrievalCalls, judged.modelCalls),
					...(judged.usage === undefined ? {} : { usage: judged.usage }),
				},
			};
		},
		async searchProject(input, options) {
			requireId(input.projectId, "projectId");
			const repository = repositoryFor(input, options);
			const result = await dependencies.retrieval.searchProject(input, repository, options);
			checkAbort(options);
			return result;
		},
		async setOverride(input, options) {
			const started = performance.now();
			requireId(input.projectId, "projectId");
			requireId(input.resourceId, "resourceId");
			if (!["include", "exclude", "auto"].includes(input.state)) throw new TypeError("Invalid override state");
			const repository = repositoryFor(input, options);
			const override = await repository.setOverride({
				projectId: input.projectId,
				resourceId: input.resourceId,
				state: input.state,
			});
			checkAbort(options);
			return { data: override, diagnostics: [], stats: stats(started) };
		},
	};
}
