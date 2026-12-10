import { isAbsolute, join, resolve } from "node:path";
import type {
	RelationsRepositoryFactory,
	ResolveProjectScopeInput,
	SetOverrideInput,
	WorkspaceInput,
} from "./ports.ts";
import {
	decisionSchema,
	projectSchema,
	type RelationState,
	RelationStore,
	relationKey,
	requireRecord,
	validateDecision,
	validateProject,
} from "./relation-store.ts";
import { registerLocalResource } from "./resource-registry.ts";
import { resolveScope } from "./scope-resolver.ts";
import { OVERRIDE_STATES, type Override, type ProjectSnapshot } from "./types.ts";

function resourceIndex(state: RelationState) {
	return new Map(state.resources.map((resource) => [resource.resourceId, resource]));
}

function getProject(state: RelationState, projectId: string) {
	const project = state.projects.find((item) => item.projectId === projectId);
	if (project === undefined) throw new Error(`Unknown project: ${projectId}`);
	return project;
}

function snapshot(state: RelationState, projectId: string): ProjectSnapshot {
	const project = getProject(state, projectId);
	const autoDecisions = state.autoDecisions.filter((decision) => decision.projectId === projectId);
	const overrides = state.overrides.filter((override) => override.projectId === projectId);
	const related = new Set(project.anchors.map((anchor) => anchor.resourceId));
	for (const decision of autoDecisions) {
		related.add(decision.resourceId);
		for (const evidence of decision.evidence) {
			if (evidence.status === "valid") related.add(evidence.resourceId);
		}
	}
	for (const override of overrides) related.add(override.resourceId);
	return {
		project,
		autoDecisions,
		overrides,
		resources: state.resources.filter((item) => related.has(item.resourceId)),
	};
}

function applyOverride(state: RelationState, input: SetOverrideInput): Override {
	const { projectId, resourceId, state: choice } = input;
	getProject(state, projectId);
	requireRecord(resourceIndex(state), resourceId, "override resource");
	if (!OVERRIDE_STATES.includes(choice)) throw new Error(`Unknown override state: ${choice}`);
	const index = state.overrides.findIndex((item) => item.projectId === projectId && item.resourceId === resourceId);
	if (choice === "auto") {
		if (index !== -1) state.overrides.splice(index, 1);
		return { projectId, resourceId, state: choice };
	}
	const override = { projectId, resourceId, state: choice, updatedAt: new Date().toISOString() };
	if (index === -1) state.overrides.push(override);
	else state.overrides[index] = override;
	return override;
}

export const createRelationsRepository = (({ workspacePath }: WorkspaceInput) => {
	if (!isAbsolute(workspacePath) || resolve(workspacePath) !== workspacePath) {
		throw new Error(`Expected a lexically resolved absolute workspace path: ${workspacePath}`);
	}
	const path = join(workspacePath, ".autorag", "project-relations", "state.json");
	const store = new RelationStore(path);
	const readProjectSnapshot = async (projectId: string): Promise<ProjectSnapshot> => snapshot(store.read(), projectId);

	return {
		registerResource: async (input) => store.update((state) => registerLocalResource(state.resources, input)),
		saveProject: async (input) =>
			store.update((state) => {
				const project = projectSchema.parse(input);
				validateProject(project, resourceIndex(state), true);
				const index = state.projects.findIndex((item) => item.projectId === project.projectId);
				if (index === -1) state.projects.push(project);
				else state.projects[index] = project;
			}),
		listProjects: async () => store.read().projects,
		listResources: async () => store.read().resources,
		readProjectSnapshot,
		saveAutoDecisions: async ({ projectId, contextVersion, decisions }) =>
			store.update((state) => {
				const project = getProject(state, projectId);
				if (contextVersion !== project.contextVersion) {
					throw new Error(`Batch context version mismatch for ${projectId}`);
				}
				const resources = resourceIndex(state);
				validateProject(project, resources, true);
				const batch = new Map<string, (typeof state.autoDecisions)[number]>();
				for (const input of decisions) {
					const decision = decisionSchema.parse(input);
					if (decision.projectId !== projectId || decision.contextVersion !== contextVersion) {
						throw new Error(`Decision project or context mismatch for ${decision.resourceId}`);
					}
					const key = relationKey(projectId, decision.resourceId);
					if (batch.has(key)) throw new Error(`Duplicate batch resource ID: ${decision.resourceId}`);
					validateDecision(decision, resources, true);
					batch.set(key, decision);
				}
				const updated = new Map(
					state.autoDecisions.map((item) => [relationKey(item.projectId, item.resourceId), item]),
				);
				for (const [key, decision] of batch) updated.set(key, decision);
				state.autoDecisions = [...updated.values()];
				return { savedCount: batch.size };
			}),
		setOverride: async (input) => store.update((state) => applyOverride(state, input)),
		resolveProjectScope: async ({
			projectId,
			contextVersion,
			contextVerified,
			observations,
		}: Omit<ResolveProjectScopeInput, "contextVerified"> & { readonly contextVerified?: boolean }) =>
			resolveScope(await readProjectSnapshot(projectId), contextVersion, observations, contextVerified),
	};
}) satisfies RelationsRepositoryFactory;
