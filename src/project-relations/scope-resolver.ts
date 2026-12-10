import type {
	AutoDecision,
	ContextVersion,
	Freshness,
	OverrideState,
	ProjectScope,
	ProjectSnapshot,
	RelationDiagnostic,
	Resource,
	ResourceObservation,
	ScopeEntry,
	ValidEvidence,
} from "./types.ts";

type Observations = ReadonlyMap<string, ResourceObservation>;
type Resources = ReadonlyMap<string, Resource>;

const freshnessPriority: Record<Freshness, number> = { current: 0, unverified: 1, stale: 2, missing: 3 };

function leastFresh(left: Freshness, right: Freshness): Freshness {
	return freshnessPriority[left] >= freshnessPriority[right] ? left : right;
}

function observe(
	resource: Resource,
	observation: ResourceObservation | undefined,
	expectedVersion = resource.contentVersion,
	viewId?: string,
): Freshness {
	if (observation?.status === "missing") return "missing";
	if (resource.contentVersion !== expectedVersion) return "stale";
	if (observation?.status !== "present") return "unverified";
	if (observation.contentVersion !== expectedVersion) return "stale";
	if (observation.viewIds.length === 0) return "unverified";
	return viewId === undefined || observation.viewIds.includes(viewId) ? "current" : "stale";
}

function dependencyFreshness(freshness: Freshness): Freshness {
	return freshness === "missing" ? "unverified" : freshness;
}

function observationDiagnostic(
	resource: Resource,
	observation: ResourceObservation | undefined,
): RelationDiagnostic | undefined {
	const base = { severity: "warning", resourceId: resource.resourceId } as const;
	if (observation === undefined) {
		return { ...base, code: "resource_unobserved", message: `No observation for ${resource.locator}` };
	}
	if (observation.status !== "present") {
		return { ...base, code: `resource_${observation.status}`, message: observation.message };
	}
	if (observation.viewIds.length === 0) {
		return { ...base, code: "resource_views_unverified", message: `No readable views for ${resource.locator}` };
	}
	return undefined;
}

function decisionFreshness(
	resource: Resource,
	decision: AutoDecision,
	contextVersion: ContextVersion,
	contextFreshness: Freshness,
	resources: Resources,
	observations: Observations,
): Freshness {
	let freshness = leastFresh(
		contextFreshness,
		observe(resource, observations.get(resource.resourceId), decision.contentVersion),
	);
	if (contextVersion !== decision.contextVersion) freshness = leastFresh(freshness, "stale");
	for (const evidence of decision.evidence) {
		if (evidence.status !== "valid") continue;
		const source = resources.get(evidence.resourceId);
		const observed =
			source === undefined
				? "unverified"
				: observe(source, observations.get(evidence.resourceId), evidence.contentVersion, evidence.location.viewId);
		freshness = leastFresh(freshness, dependencyFreshness(observed));
	}
	return freshness;
}

function inclusion(
	override: OverrideState,
	freshness: Freshness,
	decision?: AutoDecision,
): Pick<ScopeEntry, "included" | "inclusionSource" | "reason"> {
	if (override === "include") return { included: true, inclusionSource: "manual", reason: "manual_include" };
	if (override === "exclude") return { included: false, inclusionSource: "manual", reason: "manual_exclude" };
	if (decision === undefined) return { included: false, inclusionSource: "none", reason: "no_automatic_decision" };
	if (freshness !== "current") return { included: false, inclusionSource: "none", reason: freshness };
	if (decision.validationStatus !== "valid") {
		return { included: false, inclusionSource: "none", reason: `evidence_${decision.validationStatus}` };
	}
	if (decision.relation === "member" || decision.relation === "shared_reference") {
		return { included: true, inclusionSource: "automatic", reason: decision.relation };
	}
	return { included: false, inclusionSource: "none", reason: decision.relation };
}

export function resolveScope(
	snapshot: ProjectSnapshot,
	contextVersion: ContextVersion,
	observed: readonly ResourceObservation[],
	contextVerified?: boolean,
): ProjectScope {
	const { project } = snapshot;
	const resources = new Map(snapshot.resources.map((item) => [item.resourceId, item]));
	const observations = new Map<string, ResourceObservation>();
	for (const observation of observed) {
		if (observations.has(observation.resourceId)) {
			throw new Error(`Duplicate resource observation: ${observation.resourceId}`);
		}
		observations.set(observation.resourceId, observation);
	}
	const decisions = new Map(snapshot.autoDecisions.map((item) => [item.resourceId, item]));
	const overrides = new Map(snapshot.overrides.map((item) => [item.resourceId, item.state]));
	const diagnostics: RelationDiagnostic[] = [];
	let contextFreshness: Freshness = project.contextVersion === contextVersion ? "current" : "stale";
	if (contextFreshness === "stale") {
		diagnostics.push({
			code: "context_stale",
			severity: "warning",
			message: `Project context changed for ${project.projectId}`,
		});
	}
	if (contextVerified !== true || project.anchors.length === 0) {
		contextFreshness = leastFresh(contextFreshness, "unverified");
		diagnostics.push({
			code: "context_unverified",
			severity: "warning",
			message:
				project.anchors.length === 0
					? `Project has no anchors to verify: ${project.projectId}`
					: `The caller could not verify the current context for ${project.projectId}`,
		});
	}
	const anchors = new Map<string, Freshness>();
	for (const anchor of project.anchors) {
		const resource = resources.get(anchor.resourceId);
		if (resource === undefined) throw new Error(`Missing anchor resource in snapshot: ${anchor.resourceId}`);
		const freshness = observe(resource, observations.get(anchor.resourceId), anchor.contentVersion, anchor.viewId);
		anchors.set(anchor.resourceId, leastFresh(anchors.get(anchor.resourceId) ?? "current", freshness));
		contextFreshness = leastFresh(contextFreshness, dependencyFreshness(freshness));
		if (freshness !== "current") {
			diagnostics.push({
				code: `anchor_${freshness}`,
				severity: "warning",
				resourceId: anchor.resourceId,
				message: `Anchor freshness is ${freshness} for ${resource.locator}`,
			});
		}
	}

	const entries = snapshot.resources.map((resource): ScopeEntry => {
		const id = resource.resourceId;
		const observation = observations.get(id);
		const diagnostic = observationDiagnostic(resource, observation);
		if (diagnostic !== undefined) diagnostics.push(diagnostic);
		const decision = decisions.get(id);
		const override = overrides.get(id) ?? "auto";
		const freshness =
			decision === undefined
				? (anchors.get(id) ?? observe(resource, observation))
				: decisionFreshness(resource, decision, contextVersion, contextFreshness, resources, observations);
		const membership = inclusion(override, freshness, decision);
		const permittedEvidence =
			membership.included && freshness === "current" && decision?.validationStatus === "valid"
				? decision.evidence.filter(
						(item): item is ValidEvidence => item.status === "valid" && item.resourceId === id,
					)
				: [];
		return {
			resource,
			...(decision === undefined ? {} : { decision }),
			override,
			freshness,
			...membership,
			permittedEvidence,
		};
	});

	return { projectId: project.projectId, contextVersion, entries, diagnostics };
}
