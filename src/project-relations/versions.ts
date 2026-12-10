import { createHash } from "node:crypto";
import type {
	ContentVersion,
	ContextVersion,
	Excerpt,
	ExcerptId,
	ObservedProjectContext,
	Project,
	RelationDiagnostic,
	ResourceObservation,
	SourceLocation,
} from "./types.ts";

function digest(value: string | Uint8Array): string {
	return createHash("sha256").update(value).digest("hex");
}

function locationValue(location: SourceLocation): readonly [string, number, number] {
	return [location.viewId, location.startLine, location.endLine];
}

export function createContentVersion(bytes: Uint8Array): ContentVersion {
	return digest(bytes);
}

export function createExcerptId(excerpt: Omit<Excerpt, "excerptId">): ExcerptId {
	return digest(
		JSON.stringify([1, excerpt.resourceId, excerpt.contentVersion, locationValue(excerpt.location), excerpt.text]),
	);
}

export function createContextVersion(input: Pick<Project, "label" | "profile" | "anchors">): ContextVersion {
	const anchors = input.anchors
		.map((anchor) =>
			JSON.stringify([
				anchor.resourceId,
				anchor.contentVersion,
				anchor.viewId,
				anchor.selection === undefined ? null : locationValue(anchor.selection),
			]),
		)
		.sort();
	return digest(
		JSON.stringify([
			1,
			input.label,
			input.profile.customer ?? null,
			input.profile.task ?? null,
			input.profile.period ?? null,
			[...(input.profile.identifiers ?? [])].sort(),
			anchors,
		]),
	);
}

export function observeProjectContext(
	project: Project,
	observations: readonly ResourceObservation[],
): ObservedProjectContext {
	const byResource = new Map(observations.map((observation) => [observation.resourceId, observation]));
	if (byResource.size !== observations.length) throw new Error("Duplicate resource observations in project context");
	const diagnostics: RelationDiagnostic[] = [];
	const anchors = project.anchors.map((anchor) => {
		const observation = byResource.get(anchor.resourceId);
		if (
			observation?.status !== "present" ||
			!observation.viewIds.includes(anchor.viewId) ||
			(anchor.selection !== undefined && anchor.selection.viewId !== anchor.viewId)
		) {
			diagnostics.push({
				code: "relations-context-unverified",
				severity: "warning",
				resourceId: anchor.resourceId,
				message:
					observation !== undefined && observation.status !== "present"
						? observation.message
						: `Current anchor view unavailable for ${anchor.resourceId}: ${anchor.viewId}`,
			});
			return anchor;
		}
		return { ...anchor, contentVersion: observation.contentVersion };
	});
	const contextVerified = project.anchors.length > 0 && diagnostics.length === 0;
	if (project.anchors.length === 0) {
		diagnostics.push({
			code: "relations-context-unverified",
			severity: "warning",
			message: "Project has no anchors",
		});
	}
	return {
		contextVersion: contextVerified ? createContextVersion({ ...project, anchors }) : project.contextVersion,
		contextVerified,
		anchors,
		diagnostics,
	};
}
