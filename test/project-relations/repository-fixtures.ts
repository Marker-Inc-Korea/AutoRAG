import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach } from "vitest";
import { createRelationsRepository } from "../../src/project-relations/repository.ts";
import type {
	AutoDecision,
	Project,
	Resource,
	ResourceObservation,
	ValidEvidence,
} from "../../src/project-relations/types.ts";
import { createContentVersion, createContextVersion, createExcerptId } from "../../src/project-relations/versions.ts";

const timestamp = "2026-12-10T05:00:00.000Z";
export const version = (text: string) => createContentVersion(Buffer.from(text));

export function useWorkspace() {
	let workspacePath: string;
	beforeEach(() => {
		workspacePath = mkdtempSync(join(tmpdir(), "project-relations-"));
	});
	afterEach(() => {
		rmSync(workspacePath, { recursive: true, force: true });
	});
	return () => ({
		workspacePath,
		statePath: join(workspacePath, ".autorag", "project-relations", "state.json"),
		repository: createRelationsRepository({ workspacePath }),
	});
}

export function present(
	resource: Resource,
	viewIds = ["document:v1"],
): Extract<ResourceObservation, { status: "present" }> {
	return { resourceId: resource.resourceId, status: "present", contentVersion: resource.contentVersion, viewIds };
}

export function evidence(resource: Resource, viewId = "document:v1"): ValidEvidence {
	const quote = "Synthetic reference";
	const location = { viewId, startLine: 3, endLine: 3 };
	const excerptId = createExcerptId({ ...resource, location, text: quote });
	return {
		resourceId: resource.resourceId,
		contentVersion: resource.contentVersion,
		location,
		quote,
		excerptId,
		status: "valid",
	};
}

export async function seedProject(workspacePath: string) {
	const repository = createRelationsRepository({ workspacePath });
	const register = (name: string, sourceKind: Resource["sourceKind"] = "document", hash = version(name)) =>
		repository.registerResource({ locator: join(workspacePath, name), sourceKind, contentVersion: hash });
	const anchor = await register("anchor.eml", "eml");
	const member = await register("notes.txt");
	const shared = await register("guide.txt");
	const other = await register("other.txt");
	const insufficient = await register("memo.txt");
	const invalid = await register("invalid.txt");
	const copy = await register("copy.txt", "document", member.contentVersion);
	const options = {
		projectId: "project-a",
		label: "Synthetic project",
		profile: { identifiers: ["DEMO-01"] },
		anchors: [{ resourceId: anchor.resourceId, contentVersion: anchor.contentVersion, viewId: "eml:v1" }],
		createdAt: timestamp,
		updatedAt: timestamp,
	};
	const project: Project = { ...options, contextVersion: createContextVersion(options) };
	await repository.saveProject(project);
	const decision = (
		resource: Resource,
		relation: AutoDecision["relation"],
		references: AutoDecision["evidence"] = [evidence(resource), evidence(anchor, "eml:v1")],
		validationStatus: AutoDecision["validationStatus"] = "valid",
	): AutoDecision => ({
		projectId: project.projectId,
		contextVersion: project.contextVersion,
		resourceId: resource.resourceId,
		contentVersion: resource.contentVersion,
		relation,
		modelConfidence: 0.01,
		evidence: references,
		validationStatus,
		judgedAt: timestamp,
		model: { provider: "synthetic", modelId: "fixture" },
	});
	const decisions = [
		decision(member, "member"),
		decision(shared, "shared_reference"),
		decision(other, "other_project"),
		decision(insufficient, "insufficient_evidence", [], "not_applicable"),
		decision(
			invalid,
			"member",
			[
				{
					status: "invalid",
					code: "quote_not_found",
					excerptId: "bad",
					quote: "invented",
					message: "Fixture diagnostic",
				},
			],
			"invalid",
		),
	];
	const observations = [
		present(anchor, ["eml:v1"]),
		...[member, shared, other, insufficient, invalid, copy].map((resource) => present(resource)),
	];
	const save = (batch = decisions, contextVersion = project.contextVersion) =>
		repository.saveAutoDecisions({ projectId: project.projectId, contextVersion, decisions: batch });
	const scope = (current: readonly ResourceObservation[] = observations, contextVersion = project.contextVersion) =>
		repository.resolveProjectScope({
			projectId: project.projectId,
			contextVersion,
			contextVerified: true,
			observations: current,
		});
	return {
		repository,
		project,
		anchor,
		member,
		shared,
		other,
		insufficient,
		invalid,
		copy,
		register,
		decision,
		decisions,
		observations,
		save,
		scope,
	};
}
