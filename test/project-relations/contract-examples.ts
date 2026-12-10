import type { AddProjectInput } from "../../src/project-relations/ports.ts";
import type {
	AutoDecision,
	BuildRelationsData,
	Candidate,
	Excerpt,
	JudgeInput,
	ModelDecision,
	Override,
	Project,
	RelationsFailure,
	RelationsSuccess,
	Resource,
	ScopeEntry,
	ValidEvidence,
} from "../../src/project-relations/types.ts";
import { createContentVersion, createContextVersion, createExcerptId } from "../../src/project-relations/versions.ts";

const timestamp = "2026-12-10T05:00:00.000Z";
const anchorText = "Customer Hanbit: 2026 exhibition booth. Find the estimate containing the booth floor plan.";
const anchorBytes = Buffer.from(`From: pm@hanbit.example\r\nSubject: Exhibition booth\r\n\r\n${anchorText}`);

export const anchorResource = {
	resourceId: "00000000-0000-4000-8000-000000000002",
	sourceKind: "eml",
	locator: "/synthetic/project-relations/mail/anchor.eml",
	contentVersion: createContentVersion(anchorBytes),
} satisfies Resource;

function makeExcerpt(resource: Resource, text: string, viewId: string): Excerpt {
	const input = {
		resourceId: resource.resourceId,
		contentVersion: resource.contentVersion,
		location: { viewId, startLine: 1, endLine: text.split("\n").length },
		text,
	};
	return { ...input, excerptId: createExcerptId(input) };
}

export const anchorExcerpt = makeExcerpt(anchorResource, anchorText, "eml:v1");

export const addProjectInput = {
	workspacePath: "/synthetic/project-relations",
	draft: {
		label: "Hanbit 2026 exhibition booth",
		profile: { customer: "Hanbit", task: "Exhibition booth", period: "2026" },
		anchors: [{ sourceKind: "eml", locator: "mail/anchor.eml" }],
	},
} satisfies AddProjectInput;

const projectBasis = {
	label: addProjectInput.draft.label,
	profile: addProjectInput.draft.profile,
	anchors: [
		{
			resourceId: anchorResource.resourceId,
			contentVersion: anchorResource.contentVersion,
			viewId: "eml:v1",
		},
	],
};

export const project = {
	...projectBasis,
	projectId: "00000000-0000-4000-8000-000000000001",
	contextVersion: createContextVersion(projectBasis),
	createdAt: timestamp,
	updatedAt: timestamp,
} satisfies Project;

function candidate(id: string, file: string, text: string): Candidate {
	const resource: Resource = {
		resourceId: id,
		sourceKind: "document",
		locator: `/synthetic/project-relations/documents/${file}`,
		contentVersion: createContentVersion(Buffer.from(text)),
	};
	return { resource, excerpts: [makeExcerpt(resource, text, "document:v1")], clues: [] };
}

export const candidates = [
	candidate(
		"00000000-0000-4000-8000-000000000003",
		"estimate.txt",
		"Hanbit 2026 exhibition booth\nIncludes booth floor plan.",
	),
	candidate(
		"00000000-0000-4000-8000-000000000004",
		"estimate-copy.txt",
		"Hanbit promotional video production estimate.",
	),
	candidate("00000000-0000-4000-8000-000000000005", "policy.txt", "Shared safety rules for all Hanbit projects."),
	candidate("00000000-0000-4000-8000-000000000006", "memo.txt", "Please review the estimate."),
] as const;

export const judgeInput = {
	project,
	anchorExcerpts: [anchorExcerpt],
	anchorClues: [],
	candidates,
} satisfies JudgeInput;

export const modelDecisions: readonly ModelDecision[] = candidates.map((item, index) => ({
	resourceId: item.resource.resourceId,
	relation:
		(["member", "other_project", "shared_reference", "insufficient_evidence"] as const)[index] ??
		"insufficient_evidence",
	modelConfidence: [0.92, 0.9, 0.85, 0.3][index] ?? 0,
	evidence: index === 3 ? [] : [{ excerptId: item.excerpts[0]?.excerptId ?? "", quote: item.excerpts[0]?.text ?? "" }],
}));

export const autoDecisions: readonly AutoDecision[] = modelDecisions.map((decision, index) => {
	const item = candidates[index];
	if (item === undefined) throw new Error(`Missing example candidate at ${index}`);
	const evidence: ValidEvidence[] = decision.evidence.map((reference) => {
		const excerpt = item.excerpts.find((entry) => entry.excerptId === reference.excerptId);
		if (excerpt === undefined) throw new Error(`Missing example excerpt ${reference.excerptId}`);
		return {
			...reference,
			status: "valid",
			resourceId: excerpt.resourceId,
			contentVersion: excerpt.contentVersion,
			location: excerpt.location,
		};
	});
	return {
		...decision,
		projectId: project.projectId,
		contentVersion: item.resource.contentVersion,
		contextVersion: project.contextVersion,
		evidence,
		validationStatus: evidence.length === 0 ? "not_applicable" : "valid",
		judgedAt: timestamp,
		model: { provider: "synthetic-fixture", modelId: "not-a-live-model" },
	};
});

const firstDecision = autoDecisions[0];
const firstCandidate = candidates[0];
if (firstDecision === undefined || firstCandidate === undefined) throw new Error("Missing primary example");

export const invalidCitationDecision = {
	...firstDecision,
	validationStatus: "invalid",
	evidence: [
		{
			excerptId: "nonexistent",
			quote: "Invented approval.",
			status: "invalid",
			code: "unknown_excerpt",
			message: "Excerpt nonexistent was not provided.",
		},
	],
} satisfies AutoDecision;

export const excludedOverride = {
	projectId: project.projectId,
	resourceId: firstCandidate.resource.resourceId,
	state: "exclude",
	updatedAt: timestamp,
} satisfies Override;

export const staleIncludedEntry = {
	resource: { ...firstCandidate.resource, contentVersion: createContentVersion(Buffer.from("Revised estimate.")) },
	decision: firstDecision,
	override: "include",
	freshness: "stale",
	included: true,
	inclusionSource: "manual",
	reason: "manual_include_with_changed_content",
	permittedEvidence: [],
} satisfies ScopeEntry;

export const buildSuccess = {
	ok: true,
	schemaVersion: 1,
	command: "relations.build",
	data: {
		projectId: project.projectId,
		contextVersion: project.contextVersion,
		candidateCount: 4,
		decisionCount: 4,
		storedCount: 4,
		invalidEvidenceCount: 0,
		truncated: false,
		decisions: autoDecisions,
	},
	diagnostics: [],
	stats: { durationMs: 25, retrievalCalls: 2, modelCalls: 1 },
} satisfies RelationsSuccess<BuildRelationsData>;

export const modelFailure = {
	ok: false,
	error: "Synthetic provider error: HTTP 429",
} satisfies RelationsFailure;
