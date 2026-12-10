import {
	type AutoDecision,
	type Candidate,
	type CheckedEvidence,
	type EvidenceReference,
	type Excerpt,
	type JudgeBatch,
	type JudgeInput,
	type ModelDecision,
	RELATION_TYPES,
	type RelationType,
} from "./types.ts";

function record(value: unknown, keys: readonly string[], path: string): Record<string, unknown> {
	if (
		typeof value !== "object" ||
		value === null ||
		Array.isArray(value) ||
		(Object.getPrototypeOf(value) !== Object.prototype && Object.getPrototypeOf(value) !== null)
	) {
		throw new TypeError(`${path} must be a JSON object`);
	}
	const actualKeys = Reflect.ownKeys(value);
	if (actualKeys.length !== keys.length || actualKeys.some((key) => typeof key !== "string" || !keys.includes(key))) {
		throw new TypeError(`${path} must contain only ${keys.join(", ")}`);
	}
	return value as Record<string, unknown>;
}

function string(value: unknown, path: string): string {
	if (typeof value !== "string") throw new TypeError(`${path} must be a string`);
	return value;
}

function array(value: unknown, path: string): readonly unknown[] {
	if (!Array.isArray(value)) throw new TypeError(`${path} must be an array`);
	return value;
}

function parseEvidence(value: unknown, path: string): EvidenceReference {
	const input = record(value, ["excerptId", "quote"], path);
	return {
		excerptId: string(input.excerptId, `${path}.excerptId`),
		quote: string(input.quote, `${path}.quote`),
	};
}

export function parseModelDecisions(value: unknown): readonly ModelDecision[] {
	const input = record(value, ["decisions"], "response");
	return Array.from(array(input.decisions, "response.decisions"), (value, index) => {
		const path = `response.decisions[${index}]`;
		const decision = record(value, ["resourceId", "relation", "modelConfidence", "evidence"], path);
		if (!RELATION_TYPES.some((relation) => relation === decision.relation)) {
			throw new TypeError(`${path}.relation must be one of ${RELATION_TYPES.join(", ")}`);
		}
		if (
			typeof decision.modelConfidence !== "number" ||
			!Number.isFinite(decision.modelConfidence) ||
			decision.modelConfidence < 0 ||
			decision.modelConfidence > 1
		) {
			throw new TypeError(`${path}.modelConfidence must be a finite number between 0 and 1`);
		}
		return {
			resourceId: string(decision.resourceId, `${path}.resourceId`),
			relation: decision.relation as RelationType,
			modelConfidence: decision.modelConfidence,
			evidence: Array.from(array(decision.evidence, `${path}.evidence`), (reference, evidenceIndex) =>
				parseEvidence(reference, `${path}.evidence[${evidenceIndex}]`),
			),
		};
	});
}

function sameExcerpt(left: Excerpt, right: Excerpt): boolean {
	return (
		left.resourceId === right.resourceId &&
		left.contentVersion === right.contentVersion &&
		left.text === right.text &&
		left.location.viewId === right.location.viewId &&
		left.location.startLine === right.location.startLine &&
		left.location.endLine === right.location.endLine
	);
}

interface InputExcerpt {
	readonly excerpt: Excerpt;
	readonly resourceMatches: boolean;
	readonly versionMatches: boolean;
}

function indexExcerpts(
	input: JudgeInput,
	candidates: ReadonlyMap<string, Candidate>,
): ReadonlyMap<string, InputExcerpt> {
	const excerpts = new Map<string, InputExcerpt>();
	const anchorVersions = new Map<string, Set<string>>();
	for (const anchor of input.project.anchors) {
		const versions = anchorVersions.get(anchor.resourceId) ?? new Set<string>();
		versions.add(anchor.contentVersion);
		anchorVersions.set(anchor.resourceId, versions);
	}
	const add = (excerpt: Excerpt, resourceMatches: boolean, versionMatches: boolean) => {
		const existing = excerpts.get(excerpt.excerptId);
		if (existing !== undefined && !sameExcerpt(existing.excerpt, excerpt)) {
			throw new Error(`Conflicting input excerpt ID: ${excerpt.excerptId}`);
		}
		excerpts.set(excerpt.excerptId, {
			excerpt,
			resourceMatches: resourceMatches && (existing?.resourceMatches ?? true),
			versionMatches: versionMatches && (existing?.versionMatches ?? true),
		});
	};
	for (const excerpt of input.anchorExcerpts) {
		const versions = anchorVersions.get(excerpt.resourceId);
		const candidate = candidates.get(excerpt.resourceId);
		add(
			excerpt,
			versions !== undefined,
			versions?.size === 1 &&
				versions.has(excerpt.contentVersion) &&
				(candidate === undefined || candidate.resource.contentVersion === excerpt.contentVersion),
		);
	}
	for (const candidate of candidates.values()) {
		for (const excerpt of candidate.excerpts) {
			add(
				excerpt,
				excerpt.resourceId === candidate.resource.resourceId,
				excerpt.contentVersion === candidate.resource.contentVersion,
			);
		}
	}
	return excerpts;
}

function checkEvidence(reference: EvidenceReference, excerpts: ReadonlyMap<string, InputExcerpt>): CheckedEvidence {
	if (reference.quote.trim().length === 0) {
		return { ...reference, status: "invalid", code: "empty_quote", message: "The evidence quote is empty." };
	}
	const entry = excerpts.get(reference.excerptId);
	if (entry === undefined) {
		return {
			...reference,
			status: "invalid",
			code: "unknown_excerpt",
			message: `Excerpt ${reference.excerptId} was not provided.`,
		};
	}
	if (!entry.resourceMatches) {
		return {
			...reference,
			status: "invalid",
			code: "resource_mismatch",
			message: `Excerpt ${reference.excerptId} does not match its input resource.`,
		};
	}
	if (!entry.versionMatches) {
		return {
			...reference,
			status: "invalid",
			code: "version_mismatch",
			message: `Excerpt ${reference.excerptId} does not match the current input content version.`,
		};
	}
	if (!entry.excerpt.text.includes(reference.quote)) {
		return {
			...reference,
			status: "invalid",
			code: "quote_not_found",
			message: `Quote was not found in excerpt ${reference.excerptId}.`,
		};
	}
	return {
		...reference,
		status: "valid",
		resourceId: entry.excerpt.resourceId,
		contentVersion: entry.excerpt.contentVersion,
		location: { ...entry.excerpt.location },
	};
}

export function validateJudgeBatch(input: JudgeInput, batch: JudgeBatch, judgedAt: string): readonly AutoDecision[] {
	const candidates = new Map<string, Candidate>();
	for (const candidate of input.candidates) {
		const resourceId = candidate.resource.resourceId;
		if (candidates.has(resourceId)) throw new Error(`Duplicate input candidate resource ID: ${resourceId}`);
		candidates.set(resourceId, candidate);
	}
	const excerpts = indexExcerpts(input, candidates);
	const decisions = new Map<string, ModelDecision>();
	for (const decision of parseModelDecisions({ decisions: batch.decisions })) {
		if (!candidates.has(decision.resourceId)) throw new Error(`Unknown decision resource ID: ${decision.resourceId}`);
		if (decisions.has(decision.resourceId)) throw new Error(`Duplicate decision resource ID: ${decision.resourceId}`);
		decisions.set(decision.resourceId, decision);
	}
	return Array.from(candidates.values(), (candidate) => {
		const decision = decisions.get(candidate.resource.resourceId);
		if (decision === undefined) throw new Error(`Missing decision resource ID: ${candidate.resource.resourceId}`);
		const evidence = decision.evidence.map((reference) => checkEvidence(reference, excerpts));
		const allValid = evidence.every((reference) => reference.status === "valid");
		const hasCandidateEvidence = evidence.some(
			(reference) => reference.status === "valid" && reference.resourceId === candidate.resource.resourceId,
		);
		const validationStatus =
			decision.relation === "insufficient_evidence" && evidence.length === 0
				? "not_applicable"
				: allValid && (decision.relation === "insufficient_evidence" || hasCandidateEvidence)
					? "valid"
					: "invalid";
		return {
			projectId: input.project.projectId,
			resourceId: candidate.resource.resourceId,
			relation: decision.relation,
			modelConfidence: decision.modelConfidence,
			evidence,
			validationStatus,
			contentVersion: candidate.resource.contentVersion,
			contextVersion: input.project.contextVersion,
			judgedAt,
			model: { provider: batch.model.provider, modelId: batch.model.modelId },
			...(decision.relation !== "insufficient_evidence" && !hasCandidateEvidence
				? {
						diagnostics: [
							{
								code: "relations-candidate-evidence-missing",
								severity: "error" as const,
								resourceId: candidate.resource.resourceId,
								message: `Decision for ${candidate.resource.resourceId} requires valid evidence from that candidate.`,
							},
						],
					}
				: {}),
		};
	});
}
