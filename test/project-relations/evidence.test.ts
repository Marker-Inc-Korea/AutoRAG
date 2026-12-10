import { describe, expect, it } from "vitest";
import { parseModelDecisions, validateJudgeBatch } from "../../src/project-relations/evidence.ts";
import type {
	Candidate,
	Excerpt,
	JudgeBatch,
	JudgeInput,
	ModelDecision,
	RelationType,
} from "../../src/project-relations/types.ts";
import { anchorExcerpt, autoDecisions, candidates, judgeInput, modelDecisions, project } from "./contract-examples.ts";

const judgedAt = "2026-12-10T05:00:00.000Z";
const model = { provider: "synthetic-fixture", modelId: "not-a-live-model" };
const firstCandidate = candidates[0]!;
const firstExcerpt = firstCandidate.excerpts[0]!;
const firstDecision = modelDecisions[0]!;
const singleInput = { ...judgeInput, candidates: [firstCandidate] } satisfies JudgeInput;
const classifiedRelations = ["member", "shared_reference", "other_project"] as const;

function batch(decisions: readonly ModelDecision[] = modelDecisions): JudgeBatch {
	return { decisions, model, diagnostics: [], modelCalls: 1, durationMs: 0 };
}

function validateSingle(decision: Partial<ModelDecision> = {}, input: JudgeInput = singleInput) {
	return validateJudgeBatch(input, batch([{ ...firstDecision, ...decision }]), judgedAt)[0]!;
}

function inputWithExcerpt(excerpt: Excerpt): JudgeInput {
	const candidate: Candidate = { ...firstCandidate, excerpts: [excerpt] };
	return { ...singleInput, candidates: [candidate] };
}

describe("parseModelDecisions", () => {
	it("parses all four relations and confidence boundaries from a JSON response", () => {
		const decisions = modelDecisions.map((decision, index) => ({
			...decision,
			modelConfidence: index === 0 ? 0 : 1,
		}));
		expect(parseModelDecisions(JSON.parse(JSON.stringify({ decisions })))).toEqual(decisions);
		expect(parseModelDecisions({ decisions: [] })).toEqual([]);
	});

	it("copies only the specified decision and evidence fields", () => {
		const value = { decisions: [{ ...firstDecision, evidence: [{ ...firstDecision.evidence[0]! }] }] };
		const parsed = parseModelDecisions(value);
		expect(parsed).toEqual(value.decisions);
		expect(parsed).not.toBe(value.decisions);
		expect(parsed[0]).not.toBe(value.decisions[0]);
		expect(parsed[0]?.evidence[0]).not.toBe(value.decisions[0]?.evidence[0]);
	});

	it.each([null, undefined, [], "{}", 1, true, {}, { decisions: {} }, { decisions: null }, { error: "HTTP 429" }])(
		"rejects a response that is not the decision envelope: %j",
		(value) => {
			expect(() => parseModelDecisions(value)).toThrow(TypeError);
		},
	);

	it.each([null, [], true, "member", { ...firstDecision, resourceId: 3 }, { ...firstDecision, relation: "include" }])(
		"rejects malformed decisions: %j",
		(value) => {
			expect(() => parseModelDecisions({ decisions: [value] })).toThrow(TypeError);
		},
	);

	it.each([NaN, Infinity, -Infinity, -0.01, 1.01, "0.9", null])("rejects an invalid confidence: %j", (value) => {
		expect(() => parseModelDecisions({ decisions: [{ ...firstDecision, modelConfidence: value }] })).toThrow(
			TypeError,
		);
	});

	it.each(["resourceId", "relation", "modelConfidence", "evidence"])("requires decision field %s", (field) => {
		const decision: Record<string, unknown> = { ...firstDecision };
		delete decision[field];
		expect(() => parseModelDecisions({ decisions: [decision] })).toThrow(TypeError);
	});

	it.each([
		undefined,
		null,
		{},
		[null],
		[{}],
		[{ excerptId: 1, quote: "quote" }],
		[{ excerptId: "id", quote: 1 }],
		[{ excerptId: "id" }],
		[{ quote: "quote" }],
		[{ excerptId: "id", quote: "quote", status: "valid" }],
	])("rejects malformed evidence: %j", (evidence) => {
		expect(() => parseModelDecisions({ decisions: [{ ...firstDecision, evidence }] })).toThrow(TypeError);
	});

	it.each(["status", "validationStatus", "contentVersion", "contextVersion", "judgedAt", "model", "diagnostics"])(
		"rejects model supplied metadata %s",
		(field) => {
			expect(() => parseModelDecisions({ decisions: [{ ...firstDecision, [field]: "untrusted" }] })).toThrow(
				TypeError,
			);
			expect(() => parseModelDecisions({ decisions: modelDecisions, [field]: "untrusted" })).toThrow(TypeError);
		},
	);

	it("rejects sparse decision and evidence arrays", () => {
		expect(() => parseModelDecisions({ decisions: Array(1) })).toThrow(TypeError);
		expect(() => parseModelDecisions({ decisions: [{ ...firstDecision, evidence: Array(1) }] })).toThrow(TypeError);
	});
});

describe("validateJudgeBatch", () => {
	it("validates the four fixture relations and retains exact evidence locations", () => {
		expect(validateJudgeBatch(judgeInput, batch(), judgedAt)).toEqual(autoDecisions);
	});

	it("uses input candidate order even if model decisions arrive in another order", () => {
		const output = validateJudgeBatch(judgeInput, batch([...modelDecisions].reverse()), judgedAt);
		expect(output.map((decision) => decision.resourceId)).toEqual(
			candidates.map((candidate) => candidate.resource.resourceId),
		);
	});

	it("attaches versions, project, timestamp and model metadata supplied by the caller", () => {
		const input = {
			...singleInput,
			project: { ...project, projectId: "caller-project", contextVersion: "caller-context" },
		};
		const output = validateJudgeBatch(
			input,
			{ ...batch([firstDecision]), model: { provider: "caller-provider", modelId: "caller-model" } },
			"caller-time",
		)[0]!;
		expect(output).toMatchObject({
			projectId: "caller-project",
			resourceId: firstCandidate.resource.resourceId,
			contentVersion: firstCandidate.resource.contentVersion,
			contextVersion: "caller-context",
			judgedAt: "caller-time",
			model: { provider: "caller-provider", modelId: "caller-model" },
		});
	});

	it("accepts an empty batch only for an empty candidate list", () => {
		expect(validateJudgeBatch({ ...judgeInput, candidates: [] }, batch([]), judgedAt)).toEqual([]);
		expect(() => validateJudgeBatch(judgeInput, batch([]), judgedAt)).toThrow(Error);
	});

	it("rejects duplicate input candidates", () => {
		expect(() =>
			validateJudgeBatch(
				{ ...singleInput, candidates: [firstCandidate, firstCandidate] },
				batch([firstDecision]),
				judgedAt,
			),
		).toThrow(Error);
	});

	it("rejects missing, duplicate, and unknown model resource IDs", () => {
		const batches = [
			batch(modelDecisions.slice(1)),
			batch([...modelDecisions, firstDecision]),
			batch([{ ...firstDecision, resourceId: "unknown-resource" }, ...modelDecisions.slice(1)]),
		];
		for (const value of batches) expect(() => validateJudgeBatch(judgeInput, value, judgedAt)).toThrow(Error);
	});

	it("rejects malformed judge decisions rather than converting them to insufficient evidence", () => {
		const malformed = { ...batch([firstDecision]), decisions: [{ ...firstDecision, modelConfidence: NaN }] };
		expect(() => validateJudgeBatch(singleInput, malformed, judgedAt)).toThrow(TypeError);
		const metadata = { ...firstDecision, validationStatus: "valid", contentVersion: "model-version" };
		expect(() => validateJudgeBatch(singleInput, batch([metadata]), judgedAt)).toThrow(TypeError);
	});

	it("allows identical excerpts to appear more than once in the input", () => {
		const input = {
			...singleInput,
			anchorExcerpts: [anchorExcerpt, { ...anchorExcerpt, location: { ...anchorExcerpt.location } }],
			candidates: [{ ...firstCandidate, excerpts: [firstExcerpt, { ...firstExcerpt }] }],
		};
		expect(validateSingle({}, input).validationStatus).toBe("valid");
	});

	it.each([
		{ resourceId: "other-resource" },
		{ contentVersion: "other-version" },
		{ text: "different excerpt text" },
		{ location: { ...anchorExcerpt.location, viewId: "other-view" } },
		{ location: { ...anchorExcerpt.location, startLine: 2 } },
		{ location: { ...anchorExcerpt.location, endLine: 2 } },
	])("rejects an excerpt ID collision on any source field: %j", (change) => {
		const input = { ...singleInput, anchorExcerpts: [anchorExcerpt, { ...anchorExcerpt, ...change }] };
		expect(() => validateSingle({}, input)).toThrow(Error);
	});

	it.each(classifiedRelations)("requires candidate evidence for relation %s", (relation) => {
		for (const evidence of [[], [{ excerptId: anchorExcerpt.excerptId, quote: anchorExcerpt.text }]]) {
			const output = validateSingle({ relation, evidence });
			expect(output.validationStatus).toBe("invalid");
			expect(output.evidence).toHaveLength(evidence.length);
			expect(output.diagnostics?.map((diagnostic) => diagnostic.code)).toEqual([
				"relations-candidate-evidence-missing",
			]);
		}
	});

	it("does not count another candidate's valid evidence as evidence for this candidate", () => {
		const otherExcerpt = candidates[1]!.excerpts[0]!;
		const output = validateJudgeBatch(
			judgeInput,
			batch([
				{ ...firstDecision, evidence: [{ excerptId: otherExcerpt.excerptId, quote: otherExcerpt.text }] },
				...modelDecisions.slice(1),
			]),
			judgedAt,
		)[0]!;
		expect(output.evidence[0]?.status).toBe("valid");
		expect(output.validationStatus).toBe("invalid");
		expect(output.diagnostics?.[0]?.code).toBe("relations-candidate-evidence-missing");
	});

	it("accepts candidate evidence together with valid anchor evidence", () => {
		const output = validateSingle({
			evidence: [...firstDecision.evidence, { excerptId: anchorExcerpt.excerptId, quote: anchorExcerpt.text }],
		});
		expect(output.validationStatus).toBe("valid");
		expect(output.evidence.map((reference) => reference.status)).toEqual(["valid", "valid"]);
	});

	it.each([
		{ excerptId: "unknown-excerpt", quote: firstExcerpt.text, code: "unknown_excerpt" },
		{ excerptId: firstExcerpt.excerptId, quote: "", code: "empty_quote" },
		{ excerptId: firstExcerpt.excerptId, quote: " \n\t", code: "empty_quote" },
		{ excerptId: firstExcerpt.excerptId, quote: "Invented approval.", code: "quote_not_found" },
		{ excerptId: firstExcerpt.excerptId, quote: `${firstExcerpt.text} appended`, code: "quote_not_found" },
		{ excerptId: firstExcerpt.excerptId, quote: firstExcerpt.text.toLowerCase(), code: "quote_not_found" },
	])("preserves invalid evidence and the original relation: $code", ({ excerptId, quote, code }) => {
		const output = validateSingle({ evidence: [...firstDecision.evidence, { excerptId, quote }] });
		expect(output.relation).toBe("member");
		expect(output.validationStatus).toBe("invalid");
		expect(output.evidence[1]).toMatchObject({ excerptId, quote, status: "invalid", code });
	});

	it("accepts an exact substring without normalizing the quote", () => {
		const quote = "2026 exhibition booth\nIncludes booth";
		const output = validateSingle({ evidence: [{ excerptId: firstExcerpt.excerptId, quote }] });
		expect(output.validationStatus).toBe("valid");
		expect(output.evidence[0]?.quote).toBe(quote);
	});

	it("invalidates candidate excerpts with another resource identity", () => {
		const output = validateSingle({}, inputWithExcerpt({ ...firstExcerpt, resourceId: "other-resource" }));
		expect(output.validationStatus).toBe("invalid");
		expect(output.evidence[0]).toMatchObject({ status: "invalid", code: "resource_mismatch" });
	});

	it("invalidates candidate excerpts with an obsolete content version", () => {
		const output = validateSingle({}, inputWithExcerpt({ ...firstExcerpt, contentVersion: "old-version" }));
		expect(output.validationStatus).toBe("invalid");
		expect(output.evidence[0]).toMatchObject({ status: "invalid", code: "version_mismatch" });
		expect(output.contentVersion).toBe(firstCandidate.resource.contentVersion);
	});

	it("invalidates anchor excerpts with an unregistered resource or obsolete anchor version", () => {
		for (const [change, code] of [
			[{ resourceId: "unknown-anchor" }, "resource_mismatch"],
			[{ contentVersion: "old-version" }, "version_mismatch"],
		] as const) {
			const input = { ...singleInput, anchorExcerpts: [{ ...anchorExcerpt, ...change }] };
			const output = validateSingle(
				{
					evidence: [...firstDecision.evidence, { excerptId: anchorExcerpt.excerptId, quote: anchorExcerpt.text }],
				},
				input,
			);
			expect(output.validationStatus).toBe("invalid");
			expect(output.evidence[1]).toMatchObject({ status: "invalid", code });
		}
	});

	it.each([
		{ evidence: [], status: "not_applicable" },
		{ evidence: firstDecision.evidence, status: "valid" },
		{ evidence: [{ excerptId: anchorExcerpt.excerptId, quote: anchorExcerpt.text }], status: "valid" },
		{ evidence: [{ excerptId: "unknown-excerpt", quote: "quote" }], status: "invalid" },
	])("checks supplied evidence for insufficient evidence: $status", ({ evidence, status }) => {
		const relation: RelationType = "insufficient_evidence";
		const output = validateSingle({ relation, evidence });
		expect(output.relation).toBe(relation);
		expect(output.validationStatus).toBe(status);
		expect(output.evidence).toHaveLength(evidence.length);
		expect(output.diagnostics).toBeUndefined();
	});
});
