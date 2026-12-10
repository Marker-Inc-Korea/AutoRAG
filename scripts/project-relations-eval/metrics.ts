import {
	type OperationStats,
	RELATION_TYPES,
	type RelationType,
	type SourceKind,
	type SourceLocation,
} from "../../src/project-relations/types.ts";

export type Arm = "rules" | "baseline-autorag" | "improved";

export interface Fixture {
	fixtureId: string;
	relativePath: string;
	sourceKind: SourceKind;
}

export interface ExpectedCitation {
	status: "provisional" | "confirmed";
	location: SourceLocation;
	quote: string;
}

export interface Expectation {
	fixtureId: string;
	relation: RelationType;
	included: boolean;
	evidence?: ExpectedCitation;
}

export interface EvaluationIssue {
	kind:
		| "candidate_missing"
		| "wrong_relation"
		| "wrong_inclusion"
		| "wrong_exclusion"
		| "invalid_quote"
		| "correction_failed"
		| "model_failure"
		| "environment_unconfigured"
		| "execution_failure"
		| "response_parse_failure"
		| "evaluation_data_unavailable"
		| "outside_ground_truth";
	detail: string;
	fixtureId?: string;
}

export interface CorrectionResult {
	step: "include" | "exclude" | "auto" | "rejudge_retains_include";
	passed: boolean;
	effectiveOverride: "include" | "exclude" | "auto";
	included?: boolean;
}

export interface RunObservation {
	status: "complete" | "failed" | "not_run";
	candidates?: readonly string[];
	relations?: Readonly<Record<string, RelationType>>;
	included?: readonly string[];
	citations?: readonly { fixtureId: string; status: "valid" | "invalid"; reason?: string }[];
	corrections?: readonly CorrectionResult[];
	stats?: Partial<OperationStats>;
	durationMs?: number;
	issues?: readonly EvaluationIssue[];
	details?: unknown;
}

export interface Ratio {
	numerator: number;
	denominator: number;
	ratio: number | null;
	status: "available" | "unavailable";
}

function ratio(numerator: number, denominator: number): Ratio {
	return {
		numerator,
		denominator,
		ratio: denominator === 0 ? null : numerator / denominator,
		status: denominator === 0 ? "unavailable" : "available",
	};
}

function relationMetrics(actual: ReadonlyMap<string, RelationType>, truth: ReadonlyMap<string, Expectation>) {
	return Object.fromEntries(
		RELATION_TYPES.map((relation) => {
			const relevant = [...truth.entries()].filter(([, value]) => value.relation === relation).map(([id]) => id);
			const predicted = [...actual.entries()].filter(([, value]) => value === relation).map(([id]) => id);
			const correct = relevant.filter((id) => actual.get(id) === relation).length;
			return [relation, { precision: ratio(correct, predicted.length), recall: ratio(correct, relevant.length) }];
		}),
	) as Record<RelationType, { precision: Ratio; recall: Ratio }>;
}

export function scoreCase(expectations: readonly Expectation[], observation: RunObservation) {
	const issues = [...(observation.issues ?? [])];
	const truth = new Map(expectations.map((item) => [item.fixtureId, item]));
	const candidates = new Set(observation.candidates);
	const included = new Set(observation.included);
	const scoredCandidates = new Map([...truth].filter(([id]) => candidates.has(id)));
	const expectedIncluded = expectations.filter((item) => item.included);
	const knownIncluded = [...included].filter((id) => truth.has(id));
	const relations = new Map(Object.entries(observation.relations ?? {}).filter(([id]) => scoredCandidates.has(id)));
	const citations = observation.citations ?? [];
	const corrections = observation.corrections ?? [];
	if (observation.status === "complete") {
		for (const [field, available] of Object.entries({
			candidates: observation.candidates,
			relations: observation.relations,
			included: observation.included,
			citations: observation.citations,
			corrections: observation.corrections,
		})) {
			if (available === undefined) issues.push({ kind: "evaluation_data_unavailable", detail: field });
		}
	}
	for (const expectation of expectations) {
		const { fixtureId, included: required, relation } = expectation;
		if (observation.candidates !== undefined && !candidates.has(fixtureId)) {
			issues.push({ kind: "candidate_missing", fixtureId, detail: relation });
		} else if (
			observation.candidates !== undefined &&
			observation.relations !== undefined &&
			relations.get(fixtureId) !== relation
		) {
			issues.push({ kind: "wrong_relation", fixtureId, detail: relations.get(fixtureId) ?? "missing decision" });
		}
		if (observation.included !== undefined && required !== included.has(fixtureId)) {
			issues.push({ kind: required ? "wrong_exclusion" : "wrong_inclusion", fixtureId, detail: relation });
		}
	}
	const unexpected = new Set([...candidates, ...included, ...Object.keys(observation.relations ?? {})]);
	for (const id of unexpected) {
		if (!truth.has(id))
			issues.push({ kind: "outside_ground_truth", fixtureId: id, detail: "No labeled relation or inclusion" });
	}
	for (const citation of citations) {
		if (citation.status === "invalid")
			issues.push({ kind: "invalid_quote", fixtureId: citation.fixtureId, detail: citation.reason ?? "invalid" });
	}
	for (const correction of corrections) {
		if (!correction.passed) issues.push({ kind: "correction_failed", detail: correction.step });
	}
	return {
		candidateRecall: observation.candidates === undefined ? ratio(0, 0) : ratio(scoredCandidates.size, truth.size),
		relations:
			observation.candidates === undefined || observation.relations === undefined
				? relationMetrics(new Map(), new Map())
				: relationMetrics(relations, scoredCandidates),
		inclusionRecall:
			observation.included === undefined
				? ratio(0, 0)
				: ratio(expectedIncluded.filter((item) => included.has(item.fixtureId)).length, expectedIncluded.length),
		falseLinkRate:
			observation.included === undefined
				? ratio(0, 0)
				: ratio(knownIncluded.filter((id) => !truth.get(id)?.included).length, knownIncluded.length),
		citationPassRate: ratio(citations.filter((citation) => citation.status === "valid").length, citations.length),
		correctionRate: ratio(corrections.filter((correction) => correction.passed).length, corrections.length),
		issues,
	};
}

export function consistency(runs: readonly RunObservation[]) {
	const buckets = {
		relationMatches: 0,
		sharedDecisions: 0,
		inclusionIntersection: 0,
		inclusionUnion: 0,
		relationPairs: 0,
		inclusionPairs: 0,
	};
	const completed = runs.filter((run) => run.status === "complete");
	for (const [index, left] of completed.entries()) {
		for (const right of completed.slice(index + 1)) {
			if (left.relations !== undefined && right.relations !== undefined) {
				buckets.relationPairs++;
				for (const [id, relation] of Object.entries(left.relations)) {
					if (!Object.hasOwn(right.relations, id)) continue;
					buckets.sharedDecisions++;
					if (right.relations[id] === relation) buckets.relationMatches++;
				}
			}
			if (left.included !== undefined && right.included !== undefined) {
				buckets.inclusionPairs++;
				const a = new Set(left.included);
				const b = new Set(right.included);
				buckets.inclusionIntersection += [...a].filter((id) => b.has(id)).length;
				buckets.inclusionUnion += new Set([...a, ...b]).size;
			}
		}
	}
	return {
		repetitions: runs.length,
		completed: completed.length,
		relationPairs: buckets.relationPairs,
		inclusionPairs: buckets.inclusionPairs,
		relations: ratio(buckets.relationMatches, buckets.sharedDecisions),
		inclusions: ratio(buckets.inclusionIntersection, buckets.inclusionUnion),
		relationComparison: "agreement on shared fixture IDs across all completed pairs",
		inclusionComparison: "micro-averaged Jaccard over completed pairs",
	};
}

export function summarize(rows: readonly { observation: RunObservation; score: ReturnType<typeof scoreCase> }[]) {
	const combine = (select: (score: ReturnType<typeof scoreCase>) => Ratio) => {
		const ratios = rows.map((row) => select(row.score));
		return ratio(
			ratios.reduce((sum, item) => sum + item.numerator, 0),
			ratios.reduce((sum, item) => sum + item.denominator, 0),
		);
	};
	const measurements = (select: (observation: RunObservation) => number | undefined) => {
		const values = rows.flatMap(({ observation }) => {
			const value = select(observation);
			return value === undefined ? [] : [value];
		});
		return {
			total: values.length === 0 ? null : values.reduce((sum, value) => sum + value, 0),
			reported: values.length,
			attempts: rows.length,
		};
	};
	const failureCounts: Partial<Record<EvaluationIssue["kind"], number>> = {};
	for (const { score } of rows) {
		for (const { kind } of score.issues) failureCounts[kind] = (failureCounts[kind] ?? 0) + 1;
	}
	return {
		attempts: rows.length,
		completed: rows.filter(({ observation }) => observation.status === "complete").length,
		failed: rows.filter(({ observation }) => observation.status === "failed").length,
		notRun: rows.filter(({ observation }) => observation.status === "not_run").length,
		scorable: {
			candidates: rows.filter(({ score }) => score.candidateRecall.denominator > 0).length,
			relations: rows.filter(({ score }) =>
				RELATION_TYPES.some((relation) => score.relations[relation].recall.denominator > 0),
			).length,
			inclusion: rows.filter(({ score }) => score.inclusionRecall.denominator > 0).length,
			citations: rows.filter(({ score }) => score.citationPassRate.denominator > 0).length,
			corrections: rows.filter(({ score }) => score.correctionRate.denominator > 0).length,
		},
		candidateRecall: combine((score) => score.candidateRecall),
		inclusionRecall: combine((score) => score.inclusionRecall),
		falseLinkRate: combine((score) => score.falseLinkRate),
		citationPassRate: combine((score) => score.citationPassRate),
		correctionRate: combine((score) => score.correctionRate),
		relations: Object.fromEntries(
			RELATION_TYPES.map((relation) => [
				relation,
				{
					precision: combine((score) => score.relations[relation].precision),
					recall: combine((score) => score.relations[relation].recall),
				},
			]),
		),
		durationMs: measurements((run) => run.durationMs),
		retrievalCalls: measurements((run) => run.stats?.retrievalCalls),
		modelCalls: measurements((run) => run.stats?.modelCalls),
		inputTokens: measurements((run) => run.stats?.usage?.inputTokens),
		outputTokens: measurements((run) => run.stats?.usage?.outputTokens),
		totalTokens: measurements((run) => run.stats?.usage?.totalTokens),
		failureCounts,
	};
}

export function summarizeCases(
	cases: readonly {
		runs: readonly { observation: RunObservation; score: ReturnType<typeof scoreCase> }[];
		consistency: ReturnType<typeof consistency>;
	}[],
) {
	const combine = (field: "relations" | "inclusions") => {
		const observations = cases.map((scenario) => scenario.consistency[field]);
		return ratio(
			observations.reduce((total, item) => total + item.numerator, 0),
			observations.reduce((total, item) => total + item.denominator, 0),
		);
	};
	return {
		cases: cases.length,
		...summarize(cases.flatMap((scenario) => scenario.runs)),
		consistency: {
			relationPairs: cases.reduce((total, item) => total + item.consistency.relationPairs, 0),
			inclusionPairs: cases.reduce((total, item) => total + item.consistency.inclusionPairs, 0),
			relations: combine("relations"),
			inclusions: combine("inclusions"),
		},
	};
}
