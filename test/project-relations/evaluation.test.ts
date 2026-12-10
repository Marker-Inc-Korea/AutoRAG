import { mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { simpleParser } from "mailparser";
import { describe, expect, it } from "vitest";
import { evaluateBaselineAutoRag, parseBaselineSearch } from "../../scripts/project-relations-eval/baseline-autorag.ts";
import { improvedAdapter, parseRelationsResponse } from "../../scripts/project-relations-eval/cli-adapter.ts";
import {
	consistency,
	type Expectation,
	type RunObservation,
	scoreCase,
	summarize,
} from "../../scripts/project-relations-eval/metrics.ts";
import { loadEvaluationCorpus, prepareCorpus } from "../../scripts/project-relations-eval/run-eval.ts";
import { comparableQuestion, inspectMixedChat } from "../../scripts/project-relations-eval/search-evaluation.ts";
import type {
	AutoDecision,
	BuildRelationsData,
	OverrideState,
	ProjectDraft,
	RelationsCommand,
	Resource,
} from "../../src/project-relations/types.ts";

const expected: Expectation[] = [
	{ fixtureId: "required", relation: "member", included: true },
	{ fixtureId: "omitted", relation: "shared_reference", included: true },
	{ fixtureId: "decoy", relation: "other_project", included: false },
];

describe("synthetic project relations evaluation", () => {
	it("preserves unique corpus labels, split counts, MIME attachments, raw hashes, and source quotes", async () => {
		const corpus = loadEvaluationCorpus();
		expect(corpus.datasetVersion).toMatch(/^[a-f0-9]{64}$/u);
		expect(corpus.groundTruthVersion).toMatch(/^[a-f0-9]{64}$/u);
		expect(corpus.cases.filter((item) => item.split === "development")).toHaveLength(6);
		expect(corpus.cases.filter((item) => item.split === "final")).toHaveLength(12);
		const categories = new Set(corpus.cases.map((item) => item.category));
		expect(categories.size).toBe(6);
		const fixtures = corpus.cases.flatMap((item) => item.fixtures);
		expect(new Set(fixtures.map((item) => item.fixtureId)).size).toBe(72);
		expect(new Set(fixtures.map((item) => item.relativePath)).size).toBe(72);
		for (const category of categories) {
			expect(corpus.cases.filter((item) => item.category === category).map((item) => item.split)).toEqual([
				"development",
				"final",
				"final",
			]);
		}
		for (const item of corpus.cases) {
			const extract = (id: string) => {
				const fixture = item.fixtures.find((item) => item.fixtureId === id)!;
				return readFileSync(
					new URL(`../../scripts/project-relations-eval/${fixture.relativePath}`, import.meta.url),
				);
			};
			const anchor = extract(item.anchor.fixtureId);
			const reference = item.anchor.sourceLocation;
			expect(reference.status).toBe("confirmed");
			if (item.project.anchors[0]?.sourceKind === "eml") {
				const mail = await simpleParser(anchor);
				expect(mail.attachments).toHaveLength(1);
				expect(mail.attachments[0]?.filename).toMatch(/^brief-\d+\.txt$/u);
				expect(mail.text?.trim()).toBe(reference.quote);
			} else {
				const lines = anchor.toString("utf8").split("\n");
				expect(lines[reference.location.startLine - 1]).toContain(reference.quote);
				expect(lines.filter((line) => line.startsWith("[합성 담당자]"))).toHaveLength(3);
			}
			for (const expectation of item.expectations) {
				const evidence = expectation.evidence;
				if (evidence === undefined) continue;
				expect(extract(expectation.fixtureId).toString("utf8").split("\n")[evidence.location.startLine - 1]).toBe(
					evidence.quote,
				);
			}
		}
	});

	it("uses observed denominators and records unexpected resources, omissions, and failures separately", () => {
		const observation: RunObservation = {
			status: "complete",
			candidates: ["required", "decoy", "extra"],
			relations: { required: "member", decoy: "member", extra: "member" },
			included: ["required", "decoy", "extra"],
			citations: [
				{ fixtureId: "omitted", status: "invalid", reason: "quote_not_found" },
				{ fixtureId: "decoy", status: "valid" },
			],
			stats: { modelCalls: 1 },
		};
		const score = scoreCase(expected, observation);
		expect(score.candidateRecall).toMatchObject({ numerator: 2, denominator: 3, ratio: 2 / 3 });
		expect(score.relations.member.precision).toMatchObject({ numerator: 1, denominator: 2, ratio: 0.5 });
		expect(score.relations.shared_reference.recall).toMatchObject({
			numerator: 0,
			denominator: 0,
			status: "unavailable",
		});
		expect(score.relations.other_project.recall).toMatchObject({ numerator: 0, denominator: 1, ratio: 0 });
		expect(score.inclusionRecall).toMatchObject({ numerator: 1, denominator: 2 });
		expect(score.falseLinkRate).toMatchObject({ numerator: 1, denominator: 2 });
		expect(score.citationPassRate).toMatchObject({ numerator: 1, denominator: 2 });
		expect(score.issues.filter((issue) => issue.kind === "wrong_relation").map((issue) => issue.fixtureId)).toEqual([
			"decoy",
		]);
		expect(score.issues.map((issue) => issue.kind)).toContain("outside_ground_truth");
		const failed: RunObservation = { status: "failed", issues: [{ kind: "model_failure", detail: "synthetic" }] };
		const total = summarize([
			{ observation, score },
			{ observation: failed, score: scoreCase(expected, failed) },
		]);
		expect(total.failed).toBe(1);
		expect(total.scorable.relations).toBe(1);
		expect(total.inputTokens).toEqual({ total: null, reported: 0, attempts: 2 });
		expect(total.modelCalls).toEqual({ total: 1, reported: 1, attempts: 2 });
	});

	it("separates pairwise decision agreement from inclusion Jaccard", () => {
		const repetitions: RunObservation[] = [
			{ status: "complete", relations: { one: "member", two: "other_project" }, included: ["one"] },
			{ status: "complete", relations: { one: "member", three: "member" }, included: ["one", "three"] },
			{ status: "failed" },
		];
		const result = consistency(repetitions);
		expect(result.repetitions).toBe(3);
		expect(result.relations).toMatchObject({ numerator: 1, denominator: 1 });
		expect(result.inclusions).toMatchObject({ numerator: 1, denominator: 2 });
	});

	it("parses baseline progress and pretty JSON without inventing candidates or tokens", async () => {
		const final = {
			answer: '한글 👋 {"quoted"}',
			results: [{ title: "Final", source: "/case/file.txt", number: 1, summary: "Fixture" }],
		};
		const raw = [
			JSON.stringify({ type: "progress", text: "working" }),
			JSON.stringify({ type: "preliminary", response: final }, null, 2),
			JSON.stringify(final, null, 2),
		].join("\n");
		expect(parseBaselineSearch(raw)).toEqual(final);
		expect(() => parseBaselineSearch(`${raw}\n{`)).toThrow();
		const result = await evaluateBaselineAutoRag(
			"Question",
			async (args) => {
				expect(args).toEqual(["search", "Question", "--json", "--debug"]);
				return raw;
			},
			(source) => (source === "/case/file.txt" ? "required" : undefined),
		);
		expect(result.search?.items).toEqual([{ fixtureId: "required" }]);
		expect(result.included).toBeUndefined();
		expect(result.candidates).toBeUndefined();
		expect(result.stats?.usage).toBeUndefined();
	});

	it("uses real envelope types and measures all four corrections with fixed responses", async () => {
		const draft: ProjectDraft = { label: "Fixture", profile: {}, anchors: [] };
		const resource: Resource = {
			resourceId: "resource",
			locator: "/synthetic/record.txt",
			sourceKind: "document",
			contentVersion: "a".repeat(64),
		};
		const projectId = "project";
		const decision: AutoDecision = {
			projectId,
			resourceId: resource.resourceId,
			contentVersion: resource.contentVersion,
			contextVersion: "b".repeat(64),
			relation: "other_project",
			evidence: [],
			validationStatus: "invalid",
			modelConfidence: 0.9,
			judgedAt: "synthetic",
			model: { provider: "fixture", modelId: "fixture" },
		};
		const build: BuildRelationsData = {
			projectId,
			candidateCount: 2,
			contextVersion: decision.contextVersion,
			storedCount: 1,
			decisionCount: 1,
			invalidEvidenceCount: 0,
			truncated: false,
			decisions: [decision],
		};
		const trace = { ...build, candidateResourceIds: ["resource", "candidate-without-decision"] };
		const observedOnly = { resourceId: "candidate-without-decision", locator: "/synthetic/observed.txt" };
		const wrap = (command: RelationsCommand, data: unknown, modelCalls = 0) =>
			JSON.stringify({
				ok: true,
				schemaVersion: 1,
				command,
				data,
				diagnostics: [],
				stats: {
					modelCalls,
					retrievalCalls: command === "relations.show" ? 1 : 0,
					durationMs: 1,
					...(modelCalls ? { usage: { inputTokens: 17 } } : {}),
				},
			});
		expect(() => parseRelationsResponse(wrap("relations.build", build), "relations.show")).toThrow();
		expect(() => parseRelationsResponse(`Progress\n${wrap("relations.build", build)}`, "relations.build")).toThrow();
		let choice: OverrideState = "auto";
		const adapter = improvedAdapter({
			writeDraft: () => "draft.json",
			fixtureOf: (locator) => (locator === resource.locator ? "decoy" : undefined),
			readRegistered: async () => ({
				resources: [resource, observedOnly],
				overrides: choice === "auto" ? [] : [{ projectId, resourceId: resource.resourceId, state: choice }],
			}),
			invoke: async (args) => {
				expect(args).toContain("--json");
				if (args[1] === "project") return wrap("relations.project.add", { projectId });
				if (args[1] === "build") {
					expect(args[args.indexOf("--query") + 1]).toBe("Question");
					return wrap("relations.build", trace, 1);
				}
				if (args[1] === "correct") {
					choice = args[args.indexOf("--state") + 1] as OverrideState;
					return wrap("relations.correct", { projectId, resourceId: resource.resourceId, state: choice });
				}
				const query = args.includes("--query");
				return wrap("relations.show", {
					items: !query && choice === "include" ? [{ resource, evidence: [{ quote: "stored" }] }] : [],
					scopeComplete: !query,
				});
			},
		});
		const result = await adapter(draft, "Question", "decoy");
		expect(result.status).toBe("complete");
		expect(result.candidates).toEqual(["decoy", "outside-fixtures:/synthetic/observed.txt"]);
		expect(result.candidateSource).toBe("observed");
		expect(result.search).toMatchObject({ items: [], scopeComplete: false });
		expect(result.corrections?.[0]).toMatchObject({
			passed: true,
			searchMatched: false,
			storedScope: { items: [{ fixtureId: "decoy" }] },
			search: { items: [] },
		});
		expect(result.included).toEqual([]);
		expect(result.stats?.usage).toEqual({ inputTokens: 17 });
		expect(result.corrections?.map(({ step, passed }) => [step, passed])).toEqual([
			["include", true],
			["exclude", true],
			["auto", true],
			["rejudge_retains_include", true],
		]);
		expect(scoreCase(expected, result).correctionRate).toMatchObject({ numerator: 4, denominator: 4 });
	});

	it("materializes only the case fixtures and shares question/profile/anchor context across arms", () => {
		const { cases } = loadEvaluationCorpus();
		const scenario = cases.find((item) => item.caseId === "same_name-1")!;
		const directory = mkdtempSync(join(tmpdir(), "relation-eval-index-"));
		try {
			const sources = prepareCorpus(scenario, directory);
			expect(sources).toHaveLength(4);
			expect(readdirSync(directory).sort()).toEqual(
				scenario.fixtures.map((item) => item.relativePath.split("/").at(-1)).sort(),
			);
			const question = comparableQuestion(scenario.question, scenario.project, {
				name: "project-room.txt",
				quote: scenario.anchor.sourceLocation.quote,
				selection: scenario.project.anchors[0]?.selection,
			});
			expect(question.userQuestion).toBe(scenario.question);
			expect(question.suppliedContext.customer).toBe(scenario.project.profile.customer);
			expect(question.suppliedContext.anchor.selectedLines).toEqual(scenario.project.anchors[0]?.selection);
			expect(question.query).not.toContain(scenario.searchTruth.expectedSearchFixtureIds[0]);
			expect(question.query).not.toContain(scenario.expectations[0].evidence?.quote);
		} finally {
			rmSync(directory, { recursive: true, force: true });
		}
	});

	it("scores the saved membership separately from query relevance, and counts out-of-label returns", () => {
		const observation: RunObservation = {
			status: "complete",
			candidates: ["required", "decoy"],
			storedScope: { items: [{ fixtureId: "required" }, { fixtureId: "omitted" }] },
			search: {
				items: [{ fixtureId: "decoy" }, { fixtureId: "anchor" }, { fixtureId: "unknown" }, {}],
				scopeComplete: false,
			},
		};
		const performance = scoreCase(expected, observation, {
			expectedSearchFixtureIds: ["required"],
			excludedSearchFixtureIds: ["decoy", "omitted"],
			anchorFixtureId: "anchor",
		});
		expect(performance.candidateRecall).toMatchObject({ numerator: 2, denominator: 3 });
		expect(performance.candidateIncludedRecall).toMatchObject({ numerator: 1, denominator: 2 });
		expect(performance.storedScope.recall).toMatchObject({ numerator: 2, denominator: 2 });
		expect(performance.querySearch.recall).toMatchObject({ numerator: 0, denominator: 1 });
		expect(performance.querySearch.falseLinkRate).toMatchObject({ numerator: 1, denominator: 1 });
		expect(performance.querySearch).toMatchObject({
			excludedAnchorReturns: 1,
			excludedOutsideTruthReturns: 1,
			excludedUnmappedReturns: 1,
		});
	});

	it("rejects forbidden ranges and mismatched excerpt text, and requires evidence of excerpt enforcement", () => {
		const truth = loadEvaluationCorpus().cases.find((item) => item.caseId === "same_name-1")?.searchTruth.mixedChat;
		expect(truth).toBeDefined();
		if (truth === undefined) throw new Error("Missing mixed-chat truth");
		const item = (line: number, scopeApplied: "excerpt" | "resource" = "excerpt") => ({
			fixtureId: truth.fixtureId,
			scopeApplied,
			excerpts: [
				{ location: { viewId: truth.viewId, startLine: line, endLine: line }, text: truth.lines[line - 1] },
			],
		});
		expect(inspectMixedChat(truth, { items: [item(5)], scopeComplete: false })).toMatchObject({
			status: "passed",
			scopeComplete: false,
			scopeApplied: ["excerpt"],
		});
		expect(inspectMixedChat(truth, { items: [item(7)] })).toMatchObject({
			status: "failed",
			reason: "outside_allowed_messages",
		});
		expect(inspectMixedChat(truth, { items: [item(5, "resource")] })).toMatchObject({ status: "unavailable" });
		expect(inspectMixedChat(truth, { items: [] })).toMatchObject({ status: "unavailable" });
		const fabricated = item(5);
		fabricated.excerpts[0].text = "Incorrect rendered text";
		expect(inspectMixedChat(truth, { items: [fabricated] })).toMatchObject({
			status: "unavailable",
			reason: "excerpt_text_or_location_unverified",
		});
		fabricated.excerpts[0].text = truth.lines[6];
		expect(inspectMixedChat(truth, { items: [fabricated] })).toMatchObject({ status: "failed" });
	});
});
