import { mkdirSync, symlinkSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { createDefaultParserRegistry } from "../../../src/parser/defaults.ts";
import { createProjectRetrieval } from "../../../src/project-relations/retrieval/index.ts";
import type { Project } from "../../../src/project-relations/types.ts";
import { createContextVersion } from "../../../src/project-relations/versions.ts";
import {
	datasourceHit,
	FakeEngine,
	FakeRepository,
	fileHit,
	KICKOFF_EML,
	makeWorkspace,
	mirrorOf,
	REPLY_EML,
	writeFixture,
} from "./fixtures.ts";

const parsers = createDefaultParserRegistry();

async function setup() {
	const workspace = makeWorkspace();
	const anchor = writeFixture(workspace, "kickoff.eml", KICKOFF_EML);
	const reply = writeFixture(workspace, "reply.eml", REPLY_EML);
	const requirements = writeFixture(
		workspace,
		"requirements.md",
		["# 요구사항", "", "물류 대시보드 화면 요구사항 정리", "", "배송 추적 지표 정의", ""].join("\n"),
	);
	const other = writeFixture(workspace, "other.md", "다른 고객 BETA-CRM-07 회의록\n");
	const schedule = writeFixture(workspace, "schedule.md", "견적서_ACME_v2.pdf 기준 일정 정리\n");
	const repository = new FakeRepository();
	const setupRetrieval = createProjectRetrieval({ engine: new FakeEngine([]), parsers });
	const prepared = await setupRetrieval.prepareAnchors(
		{ workspacePath: workspace, anchors: [{ sourceKind: "eml", locator: "kickoff.eml" }] },
		repository,
	);
	const draft = { label: "ACME 물류 대시보드", profile: { customer: "ACME 물류", identifiers: ["ACME-DASH-2026"] } };
	const project: Project = {
		projectId: "proj-acme",
		...draft,
		anchors: prepared.anchors,
		contextVersion: createContextVersion({ ...draft, anchors: prepared.anchors }),
		createdAt: "2026-12-10T00:00:00.000Z",
		updatedAt: "2026-12-10T00:00:00.000Z",
	};
	repository.project = project;
	return { workspace, anchor, reply, requirements, other, schedule, repository, project };
}

describe("collectProjectCandidates", () => {
	it("groups chunks by resource, skips anchors and datasource ids, and traces the one additional search", async () => {
		const s = await setup();
		const engine = new FakeEngine([
			[
				fileHit(s.requirements, "requirements.md:0", "물류 대시보드 화면 요구사항 정리"),
				fileHit(s.anchor, "kickoff.eml:0", "안녕하세요."),
				fileHit(s.requirements, "requirements.md:1", "배송 추적 지표 정의"),
				datasourceHit("/mailcrawl/main/chunks/9", "외부 메일"),
				fileHit(s.reply, "reply.eml:0", "검토 후 회신드립니다."),
			],
			[fileHit(s.schedule, "schedule.md:0", "견적서_ACME_v2.pdf 기준 일정 정리")],
		]);
		const batch = await createProjectRetrieval({
			engine,
			parsers,
			mirrorIndex: mirrorOf(s.workspace),
		}).collectProjectCandidates(
			{ workspacePath: s.workspace, project: s.project, limits: { maxCandidates: 10, maxAdditionalSearches: 1 } },
			s.repository,
		);

		expect(batch.retrievalCalls).toBe(2);
		expect(engine.calls.map((call) => call.query)[0]).toBe("ACME 물류 대시보드 ACME 물류 ACME-DASH-2026");
		expect(batch.truncated).toBe(false);
		expect(batch.candidates.map((candidate) => candidate.resource.locator)).toEqual([
			s.requirements,
			s.reply,
			s.schedule,
		]);
		expect(batch.anchors).toEqual(s.project.anchors);
		expect(batch.anchorExcerpts.length).toBeGreaterThan(0);

		const requirements = batch.candidates[0]!;
		const texts = requirements.excerpts.map((excerpt) => excerpt.text);
		expect(texts).toContain("물류 대시보드 화면 요구사항 정리");
		expect(texts).toContain("배송 추적 지표 정의");
		for (const candidate of batch.candidates) {
			const ids = new Set(candidate.excerpts.map((excerpt) => excerpt.excerptId));
			for (const item of candidate.clues) expect(ids.has(item.excerptId)).toBe(true);
			expect(candidate.excerpts.every((excerpt) => excerpt.resourceId === candidate.resource.resourceId)).toBe(true);
		}

		const queries = batch.diagnostics
			.filter((diagnostic) => diagnostic.code === "retrieval-query")
			.map((diagnostic) => JSON.parse(diagnostic.message));
		expect(queries.map((query) => query.stage)).toEqual(["initial", "additional"]);
		expect(queries[0].sources).toEqual([{ origin: "project-profile", fields: ["label", "customer", "identifiers"] }]);
		const additional = queries[1];
		expect(additional.query).toBe(engine.calls[1]!.query);
		const observed = [...batch.anchorClues, ...batch.candidates.flatMap((candidate) => candidate.clues)];
		for (const source of additional.sources) {
			expect(["attachment_name", "file_reference", "identifier"]).toContain(source.kind);
			expect(additional.query).toContain(source.value);
			expect(observed.some((item) => item.excerptId === source.excerptId && item.value === source.value)).toBe(true);
		}
		expect(s.repository.registered.map((input) => input.locator)).toEqual([
			s.anchor,
			s.anchor,
			s.requirements,
			s.reply,
			s.schedule,
		]);
	});

	it("uses the user question as the initial query", async () => {
		const s = await setup();
		const engine = new FakeEngine([[]]);
		await createProjectRetrieval({ engine, parsers, mirrorIndex: mirrorOf(s.workspace) }).collectProjectCandidates(
			{
				workspacePath: s.workspace,
				project: s.project,
				query: "배송 지표",
				limits: { maxCandidates: 10, maxAdditionalSearches: 0 },
			},
			s.repository,
		);
		expect(engine.calls.map((call) => call.query)).toEqual(["배송 지표"]);
	});

	it("caps resources, reports truncation, and never runs more than one additional search", async () => {
		const s = await setup();
		const engine = new FakeEngine([
			[
				fileHit(s.requirements, "requirements.md:0", "물류 대시보드 화면 요구사항 정리"),
				fileHit(s.reply, "reply.eml:0", "검토 후 회신드립니다."),
				fileHit(s.other, "other.md:0", "다른 고객 BETA-CRM-07 회의록"),
			],
			[fileHit(s.schedule, "schedule.md:0", "견적서_ACME_v2.pdf 기준 일정 정리")],
			[],
		]);
		const batch = await createProjectRetrieval({
			engine,
			parsers,
			mirrorIndex: mirrorOf(s.workspace),
		}).collectProjectCandidates(
			{ workspacePath: s.workspace, project: s.project, limits: { maxCandidates: 2, maxAdditionalSearches: 5 } },
			s.repository,
		);
		expect(engine.calls).toHaveLength(2);
		expect(engine.calls[0]!.options?.topK).toBe(10);
		expect(batch.candidates.map((candidate) => candidate.resource.locator)).toEqual([s.requirements, s.reply]);
		expect(batch.truncated).toBe(true);
		expect(batch.diagnostics.map((diagnostic) => diagnostic.code)).toContain("additional-search-limit-capped");
	});

	it("runs only the initial search when additional searches are disabled", async () => {
		const s = await setup();
		const engine = new FakeEngine([[fileHit(s.schedule, "schedule.md:0", "견적서_ACME_v2.pdf 기준 일정 정리")], []]);
		const batch = await createProjectRetrieval({
			engine,
			parsers,
			mirrorIndex: mirrorOf(s.workspace),
		}).collectProjectCandidates(
			{ workspacePath: s.workspace, project: s.project, limits: { maxCandidates: 10, maxAdditionalSearches: 0 } },
			s.repository,
		);
		expect(engine.calls).toHaveLength(1);
		expect(batch.retrievalCalls).toBe(1);
	});

	it("reports an unreadable candidate verbatim and keeps the rest", async () => {
		const s = await setup();
		const missing = join(s.workspace, "gone.md");
		const engine = new FakeEngine([
			[fileHit(missing, "gone.md:0", "사라진 문서"), fileHit(s.other, "other.md:0", "다른 고객 BETA-CRM-07 회의록")],
		]);
		const batch = await createProjectRetrieval({
			engine,
			parsers,
			mirrorIndex: mirrorOf(s.workspace, ["gone.md"]),
		}).collectProjectCandidates(
			{ workspacePath: s.workspace, project: s.project, limits: { maxCandidates: 10, maxAdditionalSearches: 0 } },
			s.repository,
		);
		expect(batch.candidates.map((candidate) => candidate.resource.locator)).toEqual([s.other]);
		const failure = batch.diagnostics.find((diagnostic) => diagnostic.code === "candidate-read-failed")!;
		expect(failure.severity).toBe("error");
		expect(failure.message).toContain("ENOENT");
		expect(failure.message).toContain(missing);
	});

	it("reports hits without a persisted mirror mapping instead of guessing a path", async () => {
		const s = await setup();
		const engine = new FakeEngine([[fileHit(s.other, "elsewhere.md:0", "다른 고객 BETA-CRM-07 회의록")]]);
		const batch = await createProjectRetrieval({
			engine,
			parsers,
			mirrorIndex: mirrorOf(s.workspace),
		}).collectProjectCandidates(
			{ workspacePath: s.workspace, project: s.project, limits: { maxCandidates: 10, maxAdditionalSearches: 0 } },
			s.repository,
		);
		expect(batch.candidates).toEqual([]);
		const missing = batch.diagnostics.find((diagnostic) => diagnostic.code === "mirror-mapping-missing")!;
		expect(missing.message).toContain("/corpus/elsewhere.md");
	});

	it("surfaces a mirror index failure verbatim", async () => {
		const s = await setup();
		const engine = new FakeEngine([[fileHit(s.other, "other.md:0", "다른 고객 BETA-CRM-07 회의록")]]);
		const batch = await createProjectRetrieval({
			engine,
			parsers,
			mirrorIndex: () => {
				throw new Error("minsync binary missing at /fixture/bin/minsync");
			},
		}).collectProjectCandidates(
			{ workspacePath: s.workspace, project: s.project, limits: { maxCandidates: 10, maxAdditionalSearches: 0 } },
			s.repository,
		);
		expect(batch.candidates).toEqual([]);
		const failure = batch.diagnostics.find((diagnostic) => diagnostic.code === "mirror-index-unavailable")!;
		expect(failure.severity).toBe("error");
		expect(failure.message).toContain("/fixture/bin/minsync");
	});

	it("resolves a unique alias to the registered resource without rewriting its locator", async () => {
		const s = await setup();
		mkdirSync(join(s.workspace, "links"));
		const alias = join(s.workspace, "links", "spec-link.md");
		symlinkSync(s.requirements, alias);
		const existing = await s.repository.registerResource({
			sourceKind: "document",
			locator: alias,
			contentVersion: "0".repeat(64),
		});
		const engine = new FakeEngine([
			[fileHit(s.requirements, "requirements.md:0", "물류 대시보드 화면 요구사항 정리")],
		]);
		const batch = await createProjectRetrieval({
			engine,
			parsers,
			mirrorIndex: mirrorOf(s.workspace),
		}).collectProjectCandidates(
			{ workspacePath: s.workspace, project: s.project, limits: { maxCandidates: 10, maxAdditionalSearches: 0 } },
			s.repository,
		);
		expect(batch.candidates.map((candidate) => [candidate.resource.resourceId, candidate.resource.locator])).toEqual([
			[existing.resourceId, alias],
		]);
	});

	it("refuses to choose between several registered aliases", async () => {
		const s = await setup();
		mkdirSync(join(s.workspace, "links"));
		for (const name of ["a.md", "b.md"]) {
			const alias = join(s.workspace, "links", name);
			symlinkSync(s.requirements, alias);
			await s.repository.registerResource({
				sourceKind: "document",
				locator: alias,
				contentVersion: "0".repeat(64),
			});
		}
		const engine = new FakeEngine([
			[fileHit(s.requirements, "requirements.md:0", "물류 대시보드 화면 요구사항 정리")],
		]);
		const batch = await createProjectRetrieval({
			engine,
			parsers,
			mirrorIndex: mirrorOf(s.workspace),
		}).collectProjectCandidates(
			{ workspacePath: s.workspace, project: s.project, limits: { maxCandidates: 10, maxAdditionalSearches: 0 } },
			s.repository,
		);
		expect(batch.candidates).toEqual([]);
		expect(batch.diagnostics.map((diagnostic) => diagnostic.code)).toContain("resource-alias-ambiguous");
	});

	it("uses injected tuning for fetch depth and additional query size, and rejects invalid values", async () => {
		const s = await setup();
		const engine = new FakeEngine([
			[fileHit(s.requirements, "requirements.md:0", "물류 대시보드 화면 요구사항 정리")],
			[],
		]);
		const batch = await createProjectRetrieval({
			engine,
			parsers,
			mirrorIndex: mirrorOf(s.workspace),
			tuning: { chunksPerCandidate: 2, maxFetchDepth: 7, maxAdditionalQueryTerms: 1 },
		}).collectProjectCandidates(
			{ workspacePath: s.workspace, project: s.project, limits: { maxCandidates: 10, maxAdditionalSearches: 1 } },
			s.repository,
		);
		expect(engine.calls.map((call) => call.options?.topK)).toEqual([7, 7]);
		const additional = batch.diagnostics
			.filter((diagnostic) => diagnostic.code === "retrieval-query")
			.map((diagnostic) => JSON.parse(diagnostic.message))
			.find((query) => query.stage === "additional");
		expect(additional.sources).toHaveLength(1);

		await expect(
			createProjectRetrieval({
				engine: new FakeEngine([]),
				parsers,
				tuning: { hitProbeChars: 0 },
			}).collectProjectCandidates(
				{ workspacePath: s.workspace, project: s.project, limits: { maxCandidates: 10, maxAdditionalSearches: 0 } },
				s.repository,
			),
		).rejects.toThrow("hitProbeChars");
	});
});
