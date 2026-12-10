import { readFileSync, rmSync, writeFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { createDefaultParserRegistry } from "../../../src/parser/defaults.ts";
import {
	createProjectRetrieval,
	DEFAULT_RETRIEVAL_TUNING,
	KAKAO_VIEW_ID,
} from "../../../src/project-relations/retrieval/index.ts";
import type {
	AutoDecision,
	Project,
	RelationType,
	Resource,
	ScopeEntry,
	ValidEvidence,
} from "../../../src/project-relations/types.ts";
import {
	createContentVersion,
	createContextVersion,
	createExcerptId,
} from "../../../src/project-relations/versions.ts";
import {
	FakeEngine,
	FakeRepository,
	fileHit,
	KAKAO_PC,
	KICKOFF_EML,
	makeWorkspace,
	mirrorOf,
	writeFixture,
} from "./fixtures.ts";

const parsers = createDefaultParserRegistry();

function decision(resource: Resource, relation: RelationType): AutoDecision {
	return {
		projectId: "proj-acme",
		resourceId: resource.resourceId,
		relation,
		modelConfidence: 0.8,
		evidence: [],
		validationStatus: "valid",
		contentVersion: resource.contentVersion,
		contextVersion: "ctx",
		judgedAt: "2026-12-10T00:00:00.000Z",
		model: { provider: "synthetic", modelId: "fixture" },
	};
}

function entry(resource: Resource, overrides: Partial<ScopeEntry> = {}): ScopeEntry {
	return {
		resource,
		decision: decision(resource, "member"),
		override: "auto",
		freshness: "current",
		included: true,
		inclusionSource: "automatic",
		reason: "fixture",
		permittedEvidence: [],
		...overrides,
	};
}

function evidence(resource: Resource, startLine: number, endLine: number, quote: string): ValidEvidence {
	return {
		excerptId: `ev-${startLine}`,
		quote,
		status: "valid",
		resourceId: resource.resourceId,
		contentVersion: resource.contentVersion,
		location: { viewId: KAKAO_VIEW_ID, startLine, endLine },
	};
}

async function setup() {
	const workspace = makeWorkspace();
	const repository = new FakeRepository();
	const retrieval = createProjectRetrieval({ engine: new FakeEngine([]), parsers });
	writeFixture(workspace, "kickoff.eml", KICKOFF_EML);
	const prepared = await retrieval.prepareAnchors(
		{ workspacePath: workspace, anchors: [{ sourceKind: "eml", locator: "kickoff.eml" }] },
		repository,
	);
	const draft = { label: "ACME 물류 대시보드", profile: { customer: "ACME 물류" } };
	const project: Project = {
		projectId: "proj-acme",
		...draft,
		anchors: prepared.anchors,
		contextVersion: createContextVersion({ ...draft, anchors: prepared.anchors }),
		createdAt: "2026-12-10T00:00:00.000Z",
		updatedAt: "2026-12-10T00:00:00.000Z",
	};
	repository.project = project;
	const add = async (name: string, content: string, sourceKind: Resource["sourceKind"] = "document") => {
		const path = writeFixture(workspace, name, content);
		return repository.registerResource({
			sourceKind,
			locator: path,
			contentVersion: createContentVersion(readFileSync(path)),
		});
	};
	return {
		workspace,
		repository,
		project,
		member: await add("member.md", "ACME 대시보드 지표 정의\n"),
		shared: await add("shared.md", "공통 디자인 가이드\n"),
		excluded: await add("excluded.md", "사용자가 제외한 메모\n"),
		stale: await add("stale.md", "내용이 바뀔 문서\n"),
		room: await add("room.txt", KAKAO_PC, "kakao_txt"),
	};
}

describe("searchProject", () => {
	it("previews the stored scope without searching when no query is given", async () => {
		const s = await setup();
		s.repository.scopeEntries = () => [
			entry(s.member),
			entry(s.excluded, { override: "exclude", included: false, inclusionSource: "none" }),
		];
		const engine = new FakeEngine([]);
		const result = await createProjectRetrieval({
			engine,
			parsers,
			mirrorIndex: mirrorOf(s.workspace),
		}).searchProject({ workspacePath: s.workspace, projectId: "proj-acme" }, s.repository);
		expect(engine.calls).toHaveLength(0);
		expect(result.stats).toMatchObject({ retrievalCalls: 0, modelCalls: 0 });
		expect(result.data.scopeComplete).toBe(true);
		expect(result.data.items.map((item) => [item.resource.resourceId, item.scopeApplied])).toEqual([
			[s.member.resourceId, "resource"],
		]);
		expect(result.data.excludedResourceIds).toEqual([s.excluded.resourceId]);
		const input = s.repository.scopeInputs[0]!;
		expect(input.contextVersion).toBe(s.project.contextVersion);
		expect(input.contextVerified).toBe(true);
		expect(input.observations.every((observation) => observation.status === "present")).toBe(true);
		const roomObservation = input.observations.find((observation) => observation.resourceId === s.room.resourceId)!;
		expect(roomObservation).toEqual({
			resourceId: s.room.resourceId,
			status: "present",
			contentVersion: s.room.contentVersion,
			viewIds: ["kakao:v1", "source-metadata:v1"],
		});
	});

	it("keeps only included resources from one global search and reports the post-filter limitation", async () => {
		const s = await setup();
		s.repository.scopeEntries = () => [
			entry(s.member),
			entry(s.shared, { decision: decision(s.shared, "shared_reference") }),
			entry(s.excluded, { override: "exclude", included: false, inclusionSource: "none" }),
			entry(s.stale, { freshness: "stale", override: "include", inclusionSource: "manual" }),
		];
		const engine = new FakeEngine([
			[
				fileHit(s.excluded.locator, "excluded.md:0", "사용자가 제외한 메모"),
				fileHit(s.shared.locator, "shared.md:0", "공통 디자인 가이드", 0.9),
				fileHit(s.member.locator, "member.md:0", "ACME 대시보드 지표 정의", 0.8),
				fileHit(s.stale.locator, "stale.md:0", "내용이 바뀔 문서", 0.7),
			],
		]);
		const result = await createProjectRetrieval({
			engine,
			parsers,
			mirrorIndex: mirrorOf(s.workspace),
		}).searchProject({ workspacePath: s.workspace, projectId: "proj-acme", query: "지표", topK: 2 }, s.repository);
		expect(engine.calls).toHaveLength(1);
		expect(engine.calls[0]!.options?.topK).toBe(DEFAULT_RETRIEVAL_TUNING.maxFetchDepth);
		expect(result.stats.retrievalCalls).toBe(1);
		expect(result.data.scopeComplete).toBe(false);
		expect(result.data.items.map((item) => [item.resource.resourceId, item.relation, item.score])).toEqual([
			[s.shared.resourceId, "shared_reference", 0.9],
			[s.member.resourceId, "member", 0.8],
		]);
		expect(result.data.items[0]!.excerpts.map((excerpt) => excerpt.text)).toEqual(["공통 디자인 가이드"]);
		expect(result.data.excludedResourceIds).toEqual([s.excluded.resourceId]);
		expect(result.data.staleResourceIds).toEqual([s.stale.resourceId]);
		expect(result.diagnostics.map((diagnostic) => diagnostic.code)).toContain("project-search-post-filtered");
	});

	it("observes changed anchors and missing files before resolving scope", async () => {
		const s = await setup();
		writeFileSync([...s.repository.resources.values()][0]!.locator, `${KICKOFF_EML}\r\n추가 줄\r\n`);
		rmSync(s.member.locator);
		await createProjectRetrieval({ engine: new FakeEngine([]), parsers }).searchProject(
			{ workspacePath: s.workspace, projectId: "proj-acme" },
			s.repository,
		);
		const input = s.repository.scopeInputs[0]!;
		expect(input.contextVersion).not.toBe(s.project.contextVersion);
		expect(input.contextVerified).toBe(true);
		const missing = input.observations.find((observation) => observation.resourceId === s.member.resourceId)!;
		expect(missing.status).toBe("missing");
		expect(missing.status !== "present" && missing.message).toContain(s.member.locator);
	});

	it("returns only chat messages that overlap permitted evidence, never the rest of the conversation", async () => {
		const s = await setup();
		s.repository.scopeEntries = () => [
			entry(s.room, { permittedEvidence: [evidence(s.room, 5, 5, "ACME-DASH-2026 착수합니다")] }),
		];
		const engine = new FakeEngine([
			[
				fileHit(s.room.locator, "room.txt:0", "[이준] [오전 9:12] 견적서_ACME_v2.pdf 확인했어요"),
				fileHit(s.room.locator, "room.txt:1", "[김민지] [오전 9:10] ACME-DASH-2026 착수합니다"),
				fileHit(s.room.locator, "room.txt:2", "[김민지] [오후 4:40] 다른 건 BETA-CRM-07 일정 공유드려요"),
			],
		]);
		const result = await createProjectRetrieval({
			engine,
			parsers,
			mirrorIndex: mirrorOf(s.workspace),
		}).searchProject({ workspacePath: s.workspace, projectId: "proj-acme", query: "착수" }, s.repository);
		const item = result.data.items[0]!;
		expect(item.scopeApplied).toBe("excerpt");
		expect(item.excerpts.map((excerpt) => [excerpt.location.startLine, excerpt.location.endLine])).toEqual([[5, 5]]);
		expect(result.data.scopeComplete).toBe(false);
	});

	it("drops a chat whose hits all fall outside permitted evidence instead of widening the scope", async () => {
		const s = await setup();
		s.repository.scopeEntries = () => [
			entry(s.room, { permittedEvidence: [evidence(s.room, 5, 5, "ACME-DASH-2026 착수합니다")] }),
		];
		const engine = new FakeEngine([
			[fileHit(s.room.locator, "room.txt:0", "[이준] [오전 9:12] 견적서_ACME_v2.pdf 확인했어요")],
		]);
		const result = await createProjectRetrieval({
			engine,
			parsers,
			mirrorIndex: mirrorOf(s.workspace),
		}).searchProject({ workspacePath: s.workspace, projectId: "proj-acme", query: "견적" }, s.repository);
		expect(result.data.items).toEqual([]);
	});

	it("returns a changed, manually included resource with its observed version and keeps it stale", async () => {
		const s = await setup();
		const registeredVersion = s.stale.contentVersion;
		writeFileSync(s.stale.locator, "바뀐 본문 지표\n");
		const observedVersion = createContentVersion(readFileSync(s.stale.locator));
		const stored = decision(s.stale, "member");
		s.repository.scopeEntries = () => [
			entry(s.stale, { decision: stored, freshness: "stale", override: "include", inclusionSource: "manual" }),
		];
		const engine = new FakeEngine([[fileHit(s.stale.locator, "stale.md:0", "바뀐 본문 지표")]]);
		const retrieval = createProjectRetrieval({ engine, parsers, mirrorIndex: mirrorOf(s.workspace) });
		const result = await retrieval.searchProject(
			{ workspacePath: s.workspace, projectId: "proj-acme", query: "지표" },
			s.repository,
		);
		const item = result.data.items[0]!;
		expect(observedVersion).not.toBe(registeredVersion);
		expect(item.resource).toEqual({ ...s.stale, contentVersion: observedVersion });
		expect(item).toMatchObject({ relation: "member", override: "include", freshness: "stale", evidence: [] });
		expect(item.excerpts.map((excerpt) => excerpt.text)).toEqual(["바뀐 본문 지표"]);
		for (const excerpt of item.excerpts) {
			const { excerptId, ...body } = excerpt;
			expect(body.contentVersion).toBe(observedVersion);
			expect(createExcerptId(body)).toBe(excerptId);
		}
		expect(result.data.staleResourceIds).toEqual([s.stale.resourceId]);
		expect(result.diagnostics.find((diagnostic) => diagnostic.code === "resource-content-changed")?.resourceId).toBe(
			s.stale.resourceId,
		);
		const preview = await retrieval.searchProject(
			{ workspacePath: s.workspace, projectId: "proj-acme" },
			s.repository,
		);
		expect(preview.data.items[0]!.resource.contentVersion).toBe(observedVersion);
	});

	it("keeps another project's message out even when it was sent minutes after the permitted one", async () => {
		const s = await setup();
		const chat = [
			"혼합방 님과 카카오톡 대화",
			"",
			"--------------- 2026년 3월 2일 월요일 ---------------",
			"[김민지] [오전 9:10] ACME-DASH-2026 화면 시안 공유합니다",
			"첨부는 오후에 드릴게요",
			"[박서준] [오전 9:12] BETA-CRM-07 계약서 검토 부탁드립니다",
			"[김민지] [오전 9:13] BETA-CRM-07 시안도 같이 볼게요",
			"",
		].join("\n");
		const mixed = await s.repository.registerResource({
			sourceKind: "kakao_txt",
			locator: writeFixture(s.workspace, "mixed.txt", chat),
			contentVersion: createContentVersion(new TextEncoder().encode(chat)),
		});
		s.repository.scopeEntries = () => [
			entry(mixed, { permittedEvidence: [evidence(mixed, 4, 4, "ACME-DASH-2026 화면 시안 공유합니다")] }),
		];
		const engine = new FakeEngine([
			[
				fileHit(mixed.locator, "mixed.txt:0", "[박서준] [오전 9:12] BETA-CRM-07 계약서 검토 부탁드립니다"),
				fileHit(mixed.locator, "mixed.txt:1", "[김민지] [오전 9:10] ACME-DASH-2026 화면 시안 공유합니다"),
				fileHit(mixed.locator, "mixed.txt:2", "[김민지] [오전 9:13] BETA-CRM-07 시안도 같이 볼게요"),
			],
		]);
		const result = await createProjectRetrieval({
			engine,
			parsers,
			mirrorIndex: mirrorOf(s.workspace),
		}).searchProject({ workspacePath: s.workspace, projectId: "proj-acme", query: "시안" }, s.repository);
		const item = result.data.items[0]!;
		expect(item.scopeApplied).toBe("excerpt");
		expect(item.excerpts.map((excerpt) => [excerpt.location.startLine, excerpt.location.endLine])).toEqual([[4, 5]]);
		expect(item.excerpts.some((excerpt) => excerpt.text.includes("BETA-CRM-07"))).toBe(false);
	});

	it("falls back to resource scope for a chat without current evidence and says so", async () => {
		const s = await setup();
		s.repository.scopeEntries = () => [entry(s.room, { override: "include", inclusionSource: "manual" })];
		const engine = new FakeEngine([
			[fileHit(s.room.locator, "room.txt:1", "[김민지] [오후 4:40] 다른 건 BETA-CRM-07 일정 공유드려요")],
		]);
		const result = await createProjectRetrieval({
			engine,
			parsers,
			mirrorIndex: mirrorOf(s.workspace),
		}).searchProject({ workspacePath: s.workspace, projectId: "proj-acme", query: "일정" }, s.repository);
		expect(result.data.items[0]!.scopeApplied).toBe("resource");
		expect(result.data.items[0]!.excerpts.map((excerpt) => excerpt.location.startLine)).toEqual([8]);
		expect(
			result.diagnostics.find((diagnostic) => diagnostic.code === "project-scope-resource-only")?.resourceId,
		).toBe(s.room.resourceId);
	});

	it("marks the context unverified when an anchor cannot be observed", async () => {
		const s = await setup();
		rmSync([...s.repository.resources.values()][0]!.locator);
		const result = await createProjectRetrieval({ engine: new FakeEngine([]), parsers }).searchProject(
			{ workspacePath: s.workspace, projectId: "proj-acme" },
			s.repository,
		);
		const input = s.repository.scopeInputs[0]!;
		expect(input.contextVerified).toBe(false);
		expect(input.contextVersion).toBe(s.project.contextVersion);
		expect(result.diagnostics.map((diagnostic) => diagnostic.code)).toContain("relations-context-unverified");
	});
});

describe("observeResources", () => {
	it("reports current hashes, available views, and missing files without registering anything", async () => {
		const s = await setup();
		const unparsed = writeFixture(s.workspace, "blob.unknownext", "binary-ish");
		const blob = await s.repository.registerResource({
			sourceKind: "document",
			locator: unparsed,
			contentVersion: createContentVersion(readFileSync(unparsed)),
		});
		rmSync(s.shared.locator);
		const registeredBefore = s.repository.registered.length;
		const observations = await createProjectRetrieval({ engine: new FakeEngine([]), parsers }).observeResources({
			workspacePath: s.workspace,
			resources: [s.member, s.room, s.shared, blob],
		});
		expect(observations.map((observation) => [observation.resourceId, observation.status])).toEqual([
			[s.member.resourceId, "present"],
			[s.room.resourceId, "present"],
			[s.shared.resourceId, "missing"],
			[blob.resourceId, "present"],
		]);
		const [member, room, , unknown] = observations;
		expect(member).toMatchObject({
			contentVersion: s.member.contentVersion,
			viewIds: ["document:v1", "source-metadata:v1"],
		});
		expect(room).toMatchObject({ viewIds: ["kakao:v1", "source-metadata:v1"] });
		expect(unknown).toMatchObject({ viewIds: ["source-metadata:v1"] });
		expect(s.repository.registered.length).toBe(registeredBefore);
	});
});
