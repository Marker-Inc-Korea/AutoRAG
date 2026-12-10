import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { createDefaultParserRegistry } from "../../../src/parser/defaults.ts";
import {
	createProjectRetrieval,
	DOCUMENT_VIEW_ID,
	EML_VIEW_ID,
	KAKAO_VIEW_ID,
} from "../../../src/project-relations/retrieval/index.ts";
import { createContentVersion, createExcerptId } from "../../../src/project-relations/versions.ts";
import { FakeEngine, FakeRepository, KAKAO_PC, makeWorkspace, writeFixture } from "./fixtures.ts";

const parsers = createDefaultParserRegistry();

describe("prepareAnchors", () => {
	it("registers the lexical workspace path and the raw-byte content version", async () => {
		const workspace = makeWorkspace();
		writeFixture(workspace, "room.txt", KAKAO_PC);
		const repository = new FakeRepository();
		const prepared = await createProjectRetrieval({ engine: new FakeEngine([]), parsers }).prepareAnchors(
			{ workspacePath: workspace, anchors: [{ sourceKind: "kakao_txt", locator: "./room.txt" }] },
			repository,
		);
		const locator = join(workspace, "room.txt");
		expect(repository.registered).toEqual([
			{ sourceKind: "kakao_txt", locator, contentVersion: createContentVersion(readFileSync(locator)) },
		]);
		expect(prepared.anchors[0]!.contentVersion).toMatch(/^[0-9a-f]{64}$/);
	});

	it("rejects a selection made against a different readable view", async () => {
		const workspace = makeWorkspace();
		writeFixture(workspace, "room.txt", KAKAO_PC);
		await expect(
			createProjectRetrieval({ engine: new FakeEngine([]), parsers }).prepareAnchors(
				{
					workspacePath: workspace,
					anchors: [
						{
							sourceKind: "kakao_txt",
							locator: "room.txt",
							selection: { viewId: EML_VIEW_ID, startLine: 1, endLine: 2 },
						},
					],
				},
				new FakeRepository(),
			),
		).rejects.toThrow("kakao:v1");
	});

	it("propagates a missing anchor file with its path", async () => {
		const workspace = makeWorkspace();
		await expect(
			createProjectRetrieval({ engine: new FakeEngine([]), parsers }).prepareAnchors(
				{ workspacePath: workspace, anchors: [{ sourceKind: "document", locator: "nope.md" }] },
				new FakeRepository(),
			),
		).rejects.toThrow(join(workspace, "nope.md"));
	});

	it("clips a selection inside a multi-line chat message and keeps only clues quoted in the clipped text", async () => {
		const workspace = makeWorkspace();
		writeFixture(workspace, "room.txt", KAKAO_PC);
		const retrieval = createProjectRetrieval({ engine: new FakeEngine([]), parsers });
		const prepare = (startLine: number, endLine: number) =>
			retrieval.prepareAnchors(
				{
					workspacePath: workspace,
					anchors: [
						{
							sourceKind: "kakao_txt",
							locator: "room.txt",
							selection: { viewId: KAKAO_VIEW_ID, startLine, endLine },
						},
					],
				},
				new FakeRepository(),
			);
		const lines = KAKAO_PC.split("\n");

		const first = await prepare(6, 6);
		const content = first.excerpts.filter((excerpt) => excerpt.location.viewId === KAKAO_VIEW_ID);
		expect(content.map((excerpt) => [excerpt.location.startLine, excerpt.location.endLine, excerpt.text])).toEqual([
			[6, 6, lines[5]],
		]);
		const { excerptId, ...body } = content[0]!;
		expect(createExcerptId(body)).toBe(excerptId);
		const contentClues = first.clues.filter((item) => item.excerptId === excerptId);
		expect(contentClues.map((item) => [item.kind, item.value])).toEqual([
			["participant", "이준"],
			["file_reference", "견적서_ACME_v2.pdf"],
		]);

		const second = await prepare(7, 7);
		const continuation = second.excerpts.filter((excerpt) => excerpt.location.viewId === KAKAO_VIEW_ID);
		expect(continuation.map((excerpt) => excerpt.text)).toEqual([lines[6]]);
		expect(second.clues.filter((item) => item.origin === "content")).toEqual([]);
		for (const prepared of [first, second]) {
			const ids = new Set(prepared.excerpts.map((excerpt) => excerpt.excerptId));
			for (const item of prepared.clues) expect(ids.has(item.excerptId)).toBe(true);
		}
	});

	it("clips a document paragraph to the selected line", async () => {
		const workspace = makeWorkspace();
		writeFixture(
			workspace,
			"spec.md",
			["# 요구사항 정의", "", "프로젝트: 물류 대시보드", "식별자 ACME-DASH-2026", ""].join("\n"),
		);
		const prepared = await createProjectRetrieval({ engine: new FakeEngine([]), parsers }).prepareAnchors(
			{
				workspacePath: workspace,
				anchors: [
					{
						sourceKind: "document",
						locator: "spec.md",
						selection: { viewId: DOCUMENT_VIEW_ID, startLine: 4, endLine: 4 },
					},
				],
			},
			new FakeRepository(),
		);
		const content = prepared.excerpts.filter((excerpt) => excerpt.location.viewId === DOCUMENT_VIEW_ID);
		expect(content.map((excerpt) => [excerpt.location.startLine, excerpt.location.endLine, excerpt.text])).toEqual([
			[4, 4, "식별자 ACME-DASH-2026"],
		]);
		expect(prepared.clues.filter((item) => item.origin === "content").map((item) => [item.kind, item.value])).toEqual(
			[["identifier", "ACME-DASH-2026"]],
		);
	});

	it("rejects an inverted selection range before registering anything", async () => {
		const workspace = makeWorkspace();
		writeFixture(workspace, "room.txt", KAKAO_PC);
		const repository = new FakeRepository();
		await expect(
			createProjectRetrieval({ engine: new FakeEngine([]), parsers }).prepareAnchors(
				{
					workspacePath: workspace,
					anchors: [
						{
							sourceKind: "kakao_txt",
							locator: "room.txt",
							selection: { viewId: KAKAO_VIEW_ID, startLine: 7, endLine: 5 },
						},
					],
				},
				repository,
			),
		).rejects.toThrow();
		expect(repository.registered).toEqual([]);
	});

	it("rejects an empty anchor list before registering anything", async () => {
		const repository = new FakeRepository();
		await expect(
			createProjectRetrieval({ engine: new FakeEngine([]), parsers }).prepareAnchors(
				{ workspacePath: makeWorkspace(), anchors: [] },
				repository,
			),
		).rejects.toThrow();
		expect(repository.registered).toEqual([]);
	});
});
