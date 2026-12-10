import { readFileSync } from "node:fs";
import { basename } from "node:path";
import { describe, expect, it } from "vitest";
import { createDefaultParserRegistry } from "../../../src/parser/defaults.ts";
import { renderEmlView } from "../../../src/project-relations/retrieval/eml-view.ts";
import {
	createProjectRetrieval,
	DOCUMENT_VIEW_ID,
	EML_VIEW_ID,
	KAKAO_VIEW_ID,
	METADATA_VIEW_ID,
	parseKakaoExport,
} from "../../../src/project-relations/retrieval/index.ts";
import { matchLine } from "../../../src/project-relations/retrieval/patterns.ts";
import type { Clue, PreparedAnchors } from "../../../src/project-relations/types.ts";
import { createContentVersion, createExcerptId } from "../../../src/project-relations/versions.ts";
import {
	FakeEngine,
	FakeRepository,
	KAKAO_MOBILE,
	KAKAO_PC,
	KICKOFF_EML,
	makeWorkspace,
	REPLY_EML,
	writeFixture,
} from "./fixtures.ts";

const parsers = createDefaultParserRegistry();

function retrieval() {
	return createProjectRetrieval({ engine: new FakeEngine([]), parsers });
}

function values(prepared: PreparedAnchors, kind: Clue["kind"]): string[] {
	return prepared.clues.filter((item) => item.kind === kind).map((item) => item.value);
}

function expectTraceable(prepared: PreparedAnchors, view: (viewId: string) => readonly string[] | undefined): void {
	const byId = new Map(prepared.excerpts.map((excerpt) => [excerpt.excerptId, excerpt]));
	for (const excerpt of prepared.excerpts) {
		const { excerptId, ...body } = excerpt;
		expect(createExcerptId(body)).toBe(excerptId);
		const lines = view(excerpt.location.viewId);
		if (lines !== undefined) {
			expect(lines.slice(excerpt.location.startLine - 1, excerpt.location.endLine).join("\n")).toBe(excerpt.text);
		}
	}
	for (const item of prepared.clues) {
		const excerpt = byId.get(item.excerptId);
		expect(excerpt, `${item.kind}:${item.value}`).toBeDefined();
		expect(excerpt!.text.includes(item.quote), `${item.kind}:${item.quote}`).toBe(true);
	}
}

describe("eml:v1 readable view", () => {
	it("traces decoded headers, nested and encoded attachment names, thread ids, and body clues", async () => {
		const workspace = makeWorkspace();
		const path = writeFixture(workspace, "kickoff.eml", KICKOFF_EML);
		const repository = new FakeRepository();
		const prepared = await retrieval().prepareAnchors(
			{ workspacePath: workspace, anchors: [{ sourceKind: "eml", locator: "kickoff.eml" }] },
			repository,
		);
		const view = (await renderEmlView(readFileSync(path))).lines;

		expect(prepared.anchors[0]).toMatchObject({
			viewId: EML_VIEW_ID,
			contentVersion: createContentVersion(readFileSync(path)),
		});
		expect(view.slice(0, 8)).toEqual([
			"Subject: [ACME] 물류 대시보드 착수 ACME-DASH-2026",
			'From: "Kim Minji" <minji@acme.example>',
			'To: "Lee Jun" <jun@studio.example>',
			"Date: 2026-03-02T00:00:00.000Z",
			"Message-ID: <kickoff-001@acme.example>",
			"Attachment: 견적서_ACME_v2.pdf",
			"Attachment: 일정표.docx",
			"",
		]);
		expect(values(prepared, "thread_id")).toEqual(["<kickoff-001@acme.example>"]);
		expect(values(prepared, "subject")).toEqual(["[ACME] 물류 대시보드 착수 ACME-DASH-2026"]);
		expect(values(prepared, "sender")).toEqual(["minji@acme.example"]);
		expect(values(prepared, "recipient")).toEqual(["jun@studio.example"]);
		expect(values(prepared, "date")).toEqual(["2026-03-02T00:00:00.000Z"]);
		expect(values(prepared, "participant")).toEqual([]);
		expect(values(prepared, "domain")).toEqual(["acme.example", "studio.example"]);
		expect(values(prepared, "attachment_name")).toEqual(["견적서_ACME_v2.pdf", "일정표.docx"]);
		expect(values(prepared, "identifier")).toContain("ACME-DASH-2026");
		expect(values(prepared, "customer")).toEqual(["ACME 물류"]);
		expect(values(prepared, "period")).toContain("2026-03-02 ~ 2026-04-30");
		expect(values(prepared, "file_reference")).toContain("요구사항정의서_v1.docx");
		expect(values(prepared, "path")).toEqual([path]);
		expect(values(prepared, "file_name")).toEqual(["kickoff.eml"]);
		const metadataLines = [`locator: ${path}`, `fileName: ${basename(path)}`];
		const metadata = prepared.excerpts.find((excerpt) => excerpt.location.viewId === METADATA_VIEW_ID)!;
		expect(metadata.location).toEqual({ viewId: METADATA_VIEW_ID, startLine: 1, endLine: 2 });
		for (const item of prepared.clues) {
			const fromMetadata = item.excerptId === metadata.excerptId;
			expect(item.origin, `${item.kind}:${item.value}`).toBe(fromMetadata ? "metadata" : "content");
		}
		expectTraceable(prepared, (viewId) =>
			viewId === EML_VIEW_ID ? view : viewId === METADATA_VIEW_ID ? metadataLines : undefined,
		);
	});

	it("emits In-Reply-To and References as thread ids", async () => {
		const workspace = makeWorkspace();
		writeFixture(workspace, "reply.eml", REPLY_EML);
		const prepared = await retrieval().prepareAnchors(
			{ workspacePath: workspace, anchors: [{ sourceKind: "eml", locator: "reply.eml" }] },
			new FakeRepository(),
		);
		expect(values(prepared, "thread_id")).toEqual([
			"<reply-002@studio.example>",
			"<kickoff-001@acme.example>",
			"<kickoff-001@acme.example>",
		]);
		const quotes = prepared.clues.filter((item) => item.kind === "thread_id").map((item) => item.excerptId);
		expect(new Set(quotes).size).toBe(3);
	});
});

describe("kakao:v1 readable view", () => {
	it("parses PC exports per message and keeps continuation lines with their message", () => {
		const parsed = parseKakaoExport(KAKAO_PC.split("\n"));
		expect(parsed.format).toBe("pc");
		expect(parsed.roomName).toEqual({ value: "ACME 협업방", line: 1 });
		expect(
			parsed.messages.map((message) => [message.sender, message.sentAt, message.startLine, message.endLine]),
		).toEqual([
			["김민지", "2026-03-02T09:10", 5, 5],
			["이준", "2026-03-02T09:12", 6, 7],
			["김민지", "2026-03-02T16:40", 8, 8],
			["이준", "2026-03-03T13:05", 10, 10],
		]);
	});

	it("parses mobile exports and skips system lines", () => {
		const parsed = parseKakaoExport(KAKAO_MOBILE.split("\n"));
		expect(parsed.format).toBe("mobile");
		expect(parsed.messages.map((message) => [message.sender, message.sentAt, message.startLine])).toEqual([
			["김민지", "2026-03-02T09:10", 1],
			["이준", "2026-03-02T14:00", 3],
		]);
	});

	it("limits anchor clues to the selected range and never infers a room from the file name", async () => {
		const workspace = makeWorkspace();
		writeFixture(workspace, "ACME-현장방.txt", KAKAO_MOBILE);
		const room = writeFixture(workspace, "room.txt", KAKAO_PC);
		const prepared = await retrieval().prepareAnchors(
			{
				workspacePath: workspace,
				anchors: [
					{
						sourceKind: "kakao_txt",
						locator: "room.txt",
						selection: { viewId: KAKAO_VIEW_ID, startLine: 5, endLine: 7 },
					},
					{ sourceKind: "kakao_txt", locator: "ACME-현장방.txt" },
				],
			},
			new FakeRepository(),
		);
		expect(values(prepared, "room_name")).toEqual([]);
		expect(values(prepared, "identifier")).toEqual(["ACME-DASH-2026"]);
		expect(values(prepared, "file_reference")).toEqual(["견적서_ACME_v2.pdf", "회의록_0302.docx"]);
		expect(values(prepared, "participant")).toEqual(["김민지", "이준", "김민지", "이준"]);
		const fileClue = prepared.clues.find((item) => item.value === "견적서_ACME_v2.pdf")!;
		expect(prepared.excerpts.find((item) => item.excerptId === fileClue.excerptId)!.location).toEqual({
			viewId: KAKAO_VIEW_ID,
			startLine: 6,
			endLine: 7,
		});
		const roomLines = readFileSync(room, "utf8").split("\n");
		const roomExcerpts = {
			...prepared,
			excerpts: prepared.excerpts.filter((item) => item.resourceId === prepared.anchors[0]!.resourceId),
		};
		expectTraceable(
			{
				...roomExcerpts,
				clues: prepared.clues.filter((item) => roomExcerpts.excerpts.some((e) => e.excerptId === item.excerptId)),
			},
			(viewId) => (viewId === KAKAO_VIEW_ID ? roomLines : undefined),
		);
	});

	it("emits the room header as a room clue when the export has one", async () => {
		const workspace = makeWorkspace();
		writeFixture(workspace, "room.txt", KAKAO_PC);
		const prepared = await retrieval().prepareAnchors(
			{ workspacePath: workspace, anchors: [{ sourceKind: "kakao_txt", locator: "room.txt" }] },
			new FakeRepository(),
		);
		expect(values(prepared, "room_name")).toEqual(["ACME 협업방"]);
	});
});

describe("document:v1 readable view", () => {
	it("keeps paragraph line ranges and labelled facts", async () => {
		const workspace = makeWorkspace();
		const text = [
			"# 요구사항 정의",
			"",
			"프로젝트: 물류 대시보드",
			"식별자 ACME-DASH-2026, 참고 견적서_ACME_v2.pdf",
			"",
		].join("\n");
		writeFixture(workspace, "spec.md", text);
		const prepared = await retrieval().prepareAnchors(
			{ workspacePath: workspace, anchors: [{ sourceKind: "document", locator: "spec.md" }] },
			new FakeRepository(),
		);
		expect(values(prepared, "project_name")).toEqual(["물류 대시보드"]);
		const idClue = prepared.clues.find((item) => item.kind === "identifier")!;
		expect(prepared.excerpts.find((item) => item.excerptId === idClue.excerptId)!.location).toEqual({
			viewId: DOCUMENT_VIEW_ID,
			startLine: 3,
			endLine: 4,
		});
		const lines = text.split("\n");
		expectTraceable(prepared, (viewId) => (viewId === DOCUMENT_VIEW_ID ? lines : undefined));
	});
});

describe("line patterns", () => {
	it("separates ranges from single dates and keeps identifiers inside file names out", () => {
		expect(
			matchLine("일정 2026.03.02 ~ 2026.04.30, 회의 2026-05-01, 파일 PRJ-01_계획.pdf, 코드 OPS-2026-11"),
		).toEqual([
			{ kind: "file_reference", value: "PRJ-01_계획.pdf" },
			{ kind: "identifier", value: "OPS-2026-11" },
			{ kind: "period", value: "2026.03.02 ~ 2026.04.30" },
			{ kind: "period", value: "2026-05-01" },
		]);
	});

	it("recognises common work-code shapes and labelled numbers without matching dates or ordinary words", () => {
		const identifiers = (line: string) =>
			matchLine(line)
				.filter((match) => match.kind === "identifier")
				.map((match) => match.value);
		expect(identifiers("REQ_2026_07 와 PO-7, 2026-ACME-01 확인")).toEqual(["REQ_2026_07", "PO-7", "2026-ACME-01"]);
		expect(identifiers("관리번호: po2026/0042 기준")).toEqual(["po2026/0042"]);
		expect(identifiers("계약 번호： C-88")).toEqual(["C-88"]);
		expect(identifiers("회의 2026-03-02 오후")).toEqual([]);
		expect(identifiers("repo: main, e-mail 확인")).toEqual([]);
	});
});
