import { describe, expect, it, vi } from "vitest";
import { assignmentRange, kstWeek, remaining } from "../../../src/datasource/skills/canvas/assignments.ts";
import { CanvasClient } from "../../../src/datasource/skills/canvas/client.ts";
import { grading } from "../../../src/datasource/skills/canvas/policy.ts";

describe("Canvas", () => {
	it.each([
		["이번 주에 아직 안 낸 과제 뭐 있어?", "weekly"],
		["다음주 과제 알려줘", "next_week"],
		["이번주랑 다음주에 있는 과제 알려줘", "this_and_next_week"],
		["아직 안 낸 과제 총 뭐뭐있어?", "all_pending"],
		["all pending assignments", "all_pending"],
		["그 과제에서 쓰는 B+ 트리 설명 찾아줘", undefined],
	])("recognizes the assignment window in %s", (query, range) => {
		expect(assignmentRange(query!)).toBe(range);
	});
	it("opens the new KST week at exactly midnight Monday", () => {
		const boundary = Date.parse("2026-12-13T15:00:00Z");
		expect(kstWeek(boundary - 1).end).toBe(boundary);
		expect(kstWeek(boundary).start).toBe(boundary);
	});
	it("checks native quizzes and discussions and separates unverified external submissions", async () => {
		const due = "2026-12-12T10:00:00Z";
		const assignment = (id: number, type: string, deadline = due) => ({
			id,
			name: String(id),
			due_at: deadline,
			submission_types: [type],
			submission: { workflow_state: "unsubmitted" },
		});
		vi.stubEnv("CANVAS_UNIT_TEST_TOKEN", "public-fixture");
		vi.stubGlobal("fetch", async (url: URL) =>
			Response.json(
				url.pathname.endsWith("/assignments")
					? [
							assignment(1, "online_quiz"),
							assignment(2, "discussion_topic"),
							assignment(3, "external_tool"),
							assignment(4, "external_tool", "2026-11-03T10:00:00Z"),
							assignment(5, "on_paper"),
						]
					: { id: 101, name: "DB" },
			),
		);
		try {
			const client = new CanvasClient({ baseUrl: "https://school.example", tokenEnv: "CANVAS_UNIT_TEST_TOKEN" });
			const result = await remaining(client, ["101"], Date.parse("2026-12-10T05:00:00Z"));
			expect(result.items.map((a) => a.id)).toEqual([1, 2]);
			expect(result.uncertain.map((a) => a.title)).toEqual(["3", "4"]);
			expect(result.issues).toHaveLength(1);
			expect(result.total).toBeNull();
		} finally {
			vi.unstubAllGlobals();
			vi.unstubAllEnvs();
		}
	});
	it("requires TLS for school origins and explicit numeric course IDs", () => {
		for (const config of [
			{ baseUrl: "http://school.example", courseIds: [1] },
			{ baseUrl: "https://school.example", courseIds: ["../2"] },
			{ baseUrl: "https://school.example", courseIds: [] },
		])
			expect(() => new CanvasClient(config)).toThrow();
	});
	it("keeps joint percentages separate and recognizes a classroom absence rule", () => {
		const source = {
			kind: "announcement",
			url: "https://campus.example/n",
			title: "평가",
			text: "수업참여도(출석)/과제: 10%\n중간고사: 30%\n결석 시 -0.5점",
		};
		const result = grading([source, { ...source, title: "생명과학", text: "신장에 결석 발생" }]);
		expect(result.weights.attendance?.percent).toBeNull();
		expect(result.weights.assignments?.percent).toBeNull();
		expect(result.weights.midterm?.percent).toBe(30);
		expect(result.combinedWeights).toEqual([{ components: ["attendance", "assignments"], percent: 10, source }]);
		expect(result.absenceRules).toEqual([source]);
	});
	it("uses the destination percentage of a dated change and preserves provisional evidence", () => {
		const base = {
			kind: "syllabus",
			url: "https://canvas.example/courses/1/assignments/syllabus",
			title: "Syllabus",
			text: "중간 30%, 출석 10%",
		};
		const revision = {
			kind: "announcement",
			url: "https://canvas.example/courses/1/discussion_topics/9",
			title: "평가 변경",
			date: "2026-10-02",
			text: "중간 30%에서 25%로 변경",
		};
		const draft = { ...revision, title: "기말 비율 검토", text: "기말 40% 잠정" };
		const result = grading([base, revision, draft]);
		expect(result.weights.midterm).toMatchObject({ percent: 25, source: revision });
		expect(result.weights.final).toMatchObject({ percent: null, status: "unknown" });
	});
	it("reads headings in parentheses and English exam names", () => {
		const source = {
			kind: "syllabus",
			url: "https://school.example/courses/1/assignments/syllabus",
			title: "Syllabus",
			text: "(출석): 10%\nMid-term exam (25%)\nFinal Examination: 45%",
		};
		const result = grading([source]);
		expect([result.weights.attendance.percent, result.weights.midterm.percent, result.weights.final.percent]).toEqual(
			[10, 25, 45],
		);
	});
	it("keeps zero, unknown, conflicts and absence rules distinct", () => {
		const syllabus = {
			kind: "syllabus",
			title: "Syllabus",
			url: "https://school.example/courses/1/assignments/syllabus",
			text: "출석 0%, 기말 40%",
		};
		const notice = {
			kind: "announcement",
			title: "안내",
			url: "https://school.example/courses/1/discussion_topics/3",
			text: "기말 45%. 결석 4회 시 F.",
			date: "2026-10-15T00:00:00Z",
		};
		const result = grading([syllabus, notice]);
		expect(result.weights.attendance).toMatchObject({ percent: 0, status: "confirmed" });
		expect(result.weights.midterm).toMatchObject({ percent: null, status: "unknown" });
		expect(result.weights.final).toMatchObject({ percent: null, status: "conflict" });
		expect(result.absenceRules.map((rule) => rule.url)).toEqual([notice.url]);
	});
});
