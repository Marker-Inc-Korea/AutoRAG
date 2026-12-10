import { describe, expect, it } from "vitest";
import { kstWeek } from "../../../src/datasource/skills/canvas/assignments.ts";
import { CanvasClient } from "../../../src/datasource/skills/canvas/client.ts";
import { grading } from "../../../src/datasource/skills/canvas/policy.ts";

describe("Canvas", () => {
	it("opens the new KST week at exactly midnight Monday", () => {
		const boundary = Date.parse("2026-12-13T15:00:00Z");
		expect(kstWeek(boundary - 1).end).toBe(boundary);
		expect(kstWeek(boundary).start).toBe(boundary);
	});
	it("requires TLS for school origins and explicit numeric course IDs", () => {
		for (const config of [
			{ baseUrl: "http://school.example", courseIds: [1] },
			{ baseUrl: "https://school.example", courseIds: ["../2"] },
			{ baseUrl: "https://school.example", courseIds: [] },
		])
			expect(() => new CanvasClient(config)).toThrow();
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
