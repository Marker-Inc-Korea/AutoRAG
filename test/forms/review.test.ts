import { describe, expect, it } from "vitest";
import { reviewForm } from "../../src/forms/review.ts";

const template = "# 양식\n팀명 (필수):\n팀장 성명 (필수):\n팀장 연락처 (필수):\n비고 (선택):";
const submission =
	"# 신청서\n## 작성 예시\n### 항목\n팀장 성명: 홍길동\n## 실제 작성란\n팀명: Tetris\n팀장 성명: ______\n비고:";
describe("reviewForm", () => {
	it("anchors blank, missing and completed fields in their respective sources", () => {
		expect(reviewForm(template, submission)).toEqual({
			required: 3,
			filled: 1,
			findings: [
				{ name: "팀명", status: "filled", source: "submission", line: 6 },
				{ name: "팀장 성명", status: "blank", source: "submission", line: 7, excerpt: "팀장 성명: ______" },
				{ name: "팀장 연락처", status: "missing", source: "template", line: 4, excerpt: "팀장 연락처 (필수):" },
			],
		});
	});
	it("accepts real values including example names and reordering on CRLF", () => {
		const result = reviewForm(template, ["팀장 연락처: 0", "팀장 성명: 홍길동", "팀명: Tetris"].join("\r\n"));
		expect(result.filled).toBe(3);
		expect(result.findings.map((f) => f.line)).toEqual([3, 2, 1]);
	});
	it("leaves ambiguous labels and placeholder values for review", () => {
		expect(reviewForm(template, "팀명: TBD\n팀장 성명: A\n팀장 성명: B").findings.map((f) => f.status)).toEqual([
			"review",
			"review",
			"missing",
		]);
	});
	it("drops fields in a fenced example and accepts English markers", () => {
		expect(reviewForm("Name [required]:\nNote (optional):", "~~~txt\nName: Demo\n~~~").findings[0].status).toBe(
			"missing",
		);
	});
	it("rejects unsupported tables and templates without any explicit requirements", () => {
		expect(() => reviewForm(template, "| 팀명 | Tetris |")).toThrow();
		expect(() => reviewForm("Name:", "Name: Ada")).toThrow();
	});
});
