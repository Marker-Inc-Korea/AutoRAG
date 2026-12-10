import { describe, expect, it } from "vitest";
import { cellKind, renderDocumentTables } from "../../src/parser/document-table.ts";

const lines = (markdown: string) => markdown.split("\n");

describe("renderDocumentTables turns kordoc HTML tables into self-describing rows", () => {
	it("labels every value with its stacked column header and keeps the table caption", () => {
		const markdown = [
			"### 면접 일정",
			"",
			"<table>",
			'<tr><th rowspan="2">모집단위</th><th colspan="2">11/1</th><th colspan="2">11/2</th></tr>',
			"<tr><th>오전</th><th>오후</th><th>오전</th><th>오후</th></tr>",
			"<tr><td>정보보호학과</td><td>★</td><td>★</td><td></td><td></td></tr>",
			"<tr><td>경영학과</td><td></td><td></td><td>★</td><td></td></tr>",
			"</table>",
		].join("\n");

		expect(lines(renderDocumentTables(markdown).markdown)).toEqual([
			"### 면접 일정",
			"",
			"[면접 일정] 모집단위: 정보보호학과 | 11/1 > 오전: ★ | 11/1 > 오후: ★",
			"[면접 일정] 모집단위: 경영학과 | 11/2 > 오전: ★",
		]);
	});

	it("fills vertically merged condition cells into every row they cover", () => {
		const markdown = [
			"[지연 접종] 7\\~9세 따라잡기 일정",
			"",
			"<table>",
			"<tr><th>이전<br>접종횟수</th><th>간격</th><th>접종력</th><th>접종 일정</th></tr>",
			'<tr><td rowspan="2">1</td><td rowspan="2">최소 4주 경과</td><td>O</td><td>Td 또는 Tdap 2차</td></tr>',
			"<tr><td>X</td><td>Tdap 2차</td></tr>",
			"</table>",
		].join("\n");

		expect(lines(renderDocumentTables(markdown).markdown).slice(2)).toEqual([
			"[(지연 접종) 7~9세 따라잡기 일정] 이전접종횟수: 1 | 간격: 최소 4주 경과 | 접종력: O | 접종 일정: Td 또는 Tdap 2차",
			"[(지연 접종) 7~9세 따라잡기 일정] 이전접종횟수: 1 | 간격: 최소 4주 경과 | 접종력: X | 접종 일정: Tdap 2차",
		]);
	});

	it("extends a th header through text rows that sit above the symbol grid and joins repeated row labels", () => {
		const markdown = [
			"### 라. 전형유형별 지원자격",
			"<table>",
			'<tr><th colspan="2"></th><th colspan="2">학생부종합</th><th>학생부교과</th></tr>',
			'<tr><td colspan="2">구분</td><td>융합인재</td><td>기회<br>균형</td><td>추천<br>인재</td></tr>',
			'<tr><td rowspan="2">일반계</td><td>일반고</td><td>O</td><td>△</td><td>O</td></tr>',
			"<tr><td>과학고</td><td>O</td><td>△</td><td>X</td></tr>",
			"</table>",
		].join("\n");

		expect(lines(renderDocumentTables(markdown).markdown).slice(1)).toEqual([
			"[라. 전형유형별 지원자격] 구분: 일반계 > 일반고 | 학생부종합 > 융합인재: O | 학생부종합 > 기회균형: △ | 학생부교과 > 추천인재: O",
			"[라. 전형유형별 지원자격] 구분: 일반계 > 과학고 | 학생부종합 > 융합인재: O | 학생부종합 > 기회균형: △ | 학생부교과 > 추천인재: X",
		]);
	});

	it("keeps two tables with identical bodies apart by their captions", () => {
		const table = ["<table>", "<tr><th>횟수</th><th>일정</th></tr>", "<tr><td>0</td><td>1차</td></tr>", "</table>"];
		const rendered = lines(
			renderDocumentTables(["7~9세 일정", ...table, "", "10~12세 일정", ...table].join("\n")).markdown,
		);

		expect(rendered).toContain("[7~9세 일정] 횟수: 0 | 일정: 1차");
		expect(rendered).toContain("[10~12세 일정] 횟수: 0 | 일정: 1차");
	});

	it("decodes entities and leaves non-table text untouched", () => {
		const markdown = [
			"before",
			"<table>",
			"<tr><th>백신</th><th>비고</th></tr>",
			"<tr><td>&lt;혼합&gt;</td><td>A &amp; B</td></tr>",
			"</table>",
			"after",
		].join("\n");

		expect(lines(renderDocumentTables(markdown).markdown)).toEqual([
			"before",
			"[before] 백신: <혼합> | 비고: A & B",
			"after",
		]);
	});

	it("leaves a table that contains another table as HTML", () => {
		const markdown = [
			"<table>",
			"<tr><td>outer</td><td><table>",
			"<tr><td>inner</td></tr>",
			"</table></td></tr>",
			"</table>",
		].join("\n");

		expect(renderDocumentTables(markdown).markdown).toBe(markdown);
	});
});

describe("renderDocumentTables keeps page spans on the rendered lines", () => {
	it("maps spans that start, end, or cross a table onto the rows that replaced it", () => {
		const markdown = [
			"page one text",
			"<table>",
			"<tr><th>a</th><th>b</th></tr>",
			"<tr><td>r1</td><td>1</td></tr>",
			"<tr><td>r2</td><td>2</td></tr>",
			"</table>",
			"page two text",
		].join("\n");
		const result = renderDocumentTables(markdown);

		expect(lines(result.markdown)).toEqual([
			"page one text",
			"[page one text] a: r1 | b: 1",
			"[page one text] a: r2 | b: 2",
			"page two text",
		]);
		expect(
			result.remapPages({
				mode: "layout",
				spans: [
					{ page: 1, lineStart: 1, lineEnd: 4 },
					{ page: 2, lineStart: 5, lineEnd: 7 },
				],
			}).spans,
		).toEqual([
			{ page: 1, lineStart: 1, lineEnd: 2 },
			{ page: 2, lineStart: 3, lineEnd: 4 },
		]);
	});
});

describe("cellKind", () => {
	it("types mark symbols so symbol columns count as data", () => {
		expect(["O", "X", "△", "○", "★", "-", "△*", "○a)", "6개월", "과학고", "28"].map(cellKind)).toEqual([
			"symbol",
			"symbol",
			"symbol",
			"symbol",
			"symbol",
			"symbol",
			"symbol",
			"symbol",
			"text",
			"text",
			"number",
		]);
	});
});
