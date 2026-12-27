import { describe, expect, it } from "vitest";
import { cellKind, renderDocumentTables } from "../../src/parser/document-table.ts";
import { estimateLineTokens, MAX_LINE_TOKENS } from "../../src/parser/spreadsheet-render.ts";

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

		expect(lines(renderDocumentTables(markdown).markdown)).toEqual(["before", "백신: <혼합> | 비고: A & B", "after"]);
	});

	it("preserves out-of-range numeric entities and decodes valid ones", () => {
		const markdown =
			"<table><tr><th>A</th></tr><tr><td>&#99999999; &#x110000; &#65; &#X42; &#x10ffff;</td></tr></table>";

		expect(renderDocumentTables(markdown).markdown).toBe("A: &#99999999; &#x110000; A B \u{10ffff}");
	});

	it.each(["", "\n"])("leaves nested tables as HTML with inner-table separator %j", (separator) => {
		const markdown = [
			"<table>",
			`<tr><td>outer</td><td>${separator}<table>`,
			"<tr><th>key</th></tr>",
			"<tr><td>inner</td></tr>",
			"</table></td></tr>",
			"</table>",
		].join("\n");

		expect(renderDocumentTables(markdown).markdown).toBe(markdown);
	});

	it("preserves content after the closing tag on the same line", () => {
		const markdown = [
			"<table>",
			"<tr><th>A</th><th>B</th></tr>",
			"<tr><td>1</td><td>2</td></tr>",
			"</table> 중요 참고사항",
		].join("\n");
		const result = renderDocumentTables(markdown);

		expect(lines(result.markdown)).toEqual(["A: 1 | B: 2", "중요 참고사항"]);
		const span = { page: 1, lineStart: 1, lineEnd: 4 };
		expect(result.remapPages({ mode: "layout", spans: [span] }).spans).toEqual([{ ...span, lineEnd: 2 }]);
	});
});

describe("renderDocumentTables keeps page spans on the rendered lines", () => {
	it("maps a single source line onto every rendered row of an inline table", () => {
		const markdown = "<table><tr><th>A</th></tr><tr><td>1</td></tr><tr><td>2</td></tr></table>";
		const result = renderDocumentTables(markdown);
		const span = { page: 1, lineStart: 1, lineEnd: 1 };

		expect(lines(result.markdown)).toEqual(["A: 1", "A: 2"]);
		expect(result.remapPages({ mode: "layout", spans: [span] }).spans).toEqual([{ ...span, lineEnd: 2 }]);
	});

	it("keeps the full range of rows sharing a source line, including the closing line", () => {
		const markdown = [
			"<table>",
			"<tr><th>A</th></tr>",
			"<tr><td>1</td></tr><tr><td>2</td></tr>",
			"<tr><td>3</td></tr><tr><td>4</td></tr></table>",
		].join("\n");
		const result = renderDocumentTables(markdown);

		expect(
			result.remapPages({
				mode: "layout",
				spans: [
					{ page: 1, lineStart: 3, lineEnd: 3 },
					{ page: 2, lineStart: 4, lineEnd: 4 },
				],
			}).spans,
		).toEqual([
			{ page: 1, lineStart: 1, lineEnd: 2 },
			{ page: 2, lineStart: 3, lineEnd: 4 },
		]);
	});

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

		expect(lines(result.markdown)).toEqual(["page one text", "a: r1 | b: 1", "a: r2 | b: 2", "page two text"]);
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

describe("renderDocumentTables attaches the document's own legends and footnotes to the rows that use them", () => {
	it("keeps headerless cell values when looking up symbols and footnotes", () => {
		const markdown = [
			"<table>",
			"<tr><td>과학고</td><td>O</td><td>△</td><td>1)</td></tr>",
			"<tr><td>영재학교</td><td>X</td><td>X</td></tr>",
			"</table>",
			"[ ○ : 지원 가능 ] [ △ : 조건부 ] [ X : 지원 불가 ]",
			"1) 별도 서류 제출",
		].join("\n");

		expect(lines(renderDocumentTables(markdown).markdown).slice(0, 2)).toEqual([
			"과학고 | O | △ | 1) (O=지원 가능; △=조건부; 1)=별도 서류 제출)",
			"영재학교 | X | X (X=지원 불가)",
		]);
	});

	it("keeps a leading bracketed cell available for legend matching", () => {
		const markdown = [
			"<table>",
			"<tr><td>[필수★]</td><td>O</td></tr>",
			"</table>",
			"[ ★ : 우선 제출 ] [ O : 지원 가능 ]",
		].join("\n");

		expect(lines(renderDocumentTables(markdown).markdown)[0]).toBe("[필수★] | O (★=우선 제출; O=지원 가능)");
	});

	it("explains O and X from a bracket legend written with ○ and X", () => {
		const markdown = [
			"### 지원자격",
			"<table>",
			"<tr><th>구분</th><th>추천인재</th><th>기회균형</th></tr>",
			"<tr><td>과학고</td><td>O</td><td>△</td></tr>",
			"<tr><td>영재학교</td><td>X</td><td>X</td></tr>",
			"</table>",
			"",
			"[ ○ : 지원 가능 ] [△ : 세부 지원자격에 따라 다름 ] [ X : 지원 불가 ]",
		].join("\n");

		expect(lines(renderDocumentTables(markdown).markdown).slice(1, 3)).toEqual([
			"[지원자격] 구분: 과학고 | 추천인재: O | 기회균형: △ (O=지원 가능; △=세부 지원자격에 따라 다름)",
			"[지원자격] 구분: 영재학교 | 추천인재: X | 기회균형: X (X=지원 불가)",
		]);
	});

	it("uses a quoted legend placed before the table for a mark inside a row label", () => {
		const markdown = [
			"◦ ‘★’는 교직과정이 설치된 모집단위입니다.",
			"",
			"모집인원",
			"<table>",
			"<tr><th>모집단위</th><th>인원</th></tr>",
			"<tr><td>국어국문학과★</td><td>28</td></tr>",
			"<tr><td>사학과</td><td>20</td></tr>",
			"</table>",
		].join("\n");

		expect(lines(renderDocumentTables(markdown).markdown).slice(3)).toEqual([
			"[모집인원] 모집단위: 국어국문학과★ | 인원: 28 (★=교직과정이 설치된 모집단위입니다)",
			"[모집인원] 모집단위: 사학과 | 인원: 20",
		]);
	});

	it("links numbered and starred footnotes but not a number closing a parenthesis", () => {
		const markdown = [
			"<table>",
			"<tr><th>백신</th><th>간격</th></tr>",
			"<tr><td>DTaP</td><td>6개월2)</td></tr>",
			"<tr><td>HPV</td><td>(HPV4) 2개월</td></tr>",
			"<tr><td>VAR</td><td>전연령*</td></tr>",
			"</table>",
			"",
			"- 2\\) 4개월 이상 간격이면 반복 불필요",
			"- 4\\) 유행지역 여행 시 접종 가능",
			"\\* 국가예방접종사업 대상에 한함",
		].join("\n");

		expect(lines(renderDocumentTables(markdown).markdown).slice(0, 3)).toEqual([
			"백신: DTaP | 간격: 6개월2) (2)=4개월 이상 간격이면 반복 불필요)",
			"백신: HPV | 간격: (HPV4) 2개월",
			"백신: VAR | 간격: 전연령* (*=국가예방접종사업 대상에 한함)",
		]);
	});

	it("scopes a numbered footnote to the table right above it", () => {
		const table = (caption: string) => [
			caption,
			"<table>",
			"<tr><th>횟수</th><th>다음</th></tr>",
			"<tr><td>4</td><td>Td1)</td></tr>",
			"</table>",
		];
		const markdown = [
			...table("7~9세"),
			"- 1\\) 이전 접종 시기와 상관없이 접종",
			"",
			...table("10~12세"),
			"- 1\\) 10세 이후 접종력이 없다면 Tdap 추천",
		].join("\n");
		const rendered = lines(renderDocumentTables(markdown).markdown);

		expect(rendered).toContain("[7~9세] 횟수: 4 | 다음: Td1) (1)=이전 접종 시기와 상관없이 접종)");
		expect(rendered).toContain("[10~12세] 횟수: 4 | 다음: Td1) (1)=10세 이후 접종력이 없다면 Tdap 추천)");
	});
});

describe("renderDocumentTables stays inside its table and section", () => {
	it("does not attach a numbered footnote that sits under the next heading", () => {
		const markdown = [
			"<table>",
			"<tr><th>항목</th><th>값</th></tr>",
			"<tr><td>A</td><td>10개월3)</td></tr>",
			"</table>",
			"",
			"## 다음 섹션",
			"",
			"- 3\\) 다른 섹션의 각주",
		].join("\n");
		const rendered = lines(renderDocumentTables(markdown).markdown);

		expect(rendered[0]).toBe("항목: A | 값: 10개월3)");
		expect(rendered).toContain("- 3\\) 다른 섹션의 각주");
	});

	it("still attaches a footnote right below the table in the same section", () => {
		const markdown = [
			"<table>",
			"<tr><th>항목</th><th>값</th></tr>",
			"<tr><td>A</td><td>10개월3)</td></tr>",
			"</table>",
			"- 3\\) 같은 섹션의 각주",
			"## 다음 섹션",
		].join("\n");

		expect(lines(renderDocumentTables(markdown).markdown)[0]).toBe("항목: A | 값: 10개월3) (3)=같은 섹션의 각주)");
	});

	it("keeps every value when a row spans several lines", () => {
		const markdown = [
			"<table>",
			"<tr><th>항목</th><th>값</th></tr>",
			"<tr><td>first</td><td>42</td></tr>",
			"<tr><td>second",
			"row</td><td>99</td></tr>",
			"</table>",
		].join("\n");
		expect(lines(renderDocumentTables(markdown).markdown)).toEqual([
			"항목: first | 값: 42",
			"항목: second row | 값: 99",
		]);
	});

	it("leaves the HTML table untouched when a row cannot be read completely", () => {
		const markdown = [
			"<table>",
			"<tr><th>항목</th><th>값</th></tr>",
			"<tr><td>first</td><td>42</td></tr>",
			"<tr><td>broken<td>99</td>",
			"</table>",
		].join("\n");

		expect(renderDocumentTables(markdown).markdown).toBe(markdown);
	});
});

describe("renderDocumentTables only uses legends that belong to the table", () => {
	it("ignores a legend from an earlier section but keeps one right above the table's own heading", () => {
		const markdown = [
			"## 앞 섹션",
			"[ ★ : 앞 섹션의 뜻 ]",
			"",
			"## 뒤 섹션",
			"본문",
			"",
			"### 표 제목",
			"<table>",
			"<tr><th>모집단위</th><th>인원</th></tr>",
			"<tr><td>사학과★</td><td>20</td></tr>",
			"</table>",
		].join("\n");

		expect(lines(renderDocumentTables(markdown).markdown)).toContain("[표 제목] 모집단위: 사학과★ | 인원: 20");
	});

	it("keeps a quoted legend placed just above the table's heading", () => {
		const markdown = [
			"◦ ‘★’는 교직과정이 설치된 모집단위입니다.",
			"",
			"# 가. 모집인원",
			"",
			"<table>",
			"<tr><th>모집단위</th><th>인원</th></tr>",
			"<tr><td>국어국문학과★</td><td>28</td></tr>",
			"</table>",
		].join("\n");

		expect(lines(renderDocumentTables(markdown).markdown)).toContain(
			"[가. 모집인원] 모집단위: 국어국문학과★ | 인원: 28 (★=교직과정이 설치된 모집단위입니다)",
		);
	});
});

describe("renderDocumentTables keeps O and ○ apart when the document defines both", () => {
	const table = (legend: string) =>
		[
			"<table>",
			"<tr><th>구분</th><th>가</th><th>나</th></tr>",
			"<tr><td>행</td><td>O</td><td>○</td></tr>",
			"</table>",
			legend,
		].join("\n");

	it("uses each mark's own definition", () => {
		expect(lines(renderDocumentTables(table("[ O : 필수 ] [ ○ : 선택 ]")).markdown)[0]).toBe(
			"구분: 행 | 가: O | 나: ○ (O=필수; ○=선택)",
		);
	});

	it("falls back to the other circle only when it has a single meaning", () => {
		expect(lines(renderDocumentTables(table("[ ○ : 지원 가능 ]")).markdown)[0]).toBe(
			"구분: 행 | 가: O | 나: ○ (O=지원 가능; ○=지원 가능)",
		);
	});
});

describe("renderDocumentTables guards against misreading ordinary document tables", () => {
	it("does not use a first row that holds contact data as column headers", () => {
		const markdown = [
			"<table>",
			"<tr><th>담당 부서</th><th>금융위원회</th><th>책임자</th><th>팀 장</th><th>류성재</th><th>(02-2100-2690)</th></tr>",
			"<tr><td>&lt;총괄&gt;</td><td>회계제도팀</td><td>담당자</td><td>사무관</td><td>고광순</td><td>(02-2100-2692)</td></tr>",
			"</table>",
		].join("\n");

		expect(lines(renderDocumentTables(markdown).markdown)).toEqual([
			"담당 부서 | 금융위원회 | 책임자 | 팀 장 | 류성재 | (02-2100-2690)",
			"<총괄> | 회계제도팀 | 담당자 | 사무관 | 고광순 | (02-2100-2692)",
		]);
	});

	it.each([
		"※ 은행연합회, 금융투자협회에서 집계",
		"\\* 회사관계자 1인에 대한 과징금 1,000만원",
		"or fitness for specific purposes of the data presented.",
		"(단위: 억원)",
		"출처: 금융감독원",
		"[단위: 백만원]",
		"주1) 추정치임",
		"- 3 -",
		"아래 표와 같이 조치하였다.",
	])("does not promote the note or sentence %j above a table to its caption", (note) => {
		const markdown = [
			note,
			"<table>",
			"<tr><th>구분</th><th>건수</th></tr>",
			"<tr><td>은행</td><td>3</td></tr>",
			"</table>",
		].join("\n");

		expect(lines(renderDocumentTables(markdown).markdown)).toEqual([note, "구분: 은행 | 건수: 3"]);
	});

	it("still uses a short title line above a table as its caption", () => {
		const markdown = [
			"표 1. 대출 현황",
			"<table>",
			"<tr><th>구분</th><th>건수</th></tr>",
			"<tr><td>은행</td><td>3</td></tr>",
			"</table>",
		].join("\n");

		expect(lines(renderDocumentTables(markdown).markdown)).toEqual([
			"표 1. 대출 현황",
			"[표 1. 대출 현황] 구분: 은행 | 건수: 3",
		]);
	});

	it("keeps a long merged remark on its first row instead of copying it into every row", () => {
		const remark =
			"다만, 소비자의 책임 있는 사유로 제품이 훼손된 경우에는 교환 또는 환급을 요구할 수 없으며 수리비를 부담한다.";
		const markdown = [
			"<table>",
			"<tr><th>분쟁유형</th><th>해결기준</th><th>비고</th></tr>",
			`<tr><td>품질하자</td><td>교환</td><td rowspan="3">${remark}</td></tr>`,
			"<tr><td>부품하자</td><td>수리</td></tr>",
			"<tr><td>배송지연</td><td>환급</td></tr>",
			"</table>",
		].join("\n");

		expect(lines(renderDocumentTables(markdown).markdown)).toEqual([
			`분쟁유형: 품질하자 | 해결기준: 교환 | 비고: ${remark}`,
			"분쟁유형: 부품하자 | 해결기준: 수리",
			"분쟁유형: 배송지연 | 해결기준: 환급",
		]);
	});

	it("reads a full-width title row as the caption and the td row under it as the column headers", () => {
		const markdown = [
			"<table>",
			'<tr><th colspan="3">소비자분쟁해결기준</th></tr>',
			"<tr><td>분쟁유형</td><td>해결기준</td><td>비 고</td></tr>",
			"<tr><td>품질하자</td><td>교환</td><td>1개월 이내</td></tr>",
			"<tr><td>배송지연</td><td>환급</td><td>-</td></tr>",
			"</table>",
		].join("\n");

		expect(lines(renderDocumentTables(markdown).markdown)).toEqual([
			"[소비자분쟁해결기준] 분쟁유형: 품질하자 | 해결기준: 교환 | 비 고: 1개월 이내",
			"[소비자분쟁해결기준] 분쟁유형: 배송지연 | 해결기준: 환급 | 비 고: -",
		]);
	});
});

describe("renderDocumentTables handles variations of the guarded tables", () => {
	const table = (first: string, ...rest: string[]) =>
		["<table>", `<tr>${first}</tr>`, ...rest.map((row) => `<tr>${row}</tr>`), "</table>"].join("\n");
	const th = (...cells: string[]) => cells.map((cell) => `<th>${cell}</th>`).join("");
	const td = (...cells: string[]) => cells.map((cell) => `<td>${cell}</td>`).join("");
	const render = (markdown: string) => lines(renderDocumentTables(markdown).markdown);
	const long = "소비자의 책임 있는 사유로 제품이 훼손된 경우에는 교환 또는 환급을 요구할 수 없음";

	it.each([
		[table(th("담당 부서", "책임자", "류성재"), td("회계팀", "담당자", "고광순")), "담당 부서 | 책임자 | 류성재"],
		[
			table(th("성명", "홍길동", "생년월일", "1990-01-01"), td("주소", "서울", "직업", "회사원")),
			"성명 | 홍길동 | 생년월일 | 1990-01-01",
		],
		[table(th("서울", "1,000"), td("부산", "500")), "서울 | 1,000"],
	])("keeps a first data row as data in %j", (markdown, first) => {
		expect(render(markdown)[0]).toBe(first);
	});

	it("keeps percentage column headers whose column holds other values", () => {
		expect(render(table(th("구분", "10%", "20%"), td("A", "1", "2")))).toEqual(["구분: A | 10%: 1 | 20%: 2"]);
	});

	it.each([
		["(1) 지원 현황", "(1) 지원 현황"],
		["**지원 현황**", "지원 현황"],
	])("uses the title line %j as the caption", (line, caption) => {
		expect(render(`${line}\n${table(th("구분", "값"), td("a", "1"))}`)[1]).toBe(`[${caption}] 구분: a | 값: 1`);
	});

	it("reads grouped column headers written with td under a title row", () => {
		const markdown = table(
			'<th colspan="4">지원 현황</th>',
			'<td rowspan="2">구분</td><td colspan="2">2025년</td><td rowspan="2">비고</td>',
			td("상반기", "하반기"),
			td("서울", "10", "20", "-"),
		);
		expect(render(markdown)).toEqual([
			"[지원 현황] 구분: 서울 | 2025년 > 상반기: 10 | 2025년 > 하반기: 20 | 비고: -",
		]);
	});

	it("keeps a first-row cell that is merged down into the data rows", () => {
		const markdown = table('<th rowspan="3">총괄</th><th>가</th>', td("나"), td("다"));
		expect(render(markdown)).toEqual(["총괄 | 가", "총괄 | 나", "총괄 | 다"]);
	});

	it("writes the header row once when a label has no value of its own", () => {
		const markdown = table(th("구분", "상반기", "하반기"), '<td>서울</td><td colspan="2">10</td>');
		expect(render(markdown)).toEqual(["구분 | 상반기 | 하반기", "구분: 서울 | 상반기: 10"]);
	});

	it.each([
		[
			'<th rowspan="2">신청인</th><th>성명</th><th colspan="3">홍길동</th>',
			'<td>주소</td><td colspan="3">서울시</td>',
			'<td colspan="2">신청 사업</td><td>창업</td><td>신청 유형</td><td>신규</td>',
			"신청인 | 성명 | 홍길동",
		],
		[
			'<th rowspan="2">갑</th><th>상호</th><th colspan="2">한국전자</th>',
			'<td>대표</td><td colspan="2">김철수</td>',
			"<td>을</td><td>상호</td><td>서울</td><td>상사</td>",
			"갑 | 상호 | 한국전자",
		],
		[
			'<th>사업명</th><th colspan="3">스마트시티</th>',
			td("주관기관", "국토부", "참여기관", "서울시"),
			td("사업책임", "김철수", "지원비율", "50%"),
			"사업명 | 스마트시티",
		],
		[th("회사명", "한빛"), td("대표자", "김철수"), td("설립일", "2001년"), "회사명 | 한빛"],
	])("writes a form without column labels: %s", (first, second, third, expected) => {
		const output = render(table(first, second, third));
		expect(output[0]).toBe(expected);
		expect(output.join("")).not.toContain(": ");
	});

	it("keeps a text row above mark rows as data when the header is complete", () => {
		const markdown = table(
			'<th rowspan="2">구분</th><th colspan="2">수시</th>',
			td("일반", "특별"),
			td("외국인", "해당없음", "해당없음"),
			td("일반고", "O", "X"),
		);
		expect(render(markdown)).toEqual([
			"구분: 외국인 | 수시 > 일반: 해당없음 | 수시 > 특별: 해당없음",
			"구분: 일반고 | 수시 > 일반: O | 수시 > 특별: X",
		]);
	});

	it.each([
		[
			'<th rowspan="2">위반행위</th><th colspan="3">과태료</th>',
			td("1차", "2차", "3차"),
			td("미신고", "50", "100", "200"),
			"위반행위: 미신고 | 과태료 > 1차: 50 | 과태료 > 2차: 100 | 과태료 > 3차: 200",
		],
		[
			'<th rowspan="2">모집단위</th><th colspan="2">수시</th><th>정시</th>',
			td("교과", "종합", "수능"),
			td("컴퓨터", "10", "20", "15"),
			"모집단위: 컴퓨터 | 수시 > 교과: 10 | 수시 > 종합: 20 | 정시 > 수능: 15",
		],
	])("keeps the labels of a grouped two-level header: %s", (first, second, third, expected) => {
		expect(render(table(first, second, third))).toEqual([expected]);
	});

	it("keeps column labels when a list repeats its header row", () => {
		const header = ["성명", "소속"];
		const markdown = table(th(...header), td("김가", "서울"), td(...header), td("이나", "부산"));
		expect(render(markdown).at(-1)).toBe("성명: 이나 | 소속: 부산");
	});

	it("does not turn key-value pairs under a title row into column headers", () => {
		const markdown = table('<th colspan="2">개요</th>', td("사업명", "청년지원"), td("기간", "1년"));
		expect(render(markdown)).toEqual(["[개요] 사업명 | 청년지원", "[개요] 기간 | 1년"]);
	});

	it("writes a long title row once in full and keeps page spans on its rows", () => {
		const title = long.repeat(3);
		const result = renderDocumentTables(table(`<th colspan="2">${title}</th>`, td("항목", "내용"), td("a", "b")));
		expect(lines(result.markdown)).toEqual([title, "항목: a | 내용: b"]);
		expect(result.remapPages({ mode: "layout", spans: [{ page: 1, lineStart: 1, lineEnd: 5 }] }).spans).toEqual([
			{ page: 1, lineStart: 1, lineEnd: 2 },
		]);
	});

	it("repeats a long merged row key in shortened form so later rows stay identifiable", () => {
		const markdown = table(th("기준", "등급"), `<td rowspan="2">${long}</td><td>A</td>`, td("B"));
		expect(render(markdown)).toEqual([`기준: ${long} | 등급: A`, `기준: ${long.slice(0, 39)}… | 등급: B`]);
	});
});

describe("renderDocumentTables decides from the layout whether the first row is a header", () => {
	const cell = (tag: string, raw: string) => {
		const [, span = "", text = ""] = /^(?:\{((?:[cr]\d+)+)\})?(.*)$/u.exec(raw) ?? [];
		const cols = /c(\d+)/.exec(span)?.[1] ?? "1";
		const height = /r(\d+)/.exec(span)?.[1] ?? "1";
		return `<${tag} colspan="${cols}" rowspan="${height}">${text}</${tag}>`;
	};
	const table = (...rows: string[]) =>
		[
			"<table>",
			...rows.map((row, index) => {
				const cells = row.split("|").map((raw) => cell(index === 0 ? "th" : "td", raw));
				return `<tr>${cells.join("")}</tr>`;
			}),
			"</table>",
		].join("\n");
	const render = (...rows: string[]) => lines(renderDocumentTables(table(...rows)).markdown);

	it.each([
		[["계약명|{c2}청사 보안", "계약금액|{c2}5천만원", "{r2}계약상대자|상호|안전한빛", "대표자|최대표"]],
		[["환자명|김환자|등록번호|12345678", "진단명|{c3}충수염", "집도의|박외과|수술예정일|6월 3일"]],
		[["보도시점|2024. 5. 3.(금) 조간|배포|2024. 5. 2.(목)", "담당부서|{c3}금융정책과"]],
		[["보도시점|즉시|배포|목요일", "{r2}담당부서|{r2}정책과|책임자|김가", "담당자|이나"]],
		[["금융위원회|회계팀|류성재|2100-2690", "금융감독원|관리국|김가나|3145-7700", "비고|{c3}평일"]],
		[["문의|총무과|김가 02-120-1001", "접수|기획과|이나 02-120-1002"]],
		[["문의|총무과|help@korea.kr", "접수|기획과|apply@korea.kr"]],
		[["안내|총무과|https://korea.kr", "접수|기획과|www.gov.kr"]],
		[["성명|홍길동|출생일|1990-01-01", "주소|서울|직업|회사원"]],
		[["{r2}서울|강남구|김가", "서초구|이나", "부산|연제구|박다"]],
		[
			[
				"{c2}요구사항 고유번호|PER-001",
				"{c2}요구사항 명칭|응답시간 확보",
				"{r2}상세설명|정의|온라인",
				"세부내용|3초",
			],
		],
		[["사업개요|노후 청사 정비", "{r2}추진경과|1월 착수", "3월 완료", "향후계획|준공검사"]],
		[["차량번호|38누 4421|차종|쏘나타", "주행거리|82,310km|연식|2021년", "특이사항|{c3}타이어 교체"]],
		[["담임|조여정|반장|이정은", "학급 목표|{c3}배려", "급훈|{c3}즐겁게"]],
		[["식품유형|과자|내용량|120g", "원재료|{c3}밀가루", "보관|{c3}서늘한 곳"]],
		[["배경|고령인구 증가에 따른 돌봄 수요의 확대", "{r2}개선안|인력 양성", "처우 개선"]],
		[["기업명|{c3}한국전자", "주요제품|반도체|부산물|가전", "종업원수|100명|평균연봉|5천만원"]],
		[
			[
				"{c2}과제명|{c4}수소 저장",
				"{c2}주관기관|연구원|{c2}책임자|나영석",
				"{r2}연구비|1차년도|{c4}3백만원",
				"2차년도|{c4}4백만원",
			],
		],
		[["기능 ID|SFR-012|기능명|통합 검색", "{c4}질의를 지원하여야 함", "산출정보|결과서|관련 요구|SFR-010"]],
		[
			[
				"식별자|SFR-012|기능명|통합 검색",
				"{c4}질의를 지원하여야 함",
				"{c4}응답은 빨라야 함",
				"산출정보|결과서|관련 요구|없음",
			],
		],
		[["공사비|{c3}100", "국고|50|도비|50", "시비|60|자비|40"]],
		[["성명|김가", "{c2}아래 내용을 확인함", "{c2}사실과 다름이 없음", "{c2}위와 같이 신청함", "주소|서울"]],
		[
			[
				"{c3}주차장 안내",
				"운영|{c2}24시간",
				"{r2}평일|기본|1천원",
				"추가|5백원",
				"{r2}휴일|기본|2천원",
				"추가|7백원",
			],
		],
		[["{c3}숙소 정보", "{c2}숙소|바다펜션", "{r2}객실|온돌|3실", "침대|5실", "{r2}부대시설|주차|10면", "바비큐|2동"]],
		[["차명|스타렉스|차대번호|KMJWA37HP", "최초등록|7월|검사만료|8월", "정비이력|{c3}없음"]],
		[["차주|가나산업|대출액|10억원", "담보|부동산|만기|2027년", "특약|{c3}없음"]],
		[["회사명|새봄|대표자|임씨", "사업분야|{c3}통합", "주소|{c3}대전", "종업원수|58명|자본금|15억원"]],
		[
			[
				"제목|{c2}추진 계획",
				"기간|{c2}1년",
				"{r2}예산|국비|10억원",
				"지방비|5억원",
				"{r2}인원|상근|3명",
				"비상근|2명",
				"주소|{c2}서울",
			],
		],
		[["회사명|새봄|대표자|임씨", "주소|{c3}대전", "전화번호|42번|업태|소매", "계좌|58번|자본|신한"]],
		[["행사날|{c2}토요일", "행사터|{c2}수목원", "{r2}입장료|성인|5천원", "어린이|무료"]],
		[["{c3}채용", "{c2}고용 상태|계약직", "{c2}근무 요일|평일", "{r2}봉급|기본|2백만원", "식대|20만원"]],
		[["{c2}업체명|새봄유통", "{c2}대표자|문채원", "{r2}신청금액|시설자금|200백만원", "운전자금|100백만원"]],
		[["하자내용|{c2}옥상 누수", "{r2}보수계획|1차|3월", "2차|5월"]],
		[["{c2}과제명|수소 저장", "주관기관|연구원|나영석", "연구비|1차|300백만원", "사업비|2차|350백만원"]],
		[["성명|라미란|사번호|20190312", "부서|영업팀|직책|팀장", "입사일|3월|학력|학사", "포상|{c3}우수사원"]],
		[["학교명|새봄초|학년/반|셋째 반", "학생명|김가|보호|이나", "체험|{c3}박물관"]],
		[["배경|이용자 급증에 따라 상담 인력이 크게 부족함", "{r2}현안|처우", "이직"]],
		[["제안이유|법률 정비", "{r2}주요내용|용어 정비", "조문 정리", "시행일|공포 후 6개월"]],
		[["기능번호|SFR-012|기능명|통합 검색", "{c4}세부 요구사항", "산출정보|결과서|관련 기관|기획과"]],
	])("writes %j without column labels", (rows) => {
		expect(render(...rows).join("\n")).not.toContain(": ");
	});

	it.each([
		[["구분|1998-2005|2006-2010", "성장률|5.1|4.2"], "구분: 성장률 | 1998-2005: 5.1 | 2006-2010: 4.2"],
		[
			["{r2}구분|2022년|2023년|{r2}비고", "(실적)|(계획)", "매출|10|20|-"],
			"구분: 매출 | 2022년 > (실적): 10 | 2023년 > (계획): 20 | 비고: -",
		],
		[["상품명|A예금|B예금", "가입대상|개인|법인"], "상품명: 가입대상 | A예금: 개인 | B예금: 법인"],
		[["상품명|A예금|B예금|C예금", "금리|a|b|c", "유의|{c3}없음"], "상품명: 금리 | A예금: a | B예금: b | C예금: c"],
		[
			["대출금액|1,000만원|2,000만원", "상환액|20만원|40만원"],
			"대출금액: 상환액 | 1,000만원: 20만원 | 2,000만원: 40만원",
		],
		[["구분|콜센터(1588-1234)|방문", "예약|가능|불가"], "구분: 예약 | 콜센터(1588-1234): 가능 | 방문: 불가"],
		[
			["성명|소속|직위|분야", "김가|서울대|교수|법학", "이나|{c3}공석"],
			"성명: 김가 | 소속: 서울대 | 직위: 교수 | 분야: 법학",
		],
		[["학번|이름|국어|수학", "1|김가|90|80", "2|{c3}결시"], "학번: 1 | 이름: 김가 | 국어: 90 | 수학: 80"],
		[["지역|{c2}인구", "|남|여", "서울|100|110"], "지역: 서울 | 인구 > 남: 100 | 인구 > 여: 110"],
		[["과목|{c2}금액", "유동자산|현금|100"], "과목: 유동자산 | 금액: 현금 > 100"],
		[
			["시간|내용|장소|발표자", "10:00|개회|대강당|김가", "12:00|{c3}점심"],
			"시간: 10:00 | 내용: 개회 | 장소: 대강당 | 발표자: 김가",
		],
		[
			["방식|장점|단점|사례", "가형|빠름|비쌈|서울", "결론|{c3}가형"],
			"방식: 가형 | 장점: 빠름 | 단점: 비쌈 | 사례: 서울",
		],
		[
			["시설|요일|시간|요금", "수영장|평일|오전|무료", "탁구장|주말|오후|유료", "볼링장|{c3}휴관"],
			"시설: 수영장 | 요일: 평일 | 시간: 오전 | 요금: 무료",
		],
		[
			["비교항목|당사|타사 가|타사 나다", "보증기간|3년|2년|1년", "설치비|{c3}무상"],
			"비교항목: 보증기간 | 당사: 3년 | 타사 가: 2년 | 타사 나다: 1년",
		],
		[
			["연도|매출|이익|비고란", "2021년|100|10|5", "2022년|120|12|6", "2023년|{c3}비공개"],
			"연도: 2021년 | 매출: 100 | 이익: 10 | 비고란: 5",
		],
		[["연도|주요 연혁", "{r2}2021|회사 설립", "본사 이전"], "연도: 2021 | 주요 연혁: 회사 설립"],
		[
			["은행명|국민|신한|하나", "금리|3.1%|3.2%|3.0%", "대상|{c3}직장인"],
			"은행명: 금리 | 국민: 3.1% | 신한: 3.2% | 하나: 3.0%",
		],
		[
			["상품명|든든적금|아이통장|청년도약", "금리|상|중|하", "기간|중|하|상", "한도|하|상|중", "대상|{c3}직장인"],
			"상품명: 금리 | 든든적금: 상 | 아이통장: 중 | 청년도약: 하",
		],
		[["수집 항목|이용 목적", "{r2}이름|확인", "발송", "주소|배송"], "수집 항목: 이름 | 이용 목적: 확인"],
		[["항목|상태", "{r2}사업명|양호", "보통", "기간|불량"], "항목: 사업명 | 상태: 양호"],
		[["지역|{c2}인구", "연락처|100|110", "면적|50|52"], "지역: 연락처 | 인구: 100 > 110"],
		[
			["성명|소속|역할|직위", "김가|서울대|책임자|교수", "이나|부산대|담당자|강사"],
			"성명: 김가 | 소속: 서울대 | 역할: 책임자 | 직위: 교수",
		],
		[
			["현행|개정안|비고", "제1조|제2조|자구수정", "{c2}제2조 생략|동일"],
			"현행: 제1조 | 개정안: 제2조 | 비고: 자구수정",
		],
		[
			["구분|{c2}내용", "사업명|{c2}월세 지원", "{r2}지원내용|월세|20만원", "기간|1년"],
			"구분: 사업명 | 내용: 월세 지원",
		],
		[
			["{c2}비목|산출내역", "{r2}직접비|인건비|3명", "재료비|시약", "{c2}간접비|10%"],
			"비목: 직접비 > 인건비 | 산출내역: 3명",
		],
		[["가게|{c2}메뉴", "가나|국수|김밥", "다라|냉면|만두", "마바|{c2}휴업"], "가게: 가나 | 메뉴: 국수 > 김밥"],
		[
			["도서명|저자|출판사|가격", "{r2}토지|{r2}박경리|가나|15원", "다라|16원"],
			"도서명: 토지 | 저자: 박경리 | 출판사: 가나 | 가격: 15원",
		],
		[["질문|답변", "{r2}성명|김가", "이나", "주소|서울"], "질문: 성명 | 답변: 김가"],
		[["{c2}물건|가치", "가위|{c2}모름", "나무|돌|높음"], "물건: 나무 > 돌 | 가치: 높음"],
		[["{c2}대상|요금", "{r2}개인|성인|5천원", "어린이|3천원", "{c2}단체|2천원"], "대상: 개인 > 성인 | 요금: 5천원"],
		[["단원|{c3}내용", "가|나|다|라", "마|바|사|아"], "단원: 가 | 내용: 나 > 다 > 라"],
		[
			["평가항목|가나사|금액|A4사", "기술|상|중|하", "가격|{c3}같음"],
			"평가항목: 기술 | 가나사: 상 | 금액: 중 | A4사: 하",
		],
		[
			["성명|모임|몫|평판", "김가|상|책임자|하", "이나|중|연구원|상"],
			"성명: 김가 | 모임: 상 | 몫: 책임자 | 평판: 하",
		],
		[
			["성명|모임|몫|평판", "김가|상|담당자|하", "이나|중|연구원|상"],
			"성명: 김가 | 모임: 상 | 몫: 담당자 | 평판: 하",
		],
		[
			["나라|G20|회원|모임", "한국|상|중|하", "일본|{c3}같음", "중국|중|중|하"],
			"나라: 한국 | G20: 상 | 회원: 중 | 모임: 하",
		],
		[["성명|1형|2호|기타", "김가|상|중|하", "이나|중|하|상"], "성명: 김가 | 1형: 상 | 2호: 중 | 기타: 하"],
		[
			["사업명|2024년|성과|1분기", "도로|상|중|하", "교량|중|하|상"],
			"사업명: 도로 | 2024년: 상 | 성과: 중 | 1분기: 하",
		],
		[
			["성명|1차 시험|면접|최종 판정", "김가|합격|우수|선발", "이나|결시|{c2}없음"],
			"성명: 김가 | 1차 시험: 합격 | 면접: 우수 | 최종 판정: 선발",
		],
		[
			["모델명|A4 출력|양면 인쇄|무선", "가100|가능|가능|불가", "다300|가능|불가|가능", "나200|{c3}단종"],
			"모델명: 가100 | A4 출력: 가능 | 양면 인쇄: 가능 | 무선: 불가",
		],
		[
			["상품명|2명|4명|단체", "가족권|10|20|협의", "일반권|15|30|협의", "학생권|{c3}중단"],
			"상품명: 가족권 | 2명: 10 | 4명: 20 | 단체: 협의",
		],
		[["단계|{c2}내용", "준비|{c2}수요 조사", "실행|공고|심사", "종료|{c2}평가"], "단계: 준비 | 내용: 수요 조사"],
		[["{c2}세목|세액", "{r2}지방세|재산세|120", "자동차세|85", "{c2}국세|90"], "세목: 지방세 > 재산세 | 세액: 120"],
		[
			["기관|역할|이름|내선", "{r2}가나청|책임자|김가|1001", "담당자|이나|1002"],
			"기관: 가나청 | 역할: 책임자 | 이름: 김가 | 내선: 1001",
		],
		[
			["업무|책임|수행|검토", "접수|책임자|담당자|팀장", "심사|{c3}생략"],
			"업무: 접수 | 책임: 책임자 | 수행: 담당자 | 검토: 팀장",
		],
		[
			["과제명|주관|기간|산출물", "홍보 계획|기획과|3월|책자", "교육 방안|총무과|4월|교재", "공통|{c3}협의"],
			"과제명: 홍보 계획 | 주관: 기획과 | 기간: 3월 | 산출물: 책자",
		],
		[
			["{c3}참가비", "{r2}구분|{c2}금액", "성인|아동", "일반|5|3"],
			"[참가비] 구분: 일반 | 금액 > 성인: 5 | 금액 > 아동: 3",
		],
		[
			["성명|모임|직업|평판", "김가|상|연락처|하", "이나|중|교사|상"],
			"성명: 김가 | 모임: 상 | 직업: 연락처 | 평판: 하",
		],
		[["제품|100g|할인|평판", "가나|상|중|하", "다라|중|하|상"], "제품: 가나 | 100g: 상 | 할인: 중 | 평판: 하"],
		[["성명|2024|성과|2025", "김가|상|중|하", "이나|중|하|상"], "성명: 김가 | 2024: 상 | 성과: 중 | 2025: 하"],
		[
			["{c4}이용요금", "{r2}시설|{c3}요금", "성인|청소년|어린이", "수영장|5,000|3,500|2,500"],
			"[이용요금] 시설: 수영장 | 요금 > 성인: 5,000 | 요금 > 청소년: 3,500 | 요금 > 어린이: 2,500",
		],
		[["교시|월|화|수", "1|국어|수학|영어", "점심|{c3}식사"], "교시: 1 | 월: 국어 | 화: 수학 | 수: 영어"],
		[["지역|{c2}시설", "서울|도서관|체육관", "부산|수영장|공연장"], "지역: 서울 | 시설: 도서관 > 체육관"],
		[["문제점|{c2}개선방안", "인력 부족|채용|교육"], "문제점: 인력 부족 | 개선방안: 채용 > 교육"],
		[["|{c2}평일", "구분|오전|오후", "내과|김가|이나"], "구분: 내과 | 평일 > 오전: 김가 | 평일 > 오후: 이나"],
		[
			["|{c2}전형", "구분|종합|교과", "|융합|추천", "일반고|O|X", "과고|O|X"],
			"구분: 일반고 | 전형 > 종합 > 융합: O | 전형 > 교과 > 추천: X",
		],
		[["{c2}비목|산출내역", "{r2}인건비|급여|12개월", "수당|3회"], "비목: 인건비 > 급여 | 산출내역: 12개월"],
	])("labels the columns of %j", (rows, expected) => {
		expect(render(...rows)).toContain(expected);
	});

	it.each([
		[
			["{c3}은행별 금리", "은행명|상품명|최고금리", "국민|A|3.1"],
			"[은행별 금리] 은행명: 국민 | 상품명: A | 최고금리: 3.1",
		],
		[["{c2}가전제품", "분쟁유형|해결기준", "하자|교환"], "[가전제품] 분쟁유형: 하자 | 해결기준: 교환"],
		[["{c3}매출", "제품|1분기|2분기", "가|10|9"], "[매출] 제품: 가 | 1분기: 10 | 2분기: 9"],
		[["{c3}손익", "과목|당기|전기", "매출|10|9"], "[손익] 과목: 매출 | 당기: 10 | 전기: 9"],
		[
			["{c2}해결기준|(단위: 건)", "유형|내용|비고", "하자|교환|3"],
			"[해결기준 (단위: 건)] 유형: 하자 | 내용: 교환 | 비고: 3",
		],
		[
			["{c3}예산", "{c3}(단위: 원)", "구분|2024|2025", "일반|1|2"],
			"[예산 (단위: 원)] 구분: 일반 | 2024: 1 | 2025: 2",
		],
		[["{c4}개요", "행사명|축제|장소|광장", "기간|10월|주최|한빛시"], "[개요] 행사명 | 축제 | 장소 | 광장"],
	])("reads the rows under the title of %j", (rows, expected) => {
		expect(render(...rows)).toContain(expected);
	});

	it("writes a title row that is a note once instead of using it as the caption", () => {
		expect(render("{c2}※ 부가세 포함", "구분|수량", "노트북|10")).toEqual([
			"※ 부가세 포함",
			"구분: 노트북 | 수량: 10",
		]);
	});

	it("keeps the label of an empty column even when a cell contains the same word", () => {
		expect(render("구분|비고", "은행 (비고: 잠정)|")[0]).toBe("구분 | 비고");
	});

	it.each([
		["{c2}신·구조문|{r2}비고", `${"가".repeat(300)}|${"나".repeat(300)}`, "1조|개정|-", "2조|삭제|-"],
		["|{c2}내용", `|${"가".repeat(300)}|${"나".repeat(300)}`, "1조|개정|-", "2조|삭제|-"],
	])("does not repeat long text under a merged header as a column label: %#", (...rows) => {
		const markdown = render(...rows).join("");
		expect([...markdown].filter((char) => char === "나")).toHaveLength(300);
	});

	it("does not use a first row with a very long cell as labels", () => {
		expect(render(`구분|${"가".repeat(61)}`, "a|b").at(-1)).toBe("a | b");
	});

	it("keeps rows with several long cells about as long as the source and inside the line limit", () => {
		const source = table("{c2}신·구조문 대비표", "현행|개정안", `${"가".repeat(1500)}|${"나".repeat(1500)}`);
		const { markdown } = renderDocumentTables(source);
		expect(markdown.length).toBeLessThan(source.length * 1.3);
		expect(Math.max(...lines(markdown).map(estimateLineTokens))).toBeLessThanOrEqual(MAX_LINE_TOKENS);
		expect([...markdown].filter((char) => char === "나")).toHaveLength(1500);
	});

	it("starts a page on the first data row when the page begins with a blank row under the header", () => {
		const result = renderDocumentTables(table("성명|나이", "|", "김가|10", "이나|20"));
		const spans = [{ page: 2, lineStart: 3, lineEnd: 6 }];
		expect(result.remapPages({ mode: "layout", spans }).spans).toEqual([{ page: 2, lineStart: 1, lineEnd: 2 }]);
	});

	const captioned = (above: string[]) => {
		const rows = table("구분|값", "a|1");
		return lines(renderDocumentTables([...above, rows].join("\n")).markdown).at(-1);
	};

	it.each([
		"및 관련 법령에 따른 지원 대상은",
		"민간 협력을 확대하고, 지원 체계를",
		"사업계획에 반영하고",
		"세부 내역은 아래와 같음",
		"세부 추진일정은 다음과 같다:",
		"- 고용률이 지속 상승하고 있음",
		"상기 금액은 부가세 포함 금액임",
		"결과를 공개함",
		"기한 내 제출하여 주시기 바람",
		"아래 표를 확인해 주세요",
		"○ 수출 실적은 전년 대비 10% 증가",
		"† 잠정치",
		"1) 괄호 안은 전년 대비 증감률",
		"〈자료〉 통계청",
		"[ ○ : 가능, × : 불가 ]",
		"담당: 홍길동 02-120-1001",
		"The data is provided as is",
		"하반기 이용자가 상반기보다 많았으며",
		"각 지역별 이용자 수를 살펴보면",
		"신청서는 방문 또는 우편으로 제출할 것",
		"자세한 사항은 누리집을 참조하십시오",
		"변경 내용을 확인하시고 신청하세요!",
		"자세한 내용은 붙임 참조",
		"가는 ".repeat(20000),
		"사업 기간 중 발생한 비용만 인정하되",
		"전년 대비 이용자가 크게 늘어난 반면",
		"지원금은 예산 범위 내에서 차등 지급",
		"관련 법령에 따라",
		"이용자 수가 줄어들고 있어",
		"이해도를 높이기 위해",
		"시행령 제12조에 의거",
		"사업비가 증액되어",
		"이용자가 크게 늘어남",
		"매출이 점차 많아짐",
		"출처 - 한국은행",
		"자료: 금융감독원",
		"주석: 별도 기준",
		"2024년 6월말 기준",
		"문의처: 총무과",
		"이하 여백",
		"페이지 3 / 10",
		"Applicants must submit the form",
		"이용자 수는 꾸준한 증가 추세",
		"교통비는 별도",
		"<br>",
		"가".repeat(100),
	])("does not use the line %j as a caption", (line) => {
		expect(captioned([line])).toBe("구분: a | 값: 1");
	});

	it.each([
		[["<표 2-1> 인구 현황"], "<표 2-1> 인구 현황"],
		[["(별표 1) 부과기준"], "(별표 1) 부과기준"],
		[["iPhone 판매 현황"], "iPhone 판매 현황"],
		[["신고 및 공고"], "신고 및 공고"],
		[["무역 적자의 해결 방안은?"], "무역 적자의 해결 방안은?"],
		[["2024년 지원 기준"], "2024년 지원 기준"],
		[["## 신청은 어떻게 하는"], "신청은 어떻게 하는"],
		[["기관별 책임"], "기관별 책임"],
		[["건축물 도면"], "건축물 도면"],
		[["e-나라지표 현황"], "e-나라지표 현황"],
		[["참고: 업권별 현황"], "참고: 업권별 현황"],
		[["예산 총괄", "", "(단위: 원)", ""], "예산 총괄"],
	])("uses the title in %j as the caption", (above, caption) => {
		expect(captioned(above)).toBe(`[${caption}] 구분: a | 값: 1`);
	});
});
