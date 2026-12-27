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
