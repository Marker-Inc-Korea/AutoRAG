import { describe, expect, it } from "vitest";
import * as XLSX from "xlsx";
import { createDefaultParserRegistry } from "../../src/parser/defaults.ts";
import { ParseError } from "../../src/parser/errors.ts";
import { SpreadsheetParser } from "../../src/parser/spreadsheet.ts";
import { estimateLineTokens, MAX_HEADER_TOKENS, MAX_LINE_TOKENS } from "../../src/parser/spreadsheet-render.ts";
import {
	createBudgetWorkbook,
	createDetailWorkbook,
	createFormWorkbook,
	createLongWorkbook,
	createNumberFormatWorkbook,
	createSideNoteWorkbook,
	createStackedWorkbook,
	createUncachedFormulaWorkbook,
	createWideWorkbook,
	type SpreadsheetBookType,
	writeWorkbook,
} from "../fixtures/spreadsheets.ts";

async function parse(
	workbook: XLSX.WorkBook,
	bookType: SpreadsheetBookType = "xlsx",
	parser = new SpreadsheetParser(),
) {
	return parser.parse({ virtualPath: `/docs/book.${bookType}`, bytes: writeWorkbook(workbook, bookType) });
}

function lines(markdown: string): string[] {
	return markdown.split("\n");
}

function lineContaining(markdown: string, needle: string): string {
	const found = lines(markdown).filter((line) => line.includes(needle));
	expect(found, needle).toHaveLength(1);
	return found[0] as string;
}

describe("SpreadsheetParser routing", () => {
	it("owns the Excel and OpenDocument workbook extensions in the default registry", () => {
		const registry = createDefaultParserRegistry();
		for (const path of [
			"/docs/a.xlsx",
			"/docs/a.xlsm",
			"/docs/a.xlsb",
			"/docs/a.xls",
			"/docs/a.ods",
			"/docs/A.XLSX",
		]) {
			expect(registry.getForVirtualPath(path)?.name, path).toBe("spreadsheet");
		}
	});

	it("reports the workbook format it parsed", async () => {
		const parsed = await parse(createStackedWorkbook(), "xls");
		expect(parsed.metadata).toEqual({ parser: "spreadsheet", format: "xls" });
	});
});

function splitTableCells(line: string): string[] {
	const inner = line.replace(/^\| /, "").replace(/ \|$/, "");
	return inner.split(/(?<!\\) \| /);
}

describe("SpreadsheetParser renders compact single-header tables", () => {
	it("binds values to a single header row below a merged title and an empty row", async () => {
		const { markdown } = await parse(createDetailWorkbook());
		const allLines = lines(markdown);

		expect(allLines.filter((line) => line === "### 2026년 세부 예산 편성 내역 (단위: 원)")).toHaveLength(1);
		expect(
			allLines.filter((line) => line === "| Row | 구분 | 비목 | 세목 | 산출근거 | 편성액 | 비고 |"),
		).toHaveLength(1);
		expect(allLines.filter((line) => line === "|---|---|---|---|---|---|---|")).toHaveLength(1);
		expect(lineContaining(markdown, "외부전문가활용비")).toBe(
			"| 354 | 직접비 | 외부전문가활용비 | 자문료 | 자문 3회 × 105,000 | 315000 |  |",
		);
		expect(allLines.filter((line) => /^\| \d+ \|/.test(line))).toHaveLength(400);
		expect(markdown.match(/편성액/g)).toHaveLength(1);
	});

	it("renders cached formula results with their number formats and repeats merged row keys", async () => {
		const { markdown } = await parse(createBudgetWorkbook());

		expect(lineContaining(markdown, "2026년 연구개발비 편성표 (단위: 천원)")).toBe(
			"### 2026년 연구개발비 편성표 (단위: 천원)",
		);
		expect(lineContaining(markdown, "| 비율(%) |")).toBe(
			"| Row | 구분 | 비목 | 산출근거 | 편성액 | 비율(%) | 비고 |",
		);
		expect(lineContaining(markdown, "| 인건비 |")).toBe(
			"| 4 | 직접비 (comment: 내부 인력 3명 기준) | 인건비 | 책임 1명 × 12월 / 참여 2명 × 12월 | 742,000 | 32.1% | 내부 |",
		);
		expect(lineContaining(markdown, "| 연구장비비 |")).toBe(
			"| 5 | 직접비 | 연구장비비 | GPU 서버 1식 | 1,200,000 |  |  |",
		);
		expect(lineContaining(markdown, "| 합계 |")).toBe("| 8 | 합계 |  |  | 2,310,000 |  |  |");
	});

	it("names columns under a two-level merged header", async () => {
		const { markdown } = await parse(createBudgetWorkbook());
		const header = lineContaining(markdown, "상반기 > 1월");
		const row = lineContaining(markdown, "| 연구수당 |");

		expect(header.startsWith("| Row | 비목 | 상반기 > 1월 | ")).toBe(true);
		expect(header.endsWith(" | 하반기 > 12월 |")).toBe(true);
		expect(splitTableCells(header)).toHaveLength(14);
		expect(splitTableCells(row)).toHaveLength(14);
		expect(row.startsWith("| 3 | 연구수당 | 61833 | ")).toBe(true);
		expect(row.endsWith(" | 61837 |")).toBe(true);
	});

	it("splits tables stacked on one sheet and labels each with its own title and header", async () => {
		const { markdown } = await parse(createStackedWorkbook());

		expect(lineContaining(markdown, "국내출장")).toBe("### 국내출장");
		expect(lineContaining(markdown, "| 출장지 |")).toBe("| Row | 일자 | 출장지 | 금액 |");
		expect(lineContaining(markdown, "부산")).toBe("| 3 | 2026-03-02 | 부산 | 120000 |");
		expect(lineContaining(markdown, "해외출장")).toBe("### 해외출장");
		expect(lineContaining(markdown, "| 체재비 |")).toBe("| Row | 일자 | 국가 | 항공료 | 체재비 |");
		expect(lineContaining(markdown, "일본")).toBe("| 9 | 2026-05-20 | 일본 | 450000 | 630000 |");
	});

	it("keeps form-style label/value rows as written instead of inventing column labels", async () => {
		const { markdown } = await parse(createFormWorkbook());

		expect(lineContaining(markdown, "연구개발과제 신청서")).toBe("### 연구개발과제 신청서");
		expect(lineContaining(markdown, "연구책임자")).toBe("[신청서!A3:D3] 주관기관 | 마커 | 연구책임자 | 홍길동");
		expect(lineContaining(markdown, "총 연구비")).toBe(
			"[신청서!A4:D4] 총 연구기간 | 2026.01.01~2026.12.31 | 총 연구비 | 2,310,000",
		);
		expect(markdown).not.toContain("과제명: 주관기관");
		expect(lineContaining(markdown, "참여연구원")).toBe("### 참여연구원");
		expect(lineContaining(markdown, "| 참여율 |")).toBe("| Row | 성명 | 소속 | 역할 | 참여율 |");
		expect(lineContaining(markdown, "김철수")).toBe("| 8 | 김철수 | 마커 | 공동연구원 | 50% |");
	});

	it("slices an ultra-wide table into column-group sub-tables with repeated row key and bounded lines", async () => {
		const { markdown } = await parse(createWideWorkbook());
		const allLines = lines(markdown);
		const headers = allLines.filter((line) => line.startsWith("| Row | 구분 | "));
		const laborRows = allLines.filter((line) => line.startsWith("| 2 | 인건비 | "));

		expect(headers.length).toBeGreaterThan(1);
		expect(laborRows).toHaveLength(headers.length);
		for (const line of allLines)
			expect(estimateLineTokens(line), line.slice(0, 40)).toBeLessThanOrEqual(MAX_LINE_TOKENS);
		for (const header of headers) {
			const headerIndex = allLines.indexOf(header);
			const separator = allLines[headerIndex + 1] as string;
			expect(estimateLineTokens(header) + estimateLineTokens(separator)).toBeLessThanOrEqual(MAX_HEADER_TOKENS);
		}
		expect(markdown.match(/세부사업\d{3} 집행액/g)).toHaveLength(250);
		for (let index = 1; index <= 250; index++) {
			expect(markdown.match(new RegExp(`세부사업${String(index).padStart(3, "0")} 집행액`, "g"))).toHaveLength(1);
		}
		const targetHeader = lineContaining(markdown, "세부사업237 집행액");
		const targetHeaderIndex = allLines.indexOf(targetHeader);
		const targetRow = allLines[targetHeaderIndex + 2] as string;
		const colIndex = splitTableCells(targetHeader).indexOf("세부사업237 집행액");
		expect(splitTableCells(targetRow)[1]).toBe("인건비");
		expect(splitTableCells(targetRow)[colIndex]).toBe("4321987");
	});

	it.each([
		["ASCII", "X".repeat(1600)],
		["mixed Unicode", "한😀".repeat(200)],
		["nearly full", "Y".repeat(1510)],
	])("keeps a long %s first cell intact across bounded table rows", async (_, key) => {
		const sheet = XLSX.utils.aoa_to_sheet([
			["Item", "Qty"],
			[key, 100],
			["Nut", 200],
			["Pin", 300],
		]);
		const workbook = XLSX.utils.book_new();
		XLSX.utils.book_append_sheet(workbook, sheet, "Parts");
		const { markdown } = await parse(workbook);
		const allLines = lines(markdown);
		const row2Lines = allLines.filter((line) => line.startsWith("| 2 | "));

		expect(allLines.filter((line) => line === "| Row | Item | Qty |")).toHaveLength(1);
		expect(row2Lines.length).toBeGreaterThanOrEqual(1);
		for (const line of allLines) expect(estimateLineTokens(line)).toBeLessThanOrEqual(MAX_LINE_TOKENS);
		for (const line of row2Lines) expect(splitTableCells(line)).toHaveLength(3);
		const reassembledKey = row2Lines.map((line) => splitTableCells(line)[1]).join("");
		const qtyValues = row2Lines.map((line) => splitTableCells(line)[2]).filter((value) => value !== "");
		expect(reassembledKey).toBe(key);
		expect(qtyValues).toEqual(["100"]);
		expect(lineContaining(markdown, "Nut")).toBe("| 3 | Nut | 200 |");
		expect(lineContaining(markdown, "Pin")).toBe("| 4 | Pin | 300 |");
	});

	it("splits an oversized non-key cell while repeating the row key on continuation rows", async () => {
		const longNote = "한글메모".repeat(300);
		const sheet = XLSX.utils.aoa_to_sheet([
			["항목", "설명", "금액"],
			["서버비", longNote, 500000],
			["회선비", "월정액", 120000],
			["유지비", "연간계약", 300000],
		]);
		const workbook = XLSX.utils.book_new();
		XLSX.utils.book_append_sheet(workbook, sheet, "내역");
		const { markdown } = await parse(workbook);
		const allLines = lines(markdown);
		const row2Lines = allLines.filter((line) => line.startsWith("| 2 | "));

		expect(row2Lines.length).toBeGreaterThan(1);
		for (const line of allLines) expect(estimateLineTokens(line)).toBeLessThanOrEqual(MAX_LINE_TOKENS);
		for (const line of row2Lines) {
			const cells = splitTableCells(line);
			expect(cells).toHaveLength(4);
			expect(cells[1]).toBe("서버비");
		}
		expect(row2Lines.map((line) => splitTableCells(line)[2]).join("")).toBe(longNote);
		expect(row2Lines.map((line) => splitTableCells(line)[3]).filter((value) => value !== "")).toEqual(["500000"]);
	});

	it("escapes literal pipes in headers, values, and comments without breaking column counts", async () => {
		const sheet = XLSX.utils.aoa_to_sheet([
			["구분|분류", "설명", "금액"],
			["직접|간접", "A | B | C", 1000],
			["일반", "정상", 2000],
			["기타", "단순", 3000],
		]);
		sheet.A2.c = [{ a: "작성자", t: "조건1 | 조건2" }];
		const workbook = XLSX.utils.book_new();
		XLSX.utils.book_append_sheet(workbook, sheet, "파이프");
		const { markdown } = await parse(workbook);
		const header = lineContaining(markdown, "구분\\|분류");
		const row2 = lineContaining(markdown, "A \\| B \\| C");

		expect(header).toBe("| Row | 구분\\|분류 | 설명 | 금액 |");
		expect(row2).toBe("| 2 | 직접\\|간접 (comment: 조건1 \\| 조건2) | A \\| B \\| C | 1000 |");
		expect(splitTableCells(header)).toHaveLength(4);
		expect(splitTableCells(row2)).toHaveLength(4);
	});

	it("renders a 30-column by 5,000-row Korean workbook compactly without repeating column headers per row", async () => {
		const headers = [
			"관리번호",
			"부서명",
			"사업구분",
			"과제명",
			"담당자",
			"계약처",
			"품목분류",
			"품목명",
			"규격사양",
			"단위",
			"수량",
			"단가",
			"공급가액",
			"부가세액",
			"합계금액",
			"예산과목",
			"집행구분",
			"결의일자",
			"지급일자",
			"계좌번호",
			"승인상태",
			"검수자",
			"검수일자",
			"전표번호",
			"프로젝트코드",
			"원가센터",
			"세목코드",
			"집행률",
			"잔액금액",
			"비고사항",
		];
		const rows: unknown[][] = [["2026년 전사 집행 실적 대장 (단위: 원)"], [], headers];
		for (let i = 0; i < 5000; i++) {
			rows.push([
				`M-${String(i + 1).padStart(5, "0")}`,
				i % 2 === 0 ? "연구개발팀" : "경영지원팀",
				"직접비",
				`AI 검색 고도화 과제 ${i % 20}`,
				`홍길동${i % 50}`,
				`협력사${i % 30}`,
				"전산장비",
				`서버부품-${i % 100}`,
				"표준규격",
				"식",
				(i % 10) + 1,
				120000 + (i % 50) * 1000,
				1200000 + i * 100,
				120000 + i * 10,
				1320000 + i * 110,
				"연구장비비",
				"법인카드",
				"2026-03-15",
				"2026-03-20",
				"110-123-456789",
				"승인완료",
				`이검수${i % 10}`,
				"2026-03-18",
				`SLIP-${i + 1}`,
				`PRJ-${(i % 15) + 1}`,
				`CC-${(i % 8) + 1}`,
				`ACC-${(i % 12) + 1}`,
				"85.5%",
				5000000 - i * 100,
				i % 5 === 0 ? "긴급집행" : "",
			]);
		}
		const sheet = XLSX.utils.aoa_to_sheet(rows);
		sheet["!merges"] = [XLSX.utils.decode_range("A1:AD1")];
		const workbook = XLSX.utils.book_new();
		XLSX.utils.book_append_sheet(workbook, sheet, "집행실적");
		const { markdown } = await parse(workbook);
		const allLines = lines(markdown);

		expect(allLines.filter((line) => line === "### 2026년 전사 집행 실적 대장 (단위: 원)")).toHaveLength(1);
		for (const label of headers.slice(1)) {
			expect(markdown.match(new RegExp(`\\| ${label} \\|`, "g")), label).toHaveLength(1);
		}
		for (const line of allLines) expect(estimateLineTokens(line)).toBeLessThanOrEqual(MAX_LINE_TOKENS);
		expect(Buffer.byteLength(markdown, "utf8")).toBeLessThan(2_000_000);
		expect(markdown).toContain("M-05000");
	});

	it("continues a table header across a blank row gap without repeating the caption heading", async () => {
		const sheet = XLSX.utils.aoa_to_sheet([
			["2026년 매출 내역"],
			["품목", "수량", "금액"],
			["노트북", 2, 3000000],
			["모니터", 4, 1600000],
			["키보드", 10, 800000],
			[],
			["마우스", 10, 400000],
			["허브", 5, 250000],
		]);
		const workbook = XLSX.utils.book_new();
		XLSX.utils.book_append_sheet(workbook, sheet, "매출");
		const { markdown } = await parse(workbook);
		const allLines = lines(markdown);

		expect(allLines.filter((line) => line === "### 2026년 매출 내역")).toHaveLength(1);
		expect(allLines.filter((line) => line === "| Row | 품목 | 수량 | 금액 |")).toHaveLength(2);
		expect(lineContaining(markdown, "마우스")).toBe("| 7 | 마우스 | 10 | 400000 |");
		expect(lineContaining(markdown, "허브")).toBe("| 8 | 허브 | 5 | 250000 |");
	});
});

describe("SpreadsheetParser workbook structure and values", () => {
	it("renders each sheet under its own heading, marks hidden sheets, and keeps small key/value sheets as rows", async () => {
		const { markdown } = await parse(createBudgetWorkbook());
		const allLines = lines(markdown);

		expect(allLines.filter((line) => line.startsWith("## "))).toEqual([
			"## 개요",
			"## 예산총괄",
			"## 월별집행계획",
			"## 인원별상세",
			"## Lookup (hidden)",
		]);
		expect(lineContaining(markdown, "수행기관")).toBe("[개요!A3:C3] 수행기관 | 마커 | 주관");
		const staffHeader = lineContaining(markdown, "| 항목18 |");
		const staffRow = lineContaining(markdown, "| 직원30 |");
		const colIndex = splitTableCells(staffHeader).indexOf("항목18");
		expect(splitTableCells(staffRow)[colIndex]).toBe("987654");
	});

	it("shows a note merged across rows and columns once instead of repeating it on every row", async () => {
		const { markdown } = await parse(createSideNoteWorkbook());

		expect(lineContaining(markdown, "| 일련번호 |")).toBe(
			"| Row | 일련번호 | 거래일시 | 거래 내용 | 입금액 | 출금액 | 작성방법 |",
		);
		expect(lineContaining(markdown, "01-01")).toBe(
			"| 2 | 01-01 | 2026-03-03 | 회비 입금 | 20000 |  | <일련번호 작성방법> 사업번호-거래순서 |",
		);
		expect(lineContaining(markdown, "01-02")).toBe("| 3 | 01-02 | 2026-03-04 | 회비 입금 | 20000 |  |  |");
		expect(markdown.match(/작성방법/g)).toHaveLength(2);
	});

	it("keeps scaled, locale and general number formats honest", async () => {
		const { markdown } = await parse(createNumberFormatWorkbook());
		const values = lines(markdown)
			.filter((line) => /^\| \d+ \|/.test(line))
			.map((line) => splitTableCells(line)[1]);

		expect(values).toEqual([
			"742,000원",
			"742천원 (742000)",
			"4백만원 (3500000)",
			"-742,000",
			"32.1%",
			"2026-07-01",
			"1234",
			"123456789012",
			"0.3",
		]);
	});

	it("preserves exact short decimals alongside integer-rounded display formats without bloating long floats", async () => {
		const sheet = XLSX.utils.aoa_to_sheet([
			["항목", "평균연수입", "비율", "정밀도"],
			["분양", 738.53, 0.5635514018691589, 12.3456789],
			["주문", 744, 0.321, 915.25],
			["임대", 477.125, 0.15, 492],
		]);
		sheet.B2.z = "#,##0";
		sheet.C2.z = "0.0%";
		sheet.D2.z = "0.0";
		sheet.B3.z = "#,##0";
		sheet.C3.z = "0.0%";
		sheet.D3.z = "#,##0";
		sheet.B4.z = "#,##0";
		sheet.C4.z = "0.0%";
		sheet.D4.z = "#,##0";
		const workbook = XLSX.utils.book_new();
		XLSX.utils.book_append_sheet(workbook, sheet, "소득");
		const { markdown } = await parse(workbook);
		expect(lineContaining(markdown, "분양")).toBe("| 2 | 분양 | 739 (738.53) | 56.4% | 12.3 |");
		expect(lineContaining(markdown, "주문")).toBe("| 3 | 주문 | 744 | 32.1% | 915 (915.25) |");
		expect(lineContaining(markdown, "임대")).toBe("| 4 | 임대 | 477 (477.125) | 15.0% | 492 |");
	});

	it("shows the formula when a formula cell has no saved result", async () => {
		const { markdown } = await parse(createUncachedFormulaWorkbook());

		expect(lineContaining(markdown, "| 비목 |")).toBe("| Row | 비목 | 편성액 |");
		expect(lineContaining(markdown, "소계")).toBe("| 4 | 소계 | =SUM(B2:B3) |");
	});

	it.each(["xlsm", "xlsb", "xls", "ods"] as const)(
		"reads %s workbooks with the same table rendering",
		async (bookType) => {
			const { markdown } = await parse(createBudgetWorkbook(), bookType);

			expect(lineContaining(markdown, "2026년 연구개발비 편성표 (단위: 천원)")).toBe(
				"### 2026년 연구개발비 편성표 (단위: 천원)",
			);
			const row = lineContaining(markdown, "| 인건비 |");
			expect(row).toMatch(/^\| 4 \| 직접비.* \| 인건비 \| .* \| 742,000 \| 32\.12?% \| 내부 \|$/);
			expect(lineContaining(markdown, "| 연구장비비 |")).toBe(
				"| 5 | 직접비 | 연구장비비 | GPU 서버 1식 | 1,200,000 |  |  |",
			);
		},
	);

	it("indexes the first rows of an oversized sheet and says how many it kept", async () => {
		const parsed = await parse(createLongWorkbook(120), "xlsx", new SpreadsheetParser({ maxRowsPerSheet: 50 }));

		expect(parsed.markdown).toContain("| 50 | ORD-000048 | 1048 |");
		expect(parsed.markdown).not.toContain("ORD-000049");
		expect(parsed.diagnostics).toEqual([
			{ code: "parser-warning", severity: "warning", message: 'sheet "주문": indexed the first 50 of 121 rows' },
		]);
	});

	it.each(["/docs/크레딧 내역.xlsx", "/docs/거래내역.xls"])(
		"reads %s when it is really an HTML table saved by a web export, keeping its text as written",
		async (virtualPath) => {
			const html = [
				"",
				"<style>td{mso-number-format:\\@}</style>",
				"<table><tr><td>거래일자</td><td>내역</td><td>금액</td></tr>",
				"<tr><td>2023-06-01</td><td>크레딧 충전</td><td>50,000</td></tr>",
				"<tr><td>2023-06-02</td><td>사용</td><td>-12,000</td></tr>",
				"<tr><td>2023-06-08</td><td>사용</td><td>-8,000</td></tr></table>",
			].join("\r\n");
			const { markdown } = await new SpreadsheetParser().parse({ virtualPath, bytes: Buffer.from(html, "utf8") });

			expect(lineContaining(markdown, "| 거래일자 |")).toBe("| Row | 거래일자 | 내역 | 금액 |");
			expect(lineContaining(markdown, "크레딧 충전")).toBe("| 2 | 2023-06-01 | 크레딧 충전 | 50,000 |");
		},
	);

	it.each([
		["/docs/a.xlsx", Buffer.from("not a workbook")],
		["/docs/a.ods", Buffer.from("PK\u0003\u0004 truncated zip")],
		["/docs/a.xls", Buffer.from("not xls")],
		["/docs/a.xls", Buffer.from([0xd0, 0xcf, 0x11, 0xe0, 0xa1, 0xb1, 0x1a, 0xe1, 0, 0, 0, 0])],
	])("rejects %s bytes that are not a readable workbook with a typed parse error", async (virtualPath, bytes) => {
		await expect(new SpreadsheetParser().parse({ virtualPath, bytes })).rejects.toBeInstanceOf(ParseError);
	});

	it("parses Hancom HCell workbooks whose sharedStrings contain custom rich-text tags", async () => {
		const cfb = XLSX.CFB.utils.cfb_new();
		const add = (path: string, xml: string) => XLSX.CFB.utils.cfb_add(cfb, path, Buffer.from(xml, "utf8"));
		add(
			"[Content_Types].xml",
			'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>' +
				'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">' +
				'<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>' +
				'<Default Extension="xml" ContentType="application/xml"/>' +
				'<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>' +
				'<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>' +
				'<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' +
				"</Types>",
		);
		add(
			"_rels/.rels",
			'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>' +
				'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' +
				'<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>' +
				"</Relationships>",
		);
		add(
			"xl/workbook.xml",
			'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>' +
				'<x:workbook xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:x="http://schemas.openxmlformats.org/spreadsheetml/2006/main">' +
				'<x:sheets><x:sheet name="정규 교원수" sheetId="1" r:id="rId1"/></x:sheets></x:workbook>',
		);
		add(
			"xl/_rels/workbook.xml.rels",
			'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>' +
				'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' +
				'<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>' +
				'<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>' +
				"</Relationships>",
		);
		add(
			"xl/sharedStrings.xml",
			'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>' +
				'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:hs="http://schemas.haansoft.com/office/spreadsheet/8.0" count="3" uniqueCount="3">' +
				'<si><r><rPr><hs:size val="11"/></rPr><t>구분</t></r></si>' +
				'<si><r><rPr><hs:size val="11"/></rPr><t>유치원</t></r></si>' +
				'<si><r><rPr><hs:size val="11"/></rPr><t>초등학교</t></r></si>' +
				"</sst>",
		);
		add(
			"xl/worksheets/sheet1.xml",
			'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>' +
				'<x:worksheet xmlns:x="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><x:sheetData>' +
				'<x:row r="1"><x:c r="A1" t="s"><x:v>0</x:v></x:c><x:c r="B1"><x:v>2024</x:v></x:c></x:row>' +
				'<x:row r="2"><x:c r="A2" t="s"><x:v>1</x:v></x:c><x:c r="B2"><x:v>12821</x:v></x:c></x:row>' +
				'<x:row r="3"><x:c r="A3" t="s"><x:v>2</x:v></x:c><x:c r="B3"><x:v>45045</x:v></x:c></x:row>' +
				'<x:row r="4"><x:c r="A4" t="s"><x:v>1</x:v></x:c><x:c r="B4"><x:v>12642</x:v></x:c></x:row>' +
				"</x:sheetData></x:worksheet>",
		);
		const zipBytes = XLSX.CFB.write(cfb, { type: "buffer", fileType: "zip" }) as Buffer;
		const { markdown } = await new SpreadsheetParser().parse({ virtualPath: "/docs/hcell.xlsx", bytes: zipBytes });
		expect(markdown).toContain("## 정규 교원수");
		expect(markdown).toContain("| Row | 구분 | 2024 |");
		expect(markdown).toContain("| 2 | 유치원 | 12821 |");
		expect(markdown).toContain("| 3 | 초등학교 | 45045 |");
	});
});
