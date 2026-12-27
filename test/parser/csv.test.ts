import { describe, expect, it } from "vitest";
import { CsvParser } from "../../src/parser/csv.ts";
import { createDefaultParserRegistry } from "../../src/parser/defaults.ts";
import { estimateLineTokens, MAX_LINE_TOKENS } from "../../src/parser/spreadsheet-render.ts";
import {
	createBudgetCsv,
	createLongCsv,
	createOperatingCostCsv,
	createSemicolonCsv,
	createStackedCsv,
	createStaffTsv,
	createVerbatimCsv,
} from "../fixtures/spreadsheets.ts";

async function parse(virtualPath: string, content: string | Uint8Array, parser = new CsvParser()) {
	return parser.parse({ virtualPath, bytes: typeof content === "string" ? Buffer.from(content, "utf8") : content });
}

function lineContaining(markdown: string, needle: string): string {
	const found = markdown.split("\n").filter((line) => line.includes(needle));
	expect(found, needle).toHaveLength(1);
	return found[0] as string;
}

describe("CsvParser routing", () => {
	it("owns .csv and .tsv in the default registry", () => {
		const registry = createDefaultParserRegistry();
		for (const path of ["/docs/a.csv", "/docs/a.tsv", "/docs/A.CSV"]) {
			expect(registry.getForVirtualPath(path)?.name, path).toBe("csv");
		}
	});

	it("names the file as the sheet and reports the format", async () => {
		const parsed = await parse("/docs/인원현황.tsv", createStaffTsv());

		expect(parsed.markdown.split("\n")[0]).toBe("## 인원현황");
		expect(parsed.metadata).toEqual({ parser: "csv", format: "tsv" });
	});
});

describe("CsvParser renders compact single-header tables", () => {
	it("keeps a row at the exact token limit intact on one line", async () => {
		const key = "X".repeat(1522);
		const { markdown } = await parse("/docs/Parts.csv", `Item,Qty\n${key},100\nNut,200\nPin,300\n`);
		const row = lineContaining(markdown, "100");

		expect(row).toBe(`| 2 | ${key} | 100 |`);
		expect(estimateLineTokens(row)).toBe(MAX_LINE_TOKENS);
	});

	it("splits a standalone value without losing its cell address or text", async () => {
		const value = "abcdefgh".repeat(500);
		const { markdown } = await parse("/docs/notes.csv", value);
		const parts = markdown.split("\n").filter((line) => line.startsWith("[notes!A1] "));

		expect(parts.length).toBeGreaterThan(1);
		for (const line of parts) expect(estimateLineTokens(line)).toBeLessThanOrEqual(MAX_LINE_TOKENS);
		expect(parts.map((line) => line.slice("[notes!A1] ".length)).join("")).toBe(value);
	});

	it("renders an Excel CSV export with its caption, header and quoted line break", async () => {
		const { markdown } = await parse("/docs/예산총괄.csv", createBudgetCsv());

		expect(lineContaining(markdown, "2026년 연구개발비 편성표 (단위: 천원)")).toBe(
			"### 2026년 연구개발비 편성표 (단위: 천원)",
		);
		expect(lineContaining(markdown, "| 비율(%) |")).toBe(
			"| Row | 구분 | 비목 | 산출근거 | 편성액 | 비율(%) | 비고 |",
		);
		expect(lineContaining(markdown, "| 인건비 |")).toBe(
			"| 4 | 직접비 | 인건비 | 책임 1명 × 12월 / 참여 2명 × 12월 | 742,000 | 32.1% | 내부 |",
		);
		expect(lineContaining(markdown, "| 연구장비비 |")).toBe("| 5 |  | 연구장비비 | GPU 서버 1식 | 1,200,000 |  |  |");
	});

	it("decodes CP949, keeps quoted line breaks and doubled quotes, and tolerates a ragged row", async () => {
		const { markdown } = await parse("/docs/운영비.csv", createOperatingCostCsv());

		expect(lineContaining(markdown, "2026년 운영비 집행계획 (단위: 원)")).toBe(
			"### 2026년 운영비 집행계획 (단위: 원)",
		);
		expect(lineContaining(markdown, "| 산출근거 |")).toBe("| Row | 비목 | 산출근거 | 편성액 | 비고 |");
		expect(lineContaining(markdown, "회의비")).toBe("| 4 | 회의비 | 월 2회 / × 12월 | 480,000 | 내부 |");
		expect(lineContaining(markdown, "여비")).toBe('| 6 | 여비 "국내" | 국내출장 6회 | 1,320,000 |  |');
		expect(lineContaining(markdown, "합계")).toBe("| 7 | 합계 |  |  |  |");
	});

	it("reads a BOM-prefixed TSV as tab-separated rows", async () => {
		const { markdown } = await parse("/docs/인원현황.tsv", createStaffTsv());

		expect(lineContaining(markdown, "| 부서 |")).toBe("| Row | 부서 | 인원 | 예산 |");
		expect(lineContaining(markdown, "연구지원팀")).toBe("| 2 | 연구지원팀 | 4 | 1200000 |");
		expect(markdown).not.toContain("\uFEFF");
	});

	it.each([
		["with Excel's sep=; line", true],
		["sniffed from the rows", false],
	])("splits semicolon-separated values %s", async (_label, directive) => {
		const { markdown } = await parse("/docs/부품.csv", createSemicolonCsv(directive));

		expect(lineContaining(markdown, "| 품목 |")).toBe("| Row | 품목 | 단가 | 수량 |");
		expect(lineContaining(markdown, "볼트")).toBe("| 2 | 볼트 | 1,5 | 100 |");
		expect(markdown).not.toContain("sep=");
	});

	it("detects semicolons after a standalone title and keeps decimal commas intact", async () => {
		const content = "Report 2026\nItem;Rate;Qty\nBolt;1,5;100\n";
		const { markdown } = await parse("/docs/report.csv", content);

		expect(lineContaining(markdown, "Report 2026")).toBe("### Report 2026");
		expect(lineContaining(markdown, "Bolt")).toBe("[report!A3:C3] Bolt | 1,5 | 100");
	});

	it.each([
		[
			"a subtitle with a semicolon",
			"Report 2026\nCurrency: USD; unaudited\nItem,Rate,Qty\nBolt,1.5,100\n",
			"### Report 2026 · Currency: USD; unaudited",
			"[report!A4:C4] Bolt | 1.5 | 100",
		],
		[
			"an omitted trailing field",
			"Report 2026\nItem,Status,Qty,Comment\nBolt,ready; checked,100\nNut,ready; checked,200,ok\n",
			"### Report 2026",
			"[report!A3:D3] Bolt | ready; checked | 100",
		],
		[
			"several preamble rows with semicolons",
			"Report 2026\nCurrency: USD; unaudited\nRegion: North; South; West\nPeriods: Q1; Q2\nItem,Rate,Qty\nBolt,1.5,100\n",
			"### Report 2026 · Currency: USD; unaudited · Region: North; South; West · Periods: Q1; Q2",
			"[report!A6:C6] Bolt | 1.5 | 100",
		],
	])("keeps the comma delimiter with %s", async (_label, content, expectedHeading, expectedRow) => {
		const { markdown } = await parse("/docs/report.csv", content);

		expect(lineContaining(markdown, "Report 2026")).toBe(expectedHeading);
		expect(lineContaining(markdown, "Bolt")).toBe(expectedRow);
	});

	it("keeps the comma delimiter when a semicolon pattern stops before the table", async () => {
		const content = "Report 2026\nRegion: North; South; West\nPeriods: Q1; Q2; Q3\nItem,Rate,Qty\nBolt,1.5,100\n";
		const { markdown } = await parse("/docs/report.csv", content);

		expect(lineContaining(markdown, "Report 2026")).toBe(
			"### Report 2026 · Region: North; South; West · Periods: Q1; Q2; Q3",
		);
		expect(lineContaining(markdown, "Bolt")).toBe("[report!A5:C5] Bolt | 1.5 | 100");
	});

	it("keeps the comma delimiter when repeated semicolons appear inside comma-delimited cells", async () => {
		const content =
			"Report 2026\nNotes: one; two; three\nItem,Flag; Detail,Qty; Unit\nBolt,ready; checked,100; each\n";
		const { markdown } = await parse("/docs/report.csv", content);

		expect(lineContaining(markdown, "Report 2026")).toBe("### Report 2026 · Notes: one; two; three");
		expect(lineContaining(markdown, "Bolt")).toBe("[report!A4:C4] Bolt | ready; checked | 100; each");
	});

	it("splits tables stacked in one CSV and labels each with its own title and header", async () => {
		const { markdown } = await parse("/docs/출장.csv", createStackedCsv());

		expect(lineContaining(markdown, "해외출장")).toBe("### 해외출장");
		expect(lineContaining(markdown, "일본")).toBe("| 9 | 2026-05-20 | 일본 | 450000 | 630000 |");
		expect(lineContaining(markdown, "국내출장")).toBe("### 국내출장");
		expect(lineContaining(markdown, "부산")).toBe("| 3 | 2026-03-02 | 부산 | 120000 |");
	});

	it("keeps leading zeros, long digit codes, formula-like text and quotes verbatim", async () => {
		const { markdown } = await parse("/docs/코드표.csv", createVerbatimCsv());

		expect(lineContaining(markdown, "| 코드 |")).toBe("| Row | 코드 | 설명 | 수량 |");
		expect(lineContaining(markdown, "00123")).toBe("| 2 | 00123 | =1+2 | 10 |");
		expect(lineContaining(markdown, "12345678901234567890")).toBe("| 3 | 12345678901234567890 | 쉼표, 포함 | 20 |");
		expect(lineContaining(markdown, "A-01")).toBe('| 4 | A-01 | 따옴표 "인용" | 30 |');
	});

	it("drops control characters such as NUL that a cell picked up from extracted text", async () => {
		const content =
			"질문,답변,점수\n환불 규정은?,승인\u0000 후 지급\u0007,1\n보관 기간은?,5년,2\n담당 부서는?,재무팀,3\n";
		const { markdown } = await parse("/docs/qa.csv", content);

		expect(markdown).not.toMatch(/[\u0000-\u0008\u000e-\u001f\u007f]/);
		expect(lineContaining(markdown, "환불")).toBe("| 2 | 환불 규정은? | 승인 후 지급 | 1 |");
	});

	it("indexes the first rows of an oversized file and says how many it kept", async () => {
		const parsed = await parse("/docs/주문.csv", createLongCsv(120), new CsvParser({ maxRows: 50 }));

		expect(parsed.markdown).toContain("| 50 | ORD-000048 | 1048 |");
		expect(parsed.markdown).not.toContain("ORD-000049");
		expect(parsed.diagnostics).toEqual([
			{ code: "parser-warning", severity: "warning", message: '"주문.csv": indexed the first 50 of 121 rows' },
		]);
	});
});
