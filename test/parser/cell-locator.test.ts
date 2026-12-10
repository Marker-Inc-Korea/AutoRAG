import { describe, expect, it } from "vitest";
import {
	type CellProposal,
	foldLabel,
	locateCell,
	parseCellNumber,
	parsePeriods,
} from "../../src/parser/cell-locator.ts";
import { line, MONTHS_UNDER_YEARS, page, row } from "../fixtures/table-words.ts";

function propose(value: string, identifiers: readonly string[], periods: readonly string[] = []): CellProposal {
	return { value, identifiers, periods };
}

const QUARTERS_UNDER_YEARS = page(
	line(100, ["2025년", 225], ["2026년p", 400]),
	line(112, ["3/4분기", 190], ["4/4분기", 260], ["1/4분기", 330], ["2/4분기", 400], ["3/4분기", 470]),
	row(130, "출생아 수(명)", "65,039", "62,748", "68,100", "64,301", "66,902"),
	row(144, "사망자 수(명)", "85,211", "92,709", "97,455", "84,113", "83,960"),
);

const MONTHS_WITH_ONE_DATED = page(
	line(112, ["’25.11월", 190], ["12월", 260], ["’26.1월", 330], ["2월", 400]),
	row(130, "지수", "117.20", "117.55", "117.91", "118.03"),
	row(144, "전월비", "-0.3", "0.3", "0.3", "0.1"),
);

const GROUPED_ROWS = page(
	line(112, ["’22→’23년", 260], ["’23→’24년", 330]),
	line(130, ["상향이동", 40], ["1분위", 110], ["30.0", 260], ["31.0", 330]),
	line(144, ["2분위", 110], ["20.5", 260], ["21.5", 330]),
	line(158, ["하향이동", 40], ["2분위", 110], ["20.5", 260], ["13.5", 330]),
	line(172, ["3분위", 110], ["15.5", 260], ["16.5", 330]),
);

describe("locateCell", () => {
	it("returns the cell, row, column and table boxes of the one matching cell", () => {
		const located = locateCell(MONTHS_UNDER_YEARS, propose("63.4", ["첫째아"]), "2026년 9월 첫째아 구성비는?");
		expect(located).toEqual({
			found: true,
			cell: { x0: 457, y0: 121, x1: 483, y1: 137 },
			row: { x0: 65, y0: 121, x1: 480, y1: 137 },
			column: { x0: 457, y0: 50, x1: 483, y1: 154 },
			table: { x0: 65, y0: 50, x1: 480, y1: 154 },
			rowLabel: "첫째아",
			columnLabel: "2026년p 9월",
		});
	});

	it("follows the month the question names when the same value is printed under two months", () => {
		const july = locateCell(MONTHS_UNDER_YEARS, propose("63.4", ["첫째아"]), "2026년 7월 첫째아 구성비는?");
		expect(july.found && july.columnLabel).toBe("2026년p 7월");
		expect(july.found && july.cell.x0).toBe(317);
	});

	it("reads a year that spans one month or a whole merged column", () => {
		const september = locateCell(MONTHS_UNDER_YEARS, propose("62.1", ["첫째아"]), "2025년 9월 첫째아 구성비는?");
		const wholeYear = locateCell(MONTHS_UNDER_YEARS, propose("61.0", ["첫째아"]), "2024년 첫째아 구성비는?");
		expect(september.found && september.columnLabel).toBe("2025년 9월");
		expect(wholeYear.found && wholeYear.columnLabel).toBe("2024년");
	});

	it("abstains when the question's period is not the period of the cell", () => {
		const otherYear = locateCell(MONTHS_UNDER_YEARS, propose("63.4", ["첫째아"]), "2025년 9월 첫째아 구성비는?");
		const otherMonth = locateCell(MONTHS_UNDER_YEARS, propose("63.4", ["첫째아"]), "2026년 8월 첫째아 구성비는?");
		const yearOnly = locateCell(MONTHS_UNDER_YEARS, propose("63.4", ["첫째아"]), "2026년 첫째아 구성비는?");
		expect(otherYear).toEqual({ found: false, reason: "no-cell-matches-names" });
		expect(otherMonth).toEqual({ found: false, reason: "no-cell-matches-names" });
		expect(yearOnly).toEqual({ found: false, reason: "no-cell-matches-names" });
	});

	it("checks the question's own period, not the period the proposal claims", () => {
		const proposal = propose("63.4", ["첫째아"], ["2026년 9월"]);
		expect(locateCell(MONTHS_UNDER_YEARS, proposal, "2025년 9월 첫째아 구성비는?")).toEqual({
			found: false,
			reason: "no-cell-matches-names",
		});
	});

	it("uses the proposal's period only when the question states none", () => {
		const located = locateCell(MONTHS_UNDER_YEARS, propose("63.4", ["첫째아"], ["2026년 9월"]), "첫째아 구성비는?");
		expect(located.found && located.columnLabel).toBe("2026년p 9월");
	});

	it("abstains when the value sits in another row than the one named", () => {
		expect(locateCell(MONTHS_UNDER_YEARS, propose("63.4", ["둘째아"]), "2026년 9월 둘째아 구성비는?")).toEqual({
			found: false,
			reason: "no-cell-matches-names",
		});
	});

	it("abstains without identifiers, and when no table row prints the value", () => {
		const question = "2026년 9월 첫째아 구성비는?";
		expect(locateCell(MONTHS_UNDER_YEARS, propose("63.4", []), question)).toEqual({
			found: false,
			reason: "no-identifiers",
		});
		expect(locateCell(MONTHS_UNDER_YEARS, propose("63.4", ["(A)"]), question)).toEqual({
			found: false,
			reason: "no-identifiers",
		});
		expect(locateCell(MONTHS_UNDER_YEARS, propose("99.9", ["첫째아"]), question)).toEqual({
			found: false,
			reason: "value-not-on-page",
		});
	});

	it("needs a name or period on both the row and the column", () => {
		const table = page(
			line(112, ["등락률", 190], ["기여도", 260]),
			row(130, "교통", "5.9", "0.61"),
			row(144, "식료품", "2.1", "0.33"),
		);
		expect(locateCell(table, propose("5.9", ["교통", "등락률"]), "교통 등락률은?").found).toBe(true);
		expect(locateCell(table, propose("5.9", ["교통"]), "교통은?")).toEqual({
			found: false,
			reason: "no-cell-matches-names",
		});
		expect(locateCell(table, propose("5.9", ["등락률"]), "등락률은?")).toEqual({
			found: false,
			reason: "no-cell-matches-names",
		});
	});

	it("groups quarter columns under the year centred over them", () => {
		const located = locateCell(QUARTERS_UNDER_YEARS, propose("62,748", ["출생아 수"]), "2025년 4/4분기 출생아 수는?");
		expect(located.found && located.columnLabel).toBe("2025년 4/4분기");
		expect(located.found && located.rowLabel).toBe("출생아 수(명)");
		const otherYear = locateCell(
			QUARTERS_UNDER_YEARS,
			propose("66,902", ["출생아 수"]),
			"2025년 3/4분기 출생아 수는?",
		);
		expect(otherYear).toEqual({ found: false, reason: "no-cell-matches-names" });
	});

	it("carries the year of a dated month to the bare months on its right", () => {
		const december = locateCell(MONTHS_WITH_ONE_DATED, propose("117.55", ["지수"]), "2025년 12월 지수는?");
		expect(december.found && december.cell.x0).toBe(242);
		expect(locateCell(MONTHS_WITH_ONE_DATED, propose("117.55", ["지수"]), "2026년 12월 지수는?")).toEqual({
			found: false,
			reason: "no-cell-matches-names",
		});
	});

	it("abstains when two rows share a value, a column and a label the names cannot tell apart", () => {
		const table = page(
			line(112, ["등락률", 190], ["기여도", 260]),
			row(130, "전년동월비", "2.9", "0.61"),
			row(144, "전년동월비", "2.9", "0.33"),
		);
		expect(locateCell(table, propose("2.9", ["전년동월비", "등락률"]), "전년동월비 등락률은?")).toEqual({
			found: false,
			reason: "no-cell-matches-names",
		});
	});

	it("takes a repeated row label only when the question names its group", () => {
		const proposal = propose("20.5", ["하향이동", "2분위"]);
		const named = locateCell(GROUPED_ROWS, proposal, "’22→’23년 하향이동 2분위의 이동 비율은?");
		expect(named.found && named.rowLabel).toBe("하향이동 2분위");
		expect(named.found && named.cell.y0).toBe(151);
		expect(locateCell(GROUPED_ROWS, proposal, "’22→’23년 2분위의 이동 비율은?")).toEqual({
			found: false,
			reason: "no-cell-matches-names",
		});
		expect(locateCell(GROUPED_ROWS, proposal, "’23→’24년 하향이동 2분위의 이동 비율은?")).toEqual({
			found: false,
			reason: "no-cell-matches-names",
		});
	});

	it("gives a row the group label printed above it", () => {
		const located = locateCell(GROUPED_ROWS, propose("15.5", ["하향이동", "3분위"]), "’22→’23년 하향이동 3분위는?");
		expect(located.found && located.rowLabel).toBe("하향이동 3분위");
		expect(locateCell(GROUPED_ROWS, propose("15.5", ["상향이동", "3분위"]), "’22→’23년 상향이동 3분위는?")).toEqual({
			found: false,
			reason: "no-cell-matches-names",
		});
	});
});

describe("locateCell on tight and broken tables", () => {
	const BLOCKS_WITH_AN_EMPTY_ROW = page(
		line(112, ["’22→’23년", 260], ["’23→’24년", 330]),
		line(130, ["소득이동", 40], ["4분위", 110], ["34.0", 260], ["32.4", 330]),
		line(144, ["5분위", 110], ["14.1", 260], ["13.5", 330]),
		line(158, ["상향이동", 40], ["4분위", 110], ["10.5", 260], ["10.3", 330]),
		line(172, ["5분위", 110], ["-", 260]),
		line(186, ["하향이동", 40], ["4분위", 110], ["23.5", 260], ["22.2", 330]),
		line(200, ["5분위", 110], ["14.1", 260], ["13.5", 330]),
	);

	it("keeps a row of empty marks in the table so the same row below it is still compared", () => {
		const proposal = propose("13.5", ["5분위"], ["’23→’24년"]);
		expect(locateCell(BLOCKS_WITH_AN_EMPTY_ROW, proposal, "’23→’24년 5분위의 이동 비율은?")).toEqual({
			found: false,
			reason: "no-cell-matches-names",
		});
		const named = locateCell(BLOCKS_WITH_AN_EMPTY_ROW, proposal, "’23→’24년 하향이동 5분위의 이동 비율은?");
		expect(named.found && [named.rowLabel, named.columnLabel, named.cell.y0]).toEqual([
			"하향이동 5분위",
			"’23→’24년",
			193,
		]);
	});

	it("stops the cell box half-way to the neighbouring rows and columns", () => {
		const tight = page(
			line(112, ["2025년", 190], ["2026년", 240]),
			line(130, ["남자", 80], ["100,000.0", 190], ["200,000.0", 240]),
			line(143, ["여자", 80], ["300,000.0", 190], ["400,000.0", 240]),
			line(156, ["합계", 80], ["400,000.0", 190], ["600,000.0", 240]),
		);
		const located = locateCell(tight, propose("300,000.0", ["여자"]), "2025년 여자는?");
		expect(located.found && located.cell).toEqual({ x0: 164.5, y0: 136.5, x1: 215, y1: 149.5 });
	});

	it("reads a dash set tight between two numbers as part of the row label, not as an empty cell", () => {
		const ages = page(
			line(112, ["2024년", 190], ["2025년", 260], ["2026년", 330]),
			row(130, "30 - 34세", "48.3", "53.6", "-"),
			row(144, "35 - 39세", "26.7", "30.9", "30.8"),
		);
		const located = locateCell(ages, propose("30.9", ["35 - 39세"]), "2025년 35-39세 혼인율은?");
		expect(located.found && [located.rowLabel, located.columnLabel]).toEqual(["35 - 39세", "2025년"]);
		expect(locateCell(ages, propose("30.9", ["30 - 34세"]), "2025년 30-34세 혼인율은?")).toEqual({
			found: false,
			reason: "no-cell-matches-names",
		});
		const besideEmpty = locateCell(ages, propose("53.6", ["30 - 34세"]), "2025년 30-34세 혼인율은?");
		expect(besideEmpty.found && besideEmpty.cell.x1).toBe(273);
	});

	it("ends the header at a line that gives one column two cells, such as a title", () => {
		const titled = {
			...MONTHS_UNDER_YEARS,
			words: [...line(84, ["[표", 250], ["4]", 268], ["출산 순위별 구성비", 340]), ...MONTHS_UNDER_YEARS.words],
		};
		const located = locateCell(titled, propose("62.1", ["첫째아"]), "2025년 9월 첫째아 구성비는?");
		expect(located.found && located.columnLabel).toBe("2025년 9월");
	});

	it("writes words that touch on the page as one word in the labels", () => {
		const touching = page(
			line(112, ["2025", 250], ["년", 265], ["2026", 320], ["년", 335], ["p", 342.5]),
			line(130, ["20~24", 70], ["세", 87.5], ["4.3", 260], ["5.1", 330]),
		);
		const located = locateCell(touching, propose("5.1", ["20~24세"]), "2026년 20~24세 비중은?");
		expect(located.found && [located.rowLabel, located.columnLabel]).toEqual(["20~24세", "2026년p"]);
	});

	it("compares a name without the brackets or footnote mark the model copied with it", () => {
		const table = page(
			line(112, ["외국인·귀화자", 260], ["한국인", 400]),
			line(118, ["2024", 190], ["2025", 260], ["2024", 330], ["2025", 400]),
			row(136, "(석유류)", "4.3", "5.1", "1.8", "1.9"),
			row(150, "20~24세", "4.4", "5.2", "1.7", "2.0"),
		);
		const question = "외국인·귀화자 중 석유류의 2025년 비중은?";
		const located = locateCell(table, propose("5.1", ["(석유류)", "외국인·귀화자2)"], ["2025"]), question);
		expect(located.found && [located.rowLabel, located.columnLabel]).toEqual(["(석유류)", "외국인·귀화자 2025"]);
		expect(locateCell(table, propose("5.1", ["(석유류)", "한국인3)"], ["2025"]), question)).toEqual({
			found: false,
			reason: "no-cell-matches-names",
		});
	});
});

describe("label normalization", () => {
	it("folds spacing, quote, dash and dot variants to one spelling", () => {
		expect(foldLabel("전 남")).toBe("전남");
		expect(foldLabel("숙박․음식")).toBe(foldLabel("숙박·음식"));
		expect(foldLabel("’23→’24년")).toBe("'23→'24년");
		expect(foldLabel("65–84세")).toBe("65-84세");
		expect(foldLabel("１～２세")).toBe("1~2세");
	});

	it("reads printed numbers and leaves years and words alone", () => {
		expect(parseCellNumber("1,426")).toBe("1426");
		expect(parseCellNumber("−8.0")).toBe("-8.0");
		expect(parseCellNumber("5.9%")).toBe("5.9");
		expect(parseCellNumber("2026")).toBeUndefined();
		expect(parseCellNumber("65-84")).toBeUndefined();
	});

	it("reads years, months and quarters out of a label", () => {
		const read = (text: string) => {
			const { years, months, quarters } = parsePeriods(text);
			return { years: [...years], months: [...months], quarters: [...quarters] };
		};
		expect(read("2026년p 9월")).toEqual({ years: [2026], months: [9], quarters: [] });
		expect(read("’25.11월")).toEqual({ years: [2025], months: [11], quarters: [] });
		expect(read("2026 년 p 3/4 분기")).toEqual({ years: [2026], months: [], quarters: [3] });
		expect(read("’23→’24년")).toEqual({ years: [2023, 2024], months: [], quarters: [] });
		expect(read("1~9월 누계 (2020=100)")).toEqual({ years: [], months: [], quarters: [] });
	});
});
