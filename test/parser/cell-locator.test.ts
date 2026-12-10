import { describe, expect, it } from "vitest";
import {
	type CellProposal,
	foldLabel,
	locateCell,
	parseCellNumber,
	parsePeriods,
} from "../../src/parser/cell-locator.ts";
import type { PageWord, PageWords } from "../../src/parser/cell-words.ts";

type Placed = readonly [text: string, centreX: number];

const EM = 10;
const LABEL_X = 80;
const COLUMN_X = [190, 260, 330, 400, 470] as const;

function line(midY: number, ...placed: readonly Placed[]): PageWord[] {
	return placed.flatMap(([text, centreX]) => {
		const widths = text
			.split(" ")
			.map((word) => [...word].reduce((sum, char) => sum + (/[가-힣]/.test(char) ? EM : EM / 2), 0));
		let x0 = centreX - (widths.reduce((sum, width) => sum + width, 0) + 3 * (widths.length - 1)) / 2;
		return text.split(" ").map((word, index) => {
			const placedWord = { text: word, x0, y0: midY - 6, x1: x0 + widths[index]!, y1: midY + 6 };
			x0 = placedWord.x1 + 3;
			return placedWord;
		});
	});
}

function row(midY: number, label: string, ...values: readonly string[]): PageWord[] {
	return line(midY, [label, LABEL_X], ...values.map((value, index): Placed => [value, COLUMN_X[index]!]));
}

function page(...lines: readonly PageWord[][]): PageWords {
	return { widthPt: 595, heightPt: 842, words: lines.flat() };
}

function propose(value: string, identifiers: readonly string[], periods: readonly string[] = []): CellProposal {
	return { value, identifiers, periods };
}

const MONTHS_UNDER_YEARS = page(
	line(60, ["(단위: %)", 440]),
	line(100, ["2025년", 260], ["2026년p", 400]),
	line(106, ["2024년", 190]),
	line(112, ["9월", 260], ["7월", 330], ["8월", 400], ["9월", 470]),
	row(130, "첫째아", "61.0", "62.1", "63.4", "62.8", "63.4"),
	row(144, "둘째아", "31.0", "30.2", "29.9", "30.1", "29.8"),
);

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
			cell: { x0: 457, y0: 122, x1: 483, y1: 138 },
			row: { x0: 65, y0: 122, x1: 480, y1: 138 },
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
		expect(named.found && named.cell.y0).toBe(150);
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
