import { describe, expect, it } from "vitest";
import { type CellProposal, locateCell } from "../../src/parser/cell-locator.ts";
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
			column: { x0: 457, y0: 90, x1: 483, y1: 154 },
			table: { x0: 65, y0: 50, x1: 480, y1: 154 },
			rowLabel: "첫째아",
			columnLabel: "2026년p 9월",
			value: "63.4",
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
		expect(otherYear).toEqual({ found: false, reason: "cell-unverified" });
		expect(otherMonth).toEqual({ found: false, reason: "cell-unverified" });
		expect(yearOnly).toEqual({ found: false, reason: "cell-unverified" });
	});

	it("checks the question's own period, not the period the proposal claims", () => {
		const proposal = propose("63.4", ["첫째아"], ["2026년 9월"]);
		expect(locateCell(MONTHS_UNDER_YEARS, proposal, "2025년 9월 첫째아 구성비는?")).toEqual({
			found: false,
			reason: "cell-unverified",
		});
	});

	it("uses the proposal's period only when the question states none", () => {
		const located = locateCell(MONTHS_UNDER_YEARS, propose("63.4", ["첫째아"], ["2026년 9월"]), "첫째아 구성비는?");
		expect(located.found && located.columnLabel).toBe("2026년p 9월");
	});

	it("abstains when the value sits in another row than the one named", () => {
		expect(locateCell(MONTHS_UNDER_YEARS, propose("63.4", ["둘째아"]), "2026년 9월 둘째아 구성비는?")).toEqual({
			found: false,
			reason: "cell-unverified",
		});
	});

	it("takes a name only as whole words of a label, so a total does not name a running total", () => {
		const totals = page(
			line(112, ["2025년", 190], ["2026년", 260]),
			row(130, "계", "10.0", "20.0"),
			row(144, "누계", "11.0", "12.0"),
		);
		const total = locateCell(totals, propose("10.0", ["계"]), "2025년 계는?");
		expect(total.found && total.rowLabel).toBe("계");
		expect(locateCell(totals, propose("11.0", ["계"]), "2025년 계는?")).toEqual({
			found: false,
			reason: "cell-unverified",
		});
	});

	it("refuses a row or column the question does not print when it prints another one of the table", () => {
		const table = page(
			line(100, ["2025년", 225], ["2026년", 365]),
			line(112, ["등락률", 190], ["기여도", 260], ["등락률", 330], ["기여도", 400]),
			row(130, "매출", "17", "22", "18", "23"),
			row(144, "비용", "33", "44", "34", "45"),
		);
		const sales = locateCell(table, propose("17", ["매출", "등락률"]), "2025년 매출 등락률은?");
		expect(sales.found && [sales.rowLabel, sales.columnLabel]).toEqual(["매출", "2025년 등락률"]);
		const translated = locateCell(table, propose("17", ["매출", "등락률"]), "What was the sales growth in 2025?");
		expect(translated.found && translated.rowLabel).toBe("매출");
		for (const question of ["2025년 비용 등락률은?", "2025년 매출 기여도는?"]) {
			expect(locateCell(table, propose("17", ["매출", "등락률"]), question)).toEqual({
				found: false,
				reason: "cell-unverified",
			});
		}
	});

	it("lets the names and the question pick the cell, and the value only confirm it", () => {
		const regions = page(
			line(100, ["수익", 225]),
			line(112, ["동부", 190], ["서부", 260]),
			row(130, "매출", "17", "22"),
			row(144, "비용", "33", "44"),
		);
		expect(locateCell(regions, propose("17", ["매출", "수익"]), "매출 수익은?")).toEqual({
			found: false,
			reason: "ambiguous-cells",
		});
		const east = locateCell(regions, propose("17", ["매출", "수익"]), "동부 매출 수익은?");
		expect(east.found && east.columnLabel).toBe("수익 동부");
		expect(locateCell(regions, propose("22", ["매출", "수익"]), "동부 매출 수익은?")).toEqual({
			found: false,
			reason: "cell-unverified",
		});
	});

	it("prefers the header the question states whole to one that adds a word the question lacks", () => {
		const table = page(
			line(100, ["2025년", 190], ["2025년", 260], ["2025년", 330]),
			line(112, ["누계", 260], ["전년비", 330]),
			row(130, "매출", "17", "12", "1.5"),
			row(144, "비용", "33", "21", "2.5"),
		);
		const whole = locateCell(table, propose("17", ["매출"]), "2025년 매출은?");
		expect(whole.found && whole.columnLabel).toBe("2025년");
		const running = locateCell(table, propose("12", ["매출"]), "2025년 매출 누계는?");
		expect(running.found && running.columnLabel).toBe("2025년 누계");
		expect(locateCell(table, propose("12", ["매출"]), "2025년 매출은?")).toEqual({
			found: false,
			reason: "cell-unverified",
		});
	});

	it("abstains when a second table on the page prints the same row under the same header", () => {
		const twice = page(
			line(112, ["2025년", 190], ["2026년", 260]),
			row(130, "매출", "17", "22"),
			row(144, "비용", "33", "44"),
			line(312, ["2025년", 190], ["2026년", 260]),
			row(330, "매출", "72", "73"),
			row(344, "비용", "83", "84"),
		);
		expect(locateCell(twice, propose("17", ["매출"]), "2025년 매출은?")).toEqual({
			found: false,
			reason: "ambiguous-cells",
		});
	});

	it("lets a name drop its bracketed note, but not stand for a label with another note", () => {
		const table = page(
			line(112, ["2025년", 190], ["2026년", 260]),
			row(130, "매출 (순)", "17", "22"),
			row(144, "매출 (총)", "33", "44"),
			row(158, "비용 합계", "5", "6"),
		);
		const gross = locateCell(table, propose("33", ["매출 (총)"]), "2025년 총매출은?");
		expect(gross.found && gross.rowLabel).toBe("매출 (총)");
		const noted = locateCell(table, propose("5", ["비용 합계 (B)"]), "2025년 비용 합계는?");
		expect(noted.found && noted.rowLabel).toBe("비용 합계");
		expect(locateCell(table, propose("17", ["매출 (총)"]), "2025년 총매출은?")).toEqual({
			found: false,
			reason: "cell-unverified",
		});
	});

	it("abstains without identifiers, and when no table row prints the value", () => {
		const question = "2026년 9월 첫째아 구성비는?";
		expect(locateCell(MONTHS_UNDER_YEARS, propose("63.4", []), question)).toEqual({
			found: false,
			reason: "cell-unverified",
		});
		expect(locateCell(MONTHS_UNDER_YEARS, propose("63.4", ["(A)"]), question)).toEqual({
			found: false,
			reason: "cell-unverified",
		});
		expect(locateCell(MONTHS_UNDER_YEARS, propose("99.9", ["첫째아"]), question)).toEqual({
			found: false,
			reason: "cell-unverified",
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
			reason: "cell-unverified",
		});
		expect(locateCell(table, propose("5.9", ["등락률"]), "등락률은?")).toEqual({
			found: false,
			reason: "cell-unverified",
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
		expect(otherYear).toEqual({ found: false, reason: "cell-unverified" });
	});

	it("reads the question's year when it follows a quarter, and refuses the proposal's other year", () => {
		const asked = "출생아 수 Q3 2025?";
		const located = locateCell(QUARTERS_UNDER_YEARS, propose("65,039", ["출생아 수"]), asked);
		expect(located.found && located.columnLabel).toBe("2025년 3/4분기");
		expect(locateCell(QUARTERS_UNDER_YEARS, propose("66,902", ["출생아 수"], ["2026년 3/4분기"]), asked)).toEqual({
			found: false,
			reason: "cell-unverified",
		});
	});

	it("carries the year of a dated month to the bare months on its right", () => {
		const december = locateCell(MONTHS_WITH_ONE_DATED, propose("117.55", ["지수"]), "2025년 12월 지수는?");
		expect(december.found && december.cell.x0).toBe(242);
		expect(locateCell(MONTHS_WITH_ONE_DATED, propose("117.55", ["지수"]), "2026년 12월 지수는?")).toEqual({
			found: false,
			reason: "cell-unverified",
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
			reason: "cell-unverified",
		});
	});

	it("takes a repeated row label only when the question names its group", () => {
		const proposal = propose("20.5", ["하향이동", "2분위"]);
		const named = locateCell(GROUPED_ROWS, proposal, "’22→’23년 하향이동 2분위의 이동 비율은?");
		expect(named.found && named.rowLabel).toBe("하향이동 2분위");
		expect(named.found && named.cell.y0).toBe(151);
		expect(locateCell(GROUPED_ROWS, proposal, "’22→’23년 2분위의 이동 비율은?")).toEqual({
			found: false,
			reason: "cell-unverified",
		});
		expect(locateCell(GROUPED_ROWS, proposal, "’23→’24년 하향이동 2분위의 이동 비율은?")).toEqual({
			found: false,
			reason: "cell-unverified",
		});
	});

	it("gives a row the group label printed above it", () => {
		const located = locateCell(GROUPED_ROWS, propose("15.5", ["하향이동", "3분위"]), "’22→’23년 하향이동 3분위는?");
		expect(located.found && located.rowLabel).toBe("하향이동 3분위");
		expect(locateCell(GROUPED_ROWS, propose("15.5", ["상향이동", "3분위"]), "’22→’23년 상향이동 3분위는?")).toEqual({
			found: false,
			reason: "cell-unverified",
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
			reason: "cell-unverified",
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
			reason: "cell-unverified",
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
		const located = locateCell(table, propose("5.1", ["(석유류)", "외국인ㆍ귀화자2)"], ["2025"]), question);
		expect(located.found && [located.rowLabel, located.columnLabel]).toEqual(["(석유류)", "외국인·귀화자 2025"]);
		expect(locateCell(table, propose("5.1", ["(석유류)", "한국인3)"], ["2025"]), question)).toEqual({
			found: false,
			reason: "cell-unverified",
		});
	});
});

describe("locateCell row and caption labels", () => {
	it("joins the letter-spaced syllables of a row label", () => {
		const regions = page(
			line(112, ["2025년", 260], ["2026년", 330]),
			line(130, ["부", 70], ["산", 95], ["1,390", 260], ["1,426", 330]),
			line(144, ["울", 70], ["산", 95], ["1,201", 260], ["1,426", 330]),
			line(158, ["대", 70], ["전", 95], ["7,673", 260], ["7,702", 330]),
		);
		const located = locateCell(regions, propose("1,426", ["부산"]), "2026년 부산 출생아 수는?");
		expect(located.found && located.rowLabel).toBe("부 산");
		expect(locateCell(regions, propose("1,426", ["대전"]), "2026년 대전 출생아 수는?")).toEqual({
			found: false,
			reason: "cell-unverified",
		});
	});

	it("reads a group label stacked one syllable per row", () => {
		const bySex = page(
			line(112, ["2025년", 260], ["2026년", 330]),
			line(130, ["남", 40], ["25-29세", 110], ["25.0", 260], ["26.3", 330]),
			line(144, ["자", 40], ["30-34세", 110], ["53.6", 260], ["57.1", 330]),
			line(158, ["35-39세", 110], ["29.2", 260], ["30.9", 330]),
			line(172, ["여", 40], ["25-29세", 110], ["44.3", 260], ["47.3", 330]),
			line(186, ["자", 40], ["30-34세", 110], ["57.6", 260], ["61.2", 330]),
			line(200, ["35-39세", 110], ["21.1", 260], ["22.6", 330]),
		);
		const located = locateCell(bySex, propose("30.9", ["남자", "35-39세"]), "2026년 남자 35-39세 혼인율은?");
		expect(located.found && located.rowLabel).toBe("남자 35-39세");
		expect(locateCell(bySex, propose("30.9", ["여자", "35-39세"]), "2026년 여자 35-39세 혼인율은?")).toEqual({
			found: false,
			reason: "cell-unverified",
		});
	});

	it("leaves a footnote mark out of the label it is attached to", () => {
		const marked = page(
			line(112, ["2025년", 260], ["2026년", 330]),
			line(130, ["계 1)", 80], ["100.0", 260], ["100.0", 330]),
			line(144, ["첫째아 *", 80], ["62.4", 260], ["63.4", 330]),
		);
		const located = locateCell(marked, propose("63.4", ["첫째아"]), "2026년 첫째아 구성비는?");
		expect(located.found && located.rowLabel).toBe("첫째아");
		const total = locateCell(marked, propose("100.0", ["계"]), "2026년 계는?");
		expect(total.found && total.rowLabel).toBe("계");
	});

	it("takes a period from the caption when the columns carry none", () => {
		const captioned = page(
			line(70, ["2025년 시도별 인구동태", 300]),
			line(112, ["출생아 수", 260], ["사망자 수", 330]),
			line(130, ["부산", 80], ["1,426", 260], ["2,310", 330]),
			line(144, ["대전", 80], ["7,673", 260], ["7,702", 330]),
		);
		const proposal = propose("1,426", ["부산", "출생아 수"]);
		const located = locateCell(captioned, proposal, "2025년 부산 출생아 수는?");
		expect(located.found && located.columnLabel).toBe("출생아 수");
		expect(locateCell(captioned, proposal, "2024년 부산 출생아 수는?")).toEqual({
			found: false,
			reason: "cell-unverified",
		});
	});

	it("reads a year column beside quarter columns as the whole year, whatever quarter the caption prints", () => {
		const yearAndQuarters = page(
			line(70, ["2025년 3/4분기 인구동향", 300]),
			line(112, ["2025년", 190], ["2/4분기", 260], ["3/4분기", 330]),
			row(130, "출생아 수", "254,341", "60,979", "65,039"),
			row(144, "사망자 수", "358,400", "84,611", "85,211"),
		);
		const asked = "2025년 3/4분기 출생아 수는?";
		const quarter = locateCell(yearAndQuarters, propose("65,039", ["출생아 수"]), asked);
		expect(quarter.found && quarter.columnLabel).toBe("3/4분기");
		expect(locateCell(yearAndQuarters, propose("254,341", ["출생아 수"]), asked)).toEqual({
			found: false,
			reason: "cell-unverified",
		});
	});

	it("does not take a table that prints no year as evidence for the year the question states", () => {
		const undated = page(
			line(112, ["출생아 수", 260], ["사망자 수", 330]),
			line(130, ["부산", 80], ["1,426", 260], ["2,310", 330]),
			line(144, ["대전", 80], ["7,673", 260], ["7,702", 330]),
		);
		const proposal = propose("1,426", ["부산", "출생아 수"]);
		expect(locateCell(undated, proposal, "부산 출생아 수는?").found).toBe(true);
		expect(locateCell(undated, proposal, "2025년 부산 출생아 수는?")).toEqual({
			found: false,
			reason: "cell-unverified",
		});
	});
});

describe("locateCell table structure", () => {
	const ABSTAIN = { found: false, reason: "cell-unverified" };
	const MONTHS = [
		line(112, ["7월", 260], ["8월", 330]),
		line(130, ["첫째아", 80], ["62.1", 260], ["63.4", 330]),
		line(144, ["둘째아", 80], ["30.2", 260], ["29.9", 330]),
	];

	it("ends the table at a gap of several lines, so a row further down the page does not take its headers", () => {
		const apart = page(
			line(112, ["2025년", 190], ["2026년", 260]),
			row(130, "매출", "17", "22"),
			row(144, "비용", "33", "44"),
			row(700, "이익", "88", "99"),
		);
		const inTable = locateCell(apart, propose("33", ["비용"]), "2025년 비용은?");
		expect(inTable.found && inTable.columnLabel).toBe("2025년");
		expect(locateCell(apart, propose("88", ["이익"]), "2025년 이익은?")).toEqual({
			found: false,
			reason: "cell-unverified",
		});
	});

	it("keeps two numbers as two cells however close they are set", () => {
		const dense = page(
			line(112, ["7월", 260], ["8월", 283]),
			line(130, ["첫째아", 80], ["62.1", 260], ["63.4", 283]),
			line(144, ["둘째아", 80], ["30.2", 260], ["29.9", 283]),
		);
		const located = locateCell(dense, propose("63.4", ["첫째아"]), "8월 첫째아 구성비는?");
		expect(located.found && located.columnLabel).toBe("8월");
		expect(locateCell(dense, propose("63.4", ["첫째아"]), "7월 첫째아 구성비는?")).toEqual(ABSTAIN);
	});

	it("measures the gap between words in the type size of their own line", () => {
		const smallType = (text: string, x0: number, x1: number) => ({ text, x0, y0: 141, x1, y1: 147 });
		const footRow = [smallType("둘째아", 230, 248), smallType("30.2", 252, 264), smallType("29.9", 324, 336)];
		const mixed = page(...MONTHS.slice(0, 2), footRow);
		const located = locateCell(mixed, propose("30.2", ["둘째아"]), "7월 둘째아 구성비는?");
		expect(located.found && located.columnLabel).toBe("7월");
	});

	it("does not take a sentence that quotes numbers, or a page number, for a table row", () => {
		const withProse = page(
			...MONTHS,
			line(
				170,
				["전월보다", 80],
				["1.3", 130],
				["0.4", 160],
				["포인트", 200],
				["올라", 250],
				["가장", 300],
				["높다", 350],
			),
			line(800, ["-", 280], ["7", 297], ["-", 314]),
		);
		const notOnPage = { found: false, reason: "cell-unverified" };
		expect(locateCell(withProse, propose("0.4", ["전월보다"]), "8월 전월보다 얼마나 올랐나?")).toEqual(notOnPage);
		expect(locateCell(withProse, propose("7", ["첫째아"]), "8월 첫째아 구성비는?")).toEqual(notOnPage);
		expect(locateCell(withProse, propose("63.4", ["첫째아"]), "8월 첫째아 구성비는?").found).toBe(true);
	});

	it("abstains when two columns under one header both satisfy the names", () => {
		const bySex = page(
			line(98, ["구성비", 295]),
			line(112, ["남자", 260], ["여자", 330]),
			line(130, ["첫째아", 80], ["63.4", 260], ["63.4", 330]),
			line(144, ["둘째아", 80], ["30.2", 260], ["29.9", 330]),
		);
		expect(locateCell(bySex, propose("63.4", ["첫째아", "구성비"]), "첫째아 구성비는?")).toEqual({
			found: false,
			reason: "ambiguous-cells",
		});
		const named = locateCell(bySex, propose("63.4", ["첫째아", "여자"]), "여자 첫째아 구성비는?");
		expect(named.found && named.columnLabel).toBe("구성비 여자");
	});

	it("lets a bottom header set off-centre head only its own column", () => {
		const offCentre = page(line(112, ["7월", 281], ["8월", 351]), ...MONTHS.slice(1));
		const located = locateCell(offCentre, propose("63.4", ["첫째아"]), "8월 첫째아 구성비는?");
		expect(located.found && located.columnLabel).toBe("8월");
		expect(locateCell(offCentre, propose("63.4", ["첫째아"]), "7월 첫째아 구성비는?")).toEqual(ABSTAIN);
	});

	it("centres a spanning header on the headers below it, not on the numbers", () => {
		const shifted = page(line(98, ["2026년", 270]), line(112, ["7월", 235], ["8월", 305]), ...MONTHS.slice(1));
		const located = locateCell(shifted, propose("63.4", ["첫째아"]), "2026년 8월 첫째아 구성비는?");
		expect(located.found && located.columnLabel).toBe("2026년 8월");
		expect(locateCell(shifted, propose("63.4", ["첫째아"]), "2025년 8월 첫째아 구성비는?")).toEqual(ABSTAIN);
	});

	it("reads Hangul words set a little apart as one header", () => {
		const spaced = page(
			line(112, ["출생아", 250], ["수", 276], ["사망자", 320], ["수", 346]),
			line(130, ["부산", 80], ["1,426", 260], ["2,310", 330]),
			line(144, ["대전", 80], ["7,673", 260], ["7,702", 330]),
		);
		const located = locateCell(spaced, propose("1,426", ["부산", "출생아 수"]), "부산 출생아 수는?");
		expect(located.found && located.columnLabel).toBe("출생아 수");
		expect(locateCell(spaced, propose("1,426", ["부산", "사망자 수"]), "부산 사망자 수는?")).toEqual(ABSTAIN);
	});

	it.each([
		["the last row of a table printed above", line(98, ["사망자", 80], ["358", 260], ["363", 330])],
		["a bracketed unit note", line(98, ["(단위: 2025년=100)", 330])],
		["a line that runs over a column it does not head", line(98, ["2025년 인구동향 출산 순위별 구성비", 250])],
		["a line more than a few line heights above", line(70, ["2025년", 330])],
	])("ends the header at %s", (_, above) => {
		const located = locateCell(page(above, ...MONTHS), propose("63.4", ["첫째아"]), "8월 첫째아 구성비는?");
		expect(located.found && located.columnLabel).toBe("8월");
	});

	it("needs a name printed on the row's own line, not only on a wider label above it", () => {
		const centred = page(
			line(112, ["2025년", 260], ["2026년", 330]),
			line(130, ["서울특별시", 80], ["9,120", 260], ["9,300", 330]),
			line(144, ["대전", 80], ["1,390", 260], ["1,426", 330]),
		);
		expect(locateCell(centred, propose("1,426", ["서울특별시"]), "2026년 서울특별시 출생아 수는?")).toEqual(ABSTAIN);
		expect(locateCell(centred, propose("1,426", ["대전"]), "2026년 대전 출생아 수는?").found).toBe(true);
	});

	it("widens a centred header to the table edge, and never over a column another header heads", () => {
		const months = line(112, ["5월", 190], ["6월", 260], ["7월", 330], ["8월", 400], ["9월", 470]);
		const rows = [
			row(130, "첫째아", "61.0", "62.1", "63.4", "62.8", "63.9"),
			row(144, "둘째아", "31.0", "30.2", "29.9", "30.1", "29.8"),
		];
		const oneYear = page(line(100, ["2026년", 330]), months, ...rows);
		const edge = locateCell(oneYear, propose("61.0", ["첫째아"]), "2026년 5월 첫째아 구성비는?");
		expect(edge.found && edge.columnLabel).toBe("2026년 5월");
		const threeYears = page(line(100, ["2024년", 225], ["2025년", 330], ["2026년", 435]), months, ...rows);
		const located = locateCell(threeYears, propose("62.1", ["첫째아"]), "2024년 6월 첫째아 구성비는?");
		expect(located.found && located.columnLabel).toBe("2024년 6월");
		expect(locateCell(threeYears, propose("62.1", ["첫째아"]), "2025년 6월 첫째아 구성비는?")).toEqual(ABSTAIN);
	});

	it("does not look for a name in the rows of a table printed above", () => {
		const below = page(line(98, ["사망자", 80], ["358", 260], ["363", 330]), ...MONTHS);
		expect(locateCell(below, propose("63.4", ["첫째아", "사망자"]), "8월 첫째아 사망자는?")).toEqual(ABSTAIN);
	});

	it("reads a one-syllable group label on the first row without looking above the table", () => {
		const fromTop = page(
			line(130, ["남", 40], ["25-29세", 110], ["25.0", 260], ["26.3", 330]),
			line(144, ["30-34세", 110], ["53.6", 260], ["57.1", 330]),
		);
		expect(locateCell(fromTop, propose("57.1", ["30-34세"]), "30-34세 혼인율은?")).toEqual(ABSTAIN);
	});

	it("takes labels that start at the same indent as siblings, however unevenly they are set", () => {
		const uneven = page(
			line(112, ["2025년", 260], ["2026년", 330]),
			line(130, ["서울", 79], ["9,120", 260], ["9,300", 330]),
			line(144, ["대전", 80], ["1,390", 260], ["1,426", 330]),
		);
		const located = locateCell(uneven, propose("1,426", ["대전"]), "2026년 대전 출생아 수는?");
		expect(located.found && located.rowLabel).toBe("대전");
	});

	it("looks for a name in the caption above the table as well", () => {
		const captioned = page(line(70, ["출산 순위별 구성비", 300]), ...MONTHS);
		const located = locateCell(captioned, propose("63.4", ["첫째아", "구성비"]), "8월 첫째아 구성비는?");
		expect(located.found && located.rowLabel).toBe("첫째아");
		expect(locateCell(captioned, propose("63.4", ["첫째아", "사망률"]), "8월 첫째아 사망률은?")).toEqual(ABSTAIN);
	});
});
