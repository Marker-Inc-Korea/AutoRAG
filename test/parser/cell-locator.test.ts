import { describe, expect, it } from "vitest";
import { locateCell } from "../../src/parser/cell-locator.ts";
import type { PageWords } from "../../src/parser/cell-words.ts";
import { line, MONTHS_UNDER_YEARS, page, row } from "../fixtures/table-words.ts";

type Case = [why: string, question: string, value: string, names: string[], expected: string, periods?: string[]];

const NO = "cell-unverified";
const TWO = "ambiguous-cells";

function cases(table: PageWords, rows: Case[]): void {
	it.each(rows)("%s", (_why, question, value, identifiers, expected, periods = []) => {
		const located = locateCell(table, { value, identifiers, periods }, question);
		expect(located.found ? `${located.columnLabel} | ${located.rowLabel}` : located.reason).toBe(expected);
	});
}

const BY_MEASURE = [
	line(112, ["출생아 수", 260], ["사망자 수", 330]),
	line(130, ["부산", 80], ["1,426", 260], ["2,310", 330]),
	line(144, ["대전", 80], ["7,673", 260], ["7,702", 330]),
];
const TWO_MONTHS = [
	line(112, ["7월", 260], ["8월", 330]),
	line(130, ["첫째아", 80], ["62.1", 260], ["63.4", 330]),
	line(144, ["둘째아", 80], ["30.2", 260], ["29.9", 330]),
];
const YEARS = line(112, ["2025년", 190], ["2026년", 260]);
const SALES_AND_COSTS = [row(130, "매출", "17", "22"), row(144, "비용", "33", "44")];
const first = ["첫째아"];
const births = ["출생아 수"];
const busan = ["부산", "출생아 수"];

describe("locateCell periods", () => {
	const quartersUnderYears = page(
		line(100, ["2025년", 225], ["2026년p", 400]),
		line(112, ["3/4분기", 190], ["4/4분기", 260], ["1/4분기", 330], ["2/4분기", 400], ["3/4분기", 470]),
		row(130, "출생아 수(명)", "65,039", "62,748", "68,100", "64,301", "66,902"),
		row(144, "사망자 수(명)", "85,211", "92,709", "97,455", "84,113", "83,960"),
	);
	const index = [
		row(130, "지수", "117.20", "117.55", "117.91", "118.03"),
		row(144, "전월비", "-0.3", "0.3", "0.3", "0.1"),
	];
	const oneDatedMonth = page(line(112, ["’25.11월", 190], ["12월", 260], ["’26.1월", 330], ["2월", 400]), ...index);
	const pastDecember = page(line(112, ["’25.11월", 190], ["12월", 260], ["1월", 330], ["2월", 400]), ...index);
	const jobs = [
		row(130, "취업자", "28,798", "28,985", "28,934", "-50"),
		row(144, "실업자", "658", "635", "678", "43"),
	];
	const change = line(106, ["증감", 400]);
	const yearOverOneOfTwoMonths = page(
		line(100, ["2025년", 190], ["2026년", 330]),
		change,
		line(112, ["10월", 190], ["9월", 260], ["10월", 330]),
		...jobs,
	);
	const datedMonthBesideAYear = page(
		line(100, ["2026년", 330]),
		change,
		line(112, ["2025년 8월", 190], ["9월", 260], ["10월", 330]),
		...jobs,
	);
	const yearBesideQuarters = page(
		line(70, ["2025년 3/4분기 인구동향", 300]),
		line(112, ["2025년", 190], ["2/4분기", 260], ["3/4분기", 330]),
		row(130, "출생아 수", "254,341", "60,979", "65,039"),
		row(144, "사망자 수", "358,400", "84,611", "85,211"),
	);
	const dottedMonths = page(
		line(100, ["2026.", 250], ["9", 270.5], ["2026.", 460], ["10", 483]),
		line(112, ["증 감", 260], ["증감률", 330], ["증 감", 470], ["증감률", 540]),
		line(
			130,
			["상용근로자", 80],
			["16,924", 190],
			["253", 260],
			["1.5", 330],
			["16,904", 400],
			["287", 470],
			["1.7", 540],
		),
		line(
			144,
			["임시근로자", 80],
			["4,912", 190],
			["-81", 260],
			["-1.6", 330],
			["4,903", 400],
			["-107", 470],
			["-2.1", 540],
		),
	);
	const statement = page(
		line(88, ["Three Months Ended", 225]),
		line(100, ["June 28,", 190], ["September 28,", 260]),
		line(112, ["2024", 190], ["2024", 260]),
		row(130, "Research", "8,866", "7,765"),
		line(144, ["Net sales", 80], ["$", 160], ["102,466", 190], ["$", 230], ["94,930", 260]),
		line(158, ["Operating loss", 80], ["(321)", 190], ["(12.3)", 260]),
	);
	const monthNames = page(
		line(112, ["Sep 2026", 190], ["Oct 2026", 260]),
		row(130, "Basic income per share", "2.14", "2.89"),
		row(144, "Diluted income per share", "2.12", "2.87"),
		row(158, "M3", "17764", "17800"),
		row(172, "Rest of M3", "1223", "1240"),
		row(186, "Assets", "480", "500"),
		row(200, "Rent assets", "70", "75"),
	);
	const closeHeaders = page(
		line(112, ["구성비", 190], ["증감", 221]),
		line(130, ["◦", 40], ["건설업", 80], ["6.5", 190], ["-42", 221]),
		line(144, ["◉", 40], ["제조업", 80], ["14.9", 190], ["-7", 221]),
	);
	const levelBesideItsChange = page(
		line(112, ["2026. 10", 190], ["증감", 260]),
		row(130, "건설업", "1,895", "-42"),
		row(144, "제조업", "4,400", "-7"),
	);
	const subRows = page(
		line(112, ["증감", 190], ["증감률", 260]),
		row(130, "고용률", "0.1", "0.2"),
		row(144, "(계절조정)", "(0.3)", "(0.4)"),
	);
	const sharedTails = page(
		line(100, ["Amounts a) )", 50]),
		YEARS,
		row(130, "상용근로자", "10", "11"),
		row(144, "임시근로자", "20", "21"),
	);
	const underAHeading = page(
		YEARS,
		line(124, ["Shares used", 55]),
		row(136, "Basic", "10", "11"),
		row(150, "Diluted", "20", "21"),
	);
	const shareBesideAYear = page(
		line(112, ["2024년", 190], ["구성비", 260]),
		row(130, "제조업", "504,728", "7.9"),
		row(144, "광업", "1,892", "0.1"),
	);
	const markUnderAYear = page(YEARS, line(121, ["(unaudited)", 260]), ...SALES_AND_COSTS);
	const marksThatTouch = page(
		line(112, ["2025년", 190], ["2026년", 226]),
		line(124, ["(E=D/A)", 190], ["(F=D/B)", 226]),
		line(136, ["매출", 80], ["17", 190], ["22", 226]),
		line(150, ["비용", 80], ["33", 190], ["44", 226]),
	);
	const bracketedHeaderWord = page(
		line(112, ["2026년", 225]),
		line(124, ["7월", 190], ["7월", 260], ["진도율", 330]),
		line(136, ["(H)", 190], ["(누계, I)", 260], ["(J)", 330]),
		row(150, "매출", "17", "22", "40"),
		row(164, "비용", "33", "44", "50"),
	);
	const outlined = page(YEARS, row(130, "I.숙박·음식", "6.7", "7.1"), row(144, "전체 일자리", "20", "22"));
	const basic = ["Basic income per share"];
	const temp = ["임시근로자"];
	const ended = "Three Months Ended September";
	cases(MONTHS_UNDER_YEARS, [
		["follows the month the question names", "2026년 7월 첫째아는?", "63.4", first, "2026년p 7월 | 첫째아"],
		["reads a year that spans one month", "2025년 9월 첫째아는?", "62.1", first, "2025년 9월 | 첫째아"],
		["reads a year that heads a whole column", "2024년 첫째아는?", "61.0", first, "2024년 | 첫째아"],
		["refuses another year", "2025년 9월 첫째아는?", "63.4", first, NO],
		["refuses another month", "2026년 8월 첫째아는?", "63.4", first, NO],
		["refuses a month cell for a whole year", "2026년 첫째아는?", "63.4", first, NO],
		["checks the question's period, not the proposal's", "2025년 9월 첫째아는?", "63.4", first, NO, ["2026년 9월"]],
		[
			"lets the proposal's period name the column of an undated question when the row prints the value once",
			"첫째아 구성비는?",
			"62.8",
			first,
			"2026년p 8월 | 첫째아",
			["2026년 8월"],
		],
		["but not when the row prints it under two periods", "첫째아 구성비는?", "63.4", first, TWO, ["2026년 9월"]],
	]);
	cases(quartersUnderYears, [
		["groups quarters by year", "2025년 4/4분기 출생아 수는?", "62,748", births, "2025년 4/4분기 | 출생아 수(명)"],
		["refuses the same quarter of another year", "2025년 3/4분기 출생아 수는?", "66,902", births, NO],
		["reads a year that follows a quarter", "출생아 수 Q3 2025?", "65,039", births, "2025년 3/4분기 | 출생아 수(명)"],
		["keeps that year against the proposal's", "출생아 수 Q3 2025?", "66,902", births, NO, ["2026년 3/4분기"]],
	]);
	cases(oneDatedMonth, [
		[
			"carries a dated month's year to the months after it",
			"2025년 12월 지수는?",
			"117.55",
			["지수"],
			"2025년 12월 | 지수",
		],
		["and not the next dated month's year", "2026년 12월 지수는?", "117.55", ["지수"], NO],
	]);
	cases(pastDecember, [["does not carry a year past December", "2025년 1월 지수는?", "117.91", ["지수"], NO]]);
	cases(datedMonthBesideAYear, [
		[
			"carries no year sideways when a year is printed over a column",
			"2025년 9월 취업자는?",
			"28,985",
			["취업자"],
			NO,
		],
	]);
	cases(yearOverOneOfTwoMonths, [
		[
			"reads a month under the year printed over it",
			"2026년 10월 취업자는?",
			"28,934",
			["취업자"],
			"2026년 10월 | 취업자",
		],
		["gives a bare month no year from the column beside it", "2025년 9월 취업자는?", "28,985", ["취업자"], NO],
		["nor the year printed over its other neighbour", "2026년 9월 취업자는?", "28,985", ["취업자"], NO],
		["and still reads it for a question without a year", "9월 취업자는?", "28,985", ["취업자"], "9월 | 취업자"],
	]);
	cases(dottedMonths, [
		[
			"reads a year, a dot and a month over its sub-columns",
			"2026년 9월 임시근로자는?",
			"4,912",
			temp,
			"2026. 9 | 임시근로자",
		],
		[
			"takes the sub-column the question prints",
			"2026년 9월 임시근로자 증감은?",
			"-81",
			temp,
			"2026. 9 증 감 | 임시근로자",
		],
		["refuses that sub-column's value otherwise", "2026년 9월 임시근로자는?", "-81", temp, NO],
		["refuses another year", "2025년 9월 임시근로자는?", "4,912", temp, NO],
	]);
	cases(monthNames, [
		[
			"reads a month name before a year",
			"Basic income per share, October 2026?",
			"2.89",
			basic,
			`Oct 2026 | ${basic}`,
		],
		["refuses another month name", "Basic income per share, September 2026?", "2.89", basic, NO, ["Oct 2026"]],
		[
			"refuses a row when the question words name another",
			`${basic}, October 2026?`,
			"2.87",
			["Diluted income per share"],
			NO,
		],
		["takes the row that prints nothing more", "Level of M3, October 2026?", "17800", ["M3"], "Oct 2026 | M3"],
		["refuses the row that prints more", "Level of M3, October 2026?", "1240", ["M3"], NO],
		["matches a Latin word whole", "Current assets, October 2026?", "500", ["Assets"], "Oct 2026 | Assets"],
	]);
	cases(closeHeaders, [
		["splits header words set close over two columns", "건설업 증감은?", "-42", ["건설업", "증감"], "증감 | 건설업"],
		["leaves a bullet out of a row label", "제조업 구성비는?", "14.9", ["제조업", "구성비"], "구성비 | 제조업"],
	]);
	cases(levelBesideItsChange, [
		[
			"refuses a column when the question prints a measure only another column heads",
			"2026년 10월 건설업 증감은?",
			"1,895",
			["건설업"],
			NO,
		],
		["reads that column otherwise", "2026년 10월 건설업은?", "1,895", ["건설업"], "2026. 10 | 건설업"],
	]);
	cases(subRows, [
		[
			"refuses a row when the question prints its bracketed sub-row",
			"고용률(계절조정) 증감은?",
			"0.1",
			["고용률", "증감"],
			NO,
		],
		["reads that row otherwise", "고용률 증감은?", "0.1", ["고용률", "증감"], "증감 | 고용률"],
		["refuses a header inside a longer one the question prints", "고용률 증감률은?", "0.1", ["고용률", "증감"], NO],
		["reads the longer header", "고용률 증감률은?", "0.2", ["고용률", "증감률"], "증감률 | 고용률"],
	]);
	cases(sharedTails, [
		["refuses a row when the question prints only a part it shares", "2026년 근로자는?", "11", ["상용근로자"], NO],
		[
			"keeps a line above the headers out of the row label",
			"2026년 상용근로자는?",
			"11",
			["상용근로자"],
			"2026년 | 상용근로자",
		],
	]);
	cases(underAHeading, [
		["refuses a row when the question prints only its heading", "Shares used in 2026?", "21", ["Diluted"], NO],
		[
			"reads it when the question prints the row",
			"Diluted shares used, 2026?",
			"21",
			["Diluted"],
			"2026년 | Shares used Diluted",
		],
	]);
	cases(page(YEARS, ...SALES_AND_COSTS, row(158, "비용", "55", "66")), [
		["refuses a row when the question prints a label two other rows share", "2026년 비용은?", "22", ["매출"], NO],
	]);
	cases(shareBesideAYear, [
		[
			"refuses the year's column when the question prints the header beside it",
			"2024년 제조업 구성비는?",
			"504,728",
			["제조업"],
			NO,
		],
		["reads the year's column otherwise", "2024년 제조업은?", "504,728", ["제조업"], "2024년 | 제조업"],
	]);
	cases(markUnderAYear, [
		[
			"reads the year above a bracketed mark under one column",
			"2026년 매출은?",
			"22",
			["매출"],
			"2026년 (unaudited) | 매출",
		],
		["keeps the other year apart", "2025년 매출은?", "22", ["매출"], NO],
	]);
	cases(marksThatTouch, [
		[
			"reads two bracketed marks that touch as two headers",
			"2026년 매출은?",
			"22",
			["매출"],
			"2026년 (F=D/B) | 매출",
		],
		["and keeps their years apart", "2025년 매출은?", "22", ["매출"], NO],
	]);
	cases(bracketedHeaderWord, [
		[
			"compares a header word without its brackets and comma",
			"2026년 7월 누계 매출은?",
			"22",
			["매출"],
			"2026년 7월 (누계, I) | 매출",
		],
		["and reads the plain column when the question does not print it", "2026년 7월 매출은?", "22", ["매출"], NO],
		[
			"refuses a column when the question prints a header that stands over another column's mark",
			"2026년 7월 매출 진도율은?",
			"17",
			["매출"],
			NO,
		],
	]);
	cases(outlined, [
		["drops an outline mark", "2026년 숙박·음식 일자리는?", "7.1", ["숙박·음식"], "2026년 | I.숙박·음식"],
	]);
	cases(statement, [
		[
			"reads a month and day over a year",
			"Research, quarter to Sep. 28, 2024?",
			"7,765",
			["Research"],
			`${ended} 28, 2024 | Research`,
		],
		["refuses the other date", "Research, quarter to Jun. 28, 2024?", "7,765", ["Research"], NO],
		["refuses another day of the month", "Research, quarter to Sep. 30, 2024?", "7,765", ["Research"], NO],
		[
			"leaves a lone currency sign out of a row",
			`Net sales, ${ended} 28, 2024?`,
			"94,930",
			["Net sales"],
			`${ended} 28, 2024 | Net sales`,
		],
		[
			"reads a bracketed number",
			`Operating loss, ${ended} 28, 2024?`,
			"(12.3)",
			["Operating loss"],
			`${ended} 28, 2024 | Operating loss`,
		],
	]);
	cases(page(line(70, ["2025년 시도별 인구동태", 300]), ...BY_MEASURE), [
		["takes the caption's year without a header's", "2025년 부산 출생아 수는?", "1,426", busan, "출생아 수 | 부산"],
		["refuses another year than the caption's", "2024년 부산 출생아 수는?", "1,426", busan, NO],
	]);
	cases(page(line(70, ["2025년 2026년 인구동태", 300]), ...BY_MEASURE), [
		["takes no year from a caption that prints two", "2025년 부산 출생아 수는?", "1,426", busan, NO],
	]);
	cases(page(...BY_MEASURE), [
		["verifies an undated table for an undated question", "부산 출생아 수는?", "1,426", busan, "출생아 수 | 부산"],
		["needs printed evidence for a year the question states", "2025년 부산 출생아 수는?", "1,426", busan, NO],
	]);
	cases(yearBesideQuarters, [
		["lends the caption's year to a quarter", "2025년 3/4분기 출생아 수는?", "65,039", births, "3/4분기 | 출생아 수"],
		["reads a year column beside quarters as the whole year", "2025년 3/4분기 출생아 수는?", "254,341", births, NO],
	]);
});

describe("locateCell names", () => {
	const rates = page(
		line(112, ["등락률", 190], ["기여도", 260]),
		row(130, "교통", "5.9", "0.61"),
		row(144, "식료품", "2.1", "0.33"),
	);
	const noted = page(
		YEARS,
		row(130, "매출 (순)", "17", "22"),
		row(144, "매출 (총)", "33", "44"),
		row(158, "비용 합계", "5", "6"),
	);
	const marked = page(
		line(112, ["외국인·귀화자", 260], ["한국인", 400]),
		line(118, ["2024", 190], ["2025", 260], ["2024", 330], ["2025", 400]),
		row(136, "(석유류)", "4.3", "5.1", "1.8", "1.9"),
		row(150, "20~24세", "4.4", "5.2", "1.7", "2.0"),
	);
	const oil = "외국인·귀화자 중 석유류의 2025년 비중은?";
	const dotted = ["(석유류)", "외국인ㆍ귀화자2)"];
	cases(MONTHS_UNDER_YEARS, [
		["refuses a value from another row than the one named", "2026년 9월 둘째아는?", "63.4", ["둘째아"], NO],
		["refuses a proposal without names", "2026년 9월 첫째아는?", "63.4", [], NO],
		["refuses a name that is only a bracketed mark", "2026년 9월 첫째아는?", "63.4", ["(A)"], NO],
		["refuses a value the named cell does not print", "2026년 9월 첫째아는?", "99.9", first, NO],
	]);
	cases(page(YEARS, row(130, "계", "10.0", "20.0"), row(144, "누계", "11.0", "12.0")), [
		["takes a name as whole words of a label", "2025년 계는?", "10.0", ["계"], "2025년 | 계"],
		["so a total does not name a running total", "2025년 계는?", "11.0", ["계"], NO],
	]);
	cases(rates, [
		["verifies with a name on row and column", "교통 등락률은?", "5.9", ["교통", "등락률"], "등락률 | 교통"],
		["refuses a cell without a name or period on its column", "교통은?", "5.9", ["교통"], NO],
		["refuses a cell without a name or period on its row", "등락률은?", "5.9", ["등락률"], NO],
	]);
	cases(noted, [
		["keeps a bracketed qualifier the label prints", "2025년 총매출은?", "33", ["매출 (총)"], "2025년 | 매출 (총)"],
		["and refuses the row with another qualifier", "2025년 총매출은?", "17", ["매출 (총)"], NO],
		["lets a name carry a note the label omits", "2025년 비용 합계는?", "5", ["비용 합계 (B)"], "2025년 | 비용 합계"],
	]);
	cases(marked, [
		["ignores brackets, footnote marks, dot variants", oil, "5.1", dotted, "외국인·귀화자 2025 | (석유류)", ["2025"]],
		["refuses the other header under the same year", oil, "5.1", ["(석유류)", "한국인3)"], NO, ["2025"]],
	]);
	cases(page(line(70, ["출산 순위별 구성비", 300]), ...TWO_MONTHS), [
		["finds a name in the caption", "8월 첫째아 구성비는?", "63.4", ["첫째아", "구성비"], "8월 | 첫째아"],
		["refuses a name printed nowhere", "8월 첫째아 사망률은?", "63.4", ["첫째아", "사망률"], NO],
	]);
	cases(page(line(98, ["사망자", 80], ["358", 260], ["363", 330]), ...TWO_MONTHS), [
		["does not look for a name in a table printed above", "8월 첫째아 사망자는?", "63.4", ["첫째아", "사망자"], NO],
	]);
});

describe("locateCell lets the question pick and the value confirm", () => {
	const changes = page(
		line(100, ["2025년", 225], ["2026년", 365]),
		line(112, ["등락률", 190], ["기여도", 260], ["등락률", 330], ["기여도", 400]),
		row(130, "매출", "17", "22", "18", "23"),
		row(144, "비용", "33", "44", "34", "45"),
	);
	const regions = page(line(100, ["수익", 225]), line(112, ["동부", 190], ["서부", 260]), ...SALES_AND_COSTS);
	const running = page(
		line(100, ["2025년", 190], ["2025년", 260], ["2025년", 330]),
		line(112, ["누계", 260], ["전년비", 330]),
		row(130, "매출", "17", "12", "1.5"),
		row(144, "비용", "33", "21", "2.5"),
	);
	const twoTables = page(
		YEARS,
		...SALES_AND_COSTS,
		line(312, ["2025년", 190], ["2026년", 260]),
		row(330, "매출", "72", "73"),
	);
	const twinRows = page(
		line(112, ["등락률", 190], ["기여도", 260]),
		row(130, "전년동월비", "2.9", "0.61"),
		row(144, "전년동월비", "2.9", "0.33"),
	);
	const valueTwice = page(
		line(98, ["구성비", 295]),
		line(112, ["남자", 260], ["여자", 330]),
		line(130, ["첫째아", 80], ["63.4", 260], ["63.4", 330]),
		line(144, ["둘째아", 80], ["30.2", 260], ["29.9", 330]),
	);
	const grouped = page(
		line(112, ["’22→’23년", 260], ["’23→’24년", 330]),
		line(130, ["상향이동", 40], ["1분위", 110], ["30.0", 260], ["31.0", 330]),
		line(144, ["2분위", 110], ["20.5", 260], ["21.5", 330]),
		line(158, ["하향이동", 40], ["2분위", 110], ["20.5", 260], ["13.5", 330]),
		line(172, ["3분위", 110], ["15.5", 260], ["16.5", 330]),
	);
	const blocksWithAnEmptyRow = page(
		line(112, ["’22→’23년", 260], ["’23→’24년", 330]),
		line(130, ["소득이동", 40], ["4분위", 110], ["34.0", 260], ["32.4", 330]),
		line(144, ["5분위", 110], ["14.1", 260], ["13.5", 330]),
		line(158, ["상향이동", 40], ["4분위", 110], ["10.5", 260], ["10.3", 330]),
		line(172, ["5분위", 110], ["-", 260]),
		line(186, ["하향이동", 40], ["4분위", 110], ["23.5", 260], ["22.2", 330]),
		line(200, ["5분위", 110], ["14.1", 260], ["13.5", 330]),
	);
	const durations = page(
		line(100, ["Three Months", 225], ["Twelve Months", 365]),
		line(112, ["2025", 190], ["2024", 260], ["2025", 330], ["2024", 400]),
		row(130, "Research", "8,866", "7,765", "34,550", "31,370"),
		row(144, "Selling", "6,523", "6,443", "27,601", "26,097"),
	);
	const twelve = "Research in the twelve months of 2024?";
	cases(durations, [
		["takes the header the question prints", twelve, "31,370", ["Research"], "Twelve Months 2024 | Research"],
		["and not its sibling that only the proposal names", twelve, "7,765", ["Research", "Three Months"], NO],
		[
			"abstains when only the proposal tells them apart",
			"Research, 2024?",
			"7,765",
			["Research", "Three Months"],
			TWO,
		],
	]);
	const growth = ["매출", "등락률"];
	const revenue = ["매출", "수익"];
	const down = ["하향이동", "2분위"];
	const was = "’22→’23년";
	cases(changes, [
		["verifies the cell the question prints", "2025년 매출 등락률은?", "17", growth, "2025년 등락률 | 매출"],
		["trusts the names when it prints no label", "Sales growth in 2025?", "17", growth, "2025년 등락률 | 매출"],
		["refuses a row when the question prints another", "2025년 비용 등락률은?", "17", growth, NO],
		["refuses a column when the question prints another", "2025년 매출 기여도는?", "17", growth, NO],
	]);
	cases(regions, [
		["abstains between columns the question does not tell apart", "매출 수익은?", "17", revenue, TWO],
		["takes the column the question prints", "동부 매출 수익은?", "17", revenue, "수익 동부 | 매출"],
		["refuses a value from the other column", "동부 매출 수익은?", "22", revenue, NO],
	]);
	cases(running, [
		["prefers the header the question states whole", "2025년 매출은?", "17", ["매출"], "2025년 | 매출"],
		["takes the qualified header when printed", "2025년 매출 누계는?", "12", ["매출"], "2025년 누계 | 매출"],
		["refuses the qualified header's value otherwise", "2025년 매출은?", "12", ["매출"], NO],
	]);
	cases(twoTables, [["abstains when a second table prints the same labels", "2025년 매출은?", "17", ["매출"], TWO]]);
	cases(valueTwice, [
		["abstains when the value stands under both columns", "첫째아 구성비는?", "63.4", ["첫째아", "구성비"], TWO],
		["takes the one it prints", "여자 첫째아 구성비는?", "63.4", ["첫째아", "여자"], "구성비 여자 | 첫째아"],
	]);
	const bracketedTwins = page(
		YEARS,
		line(130, ["경제활동인구", 70], ["29,698", 190], ["29,866", 260]),
		line(144, ["(참가율)", 80], ["(", 177], ["4.8)", 195], ["(64.9)", 260]),
		line(158, ["남자", 80], ["16,407", 190], ["16,551", 260]),
		line(172, ["(참가율)", 80], ["(72.6)", 190], ["(72.8)", 260]),
	);
	cases(bracketedTwins, [
		[
			"reads a number whose bracket stands apart, so its row is a twin",
			"2026년 경제활동인구 참가율은?",
			"(72.8)",
			["경제활동인구", "참가율"],
			NO,
		],
	]);
	const labelsBelowTheirFirstRow = page(
		line(112, ["2025년", 260], ["2026년", 330]),
		line(130, ["공산품", 110], ["32.3", 260], ["33.0", 330]),
		line(144, ["수출", 40], ["농산품", 110], ["5.0", 260], ["6.0", 330]),
		line(158, ["공산품", 110], ["15.2", 260], ["16.0", 330]),
		line(172, ["수입", 40], ["농산품", 110], ["7.0", 260], ["8.0", 330]),
	);
	const blockWithoutHeaders = page(
		YEARS,
		row(130, "Receipts", "5,485", "5,600"),
		row(144, "Outlays", "7,266", "7,400"),
		line(200, ["As a percent of GDP:", 120]),
		row(214, "Receipts", "18.7", "18.9"),
		row(228, "Outlays", "24.8", "25.0"),
	);
	cases(labelsBelowTheirFirstRow, [
		["refuses a twin row when the other has no group label", "2026년 수출 공산품은?", "16.0", ["공산품"], NO],
	]);
	cases(blockWithoutHeaders, [
		["refuses a row repeated in a block without headers", "2025년 Receipts?", "5,485", ["Receipts"], NO],
	]);
	cases(twinRows, [
		["refuses twin rows the names cannot tell apart", "전년동월비 등락률은?", "2.9", ["전년동월비", "등락률"], NO],
	]);
	cases(grouped, [
		["takes a repeated label by its group", `${was} 하향이동 2분위는?`, "20.5", down, `${was} | 하향이동 2분위`],
		["and not when only the proposal names the group", `${was} 2분위는?`, "20.5", down, NO],
		["nor under another period", "’23→’24년 하향이동 2분위는?", "20.5", down, NO],
		["nor for the range read the other way round", "’23→’22년 하향이동 2분위는?", "20.5", down, NO],
		["gives a row the group above it", `${was} 하향이동 3분위는?`, "15.5", ["3분위"], `${was} | 하향이동 3분위`],
		["and not another group", `${was} 상향이동 3분위는?`, "15.5", ["상향이동", "3분위"], NO],
	]);
	cases(blocksWithAnEmptyRow, [
		["compares a twin below a row of empty marks", "’23→’24년 5분위는?", "13.5", ["5분위"], NO],
		["takes that twin by its group", "’23→’24년 하향이동 5분위는?", "13.5", ["5분위"], "’23→’24년 | 하향이동 5분위"],
	]);
});

describe("locateCell row labels", () => {
	const letterSpaced = page(
		line(112, ["2025년", 260], ["2026년", 330]),
		line(130, ["부", 70], ["산", 95], ["1,390", 260], ["1,426", 330]),
		line(144, ["울", 70], ["산", 95], ["1,201", 260], ["1,426", 330]),
		line(158, ["대", 70], ["전", 95], ["7,673", 260], ["7,702", 330]),
	);
	const stacked = page(
		line(112, ["2025년", 260], ["2026년", 330]),
		line(130, ["남", 40], ["25-29세", 110], ["25.0", 260], ["26.3", 330]),
		line(144, ["자", 40], ["30-34세", 110], ["53.6", 260], ["57.1", 330]),
		line(158, ["35-39세", 110], ["29.2", 260], ["30.9", 330]),
		line(172, ["여", 40], ["25-29세", 110], ["44.3", 260], ["47.3", 330]),
		line(186, ["자", 40], ["30-34세", 110], ["57.6", 260], ["61.2", 330]),
		line(200, ["35-39세", 110], ["21.1", 260], ["22.6", 330]),
	);
	const oneSyllableOnTop = page(
		line(130, ["남", 40], ["25-29세", 110], ["25.0", 260], ["26.3", 330]),
		line(144, ["30-34세", 110], ["53.6", 260], ["57.1", 330]),
	);
	const footnoted = page(
		line(112, ["2025년", 260], ["2026년", 330]),
		line(130, ["계 1)", 80], ["100.0", 260], ["100.1", 330]),
		line(144, ["첫째아 *", 80], ["62.4", 260], ["63.4", 330]),
		line(158, ["둘째아¹⁾", 80], ["30.2", 260], ["30.1", 330]),
		line(172, ["셋째아", 80], ["¹⁾", 110], ["7.4", 260], ["6.5", 330]),
		line(186, ["넷째아1)", 80], ["1.4", 260], ["1.5", 330]),
		line(200, ["(PM10)", 80], ["41", 260], ["38", 330]),
	);
	const ranges = page(
		line(112, ["2024년", 190], ["2025년", 260], ["2026년", 330]),
		row(130, "30 - 34세", "48.3", "53.6", "-"),
		row(144, "35 - 39세", "26.7", "30.9", "30.8"),
	);
	const touching = page(
		line(112, ["2025", 250], ["년", 265], ["2026", 320], ["년", 335], ["p", 342.5]),
		line(130, ["20~24", 70], ["세", 87.5], ["4.3", 260], ["5.1", 330]),
	);
	const cities = (seoul: string, seoulX: number) =>
		page(
			line(112, ["2025년", 260], ["2026년", 330]),
			line(130, [seoul, seoulX], ["9,120", 260], ["9,300", 330]),
			line(144, ["대전", 80], ["1,390", 260], ["1,426", 330]),
		);
	const men = ["남자", "35-39세"];
	const costs = ["Cost of sales", "Services"];
	const totalUnderItsParts = page(
		YEARS,
		line(130, ["Cost of sales:", 75]),
		line(144, ["Products", 80], ["47", 190], ["44", 260]),
		line(158, ["Services", 80], ["7", 190], ["6", 260]),
		line(172, ["Total cost", 95], ["54", 190], ["50", 260]),
		line(186, ["Gross margin", 100], ["48", 190], ["43", 260]),
	);
	const parentsWithTotals = page(
		YEARS,
		line(130, ["남편 연상", 80], ["60", 190], ["61", 260]),
		line(144, ["1~2세", 95], ["25", 190], ["26", 260]),
		line(158, ["3~5세", 95], ["35", 190], ["35", 260]),
		line(172, ["아내 연상", 80], ["40", 190], ["39", 260]),
		line(186, ["1~2세", 95], ["22", 190], ["21", 260]),
		line(200, ["3~5세", 95], ["18", 190], ["18", 260]),
		line(214, ["기타", 80], ["9", 190], ["8", 260]),
		line(228, ["6세 이상", 95], ["4", 190], ["3", 260]),
	);
	const twinUnderTwoLevels = page(
		YEARS,
		line(130, ["보유 기관", 70]),
		line(144, ["조합", 90], ["650", 190], ["660", 260]),
		line(158, ["대출 종류", 70]),
		line(172, ["회전", 80], ["1,000", 190], ["1,100", 260]),
		line(186, ["은행", 90], ["900", 190], ["950", 260]),
		line(200, ["조합", 90], ["85", 190], ["86", 260]),
	);
	cases(twinUnderTwoLevels, [
		[
			"takes a twin row when the question prints each group label that sets it apart",
			"2026년 대출 회전 조합은?",
			"86",
			["조합", "회전"],
			"2026년 | 대출 종류 회전 조합",
		],
		["and not when only the proposal names one of them", "2026년 대출 조합은?", "86", ["조합", "회전"], NO],
	]);
	const twinUnderALatinParent = page(
		YEARS,
		line(130, ["Holders", 70]),
		line(144, ["Union", 95], ["650", 190], ["660", 260]),
		line(158, ["Revolving", 80], ["1,000", 190], ["1,100", 260]),
		line(172, ["Banks", 95], ["915", 190], ["1,014", 260]),
		line(186, ["Union", 95], ["85", 190], ["86", 260]),
	);
	cases(twinUnderALatinParent, [
		[
			"takes the twin under the parent the question prints",
			"Revolving union in 2026?",
			"86",
			["Union"],
			"2026년 | Holders Revolving Union",
		],
		["and does not read that parent inside a longer word", "Nonrevolving union in 2026?", "86", ["Union"], NO],
	]);
	cases(totalUnderItsParts, [
		[
			"reads a group label printed above the first row",
			"2025년 Services cost of sales?",
			"7",
			costs,
			"2025년 | Cost of sales: Services",
		],
		[
			"does not head the totals under a run of sibling rows with the last of them",
			"2025년 Services total?",
			"54",
			["Services", "Total cost"],
			NO,
		],
	]);
	cases(parentsWithTotals, [
		[
			"heads two or more rows at one deeper indent with the numbered row above them",
			"2026년 남편 연상 1~2세는?",
			"26",
			["1~2세"],
			"2026년 | 남편 연상 1~2세",
		],
		["keeps the same label under the other parent apart", "2026년 아내 연상 1~2세는?", "26", ["1~2세"], NO],
		["abstains when the question prints neither parent", "2026년 1~2세는?", "26", ["1~2세"], NO],
		["does not head a single deeper row", "2026년 6세 이상은?", "3", ["6세 이상"], "2026년 | 6세 이상"],
	]);
	cases(letterSpaced, [
		["joins the letter-spaced syllables of a label", "2026년 부산은?", "1,426", ["부산"], "2026년 | 부 산"],
		["and tells such rows apart", "2026년 대전은?", "1,426", ["대전"], NO],
	]);
	cases(stacked, [
		["reads a label stacked a syllable a row", "2026년 남자 35-39세는?", "30.9", men, "2026년 | 남자 35-39세"],
		["and keeps the groups apart", "2026년 여자 35-39세는?", "30.9", ["여자", "35-39세"], NO],
	]);
	cases(oneSyllableOnTop, [
		["does not look above the table for a stacked label", "30-34세는?", "57.1", ["30-34세"], NO],
	]);
	cases(footnoted, [
		["leaves a footnote mark out of a label", "2026년 첫째아는?", "63.4", first, "2026년 | 첫째아"],
		["also a numbered one", "2026년 계는?", "100.1", ["계"], "2026년 | 계"],
		["and a superscript one", "2026년 둘째아는?", "30.1", ["둘째아"], "2026년 | 둘째아¹⁾"],
		["also set apart", "2026년 셋째아는?", "6.5", ["셋째아"], "2026년 | 셋째아"],
		["also a plain one glued to the word", "2026년 넷째아는?", "1.5", ["넷째아"], "2026년 | 넷째아1)"],
		["but not a digit inside brackets", "2026년 PM은?", "38", ["PM"], NO],
		["which is part of the name", "2026년 PM10은?", "38", ["PM10"], "2026년 | (PM10)"],
	]);
	cases(ranges, [
		["reads a dash between numbers into the label", "2025년 35-39세는?", "30.9", ["35 - 39세"], "2025년 | 35 - 39세"],
		["and a lone dash as an empty cell", "2025년 30-34세는?", "53.6", ["30 - 34세"], "2025년 | 30 - 34세"],
		["so the rows stay apart", "2025년 30-34세는?", "30.9", ["30 - 34세"], NO],
	]);
	cases(touching, [
		["writes words that touch on the page as one word", "2026년 20~24세는?", "5.1", ["20~24세"], "2026년p | 20~24세"],
	]);
	cases(cities("서울특별시", 80), [
		["needs the name on the row's own line", "2026년 서울특별시는?", "1,426", ["서울특별시"], NO],
	]);
	cases(cities("서울", 79), [
		["takes labels at the same indent as siblings", "2026년 대전은?", "1,426", ["대전"], "2026년 | 대전"],
	]);
});

describe("locateCell table structure", () => {
	const dense = page(
		line(112, ["7월", 260], ["8월", 283]),
		line(130, ["첫째아", 80], ["62.1", 260], ["63.4", 283]),
		line(144, ["둘째아", 80], ["30.2", 260], ["29.9", 283]),
	);
	const smallType = (text: string, x0: number, x1: number) => ({ text, x0, y0: 141, x1, y1: 147 });
	const smallRow = [smallType("둘째아", 230, 248), smallType("30.2", 252, 264), smallType("29.9", 324, 336)];
	const prose = line(170, ["전월보다", 80], ["1.3", 260], ["0.4", 330], ["포인트", 380], ["올라", 420], ["높다", 460]);
	const withProse = page(...TWO_MONTHS, prose, line(800, ["-", 280], ["7", 297], ["-", 314]));
	const shifted = page(line(98, ["2026년", 270]), line(112, ["7월", 235], ["8월", 305]), ...TWO_MONTHS.slice(1));
	const spaced = page(line(112, ["출생아", 250], ["수", 276], ["사망자", 320], ["수", 346]), ...BY_MEASURE.slice(1));
	const titled = page(line(84, ["[표", 250], ["4]", 268], ["출산 순위별 구성비", 340]), [...MONTHS_UNDER_YEARS.words]);
	const fiveMonths = [
		line(112, ["5월", 190], ["6월", 260], ["7월", 330], ["8월", 400], ["9월", 470]),
		row(130, "첫째아", "61.0", "62.1", "63.4", "62.8", "63.9"),
		row(144, "둘째아", "31.0", "30.2", "29.9", "30.1", "29.8"),
	];
	const threeYears = page(line(100, ["2024년", 225], ["2025년", 330], ["2026년", 435]), ...fiveMonths);
	const august: Case = ["reads the table under it", "8월 첫째아는?", "63.4", first, "8월 | 첫째아"];
	const sideBySide = page(
		line(100, ["Domestic", 225], ["Foreign", 565]),
		line(112, ["2023", 190], ["2024", 260], ["2025", 530], ["2026", 600]),
		line(130, ["Apples", 80], ["11", 190], ["12", 260], ["Steel", 430], ["31", 530], ["32", 600]),
		line(144, ["Bananas", 80], ["21", 190], ["22", 260], ["Oil", 430], ["41", 530], ["42", 600]),
		line(158, ["Pears", 80], ["27", 190], ["28", 260], ["51", 530], ["52", 600]),
	);
	cases(sideBySide, [
		["reads the first of two tables side by side", "Apples in 2024?", "12", ["Apples"], "Domestic 2024 | Apples"],
		["does not carry a row label past the second table's label", "Apples in 2026?", "32", ["Apples"], NO],
		["nor on a row that leaves that label blank", "Pears in 2026?", "52", ["Pears"], NO],
	]);
	cases(page(YEARS, row(130, "매출", "17", "22"), row(144, "증감", "△33", "44")), [
		["reads past a number that a triangle marks as negative", "2026년 증감은?", "44", ["증감"], "2026년 | 증감"],
		["confirms it with a minus sign", "2025년 증감은?", "-33", ["증감"], "2025년 | 증감"],
		["and not without the sign", "2025년 증감은?", "33", ["증감"], NO],
	]);
	cases(page(YEARS, ...SALES_AND_COSTS, row(700, "이익", "88", "99")), [
		["reads a row inside the table", "2025년 비용은?", "33", ["비용"], "2025년 | 비용"],
		["ends the table at a gap of several lines", "2025년 이익은?", "88", ["이익"], NO],
	]);
	cases(dense, [august, ["keeps close columns apart", "7월 첫째아는?", "63.4", first, NO]]);
	cases(page(...TWO_MONTHS.slice(0, 2), smallRow), [
		["measures a word gap in the type size of its line", "7월 둘째아는?", "30.2", ["둘째아"], "7월 | 둘째아"],
	]);
	cases(withProse, [
		august,
		["does not take a sentence that quotes numbers for a row", "8월 전월보다는?", "0.4", ["전월보다"], NO],
		["nor a page number", "8월 첫째아는?", "7", first, NO],
	]);
	cases(page(line(112, ["7월", 281], ["8월", 351]), ...TWO_MONTHS.slice(1)), [
		august,
		["lets an off-centre header head only its own column", "7월 첫째아는?", "63.4", first, NO],
	]);
	cases(shifted, [
		["centres a spanning header on those below", "2026년 8월 첫째아는?", "63.4", first, "2026년 8월 | 첫째아"],
		["so its year is checked", "2025년 8월 첫째아는?", "63.4", first, NO],
	]);
	cases(spaced, [
		["reads Hangul words set a little apart as one header", "부산 출생아 수는?", "1,426", busan, "출생아 수 | 부산"],
		["and keeps the two headers apart", "부산 사망자 수는?", "1,426", ["부산", "사망자 수"], NO],
	]);
	describe.each([
		["the last row of a table above", line(98, ["사망자", 80], ["358", 260], ["363", 330])],
		["a bracketed unit note", line(98, ["(단위: 2025년=100)", 330])],
		["a line over a column it does not head", line(98, ["2025년 인구동향 출산 순위별 구성비", 250])],
		["a line several line heights above", line(70, ["2025년", 330])],
	])("with the header ending at %s", (_why, above) => {
		cases(page(above, ...TWO_MONTHS), [august]);
	});
	cases(titled, [
		["ends the header where a column has two cells", "2025년 9월 첫째아는?", "62.1", first, "2025년 9월 | 첫째아"],
	]);
	cases(page(line(100, ["2026년", 330]), ...fiveMonths), [
		["widens a centred header to the table edge", "2026년 5월 첫째아는?", "61.0", first, "2026년 5월 | 첫째아"],
	]);
	cases(threeYears, [
		["widens a header beside others", "2024년 6월 첫째아는?", "62.1", first, "2024년 6월 | 첫째아"],
		["never over a column another header heads", "2025년 6월 첫째아는?", "62.1", first, NO],
	]);
});

describe("locateCell boxes", () => {
	it("returns the cell, row, column and table boxes with the labels and the printed value", () => {
		const proposal = { value: "63.4", identifiers: first, periods: [] };
		expect(locateCell(MONTHS_UNDER_YEARS, proposal, "2026년 9월 첫째아는?")).toEqual({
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

	it("stops the cell box half-way to the neighbouring rows and columns", () => {
		const tight = page(
			line(112, ["2025년", 190], ["2026년", 240]),
			line(130, ["남자", 80], ["100,000.0", 190], ["200,000.0", 240]),
			line(143, ["여자", 80], ["300,000.0", 190], ["400,000.0", 240]),
			line(156, ["합계", 80], ["400,000.0", 190], ["600,000.0", 240]),
		);
		const located = locateCell(tight, { value: "300,000.0", identifiers: ["여자"], periods: [] }, "2025년 여자는?");
		expect(located.found && located.cell).toEqual({ x0: 164.5, y0: 136.5, x1: 215, y1: 149.5 });
	});
});
