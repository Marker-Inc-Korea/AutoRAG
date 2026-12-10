import { describe, expect, it } from "vitest";
import { foldLabel, parseCellNumber, parsePeriods } from "../../src/parser/cell-labels.ts";

describe("label normalization", () => {
	it("folds spacing, quote, dash and dot variants to one spelling", () => {
		expect(foldLabel("전 남")).toBe("전남");
		expect(foldLabel("숙박․음식")).toBe(foldLabel("숙박·음식"));
		expect(foldLabel("외국인ㆍ귀화자")).toBe(foldLabel("외국인·귀화자"));
		expect(foldLabel("’23→’24년")).toBe("'23→'24년");
		expect(foldLabel("65–84세")).toBe("65-84세");
		expect(foldLabel("１～２세")).toBe("1~2세");
	});

	it("reads printed numbers and leaves years and words alone", () => {
		expect(parseCellNumber("1,426")).toBe("1426");
		expect(parseCellNumber("−8.0")).toBe("-8.0");
		expect(parseCellNumber("△2.9")).toBe("-2.9");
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
		expect(read("Q4 2025")).toEqual({ years: [2025], months: [], quarters: [4] });
		expect(read("2025 4/4")).toEqual({ years: [2025], months: [], quarters: [4] });
		expect(read("'26년 3QP")).toEqual({ years: [2026], months: [], quarters: [3] });
		expect(read("Sep 2026r")).toEqual({ years: [2026], months: [9], quarters: [] });
		expect(read("Sep 2026 from")).toEqual({ years: [2026], months: [9], quarters: [] });
		expect(read("Sep 2026th")).toEqual({ years: [2026], months: [], quarters: [] });
		expect(read("'26년 1~3Q")).toEqual({ years: [2026], months: [], quarters: [] });
	});
});
