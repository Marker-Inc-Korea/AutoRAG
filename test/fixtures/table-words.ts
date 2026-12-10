import type { PageWord, PageWords } from "../../src/parser/cell-words.ts";

type Placed = readonly [text: string, centreX: number];

const EM = 10;
const LABEL_X = 80;
const COLUMN_X = [190, 260, 330, 400, 470] as const;

export function line(midY: number, ...placed: readonly Placed[]): PageWord[] {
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

export function row(midY: number, label: string, ...values: readonly string[]): PageWord[] {
	return line(midY, [label, LABEL_X], ...values.map((value, index): Placed => [value, COLUMN_X[index]!]));
}

export function page(...lines: readonly PageWord[][]): PageWords {
	return { widthPt: 595, heightPt: 842, words: lines.flat() };
}

export const MONTHS_UNDER_YEARS = page(
	line(60, ["(단위: %)", 440]),
	line(100, ["2025년", 260], ["2026년p", 400]),
	line(106, ["2024년", 190]),
	line(112, ["9월", 260], ["7월", 330], ["8월", 400], ["9월", 470]),
	row(130, "첫째아", "61.0", "62.1", "63.4", "62.8", "63.4"),
	row(144, "둘째아", "31.0", "30.2", "29.9", "30.1", "29.8"),
);
