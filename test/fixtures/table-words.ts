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

export function onePagePdf(pageBoxes: string, drawn: readonly Placed[] = [["17", 250]], baselines = [380]): string {
	const text = drawn
		.map(([word, x], index) => `BT /F1 12 Tf ${x} ${baselines[index] ?? baselines[0]} Td (${word}) Tj ET\n`)
		.join("");
	const objects = [
		"<< /Type /Catalog /Pages 2 0 R >>",
		"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
		`<< /Type /Page /Parent 2 0 R ${pageBoxes} /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>`,
		`<< /Length ${text.length} >>\nstream\n${text}endstream`,
		"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
	];
	let pdf = "%PDF-1.4\n";
	const offsets = objects.map((object, index) => {
		const offset = pdf.length;
		pdf += `${index + 1} 0 obj\n${object}\nendobj\n`;
		return offset;
	});
	const xref = offsets.map((offset) => `${String(offset).padStart(10, "0")} 00000 n \n`).join("");
	return `${pdf}xref\n0 6\n0000000000 65535 f \n${xref}trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n${pdf.length}\n%%EOF\n`;
}
