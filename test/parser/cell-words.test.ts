import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { parseBboxXhtml, readPageWords } from "../../src/parser/cell-words.ts";

const XHTML = `<!DOCTYPE html>
<html><body><doc>
  <page width="595.220000" height="842.000000">
    <word xMin="68.0" yMin="516.1" xMax="79.0" yMax="528.4">A&amp;B</word>
    <word xMin="142.5" yMin="516.1" xMax="161.0" yMax="528.4">&lt;0.75&gt;</word>
    <word xMin="195.0" yMin="516.1" xMax="214.0" yMax="528.4">&apos;26</word>
  </page>
</doc></body></html>`;

function onePagePdf(pageBoxes: string): string {
	const text = "BT /F1 12 Tf 250 380 Td (17) Tj ET\n";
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

describe.skipIf(spawnSync("pdftotext", ["-v"]).error !== undefined)("readPageWords with pdftotext", () => {
	it("reads a page whose boxes agree and abstains on a page cropped inside its media box", async () => {
		const dir = mkdtempSync(join(tmpdir(), "autorag-cell-words-"));
		try {
			const whole = join(dir, "whole.pdf");
			const cropped = join(dir, "cropped.pdf");
			writeFileSync(whole, onePagePdf("/MediaBox [0 0 600 600]"));
			writeFileSync(cropped, onePagePdf("/MediaBox [0 0 600 600] /CropBox [100 100 500 500]"));
			expect(await readPageWords(whole, 1)).toMatchObject({
				ok: true,
				page: { widthPt: 600, heightPt: 600, words: [{ text: "17", x0: 250 }] },
			});
			expect(await readPageWords(cropped, 1)).toMatchObject({ ok: false, diagnostic: "geometry-mismatch" });
		} finally {
			rmSync(dir, { recursive: true, force: true });
		}
	});
});

describe("parseBboxXhtml", () => {
	it("reads the page box and each word box in page points", () => {
		expect(parseBboxXhtml(XHTML)).toEqual({
			widthPt: 595.22,
			heightPt: 842,
			words: [
				{ text: "A&B", x0: 68, y0: 516.1, x1: 79, y1: 528.4 },
				{ text: "<0.75>", x0: 142.5, y0: 516.1, x1: 161, y1: 528.4 },
				{ text: "'26", x0: 195, y0: 516.1, x1: 214, y1: 528.4 },
			],
		});
	});

	it("returns nothing when the output has no page element", () => {
		expect(parseBboxXhtml("<html><body></body></html>")).toBeUndefined();
	});
});

describe("readPageWords", () => {
	it("returns the words of the requested page", async () => {
		const calls: [string, number, string][] = [];
		const result = await readPageWords("/docs/report.pdf", 7, async (pdfPath, pageNumber, box) => {
			calls.push([pdfPath, pageNumber, box]);
			return XHTML;
		});
		expect(calls).toEqual([
			["/docs/report.pdf", 7, "media"],
			["/docs/report.pdf", 7, "crop"],
		]);
		expect(result.ok && result.page.words.length).toBe(3);
	});

	it("abstains when a crop box moves the words, because the renderer may draw either box", async () => {
		const cropped = XHTML.replace('width="595.220000"', 'width="495.220000"').replaceAll('xMin="', 'xMin="-');
		const result = await readPageWords("/docs/report.pdf", 7, async (_pdfPath, _pageNumber, box) =>
			box === "crop" ? cropped : XHTML,
		);
		expect(result).toMatchObject({ ok: false, diagnostic: "geometry-mismatch" });
	});

	it("reports a missing pdftotext as a diagnostic instead of throwing", async () => {
		const missing = Object.assign(new Error("spawn pdftotext ENOENT"), { code: "ENOENT" });
		const result = await readPageWords("/docs/report.pdf", 1, async () => {
			throw missing;
		});
		expect(result).toEqual({ ok: false, diagnostic: "pdftotext-unavailable", detail: "spawn pdftotext ENOENT" });
	});

	it("keeps the underlying message when pdftotext fails", async () => {
		const result = await readPageWords("/docs/report.pdf", 1, async () => {
			throw new Error("Syntax Error: Couldn't find trailer dictionary");
		});
		expect(result).toEqual({
			ok: false,
			diagnostic: "pdftotext-failed",
			detail: "Syntax Error: Couldn't find trailer dictionary",
		});
	});

	it("reports a page without words as having no text layer", async () => {
		const scanned = `<page width="595" height="842">\n</page>`;
		expect(await readPageWords("/docs/scan.pdf", 1, async () => scanned)).toEqual({
			ok: false,
			diagnostic: "no-text-layer",
		});
	});
});
