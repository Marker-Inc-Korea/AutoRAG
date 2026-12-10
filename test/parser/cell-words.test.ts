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
		const calls: [string, number][] = [];
		const result = await readPageWords("/docs/report.pdf", 7, async (pdfPath, pageNumber) => {
			calls.push([pdfPath, pageNumber]);
			return XHTML;
		});
		expect(calls).toEqual([["/docs/report.pdf", 7]]);
		expect(result.ok && result.page.words.length).toBe(3);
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
