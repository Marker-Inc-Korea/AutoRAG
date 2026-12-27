import JSZip from "jszip";
import { describe, expect, it } from "vitest";
import { alignPages } from "../../src/parser/pages.ts";

const DOC = ["# Title", "", "alpha one", "alpha two", "", "bravo one", "", "charlie one", "charlie two", ""].join("\n");

describe("alignPages", () => {
	it("maps each page's markdown to the 1-based line range it occupies", () => {
		const pages = alignPages(
			DOC,
			[
				{ page: 1, markdown: "# Title\n\nalpha one\nalpha two" },
				{ page: 2, markdown: "bravo one" },
				{ page: 3, markdown: "charlie one\ncharlie two" },
			],
			"layout",
			3,
		);
		expect(pages).toEqual({
			mode: "layout",
			pageCount: 3,
			spans: [
				{ page: 1, lineStart: 1, lineEnd: 4 },
				{ page: 2, lineStart: 6, lineEnd: 6 },
				{ page: 3, lineStart: 8, lineEnd: 9 },
			],
		});
	});

	it("skips a page with empty markdown (a table continued across pages) without moving its neighbours", () => {
		const pages = alignPages(
			DOC,
			[
				{ page: 1, markdown: "# Title\n\nalpha one\nalpha two" },
				{ page: 2, markdown: "" },
				{ page: 3, markdown: "charlie one\ncharlie two" },
			],
			"layout",
			3,
		);
		expect(pages?.spans).toEqual([
			{ page: 1, lineStart: 1, lineEnd: 4 },
			{ page: 3, lineStart: 8, lineEnd: 9 },
		]);
	});

	it("skips a page whose markdown is not in the document instead of guessing", () => {
		const pages = alignPages(
			DOC,
			[
				{ page: 1, markdown: "alpha one\nalpha two" },
				{ page: 2, markdown: "text kordoc rendered differently" },
				{ page: 3, markdown: "charlie one" },
			],
			"layout",
		);
		expect(pages?.spans.map((span) => span.page)).toEqual([1, 3]);
	});

	it("matches repeated page text in order, never twice at the same place", () => {
		const doc = "same\n\nsame\n\nsame\n";
		const pages = alignPages(
			doc,
			[
				{ page: 1, markdown: "same" },
				{ page: 2, markdown: "same" },
				{ page: 3, markdown: "same" },
			],
			"layout",
		);
		expect(pages?.spans).toEqual([
			{ page: 1, lineStart: 1, lineEnd: 1 },
			{ page: 2, lineStart: 3, lineEnd: 3 },
			{ page: 3, lineStart: 5, lineEnd: 5 },
		]);
	});

	it("lets two pages share the line kordoc joined across the page break", () => {
		const doc = "head\n\nend of page one start of page two\n\ntail\n";
		const pages = alignPages(
			doc,
			[
				{ page: 1, markdown: "head\n\nend of page one" },
				{ page: 2, markdown: "start of page two\n\ntail" },
			],
			"layout",
		);
		expect(pages?.spans).toEqual([
			{ page: 1, lineStart: 1, lineEnd: 3 },
			{ page: 2, lineStart: 3, lineEnd: 5 },
		]);
	});

	it("ignores whitespace differences, including a line break kordoc turned into a space", () => {
		const pages = alignPages(
			"one two\nthree\n\nfour\n",
			[
				{ page: 1, markdown: "one\ntwo three" },
				{ page: 2, markdown: "four" },
			],
			"layout",
		);
		expect(pages?.spans).toEqual([
			{ page: 1, lineStart: 1, lineEnd: 2 },
			{ page: 2, lineStart: 4, lineEnd: 4 },
		]);
	});

	it("takes a page that does not start where the previous one ended only when its text is unique", () => {
		const doc = "intro\n\nrepeat\n\nmiddle\n\nrepeat\n";
		expect(
			alignPages(
				doc,
				[
					{ page: 1, markdown: "intro" },
					{ page: 2, markdown: "gap text not in doc" },
					{ page: 3, markdown: "repeat" },
				],
				"layout",
			)?.spans.map((span) => span.page),
		).toEqual([1]);
		expect(
			alignPages(
				doc,
				[
					{ page: 1, markdown: "intro" },
					{ page: 2, markdown: "middle" },
				],
				"layout",
			)?.spans,
		).toEqual([
			{ page: 1, lineStart: 1, lineEnd: 1 },
			{ page: 2, lineStart: 5, lineEnd: 5 },
		]);
	});

	it("keeps the mode so a section approximation is never mistaken for a layout page", () => {
		expect(alignPages("a\n\nb\n", [{ page: 1, markdown: "a" }], "section")?.mode).toBe("section");
	});

	it("reports nothing when no page aligns", () => {
		expect(alignPages("a\n", [], "layout")).toBeUndefined();
		expect(alignPages("a\n", [{ page: 1, markdown: "" }], "layout")).toBeUndefined();
	});

	it("ignores pages that go backwards", () => {
		const pages = alignPages(
			"a\n\nb\n",
			[
				{ page: 2, markdown: "b" },
				{ page: 1, markdown: "a" },
			],
			"layout",
		);
		expect(pages?.spans).toEqual([{ page: 2, lineStart: 3, lineEnd: 3 }]);
	});

	it.each(["| A |", "| y |"])("does not move a continuation into a later table (%s)", (firstRow) => {
		const first = "| A |\n| --- |\n| x |";
		const last = "## B\n| B |\n| --- |\n| y |\n| z |";
		const missing = `${firstRow}\n| --- |\n${firstRow === "| A |" ? "| y |\n| z |" : "| z |"}`;
		const pages = [first, missing, last].map((markdown, i) => ({ page: i + 1, markdown }));
		expect(alignPages(`${first}\n\n${last}`, pages, "layout")?.spans).toEqual([
			{ page: 1, lineStart: 1, lineEnd: 3 },
			{ page: 3, lineStart: 5, lineEnd: 9 },
		]);
	});

	it("withholds a repeated header when both a continuation and a later verbatim table fit", () => {
		const header = "| A |\n| --- |";
		const first = `${header}\n| x |`;
		const last = `## B\n${header}\n| y |`;
		const doc = `${first}\n| y |\n\n${last}`;
		const pages = [first, `${header}\n| y |`, last].map((markdown, i) => ({ page: i + 1, markdown }));
		expect(alignPages(doc, pages, "layout")?.spans).toEqual([
			{ page: 1, lineStart: 1, lineEnd: 3 },
			{ page: 3, lineStart: 6, lineEnd: 9 },
		]);
	});

	it("aligns continued multi-page GFM tables when per-page markdown inserts a synthetic delimiter or repeats the table header", () => {
		const doc = [
			"## 제10장 총괄표",
			"",
			"| 연도 | 항목 | 한도 |",
			"| --- | --- | --- |",
			"| 2025년 | 정밀장비비 | 320만 원 |",
			"| 2026년 | 비교품목100 | 70만 원 |",
			"| 2026년 | 비교품목101 | 71만 원 |",
			"| 2026년 | 비교품목198 | 48만 원 |",
			"| 2026년 | 정밀장비비 | 480만 원 |",
			"",
			"부칙: 공고일 기준 적용",
		].join("\n");

		const syntheticDelimiterPages = alignPages(
			doc,
			[
				{
					page: 10,
					markdown: [
						"## 제10장 총괄표",
						"",
						"| 연도 | 항목 | 한도 |",
						"| --- | --- | --- |",
						"| 2025년 | 정밀장비비 | 320만 원 |",
					].join("\n"),
				},
				{
					page: 14,
					markdown: [
						"| 2026년 | 비교품목100 | 70만 원 |",
						"| --- | --- | --- |",
						"| 2026년 | 비교품목101 | 71만 원 |",
					].join("\n"),
				},
				{
					page: 19,
					markdown: [
						"| 2026년 | 비교품목198 | 48만 원 |",
						"| --- | --- | --- |",
						"| 2026년 | 정밀장비비 | 480만 원 |",
						"",
						"부칙: 공고일 기준 적용",
					].join("\n"),
				},
			],
			"layout",
			19,
		);
		expect(syntheticDelimiterPages?.spans).toEqual([
			{ page: 10, lineStart: 1, lineEnd: 5 },
			{ page: 14, lineStart: 6, lineEnd: 7 },
			{ page: 19, lineStart: 8, lineEnd: 11 },
		]);

		const repeatedChunk = [
			"| 연도 | 항목 | 한도 |",
			"| --- | --- | --- |",
			"| 2026년 | 정밀장비비 | 480만 원 |",
		].join("\n");
		expect(locateChunk(doc, repeatedChunk, syntheticDelimiterPages)).toEqual({
			lineStart: 9,
			lineEnd: 9,
			pageStart: 19,
			pageEnd: 19,
			section: "제10장 총괄표",
		});

		const repeatedHeaderPages = alignPages(
			doc,
			[
				{
					page: 10,
					markdown: [
						"## 제10장 총괄표",
						"",
						"| 연도 | 항목 | 한도 |",
						"| --- | --- | --- |",
						"| 2025년 | 정밀장비비 | 320만 원 |",
					].join("\n"),
				},
				{
					page: 14,
					markdown: [
						"| 연도 | 항목 | 한도 |",
						"| --- | --- | --- |",
						"| 2026년 | 비교품목100 | 70만 원 |",
						"| 2026년 | 비교품목101 | 71만 원 |",
					].join("\n"),
				},
				{
					page: 19,
					markdown: [
						"| 연도 | 항목 | 한도 |",
						"| --- | --- | --- |",
						"| 2026년 | 비교품목198 | 48만 원 |",
						"| 2026년 | 정밀장비비 | 480만 원 |",
						"",
						"부칙: 공고일 기준 적용",
					].join("\n"),
				},
			],
			"layout",
			19,
		);
		expect(repeatedHeaderPages?.spans).toEqual([
			{ page: 10, lineStart: 1, lineEnd: 5 },
			{ page: 14, lineStart: 6, lineEnd: 7 },
			{ page: 19, lineStart: 8, lineEnd: 11 },
		]);
	});
});

import { readFile } from "node:fs/promises";
import { KordocParser } from "../../src/parser/kordoc.ts";
import { PptxParser } from "../../src/parser/office.ts";
import { locateChunk } from "../../src/retrieval/chunk-location.ts";
import { createDeckPptxFixture, createDocxFixture, createPptxFixture } from "../fixtures/document-formats.ts";
import { createMultiPagePdfBuffer } from "../fixtures/minimal-pdf.ts";

describe("KordocParser page index", () => {
	it("places every page of a multi-page PDF at the lines kordoc rendered it on", async () => {
		const bytes = createMultiPagePdfBuffer([
			["Alpha first page", "alpha second line"],
			["Bravo second page unique", "bravo more"],
			["Charlie third page", "charlie end"],
		]);
		const parsed = await new KordocParser().parse({ virtualPath: "/docs/a.pdf", bytes });
		expect(parsed.pages).toEqual({
			mode: "layout",
			pageCount: 3,
			spans: [
				{ page: 1, lineStart: 1, lineEnd: 3 },
				{ page: 2, lineStart: 5, lineEnd: 7 },
				{ page: 3, lineStart: 9, lineEnd: 11 },
			],
		});
		const lines = parsed.markdown.split("\n");
		expect(lines[4]).toBe("Bravo second page unique");
	});

	it("places pages whose boundary kordoc joined into one markdown line, and reports both pages for a chunk on it", async () => {
		const bytes = createMultiPagePdfBuffer([
			["Quarterly overview", "Zephyrine intro paragraph on page one"],
			["Kumquat budget table", "Only page two mentions the kumquat ledger"],
			["Appendix glossary", "Vermilion closing remarks on page three"],
		]);
		const parsed = await new KordocParser().parse({ virtualPath: "/docs/a.pdf", bytes });
		expect(parsed.markdown.split("\n")[2]).toBe("Zephyrine intro paragraph on page one Kumquat budget table");
		expect(parsed.pages?.spans).toEqual([
			{ page: 1, lineStart: 1, lineEnd: 3 },
			{ page: 2, lineStart: 3, lineEnd: 5 },
			{ page: 3, lineStart: 5, lineEnd: 7 },
		]);
		const only = locateChunk(parsed.markdown, "Vermilion closing remarks on page three", parsed.pages);
		expect(only).toMatchObject({ lineStart: 7, pageStart: 3, pageEnd: 3 });
		const shared = locateChunk(
			parsed.markdown,
			"Zephyrine intro paragraph on page one Kumquat budget table",
			parsed.pages,
		);
		expect(shared).toMatchObject({ lineStart: 3, pageStart: 1, pageEnd: 2 });
	});

	it("tolerates kordoc returning fewer pages than pageCount (real HWP5 fixture) and keeps the placed pages exact", async () => {
		const bytes = await readFile(new URL("../fixtures/hwp5/minimal-body-table.hwp", import.meta.url));
		const parsed = await new KordocParser().parse({ virtualPath: "/docs/a.hwp", bytes });
		expect(parsed.pages?.mode).toBe("layout");
		expect(parsed.pages?.pageCount).toBe(3);
		expect(parsed.pages?.spans.map((span) => span.page)).toEqual([1, 2]);
		const [first, second] = parsed.pages?.spans ?? [];
		expect(first?.lineStart).toBe(1);
		expect(second?.lineStart).toBeGreaterThan(first?.lineEnd ?? 0);
	});

	it("keeps pageMode section so the approximation can be told from a real page", async () => {
		const parser = new KordocParser({
			parse: async () => ({
				success: true,
				fileType: "hwpx",
				markdown: "one\n\ntwo\n",
				pages: [
					{ pageNumber: 1, markdown: "one" },
					{ pageNumber: 2, markdown: "two" },
				],
				metadata: { pageCount: 2, pageMode: "section" },
			}),
		});
		const parsed = await parser.parse({ virtualPath: "/docs/a.hwpx", bytes: new Uint8Array() });
		expect(parsed.pages?.mode).toBe("section");
	});

	it("reports no pages for a format kordoc gives none for, and for pages without a pageMode", async () => {
		const docx = await new KordocParser().parse({
			virtualPath: "/docs/a.docx",
			bytes: await createDocxFixture("plain words"),
		});
		expect(docx.pages).toBeUndefined();
		const unmoded = new KordocParser({
			parse: async () => ({
				success: true,
				markdown: "one\n",
				pages: [{ pageNumber: 1, markdown: "one" }],
			}),
		});
		expect((await unmoded.parse({ virtualPath: "/docs/a.pdf", bytes: new Uint8Array() })).pages).toBeUndefined();
	});

	it("aligns against the NFC text the mirror stores", async () => {
		const decomposed = "한글".normalize("NFD");
		const parser = new KordocParser({
			parse: async () => ({
				success: true,
				markdown: `${decomposed}\n\nnext\n`,
				pages: [
					{ pageNumber: 1, markdown: decomposed },
					{ pageNumber: 2, markdown: "next" },
				],
				metadata: { pageCount: 2, pageMode: "layout" },
			}),
		});
		const parsed = await parser.parse({ virtualPath: "/docs/a.pdf", bytes: new Uint8Array() });
		expect(parsed.pages?.spans).toHaveLength(2);
	});

	it("changes the parser version so existing mirrors re-parse and gain pages", () => {
		expect(new KordocParser().version).toMatch(/\+pages5\+rows2$/u);
		expect(new PptxParser().version).not.toBe("1");
	});

	it("keeps single-page HWP/HWPX table pages intact while unplacing overflowing multi-page tables and drifted trailing pages", async () => {
		const header = "| 연도 | 항목 | 한도 |\n| --- | --- | --- |";
		const compactRows = Array.from({ length: 4 }, (_, i) => `| 2026 | 품목${i + 1} | 100 |`).join("\n");
		const compactDoc = `# 안내\n\n${header}\n${compactRows}`;
		const compactParser = new KordocParser({
			parse: async () => ({
				success: true,
				fileType: "hwp",
				markdown: compactDoc,
				pages: [{ pageNumber: 1, markdown: compactDoc }],
				metadata: { pageCount: 1, pageMode: "layout" },
			}),
		});
		const compactParsed = await compactParser.parse({ virtualPath: "/docs/compact.hwp", bytes: new Uint8Array() });
		expect(locateChunk(compactParsed.markdown, "| 2026 | 품목4 | 100 |", compactParsed.pages)).toMatchObject({
			pageStart: 1,
			pageEnd: 1,
		});

		const longRows = Array.from({ length: 40 }, (_, i) => `| 2026 | 광역품목${i + 1} | ${i + 10} |`).join("\n");
		const page1 = "# 제1장 개요\n\n본문 안내";
		const page10 = `## 제10장 총괄표\n\n${header}\n${longRows}`;
		const page11Drifted = "부칙: 공고일 기준 적용";
		const driftDoc = [page1, page10, page11Drifted].join("\n\n");
		const driftParser = new KordocParser({
			parse: async () => ({
				success: true,
				fileType: "hwpx",
				markdown: driftDoc,
				pages: [
					{ pageNumber: 1, markdown: page1 },
					{ pageNumber: 10, markdown: page10 },
					{ pageNumber: 11, markdown: page11Drifted },
				],
				metadata: { pageCount: 11, pageMode: "layout" },
			}),
		});
		const driftParsed = await driftParser.parse({ virtualPath: "/docs/drift.hwpx", bytes: new Uint8Array() });
		expect(locateChunk(driftParsed.markdown, "본문 안내", driftParsed.pages)).toMatchObject({
			pageStart: 1,
			pageEnd: 1,
		});
		expect(locateChunk(driftParsed.markdown, "## 제10장 총괄표", driftParsed.pages)).toMatchObject({
			pageStart: 10,
			pageEnd: 10,
		});
		const lateRowLoc = locateChunk(driftParsed.markdown, "| 2026 | 광역품목40 | 49 |", driftParsed.pages);
		expect(lateRowLoc).toMatchObject({ section: "제10장 총괄표" });
		expect(lateRowLoc?.pageStart).toBeUndefined();
		const driftedTailLoc = locateChunk(driftParsed.markdown, page11Drifted, driftParsed.pages);
		expect(driftedTailLoc?.pageStart).toBeUndefined();

		// PDF layout pages come from real PDF page streams and keep large per-page tables intact.
		const pdfParser = new KordocParser({
			parse: async () => ({
				success: true,
				fileType: "pdf",
				markdown: page10,
				pages: [{ pageNumber: 10, markdown: page10 }],
				metadata: { pageCount: 10, pageMode: "layout" },
			}),
		});
		const pdfParsed = await pdfParser.parse({ virtualPath: "/docs/real.pdf", bytes: new Uint8Array() });
		expect(locateChunk(pdfParsed.markdown, "| 2026 | 광역품목40 | 49 |", pdfParsed.pages)).toMatchObject({
			pageStart: 10,
			pageEnd: 10,
		});
	});

	it("handles escaped pipes in GFM table headers/rows across PDF continuation alignment and HWP overflow guards", async () => {
		const escapedDoc = [
			"## Table",
			"",
			"| Item \\| Alias | Limit |",
			"| --- | --- |",
			"| Row 1 | 100 |",
			"| A \\| B | 200 |",
			"| Row 3 | 300 |",
		].join("\n");
		const escapedPdf = alignPages(
			escapedDoc,
			[
				{ page: 1, markdown: "## Table\n\n| Item \\| Alias | Limit |\n| --- | --- |\n| Row 1 | 100 |" },
				{ page: 2, markdown: "| A \\| B | 200 |\n| --- | --- |\n| Row 3 | 300 |" },
			],
			"layout",
			2,
		);
		expect(escapedPdf?.spans).toEqual([
			{ page: 1, lineStart: 1, lineEnd: 5 },
			{ page: 2, lineStart: 6, lineEnd: 7 },
		]);

		const escapedRows = Array.from({ length: 30 }, (_, i) => `| Row ${i + 1} | ${i + 10} |`).join("\n");
		const escapedHwpPage = `## 표\n\n| Item \\| Alias | Limit |\n| --- | --- |\n${escapedRows}`;
		const escapedHwpParser = new KordocParser({
			parse: async () => ({
				success: true,
				fileType: "hwp",
				markdown: escapedHwpPage,
				pages: [{ pageNumber: 1, markdown: escapedHwpPage }],
				metadata: { pageCount: 1, pageMode: "layout" },
			}),
		});
		const escapedHwpParsed = await escapedHwpParser.parse({
			virtualPath: "/docs/escaped.hwp",
			bytes: new Uint8Array(),
		});
		expect(
			locateChunk(escapedHwpParsed.markdown, "| Row 30 | 39 |", escapedHwpParsed.pages)?.pageStart,
		).toBeUndefined();
	});

	it("aligns continued GFM tables immediately preceded by a pipe-containing heading without a blank line", () => {
		const singleRowDoc = [
			"# Pricing | retail",
			"| Item | Price |",
			"| --- | --- |",
			"| Bolt | 10 |",
			"| Nut | 20 |",
		].join("\n");
		const singleRowPages = alignPages(
			singleRowDoc,
			[
				{ page: 1, markdown: "# Pricing | retail\n| Item | Price |\n| --- | --- |\n| Bolt | 10 |" },
				{ page: 2, markdown: "| Nut | 20 |\n| --- | --- |" },
			],
			"layout",
			2,
		);
		expect(singleRowPages?.spans).toEqual([
			{ page: 1, lineStart: 1, lineEnd: 4 },
			{ page: 2, lineStart: 5, lineEnd: 5 },
		]);

		const multiRowDoc = [
			"# Pricing | retail",
			"| Item | Price |",
			"| --- | --- |",
			"| Bolt | 10 |",
			"| Nut | 20 |",
			"| Washer | 5 |",
		].join("\n");
		const multiRowPages = alignPages(
			multiRowDoc,
			[
				{ page: 1, markdown: "# Pricing | retail\n| Item | Price |\n| --- | --- |\n| Bolt | 10 |" },
				{ page: 2, markdown: "| Nut | 20 |\n| --- | --- |\n| Washer | 5 |" },
			],
			"layout",
			2,
		);
		expect(multiRowPages?.spans).toEqual([
			{ page: 1, lineStart: 1, lineEnd: 4 },
			{ page: 2, lineStart: 5, lineEnd: 6 },
		]);
	});

	it("requires unique matches across page gaps so truncated HWP pages never stamp the next page onto stripped tail lines", async () => {
		const gapRows = Array.from({ length: 30 }, (_, i) => `| 품목${i + 1} | ${i + 1} |`).join("\n");
		const gapPage1 = `## 표\n\n| 항목 | 값 |\n| --- | --- |\n${gapRows}\n\n계속`;
		const gapPage5 = "계속";
		const gapDoc = `${gapPage1}\n\n${gapPage5}`;
		const gapParser = new KordocParser({
			parse: async () => ({
				success: true,
				fileType: "hwp",
				markdown: gapDoc,
				pages: [
					{ pageNumber: 1, markdown: gapPage1 },
					{ pageNumber: 5, markdown: gapPage5 },
				],
				metadata: { pageCount: 5, pageMode: "layout" },
			}),
		});
		const gapParsed = await gapParser.parse({ virtualPath: "/docs/gap.hwp", bytes: new Uint8Array() });
		expect(gapParsed.pages?.spans).toEqual([{ page: 1, lineStart: 1, lineEnd: 1 }]);
	});
});

describe("PptxParser page index", () => {
	it("numbers slides in presentation order, not file-name order, and keeps a slide's note on its slide", async () => {
		const bytes = await createDeckPptxFixture({
			slides: { 1: "Intro marker", 2: "Moved last marker", 3: "Middle marker" },
			order: [1, 3, 2],
			notes: { 3: "Note for middle" },
		});
		const parsed = await new PptxParser().parse({ virtualPath: "/docs/deck.pptx", bytes });
		expect(parsed.markdown).toBe("Intro marker\n\nMiddle marker\n\nNote for middle\n\nMoved last marker");
		expect(parsed.pages).toEqual({
			mode: "layout",
			pageCount: 3,
			spans: [
				{ page: 1, lineStart: 1, lineEnd: 1 },
				{ page: 2, lineStart: 3, lineEnd: 5 },
				{ page: 3, lineStart: 7, lineEnd: 7 },
			],
		});
	});

	it("keeps a blank slide's number so the next slide is not renumbered", async () => {
		const bytes = await createDeckPptxFixture({
			slides: { 1: "First", 2: "   ", 3: "Third" },
			order: [1, 2, 3],
		});
		const parsed = await new PptxParser().parse({ virtualPath: "/docs/deck.pptx", bytes });
		expect(parsed.pages?.spans.map((span) => span.page)).toEqual([1, 3]);
		expect(parsed.pages?.pageCount).toBe(3);
	});

	it("reports no pages when the deck has no presentation order, and keeps its text", async () => {
		const parsed = await new PptxParser().parse({
			virtualPath: "/docs/deck.pptx",
			bytes: await createPptxFixture("Orderless marker"),
		});
		expect(parsed.markdown).toBe("Orderless marker");
		expect(parsed.pages).toBeUndefined();
	});
});

it("aligns a continued row only under the nearest adjacent table header", () => {
	const first = "| A |\n| --- |";
	const second = "| B |\n| --- |";
	const prefix = [first, "| x |", second, "| y |"].join("\n");
	const spans = (header: string) =>
		alignPages(
			`${prefix}\n| z |`,
			[
				{ page: 1, markdown: prefix },
				{ page: 2, markdown: `${header}\n| z |` },
			],
			"layout",
			2,
		)?.spans;
	expect(spans(second)).toContainEqual({ page: 2, lineStart: 7, lineEnd: 7 });
	expect(spans(first)).toEqual([{ page: 1, lineStart: 1, lineEnd: 6 }]);
});

async function itemsHwpx(
	height: number,
	{
		split = "CELL",
		relativeTo = "ABSOLUTE",
		withMargins = false,
		withLayout = true,
		dataRows = 8,
		paragraphs = 1,
		fontHeight = 1000,
	} = {},
) {
	const rows = [["ID", "Item"], ...Array.from({ length: dataRows }, (_, i) => [String(i), `item${i}`])];
	const lineLayout = (position: number) =>
		withLayout ? `<hp:linesegarray><hp:lineseg vertpos="${position}" horzpos="0"/></hp:linesegarray>` : "";
	const paragraph = (value: string) => `<hp:p><hp:run charPrIDRef="0"><hp:t>${value}</hp:t></hp:run></hp:p>`;
	const table = rows
		.map(
			(row, r) =>
				`<hp:tr>${row
					.map(
						(cell, c) =>
							`<hp:tc header="${r === 0 ? 1 : 0}"><hp:subList>${paragraph(cell)}${r > 0 && c === 1 ? paragraph("detail").repeat(paragraphs - 1) : ""}</hp:subList>
		<hp:cellAddr colAddr="${c}" rowAddr="${r}"/><hp:cellSpan colSpan="1" rowSpan="1"/>
		<hp:cellSz width="22000" height="${height}"/></hp:tc>`,
					)
					.join("")}</hp:tr>`,
		)
		.join("");
	const zip = new JSZip();
	zip.file(
		"Contents/header.xml",
		`<hh:head xmlns:hh="http://www.hancom.co.kr/hwpml/2011/head"><hh:refList>
	<hh:charProperties><hh:charPr id="0" height="${fontHeight}"/></hh:charProperties>
	<hh:paraProperties><hh:paraPr id="1"><hh:heading type="OUTLINE" idRef="0" level="0"/></hh:paraPr></hh:paraProperties>
	</hh:refList></hh:head>`,
	);
	zip.file(
		"Contents/section0.xml",
		`<hp:sec xmlns:hp="http://www.hancom.co.kr/hwpml/2011/paragraph">
		<hp:p paraPrIDRef="1"><hp:run><hp:secPr><hp:pagePr width="59528" height="84188">
			${withMargins ? '<hp:margin top="8504" bottom="4252" left="5670" right="4252" header="2835" footer="2835"/>' : ""}
		</hp:pagePr></hp:secPr><hp:t>Items</hp:t></hp:run>
		${lineLayout(0)}</hp:p>
		<hp:p><hp:run><hp:tbl rowCnt="${rows.length}" colCnt="2" pageBreak="${split}">
		<hp:sz width="44000" widthRelTo="ABSOLUTE" heightRelTo="${relativeTo}" height="${height * rows.length}"/>${table}</hp:tbl></hp:run>
		${lineLayout(1600)}</hp:p></hp:sec>`,
	);
	return zip.generateAsync({ type: "nodebuffer" });
}

describe("Hancom table page uncertainty", () => {
	it.each([
		{ dataRows: 8, paragraphs: 3, fontHeight: 1000, warned: true },
		{ dataRows: 4, paragraphs: 3, fontHeight: 1000, warned: false },
		{ dataRows: 20, paragraphs: 1, fontHeight: 1000, warned: true },
		{ dataRows: 18, paragraphs: 1, fontHeight: 1000, warned: false },
		{ dataRows: 26, paragraphs: 1, fontHeight: 700, warned: true },
	])(
		"checks unsized HWPX cells with $dataRows rows, $paragraphs paragraphs and font height $fontHeight",
		async ({ dataRows, paragraphs, fontHeight, warned }) => {
			const bytes = await itemsHwpx(1500, { withMargins: true, dataRows, paragraphs, fontHeight });
			const parsed = await new KordocParser().parse({ bytes, virtualPath: "items.hwpx" });
			const row = parsed.markdown
				.split("\n")
				.find((line) => line.startsWith(`| ${dataRows - 1} | item${dataRows - 1}`))!;
			const loc = locateChunk(parsed.markdown, row, parsed.pages);
			expect(loc).toMatchObject({ lineStart: dataRows + 4, lineEnd: dataRows + 4, section: "Items" });
			expect(loc?.pageStart).toBe(warned ? undefined : 1);
			expect(loc?.pageEnd).toBe(warned ? undefined : 1);
			expect((parsed.diagnostics ?? []).some((d) => d.reason === "PAGE_BOUNDARY_APPROXIMATE")).toBe(warned);
			expect(locateChunk(parsed.markdown, "# Items", parsed.pages)?.pageStart).toBe(1);
		},
	);

	it.each([24, 25])("keeps the row guard independent of warnings for %i compact data rows", async (dataRows) => {
		const bytes = await itemsHwpx(1500, { withMargins: true, dataRows, fontHeight: 600 });
		const parsed = await new KordocParser().parse({ bytes, virtualPath: "items.hwpx" });
		expect(parsed.diagnostics?.some((d) => d.reason === "PAGE_BOUNDARY_APPROXIMATE")).not.toBe(true);
		const last = dataRows - 1;
		const loc = locateChunk(parsed.markdown, `| ${last} | item${last} |`, parsed.pages);
		expect(loc).toMatchObject({ lineStart: dataRows + 4, lineEnd: dataRows + 4, section: "Items" });
		expect(loc?.pageStart).toBe(dataRows === 24 ? 1 : undefined);
		expect(loc?.pageEnd).toBe(dataRows === 24 ? 1 : undefined);
	});

	it("retains section alignment without citing estimated pages when HWPX line layout is missing", async () => {
		const bytes = await itemsHwpx(1500, { withMargins: true, withLayout: false });
		const parsed = await new KordocParser().parse({ bytes, virtualPath: "items.hwpx" });
		expect(parsed.pages?.mode).toBe("section");
		expect(locateChunk(parsed.markdown, "| 7 | item7 |", parsed.pages)).toEqual({
			lineStart: 12,
			lineEnd: 12,
			section: "Items",
		});
	});

	it("keeps the second page reconstructed by kordoc for eight tall rows", async () => {
		const bytes = await itemsHwpx(12000, { withMargins: true });
		const parsed = await new KordocParser().parse({ bytes, virtualPath: "items.hwpx" });
		expect(locateChunk(parsed.markdown, "| 7 | item7 |", parsed.pages)).toMatchObject({
			lineStart: 12,
			lineEnd: 12,
			section: "Items",
			pageStart: 2,
			pageEnd: 2,
		});
		expect(parsed.pages?.pageCount).toBe(2);
		expect(parsed.diagnostics?.some((d) => d.reason === "PAGE_BOUNDARY_APPROXIMATE")).not.toBe(true);
	});

	it.each([
		[25, 1],
		[26, undefined],
	] as const)("applies the existing guard to %i rows including the header", async (rows, expected) => {
		const data = Array.from({ length: rows - 1 }, (_, i) => `| ${i} | item${i} |`);
		const markdown = ["# Items", "", "| ID | Item |", "| --- | --- |", ...data].join("\n");
		const parser = new KordocParser({
			parse: async () => ({
				success: true,
				fileType: "hwpx",
				markdown,
				pages: [{ pageNumber: 1, markdown }],
				metadata: { pageCount: 1, pageMode: "layout" },
			}),
		});
		const parsed = await parser.parse({ bytes: new Uint8Array(), virtualPath: "items.hwpx" });
		const loc = locateChunk(markdown, data[rows - 2], parsed.pages);
		expect(loc).toMatchObject({ lineStart: rows + 3, lineEnd: rows + 3, section: "Items" });
		expect(loc?.pageStart).toBe(expected);
		expect(loc?.pageEnd).toBe(expected);
	});

	it.each([
		[12000, undefined],
		[2000, 1],
	] as const)("locates item7 with cell height %i", async (height, page) => {
		const parsed = await new KordocParser().parse({ bytes: await itemsHwpx(height), virtualPath: "items.hwpx" });
		if (page === undefined)
			expect((parsed.diagnostics ?? []).map((d) => d.reason)).toContain("PAGE_BOUNDARY_APPROXIMATE");
		const loc = locateChunk(parsed.markdown, "| 7 | item7 |", parsed.pages);
		expect(loc).toMatchObject({ lineStart: 12, lineEnd: 12, section: "Items" });
		expect(loc?.pageStart).toBe(page);
		expect(loc?.pageEnd).toBe(page);
		expect(locateChunk(parsed.markdown, "# Items", parsed.pages)?.pageStart).toBe(1);
	});

	it.each([
		["NONE", "ABSOLUTE"],
		["TABLE", "PAGE"],
	])("ignores %s tables with %s sizing as overflow evidence", async (split, relativeTo) => {
		const parsed = await new KordocParser().parse({
			bytes: await itemsHwpx(12000, { split, relativeTo }),
			virtualPath: "items.hwpx",
		});
		expect(locateChunk(parsed.markdown, "| 7 | item7 |", parsed.pages)?.pageStart).toBe(1);
	});

	it.each(["hwp", "hwpx"])("uses the earliest scoped %s warning and keeps earlier evidence", async (fileType) => {
		const pages = ["Intro", "# Items\n\n| ID | Item |\n| --- | --- |\n| 7 | item7 |", "Appendix"].map(
			(markdown, i) => ({ markdown, pageNumber: i + 1 }),
		);
		const markdown = pages.map((p) => p.markdown).join("\n\n");
		const parser = new KordocParser({
			parse: async () => ({
				success: true,
				fileType,
				pages,
				markdown,
				metadata: { pageCount: 3, pageMode: "layout" },
				warnings: [undefined, 0, 3, 2].map((page) => ({
					code: "PAGE_BOUNDARY_APPROXIMATE",
					page,
					message: "approximate",
				})),
			}),
		});
		const parsed = await parser.parse({ bytes: new Uint8Array(), virtualPath: `items.${fileType}` });
		expect(parsed.diagnostics?.[0]?.reason).toBe("PAGE_BOUNDARY_APPROXIMATE");
		expect(locateChunk(markdown, "Intro", parsed.pages)?.pageStart).toBe(1);
		expect(locateChunk(markdown, "# Items", parsed.pages)?.pageStart).toBe(2);
		expect(locateChunk(markdown, "| 7 | item7 |", parsed.pages)?.pageStart).toBeUndefined();
		expect(locateChunk(markdown, "Appendix", parsed.pages)).toMatchObject({ lineStart: 9 });
		expect(locateChunk(markdown, "Appendix", parsed.pages)?.pageEnd).toBeUndefined();
	});
});
