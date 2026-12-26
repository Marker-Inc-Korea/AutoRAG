import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import type { IRTable, RowPageRange } from "kordoc";
import { expect, it } from "vitest";
import { KordocParser, type KordocParseSuccess } from "../../src/parser/kordoc.ts";
import { locateChunk } from "../../src/retrieval/chunk-location.ts";

it("cites both pages of a PDF row joined into one Markdown line (#2495)", async () => {
	const bytes = gunzipSync(readFileSync(new URL("../fixtures/split-row.pdf.gz", import.meta.url)));
	const { markdown, pages } = await new KordocParser().parse({ bytes, virtualPath: "split-row.pdf" });
	const row = markdown.split("\n")[2]!;
	expect(locateChunk(markdown, row, pages)).toEqual({ lineStart: 3, lineEnd: 3, pageStart: 1, pageEnd: 2 });
});

const tableMarkdown = "| ID | Text |\n| --- | --- |\n| A | first second |";
const splitTable = (range: RowPageRange = { start: 1, end: 2, source: "measured" }): IRTable => ({
	rows: 2,
	cols: 2,
	hasHeader: true,
	cells: [
		["ID", "Text"],
		["A", "first\nsecond"],
	].map((row) => row.map((text) => ({ text, colSpan: 1, rowSpan: 1 }))),
	rowPages: [{ start: 1, end: 1, source: "measured" }, range],
});

async function parseTable(overrides: Partial<KordocParseSuccess> = {}) {
	const parser = new KordocParser({
		parse: async () => ({
			success: true,
			fileType: "pdf",
			markdown: tableMarkdown,
			metadata: { pageCount: 2, pageMode: "layout" },
			pages: [
				{ pageNumber: 1, markdown: "| ID | Text |\n| --- | --- |\n| A | first |" },
				{ pageNumber: 2, markdown: "| ID | Text |\n| --- | --- |\n| A | second |" },
			],
			tables: [splitTable()],
			...overrides,
		}),
	});
	return parser.parse({ bytes: new Uint8Array(), virtualPath: "table.pdf" });
}

it("keeps the section and adjacent page placements when recovering a split row", async () => {
	const markdown = `# Rules\n\n${tableMarkdown}\n\nNotes`;
	const { pages } = await parseTable({
		markdown,
		metadata: { pageCount: 4, pageMode: "layout" },
		tables: [
			{
				...splitTable(),
				rowPages: [
					{ start: 2, end: 2, source: "measured" },
					{ start: 2, end: 3, source: "measured" },
				],
			},
		],
		pages: [
			{ pageNumber: 1, markdown: "# Rules" },
			{ pageNumber: 2, markdown: "first" },
			{ pageNumber: 3, markdown: "second" },
			{ pageNumber: 4, markdown: "Notes" },
		],
	});
	expect(locateChunk(markdown, "| A | first second |", pages)).toEqual({
		section: "Rules",
		lineStart: 5,
		lineEnd: 5,
		pageStart: 2,
		pageEnd: 3,
	});
	expect(locateChunk(markdown, "Notes", pages)?.pageStart).toBe(4);
	expect(locateChunk(markdown, "# Rules", pages)?.pageStart).toBe(1);
});

it("anchors the PDF outline to the recovered first line of each page", async () => {
	const { pages, outline } = await parseTable({
		outline: [
			{ level: 1, text: "Table", pageNumber: 1 },
			{ level: 2, text: "Continuation", pageNumber: 2 },
		],
	});
	expect(locateChunk(tableMarkdown, "| A | first second |", pages)).toEqual({
		lineStart: 3,
		lineEnd: 3,
		pageStart: 1,
		pageEnd: 2,
	});
	expect(outline?.map(({ pageNumber, lineStart }) => [pageNumber, lineStart])).toEqual([
		[1, 1],
		[2, 3],
	]);
});

it("keeps an existing placement even when the measured range disagrees", async () => {
	const { pages } = await parseTable({ pages: [{ pageNumber: 1, markdown: tableMarkdown }] });
	expect(pages?.spans).toEqual([{ page: 1, lineStart: 1, lineEnd: 3 }]);
});

it("leaves the joined row unplaced when normal alignment already placed the header", async () => {
	const { pages } = await parseTable({
		pages: [
			{ pageNumber: 1, markdown: "| ID | Text |\n| --- | --- |" },
			{ pageNumber: 2, markdown: "| A | second |" },
		],
	});
	expect(pages?.spans).toEqual([{ page: 1, lineStart: 1, lineEnd: 2 }]);
	expect(locateChunk(tableMarkdown, "| A | first second |", pages)).toEqual({ lineStart: 3, lineEnd: 3 });
});

it("does not infer pages from uncertain, malformed or ambiguous matches", async () => {
	for (const overrides of [
		{ fileType: "hwpx" },
		{ metadata: { pageCount: 2, pageMode: "section" } },
		{ markdown: `${tableMarkdown}\n\n${tableMarkdown}` },
		{ tables: [splitTable(), splitTable()] },
		{ markdown: tableMarkdown.replace("second", "different") },
		{ tables: [splitTable({ start: 1, end: 2, source: "layout" })] },
		{ tables: [splitTable({ start: 1, end: 2, source: "inferred" })] },
		{ tables: [splitTable({ start: 1, end: 3, source: "measured" })] },
		{ tables: [splitTable({ start: 2, end: 1, source: "measured" })] },
	]) {
		expect((await parseTable(overrides)).pages).toBeUndefined();
	}
});

it("shares the joined line across three pages without extending the next row", async () => {
	const table = splitTable({ start: 1, end: 3, source: "measured" });
	table.cells.push(["B", "next"].map((text) => ({ text, colSpan: 1, rowSpan: 1 })));
	table.rows++;
	table.rowPages?.push({ start: 3, end: 3, source: "measured" });
	const markdown = `${tableMarkdown}\n| B | next |`;
	const options = {
		markdown,
		tables: [table],
		metadata: { pageMode: "layout", pageCount: 3 },
		pages: [1, 2, 3].map((pageNumber) => ({ pageNumber, markdown: "fragment" })),
	};
	const { pages } = await parseTable(options);
	expect(locateChunk(markdown, "| A | first second |", pages)).toEqual({
		lineStart: 3,
		lineEnd: 3,
		pageStart: 1,
		pageEnd: 3,
	});
	expect(locateChunk(markdown, "| B | next |", pages)).toEqual({ lineStart: 4, lineEnd: 4, pageStart: 3, pageEnd: 3 });
	expect(
		(await parseTable({ ...options, pages: options.pages.filter((p) => p.pageNumber !== 2) })).pages,
	).toBeUndefined();
});
