import { describe, expect, it } from "vitest";
import { ParseError } from "../../src/parser/errors.ts";
import { PptxParser } from "../../src/parser/office.ts";
import { createDeckPptxFixture } from "../fixtures/document-formats.ts";

const TABLE_STYLE_ID = "{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}";

function paragraph(runs: readonly string[], level?: number | string, properties = ""): string {
	const paragraphProperties = level === undefined ? "" : `<a:pPr lvl="${level}">${properties}</a:pPr>`;
	return `<a:p>${paragraphProperties}${runs.map((run) => (run === "\n" ? "<a:br/>" : `<a:r><a:rPr b="1"/><a:t>${run}</a:t></a:r>`)).join("")}</a:p>`;
}

function shape(paragraphs: string, placeholder?: string): string {
	const properties =
		placeholder === undefined ? "" : `<p:nvSpPr><p:nvPr><p:ph type="${placeholder}"/></p:nvPr></p:nvSpPr>`;
	return `<p:sp>${properties}<p:txBody>${paragraphs}</p:txBody></p:sp>`;
}

function group(shapes: string): string {
	return `<p:grpSp><p:grpSpPr/>${shapes}</p:grpSp>`;
}

function cell(paragraphs: string, attributes = ""): string {
	return `<a:tc${attributes}><a:txBody>${paragraphs}</a:txBody></a:tc>`;
}

function table(rows: readonly (readonly string[])[], columns = rows[0]?.length ?? 0): string {
	const grid = `<a:tblGrid>${"<a:gridCol/>".repeat(columns)}</a:tblGrid>`;
	const body = rows.map((row) => `<a:tr>${row.join("")}</a:tr>`).join("");
	return `<p:graphicFrame><a:graphic><a:graphicData><a:tbl><a:tblPr><a:tableStyleId>${TABLE_STYLE_ID}</a:tableStyleId></a:tblPr>${grid}${body}</a:tbl></a:graphicData></a:graphic></p:graphicFrame>`;
}

function columnCounts(block: string): number[] {
	return block.split("\n").map((line) => line.split(/(?<=(?:^|[^\\])(?:\\\\)*)\|/).length - 2);
}

async function parseDeck(options: Parameters<typeof createDeckPptxFixture>[0]) {
	return new PptxParser().parse({ virtualPath: "/docs/deck.pptx", bytes: await createDeckPptxFixture(options) });
}

async function slideBlocks(shapes: string): Promise<string[]> {
	return (await parseDeck({ slides: { 1: { shapes } }, order: [1] })).markdown.split("\n\n");
}

describe("PptxParser slide structure", () => {
	it("joins the runs of one paragraph into one block", async () => {
		expect(await slideBlocks(shape(paragraph(["alpha ", "beta", " gamma"]) + paragraph(["delta"])))).toEqual([
			"alpha beta gamma",
			"delta",
		]);
	});

	it("keeps a table at its place between the shapes around it", async () => {
		const blocks = await slideBlocks(
			shape(paragraph(["before"])) + table([[cell(paragraph(["cell"]))]]) + shape(paragraph(["after"])),
		);
		expect(blocks).toEqual(["before", "| cell |\n| --- |", "after"]);
	});

	it("reads shapes inside nested groups in place", async () => {
		const blocks = await slideBlocks(
			shape(paragraph(["first"])) +
				group(shape(paragraph(["grouped"])) + group(shape(paragraph(["nested"])))) +
				shape(paragraph(["last"])),
		);
		expect(blocks).toEqual(["first", "grouped", "nested", "last"]);
	});

	it("renders a table as one header row, one separator and one line per body row", async () => {
		const [block, ...rest] = await slideBlocks(
			table([
				[cell(paragraph(["h1"])), cell(paragraph(["h2"])), cell(paragraph(["h3"]))],
				[cell(paragraph(["a1"])), cell(paragraph(["a2"])), cell(paragraph(["a3"]))],
				[cell(paragraph(["b1"])), cell(paragraph(["b2"])), cell(paragraph(["b3"]))],
			]),
		);
		expect(rest).toEqual([]);
		expect(block?.split("\n")).toEqual([
			"| h1 | h2 | h3 |",
			"| --- | --- | --- |",
			"| a1 | a2 | a3 |",
			"| b1 | b2 | b3 |",
		]);
	});

	it("gives every row the same number of columns when cells are merged or missing", async () => {
		const [block] = await slideBlocks(
			table([
				[
					cell(paragraph(["wide"]), ' gridSpan="2"'),
					cell(paragraph(["hidden"]), ' hMerge="1"'),
					cell(paragraph(["h3"])),
				],
				[cell(paragraph(["tall"]), ' rowSpan="2"'), cell(paragraph(["a2"])), cell(paragraph(["a3"]))],
				[cell(paragraph(["hidden"]), ' vMerge="true"'), cell(paragraph(["b2"]))],
			]),
		);
		expect(block?.split("\n")).toEqual([
			"| wide |  | h3 |",
			"| --- | --- | --- |",
			"| tall | a2 | a3 |",
			"|  | b2 |  |",
		]);
		expect(columnCounts(block ?? "")).toEqual([3, 3, 3, 3]);
	});

	it("places cells by their spans when the merged cells are left out of the XML", async () => {
		const [block] = await slideBlocks(
			table(
				[
					[cell(paragraph(["wide"]), ' gridSpan="2"'), cell(paragraph(["h3"]))],
					[cell(paragraph(["tall"]), ' rowSpan="2"'), cell(paragraph(["a2"])), cell(paragraph(["a3"]))],
					[cell(paragraph(["b2"])), cell(paragraph(["b3"]))],
				],
				3,
			),
		);
		expect(block?.split("\n")).toEqual([
			"| wide |  | h3 |",
			"| --- | --- | --- |",
			"| tall | a2 | a3 |",
			"|  | b2 | b3 |",
		]);
	});

	it("limits a span to the declared grid and the rows that exist", async () => {
		const [block] = await slideBlocks(
			table([
				[cell(paragraph(["h1"]), ' gridSpan="1000000000" rowSpan="1000000000"'), cell("", ' hMerge="1"')],
				[cell("", ' vMerge="1"'), cell("", ' hMerge="1" vMerge="1"')],
			]),
		);
		expect(columnCounts(block ?? "")).toEqual([2, 2, 2]);
	});

	it("keeps line breaks, pipes and backslashes inside a cell from adding rows or columns", async () => {
		const [block, ...rest] = await slideBlocks(
			table([
				[cell(paragraph(["a|b", "\n", "c"]) + paragraph(["d"])), cell(paragraph(["h2"]))],
				[cell(paragraph(["a\\|b"])), cell(paragraph(["x|y|z\\"]))],
			]),
		);
		expect(rest).toEqual([]);
		expect(columnCounts(block ?? "")).toEqual([2, 2, 2]);
	});

	it("counts the padded cells of a table against the text chunk budget", async () => {
		const wideRow = [cell(paragraph(["h1"])), ...Array.from({ length: 149 }, () => cell(""))];
		const sparse = (rows: number) => table([wideRow, ...Array.from({ length: rows - 1 }, () => [])]);
		await expect(parseDeck({ slides: { 1: { shapes: sparse(150) } }, order: [1] })).rejects.toBeInstanceOf(
			ParseError,
		);
		expect(columnCounts((await slideBlocks(sparse(100)))[0] ?? "")).toHaveLength(101);
	});

	it("drops a table that has no text", async () => {
		expect(await slideBlocks(shape(paragraph(["only"])) + table([[cell(""), cell("")]]))).toEqual(["only"]);
	});

	it("marks a title placeholder, list levels and line breaks", async () => {
		const blocks = await slideBlocks(
			shape(paragraph(["Deck", "\n", "title"]), "ctrTitle") +
				shape(
					paragraph(["body"], 0) +
						paragraph(["one"], 1) +
						paragraph(["two"], 2) +
						paragraph(["deep"], 400) +
						paragraph(["line", "\n", "break"]),
				),
		);
		expect(blocks).toEqual(["# Deck title", "body", "- one", "  - two", `${"  ".repeat(7)}- deep`, "line\nbreak"]);
	});

	it("keeps a paragraph plain when its level is not an integer or its bullet is switched off", async () => {
		const blocks = await slideBlocks(
			shape(
				paragraph(["infinite"], "Infinity") +
					paragraph(["fraction"], "2.9") +
					paragraph(["unbulleted"], 1, "<a:buNone/>"),
			),
		);
		expect(blocks).toEqual(["infinite", "fraction", "unbulleted"]);
	});

	it("reads only the shape tree and one branch of an alternate content block", async () => {
		const alternate = (branches: string) => `<mc:AlternateContent>${branches}</mc:AlternateContent>`;
		const parsed = await parseDeck({
			slides: {
				1: {
					shapes:
						alternate(
							`<mc:Choice>${shape(paragraph(["choice"]))}</mc:Choice><mc:Fallback>${shape(paragraph(["fallback"]))}</mc:Fallback>`,
						) + alternate(`<mc:Fallback>${shape(paragraph(["only fallback"]))}</mc:Fallback>`),
					outside: `<p:extLst><p:ext>${paragraph(["outside"])}</p:ext></p:extLst>`,
				},
			},
			order: [1],
		});
		expect(parsed.markdown.split("\n\n")).toEqual(["choice", "only fallback"]);
	});

	it("puts speaker notes under their own slide without the slide number placeholder", async () => {
		const parsed = await parseDeck({
			slides: { 1: { shapes: shape(paragraph(["slide one"])) }, 2: { shapes: shape(paragraph(["slide two"])) } },
			order: [1, 2],
			notes: { 1: { shapes: shape(paragraph(["note ", "one"]), "body") + shape(paragraph(["1"]), "sldNum") } },
		});
		expect(parsed.markdown.split("\n\n")).toEqual(["slide one", "note one", "slide two"]);
		expect(parsed.pages?.spans).toEqual([
			{ page: 1, lineStart: 1, lineEnd: 3 },
			{ page: 2, lineStart: 5, lineEnd: 5 },
		]);
	});

	it("counts every a:t against the text chunk budget, however the text is grouped", async () => {
		const runs = (count: number) => Array.from({ length: count }, (_, index) => `${index}`);
		const paragraphs = (count: number) =>
			runs(count)
				.map((run) => paragraph([run]))
				.join("");
		const deck = (shapes: string) => parseDeck({ slides: { 1: { shapes } }, order: [1] });
		await expect(deck(shape(paragraphs(20_001)))).rejects.toBeInstanceOf(ParseError);
		await expect(deck(shape(paragraph(runs(20_001))))).rejects.toBeInstanceOf(ParseError);
		await expect(deck(table([[cell(paragraphs(20_001))]]))).rejects.toBeInstanceOf(ParseError);
		expect((await deck(shape(paragraph(runs(20_000))))).markdown.split("\n\n")).toHaveLength(1);
	});

	it("parses a deck with more slide and notes parts than the default archive part cap", async () => {
		const numbered = (count: number) => Array.from({ length: count }, (_, index) => index + 1);
		const slides = (count: number) => Object.fromEntries(numbered(count).map((file) => [file, `slide ${file}`]));
		const withoutNotes = await parseDeck({ slides: slides(65), order: numbered(65) });
		expect(withoutNotes.pages?.spans.map((span) => span.page)).toEqual(numbered(65));
		const withNotes = await parseDeck({
			slides: slides(33),
			order: numbered(33),
			notes: Object.fromEntries(numbered(33).map((file) => [file, `note ${file}`])),
		});
		expect(withNotes.pages?.spans.map((span) => span.page)).toEqual(numbered(33));
		expect(withNotes.markdown.split("\n\n")).toHaveLength(66);
	});

	it("rejects a deck with more slide and notes parts than the structure part cap", async () => {
		const files = Array.from({ length: 2_201 }, (_, index) => index + 1);
		const slides = Object.fromEntries(files.map((file) => [file, "s"]));
		await expect(parseDeck({ slides, order: files })).rejects.toBeInstanceOf(ParseError);
	});

	it("parses slide XML between the default byte cap and the PPTX byte cap, and rejects more", async () => {
		const padded = (text: string, bytes: number) => ({
			shapes: shape(paragraph([text])),
			outside: `<p:extLst><p:ext>${"x".repeat(bytes)}</p:ext></p:extLst>`,
		});
		const parsed = await parseDeck({
			slides: { 1: padded("one", 3_000_000), 2: padded("two", 3_000_000) },
			order: [1, 2],
		});
		expect(parsed.markdown.split("\n\n")).toEqual(["one", "two"]);
		await expect(
			parseDeck({ slides: { 1: padded("one", 10_000_000), 2: padded("two", 10_000_001) }, order: [1, 2] }),
		).rejects.toBeInstanceOf(ParseError);
	});

	it("re-parses mirrors written by the text-node reader", () => {
		expect(new PptxParser().version).toBe("3");
	});
});
