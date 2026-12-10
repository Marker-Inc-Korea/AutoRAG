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

function table(rows: readonly (readonly string[])[]): string {
	const body = rows
		.map((row) => `<a:tr>${row.map((cell) => `<a:tc><a:txBody>${cell}</a:txBody></a:tc>`).join("")}</a:tr>`)
		.join("");
	return `<p:graphicFrame><a:graphic><a:graphicData><a:tbl><a:tblPr><a:tableStyleId>${TABLE_STYLE_ID}</a:tableStyleId></a:tblPr>${body}</a:tbl></a:graphicData></a:graphic></p:graphicFrame>`;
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

	it("keeps shapes in document order across text boxes and tables", async () => {
		const blocks = await slideBlocks(
			shape(paragraph(["before"])) + table([[paragraph(["cell"])]]) + shape(paragraph(["after"])),
		);
		expect(blocks).toEqual(["before", "cell", "after"]);
	});

	it("reads shapes inside nested groups in place", async () => {
		const blocks = await slideBlocks(
			shape(paragraph(["first"])) +
				group(shape(paragraph(["grouped"])) + group(shape(paragraph(["nested"])))) +
				shape(paragraph(["last"])),
		);
		expect(blocks).toEqual(["first", "grouped", "nested", "last"]);
	});

	it("keeps each table cell as one block and takes text only from a:t", async () => {
		const blocks = await slideBlocks(
			table([
				[paragraph(["a1"]), paragraph(["b1"]) + paragraph(["b1 more"])],
				[paragraph(["a2"]), paragraph(["b2"])],
			]),
		);
		expect(blocks).toEqual(["a1", "b1\nb1 more", "a2", "b2"]);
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
		await expect(deck(table([[paragraphs(20_001)]]))).rejects.toBeInstanceOf(ParseError);
		expect((await deck(shape(paragraph(runs(20_000))))).markdown.split("\n\n")).toHaveLength(1);
	});

	it("re-parses mirrors written by the text-node reader", () => {
		expect(new PptxParser().version).toBe("3");
	});
});
