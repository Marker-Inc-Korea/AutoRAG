import { describe, expect, it } from "vitest";
import { ParseError } from "../../src/parser/errors.ts";
import { PptxParser } from "../../src/parser/office.ts";
import { createDeckPptxFixture, createPptxFixture } from "../fixtures/document-formats.ts";

const TABLE_STYLE_ID = "{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}";

function paragraph(runs: readonly string[], level?: number | string, properties = ""): string {
	const paragraphProperties =
		level === undefined && properties === ""
			? ""
			: `<a:pPr${level === undefined ? "" : ` lvl="${level}"`}>${properties}</a:pPr>`;
	return `<a:p>${paragraphProperties}${runs.map((run) => (run === "\n" ? "<a:br/>" : `<a:r><a:rPr b="1"/><a:t>${run}</a:t></a:r>`)).join("")}</a:p>`;
}

function shape(paragraphs: string, placeholder?: string): string {
	const properties = placeholder === undefined ? "" : `<p:nvSpPr><p:nvPr><p:ph ${placeholder}/></p:nvPr></p:nvSpPr>`;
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

function chartFrame(id: string): string {
	return `<p:graphicFrame><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/chart"><c:chart r:id="${id}"/></a:graphicData></a:graphic></p:graphicFrame>`;
}

function points(values: readonly (string | undefined)[], format?: string): string {
	const formatCode = format === undefined ? "" : `<c:formatCode>${format}</c:formatCode>`;
	const list = values.map((value, index) =>
		value === undefined ? "" : `<c:pt idx="${index}"><c:v>${value}</c:v></c:pt>`,
	);
	return `${formatCode}<c:ptCount val="${values.length}"/>${list.join("")}`;
}

function cached(kind: "str" | "num", values: readonly (string | undefined)[], format?: string): string {
	return `<c:${kind}Ref><c:f>Sheet1!$A$1</c:f><c:${kind}Cache>${points(values, format)}</c:${kind}Cache></c:${kind}Ref>`;
}

function series(name: string, data: string): string {
	return `<c:ser><c:tx>${cached("str", [name])}</c:tx>${data}</c:ser>`;
}

function chartText(tag: string, text: string): string {
	return `<c:${tag}><c:title><c:tx><c:rich><a:p><a:r><a:t>${text}</a:t></a:r></a:p></c:rich></c:tx></c:title></c:${tag}>`;
}

function chartPart(plotArea: string, title = ""): string {
	const titleXml = title === "" ? "" : chartText("chart", title).slice("<c:chart>".length, -"</c:chart>".length);
	return `<?xml version="1.0" encoding="UTF-8"?><c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><c:chart>${titleXml}<c:plotArea>${plotArea}</c:plotArea></c:chart></c:chartSpace>`;
}

async function chartLines(plotArea: string): Promise<string[]> {
	const blocks = await parseDeck({
		slides: { 1: { shapes: chartFrame("rIdChart"), charts: { rIdChart: chartPart(plotArea) } } },
		order: [1],
	});
	return blocks.markdown.split("\n");
}

function diagramFrame(id: string): string {
	return `<p:graphicFrame><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/diagram"><dgm:relIds r:dm="${id}"/></a:graphicData></a:graphic></p:graphicFrame>`;
}

function diagramPart(
	nodes: readonly (readonly [id: string, text: string, type?: string])[],
	connections: readonly (readonly [source: string, target: string, order: number, type?: string])[],
): string {
	const pointList = nodes.map(
		([id, text, type]) =>
			`<dgm:pt modelId="${id}"${type === undefined ? "" : ` type="${type}"`}><dgm:t>${paragraph([text])}</dgm:t></dgm:pt>`,
	);
	const connectionList = connections.map(
		([source, target, order, type]) =>
			`<dgm:cxn srcId="${source}" destId="${target}" srcOrd="${order}"${type === undefined ? "" : ` type="${type}"`}/>`,
	);
	return `<?xml version="1.0" encoding="UTF-8"?><dgm:dataModel xmlns:dgm="http://schemas.openxmlformats.org/drawingml/2006/diagram" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><dgm:ptLst>${pointList.join("")}</dgm:ptLst><dgm:cxnLst>${connectionList.join("")}</dgm:cxnLst></dgm:dataModel>`;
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
			shape(paragraph(["Deck", "\n", "title"]), 'type="ctrTitle"') +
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
			notes: {
				1: { shapes: shape(paragraph(["note ", "one"]), 'type="body"') + shape(paragraph(["1"]), 'type="sldNum"') },
			},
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

	it("puts a chart's title, axis titles, series names, categories and values at the chart's place", async () => {
		const sales = `<c:cat>${cached("str", ["Q1", "Q2"])}</c:cat><c:val>${cached("num", ["412", "455"])}</c:val>`;
		const profit = `<c:cat>${cached("str", ["Q1", "Q2"])}</c:cat><c:val>${cached("num", ["31", "38"])}</c:val>`;
		const plotArea = `<c:barChart>${series("Sales", sales)}${series("Profit", profit)}</c:barChart>${chartText("catAx", "Quarter")}${chartText("valAx", "KRW")}`;
		const parsed = await parseDeck({
			slides: {
				1: {
					shapes: shape(paragraph(["before"])) + chartFrame("rIdChart") + shape(paragraph(["after"])),
					charts: { rIdChart: chartPart(plotArea, "Results") },
				},
			},
			order: [1],
		});
		expect(parsed.markdown.split("\n\n")).toEqual([
			"before",
			"**Results**",
			"KRW",
			"| Quarter | Sales | Profit |\n| --- | --- | --- |\n| Q1 | 412 | 31 |\n| Q2 | 455 | 38 |",
			"after",
		]);
		expect(parsed.diagnostics).toBeUndefined();
	});

	it("gives a slide that holds only a chart its page", async () => {
		const data = `<c:cat>${cached("str", ["a"])}</c:cat><c:val>${cached("num", ["1"])}</c:val>`;
		const parsed = await parseDeck({
			slides: {
				1: "text slide",
				2: {
					shapes: chartFrame("rIdChart"),
					charts: { rIdChart: chartPart(`<c:pieChart>${series("s", data)}</c:pieChart>`) },
				},
			},
			order: [1, 2],
		});
		expect(parsed.pages?.spans.map((span) => span.page)).toEqual([1, 2]);
	});

	it("shows chart numbers in their number format and leaves a missing point empty", async () => {
		const data = `<c:cat>${cached("num", ["45930", "45931", "45932"], "yyyy-mm-dd")}</c:cat><c:val>${cached("num", ["0.105", undefined, "2.2999999999999998"], "0.0%")}</c:val>`;
		const plain = `<c:val>${cached("num", ["2.2999999999999998", "7", "1e3"], "General")}</c:val>`;
		expect(await chartLines(`<c:lineChart>${series("rate", data)}${series("plain", plain)}</c:lineChart>`)).toEqual([
			"|  | rate | plain |",
			"| --- | --- | --- |",
			"| 2025-09-30 | 10.5% | 2.3 |",
			"| 2025-10-01 |  | 7 |",
			"| 2025-10-02 | 230.0% | 1000 |",
		]);
	});

	it("reads scatter and bubble series as x, y and size columns from literal data", async () => {
		const literal = (values: readonly string[]) => `<c:numLit>${points(values)}</c:numLit>`;
		const pairs = `<c:xVal>${literal(["1", "2"])}</c:xVal><c:yVal>${literal(["10", "20"])}</c:yVal>`;
		const sized = `${pairs}<c:bubbleSize>${literal(["5", "6"])}</c:bubbleSize>`;
		expect(
			await chartLines(
				`<c:scatterChart>${series("A", pairs)}</c:scatterChart><c:bubbleChart>${series("B", sized)}</c:bubbleChart>`,
			),
		).toEqual([
			"| x | A | x | B | size |",
			"| --- | --- | --- | --- | --- |",
			"| 1 | 10 | 1 | 10 | 5 |",
			"| 2 | 20 | 2 | 20 | 6 |",
		]);
	});

	it("joins the levels of a multi-level category from the outer level in", async () => {
		const level = (values: readonly (string | undefined)[]) => `<c:lvl>${points(values)}</c:lvl>`;
		const categories = `<c:cat><c:multiLvlStrRef><c:f>Sheet1!$A$1</c:f><c:multiLvlStrCache><c:ptCount val="4"/>${level(["SF", "LA", "NY", "Albany"])}${level(["CA", undefined, "NY", undefined])}</c:multiLvlStrCache></c:multiLvlStrRef></c:cat>`;
		const lines = await chartLines(
			`<c:barChart>${series("s", `${categories}<c:val>${cached("num", ["1", "2", "3", "4"])}</c:val>`)}</c:barChart>`,
		);
		expect(lines.slice(2)).toEqual(["| CA / SF | 1 |", "| CA / LA | 2 |", "| NY / NY | 3 |", "| NY / Albany | 4 |"]);
	});

	it("drops the inner levels of a multi-level category when an outer level changes", async () => {
		const level = (values: readonly (string | undefined)[]) => `<c:lvl>${points(values)}</c:lvl>`;
		const levels =
			level(["SF", "LA", "London"]) + level(["CA", undefined, undefined]) + level(["US", undefined, "UK"]);
		const categories = `<c:cat><c:multiLvlStrRef><c:multiLvlStrCache>${levels}</c:multiLvlStrCache></c:multiLvlStrRef></c:cat>`;
		const lines = await chartLines(
			`<c:barChart>${series("s", `${categories}<c:val>${cached("num", ["1", "2", "3"])}</c:val>`)}</c:barChart>`,
		);
		expect(lines.slice(2)).toEqual(["| US / CA / SF | 1 |", "| US / CA / LA | 2 |", "| UK / London | 3 |"]);
	});

	it("keeps the rest of the deck and reports a warning when a chart is missing, broken or over budget", async () => {
		const good = `<c:cat>${cached("str", ["a"])}</c:cat><c:val>${cached("num", ["1"])}</c:val>`;
		const literal = (list: string) =>
			chartPart(
				`<c:barChart>${series("s", `<c:val><c:numLit>${list}</c:numLit></c:val>`)}</c:barChart>`,
				"dropped title",
			);
		const point = (index: number) => `<c:pt idx="${index}"><c:v>0.1</c:v></c:pt>`;
		const parsed = await parseDeck({
			slides: {
				1: {
					shapes:
						shape(paragraph(["before"])) +
						chartFrame("rIdMissing") +
						chartFrame("rIdBroken") +
						chartFrame("rIdSparse") +
						chartFrame("rIdBeyondArray") +
						chartFrame("rIdRepeated") +
						chartFrame("rIdUnknown") +
						chartFrame("rIdGood") +
						shape(paragraph(["after"])),
					charts: {
						rIdMissing: null,
						rIdBroken: "not a chart part",
						rIdSparse: literal(point(30_000)),
						rIdBeyondArray: literal(point(4_294_967_295)),
						rIdRepeated: literal(point(0).repeat(25_000)),
						rIdGood: chartPart(`<c:barChart>${series("s", good)}</c:barChart>`),
					},
				},
				2: "next slide",
			},
			order: [1, 2],
		});
		expect(parsed.markdown.split("\n\n")).toEqual([
			"before",
			"|  | s |\n| --- | --- |\n| a | 1 |",
			"after",
			"next slide",
		]);
		expect(parsed.diagnostics?.map((diagnostic) => [diagnostic.code, diagnostic.severity])).toEqual(
			Array.from({ length: 6 }, () => ["parser-warning", "warning"]),
		);
	});

	it("reads chart parts under the same byte cap as the slides", async () => {
		const padded = (bytes: number) => ({
			shapes: chartFrame("rIdChart"),
			outside: `<p:extLst><p:ext>${"x".repeat(10_000_000)}</p:ext></p:extLst>`,
			charts: { rIdChart: "x".repeat(bytes) },
		});
		expect((await parseDeck({ slides: { 1: padded(1_000) }, order: [1] })).diagnostics).toHaveLength(1);
		await expect(parseDeck({ slides: { 1: padded(10_000_001) }, order: [1] })).rejects.toBeInstanceOf(ParseError);
	});

	it("gives slide body placeholders a bullet from level 0, and leaves notes and switched-off bullets plain", async () => {
		const body = paragraph(["top"]) + paragraph(["child"], 1) + paragraph(["off"], 0, "<a:buNone/>");
		const parsed = await parseDeck({
			slides: {
				1: {
					shapes:
						shape(body, 'idx="1"') +
						shape(paragraph(["typed"]), 'type="body" idx="2"') +
						shape(paragraph(["sub"]), 'type="subTitle"'),
				},
			},
			order: [1],
			notes: { 1: { shapes: shape(paragraph(["note"]), 'type="body" idx="1"') } },
		});
		expect(parsed.markdown.split("\n\n")).toEqual(["- top", "  - child", "off", "- typed", "sub", "note"]);
	});

	it("leaves a body placeholder plain when its layout placeholder switches the bullet off", async () => {
		const layoutPlaceholder = (attributes: string, firstLevel: string) =>
			`<p:sp><p:nvSpPr><p:nvPr><p:ph ${attributes}/></p:nvPr></p:nvSpPr><p:txBody><a:lstStyle><a:lvl1pPr>${firstLevel}</a:lvl1pPr></a:lstStyle></p:txBody></p:sp>`;
		const parsed = await parseDeck({
			slides: {
				1: {
					shapes:
						shape(paragraph(["caption"]), 'type="body" idx="11"') +
						shape(paragraph(["point"]), 'idx="1"') +
						shape(paragraph(["unindexed"]), 'type="body"'),
					layout:
						layoutPlaceholder('type="title"', "<a:buNone/>") +
						layoutPlaceholder('type="body" idx="11"', "<a:buNone/>") +
						layoutPlaceholder('type="body" idx="1"', ""),
				},
			},
			order: [1],
		});
		expect(parsed.markdown.split("\n\n")).toEqual(["caption", "- point", "- unindexed"]);
	});

	it("lists a paragraph with an explicit bullet or number at any level", async () => {
		const blocks = await slideBlocks(
			shape(
				paragraph(["dot"], undefined, '<a:buChar char="•"/>') +
					paragraph(["dot child"], 1, '<a:buChar char="•"/>') +
					paragraph(["step"], undefined, '<a:buAutoNum type="arabicPeriod"/>') +
					paragraph(["plain"]),
			) + table([[cell(paragraph(["in cell"], undefined, '<a:buChar char="•"/>')), cell(paragraph(["bare"]))]]),
		);
		expect(blocks).toEqual(["- dot", "  - dot child", "1. step", "plain", "| - in cell | bare |\n| --- | --- |"]);
	});

	it("renders a SmartArt data model as a nested list at the diagram's place", async () => {
		const model = diagramPart(
			[
				["doc", "", "doc"],
				["b", "second"],
				["a", "first"],
				["a1", "first child"],
				["helper", "assistant", "asst"],
				["t", "transition", "parTrans"],
				["p", "presentation", "pres"],
			],
			[
				["doc", "b", 1],
				["doc", "a", 0],
				["a", "a1", 0, "parOf"],
				["a", "helper", 1],
				["p", "a", 0, "presOf"],
				["doc", "t", 2],
			],
		);
		const parsed = await parseDeck({
			slides: {
				1: {
					shapes: shape(paragraph(["before"])) + diagramFrame("rIdData") + shape(paragraph(["after"])),
					diagrams: { rIdData: model },
				},
			},
			order: [1],
		});
		expect(parsed.markdown.split("\n\n")).toEqual([
			"before",
			"- first",
			"  - first child",
			"  - assistant",
			"- second",
			"after",
		]);
		expect(parsed.diagnostics).toBeUndefined();
	});

	it("lists every SmartArt node once when the connections form a cycle", async () => {
		const model = diagramPart(
			[
				["a", "one"],
				["b", "two"],
			],
			[
				["a", "b", 0],
				["b", "a", 0],
			],
		);
		const parsed = await parseDeck({
			slides: { 1: { shapes: diagramFrame("rIdData"), diagrams: { rIdData: model } } },
			order: [1],
		});
		expect(parsed.markdown.split("\n\n")).toEqual(["- one", "  - two"]);
	});

	it("keeps the rest of the deck and reports a warning when a SmartArt part is missing, broken or over budget", async () => {
		const many = diagramPart(
			Array.from({ length: 20_001 }, (_, index) => [`n${index}`, "x"] as const),
			[],
		);
		const parsed = await parseDeck({
			slides: {
				1: {
					shapes:
						shape(paragraph(["before"])) +
						diagramFrame("rIdMissing") +
						diagramFrame("rIdBroken") +
						diagramFrame("rIdMany") +
						shape(paragraph(["after"])),
					diagrams: { rIdMissing: null, rIdBroken: "not a data model", rIdMany: many },
				},
			},
			order: [1],
		});
		expect(parsed.markdown.split("\n\n")).toEqual(["before", "after"]);
		expect(parsed.diagnostics?.map((diagnostic) => diagnostic.code)).toEqual(
			Array.from({ length: 3 }, () => "parser-warning"),
		);
	});

	it("renders a deck without presentation order through the same renderer, without pages", async () => {
		const parser = new PptxParser();
		const shapes = shape(paragraph(["alpha ", "beta"])) + table([[cell(paragraph(["h1"])), cell(paragraph(["h2"]))]]);
		const parsed = await parser.parse({ virtualPath: "/docs/deck.pptx", bytes: await createPptxFixture({ shapes }) });
		expect(parsed.markdown.split("\n\n")).toEqual(["alpha beta", "| h1 | h2 |\n| --- | --- |"]);
		expect(parsed.pages).toBeUndefined();
		const tooMany = shape(Array.from({ length: 20_001 }, (_, index) => paragraph([`${index}`])).join(""));
		await expect(
			parser.parse({ virtualPath: "/docs/deck.pptx", bytes: await createPptxFixture({ shapes: tooMany }) }),
		).rejects.toBeInstanceOf(ParseError);
	});

	it("re-parses mirrors written by the text-node reader", () => {
		expect(new PptxParser().version).toBe("3");
	});
});
