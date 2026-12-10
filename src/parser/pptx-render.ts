import { XMLParser } from "fast-xml-parser";
import { assertTextChunkBudget } from "./xml-text.ts";

type XmlNode = Readonly<Record<string, unknown>>;

export interface RenderedSlide {
	blocks: string[];
	textChunks: number;
}

const MAX_LIST_LEVEL = 8;

const xml = new XMLParser({
	preserveOrder: true,
	ignoreAttributes: false,
	parseTagValue: false,
	trimValues: false,
});

function tagOf(node: XmlNode): string {
	return Object.keys(node).find((key) => key !== ":@") ?? "";
}

function childrenOf(node: XmlNode): readonly XmlNode[] {
	const value = node[tagOf(node)];
	return Array.isArray(value) ? value : [];
}

function childOf(node: XmlNode | undefined, tag: string): XmlNode | undefined {
	return node === undefined ? undefined : childrenOf(node).find((child) => tagOf(child) === tag);
}

function attributeOf(node: XmlNode | undefined, name: string): string | undefined {
	const value = (node?.[":@"] as Record<string, unknown> | undefined)?.[`@_${name}`];
	return typeof value === "string" ? value : undefined;
}

function nestedOf(node: XmlNode): readonly XmlNode[] {
	if (tagOf(node) !== "mc:AlternateContent") return childrenOf(node);
	const branch = childOf(node, "mc:Choice") ?? childOf(node, "mc:Fallback");
	return branch === undefined ? [] : childrenOf(branch);
}

function inlineText(nodes: readonly XmlNode[], slide: RenderedSlide): string {
	let text = "";
	for (const node of nodes) {
		const tag = tagOf(node);
		if (tag === "a:br") text += "\n";
		else if (tag === "a:t") {
			slide.textChunks += 1;
			for (const child of childrenOf(node)) {
				if (typeof child["#text"] === "string") text += child["#text"];
			}
		} else text += inlineText(nestedOf(node), slide);
	}
	return text;
}

function placeholderType(shape: XmlNode): string | undefined {
	return attributeOf(childOf(childOf(childOf(shape, "p:nvSpPr"), "p:nvPr"), "p:ph"), "type");
}

function paragraph(node: XmlNode, title: boolean, slide: RenderedSlide): string {
	const text = inlineText(childrenOf(node), slide)
		.split("\n")
		.map((line) => line.trim())
		.filter((line) => line.length > 0)
		.join(title ? " " : "\n");
	if (text.length === 0) return "";
	if (title) return `# ${text}`;
	const properties = childOf(node, "a:pPr");
	const level = Number(attributeOf(properties, "lvl"));
	if (!Number.isInteger(level) || level < 1 || childOf(properties, "a:buNone") !== undefined) return text;
	return `${"  ".repeat(Math.min(level, MAX_LIST_LEVEL) - 1)}- ${text}`;
}

function isMergedAway(cell: XmlNode): boolean {
	return ["hMerge", "vMerge"].some((name) => ["1", "true"].includes(attributeOf(cell, name) ?? ""));
}

function spanOf(cell: XmlNode, name: string, limit: number): number {
	const value = Number(attributeOf(cell, name));
	return Number.isInteger(value) && value > 1 ? Math.max(Math.min(value, limit), 1) : 1;
}

function cellText(cell: XmlNode, slide: RenderedSlide): string {
	const start = slide.blocks.length;
	collectBlocks(childrenOf(cell), false, slide);
	return slide.blocks
		.splice(start)
		.join("\n")
		.replace(/(\\*)\|/g, "$1$1\\|")
		.replaceAll("\n", "<br>");
}

function table(node: XmlNode, slide: RenderedSlide): string {
	const declared = childOf(node, "a:tblGrid");
	const columns =
		declared === undefined ? 0 : childrenOf(declared).filter((column) => tagOf(column) === "a:gridCol").length;
	const rows = childrenOf(node).filter((row) => tagOf(row) === "a:tr");
	assertTextChunkBudget(slide.textChunks + rows.length * columns);
	const coveredUntil: number[] = [];
	const grid = rows.map((row, y) => {
		const line: string[] = [];
		let x = 0;
		for (const cell of childrenOf(row)) {
			if (tagOf(cell) !== "a:tc") continue;
			if (!isMergedAway(cell)) {
				while ((coveredUntil[x] ?? 0) > y) x += 1;
				const right = x + spanOf(cell, "gridSpan", columns - x);
				const bottom = y + spanOf(cell, "rowSpan", rows.length - y);
				for (let column = x; column < right; column += 1) {
					coveredUntil[column] = Math.max(coveredUntil[column] ?? 0, bottom);
				}
				line[x] = cellText(cell, slide);
			}
			x += 1;
		}
		return line;
	});
	if (!grid.some((line) => line.some((cell) => cell.length > 0))) return "";
	const width = grid.reduce((widest, line) => Math.max(widest, line.length), columns);
	slide.textChunks += grid.length * width;
	assertTextChunkBudget(slide.textChunks);
	const lines = grid.map((line) => `| ${Array.from({ length: width }, (_, x) => line[x] ?? "").join(" | ")} |`);
	lines.splice(1, 0, `|${" --- |".repeat(width)}`);
	return lines.join("\n");
}

function collectBlocks(nodes: readonly XmlNode[], title: boolean, slide: RenderedSlide): void {
	for (const node of nodes) {
		const tag = tagOf(node);
		if (tag === "a:p") {
			const block = paragraph(node, title, slide);
			if (block.length > 0) slide.blocks.push(block);
		} else if (tag === "a:tbl") {
			const block = table(node, slide);
			if (block.length > 0) slide.blocks.push(block);
		} else if (tag === "p:sp") {
			const type = placeholderType(node);
			if (type !== "sldNum") collectBlocks(nestedOf(node), type === "title" || type === "ctrTitle", slide);
		} else {
			collectBlocks(nestedOf(node), title, slide);
		}
	}
}

export function renderSlide(source: string): RenderedSlide {
	const slide: RenderedSlide = { blocks: [], textChunks: 0 };
	const root = (xml.parse(source) as XmlNode[]).find((node) => childOf(node, "p:cSld") !== undefined);
	const tree = childOf(childOf(root, "p:cSld"), "p:spTree");
	if (tree !== undefined) collectBlocks(childrenOf(tree), false, slide);
	return slide;
}
