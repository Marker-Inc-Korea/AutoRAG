import { XMLParser } from "fast-xml-parser";
import { assertTextChunkBudget } from "./xml-text.ts";

export type ChartNumberFormatter = (code: string, value: number, date1904: boolean) => string;

let chartFormatterPromise: Promise<ChartNumberFormatter> | undefined;

export function loadChartNumberFormatter(): Promise<ChartNumberFormatter> {
	chartFormatterPromise ??= import("xlsx").then(
		(mod) => (code: string, value: number, date1904: boolean) => mod.SSF.format(code, value, { date1904 }),
	);
	return chartFormatterPromise;
}

type XmlNode = Readonly<Record<string, unknown>>;

export interface LinkedPart {
	readonly name: string;
	readonly xml: string | undefined;
}

export interface SlideInput {
	readonly textChunks?: number;
	readonly parts?: ReadonlyMap<string, LinkedPart>;
	readonly unbulleted?: ReadonlySet<string>;
	readonly formatChartNumber?: ChartNumberFormatter;
}

export interface RenderedSlide {
	blocks: string[];
	textChunks: number;
	warnings: string[];
}

interface SlideState extends RenderedSlide {
	readonly parts: ReadonlyMap<string, LinkedPart>;
	readonly unbulleted: ReadonlySet<string>;
	readonly bodyBullets: boolean;
	readonly formatChartNumber?: ChartNumberFormatter;
}

type ParagraphKind = "title" | "bulleted" | "plain";

const DIAGRAM_CONTENT_POINTS = new Set(["node", "doc", "asst"]);

const CHART_CACHES = new Set(["c:multiLvlStrCache", "c:strCache", "c:numCache", "c:strLit", "c:numLit"]);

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

function textOf(node: XmlNode | undefined): string {
	let text = "";
	for (const child of node === undefined ? [] : childrenOf(node)) {
		if (typeof child["#text"] === "string") text += child["#text"];
	}
	return text;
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
			text += textOf(node);
		} else text += inlineText(nestedOf(node), slide);
	}
	return text;
}

function paragraph(node: XmlNode, kind: ParagraphKind, slide: RenderedSlide): string {
	const text = inlineText(childrenOf(node), slide)
		.split("\n")
		.map((line) => line.trim())
		.filter((line) => line.length > 0)
		.join(kind === "title" ? " " : "\n");
	if (text.length === 0) return "";
	if (kind === "title") return `# ${text}`;
	const properties = childOf(node, "a:pPr");
	if (childOf(properties, "a:buNone") !== undefined) return text;
	const level = Number(attributeOf(properties, "lvl"));
	const depth = Number.isInteger(level) && level > 0 ? Math.min(level, MAX_LIST_LEVEL) : 0;
	const numbered = childOf(properties, "a:buAutoNum") !== undefined;
	if (numbered || kind === "bulleted" || childOf(properties, "a:buChar") !== undefined) {
		return `${"  ".repeat(depth)}${numbered ? "1. " : "- "}${text}`;
	}
	return depth === 0 ? text : `${"  ".repeat(depth - 1)}- ${text}`;
}

function isMergedAway(cell: XmlNode): boolean {
	return ["hMerge", "vMerge"].some((name) => ["1", "true"].includes(attributeOf(cell, name) ?? ""));
}

function spanOf(cell: XmlNode, name: string, limit: number): number {
	const value = Number(attributeOf(cell, name));
	return Number.isInteger(value) && value > 1 ? Math.max(Math.min(value, limit), 1) : 1;
}

function escapeCell(text: string): string {
	return text.replace(/(\\*)\|/g, "$1$1\\|").replace(/\r?\n/g, "<br>");
}

function markdownTable(grid: readonly (readonly string[])[], width: number, slide: RenderedSlide): string {
	slide.textChunks += grid.length * width;
	assertTextChunkBudget(slide.textChunks);
	const lines = grid.map((line) => `| ${Array.from({ length: width }, (_, x) => line[x] ?? "").join(" | ")} |`);
	lines.splice(1, 0, `|${" --- |".repeat(width)}`);
	return lines.join("\n");
}

function cellText(cell: XmlNode, slide: SlideState): string {
	const start = slide.blocks.length;
	collectBlocks(childrenOf(cell), "plain", slide);
	return escapeCell(slide.blocks.splice(start).join("\n"));
}

function table(node: XmlNode, slide: SlideState): string {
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
	return markdownTable(grid, width, slide);
}

function caption(node: XmlNode | undefined, slide: RenderedSlide): string {
	const parts: string[] = [];
	const visit = (nodes: readonly XmlNode[]): void => {
		for (const item of nodes) {
			const tag = tagOf(item);
			if (tag === "a:p") parts.push(inlineText(childrenOf(item), slide));
			else if (tag === "c:v") {
				slide.textChunks += 1;
				parts.push(textOf(item));
			} else visit(childrenOf(item));
		}
	};
	if (node !== undefined) visit(childrenOf(node));
	return parts
		.map((part) => part.replace(/\s+/g, " ").trim())
		.filter((part) => part.length > 0)
		.join(" ");
}

function formatNumber(raw: string, code: string, date1904: boolean, formatter?: ChartNumberFormatter): string {
	const value = Number(raw);
	if (raw.trim() === "" || !Number.isFinite(value)) return raw;
	const plain = String(Number(value.toPrecision(15)));
	if (code === "" || code === "General" || /\[DBNum\d\]/i.test(code) || formatter === undefined) return plain;
	try {
		return formatter(code, value, date1904).trim() || plain;
	} catch {
		return plain;
	}
}

function pointsOf(cache: XmlNode, slide: SlideState, date1904: boolean): string[] {
	const numeric = tagOf(cache) === "c:numCache" || tagOf(cache) === "c:numLit";
	const format = textOf(childOf(cache, "c:formatCode"));
	const values: string[] = [];
	for (const point of childrenOf(cache)) {
		if (tagOf(point) !== "c:pt") continue;
		const index = Number(attributeOf(point, "idx"));
		if (!Number.isInteger(index) || index < 0) continue;
		slide.textChunks += 1;
		assertTextChunkBudget(slide.textChunks + index);
		const raw = textOf(childOf(point, "c:v"));
		values[index] = numeric
			? formatNumber(raw, attributeOf(point, "formatCode") ?? format, date1904, slide.formatChartNumber)
			: raw;
	}
	return values;
}

function valuesOf(source: XmlNode | undefined, slide: SlideState, date1904: boolean): string[] {
	const candidates = source === undefined ? [] : childrenOf(source).flatMap((child) => [child, ...childrenOf(child)]);
	const cache = candidates.find((candidate) => CHART_CACHES.has(tagOf(candidate)));
	if (cache === undefined) return [];
	if (tagOf(cache) !== "c:multiLvlStrCache") return pointsOf(cache, slide, date1904);
	const levels = childrenOf(cache)
		.filter((level) => tagOf(level) === "c:lvl")
		.map((level) => pointsOf(level, slide, date1904))
		.reverse();
	const length = levels.reduce((longest, level) => Math.max(longest, level.length), 0);
	assertTextChunkBudget(slide.textChunks + levels.length * length);
	const current: string[] = [];
	return Array.from({ length }, (_, index) => {
		levels.forEach((level, depth) => {
			const value = level[index];
			if (value !== undefined) {
				current[depth] = value;
				current.fill("", depth + 1);
			} else if (depth === levels.length - 1) current[depth] = "";
		});
		return current.filter((part) => part.length > 0).join(" / ");
	});
}

function chartTable(header: readonly string[], columns: readonly (readonly string[])[], slide: RenderedSlide): void {
	const rows = columns.reduce((longest, column) => Math.max(longest, column.length), 0);
	if (rows === 0) return;
	assertTextChunkBudget(slide.textChunks + (rows + 1) * header.length);
	const grid = [header, ...Array.from({ length: rows }, (_, row) => columns.map((column) => column[row] ?? ""))];
	slide.blocks.push(
		markdownTable(
			grid.map((line) => line.map(escapeCell)),
			header.length,
			slide,
		),
	);
}

function renderChart(part: LinkedPart, slide: SlideState): void {
	if (part.xml === undefined) throw new Error("part is not in the archive");
	const space = (xml.parse(part.xml) as XmlNode[]).find((node) => tagOf(node) === "c:chartSpace");
	const chart = childOf(space, "c:chart");
	if (chart === undefined) throw new Error("chart part has no c:chart element");
	const date1904 = attributeOf(childOf(space, "c:date1904"), "val") === "1";
	const title = caption(childOf(chart, "c:title"), slide);
	if (title.length > 0) slide.blocks.push(`**${title}**`);
	const plotArea = childOf(chart, "c:plotArea");
	const plots = plotArea === undefined ? [] : childrenOf(plotArea);
	const categories = { header: [""], columns: [[]] as string[][] };
	const scatter = { header: [] as string[], columns: [] as string[][] };
	for (const axis of plots) {
		const tag = tagOf(axis);
		if (!tag.endsWith("Ax")) continue;
		const axisTitle = caption(childOf(axis, "c:title"), slide);
		if (tag === "c:catAx" || tag === "c:dateAx") categories.header[0] = axisTitle;
		else if (axisTitle.length > 0) slide.blocks.push(axisTitle);
	}
	for (const series of plots.flatMap((plot) => childrenOf(plot))) {
		if (tagOf(series) !== "c:ser") continue;
		const name = caption(childOf(series, "c:tx"), slide);
		const x = childOf(series, "c:xVal");
		if (x === undefined) {
			if (categories.columns[0]?.length === 0) {
				categories.columns[0] = valuesOf(childOf(series, "c:cat"), slide, date1904);
			}
			categories.header.push(name);
			categories.columns.push(valuesOf(childOf(series, "c:val"), slide, date1904));
			continue;
		}
		scatter.header.push("x", name);
		scatter.columns.push(valuesOf(x, slide, date1904), valuesOf(childOf(series, "c:yVal"), slide, date1904));
		const size = childOf(series, "c:bubbleSize");
		if (size !== undefined) {
			scatter.header.push("size");
			scatter.columns.push(valuesOf(size, slide, date1904));
		}
	}
	chartTable(categories.header, categories.columns, slide);
	chartTable(scatter.header, scatter.columns, slide);
}

function renderDiagram(part: LinkedPart, slide: RenderedSlide): void {
	if (part.xml === undefined) throw new Error("part is not in the archive");
	const model = (xml.parse(part.xml) as XmlNode[]).find((node) => tagOf(node) === "dgm:dataModel");
	const pointList = childOf(model, "dgm:ptLst");
	if (pointList === undefined) throw new Error("diagram part has no dgm:ptLst element");
	const texts = new Map<string, string>();
	for (const point of childrenOf(pointList)) {
		const id = attributeOf(point, "modelId");
		if (tagOf(point) !== "dgm:pt" || id === undefined) continue;
		if (!DIAGRAM_CONTENT_POINTS.has(attributeOf(point, "type") ?? "node")) continue;
		texts.set(id, caption(childOf(point, "dgm:t"), slide));
	}
	const children = new Map<string, { readonly id: string; readonly order: number }[]>();
	const hasParent = new Set<string>();
	const connectionList = childOf(model, "dgm:cxnLst");
	for (const connection of connectionList === undefined ? [] : childrenOf(connectionList)) {
		const source = attributeOf(connection, "srcId");
		const target = attributeOf(connection, "destId");
		if (tagOf(connection) !== "dgm:cxn" || (attributeOf(connection, "type") ?? "parOf") !== "parOf") continue;
		if (source === undefined || target === undefined || !texts.has(source) || !texts.has(target)) continue;
		const siblings = children.get(source) ?? [];
		siblings.push({ id: target, order: Number(attributeOf(connection, "srcOrd")) || 0 });
		children.set(source, siblings);
		hasParent.add(target);
	}
	const visited = new Set<string>();
	const ids = [...texts.keys()];
	for (const start of [...ids.filter((id) => !hasParent.has(id)), ...ids]) {
		const pending = [{ id: start, depth: 0 }];
		for (let next = pending.pop(); next !== undefined; next = pending.pop()) {
			if (visited.has(next.id)) continue;
			visited.add(next.id);
			const text = texts.get(next.id) ?? "";
			if (text.length > 0) {
				assertTextChunkBudget(slide.textChunks);
				slide.blocks.push(`${"  ".repeat(Math.min(next.depth, MAX_LIST_LEVEL))}- ${text}`);
			}
			const depth = text.length > 0 ? next.depth + 1 : next.depth;
			const ordered = [...(children.get(next.id) ?? [])].sort((left, right) => right.order - left.order);
			for (const child of ordered) pending.push({ id: child.id, depth });
		}
	}
}

function linkedBlocks(
	label: string,
	id: string | undefined,
	slide: SlideState,
	render: (part: LinkedPart, slide: SlideState) => void,
): void {
	const part = slide.parts.get(id ?? "") ?? { name: id ?? "", xml: undefined };
	const start = slide.blocks.length;
	const used = slide.textChunks;
	try {
		render(part, slide);
	} catch (error) {
		slide.blocks.length = start;
		slide.textChunks = used;
		slide.warnings.push(`${label} ${part.name}: ${error instanceof Error ? error.message : String(error)}`);
	}
}

function collectBlocks(nodes: readonly XmlNode[], kind: ParagraphKind, slide: SlideState): void {
	for (const node of nodes) {
		const tag = tagOf(node);
		if (tag === "a:p") {
			const block = paragraph(node, kind, slide);
			if (block.length > 0) slide.blocks.push(block);
		} else if (tag === "a:tbl") {
			const block = table(node, slide);
			if (block.length > 0) slide.blocks.push(block);
		} else if (tag === "c:chart") {
			linkedBlocks("chart", attributeOf(node, "r:id"), slide, renderChart);
		} else if (tag === "dgm:relIds") {
			linkedBlocks("diagram", attributeOf(node, "r:dm"), slide, renderDiagram);
		} else if (tag === "p:sp") {
			const placeholder = childOf(childOf(childOf(node, "p:nvSpPr"), "p:nvPr"), "p:ph");
			const type = attributeOf(placeholder, "type");
			if (type === "sldNum") continue;
			const inherits =
				slide.bodyBullets &&
				placeholder !== undefined &&
				(type === undefined || type === "body") &&
				!slide.unbulleted.has(attributeOf(placeholder, "idx") ?? "0");
			collectBlocks(
				nestedOf(node),
				type === "title" || type === "ctrTitle" ? "title" : inherits ? "bulleted" : "plain",
				slide,
			);
		} else {
			collectBlocks(nestedOf(node), kind, slide);
		}
	}
}

function collectUnbulleted(nodes: readonly XmlNode[], found: Set<string>): void {
	for (const node of nodes) {
		if (tagOf(node) !== "p:sp") {
			collectUnbulleted(nestedOf(node), found);
			continue;
		}
		const placeholder = childOf(childOf(childOf(node, "p:nvSpPr"), "p:nvPr"), "p:ph");
		const type = attributeOf(placeholder, "type");
		const firstLevel = childOf(childOf(childOf(node, "p:txBody"), "a:lstStyle"), "a:lvl1pPr");
		const isBody = placeholder !== undefined && (type === undefined || type === "body");
		if (isBody && childOf(firstLevel, "a:buNone") !== undefined) {
			found.add(attributeOf(placeholder, "idx") ?? "0");
		}
	}
}

export function unbulletedPlaceholders(layoutSource: string): Set<string> {
	const found = new Set<string>();
	try {
		collectUnbulleted(xml.parse(layoutSource) as XmlNode[], found);
	} catch {
		found.clear();
	}
	return found;
}

export function renderSlide(source: string, input: SlideInput = {}): RenderedSlide {
	const root = (xml.parse(source) as XmlNode[]).find((node) => childOf(node, "p:cSld") !== undefined);
	const slide: SlideState = {
		blocks: [],
		textChunks: input.textChunks ?? 0,
		warnings: [],
		parts: input.parts ?? new Map(),
		unbulleted: input.unbulleted ?? new Set(),
		bodyBullets: root !== undefined && tagOf(root) === "p:sld",
		...(input.formatChartNumber === undefined ? {} : { formatChartNumber: input.formatChartNumber }),
	};
	const tree = childOf(childOf(root, "p:cSld"), "p:spTree");
	if (tree !== undefined) collectBlocks(childrenOf(tree), "plain", slide);
	return slide;
}
