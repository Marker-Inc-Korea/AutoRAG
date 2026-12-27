// Vendored from oh-my-pi (MIT). See ./index.ts for provenance.

import type { TurndownNode, TurndownPlugin, TurndownServiceLike } from "./types.ts";

function descendantElements(node: TurndownNode, name: string, matches: TurndownNode[] = []): TurndownNode[] {
	for (const child of Array.from(node.children)) {
		if (child.nodeName === name) matches.push(child);
		if (child.nodeName !== "TABLE") descendantElements(child, name, matches);
	}
	return matches;
}

const BLOCK_SYNTAX: ReadonlySet<string> = new Set([
	"TABLE",
	"H1",
	"H2",
	"H3",
	"H4",
	"H5",
	"H6",
	"BLOCKQUOTE",
	"UL",
	"OL",
	"LI",
	"HR",
	"PRE",
]);

function containsBlockSyntax(node: TurndownNode): boolean {
	const pending = Array.from(node.children);
	for (let child = pending.pop(); child; child = pending.pop()) {
		if (BLOCK_SYNTAX.has(child.nodeName)) return true;
		for (const grandchild of Array.from(child.children)) pending.push(grandchild);
	}
	return false;
}

function isHeadingTable(node: TurndownNode): boolean {
	if (node.nodeName !== "TABLE") return false;
	const firstRow = descendantElements(node, "TR")[0];
	if (!firstRow) return false;
	const cells = Array.from(firstRow.children);
	return cells.length > 0 && cells.every((cell) => cell.nodeName === "TH");
}

function cellAlignment(cell: TurndownNode): "left" | "center" | "right" | undefined {
	const explicit = cell.getAttribute("align")?.toLowerCase();
	if (explicit === "left" || explicit === "center" || explicit === "right") return explicit;
	const style = cell.getAttribute("style") ?? "";
	const styled = /(?:^|;)\s*text-align\s*:\s*(left|center|right)\s*(?:;|$)/i.exec(style)?.[1]?.toLowerCase();
	return styled === "left" || styled === "center" || styled === "right" ? styled : undefined;
}

function alignmentMarker(cell: TurndownNode): string {
	const alignment = cellAlignment(cell);
	if (alignment === "left") return ":--";
	if (alignment === "center") return ":-:";
	if (alignment === "right") return "--:";
	return "---";
}

function tableCells(row: TurndownNode): TurndownNode[] {
	return Array.from(row.children).filter((cell) => cell.nodeName === "TH" || cell.nodeName === "TD");
}

function cellText(service: TurndownServiceLike, cell: TurndownNode): string {
	return service.convertChildren(cell).trim();
}

function insideTable(node: TurndownNode): boolean {
	for (let parent = node.parentNode; parent; parent = parent.parentNode) {
		if (parent.nodeName === "TABLE") return true;
	}
	return false;
}

function tableCaption(service: TurndownServiceLike, table: TurndownNode): string {
	if (insideTable(table)) return "";
	let text = "";
	let previousBlock = false;
	for (const caption of Array.from(table.children)) {
		if (caption.nodeName !== "CAPTION" || descendantElements(caption, "TR").length > 0) continue;
		const converted = service.convertChildren(caption).trim();
		if (!converted) continue;
		const syntax = containsBlockSyntax(caption);
		const block = syntax || /[\r\n]/.test(converted);
		const separator = text === "" ? "" : block || previousBlock ? "\n\n" : " ";
		const part = syntax || separator === " " ? converted : converted.replace(/^([ \t]*)(?=```|~~~)/gm, "$1\\");
		text += `${separator}${part}`;
		previousBlock = block;
	}
	return text ? `${text}\n\n` : "";
}

function tableRows(table: TurndownNode): TurndownNode[] {
	return Array.from(table.children).flatMap((child) =>
		child.nodeName === "TR"
			? [child]
			: ["THEAD", "TBODY", "TFOOT"].includes(child.nodeName)
				? Array.from(child.children).filter((row) => row.nodeName === "TR")
				: [],
	);
}

const HIDDEN_ELEMENTS: ReadonlySet<string> = new Set(["SCRIPT", "STYLE"]);

function showsContent(cell: TurndownNode): boolean {
	const pending = Array.from(cell.childNodes);
	for (let node = pending.pop(); node; node = pending.pop()) {
		if (node.nodeType === 3) {
			if (/[^\s\p{Cf}]/u.test((node.textContent ?? "").replace(/&(?:ensp|emsp|thinsp);/g, ""))) return true;
			continue;
		}
		if (node.nodeType !== 1 || HIDDEN_ELEMENTS.has(node.nodeName)) continue;
		if (node.nodeName === "IMG") return true;
		for (const child of Array.from(node.childNodes)) pending.push(child);
	}
	return false;
}

const TABLE_CHILDREN: Readonly<Record<string, readonly string[]>> = {
	TABLE: ["CAPTION", "COLGROUP", "COL", "THEAD", "TBODY", "TFOOT", "TR"],
	THEAD: ["TR"],
	TBODY: ["TR"],
	TFOOT: ["TR"],
	TR: ["TD", "TH"],
	COLGROUP: ["COL"],
};

function holdsOnlyTableParts(node: TurndownNode): boolean {
	const allowed = TABLE_CHILDREN[node.nodeName];
	if (!allowed) return true;
	for (const child of Array.from(node.childNodes)) {
		if (
			child.nodeType === 3
				? /\S/.test(child.textContent ?? "")
				: child.nodeType !== 8 && !allowed.includes(child.nodeName)
		) {
			return false;
		}
		if (child.nodeType === 1 && !holdsOnlyTableParts(child)) return false;
	}
	return true;
}

function spansCells(cell: TurndownNode): boolean {
	return ["rowspan", "colspan"].some((name) => {
		const value = cell.getAttribute(name);
		return value !== null && value.trim() !== "1";
	});
}

function headerlessRows(service: TurndownServiceLike, table: TurndownNode): string[][] | undefined {
	if (table.nodeName !== "TABLE" || insideTable(table) || isHeadingTable(table)) return undefined;
	if (!holdsOnlyTableParts(table) || containsBlockSyntax(table)) return undefined;
	const structuralRows = tableRows(table);
	if (structuralRows.length !== descendantElements(table, "TR").length) return undefined;
	const cells = structuralRows.map(tableCells);
	if (!cells.some((row) => row.length > 1) || cells.some((row) => row.some(spansCells))) return undefined;
	const rows = cells.map((row) => row.map((cell) => cellText(service, cell)));
	if (!cells.some((row, r) => row.some((cell, c) => rows[r]?.[c] !== "" && showsContent(cell)))) return undefined;
	return rows.every((row) => row.every((text) => !/[\r\n|]/.test(text))) ? rows : undefined;
}

function renderTable(service: TurndownServiceLike, table: TurndownNode): string {
	const rows = descendantElements(table, "TR");
	const rendered: string[] = [];
	for (let rowIndex = 0; rowIndex < rows.length; rowIndex++) {
		const row = rows[rowIndex];
		if (!row) continue;
		const cells = tableCells(row);
		rendered.push(`| ${cells.map((cell) => cellText(service, cell)).join(" | ")} |`);
		if (rowIndex === 0) rendered.push(`| ${cells.map(alignmentMarker).join(" | ")} |`);
	}
	return `\n\n${tableCaption(service, table)}${rendered.join("\n")}\n\n`;
}

function renderHeaderlessTable(service: TurndownServiceLike, table: TurndownNode, rows: string[][]): string {
	const width = rows.reduce((widest, cells) => Math.max(widest, cells.length), 0);
	const rendered = [`|${" |".repeat(width)}`, `| ${Array(width).fill("---").join(" | ")} |`];
	for (const cells of rows) if (cells.length > 0) rendered.push(`| ${cells.join(" | ")} |`);
	return `\n\n${tableCaption(service, table)}${rendered.join("\n")}\n\n`;
}

export const highlightedCodeBlock: TurndownPlugin = (service) => {
	service.addRule("highlightedCodeBlock", {
		filter(node) {
			return node.nodeName === "DIV" && /(?:^|\s)highlight-source-([^\s]+)/.test(node.getAttribute("class") ?? "");
		},
		replacement(_content, node, options) {
			const language = /(?:^|\s)highlight-source-([^\s]+)/.exec(node.getAttribute("class") ?? "")?.[1] ?? "";
			const text = descendantElements(node, "PRE")[0]?.textContent ?? "";
			return `\n\n${options.fence}${language}\n${text}\n${options.fence}\n\n`;
		},
	});
};

export const strikethrough: TurndownPlugin = (service) => {
	service.addRule("strikethrough", {
		filter: ["del", "s", "strike"],
		replacement(content) {
			return `~${content}~`;
		},
	});
};

export const taskListItems: TurndownPlugin = (service) => {
	service.addRule("taskListItems", {
		filter(node) {
			return (
				node.nodeName === "INPUT" &&
				node.parentNode?.nodeName === "LI" &&
				(node.getAttribute("type") ?? "").toLowerCase() === "checkbox"
			);
		},
		replacement(_content, node) {
			return node.hasAttribute("checked") ? "[x] " : "[ ] ";
		},
	});
};

export const tables: TurndownPlugin = (service) => {
	service.addRule("table", {
		filter: isHeadingTable,
		replacement(_content, node) {
			return renderTable(service, node);
		},
	});
	service.addRule("headerlessTable", {
		filter: (node) => headerlessRows(service, node) !== undefined,
		replacement(content, node) {
			const rows = headerlessRows(service, node);
			return rows ? renderHeaderlessTable(service, node, rows) : content;
		},
	});
};

export const gfm: TurndownPlugin = (service) => {
	highlightedCodeBlock(service);
	strikethrough(service);
	tables(service);
	taskListItems(service);
};
