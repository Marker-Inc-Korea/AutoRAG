import type { ParsedPages } from "./pages.ts";
import {
	type CellKind,
	classifyText,
	detectDocumentHeaderRows,
	MAX_CAPTION_CHARS,
	type RenderedTableRow,
	renderDocumentTable,
	type SheetCell,
	type SheetGrid,
	type SheetMerge,
} from "./spreadsheet-render.ts";

const TABLE_START = /^\s*<table\b/i;
const TABLE_END = /<\/table>/i;
const TABLE_OPEN_ANY = /<table\b/gi;
const TABLE_CLOSE_ANY = /<\/table>/gi;
const ROW = /<tr\b[^>]*>([\s\S]*?)<\/tr>/gi;
const CELL = /<(td|th)\b([^>]*)>([\s\S]*?)<\/\1>/gi;
const SYMBOL = /^(?:[○●◎◯△▲▽▼×✕✖✓✔★☆◆◇■□]|[OXox]|-|–|—)(?:\*{1,3}|\d{1,2}\)|[a-z]\))?$/u;
const MAX_CAPTION_LINE_CHARS = 80;
const NOTE_WINDOW = 30;
const MAX_NOTE_CHARS = 120;
const MAX_NOTES_PER_ROW = 3;
const ROW_LINE = /<\/tr>/i;
const HEADING = /^\s{0,3}#{1,6}\s/;
const MARK_GROUPS: readonly (readonly string[])[] = [
	["O", "○", "◯"],
	["X", "×", "✕", "✖"],
];
const CELL_MARK = /^([O○◯X×✕✖])\**$/u;
const LETTER_MARK = /^[OX]$/;
const ROW_OPEN_ANY = /<tr\b/gi;
const BRACKET_LEGEND = /\[\s*([^[\]:：\s]{1,3})\s*[:：]\s*([^[\]]{1,60}?)\s*\]/gu;
const QUOTED_LEGEND = /[‘'“"]([^’'”"\s]{1,2})[’'”"]\s*(?:는|은|표시는|:)\s*([^.。\n]{1,160})/gu;
const NUMBERED_NOTE = /^\s*(?:[-*•◦]\s+)?(\d{1,2})\\?\)\s+(.+)$/u;
const STARRED_NOTE = /^\s*(?:[-•◦]\s+)?((?:\\?\*){1,3})\s*(?!\*)(.+)$/u;
const MAX_EXTRA_HEADER_ROWS = 2;
const MAX_HEADER_ROWS = 3;
const MAX_SPAN = 1_000;
const MAX_LABEL_CHARS = 20;
const PHONE = /(?:^|\D)(?:(?:0\d{1,2}|1\d{3})[-.)\s]{1,2}\d{3,4}|1[5-9]\d{2})[-.\s]\d{4}(?!\d)/u;
const EMAIL = /[^\s@]+@[^\s@]+\.[^\s@]+/u;
const URL_TEXT = /\bhttps?:\/\/|\bwww\./iu;
const AMOUNT =
	/^[-+]?[₩$€£¥]?\s?(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s?(?:%|원|천원|만원|백만원|억원)$|^[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$/u;
const NOTE_LEAD = /^(?:\\?[*＊※☞]|[(（](?!(?:\d{1,2}|[가-힣]|[a-z])[)）]\s))/u;
const BOLD_LINE = /^\*\*([^*]+)\*\*$/u;
const PERCENT = /%$/u;
const FULL_DATE = /^\d{4}[-./]\s?\d{1,2}[-./]\s?\d{1,2}\.?$/u;
const DATE_LABEL = /(?:일|일자|일시|날짜|기간|date)$/iu;
const CONTACT_ROLE = /^(?:책임자|담당자)$/u;
const COLUMN_WORD = /^(?:구분|항목|내용|세부내용|비고|번호|순번|연번|유형|기준|금액|수량|단위|합계|일자)$/u;
const SOURCE_LEAD = /^(?:출처|자료|주|단위|비고|source|note)\s*[:：)]/iu;
const LOWERCASE_LEAD = /^[a-z]/u;
const SENTENCE_END = /(?:[.。]|니다|한다|하였다|했다|같다|된다|이다)$/u;
const ENTITIES: Readonly<Record<string, string>> = { amp: "&", lt: "<", gt: ">", quot: '"', apos: "'", nbsp: " " };

export interface DocumentTablesResult {
	readonly markdown: string;
	readonly remapPages: (pages: ParsedPages) => ParsedPages;
}

interface ParsedCell {
	readonly text: string;
	readonly header: boolean;
	readonly rowspan: number;
	readonly colspan: number;
}

interface ParsedTable {
	readonly grid: SheetGrid;
	readonly rowLines: readonly number[];
	readonly titleRows: number;
	readonly title: string | undefined;
	readonly headerRows: number;
}

export function cellKind(text: string): CellKind {
	return SYMBOL.test(text.trim()) ? "symbol" : classifyText(text);
}

export function renderDocumentTables(markdown: string): DocumentTablesResult {
	const lines = markdown.split("\n");
	const output: string[] = [];
	const startOf: number[] = [];
	const endOf: number[] = [];
	let index = 0;
	while (index < lines.length) {
		const line = lines[index] as string;
		const end = TABLE_START.test(line) ? findTableEnd(lines, index) : -1;
		const table = end === -1 ? undefined : parseTable(lines, index, end);
		const rendered = table === undefined ? [] : renderTable(table, captionBefore(lines, index));
		if (end === -1 || table === undefined || rendered.length === 0) {
			const lastLine = Math.max(index, end);
			for (; index <= lastLine; index++) {
				startOf[index] = output.length;
				endOf[index] = output.length;
				output.push(lines[index] as string);
			}
			continue;
		}
		const notes = tableNotes(lines, index, end);
		const blockStart = output.length;
		const rowOutput = new Map<number, { readonly first: number; readonly last: number }>();
		for (const row of rendered) {
			const first = output.length;
			output.push(...row.lines.map((line) => annotate(line, notes, row.captionPrefixLength)));
			rowOutput.set(row.row, { first, last: output.length - 1 });
		}
		const blockEnd = output.length - 1;
		for (let line = index; line <= end; line++) {
			startOf[line] = blockStart;
			endOf[line] = blockStart;
		}
		let lastRendered = blockStart;
		let lastPlacedLine = -1;
		for (const [row, line] of table.rowLines.entries()) {
			const placed = rowOutput.get(row);
			if (placed === undefined) {
				if (line !== lastPlacedLine) {
					startOf[line] = Math.min(lastRendered + (row >= table.headerRows ? 1 : 0), blockEnd);
					endOf[line] = lastRendered;
				}
				continue;
			}
			if (line !== lastPlacedLine) startOf[line] = placed.first;
			endOf[line] = placed.last;
			lastRendered = placed.last;
			lastPlacedLine = line;
		}
		const closingLine = lines[end] as string;
		const closingTag = TABLE_END.exec(closingLine);
		const trailingText =
			closingTag === null ? "" : closingLine.slice(closingTag.index + closingTag[0].length).trimStart();
		if (trailingText !== "") output.push(trailingText);
		if (lastPlacedLine !== end) startOf[end] = blockEnd;
		endOf[end] = output.length - 1;
		index = end + 1;
	}
	return {
		markdown: output.join("\n"),
		remapPages: (pages) => ({
			...pages,
			spans: pages.spans.map((span) => {
				const lineStart = (startOf[span.lineStart - 1] ?? span.lineStart - 1) + 1;
				const lineEnd = (endOf[span.lineEnd - 1] ?? span.lineEnd - 1) + 1;
				return { ...span, lineStart, lineEnd: Math.max(lineStart, lineEnd) };
			}),
		}),
	};
}

function findTableEnd(lines: readonly string[], start: number): number {
	let depth = 0;
	for (let line = start; line < lines.length; line++) {
		const text = lines[line] as string;
		depth += (text.match(TABLE_OPEN_ANY) ?? []).length - (text.match(TABLE_CLOSE_ANY) ?? []).length;
		if (depth <= 0) return line;
	}
	return -1;
}

function parseTable(lines: readonly string[], start: number, end: number): ParsedTable | undefined {
	const block = lines.slice(start, end + 1).join("\n");
	if ((block.match(TABLE_OPEN_ANY) ?? []).length !== 1) return undefined;
	const rows: ParsedCell[][] = [];
	const rowLines: number[] = [];
	const lineStarts: number[] = [];
	let offset = 0;
	for (let line = start; line <= end; line++) {
		lineStarts.push(offset);
		offset += (lines[line] as string).length + 1;
	}
	for (const match of block.matchAll(ROW)) {
		const body = match[1] as string;
		if (/<tr\b/i.test(body)) return undefined;
		rows.push(parseCells(body));
		const at = match.index ?? 0;
		let line = lineStarts.length - 1;
		while (line > 0 && (lineStarts[line] as number) > at) line--;
		rowLines.push(start + line);
	}
	if (rows.length === 0 || rows.length !== (block.match(ROW_OPEN_ANY) ?? []).length) return undefined;
	const cells: (SheetCell | undefined)[][] = rows.map(() => []);
	const merges: SheetMerge[] = [];
	const taken = new Set<string>();
	for (const [row, parsedRow] of rows.entries()) {
		let col = 0;
		for (const cell of parsedRow) {
			while (taken.has(`${row}:${col}`)) col++;
			(cells[row] as (SheetCell | undefined)[])[col] = { text: cell.text, kind: cellKind(cell.text) };
			const bottom = Math.min(row + cell.rowspan, rows.length) - 1;
			const right = col + cell.colspan - 1;
			if (bottom > row || right > col) merges.push({ top: row, left: col, bottom, right });
			for (let r = row; r <= bottom; r++) for (let c = col; c <= right; c++) taken.add(`${r}:${c}`);
			col = right + 1;
		}
	}
	const grid: SheetGrid = { name: "", rows: cells, merges };
	const width = cells.reduce((max, row) => Math.max(max, row.length), 0);
	const title = titleText(rows, width);
	const titleRows = title === undefined ? 0 : 1;
	return { grid, rowLines, titleRows, title, headerRows: titleRows + headerRowCount(rows, cells, grid, titleRows) };
}

function parseCells(rowHtml: string): ParsedCell[] {
	const cells: ParsedCell[] = [];
	for (const match of rowHtml.matchAll(CELL)) {
		const attributes = match[2] as string;
		cells.push({
			text: cellText(match[3] as string),
			header: (match[1] as string).toLowerCase() === "th",
			rowspan: span(attributes, "rowspan"),
			colspan: span(attributes, "colspan"),
		});
	}
	return cells;
}

function span(attributes: string, name: string): number {
	const value = Number(new RegExp(`${name}\\s*=\\s*["']?(\\d+)`, "i").exec(attributes)?.[1] ?? 1);
	return Number.isFinite(value) && value >= 1 ? Math.min(value, MAX_SPAN) : 1;
}

function cellText(html: string): string {
	return html
		.replace(/(\p{Script=Hangul})\s*<br\s*\/?>\s*(?=\p{Script=Hangul})/gu, "$1")
		.replace(/<br\s*\/?>/gi, " ")
		.replace(/<[^>]+>/g, "")
		.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (entity, body: string) => decodeEntity(entity, body))
		.replace(/\s+/g, " ")
		.trim();
}

function decodeEntity(entity: string, body: string): string {
	if (!body.startsWith("#")) return ENTITIES[body.toLowerCase()] ?? entity;
	const hex = body.startsWith("#x") || body.startsWith("#X");
	const codePoint = Number.parseInt(body.slice(hex ? 2 : 1), hex ? 16 : 10);
	return Number.isInteger(codePoint) && codePoint >= 0 && codePoint <= 0x10ffff
		? String.fromCodePoint(codePoint)
		: entity;
}

function titleText(rows: readonly ParsedCell[][], width: number): string | undefined {
	const [first] = rows;
	if (first === undefined || first.length !== 1 || width < 2 || rows.length < 2) return undefined;
	const [cell] = first as [ParsedCell];
	return cell.colspan >= width && cell.text !== "" ? cell.text : undefined;
}

function headerRowCount(
	rows: readonly ParsedCell[][],
	cells: readonly (SheetCell | undefined)[][],
	grid: SheetGrid,
	start: number,
): number {
	let count = start;
	while (count < rows.length && isHeaderOnly(rows[count] as ParsedCell[])) count++;
	if (count === start && start > 0 && count < rows.length - 1 && isColumnNameRow(rows[count] as ParsedCell[])) count++;
	if (count === start) count = start + detectDocumentHeaderRows(grid, start);
	if (count === start) return 0;
	const symbolRow = cells.findIndex((row, index) => index >= count && symbolCount(row) >= 2);
	let extra = 0;
	while (extra < MAX_EXTRA_HEADER_ROWS && count < symbolRow && isTextRow(cells[count] ?? [])) {
		count++;
		extra++;
	}
	count = spannedHeaderEnd(rows, start, count);
	const firstDataRow = rows.findIndex((row, index) => index >= start && index < count && isDataRow(row, index, cells));
	if (firstDataRow === -1) return count - start;
	return spannedHeaderEnd(rows, start, firstDataRow) === firstDataRow ? firstDataRow - start : 0;
}

function isLabelRow(row: readonly ParsedCell[]): boolean {
	const texts = row.map((cell) => cell.text);
	return (
		texts.length >= 2 &&
		new Set(texts).size === texts.length &&
		texts.every((text) => text !== "" && text.length <= MAX_LABEL_CHARS && cellKind(text) === "text")
	);
}

function isColumnNameRow(row: readonly ParsedCell[]): boolean {
	return isLabelRow(row) && row.some((cell) => COLUMN_WORD.test(cell.text.replace(/\s+/g, "")));
}

function spannedHeaderEnd(rows: readonly ParsedCell[][], start: number, count: number): number {
	const reach = rows
		.slice(start, count)
		.reduce((max, row, index) => row.reduce((end, cell) => Math.max(end, start + index + cell.rowspan), max), count);
	if (reach === count) return count;
	const grouped = rows.slice(start, count).some((row) => row.some((cell) => cell.colspan > 1));
	return grouped && reach - start <= MAX_HEADER_ROWS && reach < rows.length ? reach : start;
}

function isDataRow(
	row: readonly ParsedCell[],
	index: number,
	cells: readonly (readonly (SheetCell | undefined)[])[],
): boolean {
	if (row.some(({ text }) => PHONE.test(text) || EMAIL.test(text) || URL_TEXT.test(text))) return true;
	if (hasLabeledDate(row)) return true;
	const below = cells.slice(index + 1);
	return (cells[index] ?? []).some((cell, col) => {
		if (cell === undefined) return false;
		const values = below.map((other) => other[col]?.text ?? "");
		if (CONTACT_ROLE.test(cell.text)) return values.some((text) => text !== cell.text && CONTACT_ROLE.test(text));
		if (!AMOUNT.test(cell.text)) return false;
		return values.some((text) => (PERCENT.test(cell.text) ? PERCENT.test(text) : cellKind(text) === "number"));
	});
}

function hasLabeledDate(row: readonly ParsedCell[]): boolean {
	const dates = row.flatMap((cell, index) => (FULL_DATE.test(cell.text) ? [index] : []));
	const [only] = dates;
	return dates.length === 1 && only !== undefined && only > 0 && DATE_LABEL.test((row[only - 1] as ParsedCell).text);
}

function isHeaderOnly(row: readonly ParsedCell[]): boolean {
	return row.length > 0 && row.every((cell) => cell.header);
}

function symbolCount(row: readonly (SheetCell | undefined)[]): number {
	return row.filter((cell) => cell?.kind === "symbol").length;
}

function isTextRow(row: readonly (SheetCell | undefined)[]): boolean {
	const filled = row.filter((cell): cell is SheetCell => cell !== undefined && cell.text !== "");
	return filled.length > 0 && filled.every((cell) => cell.kind === "text");
}

function renderTable(table: ParsedTable, captionLine: string | undefined): RenderedTableRow[] {
	const title = table.title;
	const longTitle = title !== undefined && title.length > MAX_CAPTION_LINE_CHARS;
	const joined = [captionLine, longTitle ? undefined : title].filter((part) => part !== undefined).join(" · ");
	const caption = joined.length > MAX_CAPTION_CHARS ? title : joined;
	const rows = renderDocumentTable(table.grid, {
		...(caption === undefined || caption === "" ? {} : { caption }),
		titleRows: table.titleRows,
		headerRows: table.headerRows - table.titleRows,
	});
	if (rows.length === 0) return rows;
	const body = [...unusedHeaderRows(table, rows, caption), ...rows];
	return longTitle ? [{ row: 0, lines: [title], captionPrefixLength: 0 }, ...body] : body;
}

function unusedHeaderRows(
	table: ParsedTable,
	rows: readonly RenderedTableRow[],
	caption: string | undefined,
): RenderedTableRow[] {
	const { grid, titleRows, headerRows } = table;
	const rendered = rows.flatMap((row) => row.lines.map((line) => line.slice(row.captionPrefixLength))).join("\n");
	const labels = grid.rows.slice(titleRows, headerRows).flatMap((row) => row ?? []);
	if (labels.every((cell) => cell === undefined || rendered.includes(cell.text))) return [];
	return renderDocumentTable(grid, { ...(caption === undefined ? {} : { caption }), titleRows }).filter(
		({ row }) => row < headerRows,
	);
}

interface TableNotes {
	readonly symbols: ReadonlyMap<string, string>;
	readonly numbered: ReadonlyMap<string, string>;
	readonly starred: ReadonlyMap<number, string>;
}

function tableNotes(lines: readonly string[], tableStart: number, tableEnd: number): TableNotes {
	const symbols = new Map<string, string>();
	const numbered = new Map<string, string>();
	const starred = new Map<number, string>();
	const before: string[] = [];
	let sawText = false;
	let crossedOwnHeading = false;
	for (let line = tableStart - 1; line >= 0 && line >= tableStart - NOTE_WINDOW; line--) {
		const text = lines[line] as string;
		if (TABLE_END.test(text) || ROW_LINE.test(text)) break;
		if (HEADING.test(text)) {
			if (sawText || crossedOwnHeading) break;
			crossedOwnHeading = true;
			continue;
		}
		if (text.trim() !== "") sawText = true;
		before.unshift(text);
	}
	const after: string[] = [];
	for (let line = tableEnd + 1; line < lines.length && line <= tableEnd + NOTE_WINDOW; line++) {
		const text = lines[line] as string;
		if (TABLE_START.test(text) || HEADING.test(text)) break;
		after.push(text);
	}
	for (const text of [...before, ...after]) collectSymbols(text, symbols);
	for (const text of after) {
		const numberedNote = NUMBERED_NOTE.exec(text);
		if (numberedNote !== null && !numbered.has(numberedNote[1] as string))
			numbered.set(numberedNote[1] as string, noteText(numberedNote[2] as string));
		const starredNote = STARRED_NOTE.exec(text);
		if (starredNote !== null) {
			const count = (starredNote[1] as string).replace(/\\/g, "").length;
			if (!starred.has(count)) starred.set(count, noteText(starredNote[2] as string));
		}
	}
	return { symbols, numbered, starred };
}

function collectSymbols(text: string, symbols: Map<string, string>): void {
	for (const match of text.matchAll(BRACKET_LEGEND)) {
		const symbol = canonicalSymbol(match[1] as string);
		if (!symbols.has(symbol)) symbols.set(symbol, noteText(match[2] as string));
	}
	for (const match of text.matchAll(QUOTED_LEGEND)) {
		const symbol = canonicalSymbol(match[1] as string);
		if (!symbols.has(symbol)) symbols.set(symbol, noteText(match[2] as string));
	}
}

function canonicalSymbol(symbol: string): string {
	return symbol.trim();
}

function equivalentMarks(mark: string): readonly string[] {
	return MARK_GROUPS.find((group) => group.includes(mark))?.filter((other) => other !== mark) ?? [];
}

function meaningOf(mark: string, symbols: ReadonlyMap<string, string>): string | undefined {
	const exact = symbols.get(mark);
	if (exact !== undefined) return exact;
	const fallbacks = new Set(
		equivalentMarks(mark)
			.map((other) => symbols.get(other))
			.filter((meaning): meaning is string => meaning !== undefined),
	);
	return fallbacks.size === 1 ? [...fallbacks][0] : undefined;
}

function rowMarks(body: string, values: readonly string[], symbols: ReadonlyMap<string, string>): string[] {
	const marks: string[] = [];
	for (const value of values) {
		const mark = CELL_MARK.exec(value)?.[1];
		if (mark !== undefined && !marks.includes(mark)) marks.push(mark);
	}
	for (const symbol of symbols.keys()) {
		if (!LETTER_MARK.test(symbol) && body.includes(symbol) && !marks.includes(symbol)) marks.push(symbol);
	}
	return marks;
}

function noteText(text: string): string {
	const cleaned = text
		.replace(/\\([\\`*_{}[\]()#+\-.!~|>])/g, "$1")
		.replace(/\s+/g, " ")
		.trim();
	return cleaned.length > MAX_NOTE_CHARS ? `${cleaned.slice(0, MAX_NOTE_CHARS - 1)}…` : cleaned;
}

function annotate(line: string, notes: TableNotes, captionPrefixLength: number): string {
	if (notes.symbols.size === 0 && notes.numbered.size === 0 && notes.starred.size === 0) return line;
	const body = line.slice(captionPrefixLength);
	const values = body.split(" | ").map((item) => {
		const separator = item.indexOf(": ");
		return separator === -1 ? item : item.slice(separator + 2);
	});
	const found: string[] = [];
	const add = (note: string) => {
		if (!found.includes(note) && found.length < MAX_NOTES_PER_ROW) found.push(note);
	};
	const legendOrder = [...notes.symbols.keys()];
	const rank = (mark: string) => {
		const own = legendOrder.indexOf(mark);
		if (own !== -1) return own;
		const related = equivalentMarks(mark)
			.map((other) => legendOrder.indexOf(other))
			.filter((index) => index !== -1);
		return related.length === 0 ? legendOrder.length : Math.min(...related);
	};
	const marks = rowMarks(body, values, notes.symbols).sort((a, b) => rank(a) - rank(b));
	for (const mark of marks) {
		const meaning = meaningOf(mark, notes.symbols);
		if (meaning !== undefined) add(`${mark}=${meaning}`);
	}
	for (const value of values) {
		for (const marker of footnoteMarkers(value)) {
			const meaning = notes.numbered.get(marker);
			if (meaning !== undefined) add(`${marker})=${meaning}`);
		}
		const stars = /(\*{1,3})$/.exec(value)?.[1]?.length;
		const starred = stars === undefined ? undefined : notes.starred.get(stars);
		if (stars !== undefined && starred !== undefined) add(`${"*".repeat(stars)}=${starred}`);
	}
	return found.length === 0 ? line : `${line} (${found.join("; ")})`;
}

function footnoteMarkers(value: string): string[] {
	const markers: string[] = [];
	for (const match of value.matchAll(/(\d{1,2})\)/g)) {
		const at = match.index ?? 0;
		const before = value.slice(0, at);
		const open = (before.match(/\(/g) ?? []).length - (before.match(/\)/g) ?? []).length;
		if (open > 0 || /\d$/.test(before)) continue;
		markers.push(match[1] as string);
	}
	return markers;
}

function captionBefore(lines: readonly string[], tableStart: number): string | undefined {
	for (let line = tableStart - 1; line >= 0 && line >= tableStart - 3; line--) {
		const text = (lines[line] as string).trim();
		if (text === "") continue;
		if (TABLE_END.test(text) || text.startsWith("|") || text.startsWith("<")) return undefined;
		const heading = HEADING.test(text);
		const body = text
			.replace(/^#{1,6}\s+/, "")
			.replace(/^[-•]\s+/, "")
			.replace(BOLD_LINE, "$1");
		if (NOTE_LEAD.test(body) || SOURCE_LEAD.test(body) || LOWERCASE_LEAD.test(body)) return undefined;
		if (!heading && SENTENCE_END.test(body)) return undefined;
		const caption = body
			.replace(/^#{1,6}\s+/, "")
			.replace(/^[-*•]\s+/, "")
			.replace(/\\([\\`*_{}[\]()#+\-.!~|>])/g, "$1")
			.replace(/\[/g, "(")
			.replace(/\]/g, ")")
			.trim();
		return caption === "" || caption.length > MAX_CAPTION_LINE_CHARS ? undefined : caption;
	}
	return undefined;
}
