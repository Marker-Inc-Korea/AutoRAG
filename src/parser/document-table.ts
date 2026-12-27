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
const MAX_CAPTION_DISTANCE = 5;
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
const MAX_HEADER_CELL_CHARS = 60;
const PHONE =
	/^[(（]?(?:(?:\+?82[-.\s]?)?0?\d{1,2}[-.)\s]{1,2}\d{3,4}[-.\s]\d{4}|1\d{3}[-.\s]\d{4}|\d{3,4}-\d{4})(?!\d)|\D0\d{1,2}[-.)\s]{1,2}\d{3,4}[-.\s]\d{4}(?!\d)|\D1[5-9]\d{2}-\d{4}(?!\d)/u;
const YEAR_RANGE = /^(?:19|20)\d{2}\s?[-~]\s?(?:19|20)\d{2}$/u;
const EMAIL = /[\w.+-]{1,64}@[\w-]{1,63}\.\w/u;
const URL_TEXT = /\bhttps?:\/\/|\bwww\./iu;
const AMOUNT =
	/^[-+]?[₩$€£¥]?\s?(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s?(?:%|원|천원|만원|백만원|억원)$|^[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$/u;
const QUANTITY = /^[-+△▲▽▼]?\s?\d[\d,.]*\s?(?:%|[가-힣A-Za-z㎡]{1,3})?$/u;
const ROUND_AMOUNT = /^[1-9][0,]*(?:%|원|천원|만원|백만원|억원)$/u;
const VALUE_TEXT =
	/^(?:\d[\d,.]*(?:g|kg|㎡|원|천원|만원|백만원|억원|명|세|대|점)?|(?=.*\d)[A-Z\d][A-Z\d-]{5,}|\d{4}[-./]\s?\d.*|.*\d월\s?\d.*일.*)$/u;
const GROUP_LABEL = /(?:구분|항목|과목)$/u;
const YEAR_LABEL = /^(?:19|20)\d{2}(?:년도?)?$/u;
const PERIOD_LABEL = /^(?:(?:19|20)\d{2}(?:년도?)?|\d{1,2}(?:분기|월|차|회차?|학년|주차|일차|단계))$/u;
const PERCENT = /%$/u;
const FULL_DATE = /^\d{4}[-./]\s?\d{1,2}[-./]\s?\d{1,2}\.?$/u;
const DATE_LABEL = /(?:일|일자|일시|날짜|기간|date)$/iu;
const CONTACT_ROLE = /^(?:책임자|담당자)$/u;
const COLUMN_WORD = /^(?:구분|항목|번호|순번|연번|유형|no\.?)$/iu;
const LABEL_WORD =
	/(?:[가-힣]명|명칭|번호|순번|연번|(?:작성|시행|설립|등록|접수|배포|기준|마감|개최|신청|발행|생년월|행사|입사)일|일자|일시|일정|기간|시점|시간|시각|기관|부서|금액|비용|예산|사업비|연구비|대상|내용|목적|방법|기한|장소|위치|주소|소재지|근무지|연락처|전화|팩스|이메일|담당자?|책임자|대표자?|대표이사|신청인|이름|소속|직위|직급|직책|직업|학력|경력|유형|기준|구분|분류|항목|종류|금리|한도|자격|요건|조건|근거|법조문|법령|사유|이유|배경|개요|경과|계획|방안|문제점|회사|이자율|연도|정보|성분|용법|제목|수신|(?:신청|제안|작성|계약|보호|예금)자|(?:임대|임차|매도|매수|위임|수임)인|규모|크기|무게|면적|수량|단가|단위|규격|비율|현황|결과|의견|지역|과목|업종|성별|연령|나이|점수|배점|목표|효과|형태|행사장|휴가|급여|비목|[가-힣]액|과제|행사|요금|차종|연식|내역|날짜|사번|실적|비고|분야|강사|인원|제조사)$/u;
const UNIT_TEXT = /^[[(（〈]?\s*단위\s*[:：]/u;
const SUB_LABEL = /^[(（].*[)）]$|[(（][^()（）]*(?:원|명|건|%|개)[)）]$/u;
const NOTE_LEAD = /^(?:\\?[*＊※☞†‡]|[◦○]\s*※|[(（]주\d*[)）]\s|[(（][^()（）]*(?:[)）]$|$))/u;
const BOLD_LINE = /^\*\*([^*]+)\*\*$/u;
const SOURCE_LEAD =
	/^(?:[[〈(<]?(?:자료\s?출처|출처|자료|주석|주\s?\d{0,2}|단위|비고|문의처?|source|note)\s*[-:：)〉>\]]|\[\s*[^[\]:：\s]{1,3}\s*[:：])/iu;
const LOWERCASE_LEAD = /^[a-z]+(?![-A-Za-z가-힣\d])/u;
const SENTENCE_END =
	/(?:[.。,]|[가-힣]다|세요|[하되있없이시]고|며|(?:[하되보이르치시]|으)면|지만|하되|반면|[하되]여|따라|위해|의거|되어|있어|있는|하는|되는|것|십시오|참조|참고|[어아]남|[어아]짐|[있없같많않았었였렸했됐졌]음|됨|바람|(?<!사서|우편|보관|투표|투입|수거)함|(?<![책위모선취퇴해신후전역담이부재연게레타])임|(?<=[가-힣])(?:은|는|를|에게|에서|으로|부터)|(?<![마가])을|(?:잠정치|추정치)(?:\s?기준)?|현재)$/u;
const STATEMENT =
	/(?:다|요)\.\s|\s(?:is|are|was|were|may|must)\s|(?:^|\s)[^\s]*(?<![있없하되받또위같많작높낮])(?:은|는)\s.*(?:증가|감소|상승|하락|추세|증감률|별도|제출|지급|접수|\d[\d,.]*\s?[가-힣%]{0,2}|의미|제외|포함|예정|필요|가능|불가)$/u;
const NOT_A_TITLE = /^(?:[-\s\d]+|!\[.*|[`~]{3}.*|이하 여백|페이지\s?[\d\s/]+|[\d\s.]+년[\d\s월일말.]*기준)$/u;
const TITLE_BRACKET = /^\\?<(?=\s*(?:표|그림|별표|붙임)|\s+\S.*>$)/u;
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
		let started = false;
		let lastPlacedLine = -1;
		for (const [row, line] of table.rowLines.entries()) {
			const placed = rowOutput.get(row);
			if (placed === undefined) {
				if (line !== lastPlacedLine) {
					startOf[line] = Math.min(lastRendered + (started ? 1 : 0), blockEnd);
					endOf[line] = lastRendered;
				}
				continue;
			}
			if (line !== lastPlacedLine) startOf[line] = placed.first;
			endOf[line] = placed.last;
			lastRendered = placed.last;
			started = true;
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
	const { title, titleRows } = tableTitle(rows, width);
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

function tableTitle(
	rows: readonly ParsedCell[][],
	width: number,
): { readonly title: string | undefined; readonly titleRows: number } {
	const parts: string[] = [];
	for (const row of rows.slice(0, rows.length - 1)) {
		const named = row.filter((cell) => !UNIT_TEXT.test(cell.text));
		const [cell] = named.length === 0 ? row : named;
		if (cell === undefined || cell.text === "" || width < 2) break;
		const covers = row.length === 1 ? cell.colspan >= width : named.length === 1 && cell.colspan > 1;
		if (!covers || row.some((other) => other.rowspan > 1)) break;
		if (parts.length > 0 && !UNIT_TEXT.test(cell.text)) break;
		parts.push(...row.map((other) => other.text));
	}
	const unique = parts.filter((part, index) => parts.indexOf(part) === index);
	let titleRows = 0;
	for (let count = 0; count < parts.length; titleRows++) count += (rows[titleRows] as ParsedCell[]).length;
	return { title: unique.length === 0 ? undefined : unique.join(" "), titleRows };
}

type Cells = readonly (readonly (SheetCell | undefined)[])[];

function headerRowCount(rows: readonly ParsedCell[][], cells: Cells, grid: SheetGrid, start: number): number {
	const first = rows[start];
	if (first === undefined || first.some((cell) => cell.text.length > MAX_HEADER_CELL_CHARS)) return 0;
	let count = start;
	while (count < rows.length && isHeaderOnly(rows[count] as ParsedCell[])) count++;
	if (count === start && start > 0 && count < rows.length - 1 && isColumnNameRow(first, cells, start)) count++;
	const unmerged = first.every((cell) => cell.rowspan === 1);
	if (count === start && !unmerged) count = start + detectDocumentHeaderRows(grid, start);
	if (count === start || isFormRow(rows, cells, start)) return 0;
	count = spannedHeaderEnd(grid, start, count);
	if (count === start) return 0;
	if (count === start + 1 && dividesBlankCorner(rows, cells, start)) count++;
	const symbolRow = cells.findIndex((row, index) => index >= count && symbolCount(row) >= 2);
	let extra = 0;
	while (
		extra < MAX_EXTRA_HEADER_ROWS &&
		count < symbolRow &&
		isTextRow(cells[count] ?? []) &&
		continuesFirstLabel(cells[count - 1]?.[0]?.text, cells[count]?.[0]?.text)
	) {
		count++;
		extra++;
	}
	const firstDataRow = rows.findIndex(
		(row, index) =>
			index >= start &&
			index < count &&
			(row.some((cell) => cell.text.length > MAX_HEADER_CELL_CHARS) || isDataRow(row, index, cells)),
	);
	if (firstDataRow === -1) return count - start;
	return spannedHeaderEnd(grid, start, firstDataRow) === firstDataRow ? firstDataRow - start : 0;
}

function continuesFirstLabel(above: string | undefined, below: string | undefined): boolean {
	return above === "" || below === "" || (above !== undefined && above === below);
}

function dividesBlankCorner(rows: readonly ParsedCell[][], cells: Cells, start: number): boolean {
	const [corner, ...groups] = rows[start] as ParsedCell[];
	const next = rows[start + 1] ?? [];
	return (
		corner !== undefined &&
		start + 2 < rows.length &&
		(next[0]?.text === "" || (corner.text === "" && COLUMN_WORD.test(compactText(next[0]?.text ?? "")))) &&
		next.length > groups.length + 1 &&
		groups.some((group) => group.colspan > 1) &&
		isTextRow(cells[start + 1] ?? [])
	);
}

function isFieldName(text: string): boolean {
	const compact = compactText(text).replace(/[(（][^()（）]*[)）]$/u, "");
	return compact.length <= MAX_LABEL_CHARS && LABEL_WORD.test(compact);
}

function isLabelWord(text: string): boolean {
	return isFieldName(text) || YEAR_LABEL.test(compactText(text));
}

function isColumnNameRow(row: readonly ParsedCell[], cells: Cells, start: number): boolean {
	const texts = row.map((cell) => cell.text);
	const short = texts.every(
		(text) => text !== "" && text.length <= MAX_LABEL_CHARS && (cellKind(text) === "text" || PERIOD_LABEL.test(text)),
	);
	if (texts.length < 2 || !short || new Set(texts).size !== texts.length) return false;
	if (texts.some((text) => COLUMN_WORD.test(compactText(text)) || compactText(text) === "비고")) return true;
	const named = texts.filter(isLabelWord).length;
	if (named * 2 >= texts.length && (texts.length > 2 || named === 2)) return true;
	return texts.length > 2 && texts.slice(1).every((_, index) => isQuantityColumn(cells, start, index + 1));
}

function isQuantity(text: string): boolean {
	const kind = cellKind(text);
	return kind === "number" || kind === "symbol" || QUANTITY.test(text);
}

function isQuantityColumn(cells: Cells, start: number, col: number): boolean {
	const label = cells[start]?.[col]?.text;
	if (label !== undefined && isQuantity(label) && !PERIOD_LABEL.test(label)) return false;
	const values = cells.slice(start + 1).flatMap((row) => {
		const text = row[col]?.text ?? "";
		return text === "" ? [] : [text];
	});
	const quantities = values.filter((text) => isQuantity(text) && !PERIOD_LABEL.test(text));
	return quantities.length * 2 > values.length;
}

interface PlacedCell extends SheetMerge {
	readonly text: string;
}

function placedCells(grid: SheetGrid, start: number, end: number): PlacedCell[] {
	const merges = new Map((grid.merges ?? []).map((merge) => [`${merge.top}:${merge.left}`, merge]));
	return grid.rows.slice(start, end).flatMap((row, index) =>
		(row ?? []).flatMap((cell, left) => {
			if (cell === undefined) return [];
			const top = start + index;
			const area = merges.get(`${top}:${left}`) ?? { top, left, bottom: top, right: left };
			return [{ ...area, text: cell.text }];
		}),
	);
}

function spannedHeaderEnd(grid: SheetGrid, start: number, count: number): number {
	let end = count;
	let cells = placedCells(grid, start, end);
	for (;;) {
		const reach = cells.reduce((max, cell) => Math.max(max, cell.bottom + 1), end);
		if (reach === end) break;
		if (reach - start > MAX_HEADER_ROWS || reach >= grid.rows.length) return start;
		end = reach;
		cells = placedCells(grid, start, end);
	}
	if (end === count) return count;
	const groups = cells.filter((cell) => cell.bottom < end - 1 && cell.text !== "");
	const below = (group: PlacedCell) =>
		cells.filter((cell) => cell.top === group.bottom + 1 && cell.left >= group.left && cell.right <= group.right);
	const hasDivided = groups.some((group) => below(group).length > 1);
	const readable = groups.every((group) => {
		const children = below(group);
		if (children.length > 1) return true;
		const child = children[0]?.text ?? "";
		if (SUB_LABEL.test(child) || YEAR_LABEL.test(child) || YEAR_LABEL.test(group.text)) return true;
		if (group.right > group.left || !hasDivided) return false;
		return !isLabelWord(child) || !isLabelWord(group.text);
	});
	return groups.length > 0 && readable ? end : start;
}

function compactText(text: string): string {
	return text.replace(/\s+/g, "");
}

function isFormRow(rows: readonly ParsedCell[][], cells: Cells, start: number): boolean {
	const row = rows[start] as ParsedCell[];
	const label = compactText(row[0]?.text ?? "");
	if (row.length % 2 !== 0 || label === "" || row.some((cell) => cell.rowspan > 1)) return false;
	if (COLUMN_WORD.test(label)) return false;
	const below = rows
		.slice(start + 1)
		.filter((other, index) => other.length > 1 && cells[start + 1 + index]?.[0]?.text);
	const mostlyNames = isMostRows(below, (other) => isFieldName((other[0] as ParsedCell).text));
	return row.length === 2
		? isPairForm(row, below, mostlyNames, cells, start)
		: isWideForm(row, below, mostlyNames, cells, start);
}

function isMostRows(
	rows: readonly (readonly ParsedCell[])[],
	matches: (row: readonly ParsedCell[]) => boolean,
): boolean {
	const count = rows.filter(matches).length;
	return count * 2 >= rows.length;
}

function isPairForm(
	row: readonly ParsedCell[],
	below: readonly (readonly ParsedCell[])[],
	mostlyNames: boolean,
	cells: Cells,
	start: number,
): boolean {
	const [label, value] = row as [ParsedCell, ParsedCell];
	if (isFieldName(value.text) && !mostlyNames) return false;
	if (label.colspan === 1 && value.colspan === 1) {
		if (GROUP_LABEL.test(compactText(label.text))) return false;
		return isFieldName(label.text) && (mostlyNames || value.text.length > MAX_LABEL_CHARS);
	}
	if (isMostRows(below, (other) => other.length === 2 && other[0]?.colspan === label.colspan)) return true;
	if (label.colspan > 1) return mostlyNames;
	const pairs = value.colspan === 3;
	return (mostlyNames || pairs) && !isQuantityColumn(cells, start, 1);
}

function isWideForm(
	row: readonly ParsedCell[],
	below: readonly (readonly ParsedCell[])[],
	mostlyNames: boolean,
	cells: Cells,
	start: number,
): boolean {
	const texts = row.map((cell) => cell.text);
	if (GROUP_LABEL.test(compactText(texts[0] as string)) || isQuantityColumn(cells, start, 2)) return false;
	if (new Set(texts.slice(1).map((text) => text.at(-1))).size === 1) return false;
	const keys = texts.filter((_, col) => col % 2 === 0);
	const values = texts.filter((_, col) => col % 2 === 1);
	const namedKeys = keys.filter(isFieldName).length;
	const namedValues = values.filter(isFieldName).length;
	if (namedValues * 2 > values.length) return false;
	const holds = (col: number, role: string) => cells.some((other) => compactText(other[col]?.text ?? "") === role);
	if (row.some((_, col) => col % 2 === 0 && holds(col, "책임자") && holds(col, "담당자"))) return true;
	const isNamed = (other: readonly ParsedCell[], cell: number) => isFieldName(other[cell]?.text ?? "");
	const namesInside =
		below.every((other) => isNamed(other, 0)) || below.some((other) => isNamed(other, other.length === 2 ? 0 : 2));
	if (namedKeys === keys.length && mostlyNames && namesInside) return true;
	const isValue = (text: string) => VALUE_TEXT.test(text) && !PERIOD_LABEL.test(text);
	if (namedKeys > 0 && values.some(isValue) && !keys.some(isValue)) return true;
	const isPair = (other: readonly ParsedCell[]) => other.length === 2;
	return isMostRows(below, isPair) && (below.every(isPair) || (namedKeys > 0 && namedValues === 0));
}

function isDataRow(row: readonly ParsedCell[], index: number, cells: Cells): boolean {
	const below = cells.slice(index + 1);
	if ((cells[index] ?? []).some((cell, col) => cell !== undefined && isContact(cell.text, below, col))) return true;
	if (COLUMN_WORD.test(compactText(row[0]?.text ?? "")) || isAmountScale(row)) return false;
	if (hasLabeledDate(row)) return true;
	return (cells[index] ?? []).some((cell, col) => {
		if (cell === undefined) return false;
		const values = below.map((other) => other[col]?.text ?? "");
		if (CONTACT_ROLE.test(compactText(cell.text)))
			return values.some(
				(text) => compactText(text) !== compactText(cell.text) && CONTACT_ROLE.test(compactText(text)),
			);
		if (!AMOUNT.test(cell.text)) return false;
		return values.some((text) => (PERCENT.test(cell.text) ? PERCENT.test(text) : cellKind(text) === "number"));
	});
}

function isContact(text: string, below: Cells, col: number): boolean {
	const holds = (value: string) =>
		!YEAR_RANGE.test(value) && (PHONE.test(value) || EMAIL.test(value) || URL_TEXT.test(value));
	if (!holds(text)) return false;
	return !/^[가-힣A-Za-z\s]+[(（][^()（）]*[)）]$/u.test(text) || below.some((row) => holds(row[col]?.text ?? ""));
}

function isAmountScale(row: readonly ParsedCell[]): boolean {
	const [label, ...amounts] = row;
	const sizes = amounts.map((cell) => Number.parseInt(cell.text.replace(/,/g, ""), 10));
	return (
		label !== undefined &&
		amounts.length > 1 &&
		isLabelWord(label.text) &&
		amounts.every((cell) => ROUND_AMOUNT.test(cell.text)) &&
		sizes.every((size, index) => index === 0 || size > (sizes[index - 1] as number))
	);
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
	const longTitle =
		title !== undefined &&
		(title.length > MAX_CAPTION_LINE_CHARS || NOTE_LEAD.test(title) || SOURCE_LEAD.test(title));
	const joined = [captionLine, longTitle ? undefined : title].filter((part) => part !== undefined).join(" · ");
	const caption = joined.length > MAX_CAPTION_CHARS ? (longTitle ? undefined : title) : joined;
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
	const items = rows.flatMap((row) => row.lines.flatMap((line) => line.slice(row.captionPrefixLength).split(" | ")));
	const used = new Set(items.flatMap((item) => item.slice(0, Math.max(0, item.indexOf(": "))).split(" > ")));
	const isUsed = (text: string) =>
		used.has(text) || (text.includes(": ") && items.some((item) => item.includes(`${text}: `)));
	const labels = grid.rows.slice(titleRows, headerRows).flatMap((row) => row ?? []);
	if (labels.every((cell) => cell === undefined || cell.text === "" || isUsed(cell.text))) return [];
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
	for (let line = tableStart - 1; line >= 0 && line >= tableStart - MAX_CAPTION_DISTANCE; line--) {
		const text = (lines[line] as string).trim();
		if (text === "") continue;
		if (TABLE_END.test(text) || text.startsWith("|")) return undefined;
		const body = text
			.replace(/^#{1,6}\s+/, "")
			.replace(/^[-•]\s+/, "")
			.replace(BOLD_LINE, "$1");
		if (body.length > MAX_CAPTION_LINE_CHARS * 2) return undefined;
		if (UNIT_TEXT.test(body)) continue;
		if (body.startsWith("<") && !TITLE_BRACKET.test(body)) return undefined;
		if (!isTitleLine(body, HEADING.test(text))) return undefined;
		const caption = body
			.replace(/\\([\\`*_{}[\]()#+\-.!~|<>])/g, "$1")
			.replace(/\[/g, "(")
			.replace(/\]/g, ")")
			.trim();
		return caption === "" || caption.length > MAX_CAPTION_LINE_CHARS ? undefined : caption;
	}
	return undefined;
}

function isTitleLine(body: string, heading: boolean): boolean {
	if (NOTE_LEAD.test(body) || SOURCE_LEAD.test(body) || LOWERCASE_LEAD.test(body)) return false;
	if (heading) return true;
	const ending = body.replace(/\s*(?:[:：!]|(?<![은는])\?)$/u, "");
	return !(SENTENCE_END.test(ending) || STATEMENT.test(body) || NOT_A_TITLE.test(body) || PHONE.test(body));
}
