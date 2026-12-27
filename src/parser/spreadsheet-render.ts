export type CellKind = "text" | "number" | "date" | "boolean" | "error" | "formula" | "symbol";

export interface SheetCell {
	readonly text: string;
	readonly kind: CellKind;
	readonly comment?: string;
}

export interface SheetMerge {
	readonly top: number;
	readonly left: number;
	readonly bottom: number;
	readonly right: number;
}

export interface SheetGrid {
	readonly name: string;
	readonly hidden?: boolean;
	readonly rows: readonly (readonly (SheetCell | undefined)[] | undefined)[];
	readonly merges?: readonly SheetMerge[];
}

export const MAX_LINE_TOKENS = 768;
export const MAX_HEADER_TOKENS = 256;

const MIN_VALUE_TOKENS = 16;
const MIN_HEADER_DATA_ROWS = 3;
const MIN_TYPED_SHARE = 0.8;
const MAX_COLUMNS = 16_384;
const MAX_HEADER_CELL_CHARS = 60;
export const MAX_CAPTION_CHARS = 120;
const MAX_CAPTION_BLOCK_ROWS = 3;
const MAX_CAPTION_GAP_ROWS = 2;
const COLUMN_STRIDE = 1 << 20;
const NUMBER_TEXT =
	/^[-+]?[₩$€£¥]?\s?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s?(?:%|원|천원|만원|백만원|억원)?$|^[-+]?\.\d+%?$/;
const DATE_TEXT = /^\d{4}[-./]\d{1,2}(?:[-./]\d{1,2})?\.?$/;
const YEAR_TEXT = /^(?:19|20)\d{2}$/;

function tokenWeight(text: string): number {
	let tokens = 0;
	for (let i = 0; i < text.length; i++) {
		const code = text.charCodeAt(i);
		if (code < 0x80) tokens += 0.5;
		else if (code < 0x800) tokens += 1;
		else {
			tokens += 2;
			if (code >= 0xd800 && code <= 0xdbff && i + 1 < text.length) {
				const next = text.charCodeAt(i + 1);
				if (next >= 0xdc00 && next <= 0xdfff) i++;
			}
		}
	}
	return tokens;
}

export function estimateLineTokens(text: string): number {
	return Math.ceil(tokenWeight(text));
}

export function classifyText(text: string): CellKind {
	const trimmed = text.trim();
	if (NUMBER_TEXT.test(trimmed)) return "number";
	if (DATE_TEXT.test(trimmed)) return "date";
	return "text";
}

export function renderWorkbook(sheets: readonly SheetGrid[]): string {
	return sheets.map(renderSheet).join("\n\n");
}

const ITEM_SEPARATOR_TOKENS = tokenWeight(" | ");
const TABLE_OPEN_TOKENS = tokenWeight("| ");
const TABLE_SEP_TOKENS = tokenWeight(" | ");
const TABLE_CLOSE_TOKENS = tokenWeight(" |");
const ROW_HEADER_TOKENS = tokenWeight("Row");
const SEP_OPEN_TOKENS = tokenWeight("|");
const SEP_CELL_TOKENS = tokenWeight("---|");

export interface DocumentTableOptions {
	readonly caption?: string;
	readonly titleRows?: number;
	readonly headerRows?: number;
}

export interface RenderedTableRow {
	readonly row: number;
	readonly lines: readonly string[];
	readonly captionPrefixLength: number;
}

interface LabeledItem {
	readonly col: number;
	readonly label?: string;
	readonly value: string;
}

const MAX_FILL_DOWN_CHARS = 40;

export function detectDocumentHeaderRows(grid: SheetGrid, firstRow: number): number {
	const view = new SheetView(grid);
	if (view.rowCount <= firstRow || view.colCount === 0) return 0;
	const band: Band = { top: firstRow, bottom: view.rowCount - 1, left: 0, right: view.colCount - 1 };
	return detectHeader(view, band, range(band.top, band.bottom))?.headerRows ?? 0;
}

export function renderDocumentTable(grid: SheetGrid, options: DocumentTableOptions = {}): RenderedTableRow[] {
	const view = new SheetView(grid);
	const titleRows = options.titleRows ?? 0;
	if (view.rowCount <= titleRows || view.colCount === 0) return [];
	const band: Band = { top: titleRows, bottom: view.rowCount - 1, left: 0, right: view.colCount - 1 };
	const rows = range(band.top, band.bottom);
	const headerRows = Math.min(options.headerRows ?? 0, rows.length);
	const labels = headerRows > 0 ? stackedLabels(view, band, rows.slice(0, headerRows)) : undefined;
	const dataRows = rows.slice(headerRows);
	const firstDataRow = dataRows[0];
	if (firstDataRow === undefined) return [];
	const caption = options.caption === undefined ? "" : clean(options.caption);
	const shown = caption.length > MAX_CAPTION_CHARS ? `${caption.slice(0, MAX_CAPTION_CHARS - 1)}…` : caption;
	const prefix = shown === "" ? "" : `[${shown}] `;
	return dataRows
		.map((row) => ({
			row,
			lines: renderDocumentRow(view, band, row, firstDataRow, labels, prefix),
			captionPrefixLength: prefix.length,
		}))
		.filter((rendered) => rendered.lines.length > 0);
}

function stackedLabels(view: SheetView, band: Band, headerRows: readonly number[]): Map<number, string> {
	const labels = new Map<number, string>();
	for (let col = band.left; col <= band.right; col++) {
		const parts: string[] = [];
		for (const row of headerRows) {
			const label = labelAt(view, row, col);
			if (label !== "" && parts.at(-1) !== label) parts.push(label);
		}
		if (parts.length > 0) labels.set(col, parts.join(" > "));
	}
	return labels;
}

function renderDocumentRow(
	view: SheetView,
	band: Band,
	row: number,
	firstDataRow: number,
	labels: ReadonlyMap<number, string> | undefined,
	prefix: string,
): string[] {
	const items: LabeledItem[] = [];
	let spanning: number | undefined;
	for (let col = band.left; col <= band.right; col++) {
		const resolved = view.resolve(row, col);
		if (resolved === undefined || resolved.col !== col) continue;
		let value = clean(resolved.cell.text);
		if (resolved.row !== row) {
			if (resolved.row < firstDataRow || !fillsDown(resolved.merge)) continue;
			if (value.length > MAX_FILL_DOWN_CHARS) {
				if (col !== band.left) continue;
				value = `${value.slice(0, MAX_FILL_DOWN_CHARS - 1)}…`;
			}
		}
		if (resolved.merge !== undefined && resolved.merge.right > resolved.merge.left) spanning = col;
		const label = labels?.get(col);
		const previous = items.at(-1);
		if (label !== undefined && previous?.label === label) {
			items[items.length - 1] = { ...previous, value: `${previous.value} > ${value}` };
			continue;
		}
		items.push(label === undefined ? { col, value } : { col, label, value });
	}
	if (items.length === 0) return [];
	const [only] = items;
	if (items.length === 1 && only !== undefined && only.col === spanning)
		items[0] = { col: only.col, value: only.value };
	const whole = prefix + items.map(labeledText).join(" | ");
	if (estimateLineTokens(whole) <= MAX_LINE_TOKENS) return [whole];
	return splitDocumentRow(items, prefix);
}

function labeledText(item: LabeledItem): string {
	return item.label === undefined ? item.value : `${item.label}: ${item.value}`;
}

function splitDocumentRow(items: readonly LabeledItem[], prefix: string): string[] {
	const [key] = items as [LabeledItem, ...LabeledItem[]];
	const shortKey =
		key.value.length > MAX_FILL_DOWN_CHARS ? `${key.value.slice(0, MAX_FILL_DOWN_CHARS - 1)}…` : key.value;
	const keyHead = `${labeledText({ ...key, value: shortKey })} | `;
	const lines: string[] = [];
	let piece: LabeledItem[] = [];
	const render = (parts: readonly LabeledItem[]) =>
		prefix + (lines.length === 0 || parts[0]?.col === key.col ? "" : keyHead) + parts.map(labeledText).join(" | ");
	for (const item of items) {
		const overhead = tokenWeight(`${prefix}${keyHead}${item.label ?? ""}: `);
		const budget = Math.max(MIN_VALUE_TOKENS, MAX_LINE_TOKENS - overhead);
		for (const value of splitValue(item.value, budget)) {
			const part = { ...item, value };
			if (piece.length > 0 && estimateLineTokens(render([...piece, part])) > MAX_LINE_TOKENS) {
				lines.push(render(piece));
				piece = [];
			}
			piece.push(part);
		}
	}
	if (piece.length > 0) lines.push(render(piece));
	return lines;
}

interface Resolved {
	readonly cell: SheetCell;
	readonly row: number;
	readonly col: number;
	readonly merge: SheetMerge | undefined;
}

interface Band {
	readonly top: number;
	readonly bottom: number;
	readonly left: number;
	readonly right: number;
}

interface Header {
	readonly labels: ReadonlyMap<number, string>;
	readonly typedColumns: readonly number[];
}

interface TableContext {
	readonly band: Band;
	readonly header: Header;
	readonly captions: readonly string[];
}

interface Item {
	readonly col: number;
	readonly value: string;
}

interface TableColumn {
	readonly col: number;
	readonly label: string;
	readonly labelWeight: number;
}

class SheetView {
	readonly rowCount: number;
	readonly colCount: number;
	readonly hasMerges: boolean;
	readonly #grid: SheetGrid;
	readonly #merges = new Map<number, SheetMerge>();

	constructor(grid: SheetGrid) {
		this.#grid = grid;
		this.rowCount = grid.rows.length;
		let widest = 0;
		for (let r = 0; r < grid.rows.length; r++) {
			const len = grid.rows[r]?.length ?? 0;
			if (len > widest) widest = len;
		}
		const merges = (grid.merges ?? []).filter((merge) => merge.top < this.rowCount && merge.left < widest);
		this.colCount = merges.reduce((max, merge) => Math.max(max, Math.min(merge.right, MAX_COLUMNS - 1) + 1), widest);
		for (const merge of merges) {
			const bottom = Math.min(merge.bottom, this.rowCount - 1);
			const right = Math.min(merge.right, this.colCount - 1);
			for (let row = merge.top; row <= bottom; row++) {
				for (let col = merge.left; col <= right; col++) this.#merges.set(row * COLUMN_STRIDE + col, merge);
			}
		}
		this.hasMerges = this.#merges.size > 0;
	}

	rowLength(row: number): number {
		return this.hasMerges ? this.colCount : (this.#grid.rows[row]?.length ?? 0);
	}

	hasValue(row: number, col: number): boolean {
		if (!this.hasMerges) {
			const cell = this.#grid.rows[row]?.[col];
			return cell !== undefined && clean(cell.text) !== "";
		}
		const merge = this.#merges.get(row * COLUMN_STRIDE + col);
		const anchorRow = merge?.top ?? row;
		const anchorCol = merge?.left ?? col;
		const cell = this.#grid.rows[anchorRow]?.[anchorCol];
		return cell !== undefined && clean(cell.text) !== "";
	}

	cellKindAt(row: number, col: number): CellKind | undefined {
		if (!this.hasMerges) {
			const cell = this.#grid.rows[row]?.[col];
			return cell !== undefined && clean(cell.text) !== "" ? cell.kind : undefined;
		}
		const merge = this.#merges.get(row * COLUMN_STRIDE + col);
		const anchorCol = merge?.left ?? col;
		if (anchorCol !== col) return undefined;
		const anchorRow = merge?.top ?? row;
		const cell = this.#grid.rows[anchorRow]?.[anchorCol];
		return cell !== undefined && clean(cell.text) !== "" ? cell.kind : undefined;
	}

	cellValue(row: number, col: number, firstDataRow: number): string | undefined {
		if (!this.hasMerges) {
			const cell = this.#grid.rows[row]?.[col];
			if (cell === undefined) return undefined;
			const text = clean(cell.text);
			if (text === "") return undefined;
			const comment = cell.comment !== undefined ? clean(cell.comment) : "";
			return comment === "" ? text : `${text} (comment: ${comment})`;
		}
		const merge = this.#merges.get(row * COLUMN_STRIDE + col);
		const anchorCol = merge?.left ?? col;
		if (anchorCol !== col) return undefined;
		const anchorRow = merge?.top ?? row;
		if (anchorRow !== row && (anchorRow < firstDataRow || !fillsDown(merge))) return undefined;
		const cell = this.#grid.rows[anchorRow]?.[anchorCol];
		if (cell === undefined) return undefined;
		const text = clean(cell.text);
		if (text === "") return undefined;
		const comment = anchorRow === row && cell.comment !== undefined ? clean(cell.comment) : "";
		return comment === "" ? text : `${text} (comment: ${comment})`;
	}

	resolve(row: number, col: number): Resolved | undefined {
		const merge = this.hasMerges ? this.#merges.get(row * COLUMN_STRIDE + col) : undefined;
		const anchorRow = merge?.top ?? row;
		const anchorCol = merge?.left ?? col;
		const cell = this.#grid.rows[anchorRow]?.[anchorCol];
		if (cell === undefined || clean(cell.text) === "") return undefined;
		return { cell, row: anchorRow, col: anchorCol, merge };
	}
}

export function renderSheet(grid: SheetGrid): string {
	const view = new SheetView(grid);
	const heading = `## ${grid.name}${grid.hidden === true ? " (hidden)" : ""}`;
	const blocks: string[] = [];
	let pendingCaptions: readonly string[] = [];
	let previous: TableContext | undefined;
	let lastCaptionHeading: string | undefined;
	const bands = findBands(view);
	for (const [index, band] of bands.entries()) {
		const rows = range(band.top, band.bottom);
		if (rows.every((row) => singleValue(view, row, band) !== undefined)) {
			const next = bands[index + 1];
			const captionsNext =
				next !== undefined &&
				rows.length <= MAX_CAPTION_BLOCK_ROWS &&
				next.top - band.bottom - 1 <= MAX_CAPTION_GAP_ROWS &&
				!range(next.top, next.bottom).every((row) => singleValue(view, row, next) !== undefined);
			if (captionsNext) {
				pendingCaptions = rows.map((row) => singleValue(view, row, band) as string);
				continue;
			}
			blocks.push(
				rows
					.flatMap((row) => {
						const prefix = `[${grid.name}!${cellRange(band.left, band.right, row)}] `;
						const value = singleValue(view, row, band) as string;
						return splitValue(value, MAX_LINE_TOKENS - tokenWeight(prefix)).map((part) => prefix + part);
					})
					.join("\n"),
			);
			lastCaptionHeading = undefined;
			continue;
		}
		let start = 0;
		const ownCaptions: string[] = [];
		while (start < rows.length && singleValue(view, rows[start] as number, band) !== undefined) {
			ownCaptions.push(singleValue(view, rows[start] as number, band) as string);
			start++;
		}
		const body = rows.slice(start);
		let captions = [...pendingCaptions, ...ownCaptions];
		pendingCaptions = [];
		const detected = detectHeader(view, band, body);
		let header = detected?.header;
		let dataRows = detected === undefined ? body : body.slice(detected.headerRows);
		let continued = false;
		if (header === undefined && previous !== undefined && continuesTable(view, band, body, previous)) {
			header = previous.header;
			dataRows = body;
			continued = true;
			if (captions.length === 0) captions = [...previous.captions];
		}
		const renderedBlocks =
			header === undefined
				? renderHeaderlessBlock(grid.name, view, band, dataRows)
				: renderTableBlocks(view, band, dataRows, header);
		if (renderedBlocks.length > 0) {
			const section = captionHeading(captions);
			if (section !== undefined && !(continued && section === lastCaptionHeading)) blocks.push(section);
			lastCaptionHeading = section;
			blocks.push(...renderedBlocks);
			if (header !== undefined) {
				previous = { band: continued ? (previous as TableContext).band : band, header, captions };
			}
		}
	}
	return [heading, ...blocks].join("\n\n");
}

function findBands(view: SheetView): Band[] {
	const bands: Band[] = [];
	let current: { top: number; bottom: number; left: number; right: number } | undefined;
	for (let row = 0; row < view.rowCount; row++) {
		let left = Number.POSITIVE_INFINITY;
		let right = Number.NEGATIVE_INFINITY;
		const limit = view.rowLength(row);
		for (let col = 0; col < limit; col++) {
			if (!view.hasValue(row, col)) continue;
			if (col < left) left = col;
			if (col > right) right = col;
		}
		if (right < left) {
			if (current !== undefined) bands.push(current);
			current = undefined;
			continue;
		}
		if (current === undefined) current = { top: row, bottom: row, left, right };
		else {
			current.bottom = row;
			if (left < current.left) current.left = left;
			if (right > current.right) current.right = right;
		}
	}
	if (current !== undefined) bands.push(current);
	return bands;
}

function rowValues(view: SheetView, row: number, band: Band): Resolved[] {
	const values: Resolved[] = [];
	const seen = new Set<number>();
	for (let col = band.left; col <= band.right; col++) {
		const resolved = view.resolve(row, col);
		if (resolved === undefined) continue;
		const key = resolved.row * COLUMN_STRIDE + resolved.col;
		if (seen.has(key)) continue;
		seen.add(key);
		values.push(resolved);
	}
	return values;
}

function singleValue(view: SheetView, row: number, band: Band): string | undefined {
	const values = rowValues(view, row, band);
	return values.length === 1 ? clean((values[0] as Resolved).cell.text) : undefined;
}

function detectHeader(
	view: SheetView,
	band: Band,
	body: readonly number[],
): { readonly header: Header; readonly headerRows: number } | undefined {
	const [first, second] = body;
	if (first === undefined) return undefined;
	const firstValues = rowValues(view, first, band);
	if (firstValues.length < 2 || !firstValues.every((value) => headerLike(value.cell))) return undefined;

	const grouped = firstValues.some(
		(value) => value.row === first && value.merge !== undefined && value.merge.right > value.merge.left,
	);
	if (grouped && second !== undefined && body.length >= 3) {
		const childValues = rowValues(view, second, band).filter((value) => value.row === second);
		if (childValues.length >= 2 && childValues.every((value) => headerLike(value.cell))) {
			const labels = new Map<number, string>();
			for (let col = band.left; col <= band.right; col++) {
				const parent = labelAt(view, first, col);
				const child = labelAt(view, second, col);
				const label = child !== "" && child !== parent ? (parent === "" ? child : `${parent} > ${child}`) : parent;
				if (label !== "") labels.set(col, label);
			}
			const data = body.slice(2);
			return { header: { labels, typedColumns: typedColumns(view, band, data, MIN_TYPED_SHARE, 1) }, headerRows: 2 };
		}
	}

	const data = body.slice(1);
	if (data.length < MIN_HEADER_DATA_ROWS) return undefined;
	const typed = typedColumns(view, band, data, MIN_TYPED_SHARE, MIN_HEADER_DATA_ROWS);
	if (typed.length === 0) return undefined;
	const labels = new Map<number, string>();
	for (let col = band.left; col <= band.right; col++) {
		const label = labelAt(view, first, col);
		if (label !== "") labels.set(col, label);
	}
	return { header: { labels, typedColumns: typed }, headerRows: 1 };
}

function headerLike(cell: SheetCell): boolean {
	const text = clean(cell.text);
	if (cell.kind === "number") return YEAR_TEXT.test(text);
	return cell.kind === "text" && text.length <= MAX_HEADER_CELL_CHARS;
}

function labelAt(view: SheetView, row: number, col: number): string {
	const resolved = view.resolve(row, col);
	return resolved === undefined ? "" : clean(resolved.cell.text);
}

function typedColumns(view: SheetView, band: Band, rows: readonly number[], share: number, minimum: number): number[] {
	const columns: number[] = [];
	for (let col = band.left; col <= band.right; col++) {
		let filled = 0;
		let typed = 0;
		for (let i = 0; i < rows.length; i++) {
			const kind = view.cellKindAt(rows[i] as number, col);
			if (kind === undefined) continue;
			filled++;
			if (kind !== "text") typed++;
		}
		if (filled >= minimum && typed / filled >= share) columns.push(col);
	}
	return columns;
}

function continuesTable(view: SheetView, band: Band, body: readonly number[], previous: TableContext): boolean {
	if (band.left < previous.band.left || band.right > previous.band.right) return false;
	const columns = previous.header.typedColumns.filter((col) => col >= band.left && col <= band.right);
	if (columns.length === 0) return false;
	const typed = typedColumns(view, band, body, MIN_TYPED_SHARE, 1);
	return columns.every((col) => typed.includes(col));
}

function readCellValue(view: SheetView, row: number, col: number, firstDataRow: number): string | undefined {
	return view.cellValue(row, col, firstDataRow);
}

function renderTableBlocks(view: SheetView, band: Band, dataRows: readonly number[], header: Header): string[] {
	const firstDataRow = dataRows[0];
	if (firstDataRow === undefined) return [];
	const rows: number[] = [];
	const populated = new Uint8Array(band.right - band.left + 1);
	for (let i = 0; i < dataRows.length; i++) {
		const row = dataRows[i] as number;
		const limit = Math.min(band.right, view.rowLength(row) - 1);
		let hasAny = false;
		for (let col = band.left; col <= limit; col++) {
			if (view.cellValue(row, col, firstDataRow) === undefined) continue;
			populated[col - band.left] = 1;
			hasAny = true;
		}
		if (hasAny) rows.push(row);
	}
	if (rows.length === 0) return [];
	const columns: TableColumn[] = [];
	for (let col = band.left; col <= band.right; col++) {
		if (!header.labels.has(col) && populated[col - band.left] === 0) continue;
		const label = escapeCell(header.labels.get(col) ?? columnName(col));
		columns.push({ col, label, labelWeight: tokenWeight(label) });
	}
	if (columns.length === 0) return [];
	const slices = sliceTableColumns(columns, rows, view, firstDataRow);
	return slices.map((slice) => renderTableSlice(slice, rows, view, firstDataRow));
}

function sliceTableColumns(
	columns: readonly TableColumn[],
	rows: readonly number[],
	view: SheetView,
	firstDataRow: number,
): TableColumn[][] {
	const rowCount = rows.length;
	const rowBaseWeights = new Float64Array(rowCount);
	for (let r = 0; r < rowCount; r++) {
		rowBaseWeights[r] = TABLE_OPEN_TOKENS + tokenWeight(String((rows[r] as number) + 1)) + TABLE_CLOSE_TOKENS;
	}
	const fullHeaderWeight =
		TABLE_OPEN_TOKENS +
		ROW_HEADER_TOKENS +
		columns.reduce((sum, column) => sum + TABLE_SEP_TOKENS + column.labelWeight, 0) +
		TABLE_CLOSE_TOKENS;
	const fullSepWeight = SEP_OPEN_TOKENS + (1 + columns.length) * SEP_CELL_TOKENS;
	const headerFits = Math.ceil(fullHeaderWeight) + Math.ceil(fullSepWeight) <= MAX_HEADER_TOKENS;
	if (headerFits && columns.length <= 2) return [[...columns]];

	const keyCol = columns[0] as TableColumn;
	const keyCellWeights = new Float64Array(rowCount);
	let maxKeyRowWeight = 0;
	for (let r = 0; r < rowCount; r++) {
		const raw = view.cellValue(rows[r] as number, keyCol.col, firstDataRow);
		const weight = raw === undefined ? 0 : escapedTokenWeight(raw);
		keyCellWeights[r] = weight;
		const combined = (rowBaseWeights[r] as number) + TABLE_SEP_TOKENS + weight;
		if (combined > maxKeyRowWeight) maxKeyRowWeight = combined;
	}
	const keyHeaderWeight =
		TABLE_OPEN_TOKENS + ROW_HEADER_TOKENS + TABLE_SEP_TOKENS + keyCol.labelWeight + TABLE_CLOSE_TOKENS;
	const keySepWeight = SEP_OPEN_TOKENS + 2 * SEP_CELL_TOKENS;
	const repeatKey =
		columns.length > 1 &&
		Math.ceil(keyHeaderWeight) + Math.ceil(keySepWeight) + MIN_VALUE_TOKENS <= MAX_HEADER_TOKENS &&
		Math.ceil(maxKeyRowWeight) + TABLE_SEP_TOKENS + MIN_VALUE_TOKENS <= MAX_LINE_TOKENS;

	const fixedRowWeights = new Float64Array(rowCount);
	for (let r = 0; r < rowCount; r++) {
		fixedRowWeights[r] = repeatKey
			? (rowBaseWeights[r] as number) + TABLE_SEP_TOKENS + (keyCellWeights[r] as number)
			: (rowBaseWeights[r] as number);
	}

	const scratchWeights = new Float64Array(rowCount);
	const fillColumnPackWeights = (column: TableColumn): void => {
		const col = column.col;
		for (let r = 0; r < rowCount; r++) {
			const raw = view.cellValue(rows[r] as number, col, firstDataRow);
			if (raw === undefined) {
				scratchWeights[r] = 0;
				continue;
			}
			const weight = escapedTokenWeight(raw);
			const alone = (fixedRowWeights[r] as number) + TABLE_SEP_TOKENS + weight;
			scratchWeights[r] = Math.ceil(alone) > MAX_LINE_TOKENS ? MIN_VALUE_TOKENS : weight;
		}
	};

	const startColumns = repeatKey ? columns.slice(1) : columns;
	const baseHeaderWeight = repeatKey ? keyHeaderWeight : TABLE_OPEN_TOKENS + ROW_HEADER_TOKENS + TABLE_CLOSE_TOKENS;
	const baseColCount = repeatKey ? 2 : 1;

	const slices: TableColumn[][] = [];
	let currentSlice: TableColumn[] = repeatKey ? [keyCol] : [];
	let currentHeaderWeight = baseHeaderWeight;
	let currentColCount = baseColCount;
	const currentRowWeights = new Float64Array(fixedRowWeights);
	const minSliceSize = repeatKey ? 1 : 0;

	for (const column of startColumns) {
		fillColumnPackWeights(column);
		const nextHeaderWeight = currentHeaderWeight + TABLE_SEP_TOKENS + column.labelWeight;
		const nextSepWeight = SEP_OPEN_TOKENS + (currentColCount + 1) * SEP_CELL_TOKENS;
		const headerOk = Math.ceil(nextHeaderWeight) + Math.ceil(nextSepWeight) <= MAX_HEADER_TOKENS;
		let rowsOk = headerOk;
		if (rowsOk) {
			for (let r = 0; r < rowCount; r++) {
				if (
					Math.ceil((currentRowWeights[r] as number) + TABLE_SEP_TOKENS + (scratchWeights[r] as number)) >
					MAX_LINE_TOKENS
				) {
					rowsOk = false;
					break;
				}
			}
		}
		if (currentSlice.length > minSliceSize && !rowsOk) {
			slices.push(currentSlice);
			currentSlice = repeatKey ? [keyCol] : [];
			currentHeaderWeight = baseHeaderWeight;
			currentColCount = baseColCount;
			currentRowWeights.set(fixedRowWeights);
		}
		currentSlice.push(column);
		currentHeaderWeight += TABLE_SEP_TOKENS + column.labelWeight;
		currentColCount += 1;
		for (let r = 0; r < rowCount; r++) {
			currentRowWeights[r] = (currentRowWeights[r] as number) + TABLE_SEP_TOKENS + (scratchWeights[r] as number);
		}
	}
	if (currentSlice.length > minSliceSize) slices.push(currentSlice);
	return slices;
}

function renderTableSlice(
	slice: readonly TableColumn[],
	rows: readonly number[],
	view: SheetView,
	firstDataRow: number,
): string {
	const headerLine = formatTableRow(["Row", ...slice.map((column) => column.label)]);
	const separatorLine = formatSeparator(1 + slice.length);
	const outputLines: string[] = [headerLine, separatorLine];
	for (let r = 0; r < rows.length; r++) {
		const rendered = renderTableRow(slice, rows[r] as number, view, firstDataRow);
		for (let i = 0; i < rendered.length; i++) outputLines.push(rendered[i] as string);
	}
	return outputLines.join("\n");
}

function renderTableRow(slice: readonly TableColumn[], row: number, view: SheetView, firstDataRow: number): string[] {
	const rowNum = String(row + 1);
	const count = slice.length;
	const rawValues = new Array<string>(count);
	const escapedValues = new Array<string>(count);
	let wholeWeight = TABLE_OPEN_TOKENS + tokenWeight(rowNum) + TABLE_CLOSE_TOKENS;
	for (let i = 0; i < count; i++) {
		const raw = view.cellValue(row, (slice[i] as TableColumn).col, firstDataRow) ?? "";
		const escaped = escapeCell(raw);
		rawValues[i] = raw;
		escapedValues[i] = escaped;
		wholeWeight += TABLE_SEP_TOKENS + tokenWeight(escaped);
	}
	if (Math.ceil(wholeWeight) <= MAX_LINE_TOKENS) {
		return [`| ${rowNum} | ${escapedValues.join(" | ")} |`];
	}
	const emptyRowWeight = TABLE_OPEN_TOKENS + tokenWeight(rowNum) + count * TABLE_SEP_TOKENS + TABLE_CLOSE_TOKENS;
	const keyEscaped = escapedValues[0] ?? "";
	const keyWeight = tokenWeight(keyEscaped);
	const repeatFirst =
		count > 1 && keyEscaped !== "" && Math.ceil(emptyRowWeight + keyWeight + MIN_VALUE_TOKENS) <= MAX_LINE_TOKENS;

	const lines: string[] = [];
	let current = new Array<string>(count).fill("");
	let currentWeight = emptyRowWeight;
	let hasNonKeyContent = false;
	const keyPresent = keyEscaped !== "";

	const resetRow = () => {
		current = new Array<string>(count).fill("");
		currentWeight = emptyRowWeight;
		hasNonKeyContent = false;
		if (repeatFirst) {
			current[0] = keyEscaped;
			currentWeight += keyWeight;
		}
	};

	const flush = () => {
		if (!hasNonKeyContent) return;
		lines.push(formatTableRow([rowNum, ...current]));
		resetRow();
	};

	resetRow();
	for (let index = 0; index < count; index++) {
		const raw = rawValues[index] ?? "";
		const escaped = escapedValues[index] ?? "";
		if (escaped === "") continue;
		if (index === 0 && repeatFirst) continue;
		const weight = tokenWeight(escaped);
		if (Math.ceil(currentWeight + weight) <= MAX_LINE_TOKENS) {
			current[index] = escaped;
			currentWeight += weight;
			hasNonKeyContent = true;
			continue;
		}
		const freshWeight = emptyRowWeight + (repeatFirst ? keyWeight : 0);
		if (hasNonKeyContent && Math.ceil(freshWeight + weight) <= MAX_LINE_TOKENS) {
			flush();
			current[index] = escaped;
			currentWeight += weight;
			hasNonKeyContent = true;
			continue;
		}
		if (hasNonKeyContent) flush();
		const budget = Math.max(2, MAX_LINE_TOKENS - currentWeight);
		const parts = splitTableCell(raw, budget);
		for (let partIndex = 0; partIndex < parts.length; partIndex++) {
			const part = parts[partIndex] as string;
			current[index] = part;
			currentWeight += tokenWeight(part);
			hasNonKeyContent = true;
			if (partIndex < parts.length - 1) flush();
		}
	}
	if (hasNonKeyContent) flush();
	else if (lines.length === 0 && keyPresent) lines.push(formatTableRow([rowNum, ...current]));
	return lines;
}

function renderHeaderlessBlock(sheet: string, view: SheetView, band: Band, dataRows: readonly number[]): string[] {
	const firstDataRow = dataRows[0];
	if (firstDataRow === undefined) return [];
	const lines = dataRows.flatMap((row) => renderHeaderlessRow(sheet, view, band, row, firstDataRow));
	return lines.length > 0 ? [lines.join("\n")] : [];
}

function renderHeaderlessRow(sheet: string, view: SheetView, band: Band, row: number, firstDataRow: number): string[] {
	const items: Item[] = [];
	for (let col = band.left; col <= band.right; col++) {
		const value = readCellValue(view, row, col, firstDataRow);
		if (value === undefined) continue;
		items.push({ col, value });
	}
	if (items.length === 0) return [];
	const prefix = (left: number, right: number) => `[${sheet}!${cellRange(left, right, row)}] `;
	const whole = prefix(band.left, band.right) + items.map((item) => item.value).join(" | ");
	if (estimateLineTokens(whole) <= MAX_LINE_TOKENS) return [whole];
	return splitHeaderlessRow(items, prefix);
}

function splitHeaderlessRow(items: readonly Item[], prefix: (left: number, right: number) => string): string[] {
	const [key, ...rest] = items as [Item, ...Item[]];
	const keyHead = `${key.value} | `;
	const keyHeadTokens = tokenWeight(keyHead);
	const budget = (item: Item, head: string) => MAX_LINE_TOKENS - tokenWeight(prefix(item.col, item.col) + head);
	const repeatKey =
		rest.length > 0 &&
		rest.every((item) => {
			const available = budget(item, keyHead);
			return available >= MIN_VALUE_TOKENS || tokenWeight(item.value) <= available;
		});
	const lines: string[] = [];
	let piece: Item[] = [];
	let pieceBodyTokens = 0;
	const render = (parts: Item[]) => {
		const head = lines.length > 0 && repeatKey ? keyHead : "";
		return (
			prefix((parts[0] as Item).col, (parts.at(-1) as Item).col) + head + parts.map((part) => part.value).join(" | ")
		);
	};
	const flush = () => {
		if (piece.length === 0) return;
		lines.push(render(piece));
		piece = [];
		pieceBodyTokens = 0;
	};
	for (const item of items) {
		const available = budget(item, repeatKey && item !== key ? keyHead : "");
		for (const value of splitValue(item.value, available)) {
			const part = { ...item, value };
			const partTokens = tokenWeight(value);
			if (piece.length > 0) {
				const headTokens = lines.length > 0 && repeatKey ? keyHeadTokens : 0;
				const prefixTokens = tokenWeight(prefix((piece[0] as Item).col, part.col));
				if (
					Math.ceil(prefixTokens + headTokens + pieceBodyTokens + ITEM_SEPARATOR_TOKENS + partTokens) >
					MAX_LINE_TOKENS
				) {
					flush();
				}
			}
			pieceBodyTokens += (piece.length > 0 ? ITEM_SEPARATOR_TOKENS : 0) + partTokens;
			piece.push(part);
		}
	}
	flush();
	return lines;
}

function splitValue(value: string, budget: number): string[] {
	if (tokenWeight(value) <= budget) return [value];
	const parts: string[] = [];
	let current = "";
	let tokens = 0;
	for (const char of value) {
		const cost = tokenWeight(char);
		if (current !== "" && tokens + cost > budget) {
			parts.push(current);
			current = "";
			tokens = 0;
		}
		current += char;
		tokens += cost;
	}
	if (current !== "") parts.push(current);
	return parts;
}

function splitTableCell(raw: string, budget: number): string[] {
	const escaped = escapeCell(raw);
	if (tokenWeight(escaped) <= budget) return [escaped];
	const parts: string[] = [];
	let current = "";
	let tokens = 0;
	for (const char of raw) {
		const piece = char === "|" ? "\\|" : char;
		const cost = tokenWeight(piece);
		if (current !== "" && tokens + cost > budget) {
			parts.push(current);
			current = "";
			tokens = 0;
		}
		current += piece;
		tokens += cost;
	}
	if (current !== "") parts.push(current);
	return parts;
}

function escapeCell(text: string): string {
	return text.includes("|") ? text.replaceAll("|", "\\|") : text;
}

function escapedTokenWeight(text: string): number {
	let tokens = 0;
	for (let i = 0; i < text.length; i++) {
		const code = text.charCodeAt(i);
		if (code === 0x7c) tokens += 1;
		else if (code < 0x80) tokens += 0.5;
		else if (code < 0x800) tokens += 1;
		else {
			tokens += 2;
			if (code >= 0xd800 && code <= 0xdbff && i + 1 < text.length) {
				const next = text.charCodeAt(i + 1);
				if (next >= 0xdc00 && next <= 0xdfff) i++;
			}
		}
	}
	return tokens;
}

function formatTableRow(cells: readonly string[]): string {
	return `| ${cells.join(" | ")} |`;
}

function formatSeparator(columnCount: number): string {
	return `|${"---|".repeat(columnCount)}`;
}

function fillsDown(merge: SheetMerge | undefined): boolean {
	return merge !== undefined && merge.left === merge.right;
}

function captionHeading(captions: readonly string[]): string | undefined {
	if (captions.length === 0) return undefined;
	const joined = captions.join(" · ");
	const text = joined.length > MAX_CAPTION_CHARS ? `${joined.slice(0, MAX_CAPTION_CHARS - 1)}…` : joined;
	return `### ${text}`;
}

function isTrimOrControlCode(code: number): boolean {
	return (
		code <= 0x20 ||
		(code >= 0x7f && code <= 0xa0) ||
		code === 0x1680 ||
		(code >= 0x2000 && code <= 0x200a) ||
		code === 0x2028 ||
		code === 0x2029 ||
		code === 0x202f ||
		code === 0x205f ||
		code === 0x3000 ||
		code === 0xfeff
	);
}

function clean(text: string): string {
	const len = text.length;
	if (len === 0) return "";
	let dirty = isTrimOrControlCode(text.charCodeAt(0)) || isTrimOrControlCode(text.charCodeAt(len - 1));
	if (!dirty) {
		for (let i = 1; i < len - 1; i++) {
			const code = text.charCodeAt(i);
			if (code < 0x20 || (code >= 0x7f && code <= 0x9f)) {
				dirty = true;
				break;
			}
		}
	}
	if (!dirty) return text;
	return text
		.trim()
		.replace(/\s*(?:\r\n|\r|\n)\s*/g, " / ")
		.replace(/[\t\f\v]+/g, " ")
		.replace(/\p{Cc}/gu, "");
}

function cellRange(left: number, right: number, row: number): string {
	const start = `${columnName(left)}${row + 1}`;
	return left === right ? start : `${start}:${columnName(right)}${row + 1}`;
}

function columnName(col: number): string {
	let name = "";
	for (let rest = col + 1; rest > 0; rest = Math.floor((rest - 1) / 26)) {
		name = String.fromCharCode(65 + ((rest - 1) % 26)) + name;
	}
	return name;
}

function range(first: number, last: number): number[] {
	return Array.from({ length: last - first + 1 }, (_, index) => first + index);
}
