export interface PageSpan {
	readonly page: number;
	readonly lineStart: number;
	readonly lineEnd: number;
}

export type PageMode = "layout" | "section";

export interface ParsedPages {
	readonly mode: PageMode;
	readonly pageCount?: number;
	readonly spans: readonly PageSpan[];
}

export interface PageMarkdownInput {
	readonly page: number;
	readonly markdown: string;
}

function pageLines(markdown: string): string[] {
	const lines = markdown.split("\n");
	let start = 0;
	let end = lines.length;
	while (start < end && lines[start]?.trim() === "") start++;
	while (end > start && lines[end - 1]?.trim() === "") end--;
	return lines.slice(start, end);
}

const WHITESPACE = /\s/u;
const GFM_DELIMITER_CELL = /^:?-{3,}:?$/u;
const TABLE_INTERRUPT_LINE = /^(?:#{1,6}(?:\s|$)|>|`{3,}|~{3,})/u;

export function parseGfmPipeCells(row: string): string[] | undefined {
	const trimmed = row.trim();
	const pipePositions: number[] = [];
	let backslashes = 0;
	for (let index = 0; index < trimmed.length; index++) {
		const char = trimmed[index];
		if (char === "\\") {
			backslashes++;
			continue;
		}
		if (char === "|" && backslashes % 2 === 0) pipePositions.push(index);
		backslashes = 0;
	}
	if (pipePositions.length === 0) return undefined;

	const start = pipePositions[0] === 0 ? 1 : 0;
	const end = pipePositions[pipePositions.length - 1] === trimmed.length - 1 ? trimmed.length - 1 : trimmed.length;
	if (start > end) return undefined;
	const innerPipes = pipePositions.filter((pos) => pos >= start && pos < end);
	const cells: string[] = [];
	let cellStart = start;
	for (const pos of innerPipes) {
		cells.push(trimmed.slice(cellStart, pos).trim());
		cellStart = pos + 1;
	}
	cells.push(trimmed.slice(cellStart, end).trim());
	return cells.length > 0 ? cells : undefined;
}

export function isGfmTableRow(line: string): boolean {
	const trimmed = line.trim();
	if (trimmed.length === 0 || TABLE_INTERRUPT_LINE.test(trimmed)) return false;
	return parseGfmPipeCells(trimmed) !== undefined;
}

export function isGfmTableHeader(header: string, delimiter: string): boolean {
	const trimmedHeader = header.trim();
	const trimmedDelimiter = delimiter.trim();
	if (
		trimmedHeader.length === 0 ||
		trimmedDelimiter.length === 0 ||
		TABLE_INTERRUPT_LINE.test(trimmedHeader) ||
		TABLE_INTERRUPT_LINE.test(trimmedDelimiter)
	) {
		return false;
	}
	const headerCells = parseGfmPipeCells(trimmedHeader);
	const delimiterCells = parseGfmPipeCells(trimmedDelimiter);
	if (headerCells === undefined || delimiterCells === undefined) return false;
	if (headerCells.length !== delimiterCells.length) return false;
	return delimiterCells.every((cell) => GFM_DELIMITER_CELL.test(cell));
}

export function findEnclosingGfmTableHeader(lines: readonly string[], rowIndex: number): number | undefined {
	if (!isGfmTableRow(lines[rowIndex] ?? "")) return undefined;
	let scanStart = rowIndex;
	while (scanStart > 0 && isGfmTableRow(lines[scanStart - 1] ?? "")) {
		scanStart--;
	}
	for (let candidate = scanStart; candidate + 2 <= rowIndex; candidate++) {
		if (isGfmTableHeader(lines[candidate] ?? "", lines[candidate + 1] ?? "")) {
			return candidate;
		}
	}
	return undefined;
}

function stripWhitespace(text: string): string {
	let out = "";
	for (const char of text) if (!WHITESPACE.test(char)) out += char;
	return out;
}

interface ContinuedTableVariants {
	readonly withoutSyntheticDelimiter?: string;
	readonly withoutRepeatedHeader?: { readonly headerText: string; readonly bodyText: string };
}

function continuedTableVariants(markdown: string): ContinuedTableVariants {
	const lines = markdown.split("\n");
	let first = 0;
	while (first < lines.length && lines[first]?.trim() === "") first++;
	let second = first + 1;
	while (second < lines.length && lines[second]?.trim() === "") second++;
	if (second >= lines.length) return {};
	const header = lines[first]!.trim();
	const delimiter = lines[second]!.trim();
	if (!isGfmTableHeader(header, delimiter)) return {};

	const withoutDelimiterLines = [...lines.slice(0, second), ...lines.slice(second + 1)];
	const withoutSyntheticDelimiter = stripWhitespace(withoutDelimiterLines.join("\n"));

	let third = second + 1;
	while (third < lines.length && lines[third]?.trim() === "") third++;
	const hasBodyRow = third < lines.length && (lines[third]?.includes("|") ?? false);
	const bodyText = hasBodyRow ? stripWhitespace(lines.slice(second + 1).join("\n")) : "";

	return {
		...(withoutSyntheticDelimiter.length > 0 ? { withoutSyntheticDelimiter } : {}),
		...(bodyText.length > 0
			? {
					withoutRepeatedHeader: {
						headerText: stripWhitespace(`${header}\n${delimiter}`),
						bodyText,
					},
				}
			: {}),
	};
}

interface FlatDocument {
	readonly text: string;
	readonly lineOf: Int32Array;
	readonly lineEndOf: Int32Array;
	readonly lineStarts: ReadonlySet<number>;
}

function flatten(document: string): FlatDocument {
	let text = "";
	const lineOf: number[] = [];
	const lineEndOf: number[] = [];
	const lineStarts = new Set<number>();
	for (const [index, line] of document.split("\n").entries()) {
		const flat = stripWhitespace(line);
		if (flat.length === 0) continue;
		lineStarts.add(text.length);
		text += flat;
		for (let offset = 0; offset < flat.length; offset++) {
			lineOf.push(index + 1);
			lineEndOf.push(text.length);
		}
	}
	return { text, lineOf: Int32Array.from(lineOf), lineEndOf: Int32Array.from(lineEndOf), lineStarts };
}

export function alignPages(
	document: string,
	pages: readonly PageMarkdownInput[],
	mode: PageMode,
	pageCount?: number,
): ParsedPages | undefined {
	const flat = flatten(document);
	const docLines = document.split("\n");
	const wanted = pages.map((page) => ({
		page: page.page,
		text: stripWhitespace(page.markdown),
		markdown: page.markdown,
	}));
	const spans: PageSpan[] = [];
	let cursor = 0;
	let lastPage = 0;
	let needUnique = false;

	const validAt = (at: number, text: string, next: string | undefined): boolean => {
		if (at !== cursor && !flat.lineStarts.has(at)) return false;
		const end = at + text.length;
		if (end >= flat.text.length) return true;
		const remainder = flat.text.slice(end, flat.lineEndOf[end - 1]);
		return remainder.length === 0 || next?.startsWith(remainder) === true;
	};
	const find = (from: number, text: string, next: string | undefined): number => {
		for (let at = flat.text.indexOf(text, from); at !== -1; at = flat.text.indexOf(text, at + 1)) {
			if (validAt(at, text, next)) return at;
		}
		return -1;
	};

	for (const [index, page] of wanted.entries()) {
		if (page.text.length === 0 || page.page <= lastPage) continue;
		const hasPageGap = lastPage > 0 && page.page > lastPage + 1;
		const next = wanted.slice(index + 1).find((candidate) => candidate.text.length > 0)?.text;
		let matchedText = page.text;
		let at = find(cursor, matchedText, next);
		if (at !== cursor && !needUnique && mode === "layout" && flat.lineStarts.has(cursor)) {
			const row = (flat.lineOf[cursor] ?? 0) - 1;
			const header = findEnclosingGfmTableHeader(docLines, row);
			if (header !== undefined) {
				const variants = continuedTableVariants(page.markdown);
				const repeated = variants.withoutRepeatedHeader;
				const originalHeader = stripWhitespace(docLines[header]! + docLines[header + 1]!);
				const candidates = [
					variants.withoutSyntheticDelimiter,
					repeated?.headerText === originalHeader ? repeated.bodyText : undefined,
				];
				const matches = candidates.filter(
					(candidate): candidate is string =>
						candidate !== undefined &&
						flat.text.startsWith(candidate, cursor) &&
						validAt(cursor, candidate, next),
				);
				if (matches.length > 0 && (at !== -1 || matches.length > 1)) {
					at = -1;
				} else if (matches.length === 1) {
					matchedText = matches[0]!;
					at = cursor;
				}
			}
		}
		if (at === -1 || ((needUnique || hasPageGap) && find(at + 1, matchedText, next) !== -1)) {
			needUnique = true;
			continue;
		}
		needUnique = false;
		const end = at + matchedText.length;
		spans.push({ page: page.page, lineStart: flat.lineOf[at] as number, lineEnd: flat.lineOf[end - 1] as number });
		cursor = end;
		lastPage = page.page;
	}
	if (spans.length === 0) return undefined;
	return { mode, ...(pageCount !== undefined ? { pageCount } : {}), spans };
}

export function pageRange(
	pages: ParsedPages,
	lineStart: number,
	lineEnd: number,
): { readonly pageStart: number; readonly pageEnd: number } | undefined {
	const first = pages.spans.find((span) => lineStart >= span.lineStart && lineStart <= span.lineEnd);
	const last = [...pages.spans].reverse().find((span) => lineEnd >= span.lineStart && lineEnd <= span.lineEnd);
	return first === undefined || last === undefined ? undefined : { pageStart: first.page, pageEnd: last.page };
}

export function joinPages(
	pages: readonly PageMarkdownInput[],
	mode: PageMode,
	pageCount: number,
): { readonly markdown: string; readonly pages: ParsedPages | undefined } {
	const spans: PageSpan[] = [];
	const parts: string[] = [];
	let line = 1;
	for (const page of pages) {
		const lines = pageLines(page.markdown);
		if (lines.length === 0) continue;
		const text = lines.join("\n");
		spans.push({ page: page.page, lineStart: line, lineEnd: line + lines.length - 1 });
		parts.push(text);
		line += lines.length + 1;
	}
	return {
		markdown: parts.join("\n\n"),
		pages: spans.length === 0 ? undefined : { mode, pageCount, spans },
	};
}
