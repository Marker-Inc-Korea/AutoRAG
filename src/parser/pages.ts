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

function stripWhitespace(text: string): string {
	let out = "";
	for (const char of text) if (!WHITESPACE.test(char)) out += char;
	return out;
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
	const wanted = pages.map((page) => ({ page: page.page, text: stripWhitespace(page.markdown) }));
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
		const next = wanted.slice(index + 1).find((candidate) => candidate.text.length > 0)?.text;
		const at = find(cursor, page.text, next);
		if (at === -1 || (needUnique && find(at + 1, page.text, next) !== -1)) {
			needUnique = true;
			continue;
		}
		needUnique = false;
		const end = at + page.text.length;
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
