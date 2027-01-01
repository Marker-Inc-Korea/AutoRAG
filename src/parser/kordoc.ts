import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import type { IRTable } from "kordoc";
import { ParseError } from "./errors.ts";
import {
	alignPages,
	isGfmTableHeader,
	isGfmTableRow,
	type PageMode,
	type PageSpan,
	type ParsedPages,
	parseGfmPipeCells,
} from "./pages.ts";
import { extractPdfTextFallback, isPdfVirtualPath, type PdfFallbackFn } from "./pdf-fallback.ts";
import { type OutlineEntry, type ParseDiagnostic, type ParseInput, type ParseOutput, Parser } from "./types.ts";

function installedKordocVersion(): string {
	try {
		const entry = createRequire(import.meta.url).resolve("kordoc");
		const manifest = JSON.parse(readFileSync(join(dirname(dirname(entry)), "package.json"), "utf8")) as {
			name?: unknown;
			version?: unknown;
		};
		if (manifest.name === "kordoc" && typeof manifest.version === "string") return manifest.version;
	} catch {}
	return "unknown";
}

const KORDOC_VERSION = installedKordocVersion();

export type KordocOcrMimeType = "image/png" | "image/jpeg" | "image/webp";

export type KordocOcrProvider = (
	pageImage: Uint8Array,
	pageNumber: number,
	mimeType: KordocOcrMimeType,
) => Promise<string>;

export interface KordocWarning {
	readonly page?: number;
	readonly code?: string;
	readonly message: string;
}

export interface KordocPageMarkdown {
	readonly pageNumber: number;
	readonly markdown: string;
}

export interface KordocOutlineItem {
	readonly level: number;
	readonly text: string;
	readonly pageNumber?: number;
}

export interface KordocParseSuccess {
	readonly success: true;
	readonly fileType?: string;
	readonly markdown: string;
	readonly pages?: readonly KordocPageMarkdown[];
	readonly tables?: readonly IRTable[];
	readonly outline?: readonly KordocOutlineItem[];
	readonly metadata?: { readonly pageCount?: number; readonly pageMode?: string };
	readonly warnings?: readonly KordocWarning[];
}

export interface KordocParseFailure {
	readonly success: false;
	readonly fileType?: string;
	readonly error: string;
	readonly code?: string;
}

export type KordocParseResult = KordocParseSuccess | KordocParseFailure;

export interface KordocParseCallOptions {
	readonly ocr?: boolean | "force" | KordocOcrProvider;
}

export type KordocParseFn = (bytes: Uint8Array, options: KordocParseCallOptions) => Promise<KordocParseResult>;

export interface KordocParserOptions {
	readonly ocr?: boolean | "force" | KordocOcrProvider;
	readonly images?: boolean;
	readonly parse?: KordocParseFn;
	readonly pdfFallback?: PdfFallbackFn | false;
}

export const KORDOC_EXTENSIONS = [".hwp", ".hwpx", ".hml", ".hwpml", ".pdf", ".docx"] as const;

export const KORDOC_IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".webp"] as const;

function toKordocInput(bytes: Uint8Array): Buffer {
	return Buffer.isBuffer(bytes) ? bytes : Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);
}

type KordocModule = typeof import("kordoc");
let kordocPromise: Promise<KordocModule> | undefined;

function loadKordoc(): Promise<KordocModule> {
	kordocPromise ??= import("kordoc");
	return kordocPromise;
}

const defaultParse: KordocParseFn = async (bytes, options) => {
	const { parse: kordocParse } = await loadKordoc();
	const result = await kordocParse(toKordocInput(bytes), {
		plain: true,
		images: false,
		ocr: options.ocr ?? false,
		hancomFallback: false,
		reflowPages: false,
		rowPages: true,
	});
	if (result.success) {
		return {
			success: true,
			fileType: result.fileType,
			markdown: result.markdown,
			warnings: result.warnings,
			tables:
				result.fileType === "pdf"
					? result.blocks.flatMap((block) => (block.table ? [block.table] : []))
					: undefined,
			...(result.pages === undefined ? {} : { pages: result.pages }),
			...(result.outline === undefined ? {} : { outline: result.outline }),
			metadata: { pageCount: result.metadata?.pageCount, pageMode: result.metadata?.pageMode },
		};
	}
	return { success: false, fileType: result.fileType, error: result.error, code: result.code };
};

export class KordocParser extends Parser {
	readonly name = "kordoc";
	readonly version = `${KORDOC_VERSION}+pages5`;
	readonly extensions: readonly string[];

	readonly #parse: KordocParseFn;
	readonly #ocr: KordocParserOptions["ocr"];
	readonly #pdfFallback: PdfFallbackFn | undefined;

	constructor(options: KordocParserOptions = {}) {
		super();
		this.#parse = options.parse ?? defaultParse;
		this.#ocr = options.ocr;
		this.#pdfFallback =
			options.pdfFallback === false
				? undefined
				: (options.pdfFallback ?? (options.parse === undefined ? extractPdfTextFallback : undefined));
		this.extensions =
			options.images === true ? [...KORDOC_EXTENSIONS, ...KORDOC_IMAGE_EXTENSIONS] : KORDOC_EXTENSIONS;
	}

	async parse(input: ParseInput): Promise<ParseOutput> {
		let result: KordocParseResult;
		try {
			result = await this.#parse(input.bytes, { ocr: this.#ocr });
		} catch (cause) {
			const fallback = await this.#tryPdfFallback(input, cause instanceof Error ? cause.message : String(cause));
			if (fallback !== undefined) return fallback;
			throw new ParseError(this.name, input.virtualPath, cause);
		}

		if (!result.success) {
			const detail = `${result.code ?? "PARSE_ERROR"}: ${result.error}`;
			const fallback = await this.#tryPdfFallback(input, detail);
			if (fallback !== undefined) return fallback;
			throw new ParseError(this.name, input.virtualPath, new Error(detail));
		}

		const diagnostics: ParseDiagnostic[] = (result.warnings ?? []).map((warning) => ({
			code: "parser-warning",
			severity: "warning",
			message: warning.code ? `${warning.code}: ${warning.message}` : warning.message,
			...(warning.code === undefined ? {} : { reason: warning.code }),
		}));

		const pages = kordocPages(result);
		const outline = kordocOutline(result, pages);
		return {
			markdown: result.markdown,
			metadata: { parser: this.name, format: result.fileType ?? "unknown" },
			...(pages === undefined ? {} : { pages }),
			...(outline === undefined ? {} : { outline }),
			...(diagnostics.length > 0 ? { diagnostics } : {}),
		};
	}

	async #tryPdfFallback(input: ParseInput, reason: string): Promise<ParseOutput | undefined> {
		if (this.#pdfFallback === undefined || this.#ocr === "force" || !isPdfVirtualPath(input.virtualPath)) {
			return undefined;
		}
		try {
			const output = await this.#pdfFallback(input, { reason });
			return output.markdown.trim().length > 0 ? output : undefined;
		} catch {
			return undefined;
		}
	}
}

const PAGE_MODES: ReadonlySet<string> = new Set<PageMode>(["layout", "section"]);
const HANCOM_LAYOUT_FORMATS: ReadonlySet<string> = new Set(["hwp", "hwpx", "hml", "hwpml"]);
const MAX_VERIFIED_HANCOM_TABLE_ROWS = 25;

interface MarkdownTableSpan {
	readonly startLine: number;
	readonly endLine: number;
	readonly rowCount: number;
}

function findMarkdownTables(markdown: string): MarkdownTableSpan[] {
	const lines = markdown.split("\n");
	const tables: MarkdownTableSpan[] = [];
	let index = 0;
	while (index < lines.length) {
		const trimmed = (lines[index] ?? "").trim();
		const nextTrimmed = (lines[index + 1] ?? "").trim();
		if (nextTrimmed.length > 0 && isGfmTableHeader(trimmed, nextTrimmed)) {
			const startLine = index;
			let endLine = index + 1;
			while (endLine + 1 < lines.length) {
				const candidate = (lines[endLine + 1] ?? "").trim();
				if (!isGfmTableRow(candidate)) break;
				endLine++;
			}
			tables.push({ startLine, endLine, rowCount: endLine - startLine });
			index = endLine + 1;
			continue;
		}
		if (/<table[\s>]/iu.test(trimmed)) {
			const startLine = index;
			let depth = 0;
			let endLine = index;
			let rowCount = 0;
			while (endLine < lines.length) {
				const line = lines[endLine] ?? "";
				depth += (line.match(/<table[\s>]/giu) ?? []).length;
				depth -= (line.match(/<\/table>/giu) ?? []).length;
				rowCount += (line.match(/<tr[\s>]/giu) ?? []).length;
				if (depth <= 0) break;
				endLine++;
			}
			tables.push({ startLine, endLine: Math.min(endLine, lines.length - 1), rowCount });
			index = endLine + 1;
			continue;
		}
		index++;
	}
	return tables;
}

function uncertainHancomPage(result: KordocParseSuccess): number | undefined {
	if (result.fileType !== "hwp" && result.fileType !== "hwpx") return undefined;
	let first: number | undefined;
	for (const { code, page } of result.warnings ?? []) {
		if (code === "PAGE_BOUNDARY_APPROXIMATE" && page !== undefined && Number.isSafeInteger(page) && page > 0) {
			first = Math.min(first ?? page, page);
		}
	}
	return first;
}

function sanitizeHancomLayoutPages(
	pages: readonly KordocPageMarkdown[],
	pageCount: number | undefined,
	uncertainFrom: number | undefined,
): KordocPageMarkdown[] {
	const sanitized: KordocPageMarkdown[] = [];
	for (const [index, page] of pages.entries()) {
		const nextPage =
			index + 1 < pages.length
				? (pages[index + 1]?.pageNumber ?? page.pageNumber + 1)
				: Math.max(pageCount ?? page.pageNumber, page.pageNumber) + 1;
		const tables = findMarkdownTables(page.markdown);
		if (uncertainFrom !== undefined && page.pageNumber >= uncertainFrom) {
			if (page.pageNumber === uncertainFrom && tables.length > 0) {
				sanitized.push({
					pageNumber: page.pageNumber,
					markdown: page.markdown.split("\n").slice(0, tables[0].startLine).join("\n"),
				});
			}
			break;
		}
		if (tables.length === 0) {
			sanitized.push(page);
			continue;
		}
		const lines = page.markdown.split("\n");
		let cumulativeRows = 0;
		let overflowStartLine: number | undefined;
		for (const table of tables) {
			cumulativeRows += table.rowCount;
			if (table.rowCount > MAX_VERIFIED_HANCOM_TABLE_ROWS || cumulativeRows > MAX_VERIFIED_HANCOM_TABLE_ROWS) {
				overflowStartLine = table.startLine;
				break;
			}
		}
		if (overflowStartLine !== undefined) {
			sanitized.push({ pageNumber: page.pageNumber, markdown: lines.slice(0, overflowStartLine).join("\n") });
			if (nextPage - page.pageNumber <= 1) {
				// kordoc did not advance its page counter across the multi-page table; later page numbers have drifted.
				break;
			}
			continue;
		}
		if (nextPage - page.pageNumber > 1) {
			const lastTable = tables[tables.length - 1]!;
			sanitized.push({ pageNumber: page.pageNumber, markdown: lines.slice(0, lastTable.startLine).join("\n") });
			continue;
		}
		sanitized.push(page);
	}
	return sanitized;
}

function kordocPages(result: KordocParseSuccess): ParseOutput["pages"] {
	const mode = result.metadata?.pageMode;
	if (result.pages === undefined || mode === undefined || !PAGE_MODES.has(mode)) return undefined;
	const rawPages =
		mode === "layout" && result.fileType !== undefined && HANCOM_LAYOUT_FORMATS.has(result.fileType)
			? sanitizeHancomLayoutPages(result.pages, result.metadata?.pageCount, uncertainHancomPage(result))
			: result.pages;
	const aligned = alignPages(
		result.markdown.normalize("NFC"),
		rawPages.map((page) => ({ page: page.pageNumber, markdown: page.markdown.normalize("NFC") })),
		mode as PageMode,
		result.metadata?.pageCount,
	);
	if (
		mode !== "layout" ||
		result.fileType !== "pdf" ||
		!result.tables?.some((t) => t.rowPages?.some((p) => p.source === "measured" && p.start < p.end))
	)
		return aligned;
	return recoverSplitRows(result.markdown, result.tables, rawPages, aligned, result.metadata?.pageCount);
}

function tableKey(rows: string[][]): string {
	return JSON.stringify(
		rows.map((row) =>
			row.map((cell) =>
				cell
					.normalize("NFC")
					.replace(/<br\s*\/?>/giu, " ")
					.replace(/\s+/gu, " ")
					.trim(),
			),
		),
	);
}

function measuredTableSpans(table: IRTable, line: number, available: ReadonlySet<number>): PageSpan[] {
	const ranges = table.rowPages;
	if (
		!table.hasHeader ||
		table.rows !== table.cells.length ||
		ranges?.length !== table.rows ||
		!ranges.some((p, i) => i > 0 && p.start < p.end)
	)
		return [];
	const spans: PageSpan[] = [];
	for (const [i, { start, end, source }] of ranges.entries()) {
		const row = table.cells[i];
		if (row.length !== table.cols || row.some((c) => c.rowSpan !== 1 || c.colSpan !== 1 || c.blocks?.length))
			return [];
		const previous = ranges[i - 1];
		if (
			source !== "measured" ||
			!Number.isSafeInteger(start) ||
			!Number.isSafeInteger(end) ||
			start < 1 ||
			end < start ||
			(previous && (start < previous.end || start > previous.end + 1))
		)
			return [];
		const lineEnd = line + i + 1;
		for (let page = start; page <= end; page++) {
			if (!available.has(page)) return [];
			const last = spans.at(-1);
			if (last?.page === page) spans[spans.length - 1] = { ...last, lineEnd };
			else spans.push({ page, lineStart: i === 0 ? line : lineEnd, lineEnd });
		}
	}
	return spans;
}

function recoverSplitRows(
	markdown: string,
	tables: readonly IRTable[],
	pages: readonly KordocPageMarkdown[],
	aligned: ParsedPages | undefined,
	pageCount: number | undefined,
): ParsedPages | undefined {
	const lines = markdown.split("\n");
	const starts = new Map<string, number | null>();
	for (const { startLine, endLine } of findMarkdownTables(markdown)) {
		if (!isGfmTableHeader(lines[startLine], lines[startLine + 1] ?? "")) continue;
		const rows = [lines[startLine], ...lines.slice(startLine + 2, endLine + 1)].map(
			(line) => parseGfmPipeCells(line) ?? [],
		);
		const key = tableKey(rows);
		starts.set(key, starts.has(key) ? null : startLine + 1);
	}
	const byKey = new Map<string, IRTable | null>();
	for (const table of tables) {
		const key = tableKey(table.cells.map((row) => row.map((cell) => cell.text)));
		byKey.set(key, byKey.has(key) ? null : table);
	}
	const available = new Set(pages.map((p) => p.pageNumber).filter((page) => page <= (pageCount ?? pages.length)));
	for (const span of aligned?.spans ?? []) available.delete(span.page);
	const spans = [...(aligned?.spans ?? [])];
	for (const [key, line] of starts) {
		const table = byKey.get(key);
		if (!line || !table) continue;
		const additions = measuredTableSpans(table, line, available);
		if (!additions.length) continue;
		if (aligned?.spans.some((s) => s.lineStart <= line + table.rows && s.lineEnd >= line)) continue;
		for (const span of additions) spans.push(span);
	}
	if (spans.length === (aligned?.spans.length ?? 0)) return aligned;
	spans.sort((a, b) => a.page - b.page);
	if (spans.some((s, i) => i > 0 && (spans[i - 1].page === s.page || spans[i - 1].lineEnd > s.lineStart)))
		return aligned;
	return { mode: "layout", pageCount, spans };
}

function kordocOutline(
	result: KordocParseSuccess,
	pages: ParsedPages | undefined,
): readonly OutlineEntry[] | undefined {
	if (!Array.isArray(result.outline) || result.outline.length === 0) return undefined;
	const lineByPage = new Map<number, number>();
	for (const span of pages?.spans ?? []) lineByPage.set(span.page, span.lineStart);
	const entries: OutlineEntry[] = [];
	for (const item of result.outline) {
		const text = item.text.normalize("NFC").trim();
		if (text.length === 0 || !Number.isInteger(item.level) || item.level < 1) continue;
		const pageNumber =
			typeof item.pageNumber === "number" && Number.isInteger(item.pageNumber) && item.pageNumber > 0
				? item.pageNumber
				: undefined;
		const lineStart = pageNumber !== undefined ? lineByPage.get(pageNumber) : undefined;
		entries.push({
			level: Math.min(6, item.level),
			text,
			...(pageNumber !== undefined ? { pageNumber } : {}),
			...(lineStart !== undefined ? { lineStart } : {}),
		});
	}
	return entries.length > 0 ? entries : undefined;
}
