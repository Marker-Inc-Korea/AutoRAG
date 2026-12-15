import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { XMLParser } from "fast-xml-parser";
import { parse as kordocParse } from "kordoc";
import { ParseError } from "./errors.ts";
import { alignPages, isGfmTableHeader, isGfmTableRow, type PageMode } from "./pages.ts";
import { type ParseDiagnostic, type ParseInput, type ParseOutput, Parser } from "./types.ts";
import { readZipXmlFiles } from "./xml-text.ts";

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

export interface KordocParseSuccess {
	readonly success: true;
	readonly fileType?: string;
	readonly markdown: string;
	readonly pages?: readonly KordocPageMarkdown[];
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
}

export const KORDOC_EXTENSIONS = [".hwp", ".hwpx", ".hml", ".hwpml", ".pdf", ".docx"] as const;

export const KORDOC_IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".webp"] as const;

function toKordocInput(bytes: Uint8Array): Buffer {
	return Buffer.isBuffer(bytes) ? bytes : Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);
}

const defaultParse: KordocParseFn = async (bytes, options) => {
	const result = await kordocParse(toKordocInput(bytes), {
		plain: true,
		images: false,
		ocr: options.ocr ?? false,
		hancomFallback: false,
	});
	if (result.success) {
		return {
			success: true,
			fileType: result.fileType,
			markdown: result.markdown,
			warnings: result.warnings,
			...(result.pages === undefined ? {} : { pages: result.pages }),
			metadata: { pageCount: result.metadata?.pageCount, pageMode: result.metadata?.pageMode },
		};
	}
	return { success: false, fileType: result.fileType, error: result.error, code: result.code };
};

export class KordocParser extends Parser {
	readonly name = "kordoc";
	readonly version = `${KORDOC_VERSION}+pages3`;
	readonly extensions: readonly string[];

	readonly #parse: KordocParseFn;
	readonly #ocr: KordocParserOptions["ocr"];

	constructor(options: KordocParserOptions = {}) {
		super();
		this.#parse = options.parse ?? defaultParse;
		this.#ocr = options.ocr;
		this.extensions =
			options.images === true ? [...KORDOC_EXTENSIONS, ...KORDOC_IMAGE_EXTENSIONS] : KORDOC_EXTENSIONS;
	}

	async parse(input: ParseInput): Promise<ParseOutput> {
		let result: KordocParseResult;
		try {
			result = await this.#parse(input.bytes, { ocr: this.#ocr });
		} catch (cause) {
			throw new ParseError(this.name, input.virtualPath, cause);
		}

		if (!result.success) {
			throw new ParseError(
				this.name,
				input.virtualPath,
				new Error(`${result.code ?? "PARSE_ERROR"}: ${result.error}`),
			);
		}

		const diagnostics: ParseDiagnostic[] = (result.warnings ?? []).map((warning) => ({
			code: "parser-warning",
			severity: "warning",
			message: warning.code ? `${warning.code}: ${warning.message}` : warning.message,
			...(warning.code === undefined ? {} : { reason: warning.code }),
		}));

		const pages = await kordocPages(result, input.bytes);
		return {
			markdown: result.markdown,
			metadata: { parser: this.name, format: result.fileType ?? "unknown" },
			...(pages === undefined ? {} : { pages }),
			...(diagnostics.length > 0 ? { diagnostics } : {}),
		};
	}
}

const PAGE_MODES: ReadonlySet<string> = new Set<PageMode>(["layout", "section"]);
const HANCOM_LAYOUT_FORMATS: ReadonlySet<string> = new Set(["hwp", "hwpx", "hml", "hwpml"]);
// HWP/HWPX cells store cell-relative vertical offsets (0) unless a single cell splits across a page break,
// so kordoc does not observe row-boundary page breaks inside overflowing tables. Two-line wrapped A4 tables
// fit ~23 rows per page in Hancom Office 2020; >25 rows is a conservative upper bound to avoid false page stamps.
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

async function singlePageHwpxTableOverflows(bytes: Uint8Array): Promise<boolean> {
	try {
		const [section] = await readZipXmlFiles(bytes, /^Contents\/section\d+\.xml$/i, { maxFiles: 1 });
		if (!section) return false;
		let paper = 0;
		let height = 0;
		let tables = 0;
		let splittable = false;
		const parser = new XMLParser({
			processEntities: false,
			ignoreAttributes: false,
			removeNSPrefix: true,
			updateTag(tag, path, attrs) {
				if (tag !== "pagePr" && tag !== "tbl" && tag !== "sz") return tag;
				const localPath = String(path)
					.split(".")
					.map((part) => part.slice(part.lastIndexOf(":") + 1))
					.join(".");
				if (localPath === "sec.p.run.secPr.pagePr") {
					const width = Number(attrs["@_width"]);
					const length = Number(attrs["@_height"]);
					if (width > 0 && length > 0) paper = Math.max(width, length);
				} else if (localPath === "sec.p.run.tbl") {
					tables++;
					splittable = attrs["@_pageBreak"] === "CELL" || attrs["@_pageBreak"] === "TABLE";
				} else if (localPath === "sec.p.run.tbl.sz" && attrs["@_heightRelTo"] === "ABSOLUTE") {
					height = Number(attrs["@_height"]);
				}
				return tag;
			},
		});
		parser.parse(section.xml);
		return tables === 1 && splittable && paper > 0 && Number.isFinite(height) && height > paper;
	} catch {
		return false;
	}
}

async function uncertainHancomPage(result: KordocParseSuccess, bytes: Uint8Array): Promise<number | undefined> {
	if (result.fileType !== "hwp" && result.fileType !== "hwpx") return undefined;
	let first: number | undefined;
	for (const { code, page } of result.warnings ?? []) {
		if (code === "PAGE_BOUNDARY_APPROXIMATE" && page !== undefined && Number.isSafeInteger(page) && page > 0) {
			first = Math.min(first ?? page, page);
		}
	}
	if (first !== undefined) return first;
	if (
		result.fileType === "hwpx" &&
		result.metadata?.pageCount === 1 &&
		result.pages?.length === 1 &&
		findMarkdownTables(result.pages[0].markdown).length === 1 &&
		(await singlePageHwpxTableOverflows(bytes))
	) {
		return 1;
	}
	return undefined;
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

async function kordocPages(result: KordocParseSuccess, bytes: Uint8Array): Promise<ParseOutput["pages"]> {
	const mode = result.metadata?.pageMode;
	if (result.pages === undefined || mode === undefined || !PAGE_MODES.has(mode)) return undefined;
	const rawPages =
		mode === "layout" && result.fileType !== undefined && HANCOM_LAYOUT_FORMATS.has(result.fileType)
			? sanitizeHancomLayoutPages(result.pages, result.metadata?.pageCount, await uncertainHancomPage(result, bytes))
			: result.pages;
	return alignPages(
		result.markdown.normalize("NFC"),
		rawPages.map((page) => ({ page: page.pageNumber, markdown: page.markdown.normalize("NFC") })),
		mode as PageMode,
		result.metadata?.pageCount,
	);
}
