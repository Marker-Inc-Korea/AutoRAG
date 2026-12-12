import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { parse as kordocParse } from "kordoc";
import { renderDocumentTables } from "./document-table.ts";
import { ParseError } from "./errors.ts";
import { alignPages, type PageMode } from "./pages.ts";
import { type ParseDiagnostic, type ParseInput, type ParseOutput, Parser } from "./types.ts";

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
	readonly blocks?: readonly unknown[];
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
		...(options.ocr === undefined ? {} : { ocr: options.ocr }),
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
	readonly version = `${KORDOC_VERSION}+pages1+rows1`;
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

		const aligned = kordocPages(result);
		const tables = renderDocumentTables(result.markdown);
		const pages = aligned === undefined ? undefined : tables.remapPages(aligned);
		return {
			markdown: tables.markdown,
			metadata: { parser: this.name, format: result.fileType ?? "unknown" },
			...(pages === undefined ? {} : { pages }),
			...(diagnostics.length > 0 ? { diagnostics } : {}),
		};
	}
}

const PAGE_MODES: ReadonlySet<string> = new Set<PageMode>(["layout", "section"]);

function kordocPages(result: KordocParseSuccess): ParseOutput["pages"] {
	const mode = result.metadata?.pageMode;
	if (result.pages === undefined || mode === undefined || !PAGE_MODES.has(mode)) return undefined;
	return alignPages(
		result.markdown.normalize("NFC"),
		result.pages.map((page) => ({ page: page.pageNumber, markdown: page.markdown.normalize("NFC") })),
		mode as PageMode,
		result.metadata?.pageCount,
	);
}
