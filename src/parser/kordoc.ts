import { readFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { parse as kordocParse } from "kordoc";
import { ParseError } from "./errors.ts";
import { alignPages, type PageMode } from "./pages.ts";
import { type ParseDiagnostic, type ParseFileInput, type ParseInput, type ParseOutput, Parser } from "./types.ts";

/**
 * The installed kordoc release. Its `exports` map hides `package.json`, so the manifest is read
 * next to the resolved entry point (`<pkg>/dist/index.*`). Upgrading kordoc is exactly when a
 * previously failed file deserves another attempt.
 */
function installedKordocVersion(): string {
	try {
		const entry = createRequire(import.meta.url).resolve("kordoc");
		const manifest = JSON.parse(readFileSync(join(dirname(dirname(entry)), "package.json"), "utf8")) as {
			name?: unknown;
			version?: unknown;
		};
		if (manifest.name === "kordoc" && typeof manifest.version === "string") return manifest.version;
	} catch {
		// Fall through: an unreadable manifest only makes the stamp coarser.
	}
	return "unknown";
}

const KORDOC_VERSION = installedKordocVersion();

/** Image mime types kordoc hands to an injected OCR provider. */
export type KordocOcrMimeType = "image/png" | "image/jpeg" | "image/webp";

/**
 * OCR seam kordoc calls per page that needs recognition. AutoRAG injects a
 * tesseract-backed provider so recognition follows the configured languages
 * instead of kordoc's Korean+Latin built-in model.
 */
export type KordocOcrProvider = (
	pageImage: Uint8Array,
	pageNumber: number,
	mimeType: KordocOcrMimeType,
) => Promise<string>;

export interface KordocWarning {
	readonly code?: string;
	readonly message: string;
}

/** One page of kordoc's per-page markdown (`ParseSuccess.pages`); `pageNumber` is 1-based. */
export interface KordocPageMarkdown {
	readonly pageNumber: number;
	readonly markdown: string;
}

export interface KordocParseSuccess {
	readonly success: true;
	readonly fileType?: string;
	readonly markdown: string;
	/** Per-page markdown. Can hold fewer entries than `metadata.pageCount`; absent for formats without pages. */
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
	/**
	 * Set, with empty `bytes`, when the parse function was asked to read the document itself. Only a parse
	 * function that declared {@link KordocParserOptions.parseFromPath} is ever called this way.
	 */
	readonly sourcePath?: string;
}

/** Injection seam: the real kordoc `parse`, or a stub in tests. */
export type KordocParseFn = (bytes: Uint8Array, options: KordocParseCallOptions) => Promise<KordocParseResult>;

export interface KordocParserOptions {
	/** OCR mode handed to kordoc: off, built-in engine, or an injected provider. */
	readonly ocr?: boolean | "force" | KordocOcrProvider;
	/** Also claim standalone image files; kordoc OCRs them whenever it parses them, so this follows the OCR switch. */
	readonly images?: boolean;
	readonly parse?: KordocParseFn;
	/**
	 * The injected `parse` reads `options.sourcePath` itself when it receives empty bytes. A large file is then
	 * parsed without the refresh holding it or copying it into the host's own parse worker. Leave it off for a
	 * parse function that only reads `bytes`: it keeps receiving the file's bytes.
	 */
	readonly parseFromPath?: boolean;
}

/**
 * Document extensions kordoc parses. `.pptx` and `.eml` stay on their own parsers, and workbooks
 * (`.xlsx`, `.xls`, …) go to the spreadsheet parser, which keeps every value next to its labels.
 */
export const KORDOC_EXTENSIONS = [".hwp", ".hwpx", ".hml", ".hwpml", ".pdf", ".docx"] as const;

/**
 * Standalone image formats kordoc OCRs directly. `.bmp` and `.tiff` return
 * `UNSUPPORTED_FORMAT` from kordoc, so they are deliberately not claimed.
 */
export const KORDOC_IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".webp"] as const;

/** kordoc accepts Buffer/ArrayBuffer/string; wrap without copying when possible. */
function toKordocInput(bytes: Uint8Array): Buffer {
	return Buffer.isBuffer(bytes) ? bytes : Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);
}

const defaultParse: KordocParseFn = async (bytes, options) => {
	const input =
		options.sourcePath !== undefined && bytes.byteLength === 0 ? await readFile(options.sourcePath) : bytes;
	const result = await kordocParse(toKordocInput(input), {
		// Plain markdown keeps heading/list/table structure while dropping image
		// placeholders and inline styling: kordoc's documented indexing/RAG profile.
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

/**
 * Parses HWP/HWPX/HWPML, PDF and DOCX through the kordoc library.
 *
 * kordoc reports failures as a result object; AutoRAG's contract is a thrown
 * `ParseError`, so the code and message are forwarded verbatim (AGENTS.md error
 * transparency) and warnings become `parser-warning` diagnostics.
 */
export class KordocParser extends Parser {
	readonly name = "kordoc";
	/**
	 * The kordoc release plus the revision of AutoRAG's own output. `pages1`: the output carries the page
	 * index, so mirrors parsed before it re-parse and gain pages.
	 */
	readonly version = `${KORDOC_VERSION}+pages1`;
	readonly extensions: readonly string[];

	readonly #parse: KordocParseFn;
	readonly #ocr: KordocParserOptions["ocr"];
	readonly #readsPaths: boolean;

	constructor(options: KordocParserOptions = {}) {
		super();
		this.#parse = options.parse ?? defaultParse;
		this.#ocr = options.ocr;
		this.#readsPaths = options.parse === undefined || options.parseFromPath === true;
		this.extensions =
			options.images === true ? [...KORDOC_EXTENSIONS, ...KORDOC_IMAGE_EXTENSIONS] : KORDOC_EXTENSIONS;
	}

	async parse(input: ParseInput): Promise<ParseOutput> {
		return this.#run(input.virtualPath, input.bytes, { ocr: this.#ocr });
	}

	/** By path when the parse function reads paths (the default one does); otherwise the bytes are read here. */
	override async parseFile(input: ParseFileInput): Promise<ParseOutput> {
		if (!this.#readsPaths) return super.parseFile(input);
		return this.#run(input.virtualPath, new Uint8Array(0), { ocr: this.#ocr, sourcePath: input.sourcePath });
	}

	async #run(virtualPath: string, bytes: Uint8Array, callOptions: KordocParseCallOptions): Promise<ParseOutput> {
		let result: KordocParseResult;
		try {
			result = await this.#parse(bytes, callOptions);
		} catch (cause) {
			throw new ParseError(this.name, virtualPath, cause);
		}

		if (!result.success) {
			throw new ParseError(this.name, virtualPath, new Error(`${result.code ?? "PARSE_ERROR"}: ${result.error}`));
		}

		const diagnostics: ParseDiagnostic[] = (result.warnings ?? []).map((warning) => ({
			code: "parser-warning",
			severity: "warning",
			message: warning.code ? `${warning.code}: ${warning.message}` : warning.message,
		}));

		const pages = kordocPages(result);
		return {
			markdown: result.markdown,
			metadata: { parser: this.name, format: result.fileType ?? "unknown" },
			...(pages === undefined ? {} : { pages }),
			...(diagnostics.length > 0 ? { diagnostics } : {}),
		};
	}
}

const PAGE_MODES: ReadonlySet<string> = new Set<PageMode>(["layout", "section"]);

/**
 * The page index of a kordoc result, placed against the text the mirror stores (NFC, as the mirror writes
 * it). Only a result that states its `pageMode` has one: without it nothing says how far the page
 * boundaries can be trusted, so no page is reported.
 */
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
