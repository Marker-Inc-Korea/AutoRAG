import type { ParsedPages } from "./pages.ts";

export interface ParseInput {
	readonly virtualPath: string;
	readonly sourcePath?: string;
	readonly bytes: Uint8Array;
	/** Size of the source file in bytes; set when the parser reads no bytes ({@link Parser.readsBytes} is false). */
	readonly sizeBytes?: number;
}

export interface ParseOutput {
	readonly markdown: string;
	readonly metadata?: Readonly<Record<string, unknown>>;
	readonly diagnostics?: readonly ParseDiagnostic[];
	/** Where each page of a paged document (PDF, HWP/HWPX, PPTX) sits in `markdown`; absent for formats without pages. */
	readonly pages?: ParsedPages;
}

export type ParseDiagnosticCode = "pdf-extract-thin" | "parser-warning";

export interface ParseDiagnostic {
	readonly code: ParseDiagnosticCode;
	readonly severity: "warning";
	readonly message: string;
}

export abstract class Parser {
	abstract readonly name: string;
	abstract readonly extensions: readonly string[];
	/**
	 * Processing revision used by the durable parse stage and per-file failure skips.
	 * Bump whenever parse behavior changes, including an engine dependency upgrade.
	 */
	readonly version: string = "1";
	/**
	 * Whether the parser needs the file's bytes. A parser that does not (a standalone audio or video file,
	 * whose content MinSync embeds from the original) is given an empty `bytes` and the file's size, and is
	 * held to the media size limit instead of the document parse limit.
	 */
	readonly readsBytes: boolean = true;

	abstract parse(input: ParseInput): Promise<ParseOutput>;
}
