import { readFile } from "node:fs/promises";
import type { ParsedPages } from "./pages.ts";

export interface ParseInput {
	readonly virtualPath: string;
	readonly sourcePath?: string;
	readonly bytes: Uint8Array;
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

/** A source handed to a parser by path: the parser, not the caller, reads the bytes. */
export interface ParseFileInput {
	readonly virtualPath: string;
	readonly sourcePath: string;
}

export abstract class Parser {
	abstract readonly name: string;
	abstract readonly extensions: readonly string[];
	/**
	 * Processing revision used by the durable parse stage and per-file failure skips.
	 * Bump whenever parse behavior changes, including an engine dependency upgrade.
	 */
	readonly version: string = "1";

	abstract parse(input: ParseInput): Promise<ParseOutput>;

	/**
	 * Parse a source the caller has not read. Used for large files, where holding the bytes in the
	 * refresh process and copying them into a parse worker costs about the file's size again.
	 * The default reads the file here and calls {@link Parser.parse}; a parser that can read by path
	 * itself overrides it.
	 */
	async parseFile(input: ParseFileInput): Promise<ParseOutput> {
		const bytes = await readFile(input.sourcePath);
		return this.parse({ virtualPath: input.virtualPath, sourcePath: input.sourcePath, bytes });
	}
}
