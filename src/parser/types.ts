import type { ParsedPages } from "./pages.ts";

export interface ParseInput {
	readonly virtualPath: string;
	readonly sourcePath?: string;
	readonly bytes: Uint8Array;
	readonly sizeBytes?: number;
}

export interface ParseOutput {
	readonly markdown: string;
	readonly metadata?: Readonly<Record<string, unknown>>;
	readonly diagnostics?: readonly ParseDiagnostic[];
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
	readonly version: string = "1";
	readonly readsBytes: boolean = true;
	/**
	 * True when parsing is local and deterministic (no model, OCR, or network call), so a query
	 * may re-parse a source that changed since the last refresh. Opt-in: a new parser stays off
	 * the query path until its author says otherwise.
	 */
	readonly rereadable: boolean = false;

	abstract parse(input: ParseInput): Promise<ParseOutput>;

	/**
	 * Identity of one rendered line when two parses of the same file are aligned. Override to
	 * drop a prefix that only encodes position, so inserting a row does not change every later line.
	 */
	lineKey(line: string): string {
		return line.trim();
	}
}
