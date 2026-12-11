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
	readonly rereadable: boolean = false;

	abstract parse(input: ParseInput): Promise<ParseOutput>;

	lineKey(line: string): string {
		return line.trim();
	}
}
