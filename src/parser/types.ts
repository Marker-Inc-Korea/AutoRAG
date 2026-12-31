import type { ParsedPages } from "./pages.ts";

export interface ParseInput {
	readonly scratchRoot?: string;
	readonly virtualPath: string;
	readonly sourcePath?: string;
	readonly bytes: Uint8Array;
	readonly sizeBytes?: number;
}

export interface OutlineEntry {
	readonly level: number;
	readonly text: string;
	readonly pageNumber?: number;
	readonly lineStart?: number;
}

export interface ParseOutput {
	readonly markdown: string;
	readonly metadata?: Readonly<Record<string, unknown>>;
	readonly diagnostics?: readonly ParseDiagnostic[];
	readonly pages?: ParsedPages;
	readonly outline?: readonly OutlineEntry[];
}

export type ParseDiagnosticCode = "pdf-extract-thin" | "parser-warning";

export interface ParseDiagnostic {
	readonly code: ParseDiagnosticCode;
	readonly severity: "warning";
	readonly message: string;
	readonly reason?: string;
}

export abstract class Parser {
	abstract readonly name: string;
	abstract readonly extensions: readonly string[];
	readonly version: string = "1";
	readonly readsBytes: boolean = true;
	readonly previewOnly?: boolean;

	abstract parse(input: ParseInput): Promise<ParseOutput>;
}
