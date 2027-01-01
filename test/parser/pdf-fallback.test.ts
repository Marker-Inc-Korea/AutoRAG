import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { parseDocumentOnDemand } from "../../src/mirror/jit-parse.ts";
import { syncParsedMirrors } from "../../src/mirror/sync.ts";
import { ParseError, ParseIsolationError } from "../../src/parser/errors.ts";
import { KordocParser } from "../../src/parser/kordoc.ts";
import {
	extractPdfTextFallback,
	PDF_TEXT_FALLBACK_PARSER,
	PDF_TEXT_FALLBACK_REASON,
} from "../../src/parser/pdf-fallback.ts";
import { ParserRegistry } from "../../src/parser/registry.ts";
import { type ParseInput, type ParseOutput, Parser } from "../../src/parser/types.ts";
import { createMinimalPdfBuffer } from "../fixtures/minimal-pdf.ts";

const tempDirs: string[] = [];

afterEach(() => {
	for (const dir of tempDirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

class FailingPdfParser extends Parser {
	readonly name = "kordoc";
	readonly version = "test-failing-pdf";
	readonly extensions = [".pdf"] as const;
	readonly #error: () => Error;

	constructor(error: () => Error) {
		super();
		this.#error = error;
	}

	async parse(_input: ParseInput): Promise<ParseOutput> {
		throw this.#error();
	}
}

class HangingPdfParser extends Parser {
	readonly name = "kordoc";
	readonly version = "test-hanging-pdf";
	readonly extensions = [".pdf"] as const;

	async parse(_input: ParseInput): Promise<ParseOutput> {
		await new Promise((resolve) => setTimeout(resolve, 10_000));
		return { markdown: "never" };
	}
}

describe("extractPdfTextFallback", () => {
	it("extracts text, layout page spans, and fallback diagnostic from a real PDF", async () => {
		const bytes = createMinimalPdfBuffer("Fallback PDF revenue marker 42%");
		const parsed = await extractPdfTextFallback(
			{ virtualPath: "/docs/report.pdf", bytes },
			{ reason: "kordoc timeout" },
		);

		expect(parsed.markdown).toContain("Fallback PDF revenue marker 42%");
		expect(parsed.metadata).toMatchObject({ parser: PDF_TEXT_FALLBACK_PARSER, format: "pdf", fallback: "true" });
		expect(parsed.pages).toEqual({
			mode: "layout",
			pageCount: 1,
			spans: [{ page: 1, lineStart: 1, lineEnd: 1 }],
		});
		expect(parsed.diagnostics?.[0]).toMatchObject({
			code: "parser-warning",
			severity: "warning",
			reason: PDF_TEXT_FALLBACK_REASON,
		});
	});
});

describe("KordocParser PDF fallback", () => {
	it("falls back to pdfjs-dist when kordoc returns a failure on a valid PDF", async () => {
		const bytes = createMinimalPdfBuffer("Kordoc failure fallback text");
		const parser = new KordocParser({
			parse: async () => ({
				success: false as const,
				fileType: "pdf" as const,
				error: "layout parser failed",
				code: "LAYOUT_ERROR" as const,
			}),
			pdfFallback: extractPdfTextFallback,
		});

		const parsed = await parser.parse({ virtualPath: "/docs/contract.pdf", bytes });

		expect(parsed.markdown).toContain("Kordoc failure fallback text");
		expect(parsed.metadata).toMatchObject({ parser: PDF_TEXT_FALLBACK_PARSER, format: "pdf" });
		expect(parsed.diagnostics?.[0]?.reason).toBe(PDF_TEXT_FALLBACK_REASON);
	});

	it("preserves original kordoc error when fallback is disabled or PDF is corrupt", async () => {
		const parser = new KordocParser({
			parse: async () => ({
				success: false as const,
				fileType: "pdf" as const,
				error: "corrupt pdf header",
				code: "CORRUPT" as const,
			}),
			pdfFallback: extractPdfTextFallback,
		});

		await expect(parser.parse({ virtualPath: "/docs/corrupt.pdf", bytes: Buffer.from("not a pdf") })).rejects.toThrow(
			/CORRUPT: corrupt pdf header/,
		);
	});
});

describe("parseDocumentOnDemand PDF timeout fallback", () => {
	it("recovers via fast pdfjs fallback when primary PDF parser times out", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-jit-pdf-fallback-"));
		tempDirs.push(root);
		const pdfPath = join(root, "agreement.pdf");
		const mirrorPath = join(root, "mirror.md");
		const pagesMirrorPath = join(root, "mirror.pages.json");
		writeFileSync(pdfPath, createMinimalPdfBuffer("JIT timeout fallback clause 99"));

		const outcome = await parseDocumentOnDemand(
			{
				sourcePath: pdfPath,
				virtualPath: "/docs/agreement.pdf",
				mirrorPath,
				pagesMirrorPath,
			},
			{
				workspaceRoot: root,
				registry: new ParserRegistry([new HangingPdfParser()]),
				timeoutMs: 80,
			},
		);

		expect(outcome.ok).toBe(true);
		if (!outcome.ok) return;
		expect(outcome.markdown).toContain("JIT timeout fallback clause 99");
		expect(outcome.pages?.pageCount).toBe(1);
		expect(readFileSync(mirrorPath, "utf8")).toContain("JIT timeout fallback clause 99");
	});
});

describe("syncParsedMirrors PDF fallback on parser failure", () => {
	it("persists mirror via pdfjs fallback when primary PDF parser fails with timeout/isolation error", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-sync-pdf-fallback-"));
		tempDirs.push(root);
		const docsDir = join(root, "docs");
		const wsDir = join(root, "ws");
		mkdirSync(docsDir, { recursive: true });
		mkdirSync(wsDir, { recursive: true });
		writeFileSync(join(docsDir, "merger.pdf"), createMinimalPdfBuffer("Sync fallback merger termination fee $50M"));

		const result = await syncParsedMirrors({
			root: wsDir,
			searchPaths: [docsDir],
			registry: new ParserRegistry([
				new FailingPdfParser(
					() =>
						new ParseError(
							"kordoc",
							"/docs/merger.pdf",
							new ParseIsolationError("PARSE_TIMEOUT", "parse exceeded deadline"),
						),
				),
			]),
		});

		expect(result.written).toBe(1);
		expect(result.skipped).toBe(0);
		expect(result.diagnostics.some((d) => d.reason === PDF_TEXT_FALLBACK_REASON)).toBe(true);
	});
});
