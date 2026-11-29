import { mkdirSync, mkdtempSync, rmSync, truncateSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
	DEFAULT_LARGE_SOURCE_BYTES,
	DEFAULT_MAX_PDF_BYTES,
	DEFAULT_MAX_SOURCE_BYTES,
	loadMirrorIndex,
	sourceByteLimit,
	syncParsedMirrors,
} from "../../src/mirror/index.ts";
import { type ParseInput, type ParseOutput, Parser, ParserRegistry, PlainTextParser } from "../../src/parser/index.ts";

const MB = 1024 * 1024;

let root: string;
let source: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-large-source-"));
	source = join(root, "docs");
	mkdirSync(source, { recursive: true });
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

/** A PDF parser that records how it was called, so a test can tell the in-memory route from the path route. */
class RecordingPdfParser extends Parser {
	readonly name = "recording-pdf";
	readonly extensions = [".pdf"] as const;
	readonly parseCalls: number[] = [];
	readonly fileCalls: string[] = [];

	async parse(input: ParseInput): Promise<ParseOutput> {
		this.parseCalls.push(input.bytes.byteLength);
		return { markdown: "# from bytes\n\nquarterly revenue" };
	}

	override async parseFile(input: {
		readonly virtualPath: string;
		readonly sourcePath: string;
	}): Promise<ParseOutput> {
		this.fileCalls.push(input.sourcePath);
		return { markdown: "# from path\n\nquarterly revenue" };
	}
}

function sparse(path: string, bytes: number): void {
	writeFileSync(path, "");
	truncateSync(path, bytes);
}

describe("sourceByteLimit", () => {
	it("keeps the general cap for documents and gives PDFs their own, larger cap", () => {
		expect(DEFAULT_MAX_SOURCE_BYTES).toBe(50 * MB);
		expect(DEFAULT_MAX_PDF_BYTES).toBeGreaterThanOrEqual(512 * MB);
		expect(sourceByteLimit("/docs/a.pdf", {})).toBe(DEFAULT_MAX_PDF_BYTES);
		expect(sourceByteLimit("/docs/A.PDF", {})).toBe(DEFAULT_MAX_PDF_BYTES);
		expect(sourceByteLimit("/docs/a.docx", {})).toBe(DEFAULT_MAX_SOURCE_BYTES);
	});

	it("lets an explicit maxSourceBytes cap everything, PDFs included", () => {
		expect(sourceByteLimit("/docs/a.pdf", { maxSourceBytes: 10 })).toBe(10);
		expect(sourceByteLimit("/docs/a.docx", { maxSourceBytes: 10 })).toBe(10);
	});

	it("lets a per-extension map raise or lower one format without touching the rest", () => {
		const options = { maxSourceBytesByExtension: { ".pdf": 8 * MB, ".docx": 200 * MB } };
		expect(sourceByteLimit("/docs/a.pdf", options)).toBe(8 * MB);
		expect(sourceByteLimit("/docs/a.docx", options)).toBe(200 * MB);
		expect(sourceByteLimit("/docs/a.hwp", options)).toBe(DEFAULT_MAX_SOURCE_BYTES);
	});
});

describe("large PDF in the parsed mirror", () => {
	it("indexes a PDF over the old 50 MB cap instead of skipping it", async () => {
		const pdf = join(source, "big.pdf");
		sparse(pdf, 60 * MB);
		writeFileSync(join(source, "note.txt"), "keep a sibling so the root is never empty\n");
		const parser = new RecordingPdfParser();

		const result = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: new ParserRegistry([new PlainTextParser(), parser]),
		});

		expect(result.diagnostics.filter((d) => d.code === "parser-skipped")).toEqual([]);
		expect(loadMirrorIndex(root).entries["/docs/big.pdf"]).toBeDefined();
		expect(result.written).toBe(2);
	});

	it("hands a source over the large-file threshold to the parser by path, without reading it into memory", async () => {
		const pdf = join(source, "big.pdf");
		sparse(pdf, DEFAULT_LARGE_SOURCE_BYTES + MB);
		writeFileSync(join(source, "note.txt"), "sibling\n");
		const parser = new RecordingPdfParser();

		await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: new ParserRegistry([new PlainTextParser(), parser]),
		});

		expect(parser.parseCalls).toEqual([]);
		expect(parser.fileCalls).toEqual([pdf]);
	});

	it("keeps small PDFs on the in-memory route", async () => {
		writeFileSync(join(source, "small.pdf"), "%PDF-1.4 tiny");
		writeFileSync(join(source, "note.txt"), "sibling\n");
		const parser = new RecordingPdfParser();

		await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: new ParserRegistry([new PlainTextParser(), parser]),
		});

		expect(parser.fileCalls).toEqual([]);
		expect(parser.parseCalls).toHaveLength(1);
	});

	it("still skips a PDF above the PDF cap, and says why", async () => {
		const pdf = join(source, "huge.pdf");
		sparse(pdf, 3 * MB);
		writeFileSync(join(source, "note.txt"), "sibling\n");
		const parser = new RecordingPdfParser();

		const result = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: new ParserRegistry([new PlainTextParser(), parser]),
			maxSourceBytesByExtension: { ".pdf": 2 * MB },
		});

		expect(parser.parseCalls).toEqual([]);
		expect(parser.fileCalls).toEqual([]);
		expect(result.diagnostics.find((d) => d.code === "parser-skipped")?.message).toMatch(/max parse size/);
	});
});
