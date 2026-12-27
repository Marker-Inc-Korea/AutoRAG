import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { loadMirrorIndex } from "../../src/mirror/index.ts";
import {
	createDocxFixture,
	createEmlFixture,
	createEncodedHtmlFixture,
	createEucKrEmlFixture,
	createHtmlFixture,
	createHwpxFixture,
	createPptxFixture,
	createXhtmlFixture,
	createXlsxFixture,
} from "../fixtures/document-formats.ts";
import { createMinimalPdfBuffer } from "../fixtures/minimal-pdf.ts";

let root: string;

const pdfMarker = "AutoRAG PDF marker refund policy alpha";

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-agent-mirror-"));
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

describe("AutoRAGAgent parsed mirror integration", () => {
	it("refresh() syncs parsed markdown mirrors for supported files", async () => {
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		writeFileSync(join(docs, "note.txt"), "Mirror me\n");
		const agent = new AutoRAGAgent({
			searchPaths: [docs],
			memoryPath: join(root, "memory.json"),
			workspacePath: root,
			lightfind: false,
			minSync: { autoInstall: false },
		});

		await agent.refresh(true);
		const index = loadMirrorIndex(root);
		const outputPath = index.entries["/docs/note.txt"]?.outputPath;

		expect(outputPath).toBeDefined();
		if (!outputPath) throw new Error("expected parsed mirror output path");
		expect(existsSync(outputPath)).toBe(true);
		expect(readFileSync(outputPath, "utf8")).toBe("Mirror me\n");
	});

	it("excludes older exact duplicates from the initial parsed mirror by default", async () => {
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const oldFile = join(docs, "old.txt");
		const newFile = join(docs, "new.txt");
		writeFileSync(oldFile, "same canonical content\n");
		writeFileSync(newFile, "same canonical content\n");
		utimesSync(oldFile, new Date(1_000), new Date(1_000));
		utimesSync(newFile, new Date(2_000), new Date(2_000));
		const agent = new AutoRAGAgent({
			searchPaths: [docs],
			memoryPath: join(root, "memory.json"),
			workspacePath: root,
			lightfind: false,
			minSync: { autoInstall: false },
			dupey: {
				run: async () =>
					JSON.stringify({
						dir: docs,
						files: [
							{ path: "old.txt", content_hash: "same-content" },
							{ path: "new.txt", content_hash: "same-content" },
						],
						families: [],
						errors: [],
					}),
			},
		});

		await agent.refresh(true);
		const index = loadMirrorIndex(root);
		expect(index.entries["/docs/new.txt"]).toBeDefined();
		expect(index.entries["/docs/old.txt"]).toBeUndefined();
	});

	it("keeps the copy dupey ranks newest when internal timestamps disagree with filesystem mtime", async () => {
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const internalNewest = join(docs, "internal-newest.docx");
		const fsNewest = join(docs, "fs-newest.docx");
		const buffer = await createDocxFixture("Overlapping refund policy text\n");
		writeFileSync(internalNewest, buffer);
		writeFileSync(fsNewest, buffer);
		// Filesystem mtime says `fsNewest` is newer; dupey's internal-modified
		// ranking says `internalNewest` is newer. AutoRAG must follow dupey.
		utimesSync(internalNewest, new Date(1_000), new Date(1_000));
		utimesSync(fsNewest, new Date(2_000), new Date(2_000));
		const agent = new AutoRAGAgent({
			searchPaths: [docs],
			memoryPath: join(root, "memory.json"),
			workspacePath: root,
			lightfind: false,
			minSync: { autoInstall: false },
			dupey: {
				run: async (args) => {
					// Real dupey emits absolute paths under the directory it scanned, which
					// may be the realpath of `docs`; derive picks the same way.
					const scannedDir = args[1] ?? docs;
					const internalPick = join(scannedDir, "internal-newest.docx");
					const fsPick = join(scannedDir, "fs-newest.docx");
					return JSON.stringify({
						dir: scannedDir,
						files: [
							{ path: "internal-newest.docx", content_hash: "same-content" },
							{ path: "fs-newest.docx", content_hash: "same-content" },
						],
						families: [
							{
								id: 0,
								relation: "exact",
								files: [internalPick, fsPick],
								members: [],
								edges: [],
								pick: {
									ranked: [
										{
											path: internalPick,
											rank: 1,
											score: 1,
											reasons: [{ name: "internal_modified", detail: "newest" }],
										},
										{ path: fsPick, rank: 2, score: 0, reasons: [] },
									],
								},
							},
						],
						errors: [],
					});
				},
			},
		});

		await agent.refresh(true);
		const index = loadMirrorIndex(root);
		expect(index.entries["/docs/internal-newest.docx"]).toBeDefined();
		expect(index.entries["/docs/fs-newest.docx"]).toBeUndefined();
	});

	it("can disable exact duplicate exclusion", async () => {
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		writeFileSync(join(docs, "old.txt"), "same canonical content\n");
		writeFileSync(join(docs, "new.txt"), "same canonical content\n");
		const agent = new AutoRAGAgent({
			searchPaths: [docs],
			memoryPath: join(root, "memory.json"),
			workspacePath: root,
			lightfind: false,
			minSync: { autoInstall: false },
			excludeExactDuplicates: false,
		});

		await agent.refresh(true);
		const index = loadMirrorIndex(root);
		expect(index.entries["/docs/old.txt"]).toBeDefined();
		expect(index.entries["/docs/new.txt"]).toBeDefined();
	});

	it("refresh(true) syncs parsed markdown mirrors for PDF files without leaking source paths", async () => {
		// Given: a document source containing a minimal PDF with marker text.
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		writeFileSync(join(docs, "report.pdf"), createMinimalPdfBuffer(pdfMarker));
		const agent = new AutoRAGAgent({
			searchPaths: [docs],
			memoryPath: join(root, "memory.json"),
			workspacePath: root,
			lightfind: false,
			minSync: { autoInstall: false },
		});

		// When: the agent refreshes with hash verification enabled.
		await agent.refresh(true);
		const index = loadMirrorIndex(root);
		const outputPath = index.entries["/docs/report.pdf"]?.outputPath;

		// Then: the parsed mirror contains PDF text and persisted mirror artifacts stay source-path opaque.
		expect(outputPath).toBeDefined();
		if (!outputPath) throw new Error("expected parsed mirror output path for PDF");
		const parsedMarkdown = readFileSync(outputPath, "utf8");

		expect(parsedMarkdown).toContain(pdfMarker);
		expect(parsedMarkdown).not.toContain(docs);
	});

	it("refresh(true) keeps adjacent mirrors when a PDF cannot be parsed", async () => {
		// Given: a valid text file next to a malformed PDF.
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		writeFileSync(join(docs, "note.txt"), "Plain text survives bad PDF\n");
		writeFileSync(join(docs, "broken.pdf"), Buffer.from("not a pdf"));
		const agent = new AutoRAGAgent({
			searchPaths: [docs],
			memoryPath: join(root, "memory.json"),
			workspacePath: root,
			lightfind: false,
			minSync: { autoInstall: false },
		});

		// When: the collection refresh reaches the malformed PDF.
		await expect(agent.refresh(true)).resolves.toBeDefined();
		const index = loadMirrorIndex(root);
		const textOutput = index.entries["/docs/note.txt"]?.outputPath;

		// Then: the malformed PDF is skipped and the adjacent text mirror remains searchable.
		expect(index.entries["/docs/broken.pdf"]).toBeUndefined();
		expect(textOutput).toBeDefined();
		if (!textOutput) throw new Error("expected parsed mirror output path for adjacent text");
		expect(readFileSync(textOutput, "utf8")).toBe("Plain text survives bad PDF\n");
	});

	it("refresh(true) syncs parsed mirrors for registered document formats through the default parser interface", async () => {
		// Given: source files that represent the issue #12-#18 parser coverage.
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		writeFileSync(join(docs, "contract.docx"), await createDocxFixture("Mirror DOCX marker"));
		writeFileSync(join(docs, "slides.pptx"), await createPptxFixture("Mirror PPTX marker"));
		writeFileSync(join(docs, "sheet.xlsx"), await createXlsxFixture("Mirror XLSX marker"));
		writeFileSync(join(docs, "legacy.xls"), Buffer.from("unsupported xls"));
		writeFileSync(join(docs, "form.hwpx"), await createHwpxFixture("Mirror HWPX marker"));
		writeFileSync(join(docs, "thread.eml"), createEmlFixture("Mirror EML marker"));
		writeFileSync(join(docs, "korean.eml"), createEucKrEmlFixture("미러 메일 marker"));
		writeFileSync(join(docs, "korean.txt"), Buffer.from([0xc7, 0xd1, 0xb1, 0xdb]));
		writeFileSync(join(docs, "page.html"), createHtmlFixture("Mirror HTML marker"));
		writeFileSync(join(docs, "notice.htm"), createEncodedHtmlFixture("미러 공지 marker", "euc-kr"));
		writeFileSync(join(docs, "event.xhtml"), createXhtmlFixture("Mirror XHTML marker"));
		writeFileSync(join(docs, "legacy.hwp"), Buffer.from("unsupported hwp"));
		const agent = new AutoRAGAgent({
			searchPaths: [docs],
			memoryPath: join(root, "memory.json"),
			workspacePath: root,
			lightfind: false,
			minSync: { autoInstall: false },
		});

		// When: refresh drives the real default parser registry through mirror sync.
		await agent.refresh(true);
		const index = loadMirrorIndex(root);
		const rendered = Object.values(index.entries)
			.map((entry) => readFileSync(entry.outputPath, "utf8"))
			.join("\n");

		// Then: every supported document marker is present and mirror text is normalized.
		expect(rendered).toContain("Mirror DOCX marker");
		expect(rendered).toContain("Mirror PPTX marker");
		expect(rendered).toContain("Mirror XLSX marker");
		expect(rendered).toContain("Mirror HWPX marker");
		expect(rendered).toContain("Mirror EML marker");
		expect(rendered).toContain("미러 메일 marker");
		expect(rendered).toContain("Mirror HTML marker");
		expect(rendered).toContain("미러 공지 marker");
		expect(rendered).toContain("Mirror XHTML marker");
		expect(rendered).toContain("한글");
		expect(rendered).toBe(rendered.normalize("NFC"));
		expect(index.entries["/docs/legacy.hwp"]).toBeUndefined();
		expect(index.entries["/docs/legacy.xls"]).toBeUndefined();
	});
});
