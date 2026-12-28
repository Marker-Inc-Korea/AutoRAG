import { chmodSync, mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import JSZip from "jszip";
import { afterEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { MINSYNC_MIN_VERSION } from "../../src/minsync/version.ts";
import { createDefaultPageRenderer, supportsVisualPageRendering } from "../../src/parser/page-render.ts";
import { createMultiPagePdfBuffer } from "../fixtures/minimal-pdf.ts";
import { fakeMinSyncStageSimulatorPath } from "../helpers/fake-minsync.ts";

const PNG_MAGIC = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const tempDirs: string[] = [];

function installSearchableFakeMinSync(dir: string): string {
	mkdirSync(dir, { recursive: true });
	const bin = join(dir, "fake-minsync.mjs");
	writeFileSync(
		bin,
		`#!/usr/bin/env node
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join, relative } from "node:path";
const require = createRequire(import.meta.url);
const args = process.argv.slice(2);
const config = join(process.cwd(), ".minsync", "config.toml");
const cursor = join(process.cwd(), ".minsync", "cursor.json");

function walk(root, out = []) {
  if (!existsSync(root)) return out;
  for (const entry of readdirSync(root, { withFileTypes: true })) {
    const full = join(root, entry.name);
    if (entry.isDirectory()) walk(full, out);
    else if (entry.isFile()) out.push(full);
  }
  return out;
}

if (args[0] === "--version") {
  console.log("minsync ${MINSYNC_MIN_VERSION}");
} else if (args[0] === "stage") {
  const eq = args.find((a) => a.startsWith("--state-dir="));
  const idx = args.indexOf("--state-dir");
  const stateDir = eq ? eq.slice("--state-dir=".length) : idx >= 0 ? args[idx + 1] : args[1];
  require(${JSON.stringify(fakeMinSyncStageSimulatorPath)}).runStage({ stateDir });
} else if (args[0] === "init") {
  mkdirSync(dirname(config), { recursive: true });
  writeFileSync(config, "[embedder]\\nid = \\"none\\"\\n");
  console.log(JSON.stringify({ initialized: true }));
} else if (args[0] === "check") {
  console.log(JSON.stringify({ vectorstore_ok: true, embedder_ok: true }));
} else if (args[0] === "sync") {
  const files = walk(join(process.cwd(), "files"));
  mkdirSync(dirname(cursor), { recursive: true });
  writeFileSync(cursor, JSON.stringify({ ready: true, files: files.length }));
  console.log(JSON.stringify({ files_added: files.length, files_modified: 0, files_deleted: 0, chunks_added: files.length, chunks_deleted: 0 }));
} else if (args[0] === "query") {
  const q = (args[args.length - 1] ?? "").toLowerCase();
  const terms = q.split(/\\s+/).filter(Boolean);
  const filesRoot = join(process.cwd(), "files");
  const hits = [];
  for (const file of walk(filesRoot)) {
    const text = readFileSync(file, "utf8");
    const lower = text.toLowerCase();
    const score = terms.reduce((acc, term) => acc + (lower.includes(term) ? 1 : 0), 0);
    if (score > 0) {
      const rel = "files/" + relative(filesRoot, file).split("\\\\").join("/");
      hits.push({
        doc_id: createHash("sha256").update(rel).digest("hex"),
        path: rel,
        heading_path: rel,
        text: rel + "\\n" + text,
        score,
      });
    }
  }
  hits.sort((a, b) => b.score - a.score);
  console.log(JSON.stringify({ results: hits }));
} else {
  console.log(JSON.stringify({ ok: true }));
}
`,
	);
	chmodSync(bin, 0o755);
	return bin;
}

afterEach(() => {
	while (tempDirs.length > 0) {
		const dir = tempDirs.pop();
		if (dir !== undefined) rmSync(dir, { recursive: true, force: true });
	}
});

describe("default visual page renderer + end-to-end multi-mirror retrieval", () => {
	it("renders real multi-page PDF pages into PNG images with deterministic hashes", async () => {
		expect(supportsVisualPageRendering("/docs/a.pdf")).toBe(true);
		expect(supportsVisualPageRendering("/docs/a.hwpx")).toBe(true);
		expect(supportsVisualPageRendering("/docs/a.png")).toBe(true);
		expect(supportsVisualPageRendering("/docs/a.txt")).toBe(false);

		const pdf = createMultiPagePdfBuffer([["Page one summary"], ["Page two bar chart"], ["Page three appendix"]]);
		const renderer = createDefaultPageRenderer({ maxWidthPx: 512 });
		const pages = await renderer.renderPages({
			virtualPath: "/docs/deck.pdf",
			bytes: new Uint8Array(pdf),
		});

		expect(pages).toHaveLength(3);
		for (const [index, page] of pages.entries()) {
			expect(page.page).toBe(index + 1);
			expect(page.mimeType).toBe("image/png");
			expect(Array.from(page.data.slice(0, 8))).toEqual(PNG_MAGIC);
			expect(page.sha256).toMatch(/^[0-9a-f]{64}$/u);
		}
		// Distinct page content renders to distinct image hashes
		expect(pages[0]?.sha256).not.toBe(pages[1]?.sha256);

		// Subset rendering and deterministic hash reuse
		const subset = await renderer.renderPages({
			virtualPath: "/docs/deck.pdf",
			bytes: new Uint8Array(pdf),
			pageNumbers: [2],
		});
		expect(subset).toHaveLength(1);
		expect(subset[0]?.page).toBe(2);
		expect(subset[0]?.sha256).toBe(pages[1]?.sha256);
	});

	it("retrieves hits from BOTH base text mirror and visual supplement mirror via AutoRAGAgent", async () => {
		const root = realpathSync.native(mkdtempSync(join(tmpdir(), "autorag-visual-e2e-")));
		tempDirs.push(root);
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const pdfPath = join(docs, "metrics.pdf");
		writeFileSync(
			pdfPath,
			createMultiPagePdfBuffer([["Annual Operating Overview for Alpha Corp"], ["Figure 1 Quarterly Bar Chart"]]),
		);

		const fakeMinSync = installSearchableFakeMinSync(join(root, "fake-bin"));
		const agent = new AutoRAGAgent({
			searchPaths: [docs],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { binaryPath: fakeMinSync, autoInstall: false, embedder: { id: "none" } },
			lightfind: false,
			dupey: false,
			filee: false,
			visualParse: {
				enabled: true,
				gate: {
					fingerprint: "stub-gate:v2",
					judge: async ({ page }) => ({
						route: page === 2 ? "vlm" : "plain",
						visuallyRich: page === 2,
						probability: page === 2 ? 0.97 : 0.95,
						model: "typesafe/jev-1.13",
						backend: "openrouter",
					}),
				},
				extractor: {
					kind: "vlm",
					modelId: "stub/vlm",
					fingerprint: "stub-vlm:v1",
					extract: async ({ page }) => ({
						markdown: `Chart Data Page ${page}: QuantumWidget Q4 ARR reached 94.7M USD.`,
						extractorKind: "vlm",
						extractorModel: "stub/vlm",
					}),
				},
			},
		});

		// Stage 1 (default/onboarding refresh): runs ONLY fast base parsing — visual mirror must NOT exist yet!
		await agent.refresh(false, { methods: ["parsed", "minsync"] });
		const engine = agent.getRetrievalEngine();
		const beforeVisual = await engine.retrieve("QuantumWidget 94.7M", { topK: 10 });
		expect(beforeVisual.results.some((hit) => hit.content.includes("QuantumWidget"))).toBe(false);

		// Stage 2 (opt-in advanced visual parsing): layers visual/OCR mirror on top of Stage 1 mirrors!
		await agent.refreshVisual();

		const visualHits = await engine.retrieve("QuantumWidget 94.7M", { topK: 10 });
		const visualHit = visualHits.results.find((hit) => hit.content.includes("QuantumWidget"));
		expect(visualHit).toBeDefined();
		expect(visualHit?.source).toBe(realpathSync(pdfPath));
		expect(visualHit?.metadata?.mirrorKind).toBe("visual");
		expect(visualHit?.metadata?.pageStart).toBe(2);
		expect(visualHit?.metadata?.pageEnd).toBe(2);

		const textHits = await engine.retrieve("Alpha Corp", { topK: 10 });
		const textHit = textHits.results.find((hit) => hit.content.includes("Alpha Corp"));
		expect(textHit).toBeDefined();
		expect(textHit?.source).toBe(realpathSync(pdfPath));
		expect(textHit?.metadata?.mirrorKind).toBeUndefined();
		expect(textHit?.metadata?.pageStart).toBe(1);
	});
});

describe("embedded image extraction from PPTX and DOCX", () => {
	const IMAGE_TYPE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image";
	const SLIDE_TYPE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide";

	function rels(entries: readonly (readonly [target: string, type?: string, mode?: string])[]): string {
		const items = entries.map(
			([target, type = IMAGE_TYPE, mode], index) =>
				`<Relationship Id="rId${index + 1}" Type="${type}" Target="${target}"${mode === undefined ? "" : ` TargetMode="${mode}"`}/>`,
		);
		return `<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">${items.join("")}</Relationships>`;
	}

	async function archive(files: Record<string, string | Uint8Array>): Promise<Uint8Array> {
		const zip = new JSZip();
		for (const [name, content] of Object.entries(files)) zip.file(name, content);
		return zip.generateAsync({ type: "uint8array", compression: "DEFLATE" });
	}

	function deck(extra: Record<string, string | Uint8Array> = {}): Promise<Uint8Array> {
		return archive({
			"ppt/presentation.xml":
				'<p:presentation xmlns:p="p" xmlns:r="r"><p:sldIdLst><p:sldId id="256" r:id="rId1"/><p:sldId id="257" r:id="rId2"/></p:sldIdLst></p:presentation>',
			"ppt/_rels/presentation.xml.rels": rels([
				["slides/slide2.xml", SLIDE_TYPE],
				["slides/slide1.xml", SLIDE_TYPE],
			]),
			"ppt/slides/slide1.xml": "<p:sld/>",
			"ppt/slides/slide2.xml": "<p:sld/>",
			"ppt/slides/_rels/slide2.xml.rels": rels([
				["../media/first.png"],
				["/ppt/media/second.jpeg"],
				["https://example.com/remote.png", IMAGE_TYPE, "External"],
			]),
			"ppt/slides/_rels/slide1.xml.rels": rels([
				["../media/first.png"],
				["../media/logo-copy.png"],
				["../media/vector.wmf"],
				["../media/third.webp"],
				[
					"../slideLayouts/slideLayout1.xml",
					"http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout",
				],
			]),
			"ppt/slideLayouts/_rels/slideLayout1.xml.rels": rels([["../media/layout.png"]]),
			"ppt/slideMasters/_rels/slideMaster1.xml.rels": rels([["../media/master.png"]]),
			"ppt/media/first.png": "first",
			"ppt/media/logo-copy.png": "first",
			"ppt/media/second.jpeg": "second",
			"ppt/media/third.webp": "third",
			"ppt/media/vector.wmf": "vector",
			"ppt/media/layout.png": "layout",
			"ppt/media/master.png": "master",
			...extra,
		});
	}

	async function extract(
		virtualPath: string,
		bytes: Uint8Array,
		options: { readonly pageNumbers?: readonly number[]; readonly maxPagesPerFile?: number } = {},
	) {
		const warnings: (number | undefined)[] = [];
		const pages = await createDefaultPageRenderer({ embeddedImages: true }).renderPages({
			virtualPath,
			bytes,
			...options,
			onWarning: (_message, page) => warnings.push(page),
		});
		return {
			warnings,
			images: pages.map((page) => [page.page, page.part, page.mimeType, Buffer.from(page.data).toString("utf8")]),
			hashes: pages.map((page) => page.sha256),
		};
	}

	it("leaves the default renderer unchanged and opts PPTX and DOCX in only when asked", async () => {
		const standard = createDefaultPageRenderer();
		const disabled = createDefaultPageRenderer({ embeddedImages: false });
		const embedded = createDefaultPageRenderer({ embeddedImages: true });
		expect(standard.fingerprint).toBe("default-page-renderer:v1:w1024:p50");
		expect(disabled.fingerprint).toBe(standard.fingerprint);
		expect(embedded.fingerprint).toBe(`${standard.fingerprint}:emb1`);
		for (const path of ["/docs/a.pptx", "/docs/a.docx"]) {
			expect([standard.supports(path), disabled.supports(path), embedded.supports(path)]).toEqual([
				false,
				false,
				true,
			]);
		}
		expect([embedded.supports("/docs/a.pdf"), embedded.supports("/docs/a.xlsx")]).toEqual([true, false]);
		expect(await standard.renderPages({ virtualPath: "/docs/a.pptx", bytes: await deck() })).toEqual([]);
	});

	it("extracts slide images in presentation order, once per distinct image, and skips other formats", async () => {
		const bytes = await deck();
		const all = await extract("/docs/a.pptx", bytes);
		expect(all.images).toEqual([
			[1, 1, "image/png", "first"],
			[1, 2, "image/jpeg", "second"],
			[2, 1, "image/webp", "third"],
		]);
		expect(all.warnings).toEqual([2, undefined]);

		const second = await extract("/docs/a.pptx", bytes, { pageNumbers: [2] });
		expect(second.images).toEqual([[2, 1, "image/webp", "third"]]);
		expect(second.hashes).toEqual(all.hashes.slice(2));
		expect((await extract("/docs/a.pptx", bytes, { pageNumbers: [3] })).images).toEqual([]);

		const capped = await extract("/docs/a.pptx", bytes, { maxPagesPerFile: 2 });
		expect(capped.images).toEqual(all.images.slice(0, 2));
		expect(capped.warnings).toEqual([2, 2, undefined]);
	});

	it("numbers slides by file name when the deck has no presentation part", async () => {
		const bytes = await archive({
			"ppt/slides/slide10.xml": "<p:sld/>",
			"ppt/slides/slide2.xml": "<p:sld/>",
			"ppt/slides/slide3.xml": "<p:sld/>",
			"ppt/slides/_rels/slide10.xml.rels": rels([["../media/ten.png"]]),
			"ppt/slides/_rels/slide2.xml.rels": rels([["../media/two.png"]]),
			"ppt/media/ten.png": "ten",
			"ppt/media/two.png": "two",
		});
		expect((await extract("/docs/a.pptx", bytes)).images).toEqual([
			[1, 1, "image/png", "two"],
			[3, 1, "image/png", "ten"],
		]);
	});

	it("extracts body images of a DOCX as parts of page 1 and ignores header images", async () => {
		const bytes = await archive({
			"word/document.xml": "<w:document/>",
			"word/_rels/document.xml.rels": rels([["media/image1.png"], ["media/empty.png"], ["/word/media/image2.png"]]),
			"word/_rels/header1.xml.rels": rels([["media/logo.png"]]),
			"word/media/image1.png": "one",
			"word/media/image2.png": "two",
			"word/media/empty.png": "",
			"word/media/logo.png": "logo",
		});
		const body = await extract("/docs/a.docx", bytes);
		expect(body.images).toEqual([
			[1, 1, "image/png", "one"],
			[1, 2, "image/png", "two"],
		]);
		expect(body.warnings).toEqual([1, undefined]);
		expect((await extract("/docs/a.docx", bytes, { pageNumbers: [2] })).images).toEqual([]);
	});

	it("skips an image over the per-image cap and stops at the total cap", async () => {
		const filled = (bytes: number, value: number) => new Uint8Array(bytes).fill(value);
		const names = ["a", "b", "c", "d", "e", "f"];
		const bytes = await archive({
			"word/_rels/document.xml.rels": rels([
				["media/huge.png"],
				["media/small.png"],
				...names.map((name) => [`media/${name}.png`] as const),
			]),
			"word/media/huge.png": filled(10_000_001, 1),
			"word/media/small.png": "small",
			...Object.fromEntries(names.map((name, index) => [`word/media/${name}.png`, filled(9_999_999, index + 2)])),
		});
		const renderer = createDefaultPageRenderer({ embeddedImages: true });
		const warnings: (number | undefined)[] = [];
		const pages = await renderer.renderPages({
			virtualPath: "/docs/a.docx",
			bytes,
			onWarning: (_message, page) => warnings.push(page),
		});
		expect(pages.map((page) => [page.part, page.data.byteLength])).toEqual([
			[1, 5],
			[2, 9_999_999],
			[3, 9_999_999],
			[4, 9_999_999],
			[5, 9_999_999],
			[6, 9_999_999],
		]);
		expect(warnings).toEqual([1, 1, undefined]);
	});
});
