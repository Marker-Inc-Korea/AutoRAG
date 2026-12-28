import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createParsedMirrorMapper, runMirrorGrep } from "../../src/agent/parsed-mirror-tools.ts";
import { coalesceCrossMirrorPageHits } from "../../src/minsync/method.ts";
import { minSyncDocumentPath, minSyncVisualDocumentPath, minSyncWorkspaceRoot } from "../../src/minsync/paths.ts";
import { buildMinSyncPathMap, syncMinSyncWorkspace } from "../../src/minsync/workspace.ts";
import {
	detectMirrorStaleness,
	loadMirrorIndex,
	parsedVisualManifestPath,
	parsedVisualOutputPath,
	readPagesSidecar,
	syncParsedMirrors,
} from "../../src/mirror/index.ts";
import {
	accumulateVisualPages,
	compareVisualPageKeys,
	loadVisualManifest,
	renderVisualMirrorMarkdown,
	saveVisualManifest,
	syncVisualMirrorForFile,
	type VisualMirrorManifest,
	type VisualMirrorSyncOptions,
	type VisualPageRecord,
} from "../../src/mirror/visual-mirror.ts";
import { ParseError } from "../../src/parser/errors.ts";
import type { PageRenderer, RenderedPage } from "../../src/parser/page-render.ts";
import { joinPages } from "../../src/parser/pages.ts";
import { ParserRegistry } from "../../src/parser/registry.ts";
import { type ParseInput, type ParseOutput, Parser } from "../../src/parser/types.ts";
import type { VisualPageExtractor } from "../../src/parser/visual-extractor.ts";
import type { VisualPageGate } from "../../src/parser/visual-gate.ts";
import { useSecretRedaction } from "../helpers/secret-redaction.ts";

class StubPagedPdfParser extends Parser {
	readonly name = "stub-pdf";
	readonly extensions = [".pdf"] as const;

	async parse(input: ParseInput): Promise<ParseOutput> {
		const raw = Buffer.from(input.bytes).toString("utf8");
		const pages = raw.split("\f").map((text, idx) => ({ page: idx + 1, markdown: text.trim() }));
		const joined = joinPages(pages, "layout", pages.length);
		return {
			markdown: joined.markdown,
			...(joined.pages ? { pages: joined.pages } : {}),
		};
	}
}

function fakeRenderedPage(page: number, marker: string): RenderedPage {
	const data = new Uint8Array(Buffer.from(`PNG:${page}:${marker}`));
	return {
		page,
		data,
		mimeType: "image/png",
		sha256: `sha:${page}:${marker}`,
	};
}

let root: string;
let docs: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-visual-mirror-test-"));
	docs = join(root, "docs");
	mkdirSync(docs, { recursive: true });
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

useSecretRedaction();

describe("visual-rich page gating and multi-mirror incremental sync", () => {
	it("gates per page, creates a second visual mirror for visually rich pages only, and reuses cache incrementally", async () => {
		const pdfPath = join(docs, "quarterly.pdf");
		// Keep a sibling file so deleting quarterly.pdf does not trigger empty-root preservation.
		writeFileSync(join(docs, "readme.txt"), "Quarterly workspace notes");
		// 3 pages separated by form-feed (\f): page 1 text, page 2 chart, page 3 text
		writeFileSync(pdfPath, "Page 1 executive summary\fPage 2 chart caption only\fPage 3 appendix");

		let pageMarkers: Record<number, string> = { 1: "text-v1", 2: "chart-v1", 3: "text-v1" };
		const renderer: PageRenderer = {
			fingerprint: "stub-renderer:v1",
			supports: (virtualPath) => virtualPath.endsWith(".pdf"),
			renderPages: vi.fn(async ({ pageNumbers }) => {
				const wanted = pageNumbers ?? [1, 2, 3];
				return wanted.map((p: number) => fakeRenderedPage(p, pageMarkers[p] ?? "blank"));
			}),
		};

		const gateJudge = vi.fn(async ({ image }) => {
			const tag = Buffer.from(image.data).toString("utf8");
			const rich = tag.includes("chart");
			return {
				route: rich ? ("vlm" as const) : ("plain" as const),
				visuallyRich: rich,
				probability: rich ? 0.96 : 0.04,
				model: "dec-1",
				backend: "bivia",
			};
		});
		const gate: VisualPageGate = { fingerprint: "bivia:dec-1:0.6:v1", judge: gateJudge };

		const extractFn = vi.fn(async ({ page, image }) => {
			const tag = Buffer.from(image.data).toString("utf8");
			return {
				markdown: `Extracted chart values on page ${page} (${tag}): Revenue = 48.2M`,
				extractorKind: "vlm" as const,
				extractorModel: "openrouter/google/gemini-3.5-flash-lite",
			};
		});
		const extractor: VisualPageExtractor = {
			kind: "vlm",
			modelId: "openrouter/google/gemini-3.5-flash-lite",
			fingerprint: "vlm:openrouter/google/gemini-3.5-flash-lite:v1",
			extract: extractFn,
		};

		const registry = new ParserRegistry([new StubPagedPdfParser()]);
		const visualParse: VisualMirrorSyncOptions = { renderer, gate, extractor };

		// 1. First sync: gates all 3 pages, extracts ONLY page 2
		const first = await syncParsedMirrors({ root, searchPaths: [docs], registry, visualParse });
		expect(first.written).toBe(1);
		expect(gateJudge).toHaveBeenCalledTimes(3);
		expect(extractFn).toHaveBeenCalledTimes(1);
		expect(extractFn).toHaveBeenCalledWith(expect.objectContaining({ page: 2 }));

		const virtualPath = "/docs/quarterly.pdf";
		const index = loadMirrorIndex(root);
		const baseMirrorPath = index.entries[virtualPath]!.outputPath;
		const visualMirrorPath = parsedVisualOutputPath(root, virtualPath);
		expect(existsSync(baseMirrorPath)).toBe(true);
		expect(existsSync(visualMirrorPath)).toBe(true);

		const visualMarkdown = readFileSync(visualMirrorPath, "utf8");
		expect(visualMarkdown).toContain("Revenue = 48.2M");
		expect(visualMarkdown).not.toContain("Page 1 executive summary");

		// Visual mirror has its own layout pages sidecar pointing to exact page 2
		const visualPages = readPagesSidecar(visualMirrorPath, visualMarkdown);
		expect(visualPages?.mode).toBe("layout");
		expect(visualPages?.spans).toHaveLength(1);
		expect(visualPages?.spans[0]?.page).toBe(2);

		// 2. Second sync with unchanged file: 0 gate calls, 0 extract calls!
		gateJudge.mockClear();
		extractFn.mockClear();
		const second = await syncParsedMirrors({ root, searchPaths: [docs], registry, visualParse });
		expect(second.written).toBe(0);
		expect(gateJudge).not.toHaveBeenCalled();
		expect(extractFn).not.toHaveBeenCalled();

		// 3. Edit source so ONLY page 3 becomes a chart (pages 1 and 2 images stay identical!)
		await new Promise((r) => setTimeout(r, 20));
		writeFileSync(pdfPath, "Page 1 executive summary\fPage 2 chart caption only\fPage 3 new diagram");
		pageMarkers = { 1: "text-v1", 2: "chart-v1", 3: "chart-diagram-v2" };
		gateJudge.mockClear();
		extractFn.mockClear();

		const third = await syncParsedMirrors({ root, searchPaths: [docs], registry, visualParse });
		expect(third.written).toBe(1);
		// Only page 3 changed imageSha256/baseTextSha256 -> pages 1 and 2 reused from manifest!
		expect(gateJudge).toHaveBeenCalledTimes(1);
		expect(gateJudge).toHaveBeenCalledWith(expect.objectContaining({ page: 3 }));
		expect(extractFn).toHaveBeenCalledTimes(1);
		expect(extractFn).toHaveBeenCalledWith(expect.objectContaining({ page: 3 }));

		const updatedVisualMarkdown = readFileSync(visualMirrorPath, "utf8");
		expect(updatedVisualMarkdown).toContain("Extracted chart values on page 2");
		expect(updatedVisualMarkdown).toContain("Extracted chart values on page 3");
		const updatedVisualPages = readPagesSidecar(visualMirrorPath, updatedVisualMarkdown);
		expect(updatedVisualPages?.spans.map((s) => s.page)).toEqual([2, 3]);

		// 4. MinSync workspace stages BOTH mirrors for the single source file and maps both back to original sourcePath
		const ws = minSyncWorkspaceRoot(root);
		const staged = syncMinSyncWorkspace(root, { workspacePath: ws });
		const stagedText = minSyncDocumentPath(ws, virtualPath);
		const stagedVisual = minSyncVisualDocumentPath(ws, virtualPath);
		expect(existsSync(stagedText)).toBe(true);
		expect(existsSync(stagedVisual)).toBe(true);
		expect(staged.entries.some((e) => e.minSyncPath === stagedText)).toBe(true);
		expect(staged.entries.some((e) => e.minSyncPath === stagedVisual)).toBe(true);

		const pathMap = buildMinSyncPathMap(root, ws);
		const textMapped = pathMap.get(stagedText);
		const visualMapped = pathMap.get(stagedVisual);
		expect(textMapped?.virtualPath).toBe(virtualPath);
		expect(textMapped?.mirrorKind).toBe("text");
		expect(visualMapped?.virtualPath).toBe(virtualPath);
		expect(visualMapped?.sourcePath).toBe(pdfPath);
		expect(visualMapped?.mirrorKind).toBe("visual");
		expect(visualMapped?.parsedOutputPath).toBe(visualMirrorPath);

		// 5. ParsedMirrorMapper resolves staged visual mirror back to original source and locates its page
		const mapper = createParsedMirrorMapper({ workspaceRoot: root, searchPaths: [docs] });
		const resolved = mapper.toSourcePath(stagedVisual);
		expect(resolved?.virtualPath).toBe(virtualPath);
		expect(resolved?.pagesMirrorPath).toBe(visualMirrorPath);
		const lineOfPage3 = updatedVisualMarkdown.split("\n").findIndex((l) => l.includes("page 3")) + 1;
		const located = mapper.locateLine(stagedVisual, lineOfPage3);
		expect(located?.pageStart).toBe(3);
		expect(located?.pageEnd).toBe(3);

		// 6. Delete source file -> both base mirror, visual mirror, visual manifest, and staged files are cleaned up
		unlinkSync(pdfPath);
		await syncParsedMirrors({ root, searchPaths: [docs], registry, visualParse });
		expect(existsSync(visualMirrorPath)).toBe(false);
		expect(existsSync(parsedVisualManifestPath(root, virtualPath))).toBe(false);
		syncMinSyncWorkspace(root, { workspacePath: ws });
		expect(existsSync(stagedText)).toBe(false);
		expect(existsSync(stagedVisual)).toBe(false);
	});

	it("enriches already-indexed files when visualParse is enabled later without requiring force", async () => {
		const pdfPath = join(docs, "existing.pdf");
		writeFileSync(pdfPath, "Cover page\fFinancial chart page");
		const registry = new ParserRegistry([new StubPagedPdfParser()]);

		// Initial sync WITHOUT visualParse
		await syncParsedMirrors({ root, searchPaths: [docs], registry });
		const virtualPath = "/docs/existing.pdf";
		expect(existsSync(parsedVisualOutputPath(root, virtualPath))).toBe(false);

		// Later sync WITH visualParse enabled (force = false)
		const onBatch = vi.fn(async () => undefined);
		const renderer: PageRenderer = {
			fingerprint: "stub-renderer:v1",
			supports: (vp) => vp.endsWith(".pdf"),
			renderPages: async () => [fakeRenderedPage(1, "cover"), fakeRenderedPage(2, "chart")],
		};
		const gate: VisualPageGate = {
			fingerprint: "bivia:dec-1:0.6:v1",
			judge: async ({ page }) => ({
				route: page === 2 ? "ocr" : "plain",
				visuallyRich: page === 2,
				probability: page === 2 ? 0.92 : 0.05,
				model: "dec-1",
				backend: "bivia",
			}),
		};
		const extractor: VisualPageExtractor = {
			kind: "ocr",
			modelId: "tesseract:en",
			fingerprint: "ocr:tesseract:en:v1",
			extract: async ({ page }) => ({
				markdown: `OCR chart page ${page}: CAGR 19.4%`,
				extractorKind: "ocr",
				extractorModel: "tesseract:en",
			}),
		};

		const second = await syncParsedMirrors({
			root,
			searchPaths: [docs],
			registry,
			visualParse: { renderer, gate, extractor },
			onBatch,
		});
		expect(second.written).toBe(1);
		expect(onBatch).toHaveBeenCalled();
		const visualPath = parsedVisualOutputPath(root, virtualPath);
		expect(existsSync(visualPath)).toBe(true);
		expect(readFileSync(visualPath, "utf8")).toContain("CAGR 19.4%");
		expect(loadVisualManifest(root, virtualPath)?.pages["2"]?.visuallyRich).toBe(true);
	});

	it("supports targeted incremental accumulation of specific pages onto an existing visual mirror", async () => {
		const pdfPath = join(docs, "manual.pdf");
		writeFileSync(pdfPath, "P1\fP2\fP3\fP4");
		const virtualPath = "/docs/manual.pdf";
		const renderer: PageRenderer = {
			fingerprint: "stub-renderer:v1",
			supports: () => true,
			renderPages: async ({ pageNumbers }) =>
				(pageNumbers ?? [1, 2, 3, 4]).map((p) => fakeRenderedPage(p, `img-${p}`)),
		};
		const extractor: VisualPageExtractor = {
			kind: "vlm",
			modelId: "openrouter/google/gemini-3.5-flash-lite",
			fingerprint: "vlm:gemini:v1",
			extract: async ({ page }) => ({
				markdown: `Visual details for page ${page}`,
				extractorKind: "vlm",
				extractorModel: "openrouter/google/gemini-3.5-flash-lite",
			}),
		};

		await accumulateVisualPages({
			root,
			virtualPath,
			sourcePath: pdfPath,
			sourceVersion: "100:1",
			bytes: readFileSync(pdfPath),
			pageNumbers: [2],
			pageCount: 4,
			renderer,
			extractor,
		});
		expect(readFileSync(parsedVisualOutputPath(root, virtualPath), "utf8")).toContain("Visual details for page 2");

		// Accumulate page 4 onto the SAME visual mirror — page 2 must be preserved!
		await accumulateVisualPages({
			root,
			virtualPath,
			sourcePath: pdfPath,
			sourceVersion: "100:1",
			bytes: readFileSync(pdfPath),
			pageNumbers: [4],
			pageCount: 4,
			renderer,
			extractor,
		});
		const combined = readFileSync(parsedVisualOutputPath(root, virtualPath), "utf8");
		expect(combined).toContain("Visual details for page 2");
		expect(combined).toContain("Visual details for page 4");
		const pages = readPagesSidecar(parsedVisualOutputPath(root, virtualPath), combined);
		expect(pages?.spans.map((s) => s.page)).toEqual([2, 4]);
	});

	it("handles simultaneous multi-file add, modify, delete, visual-removal, parse-failure, staleness, and single-file grep across both mirrors", async () => {
		class FailingOnCorruptParser extends StubPagedPdfParser {
			override async parse(input: ParseInput): Promise<ParseOutput> {
				if (Buffer.from(input.bytes).toString("utf8").includes("CORRUPT")) {
					throw new ParseError(this.name, input.virtualPath, new Error("corrupt pdf"));
				}
				return super.parse(input);
			}
		}

		// Seed 6 files: a(visual), b(text), c(visual->will delete), d(text->will delete), e(visual->will become text), f(visual->will corrupt)
		writeFileSync(join(docs, "a.pdf"), "A intro\fA CHART_TOKEN");
		writeFileSync(join(docs, "b.pdf"), "B plain page 1\fB plain page 2");
		writeFileSync(join(docs, "c.pdf"), "C CHART_OLD");
		writeFileSync(join(docs, "d.pdf"), "D plain");
		writeFileSync(join(docs, "e.pdf"), "E CHART_TEMP");
		writeFileSync(join(docs, "f.pdf"), "F CHART_VALID_INITIAL");

		const renderer: PageRenderer = {
			fingerprint: "churn-renderer:v1",
			supports: (vp) => vp.endsWith(".pdf"),
			renderPages: async ({ bytes, pageNumbers }) => {
				const rawPages = Buffer.from(bytes).toString("utf8").split("\f");
				const wanted = pageNumbers ?? rawPages.map((_, idx) => idx + 1);
				return wanted.map((p) => fakeRenderedPage(p, rawPages[p - 1] ?? ""));
			},
		};
		const gateJudge = vi.fn(async ({ image }: { readonly image: { readonly data: Uint8Array } }) => {
			const text = Buffer.from(image.data).toString("utf8");
			const rich = text.includes("CHART_");
			return {
				route: rich ? ("vlm" as const) : ("plain" as const),
				visuallyRich: rich,
				probability: rich ? 0.95 : 0.05,
				model: "typesafe/jev-1.13",
				backend: "openrouter",
			};
		});
		const extractFn = vi.fn(
			async ({ page, image }: { readonly page: number; readonly image: { readonly data: Uint8Array } }) => {
				const text = Buffer.from(image.data).toString("utf8");
				return {
					markdown: `Visual extraction p.${page}: ${text.replace(/^PNG:\d+:/u, "")}`,
					extractorKind: "vlm" as const,
					extractorModel: "openrouter/google/gemini-3.5-flash-lite",
				};
			},
		);

		const registry = new ParserRegistry([new FailingOnCorruptParser()]);
		const visualParse: VisualMirrorSyncOptions = {
			renderer,
			gate: { fingerprint: "jev-1.13:v1", judge: gateJudge },
			extractor: { kind: "vlm", modelId: "gemini", fingerprint: "gemini:v1", extract: extractFn },
			concurrency: 3,
		};
		const ws = minSyncWorkspaceRoot(root);

		// 1. Initial sync WITHOUT visualParse, then check staleness WITH visualParse -> must report visual-parse-pending!
		await syncParsedMirrors({ root, searchPaths: [docs], registry, batchSize: 2 });
		const staleBefore = await detectMirrorStaleness({ root, searchPaths: [docs], registry, visualParse });
		expect(staleBefore.length).toBe(6);
		expect(staleBefore.every((d) => d.reason === "visual-parse-pending")).toBe(true);

		// 2. Sync WITH visualParse and per-batch MinSync staging (batchSize = 2)
		let batchRuns = 0;
		await syncParsedMirrors({
			root,
			searchPaths: [docs],
			registry,
			visualParse,
			batchSize: 2,
			onBatch: async () => {
				batchRuns += 1;
				syncMinSyncWorkspace(root, { workspacePath: ws });
				return undefined;
			},
		});
		expect(batchRuns).toBeGreaterThanOrEqual(3);
		expect(await detectMirrorStaleness({ root, searchPaths: [docs], registry, visualParse })).toEqual([]);
		expect(existsSync(minSyncVisualDocumentPath(ws, "/docs/a.pdf"))).toBe(true);
		expect(existsSync(minSyncVisualDocumentPath(ws, "/docs/b.pdf"))).toBe(false);
		expect(existsSync(minSyncVisualDocumentPath(ws, "/docs/c.pdf"))).toBe(true);
		expect(existsSync(minSyncVisualDocumentPath(ws, "/docs/e.pdf"))).toBe(true);
		expect(existsSync(minSyncVisualDocumentPath(ws, "/docs/f.pdf"))).toBe(true);

		// Verify single-file grep AND glob-filtered grep find hits inside BOTH base and visual mirrors!
		const mapper = createParsedMirrorMapper({ workspaceRoot: root, searchPaths: [docs] });
		const fileTarget = mapper.toMirrorTarget(join(docs, "a.pdf"));
		expect(fileTarget?.kind).toBe("file");
		const singleFileGrep = await runMirrorGrep({
			mapper,
			target: fileTarget!,
			pattern: "Visual extraction p\\.2",
		});
		expect(singleFileGrep.matchCount).toBe(1);
		expect(singleFileGrep.output).toContain("p.2");

		const globGrep = await runMirrorGrep({
			mapper,
			target: mapper.toMirrorTarget(docs)!,
			pattern: "CHART_TOKEN",
			glob: "*.pdf",
		});
		// Matches BOTH base mirror and visual mirror of a.pdf
		expect(globGrep.matchCount).toBe(2);

		// 3. Simultaneous churn: add g(visual) & h(text), delete c & d, edit a(add p.3 visual keeping p.1/p.2 cached),
		// edit e(no longer visual), corrupt f(parse failure)
		await new Promise((r) => setTimeout(r, 25));
		unlinkSync(join(docs, "c.pdf"));
		unlinkSync(join(docs, "d.pdf"));
		writeFileSync(join(docs, "a.pdf"), "A intro\fA CHART_TOKEN\fA CHART_NEW_P3");
		writeFileSync(join(docs, "e.pdf"), "E plain text now");
		writeFileSync(join(docs, "f.pdf"), "CORRUPT");
		writeFileSync(join(docs, "g.pdf"), "G cover\fG CHART_ADDED");
		writeFileSync(join(docs, "h.pdf"), "H plain added");

		gateJudge.mockClear();
		extractFn.mockClear();
		await syncParsedMirrors({
			root,
			searchPaths: [docs],
			registry,
			visualParse,
			batchSize: 2,
			onBatch: async () => {
				syncMinSyncWorkspace(root, { workspacePath: ws });
				return undefined;
			},
		});

		// Deleted files c & d: both base and visual mirrors + manifests + staged files are gone
		expect(existsSync(minSyncDocumentPath(ws, "/docs/c.pdf"))).toBe(false);
		expect(existsSync(minSyncVisualDocumentPath(ws, "/docs/c.pdf"))).toBe(false);
		expect(existsSync(parsedVisualManifestPath(root, "/docs/c.pdf"))).toBe(false);
		expect(existsSync(minSyncDocumentPath(ws, "/docs/d.pdf"))).toBe(false);

		// Corrupted file f: stale visual mirror and manifest were removed by skipFile
		expect(existsSync(parsedVisualOutputPath(root, "/docs/f.pdf"))).toBe(false);
		expect(existsSync(parsedVisualManifestPath(root, "/docs/f.pdf"))).toBe(false);
		expect(existsSync(minSyncVisualDocumentPath(ws, "/docs/f.pdf"))).toBe(false);

		// File e became plain text: base mirror remains, visual mirror cleanly removed
		expect(existsSync(minSyncDocumentPath(ws, "/docs/e.pdf"))).toBe(true);
		expect(existsSync(minSyncVisualDocumentPath(ws, "/docs/e.pdf"))).toBe(false);

		// File a: pages 1 & 2 reused from cache; page 3 accumulated!
		const aVisual = readFileSync(minSyncVisualDocumentPath(ws, "/docs/a.pdf"), "utf8");
		expect(aVisual).toContain("CHART_TOKEN");
		expect(aVisual).toContain("CHART_NEW_P3");
		const aPages = readPagesSidecar(parsedVisualOutputPath(root, "/docs/a.pdf"), aVisual);
		expect(aPages?.spans.map((s) => s.page)).toEqual([2, 3]);

		// Added files g & h: g has BOTH mirrors, h has ONLY base mirror
		expect(existsSync(minSyncDocumentPath(ws, "/docs/g.pdf"))).toBe(true);
		expect(existsSync(minSyncVisualDocumentPath(ws, "/docs/g.pdf"))).toBe(true);
		expect(existsSync(minSyncDocumentPath(ws, "/docs/h.pdf"))).toBe(true);
		expect(existsSync(minSyncVisualDocumentPath(ws, "/docs/h.pdf"))).toBe(false);

		// Unchanged file b was NOT re-gated during churn!
		const gatedImages = gateJudge.mock.calls.map(([arg]) => Buffer.from(arg.image.data).toString("utf8"));
		expect(gatedImages.some((s) => s.includes("B plain"))).toBe(false);
		// Pages 1 & 2 of a.pdf were NOT re-gated!
		expect(gatedImages.some((s) => s.includes("A intro"))).toBe(false);
		expect(gatedImages.some((s) => s.includes("CHART_TOKEN"))).toBe(false);
		// Only genuinely new/changed pages were gated: a p.3, e p.1, g p.1-2, h p.1 = 5 calls total!
		expect(gateJudge).toHaveBeenCalledTimes(5);
	});

	it("masks secrets the extractor reads off a page image before the visual mirror and manifest are written", async () => {
		const token = `ghp_${"a1B2c3D4e5F6g7H8i9J0kLmNoPqRsTuVwXyZ"}`;
		writeFileSync(join(docs, "readme.txt"), "workspace notes");
		const pdfPath = join(docs, "console.pdf");
		writeFileSync(pdfPath, "Page 1 console screenshot");
		const renderer: PageRenderer = {
			fingerprint: "stub-renderer:v1",
			supports: (virtualPath) => virtualPath.endsWith(".pdf"),
			renderPages: vi.fn(async ({ pageNumbers }) =>
				(pageNumbers ?? [1]).map((p: number) => fakeRenderedPage(p, "chart")),
			),
		};
		const gate: VisualPageGate = {
			fingerprint: "gate:v1",
			judge: vi.fn(async () => ({
				route: "vlm" as const,
				visuallyRich: true,
				probability: 0.99,
				model: "dec-1",
				backend: "bivia",
			})),
		};
		const extractor: VisualPageExtractor = {
			kind: "vlm",
			modelId: "stub/vlm",
			fingerprint: "vlm:stub:v1",
			extract: vi.fn(async () => ({
				markdown: `Console\n\nGITHUB_TOKEN=${token}\nYour verification code is 482916\nRelease date 2026-11-30, tokenizer: cl100k_base`,
				extractorKind: "vlm" as const,
				extractorModel: "stub/vlm",
			})),
		};
		const registry = new ParserRegistry([new StubPagedPdfParser()]);
		await syncParsedMirrors({ root, searchPaths: [docs], registry, visualParse: { renderer, gate, extractor } });

		const virtualPath = "/docs/console.pdf";
		const mirror = readFileSync(parsedVisualOutputPath(root, virtualPath), "utf8");
		const manifest = readFileSync(parsedVisualManifestPath(root, virtualPath), "utf8");
		for (const text of [mirror, manifest]) {
			expect(text).not.toContain(token);
			expect(text).not.toContain("482916");
			expect(text).toContain("[REDACTED:");
		}
		expect(mirror).toContain("Release date 2026-11-30");
		expect(mirror).toContain("tokenizer: cl100k_base");
	});

	it("coalesces same-page text + visual hits into one slot without crowding out other pages", () => {
		const coalesced = coalesceCrossMirrorPageHits([
			{
				id: "1",
				source: "/docs/report.pdf",
				content: "Page 7 prose text",
				score: 0.95,
				metadata: { pageStart: 7, pageEnd: 7 },
			},
			{
				id: "2",
				source: "/docs/report.pdf",
				content: "Page 7 bar chart: Q4 = 48.2M",
				score: 0.9,
				metadata: { pageStart: 7, pageEnd: 7, mirrorKind: "visual" },
			},
			{
				id: "3",
				source: "/docs/report.pdf",
				content: "Page 7 chart footnote: USD millions",
				score: 0.85,
				metadata: { pageStart: 7, pageEnd: 7, mirrorKind: "visual" },
			},
			{
				id: "4",
				source: "/docs/report.pdf",
				content: "Page 12 conclusion",
				score: 0.7,
				metadata: { pageStart: 12, pageEnd: 12 },
			},
		]);
		expect(coalesced).toHaveLength(2);
		expect(coalesced[0]?.content).toContain("Page 7 prose text");
		expect(coalesced[0]?.content).toContain("Page 7 bar chart: Q4 = 48.2M");
		expect(coalesced[0]?.content).toContain("Page 7 chart footnote");
		expect(coalesced[0]?.metadata?.hasVisualComplement).toBe(true);
		expect(coalesced[1]?.metadata?.pageStart).toBe(12);
	});

	it("dispatches 3-way routes in one file: vlm -> VLM extractor, ocr -> OCR extractor, plain -> skipped", async () => {
		const pdfPath = join(docs, "mixed-3way.pdf");
		writeFileSync(pdfPath, "Plain prose page 1\fScanned form page 2\fRevenue bar chart page 3");
		const registry = new ParserRegistry([new StubPagedPdfParser()]);

		const renderer: PageRenderer = {
			fingerprint: "3way-renderer:v1",
			supports: () => true,
			renderPages: async () => [
				fakeRenderedPage(1, "plain-p1"),
				fakeRenderedPage(2, "scan-p2"),
				fakeRenderedPage(3, "chart-p3"),
			],
		};
		const gate: VisualPageGate = {
			fingerprint: "jev-3way:v2",
			judge: async ({ page }) => {
				if (page === 2) {
					return {
						route: "ocr",
						visuallyRich: true,
						probability: 0.97,
						model: "typesafe/jev-1.13",
						backend: "openrouter",
					};
				}
				if (page === 3) {
					return {
						route: "vlm",
						visuallyRich: true,
						probability: 0.96,
						model: "typesafe/jev-1.13",
						backend: "openrouter",
					};
				}
				return {
					route: "plain",
					visuallyRich: false,
					probability: 0.92,
					model: "typesafe/jev-1.13",
					backend: "openrouter",
				};
			},
		};
		const vlmExtract = vi.fn(async ({ page }) => ({
			markdown: `VLM chart table p.${page}: Q4 = 99M`,
			extractorKind: "vlm" as const,
			extractorModel: "openrouter/google/gemini-3.5-flash-lite",
		}));
		const ocrExtract = vi.fn(async ({ page }) => ({
			markdown: `OCR scanned text p.${page}: Account #8821`,
			extractorKind: "ocr" as const,
			extractorModel: "tesseract:en+ko",
		}));

		await syncParsedMirrors({
			root,
			searchPaths: [docs],
			registry,
			visualParse: {
				renderer,
				gate,
				vlmExtractor: { kind: "vlm", modelId: "gemini", fingerprint: "vlm:gemini:v3", extract: vlmExtract },
				ocrExtractor: { kind: "ocr", modelId: "tesseract:en+ko", fingerprint: "ocr:tess:v1", extract: ocrExtract },
			},
		});

		// Page 1 -> plain (0 calls), Page 2 -> OCR only, Page 3 -> VLM only!
		expect(ocrExtract).toHaveBeenCalledTimes(1);
		expect(ocrExtract).toHaveBeenCalledWith(expect.objectContaining({ page: 2 }));
		expect(vlmExtract).toHaveBeenCalledTimes(1);
		expect(vlmExtract).toHaveBeenCalledWith(expect.objectContaining({ page: 3 }));

		const vp = "/docs/mixed-3way.pdf";
		const visualMd = readFileSync(parsedVisualOutputPath(root, vp), "utf8");
		expect(visualMd).toContain("ocr:tesseract:en+ko");
		expect(visualMd).toContain("Account #8821");
		expect(visualMd).toContain("vlm:openrouter/google/gemini-3.5-flash-lite");
		expect(visualMd).toContain("Q4 = 99M");
		expect(visualMd).not.toContain("Plain prose page 1");

		const manifest = loadVisualManifest(root, vp);
		expect(manifest?.pages["1"]?.route).toBe("plain");
		expect(manifest?.pages["2"]?.route).toBe("ocr");
		expect(manifest?.pages["3"]?.route).toBe("vlm");
	});

	it("pipelines gate + VLM extraction concurrently across pages and across files while respecting shared rate caps", async () => {
		// Create 3 PDFs with 6 pages each (18 pages total: 12 VLM, 3 OCR, 3 plain)
		const registry = new ParserRegistry([new StubPagedPdfParser()]);
		for (const name of ["doc1.pdf", "doc2.pdf", "doc3.pdf"]) {
			writeFileSync(
				join(docs, name),
				["p1 chart", "p2 chart", "p3 chart", "p4 chart", "p5 scan", "p6 plain"].join("\f"),
			);
		}

		let activeGate = 0;
		let peakGate = 0;
		let activeVlm = 0;
		let peakVlm = 0;
		let activeOcr = 0;
		let peakOcr = 0;
		let gateWhileVlmRunning = false;
		const activeFiles = new Set<string>();
		let peakFiles = 0;

		const renderer: PageRenderer = {
			fingerprint: "parallel-renderer:v1",
			supports: () => true,
			renderPages: async ({ virtualPath }) => [
				fakeRenderedPage(1, `${virtualPath}:chart1`),
				fakeRenderedPage(2, `${virtualPath}:chart2`),
				fakeRenderedPage(3, `${virtualPath}:chart3`),
				fakeRenderedPage(4, `${virtualPath}:chart4`),
				fakeRenderedPage(5, `${virtualPath}:scan5`),
				fakeRenderedPage(6, `${virtualPath}:plain6`),
			],
		};

		const gate: VisualPageGate = {
			fingerprint: "parallel-gate:v1",
			judge: async ({ virtualPath, page }) => {
				activeGate += 1;
				peakGate = Math.max(peakGate, activeGate);
				activeFiles.add(virtualPath);
				peakFiles = Math.max(peakFiles, activeFiles.size);
				if (activeVlm > 0) gateWhileVlmRunning = true;
				await new Promise((r) => setTimeout(r, 12));
				activeGate -= 1;
				if (page <= 4) {
					return { route: "vlm", visuallyRich: true, probability: 0.95, model: "jev-1.13", backend: "openrouter" };
				}
				if (page === 5) {
					return { route: "ocr", visuallyRich: true, probability: 0.92, model: "jev-1.13", backend: "openrouter" };
				}
				return { route: "plain", visuallyRich: false, probability: 0.91, model: "jev-1.13", backend: "openrouter" };
			},
		};

		const vlmExtractor: VisualPageExtractor = {
			kind: "vlm",
			modelId: "vlm-parallel",
			fingerprint: "vlm:parallel:v1",
			extract: async ({ virtualPath, page }) => {
				activeVlm += 1;
				peakVlm = Math.max(peakVlm, activeVlm);
				activeFiles.add(virtualPath);
				peakFiles = Math.max(peakFiles, activeFiles.size);
				await new Promise((r) => setTimeout(r, 45));
				activeVlm -= 1;
				return { markdown: `VLM ${virtualPath} p.${page}`, extractorKind: "vlm", extractorModel: "vlm-parallel" };
			},
		};

		const ocrExtractor: VisualPageExtractor = {
			kind: "ocr",
			modelId: "ocr-parallel",
			fingerprint: "ocr:parallel:v1",
			extract: async ({ virtualPath, page }) => {
				activeOcr += 1;
				peakOcr = Math.max(peakOcr, activeOcr);
				await new Promise((r) => setTimeout(r, 30));
				activeOcr -= 1;
				return { markdown: `OCR ${virtualPath} p.${page}`, extractorKind: "ocr", extractorModel: "ocr-parallel" };
			},
		};

		const started = Date.now();
		await syncParsedMirrors({
			root,
			searchPaths: [docs],
			registry,
			visualParse: {
				renderer,
				gate,
				vlmExtractor,
				ocrExtractor,
				gateConcurrency: 10,
				concurrency: 6,
				ocrConcurrency: 2,
				fileConcurrency: 3,
			},
		});
		const elapsedMs = Date.now() - started;

		// Concurrency assertions:
		// - Multiple files ran concurrently (peakFiles > 1)
		// - VLM calls ran in parallel (peakVlm >= 4) and never exceeded the global cap (6)
		// - Gate calls overlapped with in-flight VLM calls and stayed within cap (10)
		// - OCR calls stayed bounded by ocrConcurrency (2)
		expect(peakFiles).toBeGreaterThanOrEqual(2);
		expect(peakVlm).toBeGreaterThanOrEqual(4);
		expect(peakVlm).toBeLessThanOrEqual(6);
		expect(peakGate).toBeGreaterThanOrEqual(4);
		expect(peakGate).toBeLessThanOrEqual(10);
		expect(peakOcr).toBeLessThanOrEqual(2);
		expect(gateWhileVlmRunning).toBe(true);
		// Serial wall time would be 18*12ms + 12*45ms + 3*30ms = 846ms+; parallel should finish much faster.
		if (process.platform !== "win32") expect(elapsedMs).toBeLessThan(450);

		// Every file got all 5 extracted pages (4 VLM + 1 OCR) in ascending page order
		for (const name of ["doc1.pdf", "doc2.pdf", "doc3.pdf"]) {
			const md = readFileSync(parsedVisualOutputPath(root, `/docs/${name}`), "utf8");
			expect(md).toContain(`VLM /docs/${name} p.1`);
			expect(md).toContain(`VLM /docs/${name} p.4`);
			expect(md).toContain(`OCR /docs/${name} p.5`);
		}
	});
});

describe("visual mirror pages that hold several images", () => {
	const virtualPath = "/docs/deck.pptx";

	function partRecord(page: number, part: number | undefined, markdown: string): VisualPageRecord {
		return {
			page,
			...(part === undefined ? {} : { part }),
			imageSha256: `sha:${page}:${part}`,
			baseTextSha256: "base",
			gateFingerprint: "gate:v1",
			gateProbability: 1,
			visuallyRich: true,
			extractorKind: "vlm",
			extractorModel: "stub-model",
			markdown,
			updatedAt: "2026-01-01T00:00:00.000Z",
		};
	}

	function manifestOf(pages: Record<string, VisualPageRecord>): VisualMirrorManifest {
		return {
			version: 1,
			virtualPath,
			sourcePath: join(docs, "deck.pptx"),
			sourceVersion: "1:1",
			pageCount: 5,
			rendererFingerprint: "stub-renderer:v1",
			gateFingerprint: "gate:v1",
			extractorFingerprint: "vlm=stub|ocr=none",
			maxPagesPerFile: 50,
			maxWidthPx: 1024,
			pages,
			updatedAt: "2026-01-01T00:00:00.000Z",
		};
	}

	function partPage(page: number, part: number, marker: string): RenderedPage {
		return { ...fakeRenderedPage(page, `${part}-${marker}`), part };
	}

	const extractor = (calls: string[]): VisualPageExtractor => ({
		kind: "vlm",
		modelId: "stub-model",
		fingerprint: "vlm:stub:v1",
		extract: async ({ image }) => {
			const tag = Buffer.from(image.data).toString("utf8");
			calls.push(tag);
			return { markdown: tag, extractorKind: "vlm", extractorModel: "stub-model" };
		},
	});

	it("orders manifest keys by page and then by part as integers", () => {
		expect(["3.10", "4", "3.2", "3", "3.1"].sort(compareVisualPageKeys)).toEqual(["3", "3.1", "3.2", "3.10", "4"]);
		saveVisualManifest(
			root,
			virtualPath,
			manifestOf({
				"3.10": partRecord(3, 10, "ten"),
				"3.2": partRecord(3, 2, "two"),
				"3.1": partRecord(3, 1, "one"),
			}),
		);
		const saved = JSON.parse(
			readFileSync(parsedVisualManifestPath(root, virtualPath), "utf8"),
		) as VisualMirrorManifest;
		expect(Object.keys(saved.pages)).toEqual(["3.1", "3.2", "3.10"]);
	});

	it("renders the parts of one page as one page block with one span", () => {
		const rendered = renderVisualMirrorMarkdown(
			manifestOf({
				"5": partRecord(5, undefined, "token-five"),
				"3.10": partRecord(3, 10, "token-ten"),
				"3.1": partRecord(3, 1, "token-one"),
				"3.2": partRecord(3, 2, "token-two"),
			}),
		);
		const lines = rendered.markdown.split("\n");
		expect(lines.filter((line) => line.startsWith("## Page "))).toHaveLength(2);
		expect(lines.filter((line) => line.startsWith("token-"))).toEqual([
			"token-one",
			"token-two",
			"token-ten",
			"token-five",
		]);
		expect(rendered.pages?.spans.map((span) => span.page)).toEqual([3, 5]);
	});

	it("caches each part by its own image hash and reports renderer warnings as diagnostics", async () => {
		let secondPart = "b1";
		const renderer: PageRenderer = {
			fingerprint: "stub-renderer:v1",
			supports: () => true,
			renderPages: async ({ onWarning }) => {
				onWarning?.("image skipped", 1);
				onWarning?.("deck truncated");
				return [partPage(1, 1, "a1"), partPage(1, 2, secondPart)];
			},
		};
		const calls: string[] = [];
		const options: VisualMirrorSyncOptions = {
			renderer,
			gate: {
				fingerprint: "gate:v1",
				judge: async () => ({ route: "vlm", visuallyRich: true, probability: 1, model: "stub", backend: "stub" }),
			},
			extractor: extractor(calls),
		};
		const sync = (sourceVersion: string) =>
			syncVisualMirrorForFile({
				root,
				virtualPath,
				sourcePath: join(docs, "deck.pptx"),
				sourceVersion,
				baseMirrorPath: join(root, "missing-base.md"),
				readBytes: async () => new Uint8Array(),
				options,
			});

		const first = await sync("1:1");
		expect(first.pagesExtracted).toBe(2);
		expect(first.diagnostics.map((diagnostic) => [diagnostic.code, diagnostic.page])).toEqual([
			["visual-render-warning", 1],
			["visual-render-warning", undefined],
		]);
		const pages = loadVisualManifest(root, virtualPath)?.pages ?? {};
		expect(Object.entries(pages).map(([key, record]) => [key, record.page, record.part])).toEqual([
			["1.1", 1, 1],
			["1.2", 1, 2],
		]);

		secondPart = "b2";
		const second = await sync("2:2");
		expect([second.pagesReused, second.pagesExtracted]).toEqual([1, 1]);
		expect(calls).toHaveLength(3);
		expect(loadVisualManifest(root, virtualPath)?.pages["1.2"]?.imageSha256).toBe(partPage(1, 2, "b2").sha256);
	});

	it("accumulates the parts of one page and reports the page once", async () => {
		const renderer: PageRenderer = {
			fingerprint: "stub-renderer:v1",
			supports: () => true,
			renderPages: async () => [partPage(2, 1, "a"), partPage(2, 2, "b")],
		};
		const result = await accumulateVisualPages({
			root,
			virtualPath,
			sourcePath: join(docs, "deck.pptx"),
			sourceVersion: "1:1",
			bytes: new Uint8Array(),
			pageNumbers: [2],
			renderer,
			extractor: extractor([]),
		});
		expect(result.extractedPages).toEqual([2]);
		const pages = loadVisualManifest(root, virtualPath)?.pages ?? {};
		expect(Object.entries(pages).map(([key, record]) => [key, record.part])).toEqual([
			["2.1", 1],
			["2.2", 2],
		]);
		const markdown = readFileSync(result.visualMirrorPath, "utf8");
		expect(readPagesSidecar(result.visualMirrorPath, markdown)?.spans.map((span) => span.page)).toEqual([2]);
	});
});

class NeedsOcrScanPdfParser extends Parser {
	readonly name = "fixture-scan-pdf";
	readonly extensions = [".pdf"] as const;

	async parse(): Promise<ParseOutput> {
		return {
			markdown: "",
			diagnostics: [
				{ code: "parser-warning", severity: "warning", reason: "NEEDS_OCR", message: "NEEDS_OCR fixture" },
			],
		};
	}
}

describe("needs-ocr skips keep the visual channel", () => {
	function visualMocks() {
		const renderPages = vi.fn(async () => [fakeRenderedPage(1, "chart-v1")]);
		const renderer: PageRenderer = {
			fingerprint: "stub-renderer:v1",
			supports: (virtualPath) => virtualPath.endsWith(".pdf"),
			renderPages,
		};
		const gate: VisualPageGate = {
			fingerprint: "bivia:dec-1:0.6:v1",
			judge: async () => ({
				route: "vlm" as const,
				visuallyRich: true,
				probability: 0.96,
				model: "dec-1",
				backend: "bivia",
			}),
		};
		const extractFn = vi.fn(async ({ page }) => ({
			markdown: `Scanned totals on page ${page}: Revenue = 48.2M`,
			extractorKind: "vlm" as const,
			extractorModel: "openrouter/google/gemini-3.5-flash-lite",
		}));
		const extractor: VisualPageExtractor = {
			kind: "vlm",
			modelId: "openrouter/google/gemini-3.5-flash-lite",
			fingerprint: "vlm:openrouter/google/gemini-3.5-flash-lite:v1",
			extract: extractFn,
		};
		const visualParse: VisualMirrorSyncOptions = { renderer, gate, extractor };
		return { visualParse, renderPages, extractFn };
	}

	it("renders the visual mirror on the first refresh even when the base parse skips as needs-ocr", async () => {
		writeFileSync(join(docs, "scan.pdf"), Buffer.from([1, 2, 3]));
		const { visualParse, renderPages, extractFn } = visualMocks();
		const registry = new ParserRegistry([new NeedsOcrScanPdfParser()]);

		const result = await syncParsedMirrors({ root, searchPaths: [docs], registry, visualParse });

		expect(result).toMatchObject({ written: 0, skipped: 1 });
		expect(loadMirrorIndex(root).skipped?.["/docs/scan.pdf"]).toMatchObject({ reason: "needs-ocr" });
		expect(renderPages).toHaveBeenCalledTimes(1);
		expect(extractFn).toHaveBeenCalledWith(expect.objectContaining({ page: 1 }));
		const visualMirrorPath = parsedVisualOutputPath(root, "/docs/scan.pdf");
		expect(existsSync(visualMirrorPath)).toBe(true);
		expect(readFileSync(visualMirrorPath, "utf8")).toContain("Revenue = 48.2M");
		expect(loadVisualManifest(root, "/docs/scan.pdf")?.pages["1"]).toMatchObject({ visuallyRich: true });
	});

	it("keeps the existing visual mirror when a later refresh transitions the file to needs-ocr", async () => {
		writeFileSync(join(docs, "scan.pdf"), "Page 1 chart caption only");
		const { visualParse, renderPages } = visualMocks();
		const first = await syncParsedMirrors({
			root,
			searchPaths: [docs],
			registry: new ParserRegistry([new StubPagedPdfParser()]),
			visualParse,
		});
		expect(first.written).toBe(1);
		const visualMirrorPath = parsedVisualOutputPath(root, "/docs/scan.pdf");
		const visualBefore = readFileSync(visualMirrorPath, "utf8");

		const second = await syncParsedMirrors({
			root,
			searchPaths: [docs],
			registry: new ParserRegistry([new NeedsOcrScanPdfParser()]),
			visualParse,
		});

		expect(second).toMatchObject({ written: 0, skipped: 1, deleted: 1 });
		const index = loadMirrorIndex(root);
		expect(index.entries["/docs/scan.pdf"]).toBeUndefined();
		expect(index.skipped?.["/docs/scan.pdf"]).toMatchObject({ reason: "needs-ocr" });
		expect(readFileSync(visualMirrorPath, "utf8")).toBe(visualBefore);
		expect(loadVisualManifest(root, "/docs/scan.pdf")).toBeDefined();
		expect(renderPages).toHaveBeenCalledTimes(1);
	});

	it("re-renders the visual mirror when a changed source skips as needs-ocr again", async () => {
		writeFileSync(join(docs, "scan.pdf"), Buffer.from([1, 2, 3]));
		const { visualParse, renderPages, extractFn } = visualMocks();
		const parser = new NeedsOcrScanPdfParser();
		const parseSpy = vi.spyOn(parser, "parse");
		const registry = new ParserRegistry([parser]);

		const first = await syncParsedMirrors({ root, searchPaths: [docs], registry, visualParse });
		expect(first).toMatchObject({ written: 0, skipped: 1 });
		expect(parseSpy).toHaveBeenCalledTimes(1);
		expect(renderPages).toHaveBeenCalledTimes(1);
		expect(extractFn).toHaveBeenCalledTimes(1);
		const visualMirrorPath = parsedVisualOutputPath(root, "/docs/scan.pdf");
		const manifestBefore = loadVisualManifest(root, "/docs/scan.pdf");
		expect(manifestBefore).toBeDefined();

		writeFileSync(join(docs, "scan.pdf"), Buffer.from([9, 8, 7, 6]));
		renderPages.mockImplementation(async () => [fakeRenderedPage(1, "chart-v2")]);
		extractFn.mockImplementation(async ({ page, image }) => ({
			markdown: `Scanned totals on page ${page} (${Buffer.from(image.data).toString("utf8")}): Revenue = 51.7M`,
			extractorKind: "vlm" as const,
			extractorModel: "openrouter/google/gemini-3.5-flash-lite",
		}));

		const second = await syncParsedMirrors({ root, searchPaths: [docs], registry, visualParse });

		expect(second).toMatchObject({ written: 0, skipped: 1, deleted: 0 });
		expect(parseSpy).toHaveBeenCalledTimes(2);
		const index = loadMirrorIndex(root);
		expect(index.entries["/docs/scan.pdf"]).toBeUndefined();
		expect(index.skipped?.["/docs/scan.pdf"]).toMatchObject({ reason: "needs-ocr" });
		expect(renderPages).toHaveBeenCalledTimes(2);
		expect(renderPages).toHaveBeenLastCalledWith(expect.objectContaining({ bytes: Buffer.from([9, 8, 7, 6]) }));
		expect(extractFn).toHaveBeenCalledTimes(2);
		const visualMarkdown = readFileSync(visualMirrorPath, "utf8");
		expect(visualMarkdown).toContain("PNG:1:chart-v2");
		expect(visualMarkdown).toContain("Revenue = 51.7M");
		expect(visualMarkdown).not.toContain("Revenue = 48.2M");
		const manifestAfter = loadVisualManifest(root, "/docs/scan.pdf");
		expect(manifestAfter?.sourceVersion).not.toBe(manifestBefore?.sourceVersion);
		expect(manifestAfter?.pages["1"]).toMatchObject({ visuallyRich: true, imageSha256: "sha:1:chart-v2" });
	});
});
