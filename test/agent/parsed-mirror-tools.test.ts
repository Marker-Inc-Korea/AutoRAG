import { randomUUID } from "node:crypto";
import {
	mkdirSync,
	mkdtempSync,
	readFileSync,
	realpathSync,
	rmSync,
	statSync,
	utimesSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fauxAssistantMessage, fauxToolCall } from "@earendil-works/pi-ai";
import { registerFauxProvider } from "@earendil-works/pi-ai/compat";
import type { ExtensionAPI, ToolDefinition } from "@earendil-works/pi-coding-agent";
import { MockBackend } from "jev-use";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { deriveResultsFromAnswer } from "../../src/agent/answer-citations.ts";
import { CitationNumbers } from "../../src/agent/citation-numbers.ts";
import { EvidenceLedger } from "../../src/agent/evidence-ledger.ts";
import {
	type ChangedSourceLookup,
	createParsedMirrorMapper,
	createParsedMirrorToolsExtension,
	rewriteMirrorGlob,
	runMirrorGrep,
	shouldPreferMirrorForRead,
} from "../../src/agent/parsed-mirror-tools.ts";
import {
	DECOMPOSE_QUESTION_ID,
	FOLLOW_UP_QUESTION_ID,
	QUERY_ROUTE_QUESTION_ID,
} from "../../src/agent/query-routing.ts";
import { buildSystemPrompt } from "../../src/agent/system-prompt.ts";
import { planSourceRoots, sourceIdentifier } from "../../src/filesystem/source-paths.ts";
import { minSyncDocumentPath, minSyncWorkspaceRoot } from "../../src/minsync/paths.ts";
import { createChangedSourceReader } from "../../src/mirror/changed-source.ts";
import type { ParsedMirrorEntry } from "../../src/mirror/index-store.ts";
import { writePagesSidecar } from "../../src/mirror/pages-sidecar.ts";
import { parsedOutputPath } from "../../src/mirror/paths.ts";
import { createDefaultParserRegistry } from "../../src/parser/defaults.ts";
import { normalizeMarkdown } from "../../src/parser/text.ts";
import { createDocxFixture } from "../fixtures/document-formats.ts";
import { createMultiPagePdfBuffer } from "../fixtures/minimal-pdf.ts";
import { citationsRelevant } from "../helpers/citations-relevant.ts";

let root: string;
let docs: string;
let notes: string;
let workspace: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-mirror-map-"));
	docs = join(root, "docs");
	notes = join(root, "notes");
	workspace = join(root, "workspace");
	mkdirSync(join(docs, "contracts"), { recursive: true });
	mkdirSync(notes, { recursive: true });
	mkdirSync(workspace, { recursive: true });
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

function stageMirror(
	searchPaths: readonly string[],
	sourceFile: string,
	markdown: string,
	pages?: {
		readonly mode: "layout" | "section";
		readonly pageCount?: number;
		readonly spans: { page: number; lineStart: number; lineEnd: number }[];
	},
): { virtualPath: string; mirrorPath: string; pagesMirrorPath: string } {
	const roots = planSourceRoots(searchPaths);
	const owner = roots.find((r) => resolve(sourceFile).startsWith(resolve(r.rootPath)));
	if (!owner) throw new Error(`No source root owns ${sourceFile}`);
	const virtualPath = sourceIdentifier(owner, sourceFile);
	const mirrorPath = minSyncDocumentPath(minSyncWorkspaceRoot(workspace), virtualPath);
	mkdirSync(join(mirrorPath, ".."), { recursive: true });
	writeFileSync(mirrorPath, markdown, "utf8");
	const pagesMirrorPath = parsedOutputPath(workspace, virtualPath);
	if (pages !== undefined) {
		mkdirSync(join(pagesMirrorPath, ".."), { recursive: true });
		writePagesSidecar(pagesMirrorPath, markdown, pages);
	}
	return { virtualPath, mirrorPath, pagesMirrorPath };
}

async function indexSource(sourceFile: string, bytes: string | Uint8Array): Promise<ParsedMirrorEntry> {
	writeFileSync(sourceFile, bytes);
	const indexedAt = new Date(Date.now() - 120_000);
	utimesSync(sourceFile, indexedAt, indexedAt);
	const roots = planSourceRoots([docs]);
	const owner = roots.find((r) => resolve(sourceFile).startsWith(resolve(r.rootPath)));
	if (!owner) throw new Error(`No source root owns ${sourceFile}`);
	const virtualPath = sourceIdentifier(owner, sourceFile);
	const parser = createDefaultParserRegistry().getForVirtualPath(virtualPath);
	if (parser === undefined) throw new Error(`No parser for ${sourceFile}`);
	const parsed = await parser.parse({ virtualPath, sourcePath: sourceFile, bytes: readFileSync(sourceFile) });
	const pages = parsed.pages === undefined ? undefined : { ...parsed.pages, spans: [...parsed.pages.spans] };
	const staged = stageMirror([docs], sourceFile, normalizeMarkdown(parsed.markdown), pages);
	const refreshedAt = new Date(Date.now() - 60_000);
	utimesSync(staged.mirrorPath, refreshedAt, refreshedAt);
	const info = statSync(sourceFile, { bigint: true });
	return {
		virtualPath,
		sourcePath: sourceFile,
		outputPath: staged.pagesMirrorPath,
		parserName: parser.name,
		sourceMtimeNs: Number(info.mtimeNs),
		sourceSizeBytes: Number(info.size),
		updatedAt: refreshedAt.toISOString(),
	};
}

function changedSourcesFor(entries: readonly ParsedMirrorEntry[]): ChangedSourceLookup {
	const reader = createChangedSourceReader({ registry: createDefaultParserRegistry() });
	return {
		reader,
		entries: () => entries,
		forVirtualPath: (virtualPath) => entries.find((entry) => entry.virtualPath === virtualPath),
		unavailable: () => undefined,
		reload: () => undefined,
		release: () => reader.release(),
	};
}

function registerExtensionTools(
	factory: ReturnType<typeof createParsedMirrorToolsExtension>,
): Map<string, ToolDefinition> {
	const registered = new Map<string, ToolDefinition>();
	const piStub = {
		registerTool: (def: ToolDefinition) => {
			registered.set(def.name, def);
		},
	} as unknown as ExtensionAPI;
	factory(piStub);
	return registered;
}

describe("ParsedMirrorMapper", () => {
	it("maps a source file inside searchPaths to its deterministic MinSync mirror file and back", () => {
		const pdf = join(docs, "contracts", "alpha.pdf");
		writeFileSync(pdf, "%PDF-1.7 binary stub");
		const { mirrorPath } = stageMirror([docs, notes], pdf, "# Alpha Contract\nPenalty code: ERR-9910\n");

		const mapper = createParsedMirrorMapper({ workspaceRoot: workspace, searchPaths: [docs, notes] });
		const resolved = mapper.toMirrorFile(pdf);
		expect(resolved).toBeDefined();
		expect(resolved?.mirrorPath).toBe(mirrorPath);
		expect(resolved?.sourcePath).toBe(resolve(pdf));
		expect(resolved?.virtualPath).toBe("/docs/contracts/alpha.pdf");

		const reverse = mapper.toSourcePath(mirrorPath);
		expect(reverse?.sourcePath).toBe(resolve(pdf));
		expect(reverse?.virtualPath).toBe("/docs/contracts/alpha.pdf");
	});

	it("maps a directory inside searchPaths to its corresponding mirror directory", () => {
		const pdf = join(docs, "contracts", "beta.pdf");
		writeFileSync(pdf, "%PDF-1.7");
		stageMirror([docs, notes], pdf, "Beta body\n");

		const mapper = createParsedMirrorMapper({ workspaceRoot: workspace, searchPaths: [docs, notes] });
		const dir = mapper.toMirrorTarget(join(docs, "contracts"));
		expect(dir).toEqual({
			kind: "directory",
			mirrorPath: join(minSyncWorkspaceRoot(workspace), "files", "docs", "contracts"),
			sourceRootPath: resolve(join(docs, "contracts")),
		});
	});

	it("maps the workspace root or omitted path to the whole MinSync files root when multiple roots exist", () => {
		const pdf = join(docs, "a.pdf");
		const hwp = join(notes, "b.hwp");
		writeFileSync(pdf, "%PDF");
		writeFileSync(hwp, "HWP");
		stageMirror([docs, notes], pdf, "alpha\n");
		stageMirror([docs, notes], hwp, "beta\n");

		const mapper = createParsedMirrorMapper({ workspaceRoot: workspace, searchPaths: [docs, notes] });
		const all = mapper.toMirrorTarget(undefined);
		expect(all?.kind).toBe("corpus");
		expect(all?.mirrorPath).toBe(join(minSyncWorkspaceRoot(workspace), "files"));
	});

	it("returns undefined for paths outside searchPaths", () => {
		const outside = join(root, "other", "secret.txt");
		mkdirSync(join(root, "other"), { recursive: true });
		writeFileSync(outside, "hello");
		const pdf = join(docs, "a.pdf");
		writeFileSync(pdf, "%PDF");
		stageMirror([docs], pdf, "alpha\n");

		const mapper = createParsedMirrorMapper({ workspaceRoot: workspace, searchPaths: [docs] });
		expect(mapper.toMirrorTarget(outside)).toBeUndefined();
		expect(mapper.toMirrorTarget(join(root, "other"))).toBeUndefined();
	});

	it("handles duplicate basename search roots (/docs and /docs-2) without collision", () => {
		const docsA = join(root, "a", "docs");
		const docsB = join(root, "b", "docs");
		mkdirSync(docsA, { recursive: true });
		mkdirSync(docsB, { recursive: true });
		const fileA = join(docsA, "same.pdf");
		const fileB = join(docsB, "same.pdf");
		writeFileSync(fileA, "%PDF-A");
		writeFileSync(fileB, "%PDF-B");
		const stagedA = stageMirror([docsA, docsB], fileA, "from A\n");
		const stagedB = stageMirror([docsA, docsB], fileB, "from B\n");

		const mapper = createParsedMirrorMapper({ workspaceRoot: workspace, searchPaths: [docsA, docsB] });
		expect(mapper.toMirrorFile(fileA)?.mirrorPath).toBe(stagedA.mirrorPath);
		expect(mapper.toMirrorFile(fileB)?.mirrorPath).toBe(stagedB.mirrorPath);
		expect(mapper.toSourcePath(stagedA.mirrorPath)?.sourcePath).toBe(resolve(fileA));
		expect(mapper.toSourcePath(stagedB.mirrorPath)?.sourcePath).toBe(resolve(fileB));
	});

	it("reads layout pages sidecar for a mirrored document and resolves line-to-page and section", () => {
		const pdf = join(docs, "policy.pdf");
		writeFileSync(pdf, "%PDF");
		const markdown = "# Section One\nIntro line\n\n## Clause 4\nExact code: POL-404\nTail line\n";
		const { mirrorPath } = stageMirror([docs], pdf, markdown, {
			mode: "layout",
			pageCount: 2,
			spans: [
				{ page: 1, lineStart: 1, lineEnd: 3 },
				{ page: 2, lineStart: 4, lineEnd: 6 },
			],
		});

		const mapper = createParsedMirrorMapper({ workspaceRoot: workspace, searchPaths: [docs] });
		const loc = mapper.locateLine(mirrorPath, 5);
		expect(loc).toEqual({
			pageStart: 2,
			pageEnd: 2,
			section: "Clause 4",
		});
	});

	it("does not report page numbers for section-mode sidecars", () => {
		const hwp = join(docs, "draft.hwp");
		writeFileSync(hwp, "HWP");
		const markdown = "# Heading\nBody line\n";
		const { mirrorPath } = stageMirror([docs], hwp, markdown, {
			mode: "section",
			pageCount: 1,
			spans: [{ page: 1, lineStart: 1, lineEnd: 2 }],
		});

		const mapper = createParsedMirrorMapper({ workspaceRoot: workspace, searchPaths: [docs] });
		const loc = mapper.locateLine(mirrorPath, 2);
		expect(loc?.pageStart).toBeUndefined();
		expect(loc?.section).toBe("Heading");
	});

	it("detects stale mirror when original source was modified after the mirror file", () => {
		const pdf = join(docs, "updated.pdf");
		writeFileSync(pdf, "%PDF-v1");
		const { mirrorPath } = stageMirror([docs], pdf, "old parsed content\n");
		const past = new Date(Date.now() - 60_000);
		utimesSync(mirrorPath, past, past);
		writeFileSync(pdf, "%PDF-v2");

		const mapper = createParsedMirrorMapper({ workspaceRoot: workspace, searchPaths: [docs] });
		const resolved = mapper.toMirrorFile(pdf);
		expect(resolved?.stale).toBe(true);
	});
});

describe("rewriteMirrorGlob", () => {
	it("rewrites source file extension globs so they match .md mirror filenames", () => {
		expect(rewriteMirrorGlob("*.pdf")).toBe("*.pdf.md");
		expect(rewriteMirrorGlob("contracts/**/*.hwp")).toBe("contracts/**/*.hwp.md");
		expect(rewriteMirrorGlob("*.{pdf,docx,hwpx}")).toBe("*.{pdf,docx,hwpx}.md");
		expect(rewriteMirrorGlob("!*.xlsx")).toBe("!*.xlsx.md");
		expect(rewriteMirrorGlob("./reports/*.pdf")).toBe("reports/*.pdf.md");
	});

	it("leaves already-.md-suffixed or trailing-wildcard globs matching properly", () => {
		expect(rewriteMirrorGlob("*")).toBe("*");
		expect(rewriteMirrorGlob("contracts/**")).toBe("contracts/**");
		expect(rewriteMirrorGlob("report*")).toBe("report*");
		expect(rewriteMirrorGlob("*.md")).toBe("*.md.md");
	});
});

describe("shouldPreferMirrorForRead", () => {
	it("prefers mirror for parsed document formats (pdf, hwp, hwpx, docx, xlsx, pptx, eml)", () => {
		for (const ext of [".pdf", ".hwp", ".hwpx", ".hml", ".docx", ".xlsx", ".xls", ".ods", ".pptx", ".eml"]) {
			expect(shouldPreferMirrorForRead(`/docs/sample${ext}`)).toBe(true);
		}
	});

	it("does not prefer mirror for plain text, markdown, code, or image files", () => {
		for (const ext of [".txt", ".md", ".ts", ".json", ".yaml", ".csv", ".png", ".jpg", ".webp"]) {
			expect(shouldPreferMirrorForRead(`/docs/sample${ext}`)).toBe(false);
		}
	});
});

describe("runMirrorGrep & parsed-mirror grep/read extension", () => {
	it("finds exact strings inside binary PDF/HWP mirrors, returns original source paths + page/section + [eN] ids", async () => {
		const pdf = join(docs, "contracts", "vendor-2026.pdf");
		const hwp = join(notes, "memo.hwp");
		// Original files are binary gibberish — raw grep would find nothing in them.
		writeFileSync(pdf, Buffer.from([0x25, 0x50, 0x44, 0x46, 0x00, 0xff, 0xfe, 0x01]));
		writeFileSync(hwp, Buffer.from([0xd0, 0xcf, 0x11, 0xe0, 0x00, 0x00]));
		stageMirror(
			[docs, notes],
			pdf,
			"# Master Agreement\nIntro\n\n## Payment Terms\nInvoice code: INV-88421-KR\nNet 30 days\n",
			{
				mode: "layout",
				pageCount: 2,
				spans: [
					{ page: 1, lineStart: 1, lineEnd: 3 },
					{ page: 2, lineStart: 4, lineEnd: 6 },
				],
			},
		);
		stageMirror([docs, notes], hwp, "# 회의록\n결제 코드 INV-88421-KR 확인 완료\n");

		const ledger = new EvidenceLedger();
		const tools = registerExtensionTools(
			createParsedMirrorToolsExtension({
				workspaceRoot: workspace,
				searchPaths: [docs, notes],
				ledger,
			}),
		);
		const grepTool = tools.get("grep");
		expect(grepTool).toBeDefined();

		const res = await grepTool!.execute("call-1", { pattern: "INV-88421-KR", context: 1 }, undefined, undefined, {
			cwd: workspace,
		} as never);
		const text = res.content.find((c) => c.type === "text")?.text ?? "";
		const commonRoot = resolve(root);
		expect(text.split("\n")[0]).toBe(`Root: ${commonRoot}`);
		expect(text.split(commonRoot).length - 1).toBe(1);
		expect(text).toContain(join("docs", "contracts", "vendor-2026.pdf"));
		expect(text).toContain(join("notes", "memo.hwp"));
		expect(text).toContain("page 2");
		expect(text).toContain('section "Payment Terms"');
		expect(text).toContain("[e1]");
		expect(text).toContain("[e2]");
		expect(text).not.toContain(".autorag/minsync/files");

		// Evidence ids registered by mirror grep resolve cleanly during answer citation derivation.
		const derived = deriveResultsFromAnswer(
			"Invoice code is INV-88421-KR [e1] and confirmed in notes [e2].",
			ledger,
			{
				allowLocalFiles: true,
				numbers: new CitationNumbers(),
			},
		);
		expect(derived.diagnostics).toEqual([]);
		expect(derived.details.mapping.map((m) => m.source).sort()).toEqual([resolve(pdf), resolve(hwp)].sort());
	});

	it("reads a text file that changed since the last refresh from the current file in a folder grep", async () => {
		const plan = join(docs, "plan.md");
		const scan = join(docs, "scan.pdf");
		const planEntry = await indexSource(plan, "# Launch plan\n- Launch date is December 23.\n- Owner: Kim\n");
		writeFileSync(scan, Buffer.from([0x25, 0x50, 0x44, 0x46, 0x00]));
		const scanMirror = stageMirror([docs], scan, "# Memo\nLaunch date is December 23.\n");
		const refreshedAt = new Date(Date.now() - 60_000);
		utimesSync(scanMirror.mirrorPath, refreshedAt, refreshedAt);
		writeFileSync(plan, "Updated on December 10.\n\n# Launch plan\n- Launch date is December 30.\n- Owner: Kim\n");
		const ledger = new EvidenceLedger();

		const mapper = createParsedMirrorMapper({ workspaceRoot: workspace, searchPaths: [docs] });

		const result = await runMirrorGrep({
			mapper,
			target: mapper.toMirrorTarget(docs)!,
			pattern: "Launch date",
			ledger,
			changedSources: changedSourcesFor([planEntry]),
		});

		const evidence = ledger
			.takeUnsaved()
			.map((entry) => ({
				source: entry.source,
				content: entry.content,
				lineNumber: entry.lineNumber,
				section: entry.section,
			}))
			.sort((left, right) => left.source.localeCompare(right.source));
		expect(evidence).toEqual([
			{ source: resolve(plan), content: "- Launch date is December 30.", lineNumber: 4, section: "Launch plan" },
			{ source: resolve(scan), content: "Launch date is December 23.", lineNumber: 2, section: "Memo" },
		]);
		expect(result.matchCount).toBe(2);
	});

	it("drops a folder grep match that is no longer in the changed text file", async () => {
		const plan = join(docs, "plan.md");
		const planEntry = await indexSource(plan, "# Launch plan\n- Launch date is December 23.\n");
		writeFileSync(plan, "# Launch plan\n- Postponed.\n");
		const ledger = new EvidenceLedger();

		const mapper = createParsedMirrorMapper({ workspaceRoot: workspace, searchPaths: [docs] });

		const result = await runMirrorGrep({
			mapper,
			target: mapper.toMirrorTarget(docs)!,
			pattern: "Launch date",
			ledger,
			changedSources: changedSourcesFor([planEntry]),
		});

		expect(result.matchCount).toBe(0);
		expect(ledger.takeUnsaved()).toEqual([]);
	});

	it("grep finds a string that exists only in the edited document and no longer returns the one it replaced", async () => {
		const sla = join(docs, "contracts", "vendor-sla.docx");
		const untouched = join(docs, "contracts", "terms.docx");
		const slaEntry = await indexSource(sla, await createDocxFixture("Escalation ticket code SLA-4409-OPS"));
		const termsEntry = await indexSource(untouched, await createDocxFixture("Escalation contact code SLA-1000-OPS"));
		writeFileSync(sla, await createDocxFixture("Escalation ticket code SLA-7755-OPS"));
		const mapper = createParsedMirrorMapper({ workspaceRoot: workspace, searchPaths: [docs] });
		const changedSources = changedSourcesFor([slaEntry, termsEntry]);
		const grep = (pattern: string, glob?: string) =>
			runMirrorGrep({
				mapper,
				target: mapper.toMirrorTarget(docs)!,
				pattern,
				...(glob === undefined ? {} : { glob }),
				changedSources,
			});

		const fresh = await grep("SLA-7755-OPS");
		const replaced = await grep("SLA-4409-OPS");
		const all = await grep("SLA-[0-9]+-OPS", "*.docx");
		const otherGlob = await grep("SLA-7755-OPS", "*.pdf");

		expect(fresh.matchedSources).toEqual([resolve(sla)]);
		expect(replaced.matchCount).toBe(0);
		expect([...all.matchedSources].sort()).toEqual([resolve(untouched), resolve(sla)].sort());
		expect(otherGlob.matchCount).toBe(0);
	});

	it("grep keeps to the match limit when edited documents add matches", async () => {
		const entries: ParsedMirrorEntry[] = [];
		for (const name of ["a.md", "b.md", "c.md"]) {
			const file = join(docs, "contracts", name);
			entries.push(await indexSource(file, "CODE-1\n"));
			writeFileSync(file, "CODE-2\nCODE-3\n");
		}
		const mapper = createParsedMirrorMapper({ workspaceRoot: workspace, searchPaths: [docs] });

		const result = await runMirrorGrep({
			mapper,
			target: mapper.toMirrorTarget(docs)!,
			pattern: "CODE-",
			limit: 2,
			changedSources: changedSourcesFor(entries),
		});

		expect(result.matchCount).toBe(2);
		expect(result.details.matchLimitReached).toBe(2);
	});

	it("grep matches a Unicode property class in an edited document", async () => {
		const plan = join(docs, "contracts", "plan.md");
		const entry = await indexSource(plan, "출시 코드 가-1\n");
		writeFileSync(plan, "출시 코드 나-2\n");
		const mapper = createParsedMirrorMapper({ workspaceRoot: workspace, searchPaths: [docs] });

		const result = await runMirrorGrep({
			mapper,
			target: mapper.toMirrorTarget(docs)!,
			pattern: "\\p{L}-2",
			changedSources: changedSourcesFor([entry]),
		});

		expect(result.matchCount).toBe(1);
		expect(result.matchedSources).toEqual([resolve(plan)]);
	});

	it("read serves the current parsed lines of an edited PDF with the same L# and page grep reports", async () => {
		const pdf = join(docs, "contracts", "refund-policy.pdf");
		const entry = await indexSource(
			pdf,
			createMultiPagePdfBuffer([["Refund Policy Overview"], ["Exception Code REF-7721-DIRECTOR"]]),
		);
		writeFileSync(
			pdf,
			createMultiPagePdfBuffer([
				["Refund Policy Overview"],
				["Notice added in December"],
				["Exception Code REF-9900-DIRECTOR"],
			]),
		);
		const ledger = new EvidenceLedger();
		const changedSources = changedSourcesFor([entry]);
		const mapper = createParsedMirrorMapper({ workspaceRoot: workspace, searchPaths: [docs] });
		const tools = registerExtensionTools(
			createParsedMirrorToolsExtension({ workspaceRoot: workspace, searchPaths: [docs], ledger, changedSources }),
		);

		await runMirrorGrep({
			mapper,
			target: mapper.toMirrorTarget(docs)!,
			pattern: "REF-9900",
			ledger,
			changedSources,
		});
		const [grepped] = ledger.takeUnsaved();
		const readResult = await tools
			.get("read")!
			.execute("r1", { path: pdf, offset: grepped?.lineNumber, limit: 1 }, undefined, undefined, {
				cwd: workspace,
			} as never);
		const [read] = ledger.takeUnsaved();
		const readText = readResult.content.find((c) => c.type === "text")?.text ?? "";

		expect(grepped).toMatchObject({ source: resolve(pdf), pageStart: 3, pageEnd: 3 });
		expect(grepped?.content).toContain("REF-9900-DIRECTOR");
		expect(read).toMatchObject({
			source: resolve(pdf),
			lineNumber: grepped?.lineNumber,
			pageStart: 3,
			pageEnd: 3,
		});
		expect(read?.content).toContain("REF-9900-DIRECTOR");
		expect(readText).not.toContain("REF-7721-DIRECTOR");
	});

	it("read keeps serving the mirror when the changed source cannot be re-read", async () => {
		const sla = join(docs, "contracts", "vendor-sla.docx");
		const entry = await indexSource(sla, await createDocxFixture("Escalation ticket code SLA-4409-OPS"));
		writeFileSync(sla, await createDocxFixture("Escalation ticket code SLA-7755-OPS"));
		const reader = createChangedSourceReader({ registry: createDefaultParserRegistry({ ocr: { enabled: true } }) });
		const changedSources: ChangedSourceLookup = {
			reader,
			entries: () => [entry],
			forVirtualPath: () => entry,
			unavailable: () => undefined,
			reload: () => undefined,
			release: () => reader.release(),
		};
		const ledger = new EvidenceLedger();
		const tools = registerExtensionTools(
			createParsedMirrorToolsExtension({ workspaceRoot: workspace, searchPaths: [docs], ledger, changedSources }),
		);

		await tools.get("read")!.execute("r1", { path: sla }, undefined, undefined, { cwd: workspace } as never);

		expect(ledger.takeUnsaved()[0]?.content).toContain("SLA-4409-OPS");
	});

	it("groups multiple non-contiguous matches from the same file under one absolute path header", async () => {
		const pdf = join(docs, "contracts", "long-agreement-with-repeated-matches.pdf");
		writeFileSync(pdf, Buffer.from([0x25, 0x50, 0x44, 0x46, 0x00]));
		stageMirror(
			[docs],
			pdf,
			[
				"# Master Agreement",
				"## Section A",
				"First payroll clause here.",
				"filler 1",
				"filler 2",
				"filler 3",
				"Second payroll clause in same section.",
				"filler 4",
				"filler 5",
				"## Section B",
				"Third payroll clause in section B.",
			].join("\n"),
			{
				mode: "layout",
				pageCount: 2,
				spans: [
					{ page: 1, lineStart: 1, lineEnd: 9 },
					{ page: 2, lineStart: 10, lineEnd: 11 },
				],
			},
		);

		const ledger = new EvidenceLedger();
		const tools = registerExtensionTools(
			createParsedMirrorToolsExtension({
				workspaceRoot: workspace,
				searchPaths: [docs],
				ledger,
			}),
		);
		const grepTool = tools.get("grep");
		expect(grepTool).toBeDefined();

		const res = await grepTool!.execute("call-group", { pattern: "payroll" }, undefined, undefined, {
			cwd: workspace,
		} as never);
		const text = res.content.find((c) => c.type === "text")?.text ?? "";
		const absPdf = resolve(pdf);
		const occurrences = text.split(absPdf).length - 1;
		expect(occurrences).toBe(1);
		expect(text).toContain("[e1]");
		expect(text).toContain("[e2]");
		expect(text).toContain("[e3]");
		expect(text).toContain("L3: First payroll clause here.");
		expect(text).toContain("L7: Second payroll clause in same section.");
		expect(text).toContain("L11: Third payroll clause in section B.");
		expect(text).toContain('section "Section A"');
		expect(text).toContain('section "Section B"');
		expect(text).not.toContain("Root:");
	});

	it("factors the shared directory root once across multi-file grep results while keeping absolute paths in details and ledger", async () => {
		const baseDir = join(docs, "contracts", "2026");
		const files = [
			join(baseDir, "q1", "alpha.pdf"),
			join(baseDir, "q1", "beta.pdf"),
			join(baseDir, "q2", "gamma.pdf"),
			join(baseDir, "q2", "delta.pdf"),
		];
		for (const file of files) {
			mkdirSync(join(file, ".."), { recursive: true });
			writeFileSync(file, Buffer.from([0x25, 0x50, 0x44, 0x46, 0x00]));
			stageMirror(
				[docs],
				file,
				"# Quarterly Report\nRenewal clause: COMMON-ROOT-99\nspacer 1\nspacer 2\nSecond clause: COMMON-ROOT-99\n",
			);
		}

		const ledger = new EvidenceLedger();
		const tools = registerExtensionTools(
			createParsedMirrorToolsExtension({
				workspaceRoot: workspace,
				searchPaths: [docs],
				ledger,
			}),
		);
		const res = await tools
			.get("grep")!
			.execute("call-factor", { pattern: "COMMON-ROOT-99", path: docs }, undefined, undefined, {
				cwd: workspace,
			} as never);
		const text = res.content.find((c) => c.type === "text")?.text ?? "";
		const expectedRoot = resolve(baseDir);
		expect(text.split("\n")[0]).toBe(`Root: ${expectedRoot}`);
		expect(text.split(expectedRoot).length - 1).toBe(1);
		expect(text).toContain(join("q1", "alpha.pdf"));
		expect(text).toContain(join("q1", "beta.pdf"));
		expect(text).toContain(join("q2", "gamma.pdf"));
		expect(text).toContain(join("q2", "delta.pdf"));

		const details = res.details as { sources: string[] };
		expect(details.sources.slice().sort()).toEqual(files.map((f) => resolve(f)).sort());
	});

	it("filters by original extension glob (*.pdf) on parsed mirrors", async () => {
		const pdf = join(docs, "contracts", "one.pdf");
		const hwp = join(docs, "contracts", "two.hwp");
		writeFileSync(pdf, Buffer.from([0x25, 0x50, 0x44, 0x46, 0x00]));
		writeFileSync(hwp, Buffer.from([0xd0, 0xcf, 0x00]));
		stageMirror([docs], pdf, "Token: SHARED-777\n");
		stageMirror([docs], hwp, "Token: SHARED-777\n");

		const tools = registerExtensionTools(
			createParsedMirrorToolsExtension({
				workspaceRoot: workspace,
				searchPaths: [docs],
			}),
		);
		const res = await tools
			.get("grep")!
			.execute("call-glob", { pattern: "SHARED-777", path: docs, glob: "*.pdf" }, undefined, undefined, {
				cwd: workspace,
			} as never);
		const text = res.content.find((c) => c.type === "text")?.text ?? "";
		expect(text).toContain(resolve(pdf));
		expect(text).not.toContain(resolve(hwp));
	});

	it("flags matched sources changed since the last refresh in directory-wide searches", async () => {
		const pdf = join(docs, "contracts", "changed.pdf");
		const fresh = join(docs, "contracts", "fresh.pdf");
		writeFileSync(pdf, Buffer.from([0x25, 0x50, 0x44, 0x46, 0x00]));
		writeFileSync(fresh, Buffer.from([0x25, 0x50, 0x44, 0x46, 0x01]));
		const { mirrorPath } = stageMirror([docs], pdf, "Token: STALE-CHECK-1\n");
		stageMirror([docs], fresh, "Token: STALE-CHECK-1\n");
		const past = new Date(Date.now() - 60_000);
		utimesSync(mirrorPath, past, past);
		writeFileSync(pdf, Buffer.from([0x25, 0x50, 0x44, 0x46, 0x02]));

		const mapper = createParsedMirrorMapper({ workspaceRoot: workspace, searchPaths: [docs] });
		const res = await runMirrorGrep({ mapper, target: mapper.toMirrorTarget(docs)!, pattern: "STALE-CHECK-1" });
		expect(res.output).toContain("changed since the last refresh");
		expect(res.output).toContain(resolve(pdf));
		// Only the changed file is named in the notice; the fresh one is not.
		const notice = res.output.slice(res.output.indexOf("changed since the last refresh"));
		expect(notice).not.toContain(resolve(fresh));
	});

	it("works via the pure-JS fallback when rg is unavailable", async () => {
		const pdf = join(docs, "contracts", "fallback.pdf");
		writeFileSync(pdf, Buffer.from([0x25, 0x50, 0x44, 0x46, 0x00]));
		stageMirror([docs], pdf, "Line 1\nNeedle: FALLBACK-42\nLine 3\n");

		const mapper = createParsedMirrorMapper({ workspaceRoot: workspace, searchPaths: [docs] });
		const target = mapper.toMirrorTarget(docs)!;
		const res = await runMirrorGrep({
			mapper,
			target,
			pattern: "FALLBACK-42",
			context: 1,
			rgPath: "/nonexistent/rg-binary",
		});
		expect(res.matchCount).toBe(1);
		expect(res.matchedSources).toEqual([resolve(pdf)]);
		expect(res.output).toContain("L2: Needle: FALLBACK-42");
		expect(res.output).toContain("L1- Line 1");
	});

	it("falls back to raw filesystem grep for files outside searchPaths and for newer plain-text files", async () => {
		const outside = join(root, "outside");
		mkdirSync(outside, { recursive: true });
		const outsideFile = join(outside, "code.ts");
		writeFileSync(outsideFile, "export const secret = 'OUTSIDE-123';\n");

		const txt = join(docs, "live.txt");
		writeFileSync(txt, "old text\n");
		const { mirrorPath } = stageMirror([docs], txt, "old text\n");
		const past = new Date(Date.now() - 60_000);
		utimesSync(mirrorPath, past, past);
		writeFileSync(txt, "brand new text LIVE-999\n");

		const tools = registerExtensionTools(
			createParsedMirrorToolsExtension({
				workspaceRoot: workspace,
				searchPaths: [docs],
			}),
		);
		const grepTool = tools.get("grep")!;

		const outRes = await grepTool.execute("c1", { pattern: "OUTSIDE-123", path: outside }, undefined, undefined, {
			cwd: workspace,
		} as never);
		expect(outRes.content[0]?.type === "text" ? outRes.content[0].text : "").toContain("OUTSIDE-123");

		const freshRes = await grepTool.execute("c2", { pattern: "LIVE-999", path: txt }, undefined, undefined, {
			cwd: workspace,
		} as never);
		expect(freshRes.content[0]?.type === "text" ? freshRes.content[0].text : "").toContain("LIVE-999");
	});

	it("read transparently serves parsed markdown mirror with offset/limit, page info, and [eN] id for PDFs, and raw file for plain text", async () => {
		const pdf = join(docs, "contracts", "manual.pdf");
		writeFileSync(pdf, Buffer.from([0x25, 0x50, 0x44, 0x46, 0x00, 0xff]));
		stageMirror(
			[docs],
			pdf,
			["# Manual", "Line two", "## Installation", "Run autorag refresh", "Verify output"].join("\n"),
			{
				mode: "layout",
				pageCount: 2,
				spans: [
					{ page: 1, lineStart: 1, lineEnd: 2 },
					{ page: 2, lineStart: 3, lineEnd: 5 },
				],
			},
		);
		const txt = join(docs, "plain.txt");
		writeFileSync(txt, "raw plain content\n");
		stageMirror([docs], txt, "stale mirror content\n");

		const ledger = new EvidenceLedger();
		const tools = registerExtensionTools(
			createParsedMirrorToolsExtension({
				workspaceRoot: workspace,
				searchPaths: [docs],
				ledger,
			}),
		);
		const readTool = tools.get("read")!;

		const pdfRes = await readTool.execute("r1", { path: pdf, offset: 3, limit: 2 }, undefined, undefined, {
			cwd: workspace,
		} as never);
		const pdfText = pdfRes.content.find((c) => c.type === "text")?.text ?? "";
		expect(pdfText).toContain("[e1 | Parsed mirror of ");
		expect(pdfText).toContain("page 2");
		expect(pdfText).toContain('section "Installation"');
		expect(pdfText).toContain("## Installation");
		expect(pdfText).toContain("Run autorag refresh");
		expect(pdfText).not.toContain("Line two");

		// Plain text reads directly from disk so edits are immediately visible.
		const txtRes = await readTool.execute("r2", { path: txt }, undefined, undefined, {
			cwd: workspace,
		} as never);
		const txtText = txtRes.content.find((c) => c.type === "text")?.text ?? "";
		expect(txtText).toContain("raw plain content");
		expect(txtText).not.toContain("stale mirror content");
	});

	it("read serves parsed mirror even for plain text when the file lives under a cloud root (avoids placeholder download)", async () => {
		const cloudDir = join(root, "cloud-drive");
		mkdirSync(cloudDir, { recursive: true });
		const cloudTxt = join(cloudDir, "notes.txt");
		writeFileSync(cloudTxt, "DO NOT HYDRATE ORIGINAL\n");
		stageMirror([cloudDir], cloudTxt, "MIRRORED CLOUD TEXT\n");

		const tools = registerExtensionTools(
			createParsedMirrorToolsExtension({
				workspaceRoot: workspace,
				searchPaths: [cloudDir],
				cloudRoots: async () => [{ path: cloudDir, kind: "file-provider", provider: "icloud" }],
			}),
		);
		const res = await tools.get("read")!.execute("r-cloud", { path: cloudTxt }, undefined, undefined, {
			cwd: workspace,
		} as never);
		const text = res.content.find((c) => c.type === "text")?.text ?? "";
		expect(text).toContain("MIRRORED CLOUD TEXT");
		expect(text).not.toContain("DO NOT HYDRATE ORIGINAL");
	});

	it("integrates into AutoRAGAgent session: model calls grep -> read on a PDF and cites [eN] cleanly", async () => {
		const pdf = join(docs, "contracts", "sla.pdf");
		writeFileSync(pdf, Buffer.from([0x25, 0x50, 0x44, 0x46, 0x00, 0x01, 0x02]));
		stageMirror([docs], pdf, "# SLA\n\n## Penalty\nDowntime penalty code is SLA-PEN-9001 (15% credit).\n", {
			mode: "layout",
			pageCount: 1,
			spans: [{ page: 1, lineStart: 1, lineEnd: 4 }],
		});

		const reg = registerFauxProvider({ api: `faux-mirror-grep-${randomUUID()}`, models: [{ id: "mirror-model" }] });
		reg.setResponses([
			fauxAssistantMessage([fauxToolCall("grep", { i: "Search SLA code", pattern: "SLA-PEN-9001", path: docs })], {
				stopReason: "toolUse",
			}),
			fauxAssistantMessage([fauxToolCall("read", { i: "Read SLA clause", path: pdf, offset: 3, limit: 2 })], {
				stopReason: "toolUse",
			}),
			fauxAssistantMessage("The downtime penalty code is SLA-PEN-9001 with a 15% credit [e1]."),
		]);

		const jev = citationsRelevant(
			new MockBackend({
				[QUERY_ROUTE_QUESTION_ID]: {
					answer: "extra",
					distribution: { local: 0.1, organize: 0.1, extra: 0.8 },
					confidence: 0.8,
				},
				[DECOMPOSE_QUESTION_ID]: { answer: 0.1 },
				[FOLLOW_UP_QUESTION_ID]: { answer: 0.1 },
			}),
		);

		const agent = new AutoRAGAgent({
			model: reg.getModel(),
			apiKey: "test-key",
			searchPaths: [docs],
			workspacePath: workspace,
			memoryPath: join(root, "memory.json"),
			minSync: { autoInstall: false },
			jev: { backend: jev },
		});

		const observedTools: string[] = [];
		agent.subscribe((event) => {
			if (event.type === "tool_execution_end") observedTools.push(event.toolName);
		});

		try {
			const response = await agent.searchDocuments("What is SLA-PEN-9001?");
			expect(response.answer).toContain("SLA-PEN-9001");
			expect(response.results.length).toBe(1);
			expect(response.results[0]?.source).toBe(realpathSync(pdf));
			expect(observedTools).toEqual(["grep", "read"]);
		} finally {
			agent.stopAutoRefresh();
			reg.unregister();
		}
	});
});

describe("buildSystemPrompt parsed-mirror guidance", () => {
	it("instructs the agent to actively use parsed-mirror grep and read instead of bash grep", () => {
		const prompt = buildSystemPrompt({
			toolNames: ["read", "bash", "grep", "search_all_documents", "lightfind_search"],
		});
		expect(prompt).toContain("Parsed-mirror `grep` and `read`");
		expect(prompt).toContain("PDF, HWP/HWPX, DOCX, XLSX, PPTX, EML");
		expect(prompt).toContain("offset=L#");
		expect(prompt).toContain("prefer the `grep` tool over `bash` `grep`/`rg`");
	});
});
