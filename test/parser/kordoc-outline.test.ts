import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI, ToolDefinition } from "@earendil-works/pi-coding-agent";
import { afterEach, describe, expect, it } from "vitest";
import { EvidenceLedger } from "../../src/agent/evidence-ledger.ts";
import { createParsedMirrorToolsExtension } from "../../src/agent/parsed-mirror-tools.ts";
import { planSourceRoots } from "../../src/filesystem/source-paths.ts";
import { minSyncDocumentPath, minSyncWorkspaceRoot } from "../../src/minsync/paths.ts";
import { readOutlineSidecar, writePagesSidecar } from "../../src/mirror/pages-sidecar.ts";
import { parsedOutputPath } from "../../src/mirror/paths.ts";
import { KordocParser } from "../../src/parser/kordoc.ts";

const tempDirs: string[] = [];

afterEach(() => {
	while (tempDirs.length > 0) {
		rmSync(tempDirs.pop()!, { recursive: true, force: true });
	}
});

describe("kordoc outline propagation and read(outline=true)", () => {
	it("maps kordoc outline page numbers to aligned markdown lines", async () => {
		const parser = new KordocParser({
			parse: async () => ({
				success: true,
				fileType: "pdf",
				markdown: "# Chapter 1\nIntro paragraph\n\n# Chapter 2\nSecond paragraph",
				pages: [
					{ pageNumber: 1, markdown: "# Chapter 1\nIntro paragraph" },
					{ pageNumber: 2, markdown: "# Chapter 2\nSecond paragraph" },
				],
				outline: [
					{ level: 1, text: "Chapter 1", pageNumber: 1 },
					{ level: 1, text: "Chapter 2", pageNumber: 2 },
				],
				metadata: { pageCount: 2, pageMode: "layout" },
			}),
		});

		const output = await parser.parse({ virtualPath: "/books/test.pdf", bytes: new Uint8Array([1, 2, 3]) });
		expect(output.outline).toEqual([
			{ level: 1, text: "Chapter 1", pageNumber: 1, lineStart: 1 },
			{ level: 1, text: "Chapter 2", pageNumber: 2, lineStart: 4 },
		]);
	});

	it("persists outline in pages sidecar and serves it through read(outline=true) with file metadata", async () => {
		const root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-outline-")));
		tempDirs.push(root);
		const docsDir = join(root, "docs");
		const workspaceDir = join(root, "ws");
		mkdirSync(docsDir, { recursive: true });
		mkdirSync(workspaceDir, { recursive: true });

		const pdfPath = join(docsDir, "guide.pdf");
		writeFileSync(pdfPath, "dummy pdf payload");

		const [rootPlan] = planSourceRoots([docsDir]);
		const virtualPath = `${rootPlan!.prefix}/guide.pdf`;
		const mirrorMarkdown = "# Chapter 1\nFirst section body\n\n## Section 1.1\nDetail body\n";
		const minSyncMirrorPath = minSyncDocumentPath(minSyncWorkspaceRoot(workspaceDir), virtualPath);
		mkdirSync(join(minSyncMirrorPath, ".."), { recursive: true });
		writeFileSync(minSyncMirrorPath, mirrorMarkdown, "utf8");

		const pagesMirrorPath = parsedOutputPath(workspaceDir, virtualPath);
		writePagesSidecar(
			pagesMirrorPath,
			mirrorMarkdown,
			{
				mode: "layout",
				pageCount: 2,
				spans: [
					{ page: 1, lineStart: 1, lineEnd: 3 },
					{ page: 2, lineStart: 4, lineEnd: 5 },
				],
			},
			[
				{ level: 1, text: "Chapter 1", pageNumber: 1, lineStart: 1 },
				{ level: 2, text: "Section 1.1", pageNumber: 2, lineStart: 4 },
			],
		);

		expect(readOutlineSidecar(pagesMirrorPath, mirrorMarkdown)).toHaveLength(2);
		expect(readOutlineSidecar(pagesMirrorPath, "changed markdown")).toBeUndefined();

		const tools = new Map<string, ToolDefinition>();
		const ext = createParsedMirrorToolsExtension({
			workspaceRoot: workspaceDir,
			searchPaths: [docsDir],
			ledger: new EvidenceLedger(),
		});
		ext({
			registerTool: (tool: ToolDefinition) => {
				tools.set(tool.name, tool);
			},
		} as unknown as ExtensionAPI);

		const readTool = tools.get("read");
		expect(readTool).toBeDefined();

		const outlineResult = await readTool!.execute("call-1", { path: pdfPath, outline: true }, undefined, undefined, {
			cwd: workspaceDir,
		} as never);
		const outlineText = (outlineResult.content[0] as { text: string }).text;
		expect(outlineText).toContain("Chapter 1 (p.1, L1)");
		expect(outlineText).toContain("Section 1.1 (p.2, L4)");
		expect(outlineText).toContain("modified=");

		const readResult = await readTool!.execute("call-2", { path: pdfPath }, undefined, undefined, {
			cwd: workspaceDir,
		} as never);
		const readText = (readResult.content[0] as { text: string }).text;
		expect(readText).toContain("modified=");
		expect(readText).toContain("size=");
	});
});
