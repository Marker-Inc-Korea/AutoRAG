import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI, ToolDefinition } from "@earendil-works/pi-coding-agent";
import { afterEach, describe, expect, it } from "vitest";
import { EvidenceLedger } from "../../src/agent/evidence-ledger.ts";
import { createParsedMirrorToolsExtension } from "../../src/agent/parsed-mirror-tools.ts";
import { minSyncDocumentPath, minSyncWorkspaceRoot } from "../../src/minsync/paths.ts";
import { writeParsedRefreshReadiness } from "../../src/mirror/paths.ts";

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
	const dir = mkdtempSync(join(tmpdir(), prefix));
	tempDirs.push(dir);
	return dir;
}

afterEach(() => {
	while (tempDirs.length > 0) {
		const dir = tempDirs.pop()!;
		rmSync(dir, { recursive: true, force: true });
	}
});

function registerGrepTool(options: Parameters<typeof createParsedMirrorToolsExtension>[0]): ToolDefinition {
	const registered = new Map<string, ToolDefinition>();
	const ext = createParsedMirrorToolsExtension(options);
	ext({ registerTool: (def: ToolDefinition) => registered.set(def.name, def) } as unknown as ExtensionAPI);
	const grepTool = registered.get("grep");
	if (grepTool === undefined) throw new Error("grep tool was not registered");
	return grepTool;
}

function writeMirror(wsRoot: string, virtualPath: string, content: string): string {
	const mirrorPath = minSyncDocumentPath(minSyncWorkspaceRoot(wsRoot), virtualPath);
	mkdirSync(join(mirrorPath, ".."), { recursive: true });
	writeFileSync(mirrorPath, content, "utf8");
	return mirrorPath;
}

function textOf(result: { content: readonly { type: string; text?: string }[] }): string {
	return result.content
		.filter((item): item is { type: "text"; text: string } => item.type === "text" && typeof item.text === "string")
		.map((item) => item.text)
		.join("\n");
}

describe("dual-surface grep during incomplete parsing", () => {
	it("searches both parsed mirrors and unmirrored plain text without rescanning mirrored files", async () => {
		const root = makeTempDir("autorag-dual-grep-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });

		const pdfPath = join(docs, "contract.pdf");
		const mirroredNotePath = join(docs, "mirrored-note.md");
		const unmirroredNotePath = join(docs, "unmirrored-note.md");
		const unparsedPdfPath = join(docs, "unparsed.pdf");

		writeFileSync(pdfPath, "%PDF-1.4 binary placeholder");
		writeFileSync(mirroredNotePath, "RAW_ONLY_MARKER_MUST_NOT_BE_SCANNED\npenalty clause raw-dup\n", "utf8");
		writeFileSync(unmirroredNotePath, "penalty clause in unmirrored plain text\n", "utf8");
		writeFileSync(unparsedPdfPath, "%PDF-1.4 penalty clause raw binary\n");

		writeMirror(root, "/docs/contract.pdf", "Article 1\npenalty clause inside parsed pdf\n");
		writeMirror(root, "/docs/mirrored-note.md", "penalty clause inside mirrored note\n");

		const ledger = new EvidenceLedger();
		const grepTool = registerGrepTool({ workspaceRoot: root, searchPaths: [docs], ledger });

		const res = await grepTool.execute("g1", { pattern: "penalty clause", path: docs }, undefined, undefined, {
			cwd: root,
		} as never);
		const text = textOf(res);
		const details = res.details as {
			readonly sources?: readonly string[];
			readonly dualSurface?: boolean;
		};

		expect(details.dualSurface).toBe(true);
		expect(details.sources).toContain(pdfPath);
		expect(details.sources).toContain(mirroredNotePath);
		expect(details.sources).toContain(unmirroredNotePath);
		expect(details.sources).not.toContain(unparsedPdfPath);
		expect(text).toContain("penalty clause inside parsed pdf");
		expect(text).toContain("penalty clause inside mirrored note");
		expect(text).toContain("penalty clause in unmirrored plain text");
		expect(text).not.toContain("penalty clause raw-dup");
		expect(text).toContain("filename_search");

		const sentinel = await grepTool.execute(
			"g2",
			{ pattern: "RAW_ONLY_MARKER_MUST_NOT_BE_SCANNED", path: docs },
			undefined,
			undefined,
			{ cwd: root } as never,
		);
		const sentinelDetails = sentinel.details as { readonly matchCount?: number };
		expect(sentinelDetails.matchCount).toBe(0);
	});

	it("skips raw scanning completely once parsed refresh readiness is marked complete", async () => {
		const root = makeTempDir("autorag-dual-grep-complete-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });

		const pdfPath = join(docs, "contract.pdf");
		const unmirroredNotePath = join(docs, "unmirrored-note.md");
		writeFileSync(pdfPath, "%PDF-1.4");
		writeFileSync(unmirroredNotePath, "penalty clause in unmirrored file\n", "utf8");
		writeMirror(root, "/docs/contract.pdf", "penalty clause inside parsed pdf\n");
		writeParsedRefreshReadiness(root);

		const grepTool = registerGrepTool({ workspaceRoot: root, searchPaths: [docs], ledger: new EvidenceLedger() });
		const res = await grepTool.execute(
			"g-complete",
			{ pattern: "penalty clause", path: docs },
			undefined,
			undefined,
			{ cwd: root } as never,
		);
		const details = res.details as { readonly sources?: readonly string[]; readonly dualSurface?: boolean };
		expect(details.dualSurface).not.toBe(true);
		expect(details.sources).toEqual([pdfPath]);
	});

	it("searches unmirrored plain text when no mirror tree exists yet (0% indexed) and guides to filename_search", async () => {
		const root = makeTempDir("autorag-dual-grep-zero-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const notePath = join(docs, "budget.md");
		const pdfPath = join(docs, "budget.pdf");
		writeFileSync(notePath, "Q4 budget target is 50M\n", "utf8");
		writeFileSync(pdfPath, "%PDF-1.4 Q4 budget target binary\n");

		const grepTool = registerGrepTool({ workspaceRoot: root, searchPaths: [docs], ledger: new EvidenceLedger() });
		const res = await grepTool.execute("g-zero", { pattern: "Q4 budget target" }, undefined, undefined, {
			cwd: root,
		} as never);
		const text = textOf(res);
		const details = res.details as { readonly sources?: readonly string[]; readonly dualSurface?: boolean };
		expect(details.dualSurface).toBe(true);
		expect(details.sources).toEqual([notePath]);
		expect(text).toContain("[e1]");
		expect(text).toContain("filename_search");
	});

	it("skips raw filesystem scan under cloud roots to avoid hydrating placeholders", async () => {
		const root = makeTempDir("autorag-dual-grep-cloud-");
		const docs = join(root, "cloud-docs");
		mkdirSync(docs, { recursive: true });
		const pdfPath = join(docs, "contract.pdf");
		const unmirroredNotePath = join(docs, "placeholder-note.md");
		writeFileSync(pdfPath, "%PDF-1.4");
		writeFileSync(unmirroredNotePath, "cloud secret clause\n", "utf8");
		writeMirror(root, "/cloud-docs/contract.pdf", "parsed mirror clause\n");

		const grepTool = registerGrepTool({
			workspaceRoot: root,
			searchPaths: [docs],
			ledger: new EvidenceLedger(),
			cloudRoots: async () => [{ path: docs, kind: "file-provider", provider: "icloud" }],
		});
		const res = await grepTool.execute(
			"g-cloud",
			{ pattern: "cloud secret clause", path: docs },
			undefined,
			undefined,
			{ cwd: root } as never,
		);
		const details = res.details as { readonly sources?: readonly string[] };
		expect(details.sources).toEqual([]);
	});

	it("skips raw scanning when glob restricts to binary document extensions like *.pdf", async () => {
		const root = makeTempDir("autorag-dual-grep-glob-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const notePath = join(docs, "notes.md");
		writeFileSync(notePath, "target token\n", "utf8");
		writeMirror(root, "/docs/other.pdf", "unrelated\n");

		const grepTool = registerGrepTool({ workspaceRoot: root, searchPaths: [docs], ledger: new EvidenceLedger() });
		const res = await grepTool.execute(
			"g-glob",
			{ pattern: "target token", path: docs, glob: "*.pdf" },
			undefined,
			undefined,
			{ cwd: root } as never,
		);
		const details = res.details as { readonly sources?: readonly string[] };
		expect(details.sources).toEqual([]);
	});

	it("avoids rescanning mirrored files in JS fallback mode when rgPath is unavailable", async () => {
		const root = makeTempDir("autorag-dual-grep-js-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const mirroredNotePath = join(docs, "mirrored.md");
		const unmirroredNotePath = join(docs, "unmirrored.md");
		writeFileSync(mirroredNotePath, "RAW_ONLY_JS_SENTINEL\nshared token\n", "utf8");
		writeFileSync(unmirroredNotePath, "shared token in unmirrored\n", "utf8");
		writeMirror(root, "/docs/mirrored.md", "shared token in mirror\n");

		const grepTool = registerGrepTool({
			workspaceRoot: root,
			searchPaths: [docs],
			ledger: new EvidenceLedger(),
			rgPath: "/nonexistent/rg-binary",
		});
		const res = await grepTool.execute("g-js", { pattern: "shared token", path: docs }, undefined, undefined, {
			cwd: root,
		} as never);
		const details = res.details as { readonly sources?: readonly string[] };
		expect(details.sources).toContain(mirroredNotePath);
		expect(details.sources).toContain(unmirroredNotePath);

		const sentinel = await grepTool.execute(
			"g-js-sentinel",
			{ pattern: "RAW_ONLY_JS_SENTINEL", path: docs },
			undefined,
			undefined,
			{ cwd: root } as never,
		);
		const sentinelDetails = sentinel.details as { readonly matchCount?: number };
		expect(sentinelDetails.matchCount).toBe(0);
	});
});
