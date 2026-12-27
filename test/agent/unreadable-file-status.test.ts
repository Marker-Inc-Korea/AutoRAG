import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { loadMirrorIndex } from "../../src/mirror/index.ts";
import type { KordocParseFn } from "../../src/parser/kordoc.ts";

let workspace: string;
let docs: string;

beforeEach(() => {
	workspace = realpathSync(mkdtempSync(join(tmpdir(), "autorag-unreadable-status-")));
	docs = join(workspace, "docs");
	mkdirSync(docs, { recursive: true });
});

afterEach(() => {
	rmSync(workspace, { recursive: true, force: true });
});

const unreadablePdfParse: KordocParseFn = async () => ({
	success: true,
	fileType: "pdf",
	markdown: "",
	warnings: [{ code: "NEEDS_OCR", message: "이미지 기반 PDF (1페이지, 텍스트 0자)" }],
});

const readablePdfParse: KordocParseFn = async () => ({
	success: true,
	fileType: "pdf",
	markdown: "ocr body",
});

function makeAgent(parse: KordocParseFn = unreadablePdfParse): AutoRAGAgent {
	return new AutoRAGAgent({
		searchPaths: [docs],
		memoryPath: join(workspace, "memory.json"),
		workspacePath: workspace,
		lightfind: false,
		minSync: { autoInstall: false },
		parserOptions: { kordoc: { parse } },
	});
}

describe("needs-ocr status persistence", () => {
	it("records the unreadable file as skipped and surfaces it in a new agent's status", async () => {
		writeFileSync(join(docs, "scan.pdf"), Buffer.from([1, 2, 3]));
		writeFileSync(join(docs, "ok.txt"), "Fine\n");

		const refreshed = await makeAgent().refresh(true, { methods: ["parsed"] });

		expect(refreshed).toMatchObject({ scanned: 2, written: 1, skipped: 1 });
		const index = loadMirrorIndex(workspace);
		expect(index.entries["/docs/scan.pdf"]).toBeUndefined();
		expect(index.skipped?.["/docs/scan.pdf"]).toMatchObject({ reason: "needs-ocr" });
		const refreshWarnings = refreshed.diagnostics.filter((d) => d.code === "needs-ocr");
		expect(refreshWarnings).toHaveLength(1);
		expect(refreshWarnings[0]).toMatchObject({
			code: "needs-ocr",
			severity: "warning",
			source: "/docs/scan.pdf",
		});

		const status = await makeAgent().getRefreshStatus();
		const statusWarnings = status.diagnostics.filter((d) => d.code === "needs-ocr");
		expect(statusWarnings).toHaveLength(1);
		expect(statusWarnings[0]).toMatchObject({
			code: "needs-ocr",
			severity: "warning",
			source: "/docs/scan.pdf",
		});
	});

	it("keeps the warning on a later refresh that does not reparse the file", async () => {
		writeFileSync(join(docs, "scan.pdf"), Buffer.from([1, 2, 3]));
		await makeAgent().refresh(true, { methods: ["parsed"] });

		const second = await makeAgent().refresh(false, { methods: ["parsed"] });
		expect(second).toMatchObject({ scanned: 1, written: 0, skipped: 1 });
		expect(second.diagnostics.filter((d) => d.code === "needs-ocr")).toMatchObject([
			{ code: "needs-ocr", severity: "warning", source: "/docs/scan.pdf" },
		]);

		const status = await makeAgent().getRefreshStatus();
		expect(status.diagnostics.filter((d) => d.code === "needs-ocr")).toMatchObject([
			{ code: "needs-ocr", severity: "warning", source: "/docs/scan.pdf" },
		]);
	});

	it("clears the persisted warning once the source is deleted", async () => {
		const file = join(docs, "scan.pdf");
		writeFileSync(file, Buffer.from([1, 2, 3]));
		await makeAgent().refresh(true, { methods: ["parsed"] });

		rmSync(file);
		const removed = await makeAgent().refresh(false, { methods: ["parsed"] });
		expect(removed.diagnostics.filter((d) => d.code === "needs-ocr")).toEqual([]);

		const status = await makeAgent().getRefreshStatus();
		expect(status.diagnostics.filter((d) => d.code === "needs-ocr")).toEqual([]);
	});

	it("clears the persisted warning once a later refresh reads the file", async () => {
		writeFileSync(join(docs, "scan.pdf"), Buffer.from([1, 2, 3]));
		await makeAgent().refresh(true, { methods: ["parsed"] });

		const recovered = await makeAgent(readablePdfParse).refresh(true, { methods: ["parsed"] });
		expect(recovered.diagnostics.filter((d) => d.code === "needs-ocr")).toEqual([]);
		expect(loadMirrorIndex(workspace).entries["/docs/scan.pdf"]).toBeDefined();

		const status = await makeAgent(readablePdfParse).getRefreshStatus();
		expect(status.diagnostics.filter((d) => d.code === "needs-ocr")).toEqual([]);
	});
});
