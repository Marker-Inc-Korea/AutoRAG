import { copyFileSync, existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import type { ExtensionAPI, ToolDefinition } from "@earendil-works/pi-coding-agent";
import { afterEach, describe, expect, it } from "vitest";
import { EvidenceLedger } from "../../src/agent/evidence-ledger.ts";
import { createParsedMirrorToolsExtension } from "../../src/agent/parsed-mirror-tools.ts";
import { minSyncDocumentPath, minSyncWorkspaceRoot } from "../../src/minsync/paths.ts";
import { type JitParseOutcome, type JitParseTarget, parseDocumentOnDemand } from "../../src/mirror/jit-parse.ts";

const tempDirs: string[] = [];
const HWP_FIXTURE = resolve("test/fixtures/hwp5/minimal-body-table.hwp");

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

function registerReadTool(options: Parameters<typeof createParsedMirrorToolsExtension>[0]): ToolDefinition {
	const registered = new Map<string, ToolDefinition>();
	const ext = createParsedMirrorToolsExtension(options);
	ext({ registerTool: (def: ToolDefinition) => registered.set(def.name, def) } as unknown as ExtensionAPI);
	const readTool = registered.get("read");
	if (readTool === undefined) throw new Error("read tool was not registered");
	return readTool;
}

function textOf(result: { content: readonly { type: string; text?: string }[] }): string {
	return result.content
		.filter((item): item is { type: "text"; text: string } => item.type === "text" && typeof item.text === "string")
		.map((item) => item.text)
		.join("\n");
}

describe("JIT on-demand document parsing in read tool", () => {
	it("parses an unindexed HWP binary on demand, caches its mirror, and serves from cache on the second read", async () => {
		const root = makeTempDir("autorag-jit-hwp-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const hwpPath = join(docs, "proposal.hwp");
		copyFileSync(HWP_FIXTURE, hwpPath);

		const ledger = new EvidenceLedger();
		const jitCalls: JitParseTarget[] = [];
		const readTool = registerReadTool({
			workspaceRoot: root,
			searchPaths: [docs],
			ledger,
			jitParse: async (target) => {
				jitCalls.push(target);
				return parseDocumentOnDemand(target, { workspaceRoot: root });
			},
		});

		const first = await readTool.execute("r1", { path: hwpPath }, undefined, undefined, { cwd: root } as never);
		const firstText = textOf(first);
		expect(jitCalls).toHaveLength(1);
		expect(firstText).toContain("[e1 |");
		expect(firstText).toContain("parsed on demand");
		expect(firstText).toContain("편집 탭");
		expect(firstText).not.toContain("\u0000");

		const expectedMirror = minSyncDocumentPath(minSyncWorkspaceRoot(root), "/docs/proposal.hwp");
		expect(existsSync(expectedMirror)).toBe(true);

		const second = await readTool.execute("r2", { path: hwpPath }, undefined, undefined, { cwd: root } as never);
		const secondText = textOf(second);
		expect(jitCalls).toHaveLength(1);
		expect(secondText).toContain("[e1 |");
		expect(secondText).not.toContain("parsed on demand");
		expect(secondText).toContain("편집 탭");
	});

	it("parses an unindexed document for outline=true and returns headings from the persisted mirror", async () => {
		const root = makeTempDir("autorag-jit-outline-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const emlPath = join(docs, "memo.eml");
		writeFileSync(
			emlPath,
			[
				"From: alice@example.com",
				"To: bob@example.com",
				"Subject: Q4 Budget Plan",
				"Date: Tue, 22 Dec 2026 09:00:00 +0900",
				"Content-Type: text/plain; charset=utf-8",
				"",
				"# Executive Summary",
				"Revenue target is 120M.",
				"",
				"## Risk Factors",
				"Supply chain lead time.",
			].join("\r\n"),
			"utf8",
		);

		const readTool = registerReadTool({
			workspaceRoot: root,
			searchPaths: [docs],
			ledger: new EvidenceLedger(),
		});

		const outlineResult = await readTool.execute("o1", { path: emlPath, outline: true }, undefined, undefined, {
			cwd: root,
		} as never);
		const text = textOf(outlineResult);
		expect(text).toContain("Executive Summary");
		expect(text).toContain("Risk Factors");
	});

	it("parses a binary document outside searchPaths without writing into the workspace mirror tree", async () => {
		const root = makeTempDir("autorag-jit-outside-ws-");
		const docs = join(root, "docs");
		const external = makeTempDir("autorag-jit-outside-ext-");
		mkdirSync(docs, { recursive: true });
		const externalHwp = join(external, "outside.hwp");
		copyFileSync(HWP_FIXTURE, externalHwp);

		const ledger = new EvidenceLedger();
		const readTool = registerReadTool({
			workspaceRoot: root,
			searchPaths: [docs],
			ledger,
		});

		const result = await readTool.execute("ext1", { path: externalHwp }, undefined, undefined, {
			cwd: root,
		} as never);
		const text = textOf(result);
		expect(text).toContain("[e1 |");
		expect(text).toContain(externalHwp);
		expect(text).not.toContain("\u0000");
		expect(existsSync(join(minSyncWorkspaceRoot(root), "files"))).toBe(false);
	});

	it("refuses to dump raw binary bytes when JIT parsing fails, hits size limit, or sees a cloud placeholder", async () => {
		const root = makeTempDir("autorag-jit-guards-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const badPdf = join(docs, "corrupt.pdf");
		writeFileSync(badPdf, Buffer.from([0x25, 0x50, 0x44, 0x46, 0x00, 0xff, 0xfe, 0x01]));

		const failedRead = registerReadTool({
			workspaceRoot: root,
			searchPaths: [docs],
			jitParse: async (): Promise<JitParseOutcome> => ({
				ok: false,
				reason: "parse-failed",
				message: "encrypted PDF",
			}),
		});
		const failedRes = await failedRead.execute("f1", { path: badPdf }, undefined, undefined, { cwd: root } as never);
		expect(textOf(failedRes)).toContain("encrypted PDF");
		expect(textOf(failedRes)).not.toContain("\u0000");

		const cloudRead = registerReadTool({
			workspaceRoot: root,
			searchPaths: [docs],
			isCloudPlaceholder: async () => true,
		});
		const cloudRes = await cloudRead.execute("c1", { path: badPdf }, undefined, undefined, { cwd: root } as never);
		expect(textOf(cloudRes)).toContain("cloud-placeholder");
		expect(textOf(cloudRes)).not.toContain("\u0000");

		const oversizedRead = registerReadTool({
			workspaceRoot: root,
			searchPaths: [docs],
			maxSourceBytes: 4,
		});
		const oversizedRes = await oversizedRead.execute("s1", { path: badPdf }, undefined, undefined, {
			cwd: root,
		} as never);
		expect(textOf(oversizedRes)).toContain("too-large");
		expect(textOf(oversizedRes)).not.toContain("\u0000");
	});
});
