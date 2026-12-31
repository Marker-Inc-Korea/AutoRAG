import {
	copyFileSync,
	existsSync,
	mkdirSync,
	mkdtempSync,
	readFileSync,
	rmSync,
	symlinkSync,
	unlinkSync,
	utimesSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import type { ExtensionAPI, ToolDefinition } from "@earendil-works/pi-coding-agent";
import { afterEach, describe, expect, it } from "vitest";
import { EvidenceLedger } from "../../src/agent/evidence-ledger.ts";
import { createParsedMirrorToolsExtension } from "../../src/agent/parsed-mirror-tools.ts";
import { minSyncDocumentPath, minSyncWorkspaceRoot } from "../../src/minsync/paths.ts";
import {
	DEFAULT_STALE_JIT_PARSE_TIMEOUT_MS,
	type JitParseOutcome,
	type JitParseTarget,
	parseDocumentOnDemand,
} from "../../src/mirror/jit-parse.ts";
import { ParserRegistry } from "../../src/parser/registry.ts";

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
	it("reads plain text .db files but does not expose raw binary databases", async () => {
		const root = makeTempDir("autorag-jit-db-");
		const tool = registerReadTool({ workspaceRoot: root, searchPaths: [root], ledger: new EvidenceLedger() });
		const path = join(root, "read.db");
		const read = async () => textOf(await tool.execute("db", { path }, undefined, undefined, { cwd: root } as never));
		writeFileSync(path, "marker_1357");
		expect(await read()).toContain("marker_1357");
		for (const header of [Buffer.from("SQLite format 3\0"), Buffer.from([255, 254]), Buffer.from([1, 2])]) {
			writeFileSync(path, Buffer.concat([header, Buffer.from("marker_1357")]));
			expect(await read()).not.toContain("marker_1357");
		}
	});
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

function stageMirrorFile(workspaceRoot: string, virtualPath: string, content: string, ageSeconds: number): string {
	const mirrorPath = minSyncDocumentPath(minSyncWorkspaceRoot(workspaceRoot), virtualPath);
	mkdirSync(dirname(mirrorPath), { recursive: true });
	writeFileSync(mirrorPath, content, "utf8");
	const past = new Date(Date.now() - ageSeconds * 1000);
	utimesSync(mirrorPath, past, past);
	return mirrorPath;
}

describe("bounded stale-mirror JIT re-parsing in read tool", () => {
	it("re-parses a modified mirrored binary once with bounded timeout, updates the mirror, and serves fresh cache next time", async () => {
		const root = makeTempDir("autorag-stale-jit-ok-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const htmlPath = join(docs, "brief.html");
		writeFileSync(htmlPath, "<html><body><h1>Release Plan</h1><p>Launch date: Dec 30</p></body></html>", "utf8");
		const mirrorPath = stageMirrorFile(root, "/docs/brief.html", "# Release Plan\n\nLaunch date: Dec 23\n", 120);

		const recordedCalls: Array<{
			readonly target: JitParseTarget;
			readonly timeoutMs?: number;
			readonly stale?: boolean;
		}> = [];
		const readTool = registerReadTool({
			workspaceRoot: root,
			searchPaths: [docs],
			ledger: new EvidenceLedger(),
			jitParse: async (target, opts) => {
				recordedCalls.push({ target, timeoutMs: opts?.timeoutMs, stale: opts?.stale });
				return parseDocumentOnDemand(target, {
					workspaceRoot: root,
					timeoutMs: opts?.timeoutMs,
					rejectSymlinks: opts?.stale === true,
				});
			},
		});

		const first = await readTool.execute("r1", { path: htmlPath }, undefined, undefined, { cwd: root } as never);
		const firstText = textOf(first);
		expect(recordedCalls).toHaveLength(1);
		expect(recordedCalls[0]?.stale).toBe(true);
		expect(recordedCalls[0]?.timeoutMs).toBe(DEFAULT_STALE_JIT_PARSE_TIMEOUT_MS);
		expect(firstText).toContain("refreshed on demand");
		expect(firstText).toContain("Launch date: Dec 30");
		expect(firstText).not.toContain("Launch date: Dec 23");
		expect(firstText).not.toContain("warning: source modified after last refresh");
		expect(readFileSync(mirrorPath, "utf8")).toContain("Launch date: Dec 30");

		const second = await readTool.execute("r2", { path: htmlPath }, undefined, undefined, { cwd: root } as never);
		const secondText = textOf(second);
		expect(recordedCalls).toHaveLength(1);
		expect(secondText).toContain("Launch date: Dec 30");
		expect(secondText).not.toContain("refreshed on demand");
		expect(secondText).not.toContain("warning: source modified after last refresh");
	});

	it("avoids repeated re-parsing when a modified source file has a future mtime", async () => {
		const root = makeTempDir("autorag-stale-jit-future-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const htmlPath = join(docs, "future.html");
		writeFileSync(htmlPath, "<html><body><h1>Future Revision</h1><p>Budget: 4800</p></body></html>", "utf8");
		const future = new Date(Date.now() + 60_000);
		utimesSync(htmlPath, future, future);
		stageMirrorFile(root, "/docs/future.html", "# Old Revision\n\nBudget: 3200\n", 120);

		let calls = 0;
		const readTool = registerReadTool({
			workspaceRoot: root,
			searchPaths: [docs],
			jitParse: async (target, opts) => {
				calls += 1;
				return parseDocumentOnDemand(target, {
					workspaceRoot: root,
					timeoutMs: opts?.timeoutMs,
					rejectSymlinks: opts?.stale === true,
				});
			},
		});

		const first = await readTool.execute("f1", { path: htmlPath }, undefined, undefined, { cwd: root } as never);
		expect(textOf(first)).toContain("Budget: 4800");
		expect(calls).toBe(1);

		const second = await readTool.execute("f2", { path: htmlPath }, undefined, undefined, { cwd: root } as never);
		expect(textOf(second)).toContain("Budget: 4800");
		expect(calls).toBe(1);
	});

	it("refreshes stale mirrored binaries for outline=true and invalidates cached headings", async () => {
		const root = makeTempDir("autorag-stale-jit-outline-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const emlPath = join(docs, "plan.eml");
		writeFileSync(
			emlPath,
			[
				"From: alice@example.com",
				"To: bob@example.com",
				"Subject: Updated Plan",
				"Content-Type: text/plain; charset=utf-8",
				"",
				"# Updated Roadmap",
				"New milestones.",
				"",
				"## Budget Revision",
				"Revised cap.",
			].join("\r\n"),
			"utf8",
		);
		stageMirrorFile(root, "/docs/plan.eml", "# Legacy Section\n\nOld text.\n", 120);

		const readTool = registerReadTool({
			workspaceRoot: root,
			searchPaths: [docs],
			ledger: new EvidenceLedger(),
		});

		const outlineResult = await readTool.execute("o1", { path: emlPath, outline: true }, undefined, undefined, {
			cwd: root,
		} as never);
		const text = textOf(outlineResult);
		expect(text).toContain("refreshed on demand");
		expect(text).toContain("Updated Roadmap");
		expect(text).toContain("Budget Revision");
		expect(text).not.toContain("Legacy Section");
	});

	it("skips JIT re-parsing when the mirrored binary is already up to date", async () => {
		const root = makeTempDir("autorag-stale-jit-fresh-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const htmlPath = join(docs, "clean.html");
		writeFileSync(htmlPath, "<html><body><p>Fresh body</p></body></html>", "utf8");
		const oldTime = new Date(Date.now() - 120_000);
		utimesSync(htmlPath, oldTime, oldTime);
		stageMirrorFile(root, "/docs/clean.html", "Fresh body\n", 10);

		let calls = 0;
		const readTool = registerReadTool({
			workspaceRoot: root,
			searchPaths: [docs],
			jitParse: async (target) => {
				calls += 1;
				return parseDocumentOnDemand(target, { workspaceRoot: root });
			},
		});

		const result = await readTool.execute("c1", { path: htmlPath }, undefined, undefined, { cwd: root } as never);
		expect(calls).toBe(0);
		expect(textOf(result)).toContain("Fresh body");
		expect(textOf(result)).not.toContain("refreshed on demand");
	});

	it("falls back to the existing mirror when stale JIT parsing exceeds the timeout without late mirror overwrite", async () => {
		const root = makeTempDir("autorag-stale-jit-timeout-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const htmlPath = join(docs, "slow.html");
		writeFileSync(htmlPath, "<html><body><p>Updated slow body</p></body></html>", "utf8");
		const mirrorPath = stageMirrorFile(root, "/docs/slow.html", "Previous cached mirror body\n", 120);

		const slowRegistry = new ParserRegistry([
			{
				name: "slow-html",
				version: "1",
				extensions: [".html"],
				readsBytes: true,
				parse: async () => {
					await new Promise((resolveDelay) => setTimeout(resolveDelay, 220));
					return { markdown: "LATE OVERWRITE CONTENT" };
				},
			},
		]);

		const readTool = registerReadTool({
			workspaceRoot: root,
			searchPaths: [docs],
			staleJitTimeoutMs: 40,
			jitParse: (target, opts) =>
				parseDocumentOnDemand(target, {
					workspaceRoot: root,
					registry: slowRegistry,
					timeoutMs: opts?.timeoutMs,
					rejectSymlinks: opts?.stale === true,
					signal: opts?.signal,
				}),
		});

		const startedAt = Date.now();
		const result = await readTool.execute("t1", { path: htmlPath }, undefined, undefined, { cwd: root } as never);
		const elapsedMs = Date.now() - startedAt;
		const text = textOf(result);

		expect(elapsedMs).toBeLessThan(180);
		expect(text).toContain("Previous cached mirror body");
		expect(text).toContain("on-demand re-parse timed out after 40ms; showing previous mirror");
		expect(text).not.toContain("LATE OVERWRITE CONTENT");

		await new Promise((resolveDelay) => setTimeout(resolveDelay, 250));
		expect(readFileSync(mirrorPath, "utf8")).toBe("Previous cached mirror body\n");
	});

	it("falls back cleanly to the existing mirror on parse error, size cap, cloud placeholder, or cloud root", async () => {
		const root = makeTempDir("autorag-stale-jit-fallback-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const htmlPath = join(docs, "doc.html");
		writeFileSync(htmlPath, "<html><body><p>New content that is longer than 8 bytes</p></body></html>", "utf8");
		stageMirrorFile(root, "/docs/doc.html", "Previous safe mirror\n", 120);

		const parseFailedTool = registerReadTool({
			workspaceRoot: root,
			searchPaths: [docs],
			jitParse: async () => ({ ok: false, reason: "parse-failed", message: "corrupt stream" }),
		});
		const parseFailedText = textOf(
			await parseFailedTool.execute("e1", { path: htmlPath }, undefined, undefined, { cwd: root } as never),
		);
		expect(parseFailedText).toContain("Previous safe mirror");
		expect(parseFailedText).toContain("on-demand re-parse skipped: parse-failed");

		const oversizedTool = registerReadTool({
			workspaceRoot: root,
			searchPaths: [docs],
			maxSourceBytes: 8,
		});
		const oversizedText = textOf(
			await oversizedTool.execute("e2", { path: htmlPath }, undefined, undefined, { cwd: root } as never),
		);
		expect(oversizedText).toContain("Previous safe mirror");
		expect(oversizedText).toContain("on-demand re-parse skipped: too-large");

		const placeholderTool = registerReadTool({
			workspaceRoot: root,
			searchPaths: [docs],
			isCloudPlaceholder: async () => true,
		});
		const placeholderText = textOf(
			await placeholderTool.execute("e3", { path: htmlPath }, undefined, undefined, { cwd: root } as never),
		);
		expect(placeholderText).toContain("Previous safe mirror");
		expect(placeholderText).toContain("on-demand re-parse skipped: cloud-placeholder");

		let cloudRootJitCalls = 0;
		const cloudRootTool = registerReadTool({
			workspaceRoot: root,
			searchPaths: [docs],
			cloudRoots: async () => [{ path: docs, provider: "icloud", kind: "file-provider" }],
			jitParse: async (target) => {
				cloudRootJitCalls += 1;
				return parseDocumentOnDemand(target, { workspaceRoot: root });
			},
		});
		const cloudRootText = textOf(
			await cloudRootTool.execute("e4", { path: htmlPath }, undefined, undefined, { cwd: root } as never),
		);
		expect(cloudRootJitCalls).toBe(0);
		expect(cloudRootText).toContain("Previous safe mirror");
		expect(cloudRootText).toContain("warning: source modified after last refresh");
	});

	it("refuses to follow a symlink swap on a stale mirrored file and never leaks external secrets", async () => {
		const root = makeTempDir("autorag-stale-jit-symlink-");
		const docs = join(root, "docs");
		const external = makeTempDir("autorag-stale-jit-secret-");
		mkdirSync(docs, { recursive: true });
		const secretFile = join(external, "secret.html");
		writeFileSync(secretFile, "<html><body><p>TOP_SECRET_OUTSIDE_ROOT</p></body></html>", "utf8");

		const indexedPath = join(docs, "report.html");
		writeFileSync(indexedPath, "<html><body><p>Original report</p></body></html>", "utf8");
		const mirrorPath = stageMirrorFile(root, "/docs/report.html", "Original report\n", 120);

		unlinkSync(indexedPath);
		symlinkSync(secretFile, indexedPath);

		const directOutcome = await parseDocumentOnDemand(
			{ sourcePath: indexedPath, virtualPath: "/docs/report.html", mirrorPath },
			{ workspaceRoot: root, rejectSymlinks: true },
		);
		expect(directOutcome.ok).toBe(false);
		if (!directOutcome.ok) {
			expect(directOutcome.reason).toBe("unsupported");
		}

		let jitCalls = 0;
		const readTool = registerReadTool({
			workspaceRoot: root,
			searchPaths: [docs],
			jitParse: async (target, opts) => {
				jitCalls += 1;
				return parseDocumentOnDemand(target, {
					workspaceRoot: root,
					timeoutMs: opts?.timeoutMs,
					rejectSymlinks: opts?.stale === true,
				});
			},
		});

		const result = await readTool.execute("sym1", { path: indexedPath }, undefined, undefined, {
			cwd: root,
		} as never);
		const text = textOf(result);
		expect(jitCalls).toBe(0);
		expect(text).toContain("Original report");
		expect(text).not.toContain("TOP_SECRET_OUTSIDE_ROOT");
		expect(readFileSync(mirrorPath, "utf8")).toBe("Original report\n");
	});

	it("respects excludePaths and never runs stale JIT parsing on excluded files", async () => {
		const root = makeTempDir("autorag-stale-jit-exclude-");
		const docs = join(root, "docs");
		const secretDir = join(docs, "private");
		mkdirSync(secretDir, { recursive: true });
		const htmlPath = join(secretDir, "salary.html");
		writeFileSync(htmlPath, "<html><body><p>Updated salary 999</p></body></html>", "utf8");
		stageMirrorFile(root, "/docs/private/salary.html", "Old salary 111\n", 120);

		let jitCalls = 0;
		const readTool = registerReadTool({
			workspaceRoot: root,
			searchPaths: [docs],
			excludePaths: [secretDir],
			jitParse: async (target) => {
				jitCalls += 1;
				return parseDocumentOnDemand(target, { workspaceRoot: root });
			},
		});

		const result = await readTool.execute("ex1", { path: htmlPath }, undefined, undefined, { cwd: root } as never);
		const text = textOf(result);
		expect(jitCalls).toBe(0);
		expect(text).toContain("Access denied");
		expect(text).not.toContain("Updated salary 999");
		expect(text).not.toContain("Old salary 111");
	});

	it("reads stale plain-text files directly from disk without invoking JIT parsing", async () => {
		const root = makeTempDir("autorag-stale-jit-txt-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const txtPath = join(docs, "notes.txt");
		writeFileSync(txtPath, "Fresh disk text\n", "utf8");
		stageMirrorFile(root, "/docs/notes.txt", "Old mirror text\n", 120);

		let jitCalls = 0;
		const readTool = registerReadTool({
			workspaceRoot: root,
			searchPaths: [docs],
			jitParse: async (target) => {
				jitCalls += 1;
				return parseDocumentOnDemand(target, { workspaceRoot: root });
			},
		});

		const result = await readTool.execute("txt1", { path: txtPath }, undefined, undefined, { cwd: root } as never);
		const text = textOf(result);
		expect(jitCalls).toBe(0);
		expect(text).toContain("Fresh disk text");
		expect(text).not.toContain("Old mirror text");
	});
});
