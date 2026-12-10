import { mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { Client, InMemoryTransport } from "@modelcontextprotocol/client";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { AutoRAGLite } from "../../src/core.ts";
import type { DatasourceGrepHit } from "../../src/datasource/types.ts";
import { planSourceRoots, sourceIdentifier } from "../../src/filesystem/source-paths.ts";
import { createAutoRAGMcpServer } from "../../src/mcp/server.ts";
import { minSyncDocumentPath, minSyncVisualDocumentPath, minSyncWorkspaceRoot } from "../../src/minsync/paths.ts";
import { writePagesSidecar } from "../../src/mirror/pages-sidecar.ts";
import { parsedOutputPath } from "../../src/mirror/paths.ts";

const cleanup: (() => Promise<void> | void)[] = [];

afterEach(async () => {
	while (cleanup.length > 0) await cleanup.pop()?.();
});

function createFixture(ready = true, twoRoots = false) {
	const root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-mcp-mirror-")));
	cleanup.push(() => rmSync(root, { recursive: true, force: true }));
	const docs = join(root, "docs");
	const workspace = join(root, "workspace");
	mkdirSync(join(docs, "financebench"), { recursive: true });
	mkdirSync(workspace, { recursive: true });
	if (ready) {
		mkdirSync(join(workspace, ".autorag"), { recursive: true });
		writeFileSync(
			join(workspace, ".autorag", "refresh-complete.json"),
			JSON.stringify({ version: 1, completed: true, parsed: true }),
		);
	}

	const extra = join(root, "extra");
	if (twoRoots) mkdirSync(extra);
	const searchPaths = twoRoots ? [docs, extra] : [docs];
	const retrieved = {
		results: [] as {
			id: string;
			source: string;
			score: number;
			metadata: Record<string, unknown>;
			content: string;
		}[],
		diagnostics: [] as object[],
		unsearched: [] as object[],
	};
	const searchCalls: { query: string; selection: unknown; options: unknown }[] = [];
	const searchSelected = vi.fn(async (query: string, selection: unknown, options: unknown) => {
		searchCalls.push({ query, selection, options });
		return retrieved;
	});

	const slackReads: string[] = [];
	const slackMessages = new Map<string, DatasourceGrepHit>();

	const lite = {
		config: {
			searchPaths,
			excludePaths: [] as string[],
			workspacePath: workspace,
			memoryPath: join(workspace, "memory.json"),
			dupey: { enabled: false },
			filee: { enabled: false },
		},
		getRefreshStatus: async () => ({
			state: "success",
			inFlight: false,
			stale: false,
			diagnostics: [],
			components: {},
		}),
		getRetrievalEngine: () => ({
			getMethodRegistry: () => ({
				list: () => [],
			}),
		}),
		listDatasources: () => [],
		searchSelected,
		searchLightfind: async () => ({ ok: true, backend: "walk", results: [] }),
		readSlackMessage: async (path: string) => {
			slackReads.push(path);
			return path.startsWith("/slack/") ? (slackMessages.get(path) ?? null) : undefined;
		},
	} as unknown as AutoRAGLite;

	const stageMirror = (
		relPath: string,
		markdown: string,
		opts?: {
			readonly pages?: {
				readonly mode: "layout" | "section";
				readonly pageCount?: number;
				readonly spans: { page: number; lineStart: number; lineEnd: number }[];
			};
			readonly visualMarkdown?: string;
			readonly writeDummySource?: boolean;
		},
	) => {
		const sourceFile = join(docs, relPath);
		if (opts?.writeDummySource !== false) {
			mkdirSync(join(sourceFile, ".."), { recursive: true });
			writeFileSync(sourceFile, "%PDF-1.4 dummy binary", "utf8");
		}
		const roots = planSourceRoots(searchPaths);
		const owner = roots[0]!;
		const virtualPath = sourceIdentifier(owner, sourceFile);
		const wsRoot = minSyncWorkspaceRoot(workspace);
		const mirrorPath = minSyncDocumentPath(wsRoot, virtualPath);
		mkdirSync(join(mirrorPath, ".."), { recursive: true });
		writeFileSync(mirrorPath, markdown, "utf8");
		if (opts?.pages !== undefined) {
			const pagesPath = parsedOutputPath(workspace, virtualPath);
			mkdirSync(join(pagesPath, ".."), { recursive: true });
			writePagesSidecar(pagesPath, markdown, opts.pages);
		}
		if (opts?.visualMarkdown !== undefined) {
			const visualPath = minSyncVisualDocumentPath(wsRoot, virtualPath);
			mkdirSync(join(visualPath, ".."), { recursive: true });
			writeFileSync(visualPath, opts.visualMarkdown, "utf8");
		}
		return { sourceFile, virtualPath, mirrorPath };
	};

	return {
		root,
		docs,
		workspace,
		lite,
		retrieved,
		searchCalls,
		searchSelected,
		stageMirror,
		slackReads,
		slackMessages,
	};
}

async function connect(lite: AutoRAGLite, options: Parameters<typeof createAutoRAGMcpServer>[1] = {}) {
	const server = createAutoRAGMcpServer(lite, options);
	const client = new Client({ name: "mirror-test-client", version: "1.0.0" });
	cleanup.push(async () => {
		try {
			await client.close();
		} finally {
			await server.close();
		}
	});
	const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
	await server.connect(serverTransport);
	await client.connect(clientTransport);
	return client;
}

type ToolResponse = Awaited<ReturnType<Client["callTool"]>>;
function payload(result: ToolResponse): Record<string, unknown> {
	const text = result.content.find((item) => item.type === "text");
	if (text?.type !== "text") throw new Error("Missing MCP text content");
	const parsed = JSON.parse(text.text) as Record<string, unknown>;
	expect(parsed).toEqual(result.structuredContent);
	return parsed;
}

describe("MCP server instructions", () => {
	it("publishes concise workflow instructions referencing search, grep, read, and fallback", async () => {
		const f = createFixture();
		const client = await connect(f.lite, { readOnly: true });
		const instructions = client.getInstructions();
		expect(typeof instructions).toBe("string");
		expect(instructions).toContain("autorag.search");
		expect(instructions).toContain("candidateFiles");
		expect(instructions).toContain("autorag.grep");
		expect(instructions).toContain("autorag.read");
	});

	it("omits workflow guidance for disabled tools when tools allowlist is narrow", async () => {
		const f = createFixture();
		const client = await connect(f.lite, { tools: ["autorag.status"] });
		const instructions = client.getInstructions() ?? "";
		expect(instructions).not.toContain("autorag.grep");
		expect(instructions).not.toContain("autorag.read");
	});
});

describe("MCP autorag.grep over parsed mirrors", () => {
	it("greps parsed PDF mirrors by omitted path, relative path, and glob with line/page locations", async () => {
		const f = createFixture();
		const md = [
			"# 3M 2022 Form 10-K",
			"Overview text",
			"## Dividends",
			"3M has paid dividends since 1916.",
			"Consecutive annual increases reached 64 years in 2022.",
			"## Cash Flows",
			"Cash dividends paid to shareholders: $3,369 million.",
		].join("\n");
		const { sourceFile } = f.stageMirror("financebench/3M_2022_10K.pdf", md, {
			pages: {
				mode: "layout",
				pageCount: 2,
				spans: [
					{ page: 1, lineStart: 1, lineEnd: 5 },
					{ page: 2, lineStart: 6, lineEnd: 7 },
				],
			},
		});
		f.stageMirror("financebench/BOEING_2022_10K.pdf", "# Boeing\nEffective tax rate was 0.6% in 2022.\n");

		const client = await connect(f.lite, { readOnly: true });

		// Whole corpus grep (path omitted)
		const allRes = await client.callTool({
			name: "autorag.grep",
			arguments: { pattern: "dividends", ignoreCase: true, context: 1 },
		});
		expect(allRes.isError).not.toBe(true);
		const allData = payload(allRes);
		expect(allData.ok).toBe(true);
		expect(allData.matchCount).toBe(3);
		expect(allData.matchedSources).toEqual([sourceFile]);
		expect(String(allData.output)).toContain("3M_2022_10K.pdf");
		expect(String(allData.output)).toContain("L4");
		expect(String(allData.output)).toContain("pages 1-2");
		expect(String(allData.output)).toContain('section "Dividends"');
		expect(String(allData.output)).toContain("autorag.read");

		// Relative path narrowed to a single file
		const relRes = await client.callTool({
			name: "autorag.grep",
			arguments: { pattern: "Effective tax rate", path: "financebench/BOEING_2022_10K.pdf", literal: true },
		});
		expect(relRes.isError).not.toBe(true);
		const relData = payload(relRes);
		expect(relData.matchCount).toBe(1);
		expect(String(relData.output)).toContain("0.6%");

		// Glob filter
		const globRes = await client.callTool({
			name: "autorag.grep",
			arguments: { pattern: "2022", glob: "*BOEING*.pdf" },
		});
		expect(globRes.isError).not.toBe(true);
		expect(payload(globRes).matchedSources).toEqual([join(f.docs, "financebench/BOEING_2022_10K.pdf")]);
	});

	it("rejects out-of-scope paths, traversal, and unready indexes", async () => {
		const f = createFixture(false);
		const clientNotReady = await connect(f.lite, { readOnly: true });
		const notReady = await clientNotReady.callTool({ name: "autorag.grep", arguments: { pattern: "foo" } });
		expect(notReady.isError).toBe(true);
		expect(payload(notReady)).toMatchObject({ errorCode: "index-not-ready", action: "autorag.refresh" });

		const f2 = createFixture(true);
		const outside = realpathSync(mkdtempSync(join(tmpdir(), "autorag-mcp-outside-")));
		cleanup.push(() => rmSync(outside, { recursive: true, force: true }));
		writeFileSync(join(outside, "secret.txt"), "top secret");

		const client = await connect(f2.lite, { readOnly: true });
		const outAbs = await client.callTool({ name: "autorag.grep", arguments: { pattern: "secret", path: outside } });
		expect(outAbs.isError).toBe(true);
		expect(payload(outAbs)).toMatchObject({ errorCode: "path-out-of-scope" });

		const traversal = await client.callTool({
			name: "autorag.grep",
			arguments: { pattern: "secret", path: "../workspace" },
		});
		expect(traversal.isError).toBe(true);
		expect(payload(traversal)).toMatchObject({ errorCode: "path-out-of-scope" });
	});

	it("returns clear mirror-not-found guidance for an unindexed binary file", async () => {
		const f = createFixture(true);
		const img = join(f.docs, "chart.png");
		writeFileSync(img, Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x00, 0x01]));
		const client = await connect(f.lite, { readOnly: true });
		const res = await client.callTool({ name: "autorag.grep", arguments: { pattern: "foo", path: img } });
		expect(res.isError).toBe(true);
		expect(payload(res)).toMatchObject({ errorCode: "mirror-not-found" });
	});
});

describe("MCP autorag.read over parsed mirrors", () => {
	it("reads offset/limit line slices from parsed PDF mirrors with page, section, and visual mirror support", async () => {
		const f = createFixture();
		const lines = [
			"# Quarterly Earnings",
			"Intro paragraph",
			"## SG&A Expenses",
			"SG&A decreased 90 bps due to lower marketing expenses.",
			"Incentive compensation leverage also contributed.",
			"Offset by store payroll deleverage.",
			"## Outlook",
			"Guidance unchanged.",
		];
		const { sourceFile } = f.stageMirror("financebench/ULTA_2023Q4.pdf", lines.join("\n"), {
			pages: {
				mode: "layout",
				pageCount: 2,
				spans: [
					{ page: 1, lineStart: 1, lineEnd: 6 },
					{ page: 2, lineStart: 7, lineEnd: 8 },
				],
			},
			visualMarkdown: "Chart OCR: FY22 SG&A 23.1% -> FY23 22.2%\n",
		});

		const client = await connect(f.lite, { readOnly: true });

		// Relative path + offset/limit
		const sliceRes = await client.callTool({
			name: "autorag.read",
			arguments: { path: "financebench/ULTA_2023Q4.pdf", offset: 3, limit: 4 },
		});
		expect(sliceRes.isError).not.toBe(true);
		const slice = payload(sliceRes);
		expect(slice).toMatchObject({
			ok: true,
			source: sourceFile,
			mirrorKind: "text",
			lineStart: 3,
			lineEnd: 6,
			totalLines: 8,
			hasMore: true,
			nextOffset: 7,
			pageStart: 1,
			pageEnd: 1,
			section: "SG&A Expenses",
			hasVisualMirror: true,
		});
		expect(String(slice.content)).toContain("L4| SG&A decreased 90 bps");
		expect(String(slice.content)).not.toContain("Guidance unchanged");

		// Visual mirror read
		const visRes = await client.callTool({
			name: "autorag.read",
			arguments: { path: sourceFile, visual: true },
		});
		expect(visRes.isError).not.toBe(true);
		expect(payload(visRes)).toMatchObject({
			ok: true,
			mirrorKind: "visual",
			lineStart: 1,
		});
		expect(String(payload(visRes).content)).toContain("FY22 SG&A 23.1%");
	});

	it("falls back to plain UTF-8 text files inside searchPaths and rejects binary unindexed files or escapes", async () => {
		const f = createFixture();
		const note = join(f.docs, "notes.txt");
		writeFileSync(note, "line one\nline two\nline three\n", "utf8");
		const bin = join(f.docs, "scan.png");
		writeFileSync(bin, Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00]));
		const outside = realpathSync(mkdtempSync(join(tmpdir(), "autorag-mcp-read-outside-")));
		cleanup.push(() => rmSync(outside, { recursive: true, force: true }));
		const secret = join(outside, "secret.txt");
		writeFileSync(secret, "do not leak", "utf8");
		const escapeLink = join(f.docs, "escape.txt");
		symlinkSync(secret, escapeLink);

		const client = await connect(f.lite, { readOnly: true });

		const txtRes = await client.callTool({
			name: "autorag.read",
			arguments: { path: "notes.txt", offset: 2, limit: 2 },
		});
		expect(txtRes.isError).not.toBe(true);
		expect(payload(txtRes)).toMatchObject({ ok: true, mirrorKind: "plain", lineStart: 2, lineEnd: 3 });
		expect(String(payload(txtRes).content)).toContain("L2| line two");

		const binRes = await client.callTool({ name: "autorag.read", arguments: { path: "scan.png" } });
		expect(binRes.isError).toBe(true);
		expect(payload(binRes)).toMatchObject({ errorCode: "mirror-not-found" });

		const escRes = await client.callTool({ name: "autorag.read", arguments: { path: escapeLink } });
		expect(escRes.isError).toBe(true);
		expect(payload(escRes)).toMatchObject({ errorCode: "path-out-of-scope" });
	});

	it("enforces byte truncation on oversized lines with nextOffset", async () => {
		const f = createFixture();
		const hugeLines = Array.from({ length: 40 }, (_, i) => `row-${i + 1}: ${"x".repeat(2000)}`).join("\n");
		f.stageMirror("financebench/HUGE.pdf", hugeLines);

		const client = await connect(f.lite, { readOnly: true });
		const res = await client.callTool({
			name: "autorag.read",
			arguments: { path: "financebench/HUGE.pdf", offset: 1, limit: 40 },
		});
		expect(res.isError).not.toBe(true);
		const data = payload(res);
		expect(data.truncated).toBe(true);
		expect(data.hasMore).toBe(true);
		expect(Number(data.lineEnd)).toBeLessThan(40);
		expect(Number(data.nextOffset)).toBe(Number(data.lineEnd) + 1);
	});
});

describe.each([
	["one search root", false],
	["two search roots", true],
])("MCP autorag.read fragments with %s", (_name, twoRoots) => {
	const heading = encodeURIComponent("제4조 한도");
	const longHeading = "가".repeat(90);
	const md = [
		"# Intro",
		"x",
		"## 제4조 한도",
		"limit 250",
		"more",
		"### Next",
		"end",
		`# ${longHeading}`,
		"tail",
		"# Intro",
	].join("\n");
	const spans = [
		{ page: 1, lineStart: 1, lineEnd: 2 },
		{ page: 4, lineStart: 3, lineEnd: 6 },
	];

	async function setup() {
		const f = createFixture(true, twoRoots);
		const { sourceFile } = f.stageMirror("sla.pdf", md, {
			pages: { mode: "layout", spans },
			visualMarkdown: "ocr one\nocr two",
		});
		f.stageMirror("sheet.xlsx", md, { pages: { mode: "section", spans } });
		f.stageMirror("bare.pdf", md);
		writeFileSync(join(f.docs, "note.md"), md);
		const client = await connect(f.lite, { readOnly: true });
		const read = async (path: string, args: Record<string, unknown> = {}) =>
			payload(await client.callTool({ name: "autorag.read", arguments: { path, ...args } }));
		return { ...f, sourceFile, read };
	}

	it("opens the addressed page or section", async () => {
		const { read, sourceFile } = await setup();
		for (const [path, args, lineStart, lineEnd] of [
			[`${sourceFile}#page=4`, {}, 3, 6],
			["sla.pdf#page=4", {}, 3, 6],
			["sla.pdf#page=4", { limit: 1 }, 3, 3],
			["sla.pdf#page=4", { offset: 1 }, 1, 10],
			["sla.pdf#page=99", { offset: 5, limit: 2 }, 5, 6],
			[`sla.pdf#section=${heading}`, {}, 3, 5],
			["sla.pdf#section=Intro", {}, 1, 2],
			[`note.md#section=${heading}`, {}, 3, 5],
			[`note.md#section=${encodeURIComponent(longHeading.slice(0, 80))}`, {}, 8, 9],
			[`note.md#section=${encodeURIComponent(longHeading)}`, {}, 8, 9],
		] as const) {
			const data = await read(path, args);
			expect(data, path).toMatchObject({ ok: true, lineStart, lineEnd });
			expect(data, path).not.toHaveProperty("notice");
		}
	});

	it.each([
		["sla.pdf#page=99", {}],
		["sla.pdf#page=abc", {}],
		["sla.pdf#page=0", {}],
		["sla.pdf#section=none", {}],
		["sla.pdf#section=%E0%A4", {}],
		["sla.pdf#page=4", { visual: true }],
		["sheet.xlsx#page=4", {}],
		["bare.pdf#page=4", {}],
		["note.md#page=4", {}],
	])("opens %s %j from the start with a notice", async (path, args) => {
		const { read } = await setup();
		const data = await read(path, args);
		expect(data).toMatchObject({ ok: true, lineStart: 1, hasMore: false, notice: expect.any(String) });
		expect(data.content).not.toContain(data.notice);
	});

	it("prefers a real file whose name contains the fragment", async () => {
		const { read, docs } = await setup();
		writeFileSync(join(docs, "note.md#page=4"), "literal");
		const data = await read("note.md#page=4");
		expect(data).toMatchObject({ ok: true, content: "L1| literal" });
		expect(data).not.toHaveProperty("notice");
		expect(await read("note.md#page=4#section=none")).toMatchObject({
			content: "L1| literal",
			notice: expect.any(String),
		});
	});

	it.each(["", "#page=1"])("keeps scope and exclusions with suffix %j", async (suffix) => {
		const { read, root, docs, lite, stageMirror } = await setup();
		writeFileSync(join(root, "secret.md"), "secret");
		mkdirSync(join(docs, "hr"));
		const { sourceFile } = stageMirror("hr/salaries.pdf", md, { writeDummySource: false });
		(lite.config.excludePaths as string[]).push(join(docs, "hr"));
		for (const path of [join(root, "secret.md"), "../secret.md", "hr/salaries.pdf", sourceFile]) {
			expect(await read(`${path}${suffix}`), path).toMatchObject({ ok: false, errorCode: "path-out-of-scope" });
		}
		for (const path of ["gone.pdf", "note.md#foo", "note.md#channel=C1"]) {
			expect(await read(`${path}${suffix}`), path).toMatchObject({ ok: false, errorCode: "file-not-found" });
		}
	});
});

describe("MCP autorag.search candidateFiles, lean snippets, and scope resolution", () => {
	it("returns ranked deduplicated candidateFiles and compact truncated snippets by default, full content on opt-in", async () => {
		const f = createFixture();
		const longBodyA = `SG&A decreased 90 bps due to lower marketing expenses. ${"Detail ".repeat(120)}`;
		const longBodyB = `Second chunk from Ulta Beauty earnings call. ${"More ".repeat(120)}`;
		const shortBodyC = "Amcor FX note.";
		const ulta = join(f.docs, "financebench/ULTA_2023Q4.pdf");
		const amcor = join(f.docs, "financebench/AMCOR_2023_10K.pdf");
		f.retrieved.results.push(
			{
				id: "1",
				source: ulta,
				score: 0.95,
				metadata: { method: "minsync", pageStart: 4, section: "SG&A" },
				content: longBodyA,
			},
			{ id: "2", source: amcor, score: 0.72, metadata: { method: "minsync", page: 12 }, content: shortBodyC },
			{
				id: "3",
				source: ulta,
				score: 0.88,
				metadata: { method: "minsync", pageStart: 7, section: "Margins" },
				content: longBodyB,
			},
		);

		const client = await connect(f.lite, { readOnly: true });

		// Default lean search
		const leanRes = await client.callTool({ name: "autorag.search", arguments: { query: "Ulta SG&A drivers" } });
		expect(leanRes.isError).not.toBe(true);
		// Default topK is lean (8)
		expect(f.searchCalls[0]?.options).toMatchObject({ topK: 8 });
		const lean = payload(leanRes);
		const candidates = lean.candidateFiles as {
			source: string;
			score: number;
			hits: number;
			pages?: number[];
			sections?: string[];
			preview: string;
		}[];
		expect(candidates).toHaveLength(2);
		expect(candidates[0]).toMatchObject({
			source: ulta,
			score: 0.95,
			hits: 2,
			pages: [4, 7],
			sections: ["SG&A", "Margins"],
		});
		expect(candidates[0]!.preview.length).toBeLessThanOrEqual(200);
		expect(candidates[1]).toMatchObject({ source: amcor, score: 0.72, hits: 1, pages: [12] });

		const results = lean.results as { content: string; truncated?: boolean }[];
		expect(results[0]!.truncated).toBe(true);
		expect(results[0]!.content.length).toBeLessThan(longBodyA.length);
		expect(results[1]!.content).toBe(shortBodyC);
		expect(results[1]!.truncated).toBeUndefined();

		// Explicit includeFullContent: true returns full chunks
		const fullRes = await client.callTool({
			name: "autorag.search",
			arguments: { query: "Ulta SG&A drivers", topK: 3, includeFullContent: true },
		});
		expect(fullRes.isError).not.toBe(true);
		expect(f.searchCalls[1]?.options).toMatchObject({ topK: 3 });
		const fullResults = payload(fullRes).results as { content: string; truncated?: boolean }[];
		expect(fullResults[0]!.content).toBe(longBodyA);
		expect(fullResults[0]!.truncated).toBeUndefined();
	});

	it("resolves absolute, relative path, and unique bare filename scopes to virtual paths under searchPaths", async () => {
		const f = createFixture();
		const { sourceFile, virtualPath } = f.stageMirror("financebench/3M_2022_10K.pdf", "# 3M\nDividends.\n");
		const client = await connect(f.lite, { readOnly: true });

		// Relative subpath
		await client.callTool({
			name: "autorag.search",
			arguments: { query: "dividend", scope: "financebench/3M_2022_10K.pdf" },
		});
		expect(f.searchCalls[0]?.options).toMatchObject({ scope: virtualPath });

		// Bare filename uniquely matched in mirror/corpus
		await client.callTool({
			name: "autorag.search",
			arguments: { query: "dividend", scope: "3M_2022_10K.pdf" },
		});
		expect(f.searchCalls[1]?.options).toMatchObject({ scope: virtualPath });

		// Absolute physical path inside searchPaths
		await client.callTool({
			name: "autorag.search",
			arguments: { query: "dividend", scope: resolve(sourceFile) },
		});
		expect(f.searchCalls[2]?.options).toMatchObject({ scope: virtualPath });

		// Virtual datasource scope passes through untouched
		await client.callTool({
			name: "autorag.search",
			arguments: { query: "meeting", scope: "/kakao/default" },
		});
		expect(f.searchCalls[3]?.options).toMatchObject({ scope: "/kakao/default" });
	});
});

describe("MCP autorag.read over Slack message addresses", () => {
	const address = "/slack/work/chunks/C1-10-000001";
	const message: DatasourceGrepHit = {
		source: address,
		content: "deploy token xoxb-1234567890-abcdefghij\nsecond line",
		lineNumber: 1,
		lineEnd: 2,
		label: "workspaces/T1/channels/eng | Alice",
		metadata: { channelId: "C1", datasourceId: "slack", instanceId: "work" },
	};

	it("opens a message, masks secrets, and reports an unknown chunk as file-not-found", async () => {
		const f = createFixture();
		f.slackMessages.set(address, message);
		const client = await connect(f.lite, { readOnly: true });

		const found = await client.callTool({ name: "autorag.read", arguments: { path: address } });
		expect(found.isError).not.toBe(true);
		expect(payload(found)).toMatchObject({
			ok: true,
			source: address,
			label: message.label,
			metadata: message.metadata,
		});
		expect(String(payload(found).content)).not.toContain("xoxb-1234567890-abcdefghij");

		const missing = await client.callTool({ name: "autorag.read", arguments: { path: "/slack/work/chunks/nope" } });
		expect(missing.isError).toBe(true);
		expect(payload(missing)).toMatchObject({ ok: false, errorCode: "file-not-found" });

		const outside = await client.callTool({ name: "autorag.read", arguments: { path: "/kakao/work/chunks/k1" } });
		expect(payload(outside)).toMatchObject({ ok: false, errorCode: "path-out-of-scope" });
	});

	it("reads a local file whose first segment collides with a datasource id", async () => {
		const f = createFixture();
		f.slackMessages.set(address, message);
		mkdirSync(join(f.docs, "slack", "work", "chunks"), { recursive: true });
		writeFileSync(join(f.docs, "slack", "work", "chunks", "C1-10-000001"), "local file wins", "utf8");
		const client = await connect(f.lite, { readOnly: true });

		const data = payload(await client.callTool({ name: "autorag.read", arguments: { path: address.slice(1) } }));
		expect(data).toMatchObject({ ok: true, content: "L1| local file wins" });
		expect(f.slackReads).toEqual([]);
	});
});
