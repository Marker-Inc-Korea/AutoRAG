import { mkdirSync, mkdtempSync, readdirSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Client, InMemoryTransport } from "@modelcontextprotocol/client";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { AutoRAGLite } from "../../src/core.ts";
import { planSourceRoots, sourceIdentifier } from "../../src/filesystem/source-paths.ts";
import { CODE_TOOL_EXAMPLES } from "../../src/mcp/code-tool.ts";
import { type AutoRAGMcpServerOptions, createAutoRAGMcpServer } from "../../src/mcp/server.ts";
import { TOOL_CONTRACTS, TOOL_ERROR_SCHEMA } from "../../src/mcp/tool-contracts.ts";
import { minSyncDocumentPath, minSyncWorkspaceRoot } from "../../src/minsync/paths.ts";

const cleanup: (() => Promise<void> | void)[] = [];

afterEach(async () => {
	while (cleanup.length > 0) await cleanup.pop()?.();
});

function createFixture() {
	const root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-mcp-code-")));
	cleanup.push(() => rmSync(root, { recursive: true, force: true }));
	const docs = join(root, "docs");
	const workspace = join(root, "workspace");
	mkdirSync(join(docs, "notes"), { recursive: true });
	mkdirSync(join(workspace, ".autorag"), { recursive: true });
	writeFileSync(
		join(workspace, ".autorag", "refresh-complete.json"),
		JSON.stringify({ version: 1, completed: true, parsed: true }),
	);
	const searchPaths = [docs];
	const stage = (relPath: string, markdown: string): string => {
		const sourceFile = join(docs, relPath);
		mkdirSync(join(sourceFile, ".."), { recursive: true });
		writeFileSync(sourceFile, markdown, "utf8");
		const virtualPath = sourceIdentifier(planSourceRoots(searchPaths)[0]!, sourceFile);
		const mirrorPath = minSyncDocumentPath(minSyncWorkspaceRoot(workspace), virtualPath);
		mkdirSync(join(mirrorPath, ".."), { recursive: true });
		writeFileSync(mirrorPath, markdown, "utf8");
		return sourceFile;
	};
	const lines = Array.from({ length: 30 }, (_, i) => (i === 0 ? "# Alpha" : `line ${i + 1} alpha-${i + 1}`));
	const alpha = stage("notes/alpha.md", `${lines.join("\n")}\n`);
	const betaLines = Array.from({ length: 250 }, (_, i) =>
		i === 149 || i === 229 ? `row ${i + 1} needle` : `row ${i + 1}`,
	);
	const beta = stage("notes/beta.md", `${betaLines.join("\n")}\n`);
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
		getRetrievalEngine: () => ({ getMethodRegistry: () => ({ list: () => [] }) }),
		listDatasources: () => [],
		searchSelected: vi.fn(
			async (): Promise<object> => ({
				results: [{ id: "c1", source: alpha, score: 1, metadata: { method: "bm25" }, content: "# Alpha\nline 2" }],
				diagnostics: [],
				unsearched: [],
			}),
		),
		searchLightfind: vi.fn(
			async (): Promise<object> => ({
				ok: true,
				backend: "walk",
				results: [
					{ path: alpha, type: "file" },
					{ path: join(docs, "notes"), type: "folder" },
				],
			}),
		),
	} as unknown as AutoRAGLite;
	return { root, docs, alpha, beta, lite };
}

async function connect(lite: AutoRAGLite, options: AutoRAGMcpServerOptions = { readOnly: true, code: true }) {
	const server = createAutoRAGMcpServer(lite, options);
	const client = new Client({ name: "code-tool-test", version: "1.0.0" });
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

async function runScript(client: Client, code: string): Promise<{ isError: boolean; value: unknown; text: string }> {
	const result = await client.callTool({ name: "autorag.code", arguments: { code } });
	const text = result.content.map((part) => (part.type === "text" ? part.text : "")).join("");
	const marker = text.indexOf("Output:\n");
	let value: unknown;
	if (marker >= 0) {
		const body = text.slice(marker + "Output:\n".length).trim();
		try {
			value = JSON.parse(body);
		} catch {
			value = body;
		}
	}
	return { isError: result.isError === true, value, text };
}

type Schema = Record<string, unknown>;
function conforms(value: unknown, schema: Schema): boolean {
	if ("const" in schema) return value === schema.const;
	if (Array.isArray(schema.enum)) return schema.enum.includes(value);
	if (Array.isArray(schema.anyOf)) return (schema.anyOf as Schema[]).some((option) => conforms(value, option));
	switch (schema.type) {
		case "string":
			return typeof value === "string";
		case "number":
			return typeof value === "number";
		case "boolean":
			return typeof value === "boolean";
		case "array":
			return Array.isArray(value) && value.every((item) => conforms(item, (schema.items ?? {}) as Schema));
		case "object": {
			if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
			const record = value as Record<string, unknown>;
			const properties = (schema.properties ?? {}) as Record<string, Schema>;
			const required = (schema.required ?? []) as string[];
			return (
				required.every((key) => key in record) &&
				Object.entries(properties).every(([key, sub]) => !(key in record) || conforms(record[key], sub))
			);
		}
		default:
			return true;
	}
}

describe("autorag.code tool contract", () => {
	it("is enabled by default, can be disabled with code: false, and respects the tool allowlist", async () => {
		const { lite } = createFixture();
		const names = async (options: AutoRAGMcpServerOptions) =>
			(await (await connect(lite, options)).listTools()).tools.map((tool) => tool.name);
		expect(await names({ readOnly: true })).toContain("autorag.code");
		expect(await names({ readOnly: true, code: false })).not.toContain("autorag.code");
		expect(await names({ readOnly: true, code: true })).toContain("autorag.code");
		expect(await names({ readOnly: true, tools: ["autorag.search", "autorag.read"] })).not.toContain("autorag.code");
		const filtered = await connect(lite, {
			readOnly: true,
			tools: ["autorag.code", "autorag.read"],
		});
		const description = (await filtered.listTools()).tools.find((tool) => tool.name === "autorag.code")?.description;
		expect(description).toContain("tools.autorag_read(");
		expect(description).not.toContain("tools.autorag_search(");
		expect(description).not.toContain(CODE_TOOL_EXAMPLES[0]!.code);
		expect(description).toContain(CODE_TOOL_EXAMPLES[2]!.code);
	});

	it("passes search sources unchanged to read and grep, and continues reads with nextOffset", async () => {
		const { alpha, lite } = createFixture();
		const client = await connect(lite);
		const { isError, value } = await runScript(
			client,
			[
				"const s = await tools.autorag_search({ query: 'alpha' });",
				"const source = s.candidateFiles[0].source;",
				"const first = await tools.autorag_read({ path: source, limit: 10 });",
				"const second = await tools.autorag_read({ path: source, offset: first.nextOffset, limit: 100 });",
				"const g = await tools.autorag_grep({ pattern: 'alpha-1', path: source, limit: 2 });",
				"const none = await tools.autorag_grep({ pattern: 'zzz-no-match' });",
				"return { s, first, second, g, none };",
			].join("\n"),
		);
		expect(isError).toBe(false);
		const out = value as Record<string, Record<string, unknown>>;
		expect(out.s?.candidateFiles).toMatchObject([{ source: alpha }]);
		expect(out.first).toMatchObject({ ok: true, lineStart: 1, lineEnd: 10, hasMore: true, nextOffset: 11 });
		expect(String(out.first?.content).split("\n")[0]).toBe("L1| # Alpha");
		expect(out.second).toMatchObject({ ok: true, lineStart: 11, hasMore: false });
		expect(String(out.second?.content).split("\n")[0]).toBe("L11| line 11 alpha-11");
		expect(out.g).toMatchObject({ ok: true, truncated: true });
		expect(String(out.g?.output)).toMatch(/^\s*L\d+: .*alpha-1/m);
		expect(out.none).toMatchObject({ ok: true, matchCount: 0, matchedSources: [] });
		for (const [name, key] of [
			["autorag.search", "s"],
			["autorag.read", "first"],
			["autorag.read", "second"],
			["autorag.grep", "g"],
			["autorag.grep", "none"],
		] as const) {
			expect(conforms(out[key], TOOL_CONTRACTS[name]!.success), `${name} ${key}`).toBe(true);
		}
	});

	it("returns search.files matches as an object with a results array", async () => {
		const { alpha, lite } = createFixture();
		const client = await connect(lite);
		const { value } = await runScript(
			client,
			"const r = await tools.autorag_search_files({ query: 'alpha' }); return { isArray: Array.isArray(r), r, paths: r.results.map((x) => x.path) };",
		);
		const out = value as { isArray: boolean; r: unknown; paths: string[] };
		expect(out.isArray).toBe(false);
		expect(out.paths).toContain(alpha);
		expect(conforms(out.r, TOOL_CONTRACTS["autorag.search.files"]!.success)).toBe(true);
	});

	it("resolves failed calls to ok:false without throwing and suggests a root-relative path", async () => {
		const { lite } = createFixture();
		const client = await connect(lite);
		const { value } = await runScript(
			client,
			[
				"let threw = false; let r;",
				"try { r = await tools.autorag_read({ path: 'docs/notes/alpha.md' }); } catch (e) { threw = true; }",
				"const retry = r.suggestedPath === undefined ? undefined : await tools.autorag_read({ path: r.suggestedPath, limit: 1 });",
				"const missing = await tools.autorag_grep({ pattern: 'x', path: 'missing/nowhere.md' });",
				"return { threw, r, retry, missing };",
			].join("\n"),
		);
		const out = value as {
			threw: boolean;
			r: Record<string, unknown>;
			retry: Record<string, unknown>;
			missing: Record<string, unknown>;
		};
		expect(out.threw).toBe(false);
		expect(out.r).toMatchObject({ ok: false, errorCode: "file-not-found", suggestedPath: "notes/alpha.md" });
		expect(typeof out.r.hint).toBe("string");
		expect(out.retry).toMatchObject({ ok: true, lineStart: 1 });
		expect(out.missing).toMatchObject({ ok: false });
		expect(out.missing.suggestedPath).toBeUndefined();
		expect(conforms(out.r, TOOL_ERROR_SCHEMA)).toBe(true);
		expect(conforms(out.missing, TOOL_ERROR_SCHEMA)).toBe(true);
	});

	it("describes callable tools by script name and by MCP name, and nothing else", async () => {
		const { lite } = createFixture();
		const client = await connect(lite);
		const { value } = await runScript(
			client,
			"return [await describeTool('autorag_read'), await describeTool('autorag.read'), await describeTool('autorag.refresh')].map((d) => typeof d);",
		);
		expect(value).toEqual(["string", "string", "undefined"]);
	});

	it("throws on invalid arguments", async () => {
		const { lite } = createFixture();
		const client = await connect(lite);
		const { value } = await runScript(
			client,
			"try { await tools.autorag_read({ path: 'x', limit: 5000 }); return 'no-throw'; } catch (e) { return String(e); }",
		);
		expect(String(value)).toMatch(/Invalid arguments for autorag\.read/);
	});

	it("gives the same file-not-found hint to direct read calls", async () => {
		const { lite } = createFixture();
		const client = await connect(lite);
		const result = await client.callTool({ name: "autorag.read", arguments: { path: "docs/notes/alpha.md" } });
		expect(result.isError).toBe(true);
		expect(result.structuredContent).toMatchObject({
			ok: false,
			errorCode: "file-not-found",
			suggestedPath: "notes/alpha.md",
		});
	});

	it("gives search.files backend failures the common errorCode and keeps reason", async () => {
		const { lite } = createFixture();
		vi.mocked(lite.searchLightfind).mockResolvedValueOnce({
			ok: false,
			reason: "search-failed",
			message: "LightFind database corrupt",
		} as never);
		const client = await connect(lite);
		const { value } = await runScript(client, "return await tools.autorag_search_files({ query: 'alpha' });");
		expect(value).toMatchObject({ ok: false, errorCode: "search-failed", reason: "search-failed" });
		expect(conforms(value, TOOL_ERROR_SCHEMA)).toBe(true);
	});

	it("does not suggest a retry path that resolves outside the search roots", async () => {
		const { root, docs, lite } = createFixture();
		mkdirSync(join(root, "outside"));
		writeFileSync(join(root, "outside", "secret.md"), "secret\n");
		symlinkSync(
			join(root, "outside"),
			join(docs, "notes", "escape"),
			process.platform === "win32" ? "junction" : "dir",
		);
		const client = await connect(lite);
		const result = await client.callTool({
			name: "autorag.read",
			arguments: { path: "docs/notes/escape/secret.md" },
		});
		expect(result.isError).toBe(true);
		expect(result.structuredContent).toMatchObject({ ok: false });
		expect((result.structuredContent as Record<string, unknown>).suggestedPath).toBeUndefined();
		const direct = await client.callTool({ name: "autorag.read", arguments: { path: "notes/escape/secret.md" } });
		expect(direct.isError).toBe(true);
	});

	it("rejects in the script when a tool crashes", async () => {
		const { lite } = createFixture();
		const client = await connect(lite);
		(lite as unknown as { listDatasources: () => never }).listDatasources = () => {
			throw new Error("catalog exploded");
		};
		const { value } = await runScript(
			client,
			"try { await tools.autorag_datasources_list({}); return 'resolved'; } catch (e) { return 'rejected'; }",
		);
		expect(value).toBe("rejected");
	});

	it("stops a running script when the request is cancelled and frees its worker", async () => {
		const { lite } = createFixture();
		const client = await connect(lite);
		expect((await runScript(client, "return 0")).value).toBe(0);
		const loops = [0, 1].map(() => {
			const controller = new AbortController();
			const call = client.callTool(
				{ name: "autorag.code", arguments: { code: "while (true) {}" } },
				{ signal: controller.signal },
			);
			setTimeout(() => controller.abort(), 300);
			return call.then(
				() => "finished",
				() => "cancelled",
			);
		});
		expect(await Promise.all(loops)).toEqual(["cancelled", "cancelled"]);
		const started = performance.now();
		const { isError, value } = await runScript(client, "return 1 + 1");
		expect(isError).toBe(false);
		expect(value).toBe(2);
		expect(performance.now() - started).toBeLessThan(10_000);
	}, 30_000);

	it("keeps output under the server cap whatever @options asks, and writes no temp files", async () => {
		const { lite } = createFixture();
		const client = await connect(lite);
		const temp = mkdtempSync(join(tmpdir(), "autorag-code-temp-"));
		const saved = { TMPDIR: process.env.TMPDIR, TEMP: process.env.TEMP, TMP: process.env.TMP };
		cleanup.push(() => {
			for (const [key, value] of Object.entries(saved)) {
				if (value === undefined) delete process.env[key];
				else process.env[key] = value;
			}
			rmSync(temp, { recursive: true, force: true });
		});
		process.env.TMPDIR = temp;
		process.env.TEMP = temp;
		process.env.TMP = temp;
		const raised = await runScript(client, '// @options: {"max_output_tokens": 1000000}\nreturn "x".repeat(500000);');
		expect(raised.isError).toBe(false);
		expect(raised.text.length).toBeLessThan(40_000 + 1_000);
		const lowered = await runScript(client, '// @options: {"max_output_tokens": 100}\nreturn "x".repeat(5000);');
		expect(lowered.isError).toBe(false);
		expect(lowered.text.length).toBeLessThan(400 + 1_000);
		const result = await client.callTool({
			name: "autorag.code",
			arguments: {
				code: 'image("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGD4DwABBAEAwS2OUAAAAABJRU5ErkJggg=="); return "done";',
			},
		});
		expect(result.isError).not.toBe(true);
		expect(result.content.map((part) => part.type)).toEqual(["text"]);
		expect(readdirSync(temp)).toEqual([]);
	});

	it("rejects a misplaced @options line without starting the script", async () => {
		const { lite } = createFixture();
		const client = await connect(lite);
		const { isError } = await runScript(
			client,
			'const a = 1;\n// @options: {"max_output_tokens": 1000000}\nreturn a;',
		);
		expect(isError).toBe(true);
	});

	describe("description examples run against the real codemode runtime", () => {
		const example = (index: number, values: Record<string, string>) => {
			let code = CODE_TOOL_EXAMPLES[index]!.code;
			for (const [placeholder, value] of Object.entries(values)) code = code.replaceAll(placeholder, value);
			return code;
		};

		it("keeps only files from search.files results and reads them by the returned path", async () => {
			const { alpha, lite } = createFixture();
			const client = await connect(lite);
			const { isError, value } = await runScript(client, example(0, { NAME: "alpha" }));
			expect(isError).toBe(false);
			expect(value).toMatchObject({ matches: 2, truncated: false, files: [{ source: alpha, lineStart: 1 }] });
			expect((value as { files: unknown[] }).files).toHaveLength(1);
		});

		it("reports a search.files failure as unresolved", async () => {
			const { lite } = createFixture();
			vi.mocked(lite.searchLightfind).mockResolvedValueOnce({
				ok: false,
				reason: "search-failed",
				message: "x",
			} as never);
			const client = await connect(lite);
			const { value } = await runScript(client, example(0, { NAME: "alpha" }));
			expect(value).toEqual({ unresolved: [{ step: "search_files", errorCode: "search-failed" }] });
		});

		it("merges searches, keeps evidence line numbers, and preserves a failed search", async () => {
			const { alpha, lite } = createFixture();
			vi.mocked(lite.searchSelected).mockRejectedValueOnce(new Error("index locked"));
			const client = await connect(lite);
			const { value } = await runScript(
				client,
				example(1, { "PHRASE ONE": "a", "PHRASE TWO": "b", TERM: "alpha-1[0-9]" }),
			);
			const out = value as {
				evidence: { source: string; lines: string[] }[];
				unresolved: Record<string, unknown>[];
			};
			expect(out.unresolved).toEqual([{ query: "a", errorCode: "search-failed" }]);
			expect(out.evidence).toEqual([
				{
					source: alpha,
					lines: [10, 11, 12, 13, 14].map((n) => `L${n}| line ${n} alpha-${n}`),
					hasMore: false,
				},
			]);
			expect(out).toMatchObject({ sourcesFound: 1, sourcesRead: 1 });
		});

		it("retries once with suggestedPath, pages with nextOffset, and keeps original line numbers", async () => {
			const { beta, lite } = createFixture();
			const client = await connect(lite);
			const { value } = await runScript(client, example(2, { PATH: "docs/notes/beta.md", TERM: "needle" }));
			expect(value).toEqual({
				requested: "docs/notes/beta.md",
				source: beta,
				hits: [
					{ line: 150, text: "row 150 needle" },
					{ line: 230, text: "row 230 needle" },
				],
				complete: true,
				readThrough: 251,
			});
		});

		it("reports an unrecoverable path as unresolved without looping", async () => {
			const { lite } = createFixture();
			const client = await connect(lite);
			const { value } = await runScript(client, example(2, { PATH: "nowhere/missing.md", TERM: "needle" }));
			expect(value).toMatchObject({ requested: "nowhere/missing.md" });
			expect((value as { unresolved?: unknown }).unresolved).toBeDefined();
		});
	});
});
