import { mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { Client, InMemoryTransport } from "@modelcontextprotocol/client";
import { afterEach, describe, expect, it, vi } from "vitest";
import * as parsedMirrorTools from "../../src/agent/parsed-mirror-tools.ts";
import type { AutoRAGLite } from "../../src/core.ts";
import { type AutoRAGMcpServerOptions, createAutoRAGMcpServer } from "../../src/mcp/server.ts";
import { minSyncWorkspaceRoot } from "../../src/minsync/paths.ts";
import { configureSecretRedaction } from "../../src/privacy/index.ts";

const roots: string[] = [];

afterEach(() => {
	vi.restoreAllMocks();
	while (roots.length > 0) {
		const root = roots.pop();
		if (root !== undefined) rmSync(root, { recursive: true, force: true });
	}
});

/** A workspace whose parsed refresh has (not) completed, per the readiness marker. */
function workspace(ready: boolean): string {
	const root = mkdtempSync(join(tmpdir(), "autorag-mcp-server-"));
	roots.push(root);
	if (ready) {
		mkdirSync(join(root, ".autorag"), { recursive: true });
		writeFileSync(
			join(root, ".autorag", "refresh-complete.json"),
			JSON.stringify({ version: 1, completed: true, parsed: true }),
		);
	}
	return root;
}

const datasource = {
	datasourceId: "kakao",
	name: "kakao",
	type: "chat",
	description: "카카오톡 대화",
	tags: ["kakao"],
	capabilities: ["keyword"],
	status: "active",
	sourceScopes: ["/kakao/default"],
} as const;

interface SearchCall {
	readonly query: string;
	readonly selection: unknown;
	readonly options: unknown;
}

interface LightFindRequest {
	readonly query: string;
	readonly regex?: boolean;
	readonly path?: string;
	readonly matchPath?: boolean;
	readonly matchCase?: boolean;
	readonly kind?: "files" | "folders";
	readonly offset?: number;
	readonly maxResults?: number;
}

interface LightFindEntry {
	readonly path: string;
	readonly type: "file" | "folder";
}

interface LightFindCall {
	readonly request: LightFindRequest;
}

interface FakeOptions {
	readonly workspacePath: string;
	readonly window?: boolean;
	readonly searchPaths?: readonly string[];
	readonly excludePaths?: readonly string[];
	readonly lightfind?: unknown;
	readonly lightfindProvider?: (request: LightFindRequest) => unknown | Promise<unknown>;
	/** Injected Dupey scanner seam; the server forwards `config.dupey` verbatim. */
	readonly dupey?: unknown;
	/** `config.filee`; `{ enabled: false }` removes the conversion tools. */
	readonly filee?: { readonly enabled?: boolean };
	readonly convertFiles?: (request: unknown, signal?: AbortSignal) => Promise<unknown>;
	readonly listFileConversions?: (from?: string, signal?: AbortSignal) => Promise<string>;
	readonly datasources?: readonly unknown[];
	/** Datasource ids with a registered retrieval method (dynamic tool exposure). */
	readonly retrievalDatasourceIds?: readonly string[];
	/** Diagnostics `getRefreshStatus` reports; `autorag.search` merges them into its own (default: none). */
	readonly statusDiagnostics?: readonly unknown[];
	/** Diagnostics `searchSelected` reports (default: none). */
	readonly retrievalDiagnostics?: readonly unknown[];
	/** Text of the one search hit (default: a refund-policy sentence). */
	readonly hitContent?: string;
	readonly searchResults?: readonly unknown[];
	readonly statusStale?: boolean;
	readonly statusGate?: Promise<void>;
	readonly statusError?: Error;
	readonly searchGate?: Promise<void>;
	readonly searchError?: Error;
}

function fakeLite(options: FakeOptions): {
	lite: AutoRAGLite;
	searchCalls: SearchCall[];
	lightfindCalls: LightFindCall[];
} {
	const searchCalls: SearchCall[] = [];
	const lightfindCalls: LightFindCall[] = [];
	// Unchecked cast: the fake implements only the methods the MCP surface calls.
	const lite = {
		config: {
			searchPaths: options.searchPaths ?? [],
			excludePaths: options.excludePaths ?? [],
			workspacePath: options.workspacePath,
			memoryPath: join(options.workspacePath, "memory.json"),
			dupey: options.dupey ?? {
				run: async () => JSON.stringify({ dir: "", files: [], families: [], errors: [] }),
			},
			...(options.filee !== undefined ? { filee: options.filee } : {}),
		},
		convertFiles:
			options.convertFiles ?? (async () => ({ result: { converted: 0, failed: 0, files: [] }, links: [] })),
		listFileConversions: options.listFileConversions ?? (async () => ""),
		getRefreshStatus: async () => {
			if (options.statusGate !== undefined) await options.statusGate;
			if (options.statusError !== undefined) throw options.statusError;
			return {
				state: "success",
				inFlight: false,
				stale: options.statusStale ?? false,
				diagnostics: options.statusDiagnostics ?? [],
				components: {},
			};
		},
		getRetrievalEngine: () => ({
			getMethodRegistry: () => ({
				list: () =>
					(options.retrievalDatasourceIds ?? ["kakao"]).map((datasourceId) => ({
						describe: () => ({
							name: `${datasourceId}-lexical`,
							type: "posix",
							description: "stub datasource retrieval method",
							status: "active",
							capabilities: [],
							datasourceId,
						}),
					})),
			}),
		}),
		listDatasources: () => options.datasources ?? [datasource],
		searchSelected: async (query: string, selection: unknown, retrievalOptions: unknown) => {
			searchCalls.push({ query, selection, options: retrievalOptions });
			if (options.searchGate !== undefined) await options.searchGate;
			if (options.searchError !== undefined) throw options.searchError;
			return {
				results: options.searchResults ?? [
					{
						id: "minsync:1",
						source: "docs/refund-policy.md",
						score: 0.9,
						metadata: { method: "minsync" },
						content: options.hitContent ?? "Refund exceptions require director approval before payout.",
					},
				],
				diagnostics: options.retrievalDiagnostics ?? [],
				unsearched: [],
				...(options.window === true
					? { window: { since: 1, examined: 7, matched: 0, untimed: 0, ceilingHit: false, fetchDepth: 50 } }
					: {}),
			};
		},
		searchLightfind: async (request: unknown) => {
			const typed = request as LightFindRequest;
			lightfindCalls.push({ request: typed });
			if (options.lightfindProvider !== undefined) return await options.lightfindProvider(typed);
			return options.lightfind ?? { ok: true, backend: "lightfind", results: [] };
		},
		refresh: async () => ({ ok: true }),
	} as unknown as AutoRAGLite;
	return { lite, searchCalls, lightfindCalls };
}

function pagingLightFind(universe: readonly LightFindEntry[]) {
	return (request: LightFindRequest) => {
		const offset = request.offset ?? 0;
		const max = request.maxResults ?? universe.length;
		return {
			ok: true,
			backend: "lightfind",
			total: universe.length,
			results: universe.slice(offset, offset + max),
		};
	};
}

async function connectedServer(
	lite: AutoRAGLite,
	serverOptions: AutoRAGMcpServerOptions = {},
	clientOptions: ConstructorParameters<typeof Client>[1] = undefined,
) {
	const server = createAutoRAGMcpServer(lite, serverOptions);
	const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
	await server.connect(serverTransport);
	const client = new Client({ name: "autorag-mcp-test", version: "1.0.0" }, clientOptions);
	await client.connect(clientTransport);
	return { client, server };
}

function field(value: unknown, key: string): unknown {
	if (typeof value !== "object" || value === null) return undefined;
	return Reflect.get(value, key);
}

/** Recursively search a structured result for a `key === expected` pair, body-shape agnostic. */
function hasFieldValue(value: unknown, key: string, expected: unknown, seen = new Set<unknown>()): boolean {
	if (typeof value !== "object" || value === null) return false;
	if (seen.has(value)) return false;
	seen.add(value);
	if (field(value, key) === expected) return true;
	return Object.values(value).some((item) => hasFieldValue(item, key, expected, seen));
}

/** Extract `{ path, type }` entries from a tool result's `results` array, ignoring other fields. */
function resultEntries(value: unknown): { path: string; type: string }[] {
	const results = field(value, "results");
	if (!Array.isArray(results)) return [];
	return results
		.filter((entry): entry is Record<string, unknown> => typeof entry === "object" && entry !== null)
		.map((entry) => ({ path: String(entry.path), type: String(entry.type) }));
}

describe("AutoRAG Lite MCP server", () => {
	it("exposes the Lite tools with stable names", async () => {
		const { lite } = fakeLite({ workspacePath: workspace(true) });
		const { client, server } = await connectedServer(lite);
		const { tools } = await client.listTools();
		const names = tools.map((tool) => tool.name);
		expect([...names].sort()).toEqual(
			[
				"autorag.status",
				"autorag.search",
				"autorag.grep",
				"autorag.read",
				"autorag.search.files",
				"autorag.code",
				"autorag.datasources.list",
				"autorag.datasources.get",
				"autorag.duplicates",
				"autorag.search_datasource_kakao",
				"autorag.refresh",
				"autorag.convert",
				"autorag.convert.formats",
				"autorag.report",
				"autorag.evidence",
			].sort(),
		);
		await client.close();
		await server.close();
	});

	it("publishes a description on every tool", async () => {
		const { lite } = fakeLite({ workspacePath: workspace(true) });
		const { client, server } = await connectedServer(lite);
		const { tools } = await client.listTools();
		for (const tool of tools) {
			expect(typeof tool.description).toBe("string");
			expect(tool.description?.length ?? 0).toBeGreaterThan(0);
		}
		const duplicates = tools.find((tool) => tool.name === "autorag.duplicates");
		expect(duplicates?.description).toContain("Dupey");
		await client.close();
		await server.close();
	});

	it("states a title and every safety hint as an explicit boolean on each tool (app directory review)", async () => {
		const { lite } = fakeLite({ workspacePath: workspace(true) });
		const { client, server } = await connectedServer(lite);
		const { tools } = await client.listTools();
		for (const tool of tools) {
			expect(typeof tool.title, tool.name).toBe("string");
			for (const hint of ["readOnlyHint", "destructiveHint", "openWorldHint"] as const) {
				expect(typeof tool.annotations?.[hint], `${tool.name} ${hint}`).toBe("boolean");
			}
			if (tool.annotations?.readOnlyHint === true) expect(tool.annotations.destructiveHint, tool.name).toBe(false);
		}
		await client.close();
		await server.close();
	});

	it("omits mutating tools in read-only mode", async () => {
		const { lite } = fakeLite({ workspacePath: workspace(true) });
		const { client, server } = await connectedServer(lite, { readOnly: true });
		const { tools } = await client.listTools();
		const names = tools.map((tool) => tool.name);
		expect(names).not.toContain("autorag.refresh");
		expect(names).not.toContain("autorag.report");
		expect(names).not.toContain("autorag.convert");
		expect(names).toContain("autorag.convert.formats");
		expect(names).toContain("autorag.search");
		expect(names).toContain("autorag.code");
		expect(names).toContain("autorag.grep");
		expect(names).toContain("autorag.read");
		expect(names).toContain("autorag.evidence");
		expect(names).toContain("autorag.search.files");
		expect(names).toContain("autorag.datasources.list");
		expect(names).toContain("autorag.datasources.get");
		expect(names).toContain("autorag.duplicates");
		expect(names).toContain("autorag.search_datasource_kakao");
		await server.close();
	});

	it("returns structured status output", async () => {
		const { lite } = fakeLite({ workspacePath: workspace(true) });
		const { client, server } = await connectedServer(lite);
		const result = await client.callTool({ name: "autorag.status", arguments: {} });
		expect(result.isError).not.toBe(true);
		expect(result.structuredContent).toMatchObject({ state: "success", stale: false });
		await client.close();
		await server.close();
	});

	describe("diagnostics volume", () => {
		/** What a corpus with a changed parser reports: one entry per source file, all the same code. */
		const staleFlood = (count: number, reason = "parser-changed") =>
			Array.from({ length: count }, (_, index) => ({
				code: "stale-index",
				severity: "warning",
				message: `Source /Desktop/file-${index}.docx is ${reason} since the last refresh; indexes may be stale.`,
				source: `/Desktop/file-${index}.docx`,
				reason,
			}));

		for (const tool of ["autorag.search", "autorag.status"] as const) {
			it(`${tool} keeps a response small when one code floods the diagnostics, and says how many were left out`, async () => {
				const flood = [...staleFlood(1000), ...staleFlood(100, "source-added")];
				const { lite } = fakeLite({ workspacePath: workspace(true), statusDiagnostics: flood });
				const { client, server } = await connectedServer(lite);
				const result = await client.callTool({
					name: tool,
					arguments: tool === "autorag.search" ? { query: "refund" } : {},
				});
				expect(result.isError).not.toBe(true);
				const diagnostics = field(result.structuredContent, "diagnostics");
				if (!Array.isArray(diagnostics)) throw new Error("diagnostics missing");
				// A handful of examples plus one summary entry, not 1100 entries.
				expect(diagnostics.length).toBeLessThanOrEqual(12);
				const summary = diagnostics.find((entry) => String(field(entry, "message")).includes("omitted"));
				expect(field(summary, "code")).toBe("stale-index");
				// 1100 entries, the first 3 of the flooding code are shown verbatim, the other 1097 are summarized.
				expect(String(field(summary, "message"))).toContain("1097 more");
				// The reasons the left-out entries had are kept, so the model can still tell the user why the index is stale.
				expect(String(field(summary, "message"))).toContain("parser-changed: 997");
				expect(String(field(summary, "message"))).toContain("source-added: 100");
				expect(JSON.stringify(result.structuredContent).length).toBeLessThan(20_000);
				await client.close();
				await server.close();
			});
		}

		it("does not let a flood of one code hide a different diagnostic", async () => {
			const important = {
				code: "datasource-failed",
				severity: "error",
				message: "kakao: the crawler CLI is missing",
				source: "kakao",
			};
			const { lite } = fakeLite({
				workspacePath: workspace(true),
				statusDiagnostics: [...staleFlood(500), important],
			});
			const { client, server } = await connectedServer(lite);
			const result = await client.callTool({ name: "autorag.search", arguments: { query: "refund" } });
			expect(field(result.structuredContent, "diagnostics")).toContainEqual(important);
			await client.close();
			await server.close();
		});

		it("passes a short diagnostics list through untouched", async () => {
			const few = staleFlood(3);
			const { lite } = fakeLite({ workspacePath: workspace(true), statusDiagnostics: few });
			const { client, server } = await connectedServer(lite);
			for (const [name, args] of [
				["autorag.search", { query: "refund" }],
				["autorag.status", {}],
			] as const) {
				const result = await client.callTool({ name, arguments: args });
				expect(field(result.structuredContent, "diagnostics")).toEqual(few);
			}
			await client.close();
			await server.close();
		});
	});

	it("maps search selection and retrieval options onto searchSelected", async () => {
		const { lite, searchCalls } = fakeLite({ workspacePath: workspace(true) });
		const { client, server } = await connectedServer(lite);
		const result = await client.callTool({
			name: "autorag.search",
			arguments: {
				query: "refund approval",
				topK: 5,
				scope: "/kakao/default",
				strict: true,
				datasourceIds: ["kakao"],
				methods: ["kakao.keyword"],
				local: false,
			},
		});
		expect(result.isError).not.toBe(true);
		expect(searchCalls).toHaveLength(1);
		expect(searchCalls[0]).toMatchObject({
			query: "refund approval",
			selection: { datasourceIds: ["kakao"], methods: ["kakao.keyword"], local: false },
			options: { topK: 5, scope: "/kakao/default" },
		});
		expect(hasFieldValue(result.structuredContent, "source", "docs/refund-policy.md")).toBe(true);
		await client.close();
		await server.close();
	});

	it("parses ISO since/until into epoch ms for searchSelected and the per-datasource tool", async () => {
		const { lite, searchCalls } = fakeLite({ workspacePath: workspace(true) });
		const { client, server } = await connectedServer(lite);

		await client.callTool({
			name: "autorag.search",
			arguments: { query: "refund", since: "2026-09-01T00:00:00Z", until: "2026-10-01T00:00:00Z" },
		});
		await client.callTool({
			name: "autorag.search_datasource_kakao",
			arguments: { query: "refund", since: "2026-09-01T00:00:00Z" },
		});

		expect(searchCalls[0]?.options).toMatchObject({ since: Date.UTC(2026, 8, 1), until: Date.UTC(2026, 9, 1) });
		expect(searchCalls[1]?.options).toMatchObject({ since: Date.UTC(2026, 8, 1) });
		expect(searchCalls[1]?.options).not.toHaveProperty("until");
		await client.close();
		await server.close();
	});

	it("returns an invalid since/until as the parse error verbatim and searches nothing", async () => {
		const { lite, searchCalls } = fakeLite({ workspacePath: workspace(true) });
		const { client, server } = await connectedServer(lite);

		const result = await client.callTool({
			name: "autorag.search",
			arguments: { query: "refund", since: "last month" },
		});

		expect(result.isError).toBe(true);
		expect(result.structuredContent).toMatchObject({
			errorCode: "invalid-time-window",
			message: expect.stringContaining('Invalid since "last month": expected an ISO-8601 date or datetime'),
		});
		expect(searchCalls).toHaveLength(0);
		await client.close();
		await server.close();
	});

	it("surfaces the window report so an empty range is explicit", async () => {
		const { lite } = fakeLite({ workspacePath: workspace(true), window: true });
		const { client, server } = await connectedServer(lite);

		const result = await client.callTool({
			name: "autorag.search",
			arguments: { query: "refund", since: "2026-09-01" },
		});

		expect(result.structuredContent).toMatchObject({
			ok: true,
			window: { examined: 7, matched: 0, ceilingHit: false },
		});
		await client.close();
		await server.close();
	});

	it("returns an actionable index-not-ready error before refreshing", async () => {
		const { lite, searchCalls } = fakeLite({ workspacePath: workspace(false) });
		const { client, server } = await connectedServer(lite);
		const result = await client.callTool({ name: "autorag.search", arguments: { query: "hello" } });
		expect(result.isError).toBe(true);
		expect(result.structuredContent).toMatchObject({
			errorCode: "index-not-ready",
			action: "autorag.refresh",
		});
		expect(searchCalls).toHaveLength(0);
		await client.close();
		await server.close();
	});

	it("routes macOS file search through LightFind", async () => {
		const docs = realpathSync(mkdtempSync(join(tmpdir(), "autorag-mcp-docs-")));
		roots.push(docs);
		const refund = join(docs, "refund-policy.md");
		writeFileSync(refund, "Director approval is required.\n");
		const { lite, lightfindCalls } = fakeLite({
			workspacePath: workspace(true),
			searchPaths: [docs],
			lightfindProvider: async () => ({
				ok: true,
				backend: "lightfind",
				results: [{ path: refund, type: "file" }],
				total: 1,
			}),
		});
		const { client, server } = await connectedServer(lite, { platform: "darwin" });
		const result = await client.callTool({ name: "autorag.search.files", arguments: { query: "refund" } });
		expect(result.isError).not.toBe(true);
		expect(result.structuredContent).toMatchObject({ ok: true, backend: "lightfind" });
		expect(hasFieldValue(result.structuredContent, "path", refund)).toBe(true);
		expect(lightfindCalls).toHaveLength(1);
		expect(lightfindCalls[0]?.request).toMatchObject({ query: "refund" });
		await client.close();
		await server.close();
	});

	it("escapes literal query punctuation into a LightFind regex on Windows", async () => {
		const { lite, lightfindCalls } = fakeLite({
			workspacePath: workspace(true),
			lightfind: { ok: true, backend: "lightfind", results: [] },
		});
		const { client, server } = await connectedServer(lite, { platform: "win32" });
		const result = await client.callTool({
			name: "autorag.search.files",
			arguments: { query: "a.b", matchPath: true, matchCase: true },
		});
		expect(result.isError).not.toBe(true);
		expect(result.structuredContent).toMatchObject({ ok: true, backend: "lightfind" });
		expect(lightfindCalls).toHaveLength(1);
		const request = lightfindCalls[0]?.request;
		expect(request).toMatchObject({ regex: true, matchPath: true, matchCase: true });
		expect(typeof request?.query).toBe("string");
		const pattern = new RegExp(request?.query ?? "");
		expect(pattern.test("a.b")).toBe(true);
		expect(pattern.test("axb")).toBe(false);
		await client.close();
		await server.close();
	});

	it("routes Windows file search through LightFind and drops denied results", async () => {
		const docs = realpathSync(mkdtempSync(join(tmpdir(), "autorag-mcp-win-")));
		roots.push(docs);
		const keep = join(docs, "keep.txt");
		const privateDir = join(docs, "private");
		const secret = join(privateDir, "secret.txt");
		const folder = join(docs, "keep-folder");
		mkdirSync(privateDir, { recursive: true });
		mkdirSync(folder, { recursive: true });
		writeFileSync(keep, "keep\n");
		writeFileSync(secret, "secret\n");
		const { lite, lightfindCalls } = fakeLite({
			workspacePath: workspace(true),
			searchPaths: [docs],
			excludePaths: [privateDir],
			lightfind: {
				ok: true,
				backend: "lightfind",
				results: [
					{ path: keep, type: "file" },
					{ path: secret, type: "file" },
					{ path: folder, type: "folder" },
				],
			},
		});
		const { client, server } = await connectedServer(lite, { platform: "win32" });
		const result = await client.callTool({ name: "autorag.search.files", arguments: { query: "keep" } });
		expect(result.isError).not.toBe(true);
		expect(result.structuredContent).toMatchObject({ ok: true, backend: "lightfind" });
		expect(lightfindCalls).toHaveLength(1);
		const entries = resultEntries(result.structuredContent).sort((a, b) => a.path.localeCompare(b.path));
		expect(entries).toEqual(
			[
				{ path: keep, type: "file" },
				{ path: folder, type: "folder" },
			].sort((a, b) => a.path.localeCompare(b.path)),
		);
		expect(entries.some((entry) => entry.path === secret)).toBe(false);
		await client.close();
		await server.close();
	});

	it("rejects a Windows search root outside the configured roots without invoking the provider", async () => {
		const docs = realpathSync(mkdtempSync(join(tmpdir(), "autorag-mcp-win-")));
		const outside = realpathSync(mkdtempSync(join(tmpdir(), "autorag-mcp-out-")));
		roots.push(docs, outside);
		const { lite, lightfindCalls } = fakeLite({ workspacePath: workspace(true), searchPaths: [docs] });
		const { client, server } = await connectedServer(lite, { platform: "win32" });
		const result = await client.callTool({
			name: "autorag.search.files",
			arguments: { query: "keep", root: outside },
		});
		expect(lightfindCalls).toHaveLength(0);
		expect(resultEntries(result.structuredContent)).toEqual([]);
		expect(result.structuredContent).toMatchObject({ backend: "lightfind" });
		expect(hasFieldValue(result.structuredContent, "code", "root-out-of-scope")).toBe(true);
		await client.close();
		await server.close();
	});

	it("surfaces a LightFind backend failure as an MCP error without filesystem fallback", async () => {
		const docs = realpathSync(mkdtempSync(join(tmpdir(), "autorag-mcp-win-")));
		roots.push(docs);
		const { lite, lightfindCalls } = fakeLite({
			workspacePath: workspace(true),
			searchPaths: [docs],
			lightfind: { ok: false, reason: "search-failed", message: "LightFind exploded" },
		});
		const { client, server } = await connectedServer(lite, { platform: "win32" });
		const result = await client.callTool({ name: "autorag.search.files", arguments: { query: "refund" } });
		expect(result.isError).toBe(true);
		expect(result.structuredContent).toMatchObject({
			ok: false,
			backend: "lightfind",
			reason: "search-failed",
			message: "LightFind exploded",
		});
		expect(lightfindCalls).toHaveLength(1);
		await client.close();
		await server.close();
	});

	it("paginates LightFind results with a lookahead slot", async () => {
		const docs = realpathSync(mkdtempSync(join(tmpdir(), "autorag-mcp-page-")));
		roots.push(docs);
		for (const name of ["report-1.txt", "report-2.txt", "report-3.txt"]) writeFileSync(join(docs, name), "x\n");
		const { lite } = fakeLite({
			workspacePath: workspace(true),
			searchPaths: [docs],
			lightfindProvider: pagingLightFind(
				["report-1.txt", "report-2.txt", "report-3.txt"].map((name) => ({
					path: join(docs, name),
					type: "file" as const,
				})),
			),
		});
		const { client, server } = await connectedServer(lite, { platform: "darwin" });

		const first = await client.callTool({
			name: "autorag.search.files",
			arguments: { query: "report", maxResults: 2 },
		});
		expect(resultEntries(first.structuredContent).map((entry) => entry.path)).toEqual([
			join(docs, "report-1.txt"),
			join(docs, "report-2.txt"),
		]);
		expect(field(first.structuredContent, "truncated")).toBe(true);

		const rest = await client.callTool({
			name: "autorag.search.files",
			arguments: { query: "report", maxResults: 2, offset: 2 },
		});
		expect(resultEntries(rest.structuredContent).map((entry) => entry.path)).toEqual([join(docs, "report-3.txt")]);
		expect(field(rest.structuredContent, "truncated")).toBe(false);

		const pastEnd = await client.callTool({
			name: "autorag.search.files",
			arguments: { query: "report", maxResults: 2, offset: 3 },
		});
		expect(resultEntries(pastEnd.structuredContent)).toEqual([]);
		expect(field(pastEnd.structuredContent, "truncated")).toBe(false);
		await client.close();
		await server.close();
	});

	it("excludes configured paths, internal directories, and symlinks from LightFind results", async () => {
		const docs = realpathSync(mkdtempSync(join(tmpdir(), "autorag-mcp-excl-")));
		roots.push(docs);
		const keep = join(docs, "report-keep.txt");
		writeFileSync(keep, "keep\n");
		const privateDir = join(docs, "private");
		mkdirSync(privateDir, { recursive: true });
		writeFileSync(join(privateDir, "report-secret.txt"), "secret\n");
		const gitDir = join(docs, ".git");
		mkdirSync(gitDir, { recursive: true });
		writeFileSync(join(gitDir, "report-git.txt"), "internal\n");
		let symlinked = false;
		try {
			symlinkSync(keep, join(docs, "report-link.txt"));
			symlinked = true;
		} catch {}
		const { lite } = fakeLite({
			workspacePath: workspace(true),
			searchPaths: [docs],
			excludePaths: [privateDir],
			lightfindProvider: async () => ({
				ok: true,
				backend: "lightfind",
				results: [
					{ path: keep, type: "file" },
					{ path: join(privateDir, "report-secret.txt"), type: "file" },
					{ path: join(gitDir, "report-git.txt"), type: "file" },
					...(symlinked ? [{ path: join(docs, "report-link.txt"), type: "file" as const }] : []),
				],
			}),
		});
		const { client, server } = await connectedServer(lite, { platform: "darwin" });
		const result = await client.callTool({ name: "autorag.search.files", arguments: { query: "report" } });
		const paths = resultEntries(result.structuredContent).map((entry) => entry.path);
		expect(paths).toEqual([keep]);
		if (symlinked) expect(paths).not.toContain(join(docs, "report-link.txt"));
		await client.close();
		await server.close();
	});

	it("pages Windows LightFind results after dropping denied entries", async () => {
		const docs = realpathSync(mkdtempSync(join(tmpdir(), "autorag-mcp-winpage-")));
		roots.push(docs);
		const privateDir = join(docs, "private");
		mkdirSync(privateDir, { recursive: true });
		const denied = join(privateDir, "denied.txt");
		writeFileSync(denied, "denied\n");
		const keep1 = join(docs, "keep-1.txt");
		const keep2 = join(docs, "keep-2.txt");
		const keep3 = join(docs, "keep-3.txt");
		for (const path of [keep1, keep2, keep3]) writeFileSync(path, "keep\n");
		const { lite } = fakeLite({
			workspacePath: workspace(true),
			searchPaths: [docs],
			excludePaths: [privateDir],
			lightfindProvider: pagingLightFind([
				{ path: denied, type: "file" },
				{ path: keep1, type: "file" },
				{ path: keep2, type: "file" },
				{ path: keep3, type: "file" },
			]),
		});
		const { client, server } = await connectedServer(lite, { platform: "win32" });

		const first = await client.callTool({
			name: "autorag.search.files",
			arguments: { query: "keep", maxResults: 2 },
		});
		expect(resultEntries(first.structuredContent).map((entry) => entry.path)).toEqual([keep1, keep2]);
		expect(field(first.structuredContent, "truncated")).toBe(true);

		const rest = await client.callTool({
			name: "autorag.search.files",
			arguments: { query: "keep", maxResults: 2, offset: 2 },
		});
		expect(resultEntries(rest.structuredContent).map((entry) => entry.path)).toEqual([keep3]);
		expect(field(rest.structuredContent, "truncated")).toBe(false);
		await client.close();
		await server.close();
	});

	it("lists the configured datasource catalog", async () => {
		const { lite } = fakeLite({ workspacePath: workspace(true) });
		const { client, server } = await connectedServer(lite);
		const result = await client.callTool({ name: "autorag.datasources.list", arguments: {} });
		expect(result.isError).not.toBe(true);
		expect(hasFieldValue(result.structuredContent, "description", datasource.description)).toBe(true);
		await client.close();
		await server.close();
	});

	it("gets one datasource and rejects unknown ids", async () => {
		const { lite } = fakeLite({ workspacePath: workspace(true) });
		const { client, server } = await connectedServer(lite);
		const found = await client.callTool({
			name: "autorag.datasources.get",
			arguments: { datasourceId: "kakao" },
		});
		expect(found.isError).not.toBe(true);
		expect(hasFieldValue(found.structuredContent, "datasourceId", "kakao")).toBe(true);

		const missing = await client.callTool({
			name: "autorag.datasources.get",
			arguments: { datasourceId: "missing" },
		});
		expect(missing.isError).toBe(true);
		await client.close();
		await server.close();
	});

	it("validates search input before execution", async () => {
		const { lite } = fakeLite({ workspacePath: workspace(true) });
		const { client, server } = await connectedServer(lite);
		const result = await client.callTool({ name: "autorag.search", arguments: {} });
		expect(result.isError).toBe(true);
		expect(result.content[0]).toMatchObject({ type: "text" });
		await client.close();
		await server.close();
	});

	it("groups exact duplicates and reports families from the configured Dupey scanner", async () => {
		const docs = mkdtempSync(join(tmpdir(), "autorag-mcp-dupes-"));
		roots.push(docs);
		const runCalls: string[][] = [];
		const scan = {
			dir: resolve(docs),
			files: [
				{ path: join(docs, "a.md"), content_hash: "hash-a" },
				{ path: join(docs, "b.md"), content_hash: "hash-a" },
				{ path: join(docs, "c.md"), content_hash: "hash-c" },
			],
			families: [{ id: 1, relation: "contains", files: [join(docs, "a.md")], members: [], edges: [] }],
			errors: [{ path: join(docs, "broken.pdf"), message: "extract failed" }],
		};
		const { lite } = fakeLite({
			workspacePath: docs,
			searchPaths: [docs],
			dupey: {
				run: async (args: readonly string[]) => {
					runCalls.push([...args]);
					return JSON.stringify(scan);
				},
			},
		});
		const { client, server } = await connectedServer(lite);
		const result = await client.callTool({ name: "autorag.duplicates", arguments: {} });
		expect(result.isError).not.toBe(true);
		const output = result.structuredContent as Record<string, unknown>;
		expect(output.ok).toBe(true);
		expect(output.action).toBe("review");
		expect(output.roots).toEqual([resolve(docs)]);
		expect(output.exactGroups).toEqual([{ hash: "hash-a", files: [join(docs, "a.md"), join(docs, "b.md")].sort() }]);
		expect(hasFieldValue(output, "relation", "contains")).toBe(true);
		expect(hasFieldValue(output, "message", "extract failed")).toBe(true);
		expect(runCalls).toEqual([["scan", resolve(docs), "--json"]]);
		await client.close();
		await server.close();
	});

	it("returns duplicates-failed when the Dupey scanner fails", async () => {
		const docs = mkdtempSync(join(tmpdir(), "autorag-mcp-dupes-"));
		roots.push(docs);
		const { lite } = fakeLite({
			workspacePath: docs,
			searchPaths: [docs],
			dupey: {
				run: async () => {
					throw new Error("dupey exploded");
				},
			},
		});
		const { client, server } = await connectedServer(lite);
		const result = await client.callTool({ name: "autorag.duplicates", arguments: {} });
		expect(result.isError).toBe(true);
		expect(result.structuredContent).toMatchObject({ errorCode: "duplicates-failed" });
		await client.close();
		await server.close();
	});

	describe("file conversion", () => {
		const converted = {
			result: {
				preset: "PDF",
				target: "pdf",
				converted: 1,
				skipped: 0,
				failed: 0,
				files: [{ source: "/in/a.docx", state: "done", outputs: ["/in/a.pdf"] }],
			},
			links: [
				{ source: "/in/a.docx", output: "/in/a.pdf", dupey: { relation: "near", jaccard: 0.93, nearScore: 0.95 } },
			],
		};

		it("converts through Filee, maps the request, and reports the outputs with their dupey relation", async () => {
			const requests: unknown[] = [];
			const { lite } = fakeLite({
				workspacePath: workspace(true),
				convertFiles: async (request: unknown) => {
					requests.push(request);
					return converted;
				},
			});
			const { client, server } = await connectedServer(lite);
			const result = await client.callTool({
				name: "autorag.convert",
				arguments: {
					inputs: ["/in/a.docx"],
					to: "pdf",
					outputDir: "/out",
					recursive: true,
					quality: 80,
					keepDates: true,
				},
			});
			expect(result.isError).not.toBe(true);
			expect(requests).toEqual([
				{ inputs: ["/in/a.docx"], to: "pdf", outputDir: "/out", recursive: true, quality: 80, keepDates: true },
			]);
			expect(result.structuredContent).toMatchObject({
				ok: true,
				converted: 1,
				failed: 0,
				files: [{ source: "/in/a.docx", outputs: ["/in/a.pdf"] }],
				links: [{ output: "/in/a.pdf", dupey: { relation: "near" } }],
			});
			await client.close();
			await server.close();
		});

		it("never lets a caller replace an existing file: overwrite is not an accepted argument", async () => {
			const calls: unknown[] = [];
			const { lite } = fakeLite({
				workspacePath: workspace(true),
				convertFiles: async (request: unknown) => {
					calls.push(request);
					return converted;
				},
			});
			const { client, server } = await connectedServer(lite);
			const result = await client.callTool({
				name: "autorag.convert",
				arguments: { inputs: ["/in/a.docx"], to: "pdf", overwrite: true },
			});
			expect(result.isError).toBe(true);
			expect(calls).toEqual([]);
			await client.close();
			await server.close();
		});

		it("is an error with the per-file reasons when nothing converted", async () => {
			const { lite } = fakeLite({
				workspacePath: workspace(true),
				convertFiles: async () => ({
					result: {
						preset: "PDF",
						target: "pdf",
						converted: 0,
						skipped: 0,
						failed: 1,
						files: [{ source: "/in/a.xyz", state: "failed", outputs: [], error: "no route from xyz to pdf" }],
					},
					links: [],
				}),
			});
			const { client, server } = await connectedServer(lite);
			const result = await client.callTool({
				name: "autorag.convert",
				arguments: { inputs: ["/in/a.xyz"], to: "pdf" },
			});
			expect(result.isError).toBe(true);
			expect(result.structuredContent).toMatchObject({
				ok: false,
				errorCode: "convert-failed",
				files: [{ error: "no route from xyz to pdf" }],
			});
			await client.close();
			await server.close();
		});

		it("reports a converter that cannot run as convert-failed instead of throwing", async () => {
			const { lite } = fakeLite({
				workspacePath: workspace(true),
				convertFiles: async () => {
					throw new Error("filee-cli was not found");
				},
			});
			const { client, server } = await connectedServer(lite);
			const result = await client.callTool({
				name: "autorag.convert",
				arguments: { inputs: ["/in/a.docx"], to: "pdf" },
			});
			expect(result.isError).toBe(true);
			expect(result.structuredContent).toMatchObject({
				errorCode: "convert-failed",
				message: "filee-cli was not found",
			});
			await client.close();
			await server.close();
		});

		it("rejects an empty input list and an out-of-range quality before running anything", async () => {
			const calls: unknown[] = [];
			const { lite } = fakeLite({
				workspacePath: workspace(true),
				convertFiles: async (request: unknown) => {
					calls.push(request);
					return converted;
				},
			});
			const { client, server } = await connectedServer(lite);
			for (const args of [
				{ inputs: [], to: "pdf" },
				{ inputs: ["/in/a.png"], to: "" },
				{ inputs: ["/in/a.png"], to: "webp", quality: 0 },
				{ inputs: ["/in/a.png"], to: "webp", quality: 101 },
			]) {
				expect((await client.callTool({ name: "autorag.convert", arguments: args })).isError).toBe(true);
			}
			expect(calls).toEqual([]);
			await client.close();
			await server.close();
		});

		it("lists what a source format can become", async () => {
			const asked: (string | undefined)[] = [];
			const { lite } = fakeLite({
				workspacePath: workspace(true),
				listFileConversions: async (from?: string) => {
					asked.push(from);
					return "heic -> jpg, png, webp, pdf";
				},
			});
			const { client, server } = await connectedServer(lite);
			const result = await client.callTool({ name: "autorag.convert.formats", arguments: { from: "heic" } });
			expect(result.isError).not.toBe(true);
			expect(asked).toEqual(["heic"]);
			expect(result.structuredContent).toMatchObject({
				ok: true,
				from: "heic",
				formats: "heic -> jpg, png, webp, pdf",
			});
			await client.close();
			await server.close();
		});

		it("is not offered when the config turns Filee off", async () => {
			const { lite } = fakeLite({ workspacePath: workspace(true), filee: { enabled: false } });
			const { client, server } = await connectedServer(lite);
			const names = (await client.listTools()).tools.map((tool) => tool.name);
			expect(names).not.toContain("autorag.convert");
			expect(names).not.toContain("autorag.convert.formats");
			await client.close();
			await server.close();
		});
	});

	it("exposes dynamic datasource tools only for datasources with a registered retrieval method", async () => {
		const slack = { ...datasource, datasourceId: "slack", name: "slack", description: "Slack workspace" };
		const { lite } = fakeLite({
			workspacePath: workspace(true),
			datasources: [datasource, slack],
			retrievalDatasourceIds: ["kakao"],
		});
		const { client, server } = await connectedServer(lite);
		const { tools } = await client.listTools();
		const names = tools.map((tool) => tool.name);
		expect(names).toContain("autorag.search_datasource_kakao");
		expect(names).not.toContain("autorag.search_datasource_slack");
		const dynamic = tools.find((tool) => tool.name === "autorag.search_datasource_kakao");
		expect(dynamic?.description).toContain(datasource.description);
		await client.close();
		await server.close();
	});

	it("routes a dynamic datasource search with only that datasource", async () => {
		const { lite, searchCalls } = fakeLite({ workspacePath: workspace(true) });
		const { client, server } = await connectedServer(lite);
		const result = await client.callTool({
			name: "autorag.search_datasource_kakao",
			arguments: { query: "refund", topK: 4, scope: "/kakao/default" },
		});
		expect(result.isError).not.toBe(true);
		expect(searchCalls).toHaveLength(1);
		expect(searchCalls[0]).toMatchObject({
			query: "refund",
			selection: { datasourceIds: ["kakao"], local: false },
			options: { topK: 4, scope: "/kakao/default" },
		});
		expect(result.structuredContent).toMatchObject({ ok: true, datasourceId: "kakao" });
		await client.close();
		await server.close();
	});

	it("reports index-not-ready from a dynamic datasource tool before refresh", async () => {
		const { lite, searchCalls } = fakeLite({ workspacePath: workspace(false) });
		const { client, server } = await connectedServer(lite);
		const result = await client.callTool({
			name: "autorag.search_datasource_kakao",
			arguments: { query: "refund" },
		});
		expect(result.isError).toBe(true);
		expect(result.structuredContent).toMatchObject({
			errorCode: "index-not-ready",
			datasourceId: "kakao",
		});
		expect(searchCalls).toHaveLength(0);
		await client.close();
		await server.close();
	});

	describe("autorag.ask (explicit route mode bypass)", () => {
		it("defaults to auto (no routeOverride) and forwards explicit route modes and aliases", async () => {
			const { lite } = fakeLite({ workspacePath: workspace(true) });
			const calls: unknown[] = [];
			const { client, server } = await connectedServer(lite, {
				ask: async (request) => {
					calls.push({
						query: request.query,
						mode: request.mode,
						routeOverride: request.routeOverride,
						topK: request.topK,
						scope: request.scope,
					});
					return {
						sessionId: "s-1",
						query: request.query,
						answer: `answered (${request.mode})`,
						results: [],
						searched: 0,
						warnings: [],
						diagnostics: [],
					};
				},
			});

			const { tools } = await client.listTools();
			expect(tools.map((t) => t.name)).toContain("autorag.ask");

			const autoRes = await client.callTool({ name: "autorag.ask", arguments: { query: "what is Q3 revenue?" } });
			expect(autoRes.isError).not.toBe(true);
			expect(autoRes.structuredContent).toMatchObject({ ok: true, mode: "auto", answer: "answered (auto)" });
			expect(field(autoRes.structuredContent, "routeOverride")).toBeUndefined();

			const orgRes = await client.callTool({
				name: "autorag.ask",
				arguments: { query: "tidy downloads", mode: "organize" },
			});
			expect(orgRes.isError).not.toBe(true);
			expect(orgRes.structuredContent).toMatchObject({ ok: true, mode: "organize", routeOverride: "organize" });

			const findRes = await client.callTool({
				name: "autorag.ask",
				arguments: { query: "find policy", mode: "find", topK: 5, scope: "/docs" },
			});
			expect(findRes.isError).not.toBe(true);
			expect(findRes.structuredContent).toMatchObject({ ok: true, mode: "local", routeOverride: "local" });

			const autoMateRes = await client.callTool({
				name: "autorag.ask",
				arguments: { query: "watch downloads", mode: "automate" },
			});
			expect(autoMateRes.isError).not.toBe(true);
			expect(autoMateRes.structuredContent).toMatchObject({ ok: true, mode: "config", routeOverride: "config" });

			expect(calls).toEqual([
				{ query: "what is Q3 revenue?", mode: "auto", routeOverride: undefined, topK: undefined, scope: undefined },
				{ query: "tidy downloads", mode: "organize", routeOverride: "organize", topK: undefined, scope: undefined },
				{ query: "find policy", mode: "local", routeOverride: "local", topK: 5, scope: "/docs" },
				{ query: "watch downloads", mode: "config", routeOverride: "config", topK: undefined, scope: undefined },
			]);

			await client.close();
			await server.close();
		});

		it("rejects unknown route mode with invalid-route-mode and blocks mutating modes in read-only servers", async () => {
			const { lite } = fakeLite({ workspacePath: workspace(true) });
			const ask = vi.fn(async () => ({
				sessionId: "s-ro",
				query: "q",
				answer: "ok",
				results: [],
				searched: 0,
				warnings: [],
				diagnostics: [],
			}));
			const { client, server } = await connectedServer(lite, { readOnly: true, ask });

			const invalid = await client.callTool({
				name: "autorag.ask",
				arguments: { query: "q", mode: "bogus" },
			});
			expect(invalid.isError).toBe(true);
			expect(invalid.structuredContent).toMatchObject({ errorCode: "invalid-route-mode" });

			const blockedOrganize = await client.callTool({
				name: "autorag.ask",
				arguments: { query: "tidy", mode: "organize" },
			});
			expect(blockedOrganize.isError).toBe(true);
			expect(blockedOrganize.structuredContent).toMatchObject({ errorCode: "read-only-mode" });

			const blockedConfig = await client.callTool({
				name: "autorag.ask",
				arguments: { query: "edit config", mode: "config" },
			});
			expect(blockedConfig.isError).toBe(true);
			expect(blockedConfig.structuredContent).toMatchObject({ errorCode: "read-only-mode" });

			const allowedLocal = await client.callTool({
				name: "autorag.ask",
				arguments: { query: "search", mode: "local" },
			});
			expect(allowedLocal.isError).not.toBe(true);
			expect(ask).toHaveBeenCalledTimes(1);

			await client.close();
			await server.close();
		});
	});
});

describe("autorag.ask: asking the person before a message is sent", () => {
	const askResponse = (request: { query: string }) => ({
		sessionId: "s-1",
		query: request.query,
		answer: "done",
		results: [],
		searched: 0,
		warnings: [],
		diagnostics: [],
	});
	const draft = { channel: "mail", to: ["a@example.com"], subject: "Hello", text: "Body of the message." };

	it("gives the agent an approver that asks the person through the client, and a yes sends", async () => {
		const { lite } = fakeLite({ workspacePath: workspace(true) });
		let decision: unknown;
		const { client } = await connectedServer(
			lite,
			{
				ask: async (request) => {
					decision = await request.approveSend?.(draft);
					return askResponse(request);
				},
			},
			{ capabilities: { elicitation: {} } },
		);
		const asked: { message: string; schema: unknown }[] = [];
		client.setRequestHandler("elicitation/create", async (req) => {
			asked.push({
				message: req.params.message,
				schema: (req.params as { requestedSchema?: unknown }).requestedSchema,
			});
			return { action: "accept", content: { send: true } };
		});
		await client.callTool({ name: "autorag.ask", arguments: { query: "email a@example.com" } });
		expect(decision).toEqual({ approved: true });
		expect(asked).toHaveLength(1);
		expect(asked[0]?.message).toContain("Body of the message.");
		expect(asked[0]?.message).toContain("to: a@example.com");
	});

	it("a no, a decline, or a cancel is not a send, and the person's note reaches the model", async () => {
		const { lite } = fakeLite({ workspacePath: workspace(true) });
		const decisions: unknown[] = [];
		const { client } = await connectedServer(
			lite,
			{
				ask: async (request) => {
					decisions.push(await request.approveSend?.(draft));
					return askResponse(request);
				},
			},
			{ capabilities: { elicitation: {} } },
		);
		const answers = [
			{ action: "accept", content: { send: false, note: "make it shorter" } },
			{ action: "decline" },
			{ action: "cancel" },
		] as const;
		let next = 0;
		client.setRequestHandler("elicitation/create", async () => answers[next++] as never);
		for (let i = 0; i < answers.length; i++)
			await client.callTool({ name: "autorag.ask", arguments: { query: "email" } });
		expect(decisions).toEqual([
			{ approved: false, note: "make it shorter" },
			{ approved: false },
			{ approved: false },
		]);
	});

	it("offers no approver when the client cannot ask the person, so the send is refused", async () => {
		const { lite } = fakeLite({ workspacePath: workspace(true) });
		let offered: unknown = "unset";
		const { client } = await connectedServer(lite, {
			ask: async (request) => {
				offered = request.approveSend;
				return askResponse(request);
			},
		});
		await client.callTool({ name: "autorag.ask", arguments: { query: "email" } });
		expect(offered).toBeUndefined();
	});
});

describe("secret masking in what the MCP server returns", () => {
	// Built at runtime so no literal credential sits in test source.
	const GITHUB_KEY = `ghp_${"aB3dE6gH9k".repeat(3)}abcdef`;
	const hitContent = `deploy notes\nGITHUB_TOKEN=${GITHUB_KEY}\nrefund policy stays the same`;
	const saved = process.env.AUTORAG_REDACT_SECRETS;

	afterEach(() => {
		configureSecretRedaction(undefined);
		if (saved === undefined) delete process.env.AUTORAG_REDACT_SECRETS;
		else process.env.AUTORAG_REDACT_SECRETS = saved;
	});

	async function searchOnce(): Promise<{ structured: string; text: string }> {
		const { lite } = fakeLite({ workspacePath: workspace(true), hitContent });
		const { client, server } = await connectedServer(lite);
		try {
			const result = await client.callTool({ name: "autorag.search", arguments: { query: "refund" } });
			const text = (result.content as Array<{ type: string; text?: string }>)
				.map((block) => block.text ?? "")
				.join("\n");
			return { structured: JSON.stringify(result.structuredContent), text };
		} finally {
			await client.close();
			await server.close();
		}
	}

	it("masks a secret in a hit by default, in the structured result and in the text block alike", async () => {
		delete process.env.AUTORAG_REDACT_SECRETS;
		const { structured, text } = await searchOnce();
		for (const body of [structured, text]) {
			expect(body).not.toContain(GITHUB_KEY);
			expect(body).toContain("[REDACTED:github-token]");
			expect(body).toContain("refund policy stays the same");
		}
	});

	it("masks even when the CLI's own switch is off, because the server answers a remote agent", async () => {
		delete process.env.AUTORAG_REDACT_SECRETS;
		configureSecretRedaction({ redact: false });
		expect((await searchOnce()).structured).not.toContain(GITHUB_KEY);
	});

	it("returns the text as is when the user turns it off with privacy.redactMcp", async () => {
		delete process.env.AUTORAG_REDACT_SECRETS;
		configureSecretRedaction({ redactMcp: false });
		const { structured, text } = await searchOnce();
		expect(structured).toContain(GITHUB_KEY);
		expect(text).toContain(GITHUB_KEY);
	});

	it("returns the text as is when AUTORAG_REDACT_SECRETS=0", async () => {
		process.env.AUTORAG_REDACT_SECRETS = "0";
		expect((await searchOnce()).structured).toContain(GITHUB_KEY);
	});
});

function deferred<T>(): { promise: Promise<T>; resolve: (value: T) => void; reject: (reason: unknown) => void } {
	let resolve!: (value: T) => void;
	let reject!: (reason: unknown) => void;
	const promise = new Promise<T>((resolver, rejecter) => {
		resolve = resolver;
		reject = rejecter;
	});
	return { promise, resolve, reject };
}

describe("corpus staleness check overlapped with retrieval", () => {
	const staleDiagnostic = {
		code: "stale-index",
		severity: "warning",
		message: "Source /docs/refund-policy.md is parser-changed since the last refresh; indexes may be stale.",
		source: "/docs/refund-policy.md",
		reason: "parser-changed",
	};

	it("starts a non-strict autorag.search before the staleness check finishes and keeps the merged response", async () => {
		const statusGate = deferred<void>();
		const { lite, searchCalls } = fakeLite({
			workspacePath: workspace(true),
			statusGate: statusGate.promise,
			statusStale: true,
			statusDiagnostics: [staleDiagnostic],
		});
		const { client, server } = await connectedServer(lite);
		const pending = client.callTool({ name: "autorag.search", arguments: { query: "refund" } });
		try {
			await vi.waitFor(() => expect(searchCalls).toHaveLength(1));
		} finally {
			statusGate.resolve();
		}
		const result = await pending;
		expect(result.isError).not.toBe(true);
		expect(result.structuredContent).toMatchObject({ ok: true, stale: true });
		expect(field(result.structuredContent, "diagnostics")).toContainEqual(staleDiagnostic);
		await client.close();
		await server.close();
	});

	it("starts autorag.grep before the staleness check finishes and keeps stale/diagnostics in the response", async () => {
		const workspacePath = workspace(true);
		mkdirSync(join(minSyncWorkspaceRoot(workspacePath), "files"), { recursive: true });
		const statusGate = deferred<void>();
		const releaseGrep = deferred<void>();
		const grepSpy = vi.spyOn(parsedMirrorTools, "runMirrorGrep").mockImplementation(async () => {
			await releaseGrep.promise;
			return {
				output: "L1| refund policy",
				matchCount: 1,
				matchedSources: ["docs/refund-policy.md"],
				details: {
					method: "grep",
					source: "parsed-mirror",
					resultCount: 1,
					matchCount: 1,
					sources: ["docs/refund-policy.md"],
					results: [],
				},
			} as unknown as parsedMirrorTools.MirrorGrepExecutionResult;
		});
		const { lite } = fakeLite({
			workspacePath,
			statusGate: statusGate.promise,
			statusStale: true,
			statusDiagnostics: [staleDiagnostic],
		});
		const { client, server } = await connectedServer(lite);
		const pending = client.callTool({ name: "autorag.grep", arguments: { pattern: "refund" } });
		try {
			await vi.waitFor(() => expect(grepSpy).toHaveBeenCalledTimes(1));
		} finally {
			statusGate.resolve();
			releaseGrep.resolve();
		}
		const result = await pending;
		grepSpy.mockRestore();
		expect(result.isError).not.toBe(true);
		expect(result.structuredContent).toMatchObject({ ok: true, pattern: "refund", stale: true, matchCount: 1 });
		expect(field(result.structuredContent, "diagnostics")).toContainEqual(staleDiagnostic);
		await client.close();
		await server.close();
	});

	it("starts a datasource search before the staleness check finishes and keeps the merged response", async () => {
		const statusGate = deferred<void>();
		const { lite, searchCalls } = fakeLite({
			workspacePath: workspace(true),
			statusGate: statusGate.promise,
			statusStale: true,
			statusDiagnostics: [staleDiagnostic],
		});
		const { client, server } = await connectedServer(lite);
		const pending = client.callTool({ name: "autorag.search_datasource_kakao", arguments: { query: "refund" } });
		try {
			await vi.waitFor(() => expect(searchCalls).toHaveLength(1));
		} finally {
			statusGate.resolve();
		}
		const result = await pending;
		expect(result.isError).not.toBe(true);
		expect(result.structuredContent).toMatchObject({ ok: true, datasourceId: "kakao", stale: true });
		expect(field(result.structuredContent, "diagnostics")).toContainEqual(staleDiagnostic);
		await client.close();
		await server.close();
	});

	it("keeps strict search serial and refuses a stale index without searching", async () => {
		const statusGate = deferred<void>();
		const { lite, searchCalls } = fakeLite({
			workspacePath: workspace(true),
			statusGate: statusGate.promise,
			statusStale: true,
		});
		const { client, server } = await connectedServer(lite);
		const pending = client.callTool({ name: "autorag.search", arguments: { query: "refund", strict: true } });
		await new Promise((resolve) => setTimeout(resolve, 20));
		expect(searchCalls).toHaveLength(0);
		statusGate.resolve();
		const result = await pending;
		expect(result.isError).toBe(true);
		expect(result.structuredContent).toMatchObject({ ok: false, errorCode: "stale-index" });
		expect(searchCalls).toHaveLength(0);
		await client.close();
		await server.close();
	});

	it("starts a strict search once the readiness marker appears during the staleness check", async () => {
		const workspacePath = workspace(false);
		const statusGate = deferred<void>();
		const { lite, searchCalls } = fakeLite({ workspacePath, statusGate: statusGate.promise });
		const { client, server } = await connectedServer(lite);
		const pending = client.callTool({ name: "autorag.search", arguments: { query: "refund", strict: true } });
		await new Promise((resolve) => setTimeout(resolve, 20));
		expect(searchCalls).toHaveLength(0);
		mkdirSync(join(workspacePath, ".autorag"), { recursive: true });
		writeFileSync(
			join(workspacePath, ".autorag", "refresh-complete.json"),
			JSON.stringify({ version: 1, completed: true, parsed: true }),
		);
		statusGate.resolve();
		const result = await pending;
		expect(result.isError).not.toBe(true);
		expect(result.structuredContent).toMatchObject({ ok: true, stale: false });
		expect(searchCalls).toHaveLength(1);
		await client.close();
		await server.close();
	});

	it("defers a non-strict search until the readiness marker appears during the staleness check", async () => {
		const workspacePath = workspace(false);
		const statusGate = deferred<void>();
		const { lite, searchCalls } = fakeLite({ workspacePath, statusGate: statusGate.promise });
		const { client, server } = await connectedServer(lite);
		const pending = client.callTool({ name: "autorag.search", arguments: { query: "refund" } });
		await new Promise((resolve) => setTimeout(resolve, 20));
		expect(searchCalls).toHaveLength(0);
		mkdirSync(join(workspacePath, ".autorag"), { recursive: true });
		writeFileSync(
			join(workspacePath, ".autorag", "refresh-complete.json"),
			JSON.stringify({ version: 1, completed: true, parsed: true }),
		);
		statusGate.resolve();
		const result = await pending;
		expect(result.isError).not.toBe(true);
		expect(result.structuredContent).toMatchObject({ ok: true, stale: false });
		expect(searchCalls).toHaveLength(1);
		await client.close();
		await server.close();
	});

	it("discards a started search and returns index-not-ready when the marker disappears during the check", async () => {
		const workspacePath = workspace(true);
		const statusGate = deferred<void>();
		const { lite, searchCalls } = fakeLite({ workspacePath, statusGate: statusGate.promise });
		const { client, server } = await connectedServer(lite);
		const pending = client.callTool({ name: "autorag.search", arguments: { query: "refund" } });
		try {
			await vi.waitFor(() => expect(searchCalls).toHaveLength(1));
		} finally {
			rmSync(join(workspacePath, ".autorag", "refresh-complete.json"));
			statusGate.resolve();
		}
		const result = await pending;
		expect(result.isError).toBe(true);
		expect(result.structuredContent).toMatchObject({ ok: false, errorCode: "index-not-ready" });
		await client.close();
		await server.close();
	});

	it("propagates a staleness check failure even when the search already succeeded", async () => {
		const statusGate = deferred<void>();
		const { lite, searchCalls } = fakeLite({
			workspacePath: workspace(true),
			statusGate: statusGate.promise,
			statusError: new Error("status-scan-exploded"),
		});
		const { client, server } = await connectedServer(lite);
		const pending = client.callTool({ name: "autorag.search", arguments: { query: "refund" } });
		try {
			await vi.waitFor(() => expect(searchCalls).toHaveLength(1));
		} finally {
			statusGate.resolve();
		}
		const result = await pending;
		expect(result.isError).toBe(true);
		const text = (result.content as Array<{ type: string; text?: string }>)
			.map((block) => block.text ?? "")
			.join("\n");
		expect(text).toContain("status-scan-exploded");
		expect(text).not.toContain("refund-policy.md");
		await client.close();
		await server.close();
	});

	it("prefers the staleness check failure over a search failure", async () => {
		const statusGate = deferred<void>();
		const { lite, searchCalls } = fakeLite({
			workspacePath: workspace(true),
			statusGate: statusGate.promise,
			statusError: new Error("status-scan-exploded"),
			searchError: new Error("search-exploded"),
		});
		const { client, server } = await connectedServer(lite);
		const pending = client.callTool({ name: "autorag.search", arguments: { query: "refund" } });
		try {
			await vi.waitFor(() => expect(searchCalls).toHaveLength(1));
		} finally {
			statusGate.resolve();
		}
		const result = await pending;
		expect(result.isError).toBe(true);
		const text = (result.content as Array<{ type: string; text?: string }>)
			.map((block) => block.text ?? "")
			.join("\n");
		expect(text).toContain("status-scan-exploded");
		expect(text).not.toContain("search-exploded");
		await client.close();
		await server.close();
	});

	it("returns the staleness check failure while the search is still pending without unhandled rejections", async () => {
		const statusGate = deferred<void>();
		const searchGate = deferred<void>();
		const unhandled: unknown[] = [];
		const onUnhandled = (reason: unknown) => {
			unhandled.push(reason);
		};
		process.on("unhandledRejection", onUnhandled);
		try {
			const { lite, searchCalls } = fakeLite({
				workspacePath: workspace(true),
				statusGate: statusGate.promise,
				statusError: new Error("status-scan-exploded"),
				searchGate: searchGate.promise,
			});
			const { client, server } = await connectedServer(lite);
			const pending = client.callTool({ name: "autorag.search", arguments: { query: "refund" } });
			await vi.waitFor(() => expect(searchCalls).toHaveLength(1));
			statusGate.resolve();
			const result = await pending;
			expect(result.isError).toBe(true);
			const text = (result.content as Array<{ type: string; text?: string }>)
				.map((block) => block.text ?? "")
				.join("\n");
			expect(text).toContain("status-scan-exploded");
			searchGate.reject(new Error("search-abandoned"));
			await new Promise((resolve) => setTimeout(resolve, 20));
			expect(unhandled).toHaveLength(0);
			await client.close();
			await server.close();
		} finally {
			process.off("unhandledRejection", onUnhandled);
		}
	});

	it("maps a response assembly failure in autorag.search to a retryable search-failed toolError", async () => {
		const { lite } = fakeLite({
			workspacePath: workspace(true),
			searchResults: [
				{ id: "minsync:1", source: "docs/refund-policy.md", score: 0.9, content: "hit without metadata" },
			],
		});
		const { client, server } = await connectedServer(lite);
		const result = await client.callTool({ name: "autorag.search", arguments: { query: "refund" } });
		expect(result.isError).toBe(true);
		expect(result.structuredContent).toMatchObject({ ok: false, errorCode: "search-failed", retryable: true });
		await client.close();
		await server.close();
	});

	it("maps a response assembly failure in a datasource search to search-failed with the datasourceId", async () => {
		const { lite } = fakeLite({
			workspacePath: workspace(true),
			searchResults: [
				{ id: "minsync:1", source: "docs/refund-policy.md", score: 0.9, content: "hit without metadata" },
			],
		});
		const { client, server } = await connectedServer(lite);
		const result = await client.callTool({
			name: "autorag.search_datasource_kakao",
			arguments: { query: "refund" },
		});
		expect(result.isError).toBe(true);
		expect(result.structuredContent).toMatchObject({
			ok: false,
			errorCode: "search-failed",
			retryable: true,
			datasourceId: "kakao",
		});
		await client.close();
		await server.close();
	});
});
