import { resolve } from "node:path";
import { McpServer } from "@modelcontextprotocol/server";
import { z } from "zod";
import type { RefreshMethod } from "../agent/agent.ts";
import { DecisionModelUnavailableError } from "../agent/decision-model-check.ts";
import type { QueryRoute } from "../agent/query-routing.ts";
import {
	DEFAULT_ROUTE_MODE,
	parseRouteMode,
	ROUTE_MODES,
	type RouteMode,
	routeOverrideForMode,
} from "../agent/route-mode.ts";
import type { SearchDocumentsResponse } from "../agent/search-documents.ts";
import { evidenceFor } from "../cli/commands/evidence.ts";
import { validateReport } from "../cli/commands/report.ts";
import { refreshOk } from "../cli/output.ts";
import { readPackageVersion } from "../cli/version.ts";
import type { ConvertAndRelateResult } from "../convert/index.ts";
import type { AutoRAGLite } from "../core.ts";
import { datasourceSearchToolName } from "../datasource/tool-naming.ts";
import { type DupeyScanResult, scanWithDupey } from "../dupey/index.ts";
import {
	filterFileNameSearchMatches,
	resolveConfiguredFileSearchRoot,
	searchFileNames,
} from "../filesystem/name-search.ts";
import type { LightFindBackend } from "../lightfind/index.ts";
import { createElicitationSendApprover, type SendApprover } from "../messaging/approvers.ts";
import { isParsedRefreshComplete } from "../mirror/paths.ts";
import { redactValue, secretRedactionEnabled } from "../privacy/index.ts";
import { RetrievalSelectionError } from "../retrieval/index.ts";
import { parseTimeWindow, TimeWindowError } from "../retrieval/time-window.ts";
import { CODE_TOOL_INSTRUCTIONS, CODE_TOOL_NAME, captureCallableTools, registerCodeTool } from "./code-tool.ts";
import {
	buildCandidateFiles,
	buildMcpInstructions,
	DEFAULT_MCP_GREP_LIMIT,
	DEFAULT_MCP_GREP_MAX_PER_FILE,
	DEFAULT_MCP_READ_LIMIT,
	DEFAULT_MCP_SEARCH_TOP_K,
	DEFAULT_MCP_SNIPPET_CHARS,
	executeMcpGrep,
	executeMcpRead,
	resolveSearchScope,
	truncateSnippet,
} from "./mirror-tools.ts";
import { describeContract, PATH_RULE } from "./tool-contracts.ts";

const windowFields = {
	since: z
		.string()
		.optional()
		.describe(
			"ISO-8601 lower bound, inclusive; a date-only value is local midnight. Only evidence dated at or after it.",
		),
	until: z
		.string()
		.optional()
		.describe(
			"ISO-8601 upper bound, EXCLUSIVE; a date-only value is local midnight. 'All of September' is since 2026-09-01, until 2026-10-01.",
		),
};

const datasourceSearchInput = z.strictObject({
	query: z.string().trim().min(1),
	topK: z.number().int().positive().max(100).optional(),
	scope: z.string().trim().min(1).optional(),
	...windowFields,
});

const emptyInput = z.strictObject({});
const objectOutput = z.looseObject({});

const searchInput = z
	.strictObject({
		query: z
			.string()
			.trim()
			.min(1)
			.describe("Semantic and keyword query describing the topic, entity, or fact to find."),
		topK: z
			.number()
			.int()
			.positive()
			.max(100)
			.optional()
			.describe(`Maximum ranked chunks to return (default ${DEFAULT_MCP_SEARCH_TOP_K}).`),
		scope: z
			.string()
			.trim()
			.min(1)
			.optional()
			.describe(
				"Optional path/folder/file scope (absolute path, search-root-relative path, unique filename, or virtual datasource scope like '/kakao/default'). Prefer autorag.grep/autorag.read once a specific file is known.",
			),
		...windowFields,
		strict: z.boolean().optional(),
		datasourceIds: z
			.array(z.string().trim().min(1))
			.optional()
			.describe(
				"Specific datasource IDs to restrict to. Omit to search all local files and configured datasources (do not pass an empty array).",
			),
		methods: z.array(z.string().trim().min(1)).optional(),
		local: z.boolean().optional(),
		includeFullContent: z
			.boolean()
			.optional()
			.describe(
				`When false (default), chunk content is clipped to compact ${DEFAULT_MCP_SNIPPET_CHARS}-char snippets alongside ranked candidateFiles. Pass true only when full raw chunk text is required.`,
			),
	})
	.strict();

const grepInput = z
	.strictObject({
		pattern: z
			.string()
			.min(1)
			.describe("Regex or literal search pattern to match inside pre-parsed document mirrors."),
		path: z
			.string()
			.trim()
			.min(1)
			.optional()
			.describe(
				"Optional file or folder to narrow search (absolute path, path relative to a configured search root, or unique filename). Omit to search all indexed parsed mirrors.",
			),
		glob: z
			.string()
			.trim()
			.min(1)
			.optional()
			.describe("Optional filename glob filter (e.g. '*.pdf', '*3M*', 'financebench/*')."),
		ignoreCase: z.boolean().optional().describe("Case-insensitive matching (recommended for prose/financial terms)."),
		literal: z.boolean().optional().describe("Treat pattern as a fixed literal string instead of a regex."),
		context: z
			.number()
			.int()
			.min(0)
			.max(20)
			.optional()
			.describe("Number of surrounding lines to show before and after each match (0-20)."),
		limit: z
			.number()
			.int()
			.positive()
			.max(200)
			.optional()
			.describe(`Maximum matching lines to return across all files (default ${DEFAULT_MCP_GREP_LIMIT}).`),
		maxMatchesPerFile: z
			.number()
			.int()
			.positive()
			.max(50)
			.optional()
			.describe(`Maximum matches per file (default ${DEFAULT_MCP_GREP_MAX_PER_FILE}).`),
	})
	.strict();

const readInput = z
	.strictObject({
		path: z
			.string()
			.trim()
			.min(1)
			.describe(
				"File path to read (absolute path, path relative to a configured search root, or unique filename). Reads AutoRAG's pre-parsed markdown mirror for PDF/Office/HWP/EML documents.",
			),
		offset: z
			.number()
			.int()
			.positive()
			.optional()
			.describe("1-based starting line number (matches L# line numbers returned by autorag.grep; default 1)."),
		limit: z
			.number()
			.int()
			.positive()
			.max(500)
			.optional()
			.describe(
				`Maximum number of lines to return (default ${DEFAULT_MCP_READ_LIMIT}, max 500; also capped at 24 KB).`,
			),
		visual: z
			.boolean()
			.optional()
			.describe("When true, read the Stage-2 visual/OCR extraction mirror if one exists."),
	})
	.strict();

const askInput = z
	.strictObject({
		query: z.string().trim().min(1),
		mode: z
			.string()
			.trim()
			.min(1)
			.optional()
			.describe(
				"Route mode: 'auto' (default, Jev decides), 'local' (search & summarize), 'organize' (file operations), 'extra' (direct answer/tool task), or 'config' (AutoRAG settings/automations). Aliases: find, search, summarize, explore, direct, automate.",
			),
		topK: z.number().int().positive().max(100).optional(),
		scope: z.string().trim().min(1).optional(),
		...windowFields,
	})
	.strict();

const fileSearchInput = z
	.strictObject({
		query: z.string(),
		root: z.string().trim().min(1).optional(),
		matchPath: z.boolean().optional(),
		matchCase: z.boolean().optional(),
		kind: z.enum(["files", "folders"]).optional(),
		maxResults: z.number().int().positive().max(1000).optional(),
		offset: z.number().int().nonnegative().optional(),
	})
	.strict();

const refreshInput = z
	.strictObject({
		force: z.boolean().optional(),
		methods: z
			.array(z.enum(["parsed", "minsync", "datasources", "lightfind"]))
			.min(1)
			.optional(),
		progressive: z.boolean().optional(),
		stage1Only: z.boolean().optional(),
		tier: z.enum(["bm25-only", "sparse+bm25", "full"]).optional(),
	})
	.strict();

const datasourceGetInput = z.strictObject({ datasourceId: z.string().trim().min(1) });
const reportInput = z.strictObject({
	query: z.string().trim().min(1),
	report: z.unknown(),
});
const evidenceInput = z.strictObject({
	sessionId: z.string().trim().min(1),
	resultNumber: z.number().int().positive().optional(),
});

const convertInput = z.strictObject({
	inputs: z.array(z.string().trim().min(1)).min(1).max(500),
	to: z.string().trim().min(1),
	outputDir: z.string().trim().min(1).optional(),
	recursive: z.boolean().optional(),
	quality: z.number().int().min(1).max(100).optional(),
	keepDates: z.boolean().optional(),
});
const convertFormatsInput = z.strictObject({ from: z.string().trim().min(1).optional() });

const MAX_CONVERT_FILES = 200;

interface ExactDuplicateGroup {
	readonly hash: string;
	readonly files: readonly string[];
}

function exactGroupsFromScan(scan: DupeyScanResult): ExactDuplicateGroup[] {
	const groups = new Map<string, string[]>();
	for (const file of scan.files) {
		if (typeof file.content_hash !== "string" || file.content_hash.length === 0) continue;
		const files = groups.get(file.content_hash) ?? [];
		files.push(file.path);
		groups.set(file.content_hash, files);
	}
	return [...groups.entries()]
		.filter(([, files]) => files.length > 1)
		.map(([hash, files]) => ({ hash, files: [...files].sort() }));
}

export interface AutoRAGMcpAskRequest {
	readonly query: string;
	readonly mode: RouteMode;
	readonly routeOverride?: QueryRoute;
	readonly topK?: number;
	readonly scope?: string;
	readonly since?: number;
	readonly until?: number;
	readonly signal?: AbortSignal;
	readonly approveSend?: SendApprover;
}

export type AutoRAGMcpAskHandler = (request: AutoRAGMcpAskRequest) => Promise<SearchDocumentsResponse>;

export interface AutoRAGMcpServerOptions {
	readonly readOnly?: boolean;
	readonly tools?: readonly string[];
	readonly platform?: NodeJS.Platform;
	readonly ask?: AutoRAGMcpAskHandler;
	readonly code?: boolean;
}

function jsonResult<T extends object>(value: T, isError = false) {
	const out = secretRedactionEnabled(process.env, "mcp") ? redactValue(value) : value;
	return {
		content: [{ type: "text" as const, text: JSON.stringify(out) }],
		structuredContent: out,
		...(isError ? { isError: true } : {}),
	};
}

function windowOrError(
	input: { readonly since?: string | undefined; readonly until?: string | undefined },
	extra: Record<string, unknown>,
):
	| { readonly ok: true; readonly window: { readonly since?: number; readonly until?: number } }
	| { readonly ok: false; readonly error: ReturnType<typeof toolError> } {
	try {
		return { ok: true, window: parseTimeWindow(input) ?? {} };
	} catch (error) {
		if (!(error instanceof TimeWindowError)) throw error;
		return { ok: false, error: toolError("invalid-time-window", error.message, extra) };
	}
}

function toolError(code: string, message: string, extra: Record<string, unknown> = {}) {
	return jsonResult({ ok: false, errorCode: code, message, ...extra }, true);
}

const DIAGNOSTIC_EXAMPLES_PER_CODE = 3;

interface DiagnosticLike {
	readonly code: string;
	readonly severity: string;
	readonly message: string;
	readonly source?: string;
	readonly reason?: string;
}

export function capDiagnostics<T extends DiagnosticLike>(diagnostics: readonly T[]): (T | DiagnosticLike)[] {
	const byCode = new Map<string, T[]>();
	for (const entry of diagnostics) {
		const list = byCode.get(entry.code);
		if (list === undefined) byCode.set(entry.code, [entry]);
		else list.push(entry);
	}
	const out: (T | DiagnosticLike)[] = [];
	for (const [code, entries] of byCode) {
		out.push(...entries.slice(0, DIAGNOSTIC_EXAMPLES_PER_CODE));
		const rest = entries.slice(DIAGNOSTIC_EXAMPLES_PER_CODE);
		if (rest.length === 0) continue;
		const reasons = new Map<string, number>();
		for (const entry of rest) {
			const key = entry.reason ?? "unspecified";
			reasons.set(key, (reasons.get(key) ?? 0) + 1);
		}
		const split = [...reasons].map(([reason, count]) => `${reason}: ${count}`).join(", ");
		const severity = entries.some((entry) => entry.severity === "error")
			? "error"
			: entries.some((entry) => entry.severity === "warning")
				? "warning"
				: "info";
		out.push({
			code,
			severity,
			message: `${rest.length} more ${code} entries omitted (${split}); the first ${DIAGNOSTIC_EXAMPLES_PER_CODE} are shown above.`,
		});
	}
	return out;
}

function convertResult(details: ConvertAndRelateResult) {
	const { result, links } = details;
	const files = result.files.slice(0, MAX_CONVERT_FILES).map((file) => ({
		source: file.source,
		state: file.state,
		outputs: file.outputs,
		...(file.error !== undefined ? { error: file.error } : {}),
		...(file.notice !== undefined ? { notice: file.notice } : {}),
	}));
	const body = {
		target: result.target,
		converted: result.converted,
		skipped: result.skipped,
		failed: result.failed,
		files,
		...(result.files.length > files.length ? { omittedFiles: result.files.length - files.length } : {}),
		links,
	};
	return result.converted === 0 && result.failed > 0
		? toolError("convert-failed", "No file was converted.", body)
		: jsonResult({ ok: true, ...body });
}

function isToolEnabled(name: string, options: AutoRAGMcpServerOptions): boolean {
	return options.tools === undefined || options.tools.includes(name);
}

function readMcpPackageVersion(): string {
	return readPackageVersion("0.0.0-dev");
}

function escapeLightFindRegexLiteral(value: string): string {
	let escaped = "";
	for (const character of value) {
		if ("\\^$.*+?()[]{}|".includes(character)) escaped += "\\";
		escaped += character;
	}
	return escaped;
}

async function searchConfiguredFileNames(
	lite: AutoRAGLite,
	request: {
		readonly query: string;
		readonly root?: string;
		readonly matchPath?: boolean;
		readonly matchCase?: boolean;
		readonly kind?: "files" | "folders";
		readonly maxResults?: number;
		readonly offset?: number;
	},
	platform: NodeJS.Platform,
): Promise<object> {
	const scopedRoot =
		request.root === undefined
			? undefined
			: await resolveConfiguredFileSearchRoot(lite.config.searchPaths, request.root);
	if (request.root !== undefined && scopedRoot === undefined) {
		return {
			ok: true,
			backend: "lightfind",
			results: [],
			truncated: false,
			diagnostics: [
				{
					code: "root-out-of-scope",
					severity: "warning",
					source: request.root,
					message: "The requested search root is not inside any configured search root.",
				},
			],
		};
	}
	if (platform === "darwin" || platform === "linux" || platform === "win32") {
		const maxResults = Math.min(request.maxResults ?? 100, 1000);
		const requestedEnd = (request.offset ?? 0) + maxResults + 1;
		const filtered: { path: string; type: "file" | "folder" }[] = [];
		let providerOffset = 0;
		let providerHasMore = true;
		let backend: LightFindBackend = "lightfind";
		let note: string | undefined;
		while (providerHasMore && filtered.length < requestedEnd) {
			const result = await lite.searchLightfind({
				...request,
				query: escapeLightFindRegexLiteral(request.query),
				regex: true,
				path: scopedRoot,
				offset: providerOffset,
				maxResults: maxResults + 1,
			});
			if (!result.ok && result.reason === "unsupported-platform" && providerOffset === 0) {
				const walked = await searchFileNames(lite.config.searchPaths, request, lite.config.excludePaths ?? []);
				return {
					...walked,
					backend: "walk",
					diagnostics: [
						...walked.diagnostics,
						{ code: "lightfind-unavailable", severity: "warning", source: "lightfind", message: result.message },
					],
				};
			}
			if (!result.ok) return { ...result, errorCode: result.reason, backend: "lightfind" };
			backend = result.backend;
			note = result.note;
			const batch = result.results.map(({ path, type }) => ({ path, type }));
			const allowed = await filterFileNameSearchMatches(
				scopedRoot === undefined ? lite.config.searchPaths : [scopedRoot],
				batch,
				lite.config.excludePaths ?? [],
			);
			filtered.push(...allowed);
			providerOffset += batch.length;
			providerHasMore = batch.length === Math.min(maxResults + 1, 1000);
			if (batch.length === 0) break;
		}
		const offset = request.offset ?? 0;
		return {
			ok: true,
			backend,
			results: filtered.slice(offset, offset + maxResults),
			truncated: filtered.length > offset + maxResults || providerHasMore,
			diagnostics:
				note === undefined
					? []
					: [{ code: "lightfind-degraded", severity: "warning", source: "lightfind", message: note }],
		};
	}

	return searchFileNames(lite.config.searchPaths, request, lite.config.excludePaths ?? []);
}

function withContract(name: string): string {
	const contract = describeContract(name);
	return contract === undefined ? "" : `\n\n${contract} ${PATH_RULE}`;
}

const ASK_TOOL_INSTRUCTIONS =
	"Optional agent mode (no server reload required): call `autorag.ask` directly whenever you want the full AutoRAG librarian agent to handle multi-step retrieval, verification, organization, or configuration (`mode='auto'|'local'|'organize'|'extra'|'config'`).";

export function createAutoRAGMcpServer(lite: AutoRAGLite, options: AutoRAGMcpServerOptions = {}): McpServer {
	const codeEnabled = options.code !== false && isToolEnabled(CODE_TOOL_NAME, options);
	const askEnabled = options.ask !== undefined && isToolEnabled("autorag.ask", options);
	const baseInstructions = buildMcpInstructions({
		hasSearch: isToolEnabled("autorag.search", options),
		hasSearchFiles: isToolEnabled("autorag.search.files", options),
		hasGrep: isToolEnabled("autorag.grep", options),
		hasRead: isToolEnabled("autorag.read", options),
	});
	const instructionParts = [
		codeEnabled ? CODE_TOOL_INSTRUCTIONS : undefined,
		askEnabled ? ASK_TOOL_INSTRUCTIONS : undefined,
		baseInstructions,
	].filter((part): part is string => part !== undefined);
	const instructions = instructionParts.length > 0 ? instructionParts.join("\n\n") : undefined;
	const server = new McpServer(
		{ name: "autorag-lite", version: readMcpPackageVersion() },
		instructions === undefined ? undefined : { instructions },
	);
	const codeRecorder = codeEnabled ? captureCallableTools(server) : undefined;
	const readOnly = options.readOnly === true;
	const platform = options.platform ?? process.platform;

	if (isToolEnabled("autorag.status", options)) {
		server.registerTool(
			"autorag.status",
			{
				title: "AutoRAG Index Status",
				description: "Return AutoRAG Lite index freshness and health without modifying the corpus.",
				inputSchema: emptyInput,
				outputSchema: objectOutput,
				annotations: { readOnlyHint: true, destructiveHint: false, openWorldHint: false },
			},
			async () => {
				const status = await lite.getRefreshStatus();
				return jsonResult({ ...status, diagnostics: capDiagnostics(status.diagnostics) });
			},
		);
	}

	if (isToolEnabled("autorag.search", options)) {
		server.registerTool(
			"autorag.search",
			{
				title: "Search AutoRAG Lite Corpus",
				description:
					"Hybrid semantic + keyword search across indexed local documents and datasources. Returns a ranked, deduplicated `candidateFiles` list plus compact chunk snippets (pass `includeFullContent: true` for full chunks). Inspect `candidateFiles` first, then follow up with `autorag.grep` and `autorag.read` on the exact target file(s) to verify complete tables, numbers, and clauses." +
					(codeEnabled
						? " When the task needs several searches or reads, batch them in one autorag.code script instead."
						: "") +
					withContract("autorag.search"),
				inputSchema: searchInput,
				outputSchema: objectOutput,
				annotations: { readOnlyHint: true, destructiveHint: false, openWorldHint: false },
			},
			async ({ query, topK, scope, since, until, strict, datasourceIds, methods, local, includeFullContent }) => {
				const window = windowOrError({ since, until }, { query });
				if (!window.ok) return window.error;
				const statusPromise = lite.getRefreshStatus();
				const readyAtStart = isParsedRefreshComplete(lite.config.workspacePath);
				const runSearch = async () => {
					try {
						const effectiveTopK = topK ?? DEFAULT_MCP_SEARCH_TOP_K;
						const resolvedScope = resolveSearchScope(
							scope,
							lite.config.workspacePath,
							lite.config.searchPaths,
							lite.config.excludePaths ?? [],
						);
						const retrieved = await lite.searchSelected(
							query,
							{ datasourceIds, methods, local },
							{ topK: effectiveTopK, scope: resolvedScope, ...window.window },
						);
						return { ok: true as const, retrieved };
					} catch (error) {
						return { ok: false as const, error };
					}
				};
				const outcome = readyAtStart && strict !== true ? runSearch() : undefined;
				const status = await statusPromise;
				if (!isParsedRefreshComplete(lite.config.workspacePath)) {
					return toolError(
						"index-not-ready",
						"Index has not been refreshed. Call autorag.refresh before searching.",
						{
							action: "autorag.refresh",
							query,
						},
					);
				}
				if (strict === true && status.stale) {
					return toolError(
						"stale-index",
						"The configured corpus is stale and strict search forbids answering from it.",
						{
							action: "autorag.refresh",
							query,
						},
					);
				}
				const settled = await (outcome ?? runSearch());
				try {
					if (!settled.ok) throw settled.error;
					const retrieved = settled.retrieved;
					const candidateFiles = buildCandidateFiles(retrieved.results);
					const fullContent = includeFullContent === true;
					return jsonResult({
						ok: true,
						query,
						stale: status.stale,
						selection: { datasourceIds, methods, local },
						candidateFiles,
						results: retrieved.results.map((result, index) => {
							const snippet = fullContent
								? { text: result.content, truncated: false }
								: truncateSnippet(result.content, DEFAULT_MCP_SNIPPET_CHARS);
							return {
								number: index + 1,
								source: result.source,
								method: typeof result.metadata.method === "string" ? result.metadata.method : "unknown",
								score: result.score,
								metadata: result.metadata,
								content: snippet.text,
								...(snippet.truncated ? { truncated: true } : {}),
							};
						}),
						unsearched: retrieved.unsearched,
						...(retrieved.window === undefined ? {} : { window: retrieved.window }),
						diagnostics: capDiagnostics([...status.diagnostics, ...retrieved.diagnostics]),
					});
				} catch (error) {
					return toolError(
						error instanceof RetrievalSelectionError ? "invalid-selection" : "search-failed",
						error instanceof Error ? error.message : String(error),
						{ retryable: !(error instanceof RetrievalSelectionError) },
					);
				}
			},
		);
	}

	if (isToolEnabled("autorag.grep", options)) {
		server.registerTool(
			"autorag.grep",
			{
				title: "Grep Parsed Document Mirrors",
				description:
					"Fast exact or regex ripgrep search directly over AutoRAG's pre-parsed markdown mirrors (PDF, DOCX, XLSX, PPTX, HWP/HWPX, EML, visual OCR mirrors, and text files) in milliseconds — avoiding Bash pdftotext/Python or raw PDF reads. Returns original file paths, `L#` line numbers, and page/section locations ready to pass to `autorag.read`." +
					withContract("autorag.grep"),
				inputSchema: grepInput,
				outputSchema: objectOutput,
				annotations: { readOnlyHint: true, destructiveHint: false, openWorldHint: false },
			},
			async ({ pattern, path, glob, ignoreCase, literal, context, limit, maxMatchesPerFile }, ctx) => {
				const statusPromise = lite.getRefreshStatus();
				const readyAtStart = isParsedRefreshComplete(lite.config.workspacePath);
				const runGrep = () =>
					executeMcpGrep(
						lite,
						{ pattern, path, glob, ignoreCase, literal, context, limit, maxMatchesPerFile },
						ctx.mcpReq.signal,
					).then(
						(response) => ({ ok: true as const, response }),
						(error: unknown) => ({ ok: false as const, error }),
					);
				const outcome = readyAtStart ? runGrep() : undefined;
				const status = await statusPromise;
				if (!isParsedRefreshComplete(lite.config.workspacePath)) {
					return toolError(
						"index-not-ready",
						"Index has not been refreshed. Call autorag.refresh before grepping parsed mirrors.",
						{ action: "autorag.refresh", pattern },
					);
				}
				const settled = await (outcome ?? runGrep());
				try {
					if (!settled.ok) throw settled.error;
					const response = settled.response;
					if (!response.ok) {
						return toolError(response.errorCode, response.message, response.extra ?? {});
					}
					return jsonResult({
						...response,
						stale: status.stale,
						diagnostics: capDiagnostics(status.diagnostics),
					});
				} catch (error) {
					return toolError("grep-failed", error instanceof Error ? error.message : String(error), {
						retryable: true,
					});
				}
			},
		);
	}

	if (isToolEnabled("autorag.read", options)) {
		server.registerTool(
			"autorag.read",
			{
				title: "Read Parsed Document Mirror",
				description:
					"Read line slices from AutoRAG's pre-parsed markdown mirror for PDF, DOCX, XLSX, PPTX, HWP/HWPX, EML, and indexed text files (or plain UTF-8 text files inside configured roots) with page/section locations and `L#` line numbers matching `autorag.grep`. Use `offset` and `limit` to inspect complete tables, clauses, or sections cleanly without reading raw PDF binaries." +
					withContract("autorag.read"),
				inputSchema: readInput,
				outputSchema: objectOutput,
				annotations: { readOnlyHint: true, destructiveHint: false, openWorldHint: false },
			},
			async ({ path, offset, limit, visual }) => {
				try {
					const response = executeMcpRead(lite, { path, offset, limit, visual });
					if (!response.ok) {
						return toolError(response.errorCode, response.message, response.extra ?? {});
					}
					return jsonResult(response);
				} catch (error) {
					return toolError("read-failed", error instanceof Error ? error.message : String(error), {
						retryable: true,
					});
				}
			},
		);
	}

	const integratedDatasourceIds = new Set<string>();
	try {
		for (const method of lite.getRetrievalEngine().getMethodRegistry().list()) {
			const datasourceId = method.describe().datasourceId;
			if (datasourceId !== undefined) integratedDatasourceIds.add(datasourceId);
		}
	} catch {
		for (const entry of lite.listDatasources()) integratedDatasourceIds.add(entry.datasourceId);
	}
	for (const entry of lite.listDatasources()) {
		if (!integratedDatasourceIds.has(entry.datasourceId)) continue;
		const toolName = `autorag.${datasourceSearchToolName(entry.datasourceId)}`;
		if (!isToolEnabled(toolName, options)) continue;
		server.registerTool(
			toolName,
			{
				title: `Search ${entry.name}`,
				description:
					`Search only the integrated ${entry.name} datasource (${entry.datasourceId}): ${entry.description}. ` +
					"The datasource is server-configured; query, topK, scope, and since/until only narrow the search.",
				inputSchema: datasourceSearchInput,
				outputSchema: objectOutput,
				annotations: { readOnlyHint: true, destructiveHint: false, openWorldHint: false },
			},
			async ({ query, topK, scope, since, until }) => {
				const window = windowOrError({ since, until }, { query, datasourceId: entry.datasourceId });
				if (!window.ok) return window.error;
				const statusPromise = lite.getRefreshStatus();
				const readyAtStart = isParsedRefreshComplete(lite.config.workspacePath);
				const runSearch = () =>
					lite
						.searchSelected(
							query,
							{ datasourceIds: [entry.datasourceId], local: false },
							{ topK, scope, rerank: false, ...window.window },
						)
						.then(
							(retrieved) => ({ ok: true as const, retrieved }),
							(error: unknown) => ({ ok: false as const, error }),
						);
				const outcome = readyAtStart ? runSearch() : undefined;
				const status = await statusPromise;
				if (!isParsedRefreshComplete(lite.config.workspacePath)) {
					return toolError(
						"index-not-ready",
						"Index has not been refreshed. Call autorag.refresh before searching.",
						{
							action: "autorag.refresh",
							query,
							datasourceId: entry.datasourceId,
						},
					);
				}
				const settled = await (outcome ?? runSearch());
				try {
					if (!settled.ok) throw settled.error;
					const retrieved = settled.retrieved;
					return jsonResult({
						ok: true,
						query,
						datasourceId: entry.datasourceId,
						stale: status.stale,
						results: retrieved.results.map((result, index) => ({
							number: index + 1,
							source: result.source,
							method: typeof result.metadata.method === "string" ? result.metadata.method : "unknown",
							score: result.score,
							metadata: result.metadata,
							content: result.content,
						})),
						unsearched: retrieved.unsearched,
						...(retrieved.window === undefined ? {} : { window: retrieved.window }),
						diagnostics: capDiagnostics([...status.diagnostics, ...retrieved.diagnostics]),
					});
				} catch (error) {
					return toolError(
						error instanceof RetrievalSelectionError ? "invalid-selection" : "search-failed",
						error instanceof Error ? error.message : String(error),
						{ datasourceId: entry.datasourceId, retryable: !(error instanceof RetrievalSelectionError) },
					);
				}
			},
		);
	}

	if (isToolEnabled("autorag.duplicates", options)) {
		server.registerTool(
			"autorag.duplicates",
			{
				title: "Scan Duplicate Documents",
				description:
					"Scan configured search roots with Dupey for exact duplicate files and near-duplicate document families. Review results before moving or deleting anything.",
				inputSchema: emptyInput,
				outputSchema: objectOutput,
				annotations: { readOnlyHint: true, destructiveHint: false, openWorldHint: false },
			},
			async () => {
				try {
					if (lite.config.dupey?.enabled === false) {
						return toolError("duplicates-disabled", "Dupey duplicate scanning is disabled by configuration.");
					}
					const configuredDupey = lite.config.dupey as
						| (NonNullable<AutoRAGLite["config"]["dupey"]> & {
								readonly run?: (args: readonly string[]) => Promise<string>;
						  })
						| undefined;
					const dupeyOptions =
						configuredDupey === undefined
							? {}
							: {
									...(configuredDupey.binaryPath !== undefined
										? { executable: configuredDupey.binaryPath }
										: {}),
									...(configuredDupey.timeoutMs !== undefined ? { timeoutMs: configuredDupey.timeoutMs } : {}),
									...(configuredDupey.run !== undefined ? { run: configuredDupey.run } : {}),
								};
					const roots = lite.config.searchPaths.map((path: string) => resolve(path));
					const scans = await Promise.all(roots.map((root: string) => scanWithDupey(root, dupeyOptions)));
					return jsonResult({
						ok: true,
						roots,
						exactGroups: scans.flatMap(exactGroupsFromScan),
						families: scans.flatMap((scan) => scan.families),
						extractionErrors: scans.flatMap((scan) => scan.errors),
						action: "review",
					});
				} catch (error) {
					return toolError("duplicates-failed", error instanceof Error ? error.message : String(error), {
						retryable: true,
					});
				}
			},
		);
	}

	if (isToolEnabled("autorag.search.files", options)) {
		server.registerTool(
			"autorag.search.files",
			{
				title: "Search Configured File Names",
				description:
					"Search file and folder names under configured roots using lightfind (macOS/Windows/Linux); degrades to a bounded filesystem walk when lightfind is unavailable. Never reads file contents." +
					withContract("autorag.search.files"),
				inputSchema: fileSearchInput,
				outputSchema: objectOutput,
				annotations: { readOnlyHint: true, destructiveHint: false, openWorldHint: false },
			},
			async ({ query, root, matchPath, matchCase, kind, maxResults, offset }) => {
				const result = await searchConfiguredFileNames(
					lite,
					{ query, root, matchPath, matchCase, kind, maxResults, offset },
					platform,
				);
				return jsonResult(result, Reflect.get(result, "ok") === false);
			},
		);
	}

	if (isToolEnabled("autorag.datasources.list", options)) {
		server.registerTool(
			"autorag.datasources.list",
			{
				title: "List Configured Datasources",
				description:
					"List the datasources connected under the server's configuration." +
					withContract("autorag.datasources.list"),
				inputSchema: emptyInput,
				outputSchema: objectOutput,
				annotations: { readOnlyHint: true, destructiveHint: false, openWorldHint: false },
			},
			async () => jsonResult({ ok: true, datasources: lite.listDatasources() }),
		);
	}

	if (isToolEnabled("autorag.datasources.get", options)) {
		server.registerTool(
			"autorag.datasources.get",
			{
				title: "Get Configured Datasource",
				description:
					"Return one configured datasource descriptor without credentials or private configuration metadata.",
				inputSchema: datasourceGetInput,
				outputSchema: objectOutput,
				annotations: { readOnlyHint: true, destructiveHint: false, openWorldHint: false },
			},
			async ({ datasourceId }) => {
				const datasource = lite.listDatasources().find((entry) => entry.datasourceId === datasourceId);
				return datasource === undefined
					? toolError("datasource-not-found", `No configured datasource named ${datasourceId}.`, { datasourceId })
					: jsonResult({ ok: true, datasource });
			},
		);
	}

	const convertEnabled = lite.config.filee?.enabled !== false;

	if (convertEnabled && !readOnly && isToolEnabled("autorag.convert", options)) {
		server.registerTool(
			"autorag.convert",
			{
				title: "Convert Files",
				description:
					"Convert local files to another format offline with Filee: documents, spreadsheets, slides, HWP/HWPX, images, e-books, archives, audio, video, data. Writes new files next to each source (or into outputDir) and never replaces an existing file: a colliding name gets a number added. Each output is compared with its source by Dupey, so the result says whether the copy would count as a duplicate. Use autorag.convert.formats when unsure what a source can become.",
				inputSchema: convertInput,
				outputSchema: objectOutput,
				annotations: { readOnlyHint: false, idempotentHint: false, destructiveHint: false, openWorldHint: false },
			},
			async ({ inputs, to, outputDir, recursive, quality, keepDates }, ctx) => {
				try {
					const details = await lite.convertFiles(
						{
							inputs,
							to,
							...(outputDir !== undefined ? { outputDir } : {}),
							...(recursive !== undefined ? { recursive } : {}),
							...(quality !== undefined ? { quality } : {}),
							...(keepDates !== undefined ? { keepDates } : {}),
						},
						ctx.mcpReq.signal,
					);
					return convertResult(details);
				} catch (error) {
					return toolError("convert-failed", error instanceof Error ? error.message : String(error));
				}
			},
		);
	}

	if (convertEnabled && isToolEnabled("autorag.convert.formats", options)) {
		server.registerTool(
			"autorag.convert.formats",
			{
				title: "List Convertible Formats",
				description:
					"List the file formats Filee knows, or what one source format (heic, docx, hwp, mkv) can be converted to, including targets that need an optional engine. Read-only.",
				inputSchema: convertFormatsInput,
				outputSchema: objectOutput,
				annotations: { readOnlyHint: true, destructiveHint: false, openWorldHint: false },
			},
			async ({ from }, ctx) => {
				try {
					const formats = await lite.listFileConversions(from, ctx.mcpReq.signal);
					return jsonResult({ ok: true, ...(from !== undefined ? { from } : {}), formats });
				} catch (error) {
					return toolError("convert-failed", error instanceof Error ? error.message : String(error));
				}
			},
		);
	}

	if (!readOnly && isToolEnabled("autorag.report", options)) {
		server.registerTool(
			"autorag.report",
			{
				title: "Persist AutoRAG Curated Report",
				description:
					"Persist an externally curated Lite search report with opaque source mappings for later evidence inspection.",
				inputSchema: reportInput,
				outputSchema: objectOutput,
				annotations: { readOnlyHint: false, idempotentHint: false, destructiveHint: false, openWorldHint: false },
			},
			async ({ query, report }) => {
				let details: ReturnType<typeof validateReport>;
				try {
					details = validateReport(report);
				} catch (error) {
					return toolError("invalid-report", error instanceof Error ? error.message : String(error));
				}
				try {
					const response = lite.recordReport(query, details);
					return jsonResult({
						ok: true,
						sessionId: response.sessionId,
						query: response.query,
						answer: response.answer,
						resultCount: response.results.length,
						results: response.results,
						...(response.diagnostics !== undefined && response.diagnostics.length > 0
							? { diagnostics: response.diagnostics }
							: {}),
					});
				} catch (error) {
					return toolError("report-failed", error instanceof Error ? error.message : String(error));
				}
			},
		);
	}

	if (isToolEnabled("autorag.evidence", options)) {
		server.registerTool(
			"autorag.evidence",
			{
				title: "Inspect AutoRAG Evidence",
				description: "Return persisted opaque sources and evidence chunks for a curated Lite report session.",
				inputSchema: evidenceInput,
				outputSchema: objectOutput,
				annotations: { readOnlyHint: true, destructiveHint: false, openWorldHint: false },
			},
			async ({ sessionId, resultNumber }) => {
				const evidence = evidenceFor(lite.getMemorySchema(), sessionId, resultNumber, {
					scope: { searchPaths: lite.config.searchPaths, excludePaths: lite.config.excludePaths ?? [] },
				});
				return evidence.results.length === 0
					? toolError("evidence-not-found", `No evidence found for session ${sessionId}.`, { sessionId })
					: jsonResult({ ok: true, ...evidence });
			},
		);
	}

	if (!readOnly && isToolEnabled("autorag.refresh", options)) {
		server.registerTool(
			"autorag.refresh",
			{
				title: "Refresh AutoRAG Lite Index",
				description: "Refresh configured AutoRAG indexes. Refreshing never modifies source documents.",
				inputSchema: refreshInput,
				outputSchema: objectOutput,
				annotations: { readOnlyHint: false, idempotentHint: true, destructiveHint: false, openWorldHint: false },
			},
			async ({ force, methods, progressive, stage1Only, tier }) => {
				try {
					const opts = {
						...(methods === undefined ? {} : { methods: methods as RefreshMethod[] }),
						...(tier === undefined ? {} : { tierOverride: tier }),
						...(progressive !== undefined ? { progressive } : tier === undefined ? { progressive: true } : {}),
						...(stage1Only === true ? { stage1Only: true } : {}),
					};
					const result = await lite.refresh(force === true, Object.keys(opts).length === 0 ? undefined : opts);
					if (!refreshOk(result)) {
						const failedSource = result.datasources?.find((source) => !source.ok);
						const message =
							result.diagnostics?.find((entry) => entry.severity === "error")?.message ??
							(result.minsync?.ok === false ? result.minsync.reason : undefined) ??
							failedSource?.message ??
							failedSource?.error ??
							failedSource?.diagnostics?.[0]?.message ??
							(result.lightfind?.ok === false && result.lightfind.reason !== "binary-missing"
								? result.lightfind.message
								: undefined) ??
							"An index failed to refresh. See the component results for details.";
						return toolError("refresh-failed", message, { ...result, retryable: true });
					}
					return jsonResult({ ok: true, ...result });
				} catch (error) {
					return toolError("refresh-failed", error instanceof Error ? error.message : String(error), {
						retryable: true,
					});
				}
			},
		);
	}

	if (options.ask !== undefined && isToolEnabled("autorag.ask", options)) {
		const askHandler = options.ask;
		server.registerTool(
			"autorag.ask",
			{
				title: "Ask AutoRAG Librarian Agent",
				description:
					"Optional agent mode (callable directly without reloading the MCP server): run the full AutoRAG librarian agent (retrieval, verification, organization, or configuration). " +
					"Defaults to mode='auto' (Jev routes automatically); pass mode='local'|'organize'|'extra'|'config' " +
					"(or aliases find/search/summarize/automate) to skip Jev routing and run that branch directly.",
				inputSchema: askInput,
				outputSchema: objectOutput,
				annotations: {
					readOnlyHint: readOnly,
					destructiveHint: false,
					openWorldHint: true,
				},
			},
			async ({ query, mode: rawMode, topK, scope, since, until }, ctx) => {
				const window = windowOrError({ since, until }, { query });
				if (!window.ok) return window.error;
				const mode = rawMode === undefined ? DEFAULT_ROUTE_MODE : parseRouteMode(rawMode);
				if (mode === undefined) {
					return toolError(
						"invalid-route-mode",
						`Unknown route mode "${rawMode}". Use one of: ${ROUTE_MODES.join(", ")}.`,
						{ query, mode: rawMode, allowedModes: [...ROUTE_MODES] },
					);
				}
				if (readOnly && (mode === "organize" || mode === "config")) {
					return toolError(
						"read-only-mode",
						`Route mode "${mode}" is disabled because the MCP server is running in read-only mode.`,
						{ query, mode },
					);
				}
				const routeOverride = routeOverrideForMode(mode);
				const sendApprover = createElicitationSendApprover(
					server.server.getClientCapabilities()?.elicitation === undefined
						? undefined
						: (params) => server.server.elicitInput({ mode: "form", ...params }, { signal: ctx.mcpReq.signal }),
				);
				try {
					const response = await askHandler({
						query,
						mode,
						...(routeOverride === undefined ? {} : { routeOverride }),
						...(topK === undefined ? {} : { topK }),
						...(scope === undefined ? {} : { scope }),
						...window.window,
						signal: ctx.mcpReq.signal,
						...(sendApprover === undefined ? {} : { approveSend: sendApprover }),
					});
					return jsonResult({
						ok: true,
						mode,
						...(routeOverride === undefined ? {} : { routeOverride }),
						sessionId: response.sessionId,
						query: response.query,
						answer: response.answer,
						results: response.results,
						searched: response.searched,
						warnings: response.warnings,
						diagnostics: capDiagnostics(response.diagnostics ?? []),
					});
				} catch (error) {
					if (error instanceof DecisionModelUnavailableError) {
						return toolError("decision-model-unavailable", error.message, {
							query,
							mode,
							reason: error.reason,
							retryable: false,
						});
					}
					return toolError("ask-failed", error instanceof Error ? error.message : String(error), {
						query,
						mode,
						retryable: true,
					});
				}
			},
		);
	}

	if (codeRecorder !== undefined) registerCodeTool(server, codeRecorder);
	return server;
}
