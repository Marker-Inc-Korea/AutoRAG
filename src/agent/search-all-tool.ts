import type { AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import { Type } from "typebox";
import type { LocalIndexReadiness } from "../mirror/readiness.ts";
import { resultContextSuffix } from "../retrieval/chunk-location.ts";
import type { RetrievalDiagnostic, RetrievalResult, RetrievalWindowReport } from "../retrieval/types.ts";
import { EvidenceLedger } from "./evidence-ledger.ts";
import { LIGHTFIND_SEARCH_TOOL_NAME } from "./lightfind-search-tool.ts";
import { type RecordCutToolOptions, registerAndRender } from "./result-render.ts";
import { type SearchDocumentRetrievalTraceResult, toRetrievalTraceResults } from "./search-documents.ts";
import { diagnosticSummary, parseToolWindow, timeWindowProperties, windowNotice } from "./time-window-tool.ts";

export const SEARCH_ALL_DOCUMENTS_TOOL_NAME = "search_all_documents";

const LOCAL_EMPTY_GUIDANCE = `Local document index is not ready yet (parsed mirrors are empty or initial indexing has not finished). Do NOT conclude local files are missing — use \`grep\` and \`${LIGHTFIND_SEARCH_TOOL_NAME}\` (then \`read\` on candidate documents).`;

const LOCAL_PARTIAL_GUIDANCE = `Local document index is still building (partial coverage). Local files may be missing from these results — also use \`grep\` and \`${LIGHTFIND_SEARCH_TOOL_NAME}\` before concluding nothing else matches.`;

const searchAllSchema = Type.Object({
	query: Type.String({ description: "Query to search across all configured retrieval methods." }),
	topK: Type.Optional(
		Type.Integer({
			description:
				"Upper bound on returned evidence. Omit it to receive every distinct chunk the methods found; set it only when you deliberately want a shorter list.",
		}),
	),
	scope: Type.Optional(Type.String({ description: "Optional opaque virtual-path scope, e.g. /docs or /docs/**." })),
	...timeWindowProperties,
});

export interface SearchAllDocumentsResult {
	readonly results: readonly RetrievalResult[];
	readonly diagnostics: readonly RetrievalDiagnostic[];
	readonly perMethodCounts?: Readonly<Record<string, number>>;
	readonly window?: RetrievalWindowReport;
}

export interface SearchAllDocumentsProvider {
	searchAllDocuments(
		query: string,
		options?: {
			readonly topK?: number;
			readonly scope?: string;
			readonly since?: number;
			readonly until?: number;
			readonly signal?: AbortSignal;
		},
	): Promise<SearchAllDocumentsResult>;
}

export interface SearchAllDocumentsDetails {
	readonly method: "search_all_documents";
	readonly resultCount: number;
	readonly sources: readonly string[];
	readonly diagnostics: readonly RetrievalDiagnostic[];
	readonly localIndexStatus?: LocalIndexReadiness;
	readonly perMethodCounts?: Readonly<Record<string, number>>;
	readonly window?: RetrievalWindowReport;
	readonly results?: readonly SearchDocumentRetrievalTraceResult[];
}

export interface SearchAllDocumentsToolOptions extends RecordCutToolOptions {
	readonly localIndexReadiness?: () => LocalIndexReadiness;
}

export function createSearchAllDocumentsTool(
	provider: SearchAllDocumentsProvider,
	ledger: EvidenceLedger = new EvidenceLedger(),
	options: SearchAllDocumentsToolOptions = {},
): AgentTool<typeof searchAllSchema, SearchAllDocumentsDetails> {
	return {
		name: SEARCH_ALL_DOCUMENTS_TOOL_NAME,
		label: "Search All Documents",
		description: `Search across all configured retrieval methods (posix, MinSync, datasources) and return every distinct chunk they found, with only pure duplicates removed. This is the exhaustive retrieval surface: one call can return many candidates, including several passages of the same document, so judge the evidence yourself rather than assuming it was pre-filtered. Authority is server-configured; tool arguments can only provide query, topK, an optional narrowing scope, and an optional since/until time window. A time window only narrows: methods that cannot date a result exclude it and are reported, never passed through as in range. If local indexing is not ready yet, switch to \`grep\` and \`${LIGHTFIND_SEARCH_TOOL_NAME}\` (plus \`read\`) for local files.`,
		parameters: searchAllSchema,
		async execute(_toolCallId, params, signal): Promise<AgentToolResult<SearchAllDocumentsDetails>> {
			const query = params.query.trim();
			if (query.length === 0) {
				return {
					content: [{ type: "text", text: "Search query was empty; no documents searched." }],
					details: { method: "search_all_documents", resultCount: 0, sources: [], diagnostics: [] },
				};
			}
			const window = parseToolWindow(params);
			const readiness = options.localIndexReadiness?.();
			const {
				results,
				diagnostics: rawDiagnostics,
				perMethodCounts,
				window: windowReport,
			} = await provider.searchAllDocuments(query, {
				topK: params.topK,
				scope: params.scope,
				...window,
				...(signal === undefined ? {} : { signal }),
			});
			const diagnostics: RetrievalDiagnostic[] =
				readiness === "empty" && !rawDiagnostics.some((d) => d.code === "local-index-not-ready")
					? [
							...rawDiagnostics,
							{
								code: "local-index-not-ready",
								severity: "warning",
								source: "minsync",
								message: LOCAL_EMPTY_GUIDANCE,
							},
						]
					: [...rawDiagnostics];
			const { text } = registerAndRender(
				ledger,
				SEARCH_ALL_DOCUMENTS_TOOL_NAME,
				query,
				results,
				(result) =>
					`${result.source} score=${result.score.toFixed(4)}${resultContextSuffix(result.metadata)}${options.versionBadge?.(result.source) ?? ""}`,
				options.recordCut,
			);
			return {
				content: [
					{ type: "text", text: withDiagnostics(text, results.length, diagnostics, windowReport, readiness) },
				],
				details: {
					method: "search_all_documents",
					resultCount: results.length,
					sources: [...new Set(results.map((result) => result.source))],
					diagnostics,
					...(readiness !== undefined ? { localIndexStatus: readiness } : {}),
					...(perMethodCounts ? { perMethodCounts } : {}),
					...(windowReport === undefined ? {} : { window: windowReport }),
					results: toRetrievalTraceResults(results),
				},
			};
		},
	};
}

function withDiagnostics(
	rows: string,
	resultCount: number,
	diagnostics: readonly RetrievalDiagnostic[],
	window: RetrievalWindowReport | undefined,
	readiness: LocalIndexReadiness | undefined,
): string {
	const notice = windowNotice(window, resultCount);
	const diagnosticText = diagnosticSummary(diagnostics, "all");
	const noticeText = notice === undefined ? "" : `\n\n${notice}`;
	const readinessNote =
		readiness === "empty"
			? `\n\n[${LOCAL_EMPTY_GUIDANCE}]`
			: readiness === "partial"
				? `\n\n[${LOCAL_PARTIAL_GUIDANCE}]`
				: "";
	if (resultCount === 0) {
		const prefix = readiness === "empty" ? "Local document search failed (local index not ready)." : "No results.";
		return `${prefix}${noticeText}${readinessNote}${diagnosticText}`;
	}
	return `Merged results (cite evidence by its [eN] id):\n\n${rows}${noticeText}${readinessNote}${diagnosticText}`;
}
