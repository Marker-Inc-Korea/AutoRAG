import type { AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import { Type } from "typebox";
import type { MinSyncVectorMethod } from "../minsync/method.ts";
import { isMinSyncUnindexedError, type LocalIndexReadiness } from "../mirror/readiness.ts";
import { resultContextSuffix } from "../retrieval/chunk-location.ts";
import { EvidenceLedger } from "./evidence-ledger.ts";
import { LIGHTFIND_SEARCH_TOOL_NAME } from "./lightfind-search-tool.ts";
import { type RecordCutToolOptions, registerAndRender } from "./result-render.ts";
import { type SearchDocumentRetrievalTraceResult, toRetrievalTraceResults } from "./search-documents.ts";

export const SEARCH_MINSYNC_DOCUMENTS_TOOL_NAME = "semantic_search_local_docs";

export class LocalIndexNotReadyError extends Error {
	readonly code = "local-index-not-ready" as const;

	constructor(message: string) {
		super(message);
		this.name = "LocalIndexNotReadyError";
	}
}

const LOCAL_INDEX_NOT_READY_GUIDANCE = `Local document index is not ready yet (parsed mirrors are empty or initial indexing has not completed). Do NOT conclude files are missing — use \`grep\` for text search and \`${LIGHTFIND_SEARCH_TOOL_NAME}\` to locate candidate files by name/extension, then call \`read\` on candidate documents.`;

const LOCAL_INDEX_PARTIAL_GUIDANCE = `[Note: Local document index is still building (partial coverage). Also check with \`grep\` and \`${LIGHTFIND_SEARCH_TOOL_NAME}\` before concluding no other local files match.]`;

const searchMinSyncSchema = Type.Object({
	query: Type.String({
		description: "Semantic query to search parsed document mirrors with MinSync vector retrieval.",
	}),
	topK: Type.Optional(
		Type.Integer({ description: "Maximum number of MinSync semantic chunks to return. Defaults to 50." }),
	),
	scope: Type.Optional(Type.String({ description: "Optional opaque virtual-path scope, e.g. /docs or /docs/**." })),
});

export interface SearchMinSyncDocumentsDetails {
	readonly method: "semantic_search_local_docs";
	readonly resultCount: number;
	readonly sources: readonly string[];
	readonly localIndexStatus?: LocalIndexReadiness;
	readonly results?: readonly SearchDocumentRetrievalTraceResult[];
}

export interface SearchMinSyncToolOptions extends RecordCutToolOptions {
	readonly localIndexReadiness?: () => LocalIndexReadiness;
}

export function createSearchMinSyncDocumentsTool(
	getMethod: () => MinSyncVectorMethod,
	resolveScope: (scope: string | undefined) => string | undefined = (scope) => scope,
	ledger: EvidenceLedger = new EvidenceLedger(),
	options: SearchMinSyncToolOptions = {},
): AgentTool<typeof searchMinSyncSchema, SearchMinSyncDocumentsDetails> {
	return {
		name: SEARCH_MINSYNC_DOCUMENTS_TOOL_NAME,
		label: "Search MinSync Documents",
		description: `Search parsed document mirrors with MinSync semantic vector retrieval. Use for conceptual and meaning-based search. If the local index is not built yet, this tool reports local-index-not-ready and you should switch to \`grep\` and \`${LIGHTFIND_SEARCH_TOOL_NAME}\` (plus \`read\` on candidate files).`,
		parameters: searchMinSyncSchema,
		async execute(_toolCallId, params, signal): Promise<AgentToolResult<SearchMinSyncDocumentsDetails>> {
			if (params.query.trim().length === 0) {
				return {
					content: [{ type: "text", text: "MinSync query was empty; no documents searched." }],
					details: { method: "semantic_search_local_docs", resultCount: 0, sources: [] },
				};
			}
			const scope = resolveScope(params.scope);
			const readiness = options.localIndexReadiness?.();
			if (readiness === "empty") {
				throw new LocalIndexNotReadyError(LOCAL_INDEX_NOT_READY_GUIDANCE);
			}
			let results: Awaited<ReturnType<MinSyncVectorMethod["retrieve"]>>;
			try {
				results = await getMethod().retrieve(params.query, {
					topK: params.topK,
					scope,
					...(signal === undefined ? {} : { signal }),
				});
			} catch (error) {
				if (isMinSyncUnindexedError(error)) {
					throw new LocalIndexNotReadyError(LOCAL_INDEX_NOT_READY_GUIDANCE);
				}
				throw error;
			}
			const { text } = registerAndRender(
				ledger,
				SEARCH_MINSYNC_DOCUMENTS_TOOL_NAME,
				params.query,
				results,
				(result) =>
					`${result.source} score=${result.score.toFixed(4)}${resultContextSuffix(result.metadata)}${options.versionBadge?.(result.source) ?? ""}`,
				options.recordCut,
			);
			const partialSuffix = readiness === "partial" ? `\n\n${LOCAL_INDEX_PARTIAL_GUIDANCE}` : "";
			return {
				content: [
					{
						type: "text",
						text:
							results.length === 0
								? `No MinSync results.${partialSuffix}`
								: `MinSync results (cite evidence by its [eN] id):\n\n${text}${partialSuffix}`,
					},
				],
				details: {
					method: "semantic_search_local_docs",
					resultCount: results.length,
					sources: [...new Set(results.map((result) => result.source))],
					...(readiness !== undefined ? { localIndexStatus: readiness } : {}),
					results: toRetrievalTraceResults(results),
				},
			};
		},
	};
}
