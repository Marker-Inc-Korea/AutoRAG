import type { AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import { Type } from "typebox";
import type { MinSyncVectorMethod } from "../minsync/method.ts";
import { resultContextSuffix } from "../retrieval/chunk-location.ts";
import { EvidenceLedger } from "./evidence-ledger.ts";
import { type RecordCutToolOptions, registerAndRender } from "./result-render.ts";
import { type SearchDocumentRetrievalTraceResult, toRetrievalTraceResults } from "./search-documents.ts";

export const SEARCH_MINSYNC_DOCUMENTS_TOOL_NAME = "semantic_search_local_docs";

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
	readonly results?: readonly SearchDocumentRetrievalTraceResult[];
}

export function createSearchMinSyncDocumentsTool(
	getMethod: () => MinSyncVectorMethod,
	resolveScope: (scope: string | undefined) => string | undefined = (scope) => scope,
	ledger: EvidenceLedger = new EvidenceLedger(),
	options: RecordCutToolOptions = {},
): AgentTool<typeof searchMinSyncSchema, SearchMinSyncDocumentsDetails> {
	return {
		name: SEARCH_MINSYNC_DOCUMENTS_TOOL_NAME,
		label: "Search MinSync Documents",
		description:
			"Search parsed document mirrors with MinSync semantic vector retrieval. Use for conceptual and meaning-based search.",
		parameters: searchMinSyncSchema,
		async execute(_toolCallId, params, signal): Promise<AgentToolResult<SearchMinSyncDocumentsDetails>> {
			if (params.query.trim().length === 0) {
				return {
					content: [{ type: "text", text: "MinSync query was empty; no documents searched." }],
					details: { method: "semantic_search_local_docs", resultCount: 0, sources: [] },
				};
			}
			const scope = resolveScope(params.scope);
			const results = await getMethod().retrieve(params.query, {
				topK: params.topK,
				scope,
				...(signal === undefined ? {} : { signal }),
			});
			const { text } = registerAndRender(
				ledger,
				SEARCH_MINSYNC_DOCUMENTS_TOOL_NAME,
				params.query,
				results,
				(result) => `${result.source} score=${result.score.toFixed(4)}${resultContextSuffix(result.metadata)}`,
				options.recordCut,
				options.contextCompression,
				options.onRetrievalCompression,
			);
			return {
				content: [
					{
						type: "text",
						text:
							results.length === 0
								? "No MinSync results."
								: `MinSync results (cite evidence by its [eN] id):\n\n${text}`,
					},
				],
				details: {
					method: "semantic_search_local_docs",
					resultCount: results.length,
					sources: [...new Set(results.map((result) => result.source))],
					results: toRetrievalTraceResults(results),
				},
			};
		},
	};
}
