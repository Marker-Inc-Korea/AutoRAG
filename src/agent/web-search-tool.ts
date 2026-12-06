import type { AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import { Type } from "typebox";
import { WEB_SEARCH_TOOL_DESCRIPTION } from "../web/search/format.ts";
import { executeWebSearch } from "../web/search/index.ts";
import type { ModelNativeSearchAuth } from "../web/search/model-auth.ts";
import type { SearchProviderId } from "../web/search/types.ts";
import { EvidenceLedger } from "./evidence-ledger.ts";

export const WEB_SEARCH_TOOL_NAME = "web_search";

const webSearchSchema = Type.Object({
	query: Type.String({
		description:
			'Search query. Supports Google-style directives: site:/-site:, after:/before: (YYYY-MM-DD), inurl:, intitle:, filetype:, "exact phrase", -term, OR.',
	}),
	recency: Type.Optional(
		Type.Union([Type.Literal("day"), Type.Literal("week"), Type.Literal("month"), Type.Literal("year")], {
			description: "Optional recency window for results (pure time filter).",
		}),
	),
	limit: Type.Optional(Type.Integer({ description: "Maximum number of results to return." })),
	num_search_results: Type.Optional(Type.Integer({ description: "Alias for limit (result count hint)." })),
});

export interface WebSearchToolOptions {
	readonly provider?: SearchProviderId;
	readonly order?: readonly SearchProviderId[];
	readonly exclude?: readonly SearchProviderId[];
	readonly timeoutSeconds?: number;
	readonly modelAuth?: () => ModelNativeSearchAuth | undefined;
}

export interface WebSearchToolDetails {
	readonly method: "web_search";
	readonly provider: string;
	readonly resultCount: number;
	readonly sources: readonly string[];
	readonly available: boolean;
	readonly error?: string;
}

export function createWebSearchTool(
	options: WebSearchToolOptions = {},
	ledger: EvidenceLedger = new EvidenceLedger(),
): AgentTool<typeof webSearchSchema, WebSearchToolDetails> {
	return {
		name: WEB_SEARCH_TOOL_NAME,
		label: "Web Search",
		description: WEB_SEARCH_TOOL_DESCRIPTION,
		parameters: webSearchSchema,
		async execute(_toolCallId, params, signal): Promise<AgentToolResult<WebSearchToolDetails>> {
			if (params.query.trim().length === 0) {
				return {
					content: [{ type: "text", text: "Web search query was empty; nothing searched." }],
					details: {
						method: WEB_SEARCH_TOOL_NAME,
						provider: "none",
						resultCount: 0,
						sources: [],
						available: true,
					},
				};
			}
			const forcedProvider = options.provider;
			const result = await executeWebSearch(
				{
					query: params.query,
					recency: params.recency,
					limit: params.limit,
					num_search_results: params.num_search_results,
					provider: forcedProvider,
				},
				{
					signal,
					timeoutMs: options.timeoutSeconds !== undefined ? options.timeoutSeconds * 1_000 : undefined,
					...(options.order !== undefined ? { order: options.order } : {}),
					...(options.exclude !== undefined ? { exclude: options.exclude } : {}),
					...(options.modelAuth?.() !== undefined ? { modelAuth: options.modelAuth() } : {}),
					labelSources: (found) =>
						ledger.registerResults(
							WEB_SEARCH_TOOL_NAME,
							params.query,
							found.map((source, index) => ({
								id: `web:${index}:${source.url}`,
								source: source.url,
								content: source.snippet ? `${source.title} — ${source.snippet}` : source.title,
								score: 1 - index / Math.max(found.length, 1),
								metadata: { method: WEB_SEARCH_TOOL_NAME },
							})),
						),
				},
			);
			const response = result.details.response;
			const sources = [...new Set(response.sources.map((source) => source.url))];
			if (result.details.error !== undefined) {
				return {
					content: [
						{
							type: "text",
							text: `Web search is currently unavailable: ${result.details.error} Try rephrasing the query, retrying later, or answering from local documents instead.`,
						},
					],
					details: {
						method: WEB_SEARCH_TOOL_NAME,
						provider: response.provider,
						resultCount: 0,
						sources: [],
						available: false,
						error: result.details.error,
					},
				};
			}
			return {
				content: result.content,
				details: {
					method: WEB_SEARCH_TOOL_NAME,
					provider: response.provider,
					resultCount: response.sources.length,
					sources,
					available: true,
				},
			};
		},
	};
}
