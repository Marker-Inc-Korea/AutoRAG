import type { AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import { Type } from "typebox";
import { formatAttachmentRoots } from "../datasource/attachments.ts";
import { datasourceSearchToolName } from "../datasource/tool-naming.ts";
import type { DatasourceAttachmentRoot, SearchFilterSpec } from "../datasource/types.ts";
import { resultContextSuffix } from "../retrieval/chunk-location.ts";
import type { RetrievalDiagnostic, RetrievalResult, RetrievalWindowReport } from "../retrieval/types.ts";
import { EvidenceLedger } from "./evidence-ledger.ts";
import { type RecordCutToolOptions, registerAndRender } from "./result-render.ts";
import { type SearchDocumentRetrievalTraceResult, toRetrievalTraceResults } from "./search-documents.ts";
import { diagnosticSummary, parseToolWindow, timeWindowProperties, windowNotice } from "./time-window-tool.ts";

export const SEARCH_SINGLE_DATASOURCE_TOOL_PREFIX = "search_datasource_";

export const singleDatasourceToolName: (datasourceId: string) => string = datasourceSearchToolName;

export interface SingleDatasourceToolSpec {
	readonly datasourceId: string;
	readonly description: string;
	readonly instanceScopes: readonly string[];
	readonly filterNames?: readonly string[];
	readonly searchFilters?: () => readonly SearchFilterSpec[];
	readonly attachmentRoots?: () => readonly DatasourceAttachmentRoot[];
}

export interface SingleDatasourceSearchProvider {
	searchSingleDatasourceDocuments(
		datasourceId: string,
		query: string,
		options?: {
			readonly topK?: number;
			readonly scope?: string;
			readonly since?: number;
			readonly until?: number;
			readonly filters?: Readonly<Record<string, readonly string[]>>;
			readonly signal?: AbortSignal;
		},
	): Promise<{
		readonly results: readonly RetrievalResult[];
		readonly diagnostics: readonly RetrievalDiagnostic[];
		readonly window?: RetrievalWindowReport;
	}>;
	searchFilterSpecs?(datasourceId: string, signal?: AbortSignal): Promise<readonly SearchFilterSpec[]>;
}

export interface SearchSingleDatasourceDetails {
	readonly method: "datasource";
	readonly datasource: string;
	readonly resultCount: number;
	readonly sources: readonly string[];
	readonly diagnostics: readonly RetrievalDiagnostic[];
	readonly window?: RetrievalWindowReport;
	readonly results?: readonly SearchDocumentRetrievalTraceResult[];
}

export function createSingleDatasourceSearchTools(
	provider: SingleDatasourceSearchProvider,
	specs: readonly SingleDatasourceToolSpec[],
	ledger: EvidenceLedger = new EvidenceLedger(),
	options: RecordCutToolOptions = {},
): AgentTool<typeof searchSingleDatasourceSchema, SearchSingleDatasourceDetails>[] {
	return specs.map((spec) => createTool(provider, spec, ledger, options));
}

const searchSingleDatasourceSchema = Type.Object({
	query: Type.String({ description: "Query to search within this datasource connection." }),
	topK: Type.Optional(Type.Integer({ description: "Maximum number of chunks to return. Defaults to 20." })),
	scope: Type.Optional(
		Type.String({ description: "Optional scope narrowing inside this datasource, e.g. one instance root." }),
	),
	...timeWindowProperties,
});

function schemaFor(spec: SingleDatasourceToolSpec): typeof searchSingleDatasourceSchema {
	const known = new Map((spec.searchFilters?.() ?? []).map((filter) => [filter.name, filter]));
	const filters = Object.fromEntries(
		(spec.filterNames ?? []).map((name) => {
			const filter = known.get(name);
			const ids = filter?.values.map((value) => value.id) ?? [];
			const description =
				`${filter?.description ?? `Narrow the search by ${name}.`}` +
				(ids.length > 0 ? ` Accepted values: ${ids.join(", ")}.` : "") +
				" Leave out to search all.";
			return [name, Type.Optional(Type.Array(Type.String(), { description }))];
		}),
	);
	return Type.Object({
		...searchSingleDatasourceSchema.properties,
		...filters,
	}) as typeof searchSingleDatasourceSchema;
}

function filterDescription(spec: SingleDatasourceToolSpec): string {
	const known = spec.searchFilters?.() ?? [];
	const lines = known
		.filter((filter) => spec.filterNames?.includes(filter.name) === true && filter.values.length > 0)
		.map(
			(filter) =>
				` Filter "${filter.name}": ${filter.description} Values: ` +
				`${filter.values.map((value) => (value.detail === undefined ? value.id : `${value.id} (${value.detail})`)).join(", ")}.`,
		);
	return lines.join("");
}

function normalizeFilterValues(raw: readonly string[] | undefined): readonly string[] {
	if (raw === undefined) return [];
	return [...new Set(raw.map((value) => value.trim().toLowerCase()).filter((value) => value.length > 0))];
}

function createTool(
	provider: SingleDatasourceSearchProvider,
	spec: SingleDatasourceToolSpec,
	ledger: EvidenceLedger,
	options: RecordCutToolOptions,
): AgentTool<typeof searchSingleDatasourceSchema, SearchSingleDatasourceDetails> {
	const scopeLine = spec.instanceScopes.length > 0 ? ` Instance scopes: ${spec.instanceScopes.join(", ")}.` : "";
	return {
		name: singleDatasourceToolName(spec.datasourceId),
		label: `Search ${spec.datasourceId}`,
		get description(): string {
			const names = spec.filterNames ?? [];
			const filterClause =
				names.length > 0 ? `, ${names.map((name) => `an optional ${name} filter`).join(", ")}` : "";
			return (
				`Search only the "${spec.datasourceId}" datasource connection: ${spec.description} ` +
				`This tool spawns only this connection's CLIs and returns only this connection's hits.${scopeLine}${filterDescription(spec)} ` +
				`Authority is server-configured; tool arguments can only provide query, topK, an optional narrowing scope${filterClause}, and an optional since/until time window.`
			);
		},
		get parameters(): typeof searchSingleDatasourceSchema {
			return schemaFor(spec);
		},
		async execute(_toolCallId, params, signal): Promise<AgentToolResult<SearchSingleDatasourceDetails>> {
			const query = params.query.trim();
			if (query.length === 0) {
				return {
					content: [{ type: "text", text: "Datasource query was empty; nothing searched." }],
					details: {
						method: "datasource",
						datasource: spec.datasourceId,
						resultCount: 0,
						sources: [],
						diagnostics: [],
					},
				};
			}
			const window = parseToolWindow(params);
			const filters: Record<string, readonly string[]> = {};
			const asked = params as unknown as Record<string, readonly string[] | undefined>;
			for (const name of spec.filterNames ?? []) {
				const values = normalizeFilterValues(asked[name]);
				if (values.length > 0) filters[name] = values;
			}
			if (Object.keys(filters).length > 0) {
				const live = (await provider.searchFilterSpecs?.(spec.datasourceId, signal)) ?? [];
				for (const [name, values] of Object.entries(filters)) {
					const accepted = live.find((filter) => filter.name === name)?.values.map((value) => value.id);
					if (accepted === undefined || accepted.length === 0) continue;
					const unknown = values.filter((value) => !accepted.includes(value));
					if (unknown.length === 0) continue;
					return {
						content: [
							{
								type: "text",
								text:
									`Nothing searched: ${unknown.map((value) => `"${value}"`).join(", ")} is not among the ${name} "${spec.datasourceId}" holds. ` +
									`Available: ${accepted.join(", ")}.`,
							},
						],
						isError: true,
						details: {
							method: "datasource",
							datasource: spec.datasourceId,
							resultCount: 0,
							sources: [],
							diagnostics: [],
						},
					};
				}
			}
			const {
				results,
				diagnostics,
				window: windowReport,
			} = await provider.searchSingleDatasourceDocuments(spec.datasourceId, query, {
				topK: params.topK,
				scope: params.scope,
				...window,
				...(Object.keys(filters).length > 0 ? { filters } : {}),
				...(signal === undefined ? {} : { signal }),
			});
			const { text } = registerAndRender(
				ledger,
				`search_datasource_${spec.datasourceId}`,
				query,
				results,
				(result) => `${result.source} score=${result.score.toFixed(4)}${resultContextSuffix(result.metadata)}`,
				options.recordCut,
			);
			return {
				content: [
					{
						type: "text",
						text:
							datasourceResultsText(text, results.length, diagnostics, windowReport) +
							attachmentNotice(spec, results.length),
					},
				],
				details: {
					method: "datasource",
					datasource: spec.datasourceId,
					resultCount: results.length,
					sources: [...new Set(results.map((result) => result.source))],
					diagnostics,
					...(windowReport === undefined ? {} : { window: windowReport }),
					results: toRetrievalTraceResults(results),
				},
			};
		},
	};
}

function attachmentNotice(spec: SingleDatasourceToolSpec, resultCount: number): string {
	if (resultCount === 0) return "";
	const roots = spec.attachmentRoots?.() ?? [];
	if (roots.length === 0) return "";
	return `\n\nAttachment folders for this datasource (files a message mentions may be saved here):\n${formatAttachmentRoots(roots)}`;
}

function datasourceResultsText(
	rows: string,
	resultCount: number,
	diagnostics: readonly RetrievalDiagnostic[],
	window?: RetrievalWindowReport,
): string {
	const notice = windowNotice(window, resultCount);
	const noticeText = notice === undefined ? "" : `\n\n${notice}`;
	const diagnosticText = diagnosticSummary(diagnostics, "datasource");
	if (resultCount === 0) return `No datasource results.${noticeText}${diagnosticText}`;
	return `Datasource results (cite evidence by its [eN] id):\n\n${rows}${noticeText}${diagnosticText}`;
}

export function formatDatasourceResults(
	results: readonly RetrievalResult[],
	diagnostics: readonly RetrievalDiagnostic[],
	evidenceIds: readonly string[],
): string {
	const rows = results.map((result, index) => {
		const line = result.content.replace(/\s+/gu, " ");
		return `[${evidenceIds[index]}] ${result.source} score=${result.score.toFixed(4)}${resultContextSuffix(result.metadata)}\n${line}`;
	});
	return datasourceResultsText(rows.join("\n\n"), results.length, diagnostics);
}
