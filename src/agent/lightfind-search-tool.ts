import type { AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import { Type } from "typebox";
import type { LightFindBackend, LightFindSearchRequest, LightFindSearchResult } from "../lightfind/index.ts";
import {
	collectNameCandidates,
	mergeNameHits,
	renderNameHitLine,
	renderNameSearchProblems,
	searchNameCandidates,
} from "./name-candidates.ts";

export const FILENAME_SEARCH_TOOL_NAME = "filename_search";
export const LIGHTFIND_SEARCH_TOOL_NAME = FILENAME_SEARCH_TOOL_NAME;

const MAX_RESULTS_CAP = 1000;
const DEFAULT_MAX_RESULTS = 100;

export interface LightFindSearchProvider {
	searchLightfind(request: LightFindSearchRequest): Promise<LightFindSearchResult>;
}

export interface LightFindSearchDetails {
	readonly method: typeof FILENAME_SEARCH_TOOL_NAME;
	readonly resultCount: number;
	readonly sources: readonly string[];
	readonly results: readonly { readonly source: string; readonly excerpt: string }[];
}

const filenameSearchSchema = Type.Object({
	query: Type.String({
		description:
			'File or folder name query: space = AND, "quoted phrase", wildcards (*.pdf), and Korean Choseong initials when indexed. Prefer the structured `extensions`, `kind`, and `path` parameters over backend-specific query prefixes so searches stay consistent across LightFind, OS native search, and filesystem walk fallbacks.',
	}),
	alternatives: Type.Optional(
		Type.Array(Type.String(), {
			description:
				"Other names to try in the same call, such as a translation, an abbreviation, or another spelling. Every name is searched at once with the same options and the hits are merged, each marked with the names that found it. Prefer this over repeated calls when the exact name is unknown.",
		}),
	),
	extensions: Type.Optional(
		Type.Array(Type.String(), {
			description: 'Optional file extensions to filter by (e.g. ["pdf", "docx", "hwp"]). Works across all backends.',
		}),
	),
	regex: Type.Optional(Type.Boolean({ description: "Treat query as a regular expression." })),
	matchCase: Type.Optional(Type.Boolean()),
	matchPath: Type.Optional(Type.Boolean({ description: "Match against the full path instead of the name." })),
	kind: Type.Optional(Type.Union([Type.Literal("files"), Type.Literal("folders")])),
	path: Type.Optional(Type.String({ description: "Absolute folder to search within." })),
	sort: Type.Optional(
		Type.Union([
			Type.Literal("name-ascending"),
			Type.Literal("name-descending"),
			Type.Literal("path-ascending"),
			Type.Literal("path-descending"),
			Type.Literal("size-ascending"),
			Type.Literal("size-descending"),
			Type.Literal("date-modified-ascending"),
			Type.Literal("date-modified-descending"),
		]),
	),
	offset: Type.Optional(Type.Integer({ minimum: 0, description: "Skip this many results (pagination)." })),
	maxResults: Type.Optional(
		Type.Integer({
			minimum: 1,
			description: `Maximum results (default ${DEFAULT_MAX_RESULTS}, cap ${MAX_RESULTS_CAP}).`,
		}),
	),
});

export interface LightFindSearchToolOptions {
	readonly versionBadge?: (sourcePath: string) => string;
}

function backendLabelFor(backends: readonly LightFindBackend[]): string {
	if (backends.includes("lightfind")) return "Filename search (LightFind)";
	if (backends.includes("spotlight")) return "Filename search (macOS Spotlight fallback)";
	if (backends.includes("windows-search")) return "Filename search (Windows Search fallback)";
	return "Filename search (filesystem walk fallback)";
}

export function createFilenameSearchTool(
	provider: LightFindSearchProvider,
	toolOptions: LightFindSearchToolOptions = {},
): AgentTool<typeof filenameSearchSchema, LightFindSearchDetails> {
	return {
		name: FILENAME_SEARCH_TOOL_NAME,
		label: "Filename Search",
		description:
			"Find files and folders by name, extension, path, size, or modified date across the configured search folders. Uses the fast LightFind index when ready and automatically falls back to macOS Spotlight / Windows Search or a bounded filesystem walk before indexing finishes. Returns absolute paths; inspect file contents with `read` or `grep`.",
		parameters: filenameSearchSchema,
		async execute(_toolCallId, params): Promise<AgentToolResult<LightFindSearchDetails>> {
			const { alternatives, ...options } = params;
			const { candidates, dropped } = collectNameCandidates(params.query, alternatives, {
				matchCase: params.matchCase,
			});
			const hasExtensions = (params.extensions?.length ?? 0) > 0;
			const effectiveCandidates = candidates.length === 0 && hasExtensions ? [""] : candidates;
			if (effectiveCandidates.length === 0) {
				return {
					content: [{ type: "text", text: "Filename search query was empty; nothing searched." }],
					details: { method: FILENAME_SEARCH_TOOL_NAME, resultCount: 0, sources: [], results: [] },
				};
			}
			const maxResults = Math.min(params.maxResults ?? DEFAULT_MAX_RESULTS, MAX_RESULTS_CAP);
			const searchOne = (candidate: string): Promise<LightFindSearchResult> =>
				provider.searchLightfind({ ...options, query: candidate, maxResults });
			const single = effectiveCandidates.length === 1 && dropped === 0;
			const outcomes = await searchNameCandidates(effectiveCandidates, searchOne);
			const failures = renderNameSearchProblems(outcomes, dropped);
			const succeeded = outcomes.flatMap((outcome) => (outcome.result.ok ? [outcome.result] : []));
			const first = outcomes[0]?.result;
			if (single && first !== undefined && !first.ok) {
				return {
					content: [{ type: "text", text: `Filename search ${first.reason}: ${first.message}` }],
					details: { method: FILENAME_SEARCH_TOOL_NAME, resultCount: 0, sources: [], results: [] },
				};
			}
			if (succeeded.length === 0) {
				return {
					content: [{ type: "text", text: `Filename search failed for every name:\n${failures.join("\n")}` }],
					details: { method: FILENAME_SEARCH_TOOL_NAME, resultCount: 0, sources: [], results: [] },
				};
			}
			const merged = mergeNameHits(outcomes, maxResults);
			const lines = merged.map((hit, index) => {
				const base = renderNameHitLine(index, hit.entry, single ? undefined : hit.candidates);
				const badge = hit.entry.type === "file" ? (toolOptions.versionBadge?.(hit.entry.path) ?? "") : "";
				return badge.length > 0 ? `${base}${badge}` : base;
			});
			const backendLabel = backendLabelFor(succeeded.map((result) => result.backend));
			const limited = succeeded.find(
				(result) =>
					result.backend === "lightfind" &&
					(result.total ?? 0) > result.results.length &&
					result.results.length === maxResults,
			);
			const limitNote =
				limited !== undefined
					? ` of ${limited.total} total (limit reached; narrow the query or page with offset)`
					: "";
			const notes = [...new Set(succeeded.flatMap((result) => (result.note !== undefined ? [result.note] : [])))];
			const noteSuffix = [...notes, ...failures].map((line) => `\n${line}`).join("");
			const names = single ? "" : ` (${effectiveCandidates.length} names searched)`;
			const queryLabel = effectiveCandidates.filter((item) => item.length > 0).join(" | ") || "(extensions filter)";
			const text =
				lines.length === 0
					? `${backendLabel} found no files or folders matching: ${queryLabel}${noteSuffix}`
					: `${backendLabel} found ${lines.length} item(s)${names}${limitNote}:\n${lines.join("\n")}${noteSuffix}`;
			return {
				content: [{ type: "text", text }],
				details: {
					method: FILENAME_SEARCH_TOOL_NAME,
					resultCount: merged.length,
					sources: merged.map((hit) => hit.entry.path),
					results: merged.map((hit, index) => ({ source: hit.entry.path, excerpt: lines[index]! })),
				},
			};
		},
	};
}

export const createLightFindSearchTool = createFilenameSearchTool;
