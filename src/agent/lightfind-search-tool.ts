import type { AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import { Type } from "typebox";
import type { LightFindSearchRequest, LightFindSearchResult } from "../lightfind/index.ts";
import {
	collectNameCandidates,
	mergeNameHits,
	renderNameHitLine,
	renderNameSearchProblems,
	searchNameCandidates,
} from "./name-candidates.ts";

export const LIGHTFIND_SEARCH_TOOL_NAME = "lightfind_search";

const MAX_RESULTS_CAP = 1000;
const DEFAULT_MAX_RESULTS = 100;

export interface LightFindSearchProvider {
	searchLightfind(request: LightFindSearchRequest): Promise<LightFindSearchResult>;
}

export interface LightFindSearchDetails {
	readonly method: typeof LIGHTFIND_SEARCH_TOOL_NAME;
	readonly resultCount: number;
	readonly sources: readonly string[];
	readonly results: readonly { readonly source: string; readonly excerpt: string }[];
}

const lightfindSearchSchema = Type.Object({
	query: Type.String({
		description:
			'LightFind query syntax over file and folder names: space = AND, OR keyword = OR (never the pipe |), ! = NOT, "quoted phrase", wildcards (*.pdf), ext:pdf;docx, size:>10mb, path:<fragment>, case:, regex:, and Korean Choseong initials. When the slow-walk fallback answers (lightfind not installed), only substring/regex name matching applies.',
	}),
	alternatives: Type.Optional(
		Type.Array(Type.String(), {
			description:
				"Other names to try in the same call, such as a translation, an abbreviation, or another spelling. Every name is searched at once with the same options and the hits are merged, each marked with the names that found it. Prefer this over repeated calls when the exact name is unknown.",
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

export function createLightFindSearchTool(
	provider: LightFindSearchProvider,
	toolOptions: LightFindSearchToolOptions = {},
): AgentTool<typeof lightfindSearchSchema, LightFindSearchDetails> {
	return {
		name: LIGHTFIND_SEARCH_TOOL_NAME,
		label: "LightFind Search",
		description:
			"Instantly find files and folders by name, extension, path, size, or modified date across the configured search folders using lightfind (macOS/Windows/Linux), falling back to a slow filesystem walk when lightfind is not installed. Returns absolute paths; read file contents with bash.",
		parameters: lightfindSearchSchema,
		async execute(_toolCallId, params): Promise<AgentToolResult<LightFindSearchDetails>> {
			const { alternatives, ...options } = params;
			const { candidates, dropped } = collectNameCandidates(params.query, alternatives, {
				matchCase: params.matchCase,
			});
			if (candidates.length === 0) {
				return {
					content: [{ type: "text", text: "LightFind query was empty; nothing searched." }],
					details: { method: LIGHTFIND_SEARCH_TOOL_NAME, resultCount: 0, sources: [], results: [] },
				};
			}
			const maxResults = Math.min(params.maxResults ?? DEFAULT_MAX_RESULTS, MAX_RESULTS_CAP);
			const searchOne = (candidate: string): Promise<LightFindSearchResult> =>
				provider.searchLightfind({ ...options, query: candidate, maxResults });
			const single = candidates.length === 1 && dropped === 0;
			const outcomes = await searchNameCandidates(candidates, searchOne);
			const failures = renderNameSearchProblems(outcomes, dropped);
			const succeeded = outcomes.flatMap((outcome) => (outcome.result.ok ? [outcome.result] : []));
			const first = outcomes[0]?.result;
			if (single && first !== undefined && !first.ok) {
				return {
					content: [{ type: "text", text: `LightFind ${first.reason}: ${first.message}` }],
					details: { method: LIGHTFIND_SEARCH_TOOL_NAME, resultCount: 0, sources: [], results: [] },
				};
			}
			if (succeeded.length === 0) {
				return {
					content: [{ type: "text", text: `LightFind failed for every name:\n${failures.join("\n")}` }],
					details: { method: LIGHTFIND_SEARCH_TOOL_NAME, resultCount: 0, sources: [], results: [] },
				};
			}
			const merged = mergeNameHits(outcomes, maxResults);
			const lines = merged.map((hit, index) => {
				const base = renderNameHitLine(index, hit.entry, single ? undefined : hit.candidates);
				const badge = hit.entry.type === "file" ? (toolOptions.versionBadge?.(hit.entry.path) ?? "") : "";
				return badge.length > 0 ? `${base}${badge}` : base;
			});
			const walked = succeeded.some((result) => result.backend === "walk");
			const backendLabel = walked ? "LightFind slow filesystem walk (lightfind unavailable)" : "LightFind";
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
			const names = single ? "" : ` (${candidates.length} names searched)`;
			const text =
				lines.length === 0
					? `${backendLabel} found no files or folders matching: ${candidates.join(" | ")}${noteSuffix}`
					: `${backendLabel} found ${lines.length} item(s)${names}${limitNote}:\n${lines.join("\n")}${noteSuffix}`;
			return {
				content: [{ type: "text", text }],
				details: {
					method: LIGHTFIND_SEARCH_TOOL_NAME,
					resultCount: merged.length,
					sources: merged.map((hit) => hit.entry.path),
					results: merged.map((hit, index) => ({ source: hit.entry.path, excerpt: lines[index]! })),
				},
			};
		},
	};
}
