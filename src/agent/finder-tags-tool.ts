import type { AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import { Type } from "typebox";
import { isValidTagName, validateFinderTagColor } from "../finder-tags/codec.ts";
import {
	type FinderTagsAssignResult,
	type FinderTagsListResult,
	type FinderTagsProvider,
	type FinderTagsSearchResult,
	MAX_PATHS_PER_CALL,
	MAX_SEARCH_RESULTS,
} from "../finder-tags/types.ts";

export const FINDER_TAGS_LIST_TOOL_NAME = "finder_tags_list";
export const FINDER_TAGS_SEARCH_TOOL_NAME = "finder_tags_search";
export const FINDER_TAGS_ASSIGN_TOOL_NAME = "finder_tags_assign";

const indexNote =
	"Spotlight may omit unindexed locations and recent changes. An empty result means Spotlight observed no matches in this scope.";
const colorNote =
	"Color indices 0–7 come from file suffixes (0=none, 1=gray, 2=green, 3=purple, 4=blue, 5=yellow, 6=red, 7=orange) and may differ from Finder registry colors.";
const assignNote =
	"Use user-specified tag names directly. For an AI-proposed new name, confirm with ask_user first and defer assignment if confirmation is unavailable. Do not use bash, xattr, plutil, or ad-hoc scripts to post-process tags or add color suffixes.";
const scope = Type.Optional(Type.String({ description: "Narrow the default Spotlight index to this folder." }));
const tags = Type.Array(Type.String({ minLength: 1, maxLength: 255 }), { minItems: 1 });
const listSchema = Type.Object({ scope });
const searchSchema = Type.Object({
	tags,
	scope,
	match: Type.Optional(Type.Union([Type.Literal("any"), Type.Literal("all")], { default: "any" })),
	kind: Type.Optional(Type.Union([Type.Literal("files"), Type.Literal("folders")])),
	filename: Type.Optional(Type.String()),
	maxResults: Type.Optional(Type.Integer({ minimum: 1, maximum: MAX_SEARCH_RESULTS, default: MAX_SEARCH_RESULTS })),
});
const assignSchema = Type.Object({
	color: Type.Optional(
		Type.Integer({
			minimum: 0,
			maximum: 7,
			description:
				"Optional macOS Finder color index (0=none, 1=gray, 2=green, 3=purple, 4=blue, 5=yellow, 6=red, 7=orange) applied only to newly added tags; existing tags stay unchanged.",
		}),
	),
	paths: Type.Array(Type.String({ minLength: 1 }), { minItems: 1, maxItems: MAX_PATHS_PER_CALL }),
	tags,
});

function requireTags(names: readonly string[]) {
	if (!Array.isArray(names) || names.length === 0 || !names.every(isValidTagName))
		throw new TypeError("Invalid Finder tag names");
}

type AssignDetails = FinderTagsAssignResult | { status: "blocked"; reason: "remote-session" };

function report<T>(details: T, note: string): AgentToolResult<T> {
	return { content: [{ type: "text", text: `${JSON.stringify(details)}\n${note}` }], details };
}

export function createFinderTagsListTool(
	provider: FinderTagsProvider,
): AgentTool<typeof listSchema, FinderTagsListResult> {
	return {
		name: FINDER_TAGS_LIST_TOOL_NAME,
		label: "List Finder Tags",
		description: `List observed Finder tags with item counts and colors. Check existing names before classification. ${indexNote} ${colorNote}`,
		parameters: listSchema,
		async execute(_id, params) {
			return report(await provider.listTags(params), `${indexNote} ${colorNote}`);
		},
	};
}

export function createFinderTagsSearchTool(
	provider: FinderTagsProvider,
): AgentTool<typeof searchSchema, FinderTagsSearchResult> {
	return {
		name: FINDER_TAGS_SEARCH_TOOL_NAME,
		label: "Search Finder Tags",
		description: `Search indexed paths matching any or all requested Finder tags. ${indexNote}`,
		parameters: searchSchema,
		async execute(_id, params) {
			requireTags(params.tags);
			const { match = "any", maxResults = MAX_SEARCH_RESULTS } = params;
			if (!Number.isInteger(maxResults) || maxResults < 1 || maxResults > MAX_SEARCH_RESULTS)
				throw new RangeError("Invalid Finder tag search limit");
			return report(await provider.searchTags({ ...params, match, maxResults }), indexNote);
		},
	};
}

export function createFinderTagsAssignTool(
	provider: FinderTagsProvider,
	options: { isRemoteSession?: () => boolean } = {},
): AgentTool<typeof assignSchema, AssignDetails> {
	return {
		name: FINDER_TAGS_ASSIGN_TOOL_NAME,
		label: "Assign Finder Tags",
		description: `Add tags to explicitly listed paths while preserving existing tags. Remote sessions cannot assign tags. ${assignNote}`,
		parameters: assignSchema,
		async execute(_id, params) {
			if (options.isRemoteSession?.()) {
				return {
					...report(
						{ status: "blocked", reason: "remote-session" } as const,
						"Finder tag assignment is blocked in remote sessions.",
					),
					isError: true,
				};
			}
			requireTags(params.tags);
			if (
				!Array.isArray(params.paths) ||
				params.paths.length < 1 ||
				params.paths.length > MAX_PATHS_PER_CALL ||
				params.paths.some((path) => typeof path !== "string" || path.length === 0)
			)
				throw new TypeError("Invalid Finder tag assignment paths");
			const { color } = params;
			validateFinderTagColor(color);
			return report(await provider.assignTags({ ...params, color }), assignNote);
		},
	};
}
