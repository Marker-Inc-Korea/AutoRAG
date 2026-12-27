export {
	createFinderTagsClient,
	FINDER_TAGS_CONCURRENCY,
	FINDER_TAGS_XATTR,
	type FinderTagLstat,
	FinderTagsClient,
	type FinderTagsClientRuntimeOptions,
	MDFIND_EXECUTABLE,
	PLUTIL_EXECUTABLE,
	spawnFinderTagRunner,
	XATTR_EXECUTABLE,
} from "./client.ts";
export { buildTagPredicate, escapeSpotlightLiteral, isValidTagName, mergeFinderTags, parseFinderTag } from "./codec.ts";
export {
	type FinderTagColor,
	type FinderTagMatch,
	type FinderTagRunner,
	type FinderTagsAssignRequest,
	type FinderTagsAssignResult,
	type FinderTagsClientOptions,
	type FinderTagsListRequest,
	type FinderTagsListResult,
	type FinderTagsProvider,
	type FinderTagsSearchRequest,
	type FinderTagsSearchResult,
	type FinderTagsUnavailable,
	MAX_PATHS_PER_CALL,
	MAX_SEARCH_RESULTS,
} from "./types.ts";
