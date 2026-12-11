export const MAX_PATHS_PER_CALL = 100;
export const MAX_SEARCH_RESULTS = 500;

export type FinderTagColor = 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7;
export type FinderTagMatch = "any" | "all";

export type FinderTagRunner = (
	executable: string,
	args: readonly string[],
	stdin?: Uint8Array,
) => Promise<{ stdout: Uint8Array; stderr: string; exitCode: number }>;

export interface FinderTagsClientOptions {
	platform?: NodeJS.Platform;
	runner?: FinderTagRunner;
}

export interface FinderTagsListRequest {
	scope?: string;
}

export interface FinderTagsSearchRequest extends FinderTagsListRequest {
	tags: readonly string[];
	match?: FinderTagMatch;
	kind?: "files" | "folders";
	filename?: string;
	maxResults?: number;
}

export interface FinderTagsAssignRequest {
	color?: FinderTagColor;
	paths: readonly string[];
	tags: readonly string[];
}

export interface FinderTagsUnavailable {
	status: "unavailable";
	platform: NodeJS.Platform;
}

export type FinderTagsListResult =
	| FinderTagsUnavailable
	| {
			status: "ok";
			colorSource: "file-suffix";
			failed: { path: string; reason: string }[];
			tags: { name: string; count: number; colors: FinderTagColor[] }[];
	  };

export type FinderTagsSearchResult = FinderTagsUnavailable | { status: "ok"; paths: string[]; truncated: boolean };

export type FinderTagsAssignResult =
	| FinderTagsUnavailable
	| { status: "ok"; ok: string[]; unchanged: string[]; failed: { path: string; reason: string }[] };

export interface FinderTagsProvider {
	listTags(request: FinderTagsListRequest): Promise<FinderTagsListResult>;
	searchTags(request: FinderTagsSearchRequest): Promise<FinderTagsSearchResult>;
	assignTags(request: FinderTagsAssignRequest): Promise<FinderTagsAssignResult>;
}
