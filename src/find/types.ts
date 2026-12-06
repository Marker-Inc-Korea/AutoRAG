import type { Question } from "jev-use";
import type { EverythingSearchRequest, EverythingSearchResult } from "../everything/index.ts";
import type { FSearchSearchRequest, FSearchSearchResult } from "../fsearch/index.ts";
import type { RetrievalSelection } from "../retrieval/selection.ts";
import type {
	RetrievalDiagnostic,
	RetrievalOptions,
	RetrievalResult,
	RetrievalUnsearchedSurface,
} from "../retrieval/types.ts";

export type FindKind = "file" | "content" | "message";

export interface FindHit {
	readonly id: string;
	readonly kind: FindKind;
	readonly title: string;
	readonly author: string | null;
	readonly snippet: string;
	readonly content: string;
	readonly path: string | null;
	readonly line: number | null;
	readonly timestamp: number | null;
	readonly url: string | null;
	readonly score: number | null;
}

export interface FindGroupDescriptor {
	readonly key: string;
	readonly datasourceId?: string;
	readonly datasourceType?: string;
}

export type FindGroupStatus = "ready" | "error" | "off" | "unavailable";

export interface FindGroupsLine {
	readonly type: "groups";
	readonly groups: readonly FindGroupDescriptor[];
}

export interface FindGroupLine {
	readonly type: "group";
	readonly key: string;
	readonly status: FindGroupStatus;
	readonly hits: readonly FindHit[];
	readonly error: string | null;
	readonly elapsedMs: number;
}

export interface FindDoneLine {
	readonly type: "done";
	readonly elapsedMs: number;
}

export type FindLine = FindGroupsLine | FindGroupLine | FindDoneLine;

export interface FindSearchAnswer {
	readonly results: readonly RetrievalResult[];
	readonly diagnostics: readonly RetrievalDiagnostic[];
	readonly unsearched: readonly RetrievalUnsearchedSurface[];
}

export interface FindRuntime {
	listDatasources(): readonly { readonly datasourceId: string }[];
	searchSelected(query: string, selection?: RetrievalSelection, options?: RetrievalOptions): Promise<FindSearchAnswer>;
	searchFsearch(request: FSearchSearchRequest): Promise<FSearchSearchResult>;
	searchEverything(request: EverythingSearchRequest): Promise<EverythingSearchResult>;
}

export type FindJudge = (state: string, questions: Question[]) => Promise<FindJudgment>;

export interface FindJudgment {
	readonly verdicts: readonly FindVerdict[];
}

export interface FindVerdict {
	readonly id: string;
	readonly type?: string;
	readonly answer: number | string | null;
	readonly confidence?: number;
	readonly escalate?: boolean;
}
