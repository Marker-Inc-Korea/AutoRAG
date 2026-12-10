import type { ProjectRetrieval } from "../ports.ts";
import { prepareAnchors } from "./anchors.ts";
import { collectProjectCandidates } from "./candidates.ts";
import { searchProject } from "./search.ts";
import { observeResources, type ProjectRetrievalDeps } from "./sources.ts";

export { DEFAULT_MAX_CANDIDATES, MAX_ADDITIONAL_SEARCHES } from "./candidates.ts";
export { DOCUMENT_VIEW_ID, EML_VIEW_ID, KAKAO_VIEW_ID, METADATA_VIEW_ID } from "./excerpts.ts";
export { parseKakaoExport, renderKakaoView } from "./kakao-view.ts";
export { DEFAULT_PROJECT_SEARCH_TOP_K } from "./search.ts";
export type { ProjectRetrievalDeps, RetrievalPort, SourceReader } from "./sources.ts";
export { DEFAULT_RETRIEVAL_TUNING, type RetrievalTuning, resolveTuning } from "./tuning.ts";

export function createProjectRetrieval(deps: ProjectRetrievalDeps): ProjectRetrieval {
	return {
		observeResources: (input, options) => observeResources(input, deps, options),
		prepareAnchors: (input, repository, options) => prepareAnchors(input, repository, deps, options),
		collectProjectCandidates: (input, repository, options) =>
			collectProjectCandidates(input, repository, deps, options),
		searchProject: (input, repository, options) => searchProject(input, repository, deps, options),
	};
}
