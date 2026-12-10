import type {
	AnchorInput,
	AutoDecision,
	BuildRelationsData,
	CandidateBatch,
	ContextVersion,
	JudgeBatch,
	JudgeInput,
	OperationResult,
	Override,
	OverrideState,
	PreparedAnchors,
	Project,
	ProjectDraft,
	ProjectId,
	ProjectScope,
	ProjectSearchData,
	ProjectSnapshot,
	Resource,
	ResourceId,
	ResourceObservation,
} from "./types.ts";

export interface ExecutionOptions {
	readonly signal?: AbortSignal;
}

export interface WorkspaceInput {
	readonly workspacePath: string;
}

export interface RegisterResourceInput {
	readonly sourceKind: Resource["sourceKind"];
	readonly locator: string;
	readonly contentVersion: Resource["contentVersion"];
}

export interface SaveAutoDecisionsInput {
	readonly projectId: ProjectId;
	readonly contextVersion: ContextVersion;
	readonly decisions: readonly AutoDecision[];
}

export interface SetOverrideInput {
	readonly projectId: ProjectId;
	readonly resourceId: ResourceId;
	readonly state: OverrideState;
}

export interface ResolveProjectScopeInput {
	readonly projectId: ProjectId;
	readonly contextVersion: ContextVersion;
	readonly contextVerified: boolean;
	readonly observations: readonly ResourceObservation[];
}

export interface RelationsRepository {
	registerResource(input: RegisterResourceInput): Promise<Resource>;
	listResources(): Promise<readonly Resource[]>;
	saveProject(project: Project): Promise<void>;
	listProjects(): Promise<readonly Project[]>;
	readProjectSnapshot(projectId: ProjectId): Promise<ProjectSnapshot>;
	saveAutoDecisions(input: SaveAutoDecisionsInput): Promise<{ readonly savedCount: number }>;
	setOverride(input: SetOverrideInput): Promise<Override>;
	resolveProjectScope(input: ResolveProjectScopeInput): Promise<ProjectScope>;
}

export type RelationsRepositoryFactory = (input: WorkspaceInput) => RelationsRepository;

export interface PrepareAnchorsInput extends WorkspaceInput {
	readonly anchors: readonly AnchorInput[];
}

export interface CandidateLimits {
	readonly maxCandidates: number;
	readonly maxAdditionalSearches: number;
}

export interface CollectProjectCandidatesInput extends WorkspaceInput {
	readonly project: Project;
	readonly query?: string;
	readonly limits: CandidateLimits;
}

export interface SearchProjectInput extends WorkspaceInput {
	readonly projectId: ProjectId;
	readonly query?: string;
	readonly topK?: number;
}

export interface ObserveResourcesInput extends WorkspaceInput {
	readonly resources: readonly Resource[];
}

export interface ProjectRetrieval {
	observeResources(input: ObserveResourcesInput, options?: ExecutionOptions): Promise<readonly ResourceObservation[]>;
	prepareAnchors(
		input: PrepareAnchorsInput,
		repository: RelationsRepository,
		options?: ExecutionOptions,
	): Promise<PreparedAnchors>;
	collectProjectCandidates(
		input: CollectProjectCandidatesInput,
		repository: RelationsRepository,
		options?: ExecutionOptions,
	): Promise<CandidateBatch>;
	searchProject(
		input: SearchProjectInput,
		repository: RelationsRepository,
		options?: ExecutionOptions,
	): Promise<OperationResult<ProjectSearchData>>;
}

export type RelationJudge = (input: JudgeInput, options?: ExecutionOptions) => Promise<JudgeBatch>;

export interface AddProjectInput extends WorkspaceInput {
	readonly draft: ProjectDraft;
}

export interface BuildRelationsInput extends WorkspaceInput {
	readonly projectId: ProjectId;
	readonly query?: string;
	readonly limits?: Partial<CandidateLimits>;
	readonly rejudge?: boolean;
}

export interface CorrectRelationInput extends WorkspaceInput, SetOverrideInput {}

export interface RelationsServices {
	addProject(input: AddProjectInput, options?: ExecutionOptions): Promise<OperationResult<Project>>;
	listProjects(input: WorkspaceInput, options?: ExecutionOptions): Promise<OperationResult<readonly Project[]>>;
	buildRelations(input: BuildRelationsInput, options?: ExecutionOptions): Promise<OperationResult<BuildRelationsData>>;
	searchProject(input: SearchProjectInput, options?: ExecutionOptions): Promise<OperationResult<ProjectSearchData>>;
	setOverride(input: CorrectRelationInput, options?: ExecutionOptions): Promise<OperationResult<Override>>;
}

export interface RelationsServiceDependencies {
	readonly repositoryFactory: RelationsRepositoryFactory;
	readonly retrieval: ProjectRetrieval;
	readonly judge: RelationJudge;
	readonly now: () => string;
	readonly createProjectId: () => ProjectId;
}
