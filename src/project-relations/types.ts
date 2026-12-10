export const RELATION_TYPES = ["member", "shared_reference", "other_project", "insufficient_evidence"] as const;
export const OVERRIDE_STATES = ["include", "exclude", "auto"] as const;
export const RELATIONS_SCHEMA_VERSION = 1;

export type RelationType = (typeof RELATION_TYPES)[number];
export type OverrideState = (typeof OVERRIDE_STATES)[number];
export type SourceKind = "eml" | "kakao_txt" | "document";
export type ProjectId = string;
export type ResourceId = string;
export type ContentVersion = string;
export type ContextVersion = string;
export type ExcerptId = string;

export interface SourceLocation {
	readonly viewId: string;
	readonly startLine: number;
	readonly endLine: number;
}

export interface ProjectProfile {
	readonly customer?: string;
	readonly task?: string;
	readonly period?: string;
	readonly identifiers?: readonly string[];
}

export interface AnchorInput {
	readonly sourceKind: SourceKind;
	readonly locator: string;
	readonly selection?: SourceLocation;
}

export interface ProjectDraft {
	readonly label: string;
	readonly profile: ProjectProfile;
	readonly anchors: readonly AnchorInput[];
}

export interface AnchorReference {
	readonly resourceId: ResourceId;
	readonly contentVersion: ContentVersion;
	readonly viewId: string;
	readonly selection?: SourceLocation;
}

export interface Project {
	readonly projectId: ProjectId;
	readonly label: string;
	readonly profile: ProjectProfile;
	readonly anchors: readonly AnchorReference[];
	readonly contextVersion: ContextVersion;
	readonly createdAt: string;
	readonly updatedAt: string;
}

export interface Resource {
	readonly resourceId: ResourceId;
	readonly sourceKind: SourceKind;
	readonly locator: string;
	readonly contentVersion: ContentVersion;
}

export interface Excerpt {
	readonly excerptId: ExcerptId;
	readonly resourceId: ResourceId;
	readonly contentVersion: ContentVersion;
	readonly location: SourceLocation;
	readonly text: string;
}

export type ClueKind =
	| "project_name"
	| "customer"
	| "sender"
	| "recipient"
	| "subject"
	| "date"
	| "file_name"
	| "domain"
	| "thread_id"
	| "attachment_name"
	| "room_name"
	| "participant"
	| "file_reference"
	| "identifier"
	| "period"
	| "path"
	| "task";

export interface Clue {
	readonly kind: ClueKind;
	readonly value: string;
	readonly origin: "content" | "metadata" | "inferred";
	readonly excerptId: ExcerptId;
	readonly quote: string;
}

export interface Candidate {
	readonly resource: Resource;
	readonly excerpts: readonly Excerpt[];
	readonly clues: readonly Clue[];
}

export interface RelationDiagnostic {
	readonly code: string;
	readonly severity: "info" | "warning" | "error";
	readonly message: string;
	readonly resourceId?: ResourceId;
}

export interface ModelUsage {
	readonly inputTokens?: number;
	readonly outputTokens?: number;
	readonly totalTokens?: number;
}

export interface ModelInfo {
	readonly provider: string;
	readonly modelId: string;
}

export interface OperationStats {
	readonly durationMs: number;
	readonly retrievalCalls: number;
	readonly modelCalls: number;
	readonly usage?: ModelUsage;
}

export interface OperationResult<T> {
	readonly data: T;
	readonly diagnostics: readonly RelationDiagnostic[];
	readonly stats: OperationStats;
}

export interface PreparedAnchors {
	readonly anchors: readonly AnchorReference[];
	readonly excerpts: readonly Excerpt[];
	readonly clues: readonly Clue[];
	readonly diagnostics: readonly RelationDiagnostic[];
}

export interface CandidateBatch {
	readonly anchors: readonly AnchorReference[];
	readonly anchorExcerpts: readonly Excerpt[];
	readonly anchorClues: readonly Clue[];
	readonly candidates: readonly Candidate[];
	readonly diagnostics: readonly RelationDiagnostic[];
	readonly retrievalCalls: number;
	readonly durationMs: number;
	readonly truncated: boolean;
}

export interface JudgeInput {
	readonly project: Project;
	readonly anchorExcerpts: readonly Excerpt[];
	readonly anchorClues: readonly Clue[];
	readonly candidates: readonly Candidate[];
}

export interface EvidenceReference {
	readonly excerptId: ExcerptId;
	readonly quote: string;
}

export interface ModelDecision {
	readonly resourceId: ResourceId;
	readonly relation: RelationType;
	readonly modelConfidence: number;
	readonly evidence: readonly EvidenceReference[];
}

export interface JudgeBatch {
	readonly decisions: readonly ModelDecision[];
	readonly model: ModelInfo;
	readonly diagnostics: readonly RelationDiagnostic[];
	readonly modelCalls: number;
	readonly durationMs: number;
	readonly usage?: ModelUsage;
}

export interface ValidEvidence extends EvidenceReference {
	readonly status: "valid";
	readonly resourceId: ResourceId;
	readonly contentVersion: ContentVersion;
	readonly location: SourceLocation;
}

export interface InvalidEvidence extends EvidenceReference {
	readonly status: "invalid";
	readonly code: "unknown_excerpt" | "quote_not_found" | "empty_quote" | "version_mismatch" | "resource_mismatch";
	readonly message: string;
}

export type CheckedEvidence = ValidEvidence | InvalidEvidence;

export interface AutoDecision {
	readonly projectId: ProjectId;
	readonly resourceId: ResourceId;
	readonly relation: RelationType;
	readonly modelConfidence: number;
	readonly evidence: readonly CheckedEvidence[];
	readonly validationStatus: "valid" | "invalid" | "not_applicable";
	readonly contentVersion: ContentVersion;
	readonly contextVersion: ContextVersion;
	readonly judgedAt: string;
	readonly model: ModelInfo;
	readonly diagnostics?: readonly RelationDiagnostic[];
}

export interface Override {
	readonly projectId: ProjectId;
	readonly resourceId: ResourceId;
	readonly state: OverrideState;
	readonly updatedAt?: string;
}

export type ResourceObservation =
	| {
			readonly resourceId: ResourceId;
			readonly status: "present";
			readonly contentVersion: ContentVersion;
			readonly viewIds: readonly string[];
	  }
	| { readonly resourceId: ResourceId; readonly status: "missing" | "unreadable"; readonly message: string };

export type Freshness = "current" | "stale" | "unverified" | "missing";

export interface ObservedProjectContext {
	readonly contextVersion: ContextVersion;
	readonly contextVerified: boolean;
	readonly anchors: readonly AnchorReference[];
	readonly diagnostics: readonly RelationDiagnostic[];
}

export interface ScopeEntry {
	readonly resource: Resource;
	readonly decision?: AutoDecision;
	readonly override: OverrideState;
	readonly freshness: Freshness;
	readonly included: boolean;
	readonly inclusionSource: "manual" | "automatic" | "none";
	readonly reason: string;
	readonly permittedEvidence: readonly ValidEvidence[];
}

export interface ProjectSnapshot {
	readonly project: Project;
	readonly resources: readonly Resource[];
	readonly autoDecisions: readonly AutoDecision[];
	readonly overrides: readonly Override[];
}

export interface ProjectScope {
	readonly projectId: ProjectId;
	readonly contextVersion: ContextVersion;
	readonly entries: readonly ScopeEntry[];
	readonly diagnostics: readonly RelationDiagnostic[];
}

export interface BuildRelationsData {
	readonly projectId: ProjectId;
	readonly contextVersion: ContextVersion;
	readonly candidateCount: number;
	readonly decisionCount: number;
	readonly storedCount: number;
	readonly invalidEvidenceCount: number;
	readonly truncated: boolean;
	readonly decisions: readonly AutoDecision[];
}

export interface ProjectSearchItem {
	readonly resource: Resource;
	readonly relation?: RelationType;
	readonly override: OverrideState;
	readonly freshness: Freshness;
	readonly scopeApplied: "excerpt" | "resource";
	readonly excerpts: readonly Excerpt[];
	readonly evidence: readonly ValidEvidence[];
	readonly score?: number;
}

export interface ProjectSearchData {
	readonly projectId: ProjectId;
	readonly query?: string;
	readonly items: readonly ProjectSearchItem[];
	readonly staleResourceIds: readonly ResourceId[];
	readonly excludedResourceIds: readonly ResourceId[];
	readonly scopeComplete: boolean;
}

export type RelationsCommand =
	| "relations.project.add"
	| "relations.project.list"
	| "relations.build"
	| "relations.show"
	| "relations.correct";

export interface RelationsSuccess<T> extends OperationResult<T> {
	readonly ok: true;
	readonly schemaVersion: typeof RELATIONS_SCHEMA_VERSION;
	readonly command: RelationsCommand;
}

export interface RelationsFailure {
	readonly ok: false;
	readonly error: string;
}
