import type { RetrievalMethod } from "../retrieval/types.ts";

export type { RetrievalMethod } from "../retrieval/types.ts";

export interface DatasourceSkillDescriptor {
	readonly name: string;
	readonly id?: string;
	readonly type: string;
	readonly description: string;
	readonly capabilities: readonly string[];
	readonly tags: readonly string[];
	readonly status: "active" | "stub";
	readonly requiresExternalCli?: boolean;
	readonly datasourceId?: string;
	readonly instanceId?: string;
	readonly instances?: readonly string[];
}

export interface DatasourceIndexOptions {
	readonly signal?: AbortSignal;
}

export interface SearchFilterSpec {
	readonly name: string;
	readonly description: string;
	readonly values: readonly { readonly id: string; readonly detail?: string }[];
}

export interface DatasourceSkill {
	describe(): DatasourceSkillDescriptor;
	polling(): PollingMetadata;
	index(options?: DatasourceIndexOptions): Promise<DatasourceIndexResult>;
	retrievalMethods(): readonly RetrievalMethod[];
	describeSources(): readonly SourceDescription[];
	skillManifest(): DatasourceSkillManifest;
	searchFilters?(): Promise<readonly SearchFilterSpec[]>;
	attachmentRoots?(): readonly DatasourceAttachmentRoot[];
	grep?(pattern: string, options?: DatasourceGrepOptions): Promise<readonly DatasourceGrepHit[]>;
}

export interface DatasourceGrepOptions {
	readonly literal?: boolean;
	readonly ignoreCase?: boolean;
	readonly context?: number;
	readonly limit?: number;
	readonly maxPerSource?: number;
	readonly scope?: string;
	readonly signal?: AbortSignal;
}

export interface DatasourceGrepHit {
	readonly source: string;
	readonly content: string;
	readonly lineNumber?: number;
	readonly lineEnd?: number;
	readonly label?: string;
	readonly metadata?: Readonly<Record<string, unknown>>;
}

export interface DatasourceAttachmentRoot {
	readonly id: string;
	readonly path: string;
	readonly description: string;
}

export interface DatasourceSkillManifest {
	readonly name: string;
	readonly description: string;
	readonly content: string;
}

export interface DatasourceInstance {
	readonly id: string;
	readonly skill: DatasourceSkill;
	readonly descriptor: DatasourceSkillDescriptor;
	readonly sourcePath: string;
	readonly polling?: PollingMetadata;
}

export interface PollingMetadata {
	readonly mode: "none" | "poll" | "cron";
	readonly intervalMs?: number;
	readonly cronExpr?: string;
	readonly lastIndexedAt?: number;
	readonly lastPolledAt?: number;
	readonly lastError?: string;
}

export interface DatasourceIndexOk {
	readonly ok: true;
	readonly instanceId: string;
	readonly skill: string;
	readonly chunkCount: number;
	readonly indexedAt: number;
	readonly diagnostics: readonly DatasourceDiagnostic[];
	readonly attempts?: number;
}

export interface DatasourceIndexFail {
	readonly ok: false;
	readonly instanceId: string;
	readonly skill: string;
	readonly indexedAt: number;
	readonly diagnostics: readonly DatasourceDiagnostic[];
	readonly error?: string;
	readonly code?: DatasourceDiagnosticCode;
	readonly message?: string;
	readonly attempts?: number;
}

export type DatasourceIndexResult = DatasourceIndexOk | DatasourceIndexFail;

export type DatasourceDiagnosticCode =
	| "datasource-unavailable"
	| "datasource-cli-error"
	| "datasource-empty"
	| "datasource-rate-limited"
	| "datasource-auth-error"
	| "datasource-embedding-egress-rejected"
	| "datasource-index-failed"
	| "datasource-index-partial"
	| "datasource-permission-denied"
	| "datasource-remote-embedding-rejected";

export interface DatasourceDiagnostic {
	readonly code: DatasourceDiagnosticCode;
	readonly severity: "info" | "warning" | "error";
	readonly message: string;
	readonly instanceId?: string;
	readonly source?: string;
}

export interface SourceDescription {
	readonly source: string;
	readonly datasourceId?: string;
	readonly skill?: string;
	readonly instanceId?: string;
	readonly chunkId?: string;
	readonly contentType?: string;
	readonly metadata: Readonly<Record<string, unknown>>;
}
