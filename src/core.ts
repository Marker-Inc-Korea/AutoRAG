import { randomUUID } from "node:crypto";
import type {
	AutoRAGAgentOptions,
	AutoRAGRefreshOptions,
	AutoRAGRefreshResult,
	AutoRAGRefreshStatus,
	AutoRAGWatchRefreshHandle,
	AutoRAGWatchRefreshOptions,
} from "./agent/agent.ts";
import { AutoRAGAgent } from "./agent/agent.ts";
import type { AutoRAGResultsDetails } from "./agent/results.ts";
import {
	recordStructuredResultsSession as persistStructuredResultsSession,
	type SearchDocumentsResponse,
} from "./agent/search-documents.ts";
import { buildAgentOptions, type CliConfig, type ResolveConfigInput, resolveConfig } from "./cli/config.ts";
import type { ConvertAndRelateResult, FileeConvertRequest } from "./convert/index.ts";
import type { DatasourcePreview, DatasourcePreviewOptions } from "./datasource/types.ts";
import type { LightFindSearchRequest, LightFindSearchResult } from "./lightfind/index.ts";
import type { MemorySchema } from "./memory/memory.ts";
import { RetrievalMemory } from "./memory/memory.ts";
import type { MinSyncSyncResult } from "./minsync/types.ts";
import type { ParsedMirrorSyncResult } from "./mirror/sync.ts";
import type { RetrievalEngine } from "./retrieval/engine.ts";
import type { DatasourceCatalogEntry, RetrievalSelection } from "./retrieval/selection.ts";
import type {
	RetrievalDiagnostic,
	RetrievalOptions,
	RetrievalResult,
	RetrievalUnsearchedSurface,
	RetrievalWindowReport,
} from "./retrieval/types.ts";

export interface AutoRAGLiteOptions {
	readonly flags?: ResolveConfigInput["flags"];
	readonly env?: NodeJS.ProcessEnv;
	readonly cwd?: string;
	readonly readOnly?: boolean;
}

export class AutoRAGLite {
	readonly config: CliConfig;
	private readonly agent: AutoRAGAgent;
	private readonly retrievalEngine: RetrievalEngine;
	private readonly memory: RetrievalMemory;

	constructor(config: CliConfig) {
		this.config = config;
		const agentOptions: Omit<AutoRAGAgentOptions, "model"> = {
			...buildAgentOptions(config),
			hostContext: { surface: "sdk" },
		};
		this.agent = new AutoRAGAgent(agentOptions);
		this.retrievalEngine = this.agent.getRetrievalEngine();
		this.memory = new RetrievalMemory({ storagePath: config.memoryPath });
		this.memory.load();
	}

	refresh(force = false, options?: AutoRAGRefreshOptions): Promise<AutoRAGRefreshResult> {
		return this.agent.refresh(force, options);
	}

	index(force = false, options?: AutoRAGRefreshOptions): Promise<AutoRAGRefreshResult> {
		return this.refresh(force, options);
	}

	getRefreshStatus(): Promise<AutoRAGRefreshStatus> {
		return this.agent.getRefreshStatus();
	}

	status(): Promise<AutoRAGRefreshStatus> {
		return this.getRefreshStatus();
	}

	syncParsedMirrors(force = false): Promise<ParsedMirrorSyncResult> {
		return this.agent.syncParsedMirrors(force);
	}

	refreshVisual(
		force = false,
		options?: Omit<AutoRAGRefreshOptions, "methods" | "skipVisual">,
	): Promise<AutoRAGRefreshResult> {
		return this.agent.refreshVisual(force, options);
	}

	syncMinSync(): Promise<MinSyncSyncResult | undefined> {
		return this.agent.syncMinSync();
	}

	startWatchRefresh(options?: AutoRAGWatchRefreshOptions): AutoRAGWatchRefreshHandle {
		return this.agent.startWatchRefresh(options);
	}

	getRetrievalEngine(): RetrievalEngine {
		return this.retrievalEngine;
	}

	listDatasources(): DatasourceCatalogEntry[] {
		return this.agent.listDatasources();
	}

	previewDatasource(source: string, options?: DatasourcePreviewOptions): Promise<DatasourcePreview | null> {
		return this.agent.previewDatasource(source, options);
	}

	searchSelected(
		query: string,
		selection: RetrievalSelection = {},
		options?: RetrievalOptions,
	): Promise<{
		results: RetrievalResult[];
		diagnostics: RetrievalDiagnostic[];
		unsearched: RetrievalUnsearchedSurface[];
		window?: RetrievalWindowReport;
	}> {
		return this.retrievalEngine.retrieveSelected(query, selection, options);
	}

	searchLightfind(request: LightFindSearchRequest): Promise<LightFindSearchResult> {
		return this.agent.searchLightfind(request);
	}

	retrieve(
		query: string,
		options?: RetrievalOptions,
	): Promise<{
		results: RetrievalResult[];
		diagnostics: RetrievalDiagnostic[];
		unsearched: RetrievalUnsearchedSurface[];
		window?: RetrievalWindowReport;
	}> {
		return this.retrievalEngine.retrieve(query, options);
	}

	retrieveByMethod(
		query: string,
		options?: RetrievalOptions,
	): Promise<{
		byMethod: Map<string, RetrievalResult[]>;
		diagnostics: RetrievalDiagnostic[];
		unsearched: RetrievalUnsearchedSurface[];
		window?: RetrievalWindowReport;
	}> {
		return this.retrievalEngine.retrieveByMethod(query, options);
	}

	recordStructuredResultsSession(
		sessionId: string,
		query: string,
		details: AutoRAGResultsDetails,
	): SearchDocumentsResponse {
		return persistStructuredResultsSession(sessionId, query, details, this.memory);
	}

	recordReport(query: string, details: AutoRAGResultsDetails): SearchDocumentsResponse {
		return this.recordStructuredResultsSession(randomUUID(), query, details);
	}

	getMemorySchema(): MemorySchema {
		return structuredClone(this.memory.getSchema());
	}

	convertFiles(request: FileeConvertRequest, signal?: AbortSignal): Promise<ConvertAndRelateResult> {
		return this.agent.convertFiles(request, signal);
	}

	listFileConversions(from?: string, signal?: AbortSignal): Promise<string> {
		return this.agent.listFileConversions(from, signal);
	}
}

export function createAutoRAGLite(options: AutoRAGLiteOptions = {}): AutoRAGLite {
	const input: ResolveConfigInput = { flags: options.flags ?? {} };
	if (options.env !== undefined) input.env = options.env;
	if (options.cwd !== undefined) input.cwd = options.cwd;
	if (options.readOnly !== undefined) input.readOnly = options.readOnly;
	return new AutoRAGLite(resolveConfig(input));
}

export type {
	IndexSchedule,
	PowerPolicy,
	PowerSource,
	ScheduleDay,
	ScheduleDecision,
	ScheduleDenyReason,
} from "./agent/index-schedule.ts";
export {
	checkIndexSchedule,
	detectPowerSource,
	evaluateIndexSchedule,
	validateIndexSchedule,
} from "./agent/index-schedule.ts";
export type {
	AgentModelAuth,
	AgentModelConfig,
	AgentModelResolutionSource,
	CliConfig,
	MinSyncMethodConfig,
	NormalizedIndexingConfig,
	RawIndexingMethods,
	ResolveAgentModelOptions,
	ResolveConfigInput,
	ResolvedAgentModel,
	ResolvedAgentModelDetailed,
	ResolvedAgentModelRole,
	ResolvedConfigPath,
} from "./cli/config.ts";
export {
	AUTORAG_HOME_ENV,
	AUTORAG_HOME_POINTER_FILENAME,
	autoRAGHomePointerPath,
	buildAgentOptions,
	ConfigError,
	DEFAULT_CONFIG_FILENAME,
	defaultAutoRAGHome,
	LEGACY_CONFIG_FILENAME,
	normalizeEmbedder,
	normalizeIndexingConfig,
	normalizeLegacyConfigPaths,
	readAutoRAGHomePointer,
	readRawConfigObject,
	resolveAgentModel,
	resolveAgentModelDetailed,
	resolveAutoRAGHome,
	resolveConfig,
	resolveConfigPath,
	resolveConfigReadOnly,
	resolveModel,
	rewriteRelocatedConfigPaths,
	writeAutoRAGHomePointer,
	writeConfigObject,
	writeDefaultConfig,
} from "./cli/config.ts";
export type {
	DatasourcePreview,
	DatasourcePreviewAttachment,
	DatasourcePreviewMessage,
	DatasourcePreviewMessageRole,
	DatasourcePreviewOptions,
} from "./datasource/types.ts";
