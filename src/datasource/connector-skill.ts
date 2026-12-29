import { windowFromOptions } from "../retrieval/time-window.ts";
import type {
	RetrievalMethod,
	RetrievalMethodDescriptor,
	RetrievalOptions,
	RetrievalResult,
} from "../retrieval/types.ts";
import { DatasourceChunkStore, type StoredChunk } from "./chunk-store.ts";
import type { ConnectorDocument, DatasourceConnector } from "./connector.ts";
import { boundDiagnosticText, connectorFailureToDiagnosticCode } from "./connector.ts";
import { compileGrepPattern, matchLinesInText } from "./grep.ts";
import { datasourceChunkFilter, datasourceSourcePath, matchesDatasourceScope } from "./scope.ts";
import { datasourceSearchToolName } from "./tool-naming.ts";
import type {
	DatasourceDiagnostic,
	DatasourceDiagnosticCode,
	DatasourceGrepHit,
	DatasourceGrepOptions,
	DatasourceIndexOptions,
	DatasourceIndexResult,
	DatasourceSkill,
	DatasourceSkillDescriptor,
	DatasourceSkillManifest,
	PollingMetadata,
	SourceDescription,
} from "./types.ts";

export interface ConnectorSkillDefinition {
	readonly skillName: string;
	readonly skillType: string;
	readonly description: string;
	readonly capabilities: readonly string[];
	readonly requiresExternalCli?: boolean;
	readonly defaultTags: readonly string[];
	readonly contentType: string;
	readonly manifestDescription: string;
	readonly manifestNotes?: readonly string[];
	readonly nativeCliNote?: string;
}

export type ConnectorChunkFilter = (
	chunk: StoredChunk,
	filters: Readonly<Record<string, readonly string[]>>,
) => boolean;

export function matchesChunkScope(
	skillName: string,
	instanceId: string,
	chunk: StoredChunk,
	scope: string | undefined,
): boolean {
	if (scope === undefined) return true;
	const byChunkId = datasourceChunkFilter(skillName, instanceId, scope);
	if (byChunkId(chunk.chunkId)) return true;
	if (chunk.hierarchy.length > 0) {
		const hierarchySource = `${datasourceSourcePath(skillName, instanceId)}/${chunk.hierarchy.join("/")}`;
		if (matchesDatasourceScope(hierarchySource, scope)) return true;
	}
	return false;
}

export interface ConnectorSkillOptions {
	readonly connector: DatasourceConnector;
	readonly skillName?: string;
	readonly instanceId?: string;
	readonly instances?: readonly string[];
	readonly pollingIntervalMs?: number;
	readonly tags?: readonly string[];
	readonly lastIndexedAt?: number;
	readonly workspaceRoot?: string;
	readonly maxChunkChars?: number;
	readonly prechunked?: boolean;
	readonly chunkFilter?: ConnectorChunkFilter;
	readonly dedupeWindowMs?: number;
}

const DEFAULT_POLLING_INTERVAL_MS = 15 * 60 * 1000;
const DEFAULT_INSTANCE_ID = "default";

export class ConnectorDatasourceSkill implements DatasourceSkill {
	protected readonly definition: ConnectorSkillDefinition;
	protected readonly connector: DatasourceConnector;
	protected readonly instanceId: string;
	protected readonly instances: readonly string[];
	protected readonly pollingIntervalMs: number;
	protected readonly tags: readonly string[];
	protected readonly store: DatasourceChunkStore;
	protected readonly chunkFilter: ConnectorChunkFilter | undefined;
	protected readonly dedupeWindowMs: number;
	private lastIndexedAt: number | undefined;
	private lastPolledAt: number | undefined;
	private lastError: string | undefined;
	private readonly seenDocs = new Map<string, number>();

	constructor(definition: ConnectorSkillDefinition, options: ConnectorSkillOptions) {
		this.definition =
			options.skillName === undefined
				? definition
				: {
						...definition,
						skillName: options.skillName,
						description: `${definition.description} (${options.skillName})`,
					};
		this.connector = options.connector;
		this.instanceId = options.instanceId ?? DEFAULT_INSTANCE_ID;
		this.instances =
			options.instances !== undefined && options.instances.length > 0 ? options.instances : [this.instanceId];
		this.pollingIntervalMs = options.pollingIntervalMs ?? DEFAULT_POLLING_INTERVAL_MS;
		this.tags = options.tags ?? definition.defaultTags;
		this.lastIndexedAt = options.lastIndexedAt;
		this.chunkFilter = options.chunkFilter;
		this.dedupeWindowMs = options.dedupeWindowMs ?? 0;
		this.store = new DatasourceChunkStore({
			skillName: definition.skillName,
			instanceId: this.instanceId,
			workspaceRoot: options.workspaceRoot,
			maxChunkChars: options.maxChunkChars,
			prechunked: options.prechunked,
		});
	}

	describe(): DatasourceSkillDescriptor {
		return {
			name: this.definition.skillName,
			id: this.definition.skillName,
			type: this.definition.skillType,
			description: this.definition.description,
			capabilities: this.definition.capabilities,
			...(this.definition.requiresExternalCli === true ? { requiresExternalCli: true } : {}),
			tags: this.tags,
			status: "active",
			datasourceId: this.definition.skillName,
			instanceId: this.instanceId,
			instances: this.instances,
		};
	}

	polling(): PollingMetadata {
		return {
			mode: this.pollingIntervalMs > 0 ? "poll" : "none",
			...(this.pollingIntervalMs > 0 ? { intervalMs: this.pollingIntervalMs } : {}),
			lastIndexedAt: this.lastIndexedAt,
			...(this.lastPolledAt !== undefined ? { lastPolledAt: this.lastPolledAt } : {}),
			...(this.lastError !== undefined ? { lastError: this.lastError } : {}),
		};
	}

	async index(options?: DatasourceIndexOptions): Promise<DatasourceIndexResult> {
		this.lastPolledAt = Date.now();
		let fetched: Awaited<ReturnType<DatasourceConnector["fetch"]>>;
		try {
			fetched = await this.connector.fetch(options?.signal);
		} catch {
			return this.fail("datasource-unavailable", "connector failed unexpectedly");
		}
		if (!fetched.ok) {
			const code = connectorFailureToDiagnosticCode(fetched.reason);
			const message = boundDiagnosticText(fetched.message ?? fetched.reason);
			return this.fail(code, `${fetched.reason}: ${message}`);
		}
		const documents = this.applyDedupeWindow(fetched.documents);
		const changed = fetched.changed !== false;
		const incremental = fetched.deletedDocIds !== undefined;
		const chunkCount = !changed
			? this.store.chunks().length
			: incremental
				? this.store.updateDocuments(documents, fetched.deletedDocIds)
				: this.store.replaceDocuments(documents);
		this.lastIndexedAt = Date.now();
		this.lastError = undefined;
		const diagnostics: DatasourceDiagnostic[] = (fetched.warnings ?? []).map((warning) => ({
			code: "datasource-index-failed",
			severity: "warning",
			message: boundDiagnosticText(warning),
			instanceId: this.instanceId,
			source: this.definition.skillName,
		}));
		if (chunkCount === 0) {
			diagnostics.push({
				code: "datasource-empty",
				severity: "info",
				message: "datasource fetch returned no indexable documents",
				instanceId: this.instanceId,
				source: this.definition.skillName,
			});
		}
		return {
			ok: true,
			instanceId: this.instanceId,
			skill: this.definition.skillName,
			chunkCount,
			indexedAt: this.lastIndexedAt,
			diagnostics,
		};
	}

	retrievalMethods(): readonly RetrievalMethod[] {
		return [
			new ConnectorLexicalMethod({
				skillName: this.definition.skillName,
				skillType: this.definition.skillType,
				instanceId: this.instanceId,
				tags: this.tags,
				store: this.store,
				chunkFilter: this.chunkFilter,
			}),
		];
	}

	async grep(pattern: string, options?: DatasourceGrepOptions): Promise<readonly DatasourceGrepHit[]> {
		if (pattern.length === 0) return [];
		options?.signal?.throwIfAborted();
		const matcher = compileGrepPattern(pattern, {
			literal: options?.literal,
			ignoreCase: options?.ignoreCase,
		});
		const limit = Math.max(1, Math.floor(options?.limit ?? 100));
		const maxPerSource = Math.max(1, Math.floor(options?.maxPerSource ?? 10));
		const context = Math.min(20, Math.max(0, Math.floor(options?.context ?? 0)));
		const hits: DatasourceGrepHit[] = [];
		const perDoc = new Map<string, number>();

		for (const chunk of this.store.chunks()) {
			const used = perDoc.get(chunk.docId) ?? 0;
			if (used >= maxPerSource) continue;
			const hierarchy = chunk.hierarchy.length > 0 ? chunk.hierarchy : [chunk.docId];
			const source = `${datasourceSourcePath(this.definition.skillName, this.instanceId)}/${hierarchy.join("/")}`;
			if (!matchesDatasourceScope(source, options?.scope)) continue;
			const matched = matchLinesInText(
				chunk.content,
				matcher,
				context,
				Math.min(maxPerSource - used, limit - hits.length),
			);
			for (const item of matched) {
				perDoc.set(chunk.docId, (perDoc.get(chunk.docId) ?? 0) + 1);
				hits.push({
					source,
					content: item.snippet,
					lineNumber: item.lineNumber,
					lineEnd: item.lineEnd,
					...(chunk.title !== undefined ? { label: chunk.title } : {}),
					metadata: {
						...chunk.metadata,
						datasourceId: this.definition.skillName,
						instanceId: this.instanceId,
						chunkId: chunk.chunkId,
						docId: chunk.docId,
						...(chunk.publishedAt !== undefined ? { publishedAt: chunk.publishedAt } : {}),
					},
				});
				if (hits.length >= limit) return hits;
			}
		}
		return hits;
	}

	describeSources(): readonly SourceDescription[] {
		const out: SourceDescription[] = this.instances.map((instanceId) => ({
			source: datasourceSourcePath(this.definition.skillName, instanceId),
			datasourceId: this.definition.skillName,
			skill: this.definition.skillName,
			instanceId,
			contentType: this.definition.contentType,
			metadata: {
				datasourceId: this.definition.skillName,
				instanceId,
				tags: this.tags,
			},
		}));
		for (const hierarchy of this.store.hierarchies()) {
			if (hierarchy.length === 0) continue;
			out.push({
				source: `${datasourceSourcePath(this.definition.skillName, this.instanceId)}/${hierarchy.join("/")}`,
				datasourceId: this.definition.skillName,
				skill: this.definition.skillName,
				instanceId: this.instanceId,
				contentType: this.definition.contentType,
				metadata: {
					datasourceId: this.definition.skillName,
					instanceId: this.instanceId,
					hierarchy,
				},
			});
		}
		return out;
	}

	skillManifest(): DatasourceSkillManifest {
		const skillName = this.definition.skillName;
		const instanceScopes = this.instances
			.map((instanceId) => `- \`${datasourceSourcePath(skillName, instanceId)}\``)
			.join("\n");
		const cadence =
			this.pollingIntervalMs > 0
				? `roughly every ${Math.round(this.pollingIntervalMs / 60000)} minute(s) when auto-refresh runs`
				: "on manual refresh only";
		return {
			name: `datasource-${skillName}`,
			description: this.definition.manifestDescription,
			content: [
				`# ${this.definition.description} (${this.definition.skillType})`,
				"",
				"## When to use",
				this.definition.manifestDescription,
				"",
				"## Indexing",
				`Indexing is server-managed and refreshed ${cadence}. You do not trigger indexing; just search.`,
				"",
				"## How to search",
				`Call the dedicated \`${datasourceSearchToolName(skillName)}\` tool with a natural-language \`query\`. Optionally pass \`topK\` and a narrowing \`scope\`. Available authorized scopes:`,
				instanceScopes.length > 0 ? instanceScopes : "- (no authorized instances)",
				"",
				"`scope` can only narrow within already-authorized scopes; it can never widen access.",
				"",
				"## Native CLI",
				this.definition.nativeCliNote ??
					"This datasource has no external search CLI: its connector indexes into AutoRAG's local chunk store, so the dedicated tool is the search path.",
				"",
				"## Output rules",
				`Datasource source identifiers such as \`/${skillName}/<instance>/chunks/<id>\` are stable and traceable. Result metadata may carry real file paths or account identifiers; you may cite them in the visible answer when they help the user locate the underlying item. Privacy is the operator's responsibility: run AutoRAG with a local LLM if results must not leave this machine.`,
				...(this.definition.manifestNotes !== undefined && this.definition.manifestNotes.length > 0
					? ["", ...this.definition.manifestNotes]
					: []),
			].join("\n"),
		};
	}

	private applyDedupeWindow(documents: readonly ConnectorDocument[]): readonly ConnectorDocument[] {
		if (this.dedupeWindowMs <= 0) return documents;
		const now = Date.now();
		for (const [docId, seenAt] of this.seenDocs) {
			if (now - seenAt > this.dedupeWindowMs) this.seenDocs.delete(docId);
		}
		const out: ConnectorDocument[] = [];
		const inBatch = new Set<string>();
		for (const document of documents) {
			if (inBatch.has(document.docId)) continue;
			inBatch.add(document.docId);
			this.seenDocs.set(document.docId, now);
			out.push(document);
		}
		return out;
	}

	private fail(code: DatasourceDiagnosticCode, message: string): DatasourceIndexResult {
		const sanitized = boundDiagnosticText(message);
		this.lastError = sanitized;
		const diagnostic: DatasourceDiagnostic = {
			code,
			severity: code === "datasource-unavailable" || code === "datasource-empty" ? "warning" : "error",
			message: sanitized,
			instanceId: this.instanceId,
			source: this.definition.skillName,
		};
		return {
			ok: false,
			instanceId: this.instanceId,
			skill: this.definition.skillName,
			indexedAt: Date.now(),
			diagnostics: [diagnostic],
			error: sanitized,
			code,
			message: sanitized,
		};
	}
}

interface ConnectorLexicalMethodOptions {
	readonly skillName: string;
	readonly skillType: string;
	readonly instanceId: string;
	readonly tags: readonly string[];
	readonly store: DatasourceChunkStore;
	readonly chunkFilter?: ConnectorChunkFilter;
}

const DEFAULT_TOP_K = 20;

export class ConnectorLexicalMethod implements RetrievalMethod {
	private readonly options: ConnectorLexicalMethodOptions;

	constructor(options: ConnectorLexicalMethodOptions) {
		this.options = options;
	}

	describe(): RetrievalMethodDescriptor {
		const { skillName, skillType, tags } = this.options;
		return {
			name: `${skillName}-lexical`,
			type: "bm25",
			description: `Lexical retrieval over indexed ${skillType} chunks`,
			status: "active",
			capabilities: ["lexical", "scoped", "path-opaque-sources"],
			datasourceId: skillName,
			tags: [...tags],
		};
	}

	async retrieve(query: string, options: RetrievalOptions): Promise<RetrievalResult[]> {
		const trimmed = query.trim();
		if (trimmed.length === 0) return [];
		const topK = options.topK ?? DEFAULT_TOP_K;
		const { skillName, instanceId, chunkFilter } = this.options;
		const activeFilters =
			options.filters !== undefined && Object.keys(options.filters).length > 0 ? options.filters : undefined;
		const hits = this.options.store.search(trimmed, topK, windowFromOptions(options), (_chunkId, chunk) => {
			if (!matchesChunkScope(skillName, instanceId, chunk, options.scope)) return false;
			if (activeFilters !== undefined && chunkFilter !== undefined && !chunkFilter(chunk, activeFilters))
				return false;
			return true;
		});
		const mapped: RetrievalResult[] = [];
		for (const { chunk, score } of hits) {
			const source = datasourceSourcePath(skillName, instanceId, chunk.chunkId);
			mapped.push({
				id: `${skillName}:${instanceId}:${chunk.chunkId}`,
				content: chunk.content,
				source,
				score,
				metadata: {
					...chunk.metadata,
					method: `${skillName}-lexical`,
					datasourceId: skillName,
					instanceId,
					chunkId: chunk.chunkId,
					...(chunk.title !== undefined ? { title: chunk.title } : {}),
					...(chunk.hierarchy.length > 0 ? { hierarchy: chunk.hierarchy.join("/") } : {}),
					...(chunk.publishedAt !== undefined ? { publishedAt: chunk.publishedAt } : {}),
				},
			});
		}
		return mapped;
	}
}
