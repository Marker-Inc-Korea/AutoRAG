import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import type { Embedder, EmbeddingIdentity } from "../embedding/embedder.ts";
import type {
	RetrievalMethod,
	RetrievalMethodDescriptor,
	RetrievalOptions,
	RetrievalResult,
} from "../retrieval/types.ts";
import { type DatasourceChunkStore, datasourceChunkStorePath, type StoredChunk } from "./chunk-store.ts";
import { boundDiagnosticText } from "./connector.ts";
import {
	type ConnectorChunkFilter,
	ConnectorDatasourceSkill,
	type ConnectorSkillDefinition,
	type ConnectorSkillOptions,
	matchesChunkScope,
} from "./connector-skill.ts";
import { datasourceSourcePath } from "./scope.ts";
import type { DatasourceIndexOptions, DatasourceIndexResult } from "./types.ts";

export interface ConnectorSemanticSyncOk {
	readonly ok: true;
	readonly embedded: number;
}

export interface ConnectorSemanticSyncFail {
	readonly ok: false;
	readonly message: string;
}

interface VectorEntry {
	readonly hash: string;
	readonly vector: readonly number[];
}

interface PersistedVectors {
	readonly version: number;
	readonly identity: EmbeddingIdentity;
	readonly entries: Record<string, VectorEntry>;
}

const VECTORS_VERSION = 1;

function contentHash(chunk: StoredChunk): string {
	return createHash("sha256")
		.update(`${chunk.title ?? ""}\n${chunk.content}`)
		.digest("hex");
}

function sameIdentity(a: EmbeddingIdentity, b: EmbeddingIdentity): boolean {
	return a.provider === b.provider && a.model === b.model && a.dimension === b.dimension;
}

function cosine(a: readonly number[], b: readonly number[]): number {
	let dot = 0;
	let normA = 0;
	let normB = 0;
	const length = Math.min(a.length, b.length);
	for (let i = 0; i < length; i += 1) {
		const x = a[i] ?? 0;
		const y = b[i] ?? 0;
		dot += x * y;
		normA += x * x;
		normB += y * y;
	}
	if (normA === 0 || normB === 0) return 0;
	return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

export class ConnectorSemanticIndex {
	private readonly statePath: string | undefined;
	private identity: EmbeddingIdentity | undefined;
	private entries: Record<string, VectorEntry> = {};
	private loaded = false;

	constructor(options: { readonly statePath?: string } = {}) {
		this.statePath = options.statePath;
	}

	async sync(
		chunks: readonly StoredChunk[],
		embedder: Embedder,
	): Promise<ConnectorSemanticSyncOk | ConnectorSemanticSyncFail> {
		this.ensureLoaded();
		let identity: EmbeddingIdentity;
		try {
			identity = await embedder.identity();
		} catch (error) {
			return { ok: false, message: error instanceof Error ? error.message : String(error) };
		}
		if (this.identity === undefined || !sameIdentity(this.identity, identity)) {
			this.entries = {};
			this.identity = identity;
		}
		const currentIds = new Set(chunks.map((chunk) => chunk.chunkId));
		for (const chunkId of Object.keys(this.entries)) {
			if (!currentIds.has(chunkId)) delete this.entries[chunkId];
		}
		const pending = chunks.filter((chunk) => {
			const entry = this.entries[chunk.chunkId];
			return entry === undefined || entry.hash !== contentHash(chunk);
		});
		if (pending.length === 0) {
			this.persist();
			return { ok: true, embedded: 0 };
		}
		let vectors: readonly (readonly number[])[];
		try {
			vectors = await embedder.embed(
				pending.map((chunk) => `${chunk.title ?? ""}\n${chunk.content}`),
				{ role: "document" },
			);
		} catch (error) {
			return { ok: false, message: error instanceof Error ? error.message : String(error) };
		}
		if (vectors.length !== pending.length) {
			return { ok: false, message: `embedder returned ${vectors.length} vectors for ${pending.length} chunks` };
		}
		for (const [index, chunk] of pending.entries()) {
			const vector = vectors[index] ?? [];
			this.entries[chunk.chunkId] = { hash: contentHash(chunk), vector };
		}
		this.persist();
		return { ok: true, embedded: pending.length };
	}

	searchByVector(
		queryVector: readonly number[],
		topK: number,
		currentChunks?: ReadonlyMap<string, StoredChunk>,
	): readonly { chunkId: string; score: number }[] {
		this.ensureLoaded();
		const scored: { chunkId: string; score: number }[] = [];
		for (const [chunkId, entry] of Object.entries(this.entries)) {
			if (currentChunks !== undefined) {
				const chunk = currentChunks.get(chunkId);
				if (chunk === undefined || entry.hash !== contentHash(chunk)) continue;
			}
			const score = cosine(queryVector, entry.vector);
			if (score > 0) scored.push({ chunkId, score });
		}
		scored.sort((a, b) => b.score - a.score || a.chunkId.localeCompare(b.chunkId));
		return scored.slice(0, topK);
	}

	private ensureLoaded(): void {
		if (this.loaded) return;
		this.loaded = true;
		if (this.statePath === undefined || !existsSync(this.statePath)) return;
		try {
			const parsed = JSON.parse(readFileSync(this.statePath, "utf8")) as PersistedVectors;
			if (parsed.version !== VECTORS_VERSION || typeof parsed.entries !== "object" || parsed.entries === null)
				return;
			if (typeof parsed.identity?.dimension !== "number") return;
			this.identity = parsed.identity;
			this.entries = { ...parsed.entries };
		} catch {}
	}

	private persist(): void {
		if (this.statePath === undefined) return;
		if (this.identity === undefined) return;
		try {
			mkdirSync(dirname(this.statePath), { recursive: true });
			const payload: PersistedVectors = {
				version: VECTORS_VERSION,
				identity: this.identity,
				entries: this.entries,
			};
			writeFileSync(this.statePath, `${JSON.stringify(payload)}\n`, "utf8");
		} catch {}
	}
}

export interface ConnectorSemanticMethodOptions {
	readonly skillName: string;
	readonly skillType: string;
	readonly instanceId: string;
	readonly tags: readonly string[];
	readonly store: DatasourceChunkStore;
	readonly index: ConnectorSemanticIndex;
	readonly embedder: Embedder;
	readonly chunkFilter?: ConnectorChunkFilter;
}

const DEFAULT_TOP_K = 20;

export class ConnectorSemanticMethod implements RetrievalMethod {
	private readonly options: ConnectorSemanticMethodOptions;

	constructor(options: ConnectorSemanticMethodOptions) {
		this.options = options;
	}

	describe(): RetrievalMethodDescriptor {
		const { skillName, skillType, tags } = this.options;
		return {
			name: `${skillName}-semantic`,
			type: "vector",
			description: `Semantic retrieval over embedded ${skillType} chunks`,
			status: "active",
			capabilities: ["semantic", "scoped", "path-opaque-sources"],
			datasourceId: skillName,
			tags: [...tags],
		};
	}

	async retrieve(query: string, options: RetrievalOptions): Promise<RetrievalResult[]> {
		const trimmed = query.trim();
		if (trimmed.length === 0) return [];
		const topK = options.topK ?? DEFAULT_TOP_K;
		if (topK <= 0) return [];
		let queryVector: readonly number[] | undefined;
		try {
			queryVector = (await this.options.embedder.embed([trimmed], { role: "query" }))[0];
		} catch {
			return [];
		}
		if (queryVector === undefined) return [];
		const { skillName, instanceId, chunkFilter } = this.options;
		const activeFilters =
			options.filters !== undefined && Object.keys(options.filters).length > 0 ? options.filters : undefined;
		const byChunkId = new Map<string, StoredChunk>();
		for (const chunk of this.options.store.chunks()) {
			if (!matchesChunkScope(skillName, instanceId, chunk, options.scope)) continue;
			if (activeFilters !== undefined && chunkFilter !== undefined && !chunkFilter(chunk, activeFilters)) continue;
			byChunkId.set(chunk.chunkId, chunk);
		}
		const hits = this.options.index.searchByVector(queryVector, topK, byChunkId);
		const mapped: RetrievalResult[] = [];
		for (const { chunkId, score } of hits) {
			const chunk = byChunkId.get(chunkId);
			if (chunk === undefined) continue;
			const source = datasourceSourcePath(skillName, instanceId, chunk.chunkId);
			mapped.push({
				id: `${skillName}:${instanceId}:${chunk.chunkId}`,
				content: chunk.content,
				source,
				score,
				metadata: {
					...chunk.metadata,
					method: `${skillName}-semantic`,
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

export interface ConnectorSemanticOptions {
	readonly enabled?: boolean;
	readonly embedder?: Embedder;
	readonly statePath?: string;
}

export interface SemanticConnectorSkillOptions extends ConnectorSkillOptions {
	readonly semantic?: ConnectorSemanticOptions;
}

const DEFAULT_INSTANCE_ID = "default";

export function connectorDataPath(
	workspaceRoot: string | undefined,
	skillName: string,
	instanceId: string | undefined,
	file: string,
): string | undefined {
	if (workspaceRoot === undefined) return undefined;
	return join(dirname(datasourceChunkStorePath(workspaceRoot, skillName, instanceId ?? DEFAULT_INSTANCE_ID)), file);
}

export class SemanticConnectorSkill extends ConnectorDatasourceSkill {
	private readonly semanticIndex: ConnectorSemanticIndex | undefined;
	private readonly semanticEmbedder: Embedder | undefined;
	private readonly semanticMethod: ConnectorSemanticMethod | undefined;

	constructor(definition: ConnectorSkillDefinition, options: SemanticConnectorSkillOptions) {
		const { semantic, ...rest } = options;
		super(definition, rest);
		if (semantic?.enabled !== false && semantic?.embedder !== undefined) {
			this.semanticIndex = new ConnectorSemanticIndex({
				statePath:
					semantic.statePath ??
					connectorDataPath(options.workspaceRoot, definition.skillName, options.instanceId, "vectors.json"),
			});
			this.semanticEmbedder = semantic.embedder;
			this.semanticMethod = new ConnectorSemanticMethod({
				skillName: this.describe().name,
				skillType: definition.skillType,
				instanceId: this.instanceId,
				tags: this.describe().tags,
				store: this.store,
				index: this.semanticIndex,
				embedder: this.semanticEmbedder,
				chunkFilter: this.chunkFilter,
			});
		}
	}

	override async index(options?: DatasourceIndexOptions): Promise<DatasourceIndexResult> {
		const result = await super.index(options);
		if (!result.ok || this.semanticIndex === undefined || this.semanticEmbedder === undefined) return result;
		const sync = await this.semanticIndex.sync(this.store.chunks(), this.semanticEmbedder);
		if (sync.ok) return result;
		return {
			...result,
			diagnostics: [
				...result.diagnostics,
				{
					code: "datasource-index-failed" as const,
					severity: "warning" as const,
					message: boundDiagnosticText(`semantic-unavailable: ${sync.message}`),
					instanceId: this.instanceId,
					source: this.describe().name,
				},
			],
		};
	}

	override retrievalMethods(): readonly RetrievalMethod[] {
		const methods = super.retrievalMethods();
		return this.semanticMethod === undefined ? methods : [...methods, this.semanticMethod];
	}
}
