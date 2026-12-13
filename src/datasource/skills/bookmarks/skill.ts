import { bm25Scores, tokenize } from "../../../retrieval/bm25.ts";
import { inTimeWindow, type TimeWindow, windowFromOptions } from "../../../retrieval/time-window.ts";
import type {
	RetrievalMethod,
	RetrievalMethodDescriptor,
	RetrievalOptions,
	RetrievalResult,
} from "../../../retrieval/types.ts";
import type { DatasourceChunkStore, ScoredChunk, StoredChunk } from "../../chunk-store.ts";
import {
	ConnectorDatasourceSkill,
	type ConnectorSkillDefinition,
	type ConnectorSkillOptions,
} from "../../connector-skill.ts";
import { compileGrepPattern, matchLinesInText } from "../../grep.ts";
import { datasourceSourceHasFragment, datasourceSourcePath, matchesDatasourceScope } from "../../scope.ts";
import type { DatasourceGrepHit, DatasourceGrepOptions, SourceDescription } from "../../types.ts";
import { BookmarksConnector, type BookmarksConnectorOptions } from "./connector.ts";
import {
	bookmarkScopeCanMatchInstance,
	matchesRawBookmarkHierarchy,
	normalizeBookmarkScope,
	parseBookmarkScope,
} from "./scope.ts";
import { sanitizeBookmarkTitle, sanitizeBookmarkUrl } from "./url.ts";

export const BOOKMARKS_SKILL_DEFINITION: ConnectorSkillDefinition = {
	skillName: "bookmarks",
	skillType: "chromium-bookmarks",
	description: "Chromium browser bookmarks datasource",
	capabilities: ["bookmarks", "local", "polling", "scoped"],
	defaultTags: ["bookmarks", "browser"],
	contentType: "bookmark",
	manifestDescription:
		"Search indexed browser bookmarks from Chrome, Arc, Brave, and Edge. Use for questions about saved links, reading lists, or bookmark folders.",
	manifestNotes: [
		"Sources encode browser, profile, and folder hierarchy (e.g. /bookmarks/<instance>/<browser>/<profile>/<folder>/chunks/<id>) so scope can narrow to a specific browser or bookmark folder.",
	],
};

export interface BookmarksAccessPolicy {
	readonly defaultDeny?: boolean;
	readonly allowedTags?: readonly string[];
	readonly allowedScopes?: readonly string[];
}

export interface BookmarksSkillOptions extends Omit<ConnectorSkillOptions, "connector">, BookmarksAccessPolicy {
	readonly connector?: BookmarksConnector;
	readonly connectorOptions?: BookmarksConnectorOptions;
}

interface BookmarksLexicalMethodOptions {
	readonly skillName: string;
	readonly skillType: string;
	readonly instanceId: string;
	readonly tags: readonly string[];
	readonly store: DatasourceChunkStore;
	readonly access: BookmarksAccessPolicy;
}

const DEFAULT_TOP_K = 20;

type SanitizedChunkResult =
	| { readonly ok: false }
	| { readonly ok: true; readonly chunk: StoredChunk; readonly changed: boolean };

interface SanitizedStoreSnapshot {
	readonly hasLegacy: boolean;
	readonly chunks: readonly StoredChunk[];
}

const SANITIZED_STORE_CACHE = new WeakMap<readonly StoredChunk[], SanitizedStoreSnapshot>();

function sanitizeStoredBookmarkChunk(chunk: StoredChunk): SanitizedChunkResult {
	const rawUrl = chunk.metadata.url;
	if (typeof rawUrl !== "string") return { ok: true, chunk, changed: false };
	const sanitized = sanitizeBookmarkUrl(rawUrl);
	if (sanitized === undefined) return { ok: false };
	const title = chunk.title === undefined ? undefined : sanitizeBookmarkTitle(chunk.title, rawUrl, sanitized.url);
	let content = chunk.content.replaceAll(rawUrl, sanitized.url).replaceAll(rawUrl.trim(), sanitized.url);
	if (chunk.title !== undefined && title !== undefined && title !== chunk.title) {
		content = content.replaceAll(chunk.title, title);
	}
	const changed = sanitized.url !== rawUrl || title !== chunk.title || content !== chunk.content;
	if (!changed) return { ok: true, chunk, changed: false };
	return {
		ok: true,
		changed: true,
		chunk: {
			...chunk,
			...(title !== undefined ? { title } : {}),
			content,
			metadata: {
				...chunk.metadata,
				url: sanitized.url,
				host: sanitized.host,
			},
		},
	};
}

function sanitizeBookmarkStoreChunks(rawChunks: readonly StoredChunk[]): SanitizedStoreSnapshot {
	const cached = SANITIZED_STORE_CACHE.get(rawChunks);
	if (cached !== undefined) return cached;
	let hasLegacy = false;
	const clean: StoredChunk[] = [];
	for (const chunk of rawChunks) {
		const res = sanitizeStoredBookmarkChunk(chunk);
		if (!res.ok) {
			hasLegacy = true;
			continue;
		}
		if (res.changed) hasLegacy = true;
		clean.push(res.chunk);
	}
	const snapshot: SanitizedStoreSnapshot = {
		hasLegacy,
		chunks: hasLegacy ? clean : rawChunks,
	};
	SANITIZED_STORE_CACHE.set(rawChunks, snapshot);
	return snapshot;
}

function searchSanitizedChunks(
	chunks: readonly StoredChunk[],
	query: string,
	topK: number,
	window?: TimeWindow,
): readonly ScoredChunk[] {
	if (tokenize(query).length === 0 || chunks.length === 0 || topK <= 0) return [];
	const scores = bm25Scores(
		query,
		chunks.map((chunk) => `${chunk.title ?? ""} ${chunk.content}`),
	);
	const scored: ScoredChunk[] = [];
	for (const [index, chunk] of chunks.entries()) {
		const score = scores[index] ?? 0;
		if (score <= 0) continue;
		if (window !== undefined && chunk.publishedAt !== undefined && !inTimeWindow(chunk.publishedAt, window)) {
			continue;
		}
		scored.push({ chunk, score });
	}
	const placed = (item: ScoredChunk): number => (window === undefined || item.chunk.publishedAt !== undefined ? 0 : 1);
	scored.sort((a, b) => placed(a) - placed(b) || b.score - a.score || a.chunk.chunkId.localeCompare(b.chunk.chunkId));
	return scored.slice(0, topK);
}

interface NormalizedAllowedScope {
	readonly scope: string;
	readonly rawSegments?: readonly (readonly [number, string])[];
}

function isOpaqueSource(source: string): boolean {
	return (
		source.startsWith("/") &&
		!datasourceSourceHasFragment(source) &&
		!source.includes("\\") &&
		!/^[A-Za-z]:/u.test(source)
	);
}

function normalizedAllowedScopes(
	policy: BookmarksAccessPolicy,
	skillName: string,
	instanceId: string,
): readonly NormalizedAllowedScope[] | undefined {
	if (policy.allowedScopes === undefined) return undefined;
	const normalized: NormalizedAllowedScope[] = [];
	for (const entry of policy.allowedScopes) {
		const trimmed = entry.trim();
		if (trimmed.length === 0) continue;
		const parsed = parseBookmarkScope(trimmed, skillName, instanceId);
		if (parsed.ok && parsed.scope !== undefined) {
			normalized.push({
				scope: parsed.scope,
				...(parsed.rawSegments !== undefined ? { rawSegments: parsed.rawSegments } : {}),
			});
		}
	}
	return normalized;
}

function isTagAuthorized(skillTags: readonly string[], policy: BookmarksAccessPolicy): boolean {
	if (policy.allowedTags !== undefined) {
		const allowed = new Set(
			policy.allowedTags.map((tag) => tag.trim().toLowerCase()).filter((tag) => tag.length > 0),
		);
		if (allowed.size === 0) return false;
		return skillTags.some((tag) => allowed.has(tag.trim().toLowerCase()));
	}
	if (policy.defaultDeny === true && policy.allowedScopes === undefined) {
		return false;
	}
	return true;
}

function matchesAllowedScopes(
	source: string,
	metadata: Readonly<Record<string, unknown>>,
	policy: BookmarksAccessPolicy,
	skillName: string,
	instanceId: string,
): boolean {
	if (!isOpaqueSource(source)) return false;
	const allowed = normalizedAllowedScopes(policy, skillName, instanceId);
	if (allowed !== undefined) {
		if (allowed.length === 0) return false;
		return allowed.some(
			(entry) =>
				matchesDatasourceScope(source, entry.scope) && matchesRawBookmarkHierarchy(entry.rawSegments, metadata),
		);
	}
	if (policy.defaultDeny === true && policy.allowedTags === undefined) {
		return false;
	}
	return true;
}

function isSourceAuthorized(
	source: string,
	metadata: Readonly<Record<string, unknown>>,
	userScope: string | undefined,
	skillTags: readonly string[],
	policy: BookmarksAccessPolicy,
	skillName: string,
	instanceId: string,
): boolean {
	if (!isTagAuthorized(skillTags, policy)) return false;
	const parsedUserScope = parseBookmarkScope(userScope, skillName, instanceId);
	if (!parsedUserScope.ok) return false;
	if (!matchesAllowedScopes(source, metadata, policy, skillName, instanceId)) return false;
	return (
		matchesDatasourceScope(source, parsedUserScope.scope) &&
		matchesRawBookmarkHierarchy(parsedUserScope.rawSegments, metadata)
	);
}

export class BookmarksLexicalMethod implements RetrievalMethod {
	private readonly options: BookmarksLexicalMethodOptions;

	constructor(options: BookmarksLexicalMethodOptions) {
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

	normalizeScope(scope: string | undefined): string | undefined {
		return normalizeBookmarkScope(scope, this.options.skillName, this.options.instanceId);
	}

	async retrieve(query: string, options: RetrievalOptions): Promise<RetrievalResult[]> {
		const trimmed = query.trim();
		if (trimmed.length === 0) return [];
		if (!isTagAuthorized(this.options.tags, this.options.access)) return [];
		const { skillName, instanceId } = this.options;
		const parsedScope = parseBookmarkScope(options.scope, skillName, instanceId);
		if (!parsedScope.ok) return [];
		const topK = options.topK ?? DEFAULT_TOP_K;
		const prepared = sanitizeBookmarkStoreChunks(this.options.store.chunks());
		const hasScopeConstraint = parsedScope.scope !== undefined || this.options.access.allowedScopes !== undefined;
		const searchLimit = hasScopeConstraint ? Math.max(prepared.chunks.length, topK) : Math.max(topK * 3, topK);
		const window = windowFromOptions(options);
		const hits = prepared.hasLegacy
			? searchSanitizedChunks(prepared.chunks, trimmed, searchLimit, window)
			: this.options.store.search(trimmed, searchLimit, window);
		const base = datasourceSourcePath(skillName, instanceId);
		const mapped: RetrievalResult[] = [];
		for (const { chunk, score } of hits) {
			const source =
				chunk.hierarchy.length > 0
					? `${base}/${chunk.hierarchy.join("/")}/chunks/${chunk.chunkId}`
					: datasourceSourcePath(skillName, instanceId, chunk.chunkId);
			if (
				!isSourceAuthorized(
					source,
					chunk.metadata,
					options.scope,
					this.options.tags,
					this.options.access,
					skillName,
					instanceId,
				)
			) {
				continue;
			}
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
			if (mapped.length >= topK) break;
		}
		return mapped;
	}
}

export class BookmarksSkill extends ConnectorDatasourceSkill {
	private readonly access: BookmarksAccessPolicy;

	constructor(options: BookmarksSkillOptions = {}) {
		const { connector, connectorOptions, defaultDeny, allowedTags, allowedScopes, ...rest } = options;
		super(BOOKMARKS_SKILL_DEFINITION, {
			...rest,
			connector: connector ?? new BookmarksConnector(connectorOptions ?? {}),
		});
		const effectiveDefaultDeny = defaultDeny ?? connectorOptions?.defaultDeny;
		const effectiveAllowedTags = allowedTags ?? connectorOptions?.allowedTags;
		const effectiveAllowedScopes = allowedScopes ?? connectorOptions?.allowedScopes;
		this.access = {
			...(effectiveDefaultDeny !== undefined ? { defaultDeny: effectiveDefaultDeny } : {}),
			...(effectiveAllowedTags !== undefined ? { allowedTags: effectiveAllowedTags } : {}),
			...(effectiveAllowedScopes !== undefined ? { allowedScopes: effectiveAllowedScopes } : {}),
		};
	}

	override retrievalMethods(): readonly RetrievalMethod[] {
		return [
			new BookmarksLexicalMethod({
				skillName: this.definition.skillName,
				skillType: this.definition.skillType,
				instanceId: this.instanceId,
				tags: this.tags,
				store: this.store,
				access: this.access,
			}),
		];
	}

	override async grep(pattern: string, options?: DatasourceGrepOptions): Promise<readonly DatasourceGrepHit[]> {
		if (pattern.length === 0) return [];
		if (!isTagAuthorized(this.tags, this.access)) return [];
		const parsedScope = parseBookmarkScope(options?.scope, this.definition.skillName, this.instanceId);
		if (!parsedScope.ok) return [];
		options?.signal?.throwIfAborted();
		const matcher = compileGrepPattern(pattern, {
			literal: options?.literal,
			ignoreCase: options?.ignoreCase,
		});
		const requestedLimit = Math.max(1, Math.floor(options?.limit ?? 100));
		const maxPerSource = Math.max(1, Math.floor(options?.maxPerSource ?? 10));
		const context = Math.min(20, Math.max(0, Math.floor(options?.context ?? 0)));
		const hits: DatasourceGrepHit[] = [];
		const perDoc = new Map<string, number>();

		const prepared = sanitizeBookmarkStoreChunks(this.store.chunks());
		for (const clean of prepared.chunks) {
			const used = perDoc.get(clean.docId) ?? 0;
			if (used >= maxPerSource) continue;
			const hierarchy = clean.hierarchy.length > 0 ? clean.hierarchy : [clean.docId];
			const source = `${datasourceSourcePath(this.definition.skillName, this.instanceId)}/${hierarchy.join("/")}`;
			if (
				!isSourceAuthorized(
					source,
					clean.metadata,
					options?.scope,
					this.tags,
					this.access,
					this.definition.skillName,
					this.instanceId,
				)
			) {
				continue;
			}
			const matched = matchLinesInText(
				clean.content,
				matcher,
				context,
				Math.min(maxPerSource - used, requestedLimit - hits.length),
			);
			for (const item of matched) {
				perDoc.set(clean.docId, (perDoc.get(clean.docId) ?? 0) + 1);
				hits.push({
					source,
					content: item.snippet,
					lineNumber: item.lineNumber,
					lineEnd: item.lineEnd,
					...(clean.title !== undefined ? { label: clean.title } : {}),
					metadata: {
						...clean.metadata,
						datasourceId: this.definition.skillName,
						instanceId: this.instanceId,
						chunkId: clean.chunkId,
						docId: clean.docId,
						...(clean.publishedAt !== undefined ? { publishedAt: clean.publishedAt } : {}),
					},
				});
				if (hits.length >= requestedLimit) return hits;
			}
		}
		return hits;
	}

	override describeSources(): readonly SourceDescription[] {
		if (!isTagAuthorized(this.tags, this.access)) return [];
		const prepared = sanitizeBookmarkStoreChunks(this.store.chunks());
		const allowed = normalizedAllowedScopes(this.access, this.definition.skillName, this.instanceId);
		if (allowed === undefined && this.access.defaultDeny === true && this.access.allowedTags === undefined) {
			return [];
		}
		if (allowed !== undefined && allowed.length === 0) return [];
		const base = datasourceSourcePath(this.definition.skillName, this.instanceId);
		const validHierarchies = new Set<string>();
		for (const chunk of prepared.chunks) {
			if (chunk.hierarchy.length === 0) continue;
			const chunkSource = `${base}/${chunk.hierarchy.join("/")}/chunks/${chunk.chunkId}`;
			if (!isOpaqueSource(chunkSource)) continue;
			if (
				allowed !== undefined &&
				!allowed.some(
					(entry) =>
						matchesDatasourceScope(chunkSource, entry.scope) &&
						matchesRawBookmarkHierarchy(entry.rawSegments, chunk.metadata),
				)
			) {
				continue;
			}
			validHierarchies.add(chunk.hierarchy.join("/"));
		}
		const descriptions = super.describeSources().filter((entry) => {
			if (!isOpaqueSource(entry.source)) return false;
			if (entry.metadata.hierarchy === undefined) {
				if (allowed === undefined) return true;
				return allowed.some((item) => bookmarkScopeCanMatchInstance(item.scope, entry.source));
			}
			const hierarchy = entry.metadata.hierarchy as readonly string[];
			return validHierarchies.has(hierarchy.join("/"));
		});
		return descriptions;
	}
}
