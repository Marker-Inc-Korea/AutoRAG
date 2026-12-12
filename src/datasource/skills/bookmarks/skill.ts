import { windowFromOptions } from "../../../retrieval/time-window.ts";
import type {
	RetrievalMethod,
	RetrievalMethodDescriptor,
	RetrievalOptions,
	RetrievalResult,
} from "../../../retrieval/types.ts";
import type { DatasourceChunkStore } from "../../chunk-store.ts";
import {
	ConnectorDatasourceSkill,
	type ConnectorSkillDefinition,
	type ConnectorSkillOptions,
} from "../../connector-skill.ts";
import { datasourceSourceHasFragment, datasourceSourcePath, matchesDatasourceScope } from "../../scope.ts";
import type { DatasourceGrepHit, DatasourceGrepOptions, SourceDescription } from "../../types.ts";
import { BookmarksConnector, type BookmarksConnectorOptions } from "./connector.ts";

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

function isOpaqueSource(source: string): boolean {
	return (
		source.startsWith("/") &&
		!datasourceSourceHasFragment(source) &&
		!source.includes("\\") &&
		!/^[A-Za-z]:/u.test(source)
	);
}

function normalizedAllowedScopes(policy: BookmarksAccessPolicy): readonly string[] | undefined {
	if (policy.allowedScopes === undefined) return undefined;
	return policy.allowedScopes
		.map((entry) => entry.trim())
		.filter((entry) => entry.length > 0 && !datasourceSourceHasFragment(entry));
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

function matchesAllowedScopes(source: string, policy: BookmarksAccessPolicy): boolean {
	if (!isOpaqueSource(source)) return false;
	const allowed = normalizedAllowedScopes(policy);
	if (allowed !== undefined) {
		if (allowed.length === 0) return false;
		return allowed.some((scope) => matchesDatasourceScope(source, scope));
	}
	if (policy.defaultDeny === true && policy.allowedTags === undefined) {
		return false;
	}
	return true;
}

function isSourceAuthorized(
	source: string,
	userScope: string | undefined,
	skillTags: readonly string[],
	policy: BookmarksAccessPolicy,
): boolean {
	if (!isTagAuthorized(skillTags, policy)) return false;
	if (userScope !== undefined && datasourceSourceHasFragment(userScope)) return false;
	if (!matchesAllowedScopes(source, policy)) return false;
	return matchesDatasourceScope(source, userScope);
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

	async retrieve(query: string, options: RetrievalOptions): Promise<RetrievalResult[]> {
		const trimmed = query.trim();
		if (trimmed.length === 0) return [];
		if (!isTagAuthorized(this.options.tags, this.options.access)) return [];
		if (options.scope !== undefined && datasourceSourceHasFragment(options.scope)) return [];
		const topK = options.topK ?? DEFAULT_TOP_K;
		const hasScopeConstraint = options.scope !== undefined || this.options.access.allowedScopes !== undefined;
		const searchLimit = hasScopeConstraint
			? Math.max(this.options.store.chunks().length, topK)
			: Math.max(topK * 3, topK);
		const hits = this.options.store.search(trimmed, searchLimit, windowFromOptions(options));
		const { skillName, instanceId } = this.options;
		const base = datasourceSourcePath(skillName, instanceId);
		const mapped: RetrievalResult[] = [];
		for (const { chunk, score } of hits) {
			const source =
				chunk.hierarchy.length > 0
					? `${base}/${chunk.hierarchy.join("/")}/chunks/${chunk.chunkId}`
					: datasourceSourcePath(skillName, instanceId, chunk.chunkId);
			if (!isSourceAuthorized(source, options.scope, this.options.tags, this.options.access)) continue;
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
		if (!isTagAuthorized(this.tags, this.access)) return [];
		if (options?.scope !== undefined && datasourceSourceHasFragment(options.scope)) return [];
		const requestedLimit = Math.max(1, Math.floor(options?.limit ?? 100));
		const innerLimit =
			this.access.allowedScopes !== undefined
				? Math.max(this.store.chunks().length * 10, requestedLimit)
				: requestedLimit;
		const hits = await super.grep(pattern, { ...options, limit: innerLimit });
		return hits
			.filter((hit) => isSourceAuthorized(hit.source, options?.scope, this.tags, this.access))
			.slice(0, requestedLimit);
	}

	override describeSources(): readonly SourceDescription[] {
		if (!isTagAuthorized(this.tags, this.access)) return [];
		const descriptions = super.describeSources();
		const allowed = normalizedAllowedScopes(this.access);
		if (allowed === undefined) {
			if (this.access.defaultDeny === true && this.access.allowedTags === undefined) return [];
			return descriptions.filter((entry) => isOpaqueSource(entry.source));
		}
		if (allowed.length === 0) return [];
		return descriptions.filter((entry) => {
			if (!isOpaqueSource(entry.source)) return false;
			if (entry.metadata.hierarchy === undefined) {
				return allowed.some((scope) => matchesDatasourceScope(scope, entry.source));
			}
			return allowed.some((scope) => matchesDatasourceScope(entry.source, scope));
		});
	}
}
