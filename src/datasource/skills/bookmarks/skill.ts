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

export interface BookmarksSkillOptions extends Omit<ConnectorSkillOptions, "connector"> {
	readonly connector?: BookmarksConnector;
	readonly connectorOptions?: BookmarksConnectorOptions;
}

interface BookmarksLexicalMethodOptions {
	readonly skillName: string;
	readonly skillType: string;
	readonly instanceId: string;
	readonly tags: readonly string[];
	readonly store: DatasourceChunkStore;
}

const DEFAULT_TOP_K = 20;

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
		if (options.scope !== undefined && datasourceSourceHasFragment(options.scope)) return [];
		const topK = options.topK ?? DEFAULT_TOP_K;
		const searchLimit =
			options.scope !== undefined ? Math.max(this.options.store.chunks().length, topK) : Math.max(topK * 3, topK);
		const hits = this.options.store.search(trimmed, searchLimit, windowFromOptions(options));
		const { skillName, instanceId } = this.options;
		const base = datasourceSourcePath(skillName, instanceId);
		const mapped: RetrievalResult[] = [];
		for (const { chunk, score } of hits) {
			const source =
				chunk.hierarchy.length > 0
					? `${base}/${chunk.hierarchy.join("/")}/chunks/${chunk.chunkId}`
					: datasourceSourcePath(skillName, instanceId, chunk.chunkId);
			if (!matchesDatasourceScope(source, options.scope)) continue;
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
	constructor(options: BookmarksSkillOptions = {}) {
		const { connector, connectorOptions, ...rest } = options;
		super(BOOKMARKS_SKILL_DEFINITION, {
			...rest,
			connector: connector ?? new BookmarksConnector(connectorOptions ?? {}),
		});
	}

	override retrievalMethods(): readonly RetrievalMethod[] {
		return [
			new BookmarksLexicalMethod({
				skillName: this.definition.skillName,
				skillType: this.definition.skillType,
				instanceId: this.instanceId,
				tags: this.tags,
				store: this.store,
			}),
		];
	}
}
