import type { RetrievalMethod, RetrievalOptions, RetrievalResult } from "../retrieval/types.ts";
import { datasourceSearchToolName } from "./tool-naming.ts";
import type {
	DatasourceGrepHit,
	DatasourceGrepOptions,
	DatasourceIndexOptions,
	DatasourceIndexResult,
	DatasourcePreview,
	DatasourcePreviewOptions,
	DatasourceSkill,
	DatasourceSkillDescriptor,
	DatasourceSkillManifest,
	SearchFilterSpec,
	SourceDescription,
} from "./types.ts";

export interface AliasDatasourceSkillOptions {
	readonly alias: string;
	readonly channelIds?: readonly string[];
	readonly channelNames?: readonly string[];
}

export class AliasedDatasourceSkill implements DatasourceSkill {
	private readonly skill: DatasourceSkill;
	private readonly alias: string;
	private readonly originalId: string;
	private readonly channelIds: ReadonlySet<string>;
	private readonly channelNames: ReadonlySet<string>;
	readonly grep?: (pattern: string, options?: DatasourceGrepOptions) => Promise<readonly DatasourceGrepHit[]>;
	readonly preview?: (source: string, options?: DatasourcePreviewOptions) => Promise<DatasourcePreview | null>;

	constructor(skill: DatasourceSkill, options: AliasDatasourceSkillOptions) {
		this.skill = skill;
		this.alias = options.alias;
		this.originalId = skill.describe().name;
		this.channelIds = new Set(options.channelIds ?? []);
		this.channelNames = new Set(options.channelNames ?? []);
		if (typeof skill.grep === "function") {
			this.grep = async (pattern, grepOptions) => {
				const innerOptions: DatasourceGrepOptions = {
					...grepOptions,
					scope: rewriteScope(grepOptions?.scope, this.alias, this.originalId),
				};
				const hits = await this.skill.grep!(pattern, innerOptions);
				return hits
					.filter((hit) => this.matchesMetadataChannel(hit.metadata ?? {}))
					.map((hit) => ({
						...hit,
						source: rewriteSource(hit.source, this.originalId, this.alias),
						...(hit.metadata !== undefined ? { metadata: { ...hit.metadata, datasourceId: this.alias } } : {}),
					}));
			};
		}
		if (typeof skill.preview === "function") {
			this.preview = async (source, previewOptions) => {
				const innerSource = rewriteScope(source, this.alias, this.originalId) ?? source;
				const preview = await this.skill.preview!(innerSource, previewOptions);
				if (preview === null) return null;
				if (
					preview.kind === "chat" &&
					this.alias !== this.originalId &&
					preview.subtitle?.startsWith(`${this.originalId} · `)
				) {
					return {
						...preview,
						subtitle: `${this.alias}${preview.subtitle.slice(this.originalId.length)}`,
					};
				}
				return preview;
			};
		}
	}

	close(): void {
		(this.skill as { close?(): void }).close?.();
	}

	describe(): DatasourceSkillDescriptor {
		const descriptor = this.skill.describe();
		return {
			...descriptor,
			name: this.alias,
			id: this.alias,
			datasourceId: this.alias,
			description: `${descriptor.description} (${this.alias})`,
		};
	}

	polling() {
		return this.skill.polling();
	}

	async index(options?: DatasourceIndexOptions): Promise<DatasourceIndexResult> {
		const result = await this.skill.index(options);
		return {
			...result,
			skill: this.alias,
			diagnostics: result.diagnostics.map((diagnostic) => ({
				...diagnostic,
				source: diagnostic.source === undefined ? undefined : this.alias,
			})),
		};
	}

	retrievalMethods(): readonly RetrievalMethod[] {
		return this.skill.retrievalMethods().map((method) => ({
			describe: () => {
				const descriptor = method.describe();
				return {
					...descriptor,
					name: rewriteMethodName(descriptor.name, this.originalId, this.alias),
					datasourceId: this.alias,
				};
			},
			retrieve: async (query: string, options: RetrievalOptions) => {
				const originalOptions = {
					...options,
					scope: rewriteScope(options.scope, this.alias, this.originalId),
				};
				const results = await method.retrieve(query, originalOptions);
				return results.filter((result) => this.matchesChannel(result)).map((result) => this.rewriteResult(result));
			},
			...(method.normalizeScope !== undefined
				? {
						normalizeScope: (scope: string | undefined) => {
							if (scope === undefined) return undefined;
							const trimmed = scope.trim();
							const aliasRoot = `/${this.alias}`;
							const originalRoot = `/${this.originalId}`;
							const targetsAlias = trimmed === aliasRoot || trimmed.startsWith(`${aliasRoot}/`);
							if (
								!targetsAlias &&
								this.alias !== this.originalId &&
								(trimmed === originalRoot || trimmed.startsWith(`${originalRoot}/`))
							) {
								return scope;
							}
							const inner = targetsAlias ? rewriteScope(trimmed, this.alias, this.originalId) : trimmed;
							const normalized = method.normalizeScope!(inner);
							if (normalized === undefined) return undefined;
							return targetsAlias ? rewriteSource(normalized, this.originalId, this.alias) : normalized;
						},
					}
				: {}),
		}));
	}

	searchFilters(): Promise<readonly SearchFilterSpec[]> {
		return this.skill.searchFilters?.() ?? Promise.resolve([]);
	}

	describeSources(): readonly SourceDescription[] {
		return this.skill.describeSources().map((source) => ({
			...source,
			source: rewriteSource(source.source, this.originalId, this.alias),
			datasourceId: this.alias,
			skill: this.alias,
			metadata: { ...source.metadata, datasourceId: this.alias },
		}));
	}

	skillManifest(): DatasourceSkillManifest {
		const manifest = this.skill.skillManifest();
		const selection =
			this.channelIds.size === 0 && this.channelNames.size === 0
				? "Channel selection: all channels/chats are searchable by default."
				: `Channel selection: only these configured channels/chats are searchable: ${[
						...this.channelIds,
						...this.channelNames,
					].join(", ")}.`;
		const rewritten = rewriteManifestText(manifest.content, this.originalId, this.alias);
		return {
			name: `datasource-${this.alias}`,
			description: `${manifest.description} Connection alias: ${this.alias}.`,
			content: `${manifestToolName(rewritten, this.originalId, this.alias)}\n\n${selection}`,
		};
	}

	private matchesChannel(result: RetrievalResult): boolean {
		return this.matchesMetadataChannel(result.metadata);
	}

	private matchesMetadataChannel(metadata: Readonly<Record<string, unknown>>): boolean {
		if (this.channelIds.size === 0 && this.channelNames.size === 0) return true;
		const ids = [metadata.channelId, metadata.parentChannelId, metadata.chatId, metadata.roomId].filter(
			(value): value is string => typeof value === "string" && value.length > 0,
		);
		const names = [metadata.channelName, metadata.parentChannelName, metadata.chatName, metadata.roomName].filter(
			(value): value is string => typeof value === "string" && value.length > 0,
		);
		return ids.some((id) => this.channelIds.has(id)) || names.some((name) => this.channelNames.has(name));
	}

	private rewriteResult(result: RetrievalResult): RetrievalResult {
		const method =
			typeof result.metadata.method === "string"
				? rewriteMethodName(result.metadata.method, this.originalId, this.alias)
				: result.metadata.method;
		return {
			...result,
			id: `${this.alias}:${result.id}`,
			source: rewriteSource(result.source, this.originalId, this.alias),
			metadata: {
				...result.metadata,
				...(method !== undefined ? { method } : {}),
				datasourceId: this.alias,
			},
		};
	}
}

function rewriteSource(value: string, originalId: string, alias: string): string {
	const root = `/${originalId}`;
	if (value === root) return `/${alias}`;
	return value.startsWith(`${root}/`) ? `/${alias}${value.slice(root.length)}` : value;
}

function rewriteManifestText(value: string, originalId: string, alias: string): string {
	return value
		.replaceAll(`/${originalId}/`, `/${alias}/`)
		.replaceAll(`datasource-${originalId}`, `datasource-${alias}`);
}

function manifestToolName(content: string, originalId: string, alias: string): string {
	return content.replaceAll(datasourceSearchToolName(originalId), datasourceSearchToolName(alias));
}

function rewriteScope(scope: string | undefined, alias: string, originalId: string): string | undefined {
	return scope === undefined ? undefined : rewriteSource(scope, alias, originalId);
}

function rewriteMethodName(name: string, originalId: string, alias: string): string {
	return name.startsWith(`${originalId}-`) ? `${alias}${name.slice(originalId.length)}` : `${alias}-${name}`;
}
