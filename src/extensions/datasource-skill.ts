import type { StoredChunk } from "../datasource/chunk-store.ts";
import { type ConnectorSemanticOptions, SemanticConnectorSkill } from "../datasource/connector-semantic.ts";
import type {
	DatasourceGrepHit,
	DatasourceGrepOptions,
	DatasourcePreview,
	DatasourcePreviewOptions,
	SearchFilterSpec,
} from "../datasource/types.ts";
import type {
	RetrievalMethod,
	RetrievalMethodDescriptor,
	RetrievalOptions,
	RetrievalResult,
} from "../retrieval/types.ts";
import { type ExtensionHealthcheckResult, StdioJsonDatasourceConnector } from "./datasource-protocol.ts";
import type { ExtensionSecretManager } from "./secrets.ts";
import type { DatasourceFilterSpec, ExtensionManifest, InstalledExtensionRecord } from "./types.ts";

export interface ExtensionDatasourceSkillOptions {
	readonly record: InstalledExtensionRecord;
	readonly manifest: ExtensionManifest;
	readonly workspaceRoot?: string;
	readonly instanceId?: string;
	readonly pollingIntervalMs?: number;
	readonly tags?: readonly string[];
	readonly description?: string;
	readonly semantic?: ConnectorSemanticOptions;
	readonly secrets?: ExtensionSecretManager;
	readonly env?: NodeJS.ProcessEnv;
	readonly requireOsSandbox?: boolean;
}

function matchSingleValue(actual: unknown, needle: string, mode: "exact" | "contains" | "prefix"): boolean {
	if (actual === undefined || actual === null) return false;
	if (Array.isArray(actual)) {
		return actual.some((entry) => matchSingleValue(entry, needle, mode));
	}
	const text = String(actual).trim().toLowerCase();
	const target = needle.trim().toLowerCase();
	if (target.length === 0) return true;
	if (mode === "contains") return text.includes(target);
	if (mode === "prefix") return text.startsWith(target);
	return text === target;
}

export function buildDeclarativeChunkFilter(
	declaredFilters: Readonly<Record<string, DatasourceFilterSpec>> | undefined,
): (chunk: StoredChunk, activeFilters: Readonly<Record<string, readonly string[]>>) => boolean {
	return (chunk, activeFilters) => {
		for (const [filterName, values] of Object.entries(activeFilters)) {
			if (values.length === 0) continue;
			const spec = declaredFilters?.[filterName];
			const field = spec?.field ?? filterName;
			const mode = spec?.match ?? "exact";
			const actual = chunk.metadata[field] ?? (field === "title" ? chunk.title : undefined);
			if (!values.some((needle) => matchSingleValue(actual, needle, mode))) {
				return false;
			}
		}
		return true;
	};
}

class ExtensionRemoteSearchMethod implements RetrievalMethod {
	private readonly skillName: string;
	private readonly tags: readonly string[];
	private readonly connector: StdioJsonDatasourceConnector;

	constructor(options: {
		readonly skillName: string;
		readonly tags: readonly string[];
		readonly connector: StdioJsonDatasourceConnector;
	}) {
		this.skillName = options.skillName;
		this.tags = options.tags;
		this.connector = options.connector;
	}

	describe(): RetrievalMethodDescriptor {
		return {
			name: `${this.skillName}-remote`,
			type: "remote",
			description: `Extension-native search for ${this.skillName}`,
			status: "active",
			capabilities: ["remote", "scoped", "filtered", "path-opaque-sources"],
			datasourceId: this.skillName,
			tags: [...this.tags],
		};
	}

	async retrieve(query: string, options: RetrievalOptions): Promise<RetrievalResult[]> {
		const trimmed = query.trim();
		if (trimmed.length === 0) return [];
		return this.connector.search(trimmed, options);
	}
}

export class ExtensionDatasourceSkill extends SemanticConnectorSkill {
	private readonly extConnector: StdioJsonDatasourceConnector;
	private readonly extManifest: ExtensionManifest;
	private readonly capabilitiesSet: ReadonlySet<string>;
	private readonly remoteMethod: ExtensionRemoteSearchMethod | undefined;

	constructor(options: ExtensionDatasourceSkillOptions) {
		const dsSpec = options.manifest.datasource;
		if (dsSpec === undefined) {
			throw new Error(`Extension "${options.manifest.id}" does not define a datasource section`);
		}
		const connector = new StdioJsonDatasourceConnector({
			record: options.record,
			manifest: options.manifest,
			secrets: options.secrets,
			env: options.env,
			requireOsSandbox: options.requireOsSandbox,
		});
		const capabilities = dsSpec.capabilities ?? ["fetch"];
		const defaultPollingMs =
			dsSpec.defaultPolling?.mode === "none" ? 0 : (dsSpec.defaultPolling?.intervalMs ?? 15 * 60 * 1000);
		const semanticEnabled = dsSpec.semantic !== false && options.semantic?.enabled !== false;
		const filterNames = Object.keys(dsSpec.filters ?? {});
		const filterNote =
			filterNames.length > 0
				? `Supported metadata filters: ${filterNames
						.map((name) => {
							const f = dsSpec.filters![name]!;
							const enumText = f.enum !== undefined && f.enum.length > 0 ? ` (${f.enum.join("|")})` : "";
							return `\`${name}\`${enumText}${f.description ? `: ${f.description}` : ""}`;
						})
						.join("; ")}.`
				: undefined;

		super(
			{
				skillName: options.manifest.id,
				skillType: `ext:${options.manifest.id}`,
				description: options.description ?? options.manifest.title,
				capabilities: ["lexical", ...capabilities],
				defaultTags: dsSpec.tags ?? options.manifest.tags ?? ["extension", options.manifest.id],
				contentType: dsSpec.contentType ?? "text/plain",
				manifestDescription: options.description ?? options.manifest.description,
				manifestNotes: [
					`Loaded from extension \`${options.manifest.id}@${options.manifest.version}\` (author: ${options.manifest.author}).`,
					...(filterNote !== undefined ? [filterNote] : []),
				],
			},
			{
				connector,
				...(options.instanceId !== undefined ? { instanceId: options.instanceId } : {}),
				pollingIntervalMs: options.pollingIntervalMs ?? defaultPollingMs,
				...(options.tags !== undefined ? { tags: options.tags } : {}),
				...(options.workspaceRoot !== undefined ? { workspaceRoot: options.workspaceRoot } : {}),
				...(dsSpec.chunking?.maxChunkChars !== undefined ? { maxChunkChars: dsSpec.chunking.maxChunkChars } : {}),
				...(dsSpec.chunking?.mode === "prechunked" ? { prechunked: true } : {}),
				chunkFilter: buildDeclarativeChunkFilter(dsSpec.filters),
				...(semanticEnabled && options.semantic !== undefined ? { semantic: options.semantic } : {}),
			},
		);

		this.extConnector = connector;
		this.extManifest = options.manifest;
		this.capabilitiesSet = new Set(capabilities);
		if (this.capabilitiesSet.has("search")) {
			this.remoteMethod = new ExtensionRemoteSearchMethod({
				skillName: options.manifest.id,
				tags: options.tags ?? dsSpec.tags ?? options.manifest.tags ?? ["extension", options.manifest.id],
				connector,
			});
		}
	}

	extensionManifest(): ExtensionManifest {
		return this.extManifest;
	}

	async healthcheck(signal?: AbortSignal): Promise<ExtensionHealthcheckResult> {
		return this.extConnector.healthcheck(signal);
	}

	async preview(source: string, options?: DatasourcePreviewOptions): Promise<DatasourcePreview | null> {
		if (!this.capabilitiesSet.has("preview")) return null;
		return this.extConnector.preview(source, options);
	}

	override async grep(pattern: string, options?: DatasourceGrepOptions): Promise<readonly DatasourceGrepHit[]> {
		if (this.capabilitiesSet.has("grep")) {
			const remote = await this.extConnector.grep(pattern, options);
			if (remote !== null) return remote;
		}
		return super.grep(pattern, options);
	}

	override retrievalMethods(): readonly RetrievalMethod[] {
		const local = this.capabilitiesSet.has("fetch") ? super.retrievalMethods() : [];
		return this.remoteMethod === undefined ? local : [...local, this.remoteMethod];
	}

	async searchFilters(): Promise<readonly SearchFilterSpec[]> {
		const byName = new Map<string, SearchFilterSpec>();
		const declared = this.extManifest.datasource?.filters ?? {};
		const chunks = this.store.chunks();

		for (const [name, spec] of Object.entries(declared)) {
			const values: { readonly id: string; readonly detail?: string }[] = [];
			if (spec.enum !== undefined && spec.enum.length > 0) {
				for (const item of spec.enum) values.push({ id: String(item).toLowerCase() });
			} else {
				const field = spec.field ?? name;
				const seen = new Set<string>();
				for (const chunk of chunks) {
					const raw = chunk.metadata[field];
					const items = Array.isArray(raw) ? raw : raw !== undefined && raw !== null ? [raw] : [];
					for (const item of items) {
						const val = String(item).trim().toLowerCase();
						if (val.length === 0 || seen.has(val)) continue;
						seen.add(val);
						values.push({ id: val });
						if (values.length >= 50) break;
					}
					if (values.length >= 50) break;
				}
			}
			byName.set(name, {
				name,
				description: spec.description ?? `Filter by ${name}`,
				values,
			});
		}

		if (this.capabilitiesSet.has("searchFilters")) {
			const remote = await this.extConnector.searchFilters();
			for (const filter of remote) {
				byName.set(filter.name, filter);
			}
		}

		return [...byName.values()];
	}
}
