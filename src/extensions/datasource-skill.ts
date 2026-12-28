import { type ConnectorSemanticOptions, SemanticConnectorSkill } from "../datasource/connector-semantic.ts";
import type {
	DatasourceGrepHit,
	DatasourceGrepOptions,
	DatasourcePreview,
	DatasourcePreviewOptions,
	SearchFilterSpec,
} from "../datasource/types.ts";
import { type ExtensionHealthcheckResult, StdioJsonDatasourceConnector } from "./datasource-protocol.ts";
import type { ExtensionSecretManager } from "./secrets.ts";
import type { ExtensionManifest, InstalledExtensionRecord } from "./types.ts";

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

export class ExtensionDatasourceSkill extends SemanticConnectorSkill {
	private readonly extConnector: StdioJsonDatasourceConnector;
	private readonly extManifest: ExtensionManifest;
	private readonly capabilitiesSet: ReadonlySet<string>;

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
				],
			},
			{
				connector,
				...(options.instanceId !== undefined ? { instanceId: options.instanceId } : {}),
				pollingIntervalMs: options.pollingIntervalMs ?? defaultPollingMs,
				...(options.tags !== undefined ? { tags: options.tags } : {}),
				...(options.workspaceRoot !== undefined ? { workspaceRoot: options.workspaceRoot } : {}),
				...(semanticEnabled && options.semantic !== undefined ? { semantic: options.semantic } : {}),
			},
		);

		this.extConnector = connector;
		this.extManifest = options.manifest;
		this.capabilitiesSet = new Set(capabilities);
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

	async searchFilters(): Promise<readonly SearchFilterSpec[]> {
		if (!this.capabilitiesSet.has("searchFilters")) return [];
		return this.extConnector.searchFilters();
	}
}
