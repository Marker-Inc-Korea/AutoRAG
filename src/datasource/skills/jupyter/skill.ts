import { join } from "node:path";
import type { Embedder } from "../../../embedding/embedder.ts";
import type { RetrievalMethod } from "../../../retrieval/types.ts";
import { boundDiagnosticText, sanitizeIdSegment } from "../../connector.ts";
import {
	ConnectorDatasourceSkill,
	type ConnectorSkillDefinition,
	type ConnectorSkillOptions,
} from "../../connector-skill.ts";
import type { DatasourceIndexOptions, DatasourceIndexResult } from "../../types.ts";
import { GistSemanticIndex, GitHubGistSemanticMethod } from "../github-gist/semantic.ts";
import { JupyterConnector, type JupyterConnectorOptions } from "./connector.ts";

export const JUPYTER_SKILL_DEFINITION: ConnectorSkillDefinition = {
	skillName: "jupyter",
	skillType: "jupyter-notebooks",
	description: "Jupyter Server notebooks datasource",
	capabilities: ["notebooks", "api", "polling", "lexical", "semantic"],
	defaultTags: ["jupyter", "notebook"],
	contentType: "notebook-cell",
	manifestDescription:
		"Search notebook cells (Markdown, code, and saved text outputs) read from the configured Jupyter Server folder. Use for questions about experiments, analysis results, and tables kept in notebooks.",
	manifestNotes: [
		"Each result is one notebook cell. Its metadata carries the server-relative `path`, the 1-based `cellIndex` (empty cells are counted), and `cellType`; cite them so the user can open the exact cell.",
		"Code cells are never executed; only outputs already saved in the notebook are indexed.",
		"Semantic retrieval embeds cells through the local loopback embedding gateway; notebook content never leaves the machine for embeddings.",
	],
};

export function jupyterDatasourceDir(workspaceRoot: string, skillName: string, instanceId: string): string {
	return join(workspaceRoot, ".autorag", "datasources", sanitizeIdSegment(skillName), sanitizeIdSegment(instanceId));
}

export interface JupyterSemanticOptions {
	readonly enabled?: boolean;
	readonly embedder?: Embedder;
	readonly statePath?: string;
}

export interface JupyterSkillOptions extends Omit<ConnectorSkillOptions, "connector"> {
	readonly connector?: JupyterConnector;
	readonly connectorOptions?: JupyterConnectorOptions;
	readonly semantic?: JupyterSemanticOptions;
}

export class JupyterSkill extends ConnectorDatasourceSkill {
	private readonly semanticIndex: GistSemanticIndex | undefined;
	private readonly semanticEmbedder: Embedder | undefined;
	private readonly semanticMethod: GitHubGistSemanticMethod | undefined;

	constructor(options: JupyterSkillOptions = {}) {
		const { connector, connectorOptions, semantic, ...rest } = options;
		super(JUPYTER_SKILL_DEFINITION, {
			...rest,
			connector: connector ?? new JupyterConnector(connectorOptions ?? {}),
		});
		if (semantic?.enabled !== false && semantic?.embedder !== undefined) {
			this.semanticIndex = new GistSemanticIndex({
				statePath:
					semantic.statePath ??
					(options.workspaceRoot === undefined
						? undefined
						: join(
								jupyterDatasourceDir(options.workspaceRoot, this.describe().name, this.instanceId),
								"vectors.json",
							)),
			});
			this.semanticEmbedder = semantic.embedder;
			this.semanticMethod = new GitHubGistSemanticMethod({
				skillName: this.describe().name,
				skillType: JUPYTER_SKILL_DEFINITION.skillType,
				instanceId: this.instanceId,
				tags: this.describe().tags,
				store: this.store,
				index: this.semanticIndex,
				embedder: this.semanticEmbedder,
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
