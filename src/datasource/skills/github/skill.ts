import {
	type ConnectorSemanticOptions,
	connectorDataPath,
	SemanticConnectorSkill,
	type SemanticConnectorSkillOptions,
} from "../../connector-semantic.ts";
import type { ConnectorSkillDefinition } from "../../connector-skill.ts";
import { GitHubConnector, type GitHubConnectorOptions } from "./connector.ts";

export const GITHUB_SKILL_DEFINITION: ConnectorSkillDefinition = {
	skillName: "github",
	skillType: "github-issues",
	description: "GitHub Issues/PRs datasource",
	capabilities: ["issues", "api", "polling", "incremental", "lexical", "semantic"],
	defaultTags: ["github", "issues"],
	contentType: "issue",
	manifestDescription:
		"Search indexed GitHub issues and pull requests, with their conversation and review comments, for the configured repositories. Use for questions about bug reports, feature requests, and review discussions.",
	manifestNotes: [
		"Repository visibility is bounded by the server-configured token scopes.",
		"Semantic retrieval embeds chunks through the local loopback embedding gateway; issue and comment content never leaves the machine for embeddings.",
	],
	nativeCliNote:
		'The configured repositories can also be inspected directly with the `gh` CLI through `bash` (e.g. `gh search issues "<query>" --repo <owner>/<repo>`); the dedicated tool remains the indexed search path.',
};

export type GitHubSemanticOptions = ConnectorSemanticOptions;

export interface GitHubSkillOptions extends Omit<SemanticConnectorSkillOptions, "connector"> {
	readonly connector?: GitHubConnector;
	readonly connectorOptions?: GitHubConnectorOptions;
}

export class GitHubSkill extends SemanticConnectorSkill {
	constructor(options: GitHubSkillOptions = {}) {
		const { connector, connectorOptions, ...rest } = options;
		const statePath =
			connectorOptions?.statePath ??
			connectorDataPath(options.workspaceRoot, GITHUB_SKILL_DEFINITION.skillName, options.instanceId, "state.json");
		super(GITHUB_SKILL_DEFINITION, {
			...rest,
			connector:
				connector ??
				new GitHubConnector({
					...(connectorOptions ?? {}),
					...(statePath !== undefined ? { statePath } : {}),
				}),
		});
	}
}
