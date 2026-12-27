import {
	type ConnectorSemanticOptions,
	connectorDataPath,
	SemanticConnectorSkill,
	type SemanticConnectorSkillOptions,
} from "../../connector-semantic.ts";
import type { ConnectorSkillDefinition } from "../../connector-skill.ts";
import { GitHubGistConnector, type GitHubGistConnectorOptions } from "./connector.ts";

export const GITHUB_GIST_SKILL_DEFINITION: ConnectorSkillDefinition = {
	skillName: "github-gist",
	skillType: "github-gist",
	description: "GitHub Gist datasource (authenticated account)",
	capabilities: ["gists", "api", "polling", "incremental", "lexical", "semantic"],
	defaultTags: ["github", "gists"],
	contentType: "gist",
	manifestDescription:
		"Search the authenticated GitHub account's indexed gists — code snippets, notes, and design memos. Use for questions about content the user saved as a gist.",
	manifestNotes: [
		"Gist visibility is bounded by the configured token scopes; secret gists are included when the token allows.",
		"Semantic retrieval embeds chunks through the local loopback embedding gateway; gist content never leaves the machine for embeddings.",
	],
};

export type GitHubGistSemanticOptions = ConnectorSemanticOptions;

export interface GitHubGistSkillOptions extends Omit<SemanticConnectorSkillOptions, "connector"> {
	readonly connector?: GitHubGistConnector;
	readonly connectorOptions?: GitHubGistConnectorOptions;
}

export class GitHubGistSkill extends SemanticConnectorSkill {
	constructor(options: GitHubGistSkillOptions = {}) {
		const { connector, connectorOptions, ...rest } = options;
		const statePath =
			connectorOptions?.statePath ??
			connectorDataPath(
				options.workspaceRoot,
				GITHUB_GIST_SKILL_DEFINITION.skillName,
				options.instanceId,
				"state.json",
			);
		super(GITHUB_GIST_SKILL_DEFINITION, {
			...rest,
			connector:
				connector ??
				new GitHubGistConnector({
					...(connectorOptions ?? {}),
					...(statePath !== undefined ? { statePath } : {}),
				}),
		});
	}
}
