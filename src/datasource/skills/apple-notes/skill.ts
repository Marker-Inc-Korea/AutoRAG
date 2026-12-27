import {
	connectorDataPath,
	SemanticConnectorSkill,
	type SemanticConnectorSkillOptions,
} from "../../connector-semantic.ts";
import type { ConnectorSkillDefinition } from "../../connector-skill.ts";
import { AppleNotesConnector, type AppleNotesConnectorOptions } from "./connector.ts";

export const APPLE_NOTES_SKILL_DEFINITION: ConnectorSkillDefinition = {
	skillName: "apple-notes",
	skillType: "apple-notes",
	description: "Apple Notes datasource (local NoteStore database, read-only)",
	capabilities: ["notes", "local", "polling", "incremental", "lexical", "semantic"],
	defaultTags: ["apple-notes", "notes", "personal", "pii"],
	contentType: "note",
	manifestDescription:
		"Search the user's Apple Notes (the macOS Notes app): personal memos, lists, meeting notes, and drafts. Use for questions about something the user wrote down in Notes.",
	manifestNotes: [
		"Notes are read from a snapshot of the local Notes database; the Notes app and its database are never modified.",
		"Locked notes, notes in Recently Deleted, and attachments (tables, drawings, images) are not indexed.",
		"Semantic retrieval embeds note text through the shared AutoRAG embedder, which is local by default.",
	],
};

export interface AppleNotesSkillOptions extends Omit<SemanticConnectorSkillOptions, "connector"> {
	readonly connector?: AppleNotesConnector;
	readonly connectorOptions?: AppleNotesConnectorOptions;
}

export class AppleNotesSkill extends SemanticConnectorSkill {
	constructor(options: AppleNotesSkillOptions = {}) {
		const { connector, connectorOptions, ...rest } = options;
		const statePath =
			connectorOptions?.statePath ??
			connectorDataPath(
				options.workspaceRoot,
				APPLE_NOTES_SKILL_DEFINITION.skillName,
				options.instanceId,
				"state.json",
			);
		super(APPLE_NOTES_SKILL_DEFINITION, {
			...rest,
			connector:
				connector ??
				new AppleNotesConnector({
					...(connectorOptions ?? {}),
					...(statePath !== undefined ? { statePath } : {}),
				}),
		});
	}
}
