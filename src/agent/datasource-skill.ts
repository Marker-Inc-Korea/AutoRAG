import type { AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import { Type } from "typebox";
import type { DatasourceSkillManifest } from "../datasource/types.ts";
import { formatSkillInvocation } from "./skill-invocation.ts";

export const LOAD_DATASOURCE_SKILL_TOOL_NAME = "load_datasource_skill";

export interface DatasourceAgentSkill {
	readonly name: string;
	readonly description: string;
	readonly content: string;
	readonly filePath: string;
}

function escapeXml(value: string): string {
	return value
		.replace(/&/g, "&amp;")
		.replace(/</g, "&lt;")
		.replace(/>/g, "&gt;")
		.replace(/"/g, "&quot;")
		.replace(/'/g, "&apos;");
}

function formatSkillsListing(skills: readonly DatasourceAgentSkill[]): string {
	const lines = [
		"Load a skill with `load_datasource_skill` when the task matches its description.",
		"",
		"<available_skills>",
	];
	for (const skill of skills) {
		lines.push("  <skill>");
		lines.push(`    <name>${escapeXml(skill.name)}</name>`);
		lines.push(`    <description>${escapeXml(skill.description)}</description>`);
		lines.push(`    <location>${escapeXml(skill.filePath)}</location>`);
		lines.push("  </skill>");
	}
	lines.push("</available_skills>");
	return lines.join("\n");
}

export function datasourceSkillLocation(name: string): string {
	return `datasource://${name}`;
}

export function toDatasourceAgentSkill(manifest: DatasourceSkillManifest): DatasourceAgentSkill {
	return {
		name: manifest.name,
		description: manifest.description,
		content: manifest.content,
		filePath: datasourceSkillLocation(manifest.name),
	};
}

export function buildDatasourceSkillsPrompt(skills: readonly DatasourceAgentSkill[]): string {
	if (skills.length === 0) return "";
	return formatSkillsListing(skills);
}

export function formatDatasourceSkillInvocation(skill: DatasourceAgentSkill): string {
	return formatSkillInvocation({ name: skill.name, location: skill.filePath, content: skill.content });
}

export interface LoadDatasourceSkillDetails {
	readonly skill: string;
	readonly loaded: boolean;
}

export interface DatasourceSkillProvider {
	loadDatasourceSkill(name: string): DatasourceAgentSkill | undefined;
}

const loadDatasourceSkillSchema = Type.Object({
	name: Type.String({
		description: "Datasource skill name from the available skills list to load full instructions for.",
	}),
});

export function createLoadDatasourceSkillTool(
	provider: DatasourceSkillProvider,
): AgentTool<typeof loadDatasourceSkillSchema, LoadDatasourceSkillDetails> {
	return {
		name: LOAD_DATASOURCE_SKILL_TOOL_NAME,
		label: "Load Datasource Skill",
		description:
			"Load the full instructions for a configured datasource skill by name before searching it. Unknown skill names return not-available.",
		parameters: loadDatasourceSkillSchema,
		async execute(_toolCallId, params): Promise<AgentToolResult<LoadDatasourceSkillDetails>> {
			const name = params.name.trim();
			const skill = name.length === 0 ? undefined : provider.loadDatasourceSkill(name);
			if (skill === undefined) {
				return {
					content: [{ type: "text", text: `Datasource skill "${name}" is not available.` }],
					details: { skill: name, loaded: false },
				};
			}
			return {
				content: [{ type: "text", text: formatDatasourceSkillInvocation(skill) }],
				details: { skill: skill.name, loaded: true },
			};
		},
	};
}
