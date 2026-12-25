import { buildOfficePersonaPrompt } from "../agent/persona.ts";
import { resolveShellToolNames, type ShellToolName } from "../agent/shell-tools.ts";
import type { AgentProfile } from "./agent-factory.ts";

export interface AutomationProfileInput {
	readonly task: string;
	readonly platform?: NodeJS.Platform;
	readonly shellTools?: readonly ShellToolName[];
}

export interface AutomationProfileDefinition {
	readonly id: string;
	readonly description: string;
	readonly writes: boolean;
	build(input: AutomationProfileInput): AgentProfile;
}

const profiles = new Map<string, AutomationProfileDefinition>();

export function registerAutomationProfile(definition: AutomationProfileDefinition): void {
	if (profiles.has(definition.id)) throw new Error(`Automation profile "${definition.id}" is already registered`);
	profiles.set(definition.id, definition);
}

export function getAutomationProfile(id: string): AutomationProfileDefinition | undefined {
	return profiles.get(id);
}

export function listAutomationProfiles(): readonly AutomationProfileDefinition[] {
	return [...profiles.values()];
}

const AUTOMATION_PERSONA_PROMPT = buildOfficePersonaPrompt("automation-assistant");

const SHARED_RULES = [
	"You run unattended, started by a change to files in a watched folder. Nobody is there to answer questions: never ask one, decide from what you can see.",
	"The files that changed arrive in the user message as `create|update|delete: <absolute path>` lines. They are what the task is about.",
	"End with a short, polite plain-language reply in the task's language saying what you did (or found) for each file. Only that last reply is kept in the run log, and a non-developer office worker will read it — never mention internal event names (create/update/delete), glob/include patterns, loop guards, or idempotency.",
	"",
	AUTOMATION_PERSONA_PROMPT,
];

registerAutomationProfile({
	id: "file-triage",
	description: "Reads the changed files and reports on them. Cannot change anything.",
	writes: false,
	build: ({ task }) => ({
		id: "file-triage",
		persona: "automation-assistant",
		systemPrompt: [
			"You look at files that just changed in a folder and leave a clear, friendly note for the person who owns them.",
			...SHARED_RULES,
			`The task: ${task}`,
		].join("\n"),
		tools: ["read", "grep", "find", "ls"],
		thinking: "low",
	}),
});

registerAutomationProfile({
	id: "file-organizer",
	description: "Reads the changed files and may rename, move, copy, create, and edit files to carry out the task.",
	writes: true,
	build: ({ task, platform, shellTools }) => {
		const shells = shellTools ?? resolveShellToolNames({ platform });
		return {
			id: "file-organizer",
			persona: "automation-assistant",
			systemPrompt: [
				"You organize files that just changed in a folder for the person who owns them: rename, move, copy, create folders, write new files, and edit files when the task asks.",
				...SHARED_RULES,
				"Never delete permanently: no `rm`, `rmdir`, `unlink`, `shred`, `find -delete`, or PowerShell `Remove-Item`. To delete, move the file to the OS trash (macOS `/usr/bin/trash`, Linux `gio trash`, Windows Recycle Bin).",
				"List every change in your final reply as old path -> new path so it can be undone from the run note alone, accompanied by plain everyday words.",
				`The task: ${task}`,
			].join("\n"),
			tools: ["read", "grep", "find", "ls", ...shells, "edit", "write"],
			thinking: "low",
		};
	},
});
