import { existsSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import type { PackagedAgentSkill } from "./packaged-skill.ts";
import type { HostContext } from "./runtime-surface.ts";
import { formatSkillInvocation } from "./skill-invocation.ts";

export interface SelfConfigOptions {
	readonly configPath: string;
	readonly skillPath?: string;
	readonly validate?: (configPath: string) => Promise<string | undefined>;
}

export interface SelfConfigPromptInput {
	readonly query: string;
	readonly configPath: string;
	readonly agentDir: string;
	readonly skill: PackagedAgentSkill;
	readonly automations?: boolean;
	readonly hostContext?: HostContext;
}

export function snapshotConfigFile(configPath: string): string | undefined {
	return existsSync(configPath) ? readFileSync(configPath, "utf8") : undefined;
}

export async function rollbackIfBroken(
	options: SelfConfigOptions,
	before: string | undefined,
): Promise<string | undefined> {
	if (options.validate === undefined) return undefined;
	if (snapshotConfigFile(options.configPath) === before) return undefined;
	let problem: string | undefined;
	try {
		problem = await options.validate(options.configPath);
	} catch (error) {
		problem = error instanceof Error ? error.message : String(error);
	}
	if (problem === undefined) return undefined;
	if (before === undefined) rmSync(options.configPath, { force: true });
	else writeFileSync(options.configPath, before, "utf8");
	return problem;
}

export function buildSelfConfigPrompt(input: SelfConfigPromptInput): string {
	const automationRule =
		input.automations === true
			? `- Scope: edit only \`${input.configPath}\`, handle file-triggered automations/daemon requests exclusively through \`manage_automations\` (never hand-edit rules files or OS service entries), handle indexing scope / search roots / file & folder exclusions exclusively through \`manage_indexing\`, and handle wombat tracked coding agents / session sources through \`manage_wombat\`.\n`
			: `- Scope: edit only \`${input.configPath}\`, handle indexing scope / search roots / file & folder exclusions through \`manage_indexing\`, handle wombat tracked coding agents / session sources through \`manage_wombat\`, and touch nothing else.\n`;
	if (input.hostContext?.surface === "dazzi") {
		const guide = input.hostContext.selfConfigGuide?.trim();
		const guideBlock =
			guide !== undefined && guide.length > 0
				? `\n\n<host_self_config_guide>\n${guide}\n</host_self_config_guide>`
				: "";
		return (
			`Goal: fulfill the user's configuration, connection, or desktop-app setup request inside Dazzi. Prefer structured Dazzi tools over manual \`config.json\` edits, and never instruct the user to run \`autorag\` CLI commands or restart \`autorag\`.\n\n` +
			`Active config: \`${input.configPath}\`\n\n` +
			`Invariants:\n` +
			automationRule +
			`- Preserve valid JSON and every unrelated field when editing config files. Never delete the config file.\n` +
			`- Never print, copy, or store plaintext secrets or API keys.\n` +
			`- Reply in plain everyday workplace language with what changed and any next step still needed from the user.` +
			guideBlock +
			`\n\n## User request\n\n${input.query}\n\n` +
			`End with a concise report (no tool call).`
		);
	}
	return (
		`Goal: inspect or update AutoRAG's own configuration to fulfill the user's request. This is a configuration task, not a document search — use file/shell tools (\`bash\`, \`read\`, \`edit\`, \`write\`) and do not call retrieval, datasource, or web tools.\n\n` +
		`Active config: \`${input.configPath}\`\n` +
		`pi agent dir: \`${input.agentDir}\`\n\n` +
		`Invariants:\n` +
		automationRule +
		`- Preserve valid JSON and every unrelated field in the existing config. Never run \`autorag init --force\` or delete the config file.\n` +
		`- For custom/OpenAI-compatible providers, configure \`model\` (\`provider\`, \`id\`, \`api\`, \`baseUrl\`, \`apiKeyEnv\`) in the AutoRAG config; never create or edit \`${input.agentDir}/models.json\`.\n` +
		`- Never print, copy, or store secret values — store only env-var names (\`apiKeyEnv\`) and check availability with \`test -n "$VAR"\`.\n` +
		`- Always pass \`--config ${input.configPath}\` to \`autorag\` commands.\n` +
		`- Never guess a model id: resolve the exact \`provider\` (before the first \`/\`) and \`id\` (everything after) from \`autorag models list --available --config ${input.configPath}\`. A gateway listing a vendor's model does not mean that vendor's native provider is usable; verify each provider's own credential and health separately.\n` +
		`- Verify changes with \`autorag health --json --config ${input.configPath}\`. If verification fails, restore the previous config and report both the failure and the rollback (a missing workspace directory can be created with \`mkdir -p\` and retried).\n` +
		`- Note in your report that changes take effect on the next \`autorag\` launch.\n\n` +
		`## autorag-setup skill\n\n${formatSkillInvocation(input.skill)}\n\n` +
		`## User request\n\n${input.query}\n\n` +
		`End with a concise report (no tool call): what changed (\`field: old → new\`), how you verified it, and anything still needing the user (env-var names only).`
	);
}
