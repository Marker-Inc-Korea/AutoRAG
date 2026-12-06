import { isAbsolute, join, resolve } from "node:path";
import { resolveUserHome } from "../../../config/home.ts";
import type { WombatOptions } from "./types.ts";

export const WOMBAT_AGENTS: readonly string[] = [
	"codex",
	"claude-code",
	"opencode",
	"pi",
	"omp",
	"hermes",
	"aside",
	"kiro",
	"droid",
	"goose",
	"vibe",
	"aider",
	"codebuddy",
	"iflow",
	"continue",
	"copilot",
	"crush",
	"qwen",
	"kilo",
	"gemini",
];

export function validateWombatAgents(options: Pick<WombatOptions, "agents" | "sources">): void {
	const names = [...(options.agents ?? []), ...Object.keys(options.sources ?? {})];
	for (const name of names) {
		if (!WOMBAT_AGENTS.includes(name)) {
			throw new Error(`unknown wombat agent "${name}"; expected one of: ${WOMBAT_AGENTS.join(", ")}`);
		}
	}
}

export function wombatMirrorDir(
	options: Pick<WombatOptions, "dataDir" | "env">,
	env: NodeJS.ProcessEnv = process.env,
): string {
	const fromEnv = options.env?.WOMBAT_DATA_DIR ?? env.WOMBAT_DATA_DIR;
	const configured = options.dataDir ?? (fromEnv !== undefined && fromEnv.length > 0 ? fromEnv : undefined);
	const dataDir = configured === undefined ? join(resolveUserHome(env), ".wombat") : configured;
	return join(isAbsolute(dataDir) ? dataDir : resolve(dataDir), "mirror");
}
