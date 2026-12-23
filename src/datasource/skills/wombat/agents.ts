import { existsSync } from "node:fs";
import { isAbsolute, join, resolve } from "node:path";
import { resolveUserHome } from "../../../config/home.ts";
import type { WombatOptions } from "./types.ts";

export interface WombatAgentSpec {
	readonly id: string;
	readonly label: string;
	readonly aliases: readonly string[];
	readonly requiresCustomPath?: boolean;
}

export interface WombatDetectedAgent {
	readonly id: string;
	readonly label: string;
	readonly detected: boolean;
	readonly detectedPaths: readonly string[];
	readonly requiresCustomPath: boolean;
}

export const WOMBAT_AGENT_SPECS: readonly WombatAgentSpec[] = [
	{ id: "codex", label: "Codex", aliases: ["codex"] },
	{ id: "claude-code", label: "Claude Code", aliases: ["claude", "claude-code", "claudecode", "claude_code"] },
	{ id: "opencode", label: "OpenCode", aliases: ["opencode", "open-code", "open_code"] },
	{ id: "pi", label: "Pi", aliases: ["pi"] },
	{ id: "omp", label: "oh-my-pi", aliases: ["omp", "oh-my-pi", "oh_my_pi"] },
	{ id: "hermes", label: "Hermes", aliases: ["hermes", "hermes-agent", "hermes_agent"] },
	{ id: "aside", label: "Aside", aliases: ["aside", "aside-browser", "aside_browser"] },
	{ id: "kiro", label: "Kiro CLI", aliases: ["kiro", "kiro-cli", "kiro_cli"] },
	{ id: "droid", label: "Factory Droid", aliases: ["droid", "factory-droid", "factory_droid", "factory"] },
	{ id: "goose", label: "Goose", aliases: ["goose", "block-goose", "goose-cli"] },
	{ id: "vibe", label: "Mistral Vibe", aliases: ["vibe", "mistral-vibe", "mistral_vibe"] },
	{ id: "aider", label: "Aider", aliases: ["aider", "aider-chat", "aider_chat"], requiresCustomPath: true },
	{ id: "codebuddy", label: "CodeBuddy", aliases: ["codebuddy", "codebuddy-code", "code-buddy"] },
	{ id: "iflow", label: "iFlow", aliases: ["iflow", "iflow-cli", "iflow_cli"] },
	{ id: "continue", label: "Continue", aliases: ["continue", "continue-cli", "cn"] },
	{ id: "copilot", label: "GitHub Copilot", aliases: ["copilot", "copilot-cli", "github-copilot"] },
	{ id: "crush", label: "Crush", aliases: ["crush", "charm-crush"] },
	{ id: "qwen", label: "Qwen Code", aliases: ["qwen", "qwen-code", "qwen_code"] },
	{ id: "kilo", label: "Kilo Code", aliases: ["kilo", "kilocode", "kilo-code"] },
	{ id: "gemini", label: "Gemini CLI", aliases: ["gemini", "gemini-cli", "gemini_cli"] },
	{
		id: "antigravity",
		label: "Antigravity",
		aliases: ["antigravity", "agy", "google-antigravity", "antigravity-cli", "antigravity_cli"],
	},
	{
		id: "dazzi",
		label: "Dazzi",
		aliases: ["dazzi", "dazzi-app", "dazzi_app", "autorag"],
	},
];

export const WOMBAT_AGENTS: readonly string[] = WOMBAT_AGENT_SPECS.map((spec) => spec.id);

const ALIAS_TO_CANONICAL: ReadonlyMap<string, string> = (() => {
	const map = new Map<string, string>();
	for (const spec of WOMBAT_AGENT_SPECS) {
		map.set(spec.id, spec.id);
		map.set(normalizeLookupKey(spec.label), spec.id);
		for (const alias of spec.aliases) {
			map.set(normalizeLookupKey(alias), spec.id);
		}
	}
	return map;
})();

function normalizeLookupKey(raw: string): string {
	return raw.trim().toLowerCase().replace(/\s+/gu, "-");
}

export function normalizeWombatAgentId(raw: string): string | undefined {
	const key = normalizeLookupKey(raw);
	if (key.length === 0) return undefined;
	return ALIAS_TO_CANONICAL.get(key) ?? ALIAS_TO_CANONICAL.get(key.replaceAll("_", "-"));
}

export function validateWombatAgents(options: Pick<WombatOptions, "agents" | "sources">): void {
	const names = [...(options.agents ?? []), ...Object.keys(options.sources ?? {})];
	for (const name of names) {
		if (!WOMBAT_AGENTS.includes(name)) {
			throw new Error(`unknown wombat agent "${name}"; expected one of: ${WOMBAT_AGENTS.join(", ")}`);
		}
	}
}

function nonEmptyEnv(env: NodeJS.ProcessEnv, key: string): string | undefined {
	const value = env[key]?.trim();
	return value !== undefined && value.length > 0 ? value : undefined;
}

export function defaultWombatAgentCandidatePaths(
	agentId: string,
	env: NodeJS.ProcessEnv = process.env,
	platform: NodeJS.Platform = process.platform,
): readonly string[] {
	const home = resolveUserHome(env);
	const xdgData = nonEmptyEnv(env, "XDG_DATA_HOME");
	switch (agentId) {
		case "codex": {
			const base = nonEmptyEnv(env, "CODEX_HOME") ?? join(home, ".codex");
			return [join(base, "sessions"), join(base, "archived_sessions")];
		}
		case "claude-code": {
			const base = nonEmptyEnv(env, "CLAUDE_CONFIG_DIR") ?? join(home, ".claude");
			return [join(base, "projects")];
		}
		case "opencode":
			return [xdgData ? join(xdgData, "opencode") : join(home, ".local", "share", "opencode")];
		case "pi":
			return [join(home, ".pi", "agent", "sessions")];
		case "omp":
			return [join(home, ".omp", "agent", "sessions")];
		case "hermes":
			return [nonEmptyEnv(env, "HERMES_HOME") ?? join(home, ".hermes")];
		case "aside":
			return [join(home, ".aside")];
		case "kiro":
			return [nonEmptyEnv(env, "KIRO_HOME") ?? join(home, ".kiro")];
		case "droid":
			return [nonEmptyEnv(env, "FACTORY_HOME") ?? join(home, ".factory")];
		case "goose": {
			const root = nonEmptyEnv(env, "GOOSE_PATH_ROOT");
			return [root ? join(root, "data") : xdgData ? join(xdgData, "goose") : join(home, ".local", "share", "goose")];
		}
		case "vibe":
			return [nonEmptyEnv(env, "VIBE_HOME") ?? join(home, ".vibe")];
		case "aider":
			return [];
		case "codebuddy":
			return [nonEmptyEnv(env, "CODEBUDDY_CONFIG_DIR") ?? join(home, ".codebuddy")];
		case "iflow":
			return [join(home, ".iflow", "projects")];
		case "continue":
			return [nonEmptyEnv(env, "CONTINUE_GLOBAL_DIR") ?? join(home, ".continue")];
		case "copilot":
			return [nonEmptyEnv(env, "COPILOT_HOME") ?? join(home, ".copilot")];
		case "crush":
			return [xdgData ? join(xdgData, "crush") : join(home, ".local", "share", "crush")];
		case "qwen":
			return [nonEmptyEnv(env, "QWEN_HOME") ?? join(home, ".qwen")];
		case "kilo":
			return [xdgData ? join(xdgData, "kilo") : join(home, ".local", "share", "kilo")];
		case "gemini": {
			const base = nonEmptyEnv(env, "GEMINI_CLI_HOME") ?? home;
			return [join(base, ".gemini")];
		}
		case "antigravity": {
			const explicit = nonEmptyEnv(env, "ANTIGRAVITY_HOME");
			if (explicit !== undefined) return [explicit];
			return [join(home, ".gemini", "antigravity"), join(home, ".gemini", "antigravity-cli")];
		}
		case "dazzi": {
			const explicitSessions = nonEmptyEnv(env, "DAZZI_SESSIONS_DIR");
			if (explicitSessions !== undefined) return [explicitSessions];
			const explicitHome = nonEmptyEnv(env, "DAZZI_HOME");
			if (explicitHome !== undefined) return [explicitHome];
			const base =
				platform === "darwin"
					? join(home, "Library", "Application Support")
					: platform === "win32"
						? (nonEmptyEnv(env, "APPDATA") ?? join(home, "AppData", "Roaming"))
						: (nonEmptyEnv(env, "XDG_CONFIG_HOME") ?? join(home, ".config"));
			return [
				join(base, "@autorag", "app", "chat-sessions"),
				join(base, "Dazzi", "chat-sessions"),
				join(base, "Dazzi Preview", "chat-sessions"),
			];
		}
		default:
			return [];
	}
}

export function detectLocalWombatAgents(
	env: NodeJS.ProcessEnv = process.env,
	pathExists: (path: string) => boolean = existsSync,
	platform: NodeJS.Platform = process.platform,
): readonly WombatDetectedAgent[] {
	return WOMBAT_AGENT_SPECS.map((spec) => {
		const detectedPaths = defaultWombatAgentCandidatePaths(spec.id, env, platform).filter((candidate) => {
			try {
				return pathExists(candidate);
			} catch {
				return false;
			}
		});
		return {
			id: spec.id,
			label: spec.label,
			detected: detectedPaths.length > 0,
			detectedPaths,
			requiresCustomPath: spec.requiresCustomPath === true,
		};
	});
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
