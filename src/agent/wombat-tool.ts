import { existsSync, realpathSync } from "node:fs";
import { homedir } from "node:os";
import { isAbsolute, join, resolve } from "node:path";
import type { AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import { Type } from "typebox";
import {
	detectLocalWombatAgents,
	normalizeWombatAgentId,
	WOMBAT_AGENTS,
	type WombatDetectedAgent,
} from "../datasource/skills/wombat/index.ts";

export const MANAGE_WOMBAT_TOOL_NAME = "manage_wombat";

const ALIAS_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/u;

const manageWombatSchema = Type.Object({
	action: Type.Union([Type.Literal("status"), Type.Literal("update")], {
		description:
			"status: inspect configured wombat (AI coding-agent sessions) datasource settings, which coding agents are currently tracked, custom source roots, and which supported coding agents are detected locally on this machine. update: configure or add/remove tracked coding agents, custom session source paths, or subagent/ephemeral inclusion for wombat.",
	}),
	alias: Type.Optional(
		Type.String({
			description:
				"Optional datasource key under `datasources` (defaults to the existing wombat connection alias, or `wombat` when creating one).",
		}),
	),
	enabled: Type.Optional(
		Type.Boolean({
			description: "update: turn the wombat datasource on (`true`) or off (`false`).",
		}),
	),
	add_agents: Type.Optional(
		Type.Array(Type.String(), {
			description:
				"update: coding agent ids or names to add to the tracked list (e.g. `dazzi`, `claude-code`, `codex`, `antigravity`, `opencode`, `pi`, `omp`, `gemini`, `aider`, `copilot`, `kiro`, `droid`, `goose`, `vibe`, `hermes`, `aside`, `codebuddy`, `iflow`, `continue`, `crush`, `qwen`, `kilo`).",
		}),
	),
	remove_agents: Type.Optional(
		Type.Array(Type.String(), {
			description:
				"update: coding agent ids or names to remove from the tracked list. If currently tracking all supported agents, removing one switches to the remaining agents.",
		}),
	),
	set_agents: Type.Optional(
		Type.Array(Type.String(), {
			description:
				"update: replace the tracked coding agent allowlist with these exact agents. Pass an empty array `[]` to clear the restriction and track all installed agents.",
		}),
	),
	track_all_agents: Type.Optional(
		Type.Boolean({
			description:
				"update: set `true` to remove any `agents` restriction so wombat tracks all supported coding agents installed on this computer.",
		}),
	),
	add_sources: Type.Optional(
		Type.Record(Type.String(), Type.Array(Type.String()), {
			description:
				'update: add explicit session root folders/files per coding agent (`{ "aider": ["/path/to/repo"] }`). Setting `sources` pins explicit wombat roots.',
		}),
	),
	remove_sources: Type.Optional(
		Type.Record(Type.String(), Type.Array(Type.String()), {
			description:
				'update: remove custom source paths for an agent (`{ "aider": ["/path"] }`), or pass an empty array (`{ "aider": [] }`) to clear all custom paths for that agent.',
		}),
	),
	include_subagents: Type.Optional(
		Type.Boolean({
			description: "update: include subagent and sidechain transcripts (`connector.includeSubagents`).",
		}),
	),
	include_ephemeral: Type.Optional(
		Type.Boolean({
			description: "update: include temporary/ephemeral sessions (`connector.includeEphemeral`).",
		}),
	),
	data_dir: Type.Optional(
		Type.String({
			description:
				"update: override wombat's data directory (`connector.dataDir`). Pass empty string to reset to `~/.wombat`.",
		}),
	),
});

export interface WombatConnectionSnapshot {
	readonly alias: string;
	readonly configured: boolean;
	readonly enabled: boolean;
	readonly agents?: readonly string[];
	readonly sources: Readonly<Record<string, readonly string[]>>;
	readonly includeSubagents: boolean;
	readonly includeEphemeral: boolean;
	readonly dataDir?: string;
	readonly binaryPath?: string;
	readonly configPath?: string;
}

export interface WombatConfigPatch {
	readonly enabled?: boolean;
	readonly addAgents?: readonly string[];
	readonly removeAgents?: readonly string[];
	readonly setAgents?: readonly string[];
	readonly trackAllAgents?: boolean;
	readonly addSources?: Readonly<Record<string, readonly string[]>>;
	readonly removeSources?: Readonly<Record<string, readonly string[]>>;
	readonly includeSubagents?: boolean;
	readonly includeEphemeral?: boolean;
	readonly dataDir?: string;
}

export interface WombatConfigUpdateResult {
	readonly connection: WombatConnectionSnapshot;
	readonly changed: boolean;
	readonly created: boolean;
	readonly addedAgents: readonly string[];
	readonly removedAgents: readonly string[];
	readonly warnings: readonly string[];
}

export interface WombatToolHost {
	list(): readonly WombatConnectionSnapshot[];
	upsert(next: WombatConnectionSnapshot): WombatConnectionSnapshot;
	readonly resolveBaseDir?: () => string;
	readonly env?: () => NodeJS.ProcessEnv;
}

export interface ManageWombatDetails {
	readonly action: "status" | "update";
	readonly connections?: readonly WombatConnectionSnapshot[];
	readonly supportedAgents?: readonly WombatDetectedAgent[];
	readonly connection?: WombatConnectionSnapshot;
	readonly changed?: boolean;
	readonly created?: boolean;
	readonly addedAgents?: readonly string[];
	readonly removedAgents?: readonly string[];
	readonly warnings?: readonly string[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function expandHomePath(raw: string): string {
	const trimmed = raw.trim();
	if (trimmed === "~") return homedir();
	if (trimmed.startsWith("~/") || trimmed.startsWith("~\\")) {
		return join(homedir(), trimmed.slice(2));
	}
	return trimmed;
}

function resolvePath(raw: string, baseDir: string): string {
	const expanded = expandHomePath(raw);
	const resolved = isAbsolute(expanded) ? resolve(expanded) : resolve(baseDir, expanded);
	try {
		return realpathSync(resolved);
	} catch {
		return resolved;
	}
}

function resolveAgentOrThrow(raw: string): string {
	const canonical = normalizeWombatAgentId(raw);
	if (canonical === undefined) {
		throw new Error(`unknown wombat agent "${raw}"; expected one of: ${WOMBAT_AGENTS.join(", ")}`);
	}
	return canonical;
}

function uniqueCanonicalAgents(rawList: readonly string[]): string[] {
	const out: string[] = [];
	for (const raw of rawList) {
		const id = resolveAgentOrThrow(raw);
		if (!out.includes(id)) out.push(id);
	}
	return out;
}

function sameStringList(a: readonly string[] | undefined, b: readonly string[] | undefined): boolean {
	if (a === undefined && b === undefined) return true;
	if (a === undefined || b === undefined) return false;
	return a.length === b.length && a.every((item, idx) => item === b[idx]);
}

function sameSources(
	a: Readonly<Record<string, readonly string[]>>,
	b: Readonly<Record<string, readonly string[]>>,
): boolean {
	const keysA = Object.keys(a).sort();
	const keysB = Object.keys(b).sort();
	if (!sameStringList(keysA, keysB)) return false;
	return keysA.every((key) => sameStringList(a[key], b[key]));
}

function cloneSources(sources: Readonly<Record<string, readonly string[]>>): Record<string, string[]> {
	const out: Record<string, string[]> = {};
	for (const [key, list] of Object.entries(sources)) {
		if (list.length > 0) out[key] = [...list];
	}
	return out;
}

export function applyWombatConfigPatch(
	current: WombatConnectionSnapshot | undefined,
	patch: WombatConfigPatch,
	options: {
		readonly alias?: string;
		readonly baseDir?: string;
		readonly pathExists?: (path: string) => boolean;
	} = {},
): WombatConfigUpdateResult {
	const alias = (options.alias ?? current?.alias ?? "wombat").trim();
	if (!ALIAS_PATTERN.test(alias)) {
		throw new Error(`invalid wombat connection alias "${alias}"`);
	}
	const baseDir = options.baseDir ?? process.cwd();
	const pathExists = options.pathExists ?? existsSync;
	const created = current === undefined || !current.configured;

	const base: WombatConnectionSnapshot = current ?? {
		alias,
		configured: false,
		enabled: true,
		agents: undefined,
		sources: {},
		includeSubagents: false,
		includeEphemeral: false,
	};

	const enabled = patch.enabled ?? base.enabled;
	let agents: string[] | undefined = base.agents === undefined ? undefined : [...base.agents];
	const sources = cloneSources(base.sources);
	const includeSubagents = patch.includeSubagents ?? base.includeSubagents;
	const includeEphemeral = patch.includeEphemeral ?? base.includeEphemeral;
	let dataDir = base.dataDir;
	if (patch.dataDir !== undefined) {
		const trimmed = patch.dataDir.trim();
		dataDir = trimmed.length === 0 ? undefined : resolvePath(trimmed, baseDir);
	}

	const addedAgents: string[] = [];
	const removedAgents: string[] = [];
	const warnings: string[] = [];

	if (patch.trackAllAgents === true) {
		agents = undefined;
	} else if (patch.setAgents !== undefined) {
		if (patch.setAgents.length === 0) {
			agents = undefined;
		} else {
			const next = uniqueCanonicalAgents(patch.setAgents);
			const prevSet = new Set(agents ?? []);
			for (const id of next) {
				if (agents !== undefined && !prevSet.has(id)) addedAgents.push(id);
			}
			if (agents !== undefined) {
				for (const id of agents) {
					if (!next.includes(id)) removedAgents.push(id);
				}
			}
			agents = next;
		}
	}

	if (patch.addAgents !== undefined && patch.addAgents.length > 0) {
		const toAdd = uniqueCanonicalAgents(patch.addAgents);
		if (created && agents === undefined) {
			agents = [...toAdd];
			addedAgents.push(...toAdd);
		} else if (agents === undefined) {
			warnings.push(
				`All ${WOMBAT_AGENTS.length} supported coding agents (including ${toAdd.join(", ")}) are already tracked; pass set_agents to restrict to a subset.`,
			);
		} else {
			for (const id of toAdd) {
				if (!agents.includes(id)) {
					agents.push(id);
					addedAgents.push(id);
				}
			}
		}
	}

	if (patch.removeAgents !== undefined && patch.removeAgents.length > 0) {
		const toRemove = uniqueCanonicalAgents(patch.removeAgents);
		if (agents === undefined) {
			agents = [...WOMBAT_AGENTS];
		}
		for (const id of toRemove) {
			const idx = agents.indexOf(id);
			if (idx !== -1) {
				agents.splice(idx, 1);
				removedAgents.push(id);
			} else {
				warnings.push(`Agent "${id}" was not in the tracked agents list.`);
			}
		}
		if (agents.length === 0) {
			throw new Error(
				"cannot remove every tracked agent; keep at least one agent, set enabled=false, or set track_all_agents=true",
			);
		}
	}

	if (patch.removeSources !== undefined) {
		for (const [rawAgent, paths] of Object.entries(patch.removeSources)) {
			const agentId = resolveAgentOrThrow(rawAgent);
			const existing = sources[agentId];
			if (existing === undefined) {
				warnings.push(`No custom source paths are configured for "${agentId}".`);
				continue;
			}
			if (paths.length === 0) {
				delete sources[agentId];
				continue;
			}
			const targets = new Set(paths.map((entry) => resolvePath(entry, baseDir)));
			const remaining = existing.filter(
				(entry) => !targets.has(resolvePath(entry, baseDir)) && !paths.includes(entry),
			);
			if (remaining.length === 0) delete sources[agentId];
			else sources[agentId] = remaining;
		}
	}

	if (patch.addSources !== undefined) {
		for (const [rawAgent, paths] of Object.entries(patch.addSources)) {
			const agentId = resolveAgentOrThrow(rawAgent);
			const nextPaths = sources[agentId] ?? [];
			for (const rawPath of paths) {
				const trimmed = rawPath.trim();
				if (trimmed.length === 0) continue;
				const resolved = resolvePath(trimmed, baseDir);
				if (!pathExists(resolved)) {
					warnings.push(`Source path "${resolved}" for "${agentId}" does not exist on disk yet.`);
				}
				if (!nextPaths.includes(resolved)) nextPaths.push(resolved);
			}
			if (nextPaths.length > 0) sources[agentId] = nextPaths;
		}
	}

	const next: WombatConnectionSnapshot = {
		alias,
		configured: true,
		enabled,
		...(agents === undefined ? {} : { agents }),
		sources,
		includeSubagents,
		includeEphemeral,
		...(dataDir === undefined ? {} : { dataDir }),
		...(base.binaryPath === undefined ? {} : { binaryPath: base.binaryPath }),
		...(base.configPath === undefined ? {} : { configPath: base.configPath }),
	};

	const changed =
		created ||
		next.enabled !== base.enabled ||
		!sameStringList(next.agents, base.agents) ||
		!sameSources(next.sources, base.sources) ||
		next.includeSubagents !== base.includeSubagents ||
		next.includeEphemeral !== base.includeEphemeral ||
		next.dataDir !== base.dataDir;

	return {
		connection: next,
		changed,
		created,
		addedAgents,
		removedAgents,
		warnings,
	};
}

export function readWombatConnectionsFromDatasources(
	datasources: Readonly<Record<string, unknown>> | undefined,
): WombatConnectionSnapshot[] {
	const out: WombatConnectionSnapshot[] = [];
	for (const [alias, raw] of Object.entries(datasources ?? {})) {
		if (raw === false) {
			if (alias === "wombat") {
				out.push({
					alias,
					configured: true,
					enabled: false,
					sources: {},
					includeSubagents: false,
					includeEphemeral: false,
				});
			}
			continue;
		}
		if (raw === true) {
			if (alias === "wombat") {
				out.push({
					alias,
					configured: true,
					enabled: true,
					sources: {},
					includeSubagents: false,
					includeEphemeral: false,
				});
			}
			continue;
		}
		if (!isRecord(raw)) continue;
		const type = typeof raw.type === "string" ? raw.type : alias;
		if (type !== "wombat") continue;
		const connector = isRecord(raw.connector) ? raw.connector : {};
		const rawAgents = Array.isArray(connector.agents)
			? connector.agents.filter((item): item is string => typeof item === "string" && item.trim().length > 0)
			: undefined;
		const sources: Record<string, string[]> = {};
		if (isRecord(connector.sources)) {
			for (const [agentKey, roots] of Object.entries(connector.sources)) {
				if (!Array.isArray(roots)) continue;
				const validRoots = roots.filter(
					(item): item is string => typeof item === "string" && item.trim().length > 0,
				);
				if (validRoots.length > 0) sources[agentKey] = validRoots;
			}
		}
		out.push({
			alias,
			configured: true,
			enabled: raw.enabled !== false,
			...(rawAgents !== undefined && rawAgents.length > 0 ? { agents: rawAgents } : {}),
			sources,
			includeSubagents: connector.includeSubagents === true,
			includeEphemeral: connector.includeEphemeral === true,
			...(typeof connector.dataDir === "string" && connector.dataDir.length > 0
				? { dataDir: connector.dataDir }
				: {}),
			...(typeof connector.binaryPath === "string" && connector.binaryPath.length > 0
				? { binaryPath: connector.binaryPath }
				: {}),
			...(typeof connector.configPath === "string" && connector.configPath.length > 0
				? { configPath: connector.configPath }
				: {}),
		});
	}
	return out;
}

export function applyWombatConnectionToDatasources(
	existingDatasources: Readonly<Record<string, unknown>> | undefined,
	next: WombatConnectionSnapshot,
): Record<string, unknown> {
	const datasources: Record<string, unknown> = { ...(existingDatasources ?? {}) };
	const previousRaw = datasources[next.alias];
	const previousEntry: Record<string, unknown> = isRecord(previousRaw) ? { ...previousRaw } : {};
	const previousConnector: Record<string, unknown> = isRecord(previousEntry.connector)
		? { ...previousEntry.connector }
		: {};

	if (next.agents !== undefined && next.agents.length > 0) {
		previousConnector.agents = [...next.agents];
	} else {
		delete previousConnector.agents;
	}

	const sourceEntries = Object.entries(next.sources).filter(([, roots]) => roots.length > 0);
	if (sourceEntries.length > 0) {
		previousConnector.sources = Object.fromEntries(sourceEntries.map(([key, roots]) => [key, [...roots]]));
	} else {
		delete previousConnector.sources;
	}

	if (next.includeSubagents) previousConnector.includeSubagents = true;
	else delete previousConnector.includeSubagents;

	if (next.includeEphemeral) previousConnector.includeEphemeral = true;
	else delete previousConnector.includeEphemeral;

	if (next.dataDir !== undefined && next.dataDir.length > 0) previousConnector.dataDir = next.dataDir;
	else delete previousConnector.dataDir;

	const entry: Record<string, unknown> = {
		...previousEntry,
		...(next.alias === "wombat" ? {} : { type: "wombat" }),
		enabled: next.enabled,
	};
	if (Object.keys(previousConnector).length > 0) {
		entry.connector = previousConnector;
	} else {
		delete entry.connector;
	}
	datasources[next.alias] = entry;
	return datasources;
}

function formatConnectionLines(connection: WombatConnectionSnapshot): string[] {
	const tracking =
		connection.agents === undefined || connection.agents.length === 0
			? `all supported agents (${WOMBAT_AGENTS.length})`
			: `${connection.agents.join(", ")} (${connection.agents.length}/${WOMBAT_AGENTS.length})`;
	const sourceKeys = Object.keys(connection.sources);
	const lines = [
		`- ${connection.alias} (${connection.enabled ? "enabled" : "disabled"})`,
		`  tracked agents: ${tracking}`,
		`  includeSubagents: ${connection.includeSubagents}, includeEphemeral: ${connection.includeEphemeral}`,
	];
	if (connection.dataDir !== undefined) lines.push(`  dataDir: ${connection.dataDir}`);
	if (sourceKeys.length > 0) {
		lines.push(
			`  custom sources: ${sourceKeys.map((key) => `${key}=[${(connection.sources[key] ?? []).join(", ")}]`).join("; ")}`,
		);
	}
	return lines;
}

function formatStatusText(
	connections: readonly WombatConnectionSnapshot[],
	supported: readonly WombatDetectedAgent[],
): string {
	const lines: string[] = [];
	if (connections.length === 0) {
		lines.push("Wombat (AI coding-agent sessions) is not configured in config.json yet.");
	} else {
		lines.push(`Configured wombat connections (${connections.length}):`);
		for (const connection of connections) lines.push(...formatConnectionLines(connection));
	}
	const detected = supported.filter((agent) => agent.detected);
	lines.push(
		`Locally detected coding agents (${detected.length}/${supported.length}): ${
			detected.length === 0 ? "(none)" : detected.map((agent) => `${agent.id} (${agent.label})`).join(", ")
		}`,
	);
	lines.push(`All supported wombat agent ids (${supported.length}): ${supported.map((agent) => agent.id).join(", ")}`);
	return lines.join("\n");
}

function formatUpdateText(result: WombatConfigUpdateResult): string {
	const lines: string[] = [];
	if (result.changed) {
		lines.push(
			result.created
				? `Configured wombat connection "${result.connection.alias}" in config.json. Run \`autorag refresh\` (or restart) to sync and index sessions.`
				: `Saved wombat settings for "${result.connection.alias}". Run \`autorag refresh\` (or wait for the next refresh) to apply changes.`,
		);
	} else {
		lines.push(`No wombat settings changed for "${result.connection.alias}".`);
	}
	if (result.addedAgents.length > 0) lines.push(`Added agents: ${result.addedAgents.join(", ")}`);
	if (result.removedAgents.length > 0) lines.push(`Removed agents: ${result.removedAgents.join(", ")}`);
	if (result.warnings.length > 0) {
		lines.push("Warnings:");
		for (const warning of result.warnings) lines.push(`- ${warning}`);
	}
	lines.push(...formatConnectionLines(result.connection));
	return lines.join("\n");
}

function textResult(value: string, details: ManageWombatDetails): AgentToolResult<ManageWombatDetails> {
	return { content: [{ type: "text", text: value }], details };
}

export function createManageWombatTool(
	host: WombatToolHost,
): AgentTool<typeof manageWombatSchema, ManageWombatDetails> {
	return {
		name: MANAGE_WOMBAT_TOOL_NAME,
		label: "Manage Wombat Coding Agents",
		description:
			"Inspect or configure wombat (AI coding-agent and Dazzi session tracking): check which agents are tracked and detected on this computer, add or remove tracked agent types (dazzi, claude-code, codex, antigravity, opencode, pi, omp, gemini, aider, copilot, kiro, droid, goose, vibe, hermes, aside, codebuddy, iflow, continue, crush, qwen, kilo), reset to track all agents, configure custom session source paths per agent, or toggle subagent/ephemeral session inclusion. Never modify wombat settings without being asked.",
		parameters: manageWombatSchema,
		async execute(_toolCallId, params): Promise<AgentToolResult<ManageWombatDetails>> {
			const connections = host.list();
			const env = host.env?.() ?? process.env;
			if (params.action === "status") {
				const supportedAgents = detectLocalWombatAgents(env);
				return textResult(formatStatusText(connections, supportedAgents), {
					action: "status",
					connections,
					supportedAgents,
				});
			}

			const hasAnyInput =
				params.enabled !== undefined ||
				(params.add_agents?.length ?? 0) > 0 ||
				(params.remove_agents?.length ?? 0) > 0 ||
				params.set_agents !== undefined ||
				params.track_all_agents === true ||
				(params.add_sources !== undefined && Object.keys(params.add_sources).length > 0) ||
				(params.remove_sources !== undefined && Object.keys(params.remove_sources).length > 0) ||
				params.include_subagents !== undefined ||
				params.include_ephemeral !== undefined ||
				params.data_dir !== undefined;
			if (!hasAnyInput) {
				throw new Error(
					"manage_wombat update requires at least one of enabled, add_agents, remove_agents, set_agents, track_all_agents, add_sources, remove_sources, include_subagents, include_ephemeral, or data_dir",
				);
			}

			const targetAlias = params.alias?.trim() || connections[0]?.alias || "wombat";
			const current = connections.find((entry) => entry.alias === targetAlias);
			const baseDir = host.resolveBaseDir?.() ?? process.cwd();
			const outcome = applyWombatConfigPatch(
				current,
				{
					...(params.enabled === undefined ? {} : { enabled: params.enabled }),
					...(params.add_agents === undefined ? {} : { addAgents: params.add_agents }),
					...(params.remove_agents === undefined ? {} : { removeAgents: params.remove_agents }),
					...(params.set_agents === undefined ? {} : { setAgents: params.set_agents }),
					...(params.track_all_agents === undefined ? {} : { trackAllAgents: params.track_all_agents }),
					...(params.add_sources === undefined ? {} : { addSources: params.add_sources }),
					...(params.remove_sources === undefined ? {} : { removeSources: params.remove_sources }),
					...(params.include_subagents === undefined ? {} : { includeSubagents: params.include_subagents }),
					...(params.include_ephemeral === undefined ? {} : { includeEphemeral: params.include_ephemeral }),
					...(params.data_dir === undefined ? {} : { dataDir: params.data_dir }),
				},
				{ alias: targetAlias, baseDir },
			);

			const persisted = outcome.changed ? host.upsert(outcome.connection) : outcome.connection;
			const finalResult: WombatConfigUpdateResult = { ...outcome, connection: persisted };
			return textResult(formatUpdateText(finalResult), {
				action: "update",
				connection: persisted,
				changed: finalResult.changed,
				created: finalResult.created,
				addedAgents: finalResult.addedAgents,
				removedAgents: finalResult.removedAgents,
				warnings: finalResult.warnings,
			});
		},
	};
}
