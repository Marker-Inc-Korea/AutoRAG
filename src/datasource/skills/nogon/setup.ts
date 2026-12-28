import { spawn } from "node:child_process";
import { copyFileSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join, posix, win32 } from "node:path";
import { resolveUserHome } from "../../../config/home.ts";
import type { EmbedderEndpoint, ManagedEmbedder } from "../../../embedding/embedder.ts";
import { portableSpawnCommand } from "../../../process/portable-spawn.ts";
import type { ResolvedEmbeddingEndpoint } from "../../embedding-env.ts";
import { canonicalDatasourceTemplate } from "../../template-aliases.ts";
import { NogonClient } from "./client.ts";
import {
	applyNogonSemanticSettings,
	deriveNogonSemanticSettings,
	differingSemanticKeys,
	type NogonSemanticKey,
	readNogonSemanticSettings,
	reindexRequired,
} from "./embedding.ts";

export interface NogonSetupEmbedding {
	readonly inSync: boolean;
	readonly differs: readonly NogonSemanticKey[];
	readonly applied: boolean;
	readonly restartRequired?: boolean;
	readonly reindexRequired?: boolean;
	readonly reason?: string;
}

export interface NogonSetupReport {
	readonly datasource: string;
	readonly installed: boolean;
	readonly running?: boolean;
	readonly configPath?: string;
	readonly embedding?: NogonSetupEmbedding;
	readonly reason?: string;
	readonly remediation?: string;
}

export interface NogonServiceDeps {
	readonly configPath?: () => string | undefined;
	readonly health?: (baseUrl: string) => Promise<{
		readonly reachable: boolean;
		readonly semanticEnabled?: boolean;
		readonly reason?: string;
	}>;
	readonly reload?: (baseUrl: string) => Promise<{ readonly ok: boolean; readonly reason?: string }>;
	readonly restart?: () => Promise<{ readonly ok: boolean; readonly reason?: string }>;
	readonly reindex?: (baseUrl: string) => Promise<{ readonly ok: boolean; readonly reason?: string }>;
	readonly now?: () => number;
	readonly sleep?: (ms: number) => Promise<void>;
	readonly waitMs?: number;
}

const INSTALL = "brew install nogon   (other platforms: https://github.com/asciimoo/nogon/releases)";
const startCommand = (service: string): string => `brew services start ${service}`;
const restartCommand = (service: string): string => `brew services restart ${service}`;
const SHARE_DAEMON =
	"Nogon can only share a local embedding server. Start `inl serve --idle-timeout 0` (docs/indexing/embedding-backends.md), then run `autorag setup --sync-nogon`.";

interface NogonEntry {
	readonly name: string;
	readonly baseUrl: string;
	readonly semantic: boolean;
	readonly tokenEnv?: string;
}

export function nogonServiceName(binary: string | undefined): string {
	if (binary === undefined) return "nogon";
	const name = basename(binary.replace(/\\/gu, "/")).replace(/\.exe$/iu, "");
	return name === "hister" ? "hister" : "nogon";
}

export function findNogonEntries(raw: Record<string, unknown>): readonly NogonEntry[] {
	const datasources = (raw.datasources ?? {}) as Record<string, unknown>;
	const out: NogonEntry[] = [];
	for (const [name, value] of Object.entries(datasources)) {
		if (value === false) continue;
		const entry = value !== null && typeof value === "object" ? (value as Record<string, unknown>) : undefined;
		if (canonicalDatasourceTemplate(typeof entry?.type === "string" ? entry.type : name) !== "nogon") continue;
		const connector =
			entry?.connector !== null && typeof entry?.connector === "object"
				? (entry.connector as Record<string, unknown>)
				: {};
		out.push({
			name,
			baseUrl: typeof connector.baseUrl === "string" ? connector.baseUrl : "http://127.0.0.1:4433",
			semantic: connector.semantic === true,
			...(typeof connector.tokenEnv === "string" ? { tokenEnv: connector.tokenEnv } : {}),
		});
	}
	return out;
}

export function defaultNogonConfigPath(
	env: NodeJS.ProcessEnv,
	exists: (path: string) => boolean = existsSync,
	platform: NodeJS.Platform = process.platform,
	home: string = resolveUserHome(env),
): string | undefined {
	const paths = platform === "win32" ? win32 : posix;
	const xdg = env.XDG_CONFIG_HOME;
	const candidates: string[] = [];
	if (env.NOGON_CONFIG) candidates.push(env.NOGON_CONFIG);
	if (env.HISTER_CONFIG) candidates.push(env.HISTER_CONFIG);
	for (const name of ["nogon", "hister"]) {
		if (platform === "darwin") {
			candidates.push(paths.join(xdg || paths.join(home, "Library", "Preferences"), name, "config.yml"));
			candidates.push(paths.join(home, "Library", "Application Support", name, "config.yml"));
		} else if (platform === "win32") {
			if (env.LOCALAPPDATA) candidates.push(paths.join(env.LOCALAPPDATA, name, "config.yml"));
			if (xdg) candidates.push(paths.join(xdg, name, "config.yml"));
			if (env.APPDATA) candidates.push(paths.join(env.APPDATA, name, "config.yml"));
		} else {
			candidates.push(paths.join(xdg || paths.join(home, ".config"), name, "config.yml"));
		}
		if (name === "hister") candidates.push(paths.join(home, ".histerrc"));
		if (platform === "darwin" || platform === "win32")
			candidates.push(paths.join(home, ".config", name, "config.yml"));
	}
	return candidates.find((path) => exists(path));
}

function commandRun(
	command: string,
	args: readonly string[],
	timeoutMs?: number,
): Promise<{ ok: boolean; reason?: string }> {
	return new Promise((resolve) => {
		let stderr = "";
		const portable = portableSpawnCommand(command, args);
		const child = spawn(portable.command, [...portable.args], {
			...(portable.windowsVerbatimArguments ? { windowsVerbatimArguments: true } : {}),
			windowsHide: true,
			stdio: ["ignore", "ignore", "pipe"],
		});
		const timer =
			timeoutMs !== undefined && timeoutMs > 0
				? setTimeout(() => {
						child.kill("SIGTERM");
						resolve({ ok: false, reason: `${command} ${args.join(" ")} timed out after ${timeoutMs}ms` });
					}, timeoutMs)
				: undefined;
		child.stderr?.on("data", (chunk: Buffer) => {
			stderr = (stderr + chunk.toString()).slice(-600);
		});
		child.on("error", (error) => {
			if (timer !== undefined) clearTimeout(timer);
			resolve({ ok: false, reason: error.message });
		});
		child.on("close", (code) => {
			if (timer !== undefined) clearTimeout(timer);
			resolve(
				code === 0
					? { ok: true }
					: { ok: false, reason: `${command} ${args.join(" ")} exited ${code}: ${stderr.trim()}` },
			);
		});
	});
}

export function systemNogonDeps(
	env: NodeJS.ProcessEnv,
	nogon: string | undefined,
	platform: NodeJS.Platform = process.platform,
): NogonServiceDeps {
	return {
		configPath: () => defaultNogonConfigPath(env, existsSync, platform),
		health: async (baseUrl) => {
			const client = new NogonClient({ baseUrl, env, timeoutMs: 3_000 });
			const result = await client.config();
			if (!result.ok) return { reachable: false, reason: result.message };
			return { reachable: true, semanticEnabled: result.value.semanticEnabled === true };
		},
		...(nogon === undefined
			? {}
			: {
					reload: (baseUrl: string) =>
						commandRun(nogon, ["--server-url", baseUrl, "--client-timeout", "30", "reload"], 35_000),
					...(platform === "darwin"
						? { restart: () => commandRun("brew", ["services", "restart", nogonServiceName(nogon)], 60_000) }
						: {}),
					reindex: (baseUrl: string) =>
						commandRun(nogon, ["--server-url", baseUrl, "--client-timeout", "0", "reindex"]),
				}),
	};
}

function backupPath(configPath: string, now: number): string {
	return join(dirname(configPath), `config.yml.bak.${now}`);
}

async function endpointOf(embedder: ManagedEmbedder): Promise<ResolvedEmbeddingEndpoint | undefined> {
	const endpoint: EmbedderEndpoint | undefined = await embedder.describeEndpoint();
	if (endpoint === undefined) return undefined;
	const dimension = endpoint.dimension ?? (await embedder.identity()).dimension;
	return { ...endpoint, dimension };
}

export async function setupNogon(options: {
	readonly entries: readonly NogonEntry[];
	readonly embedder: ManagedEmbedder;
	readonly executable: (name: string) => string | undefined;
	readonly deps: NogonServiceDeps;
	readonly sync: boolean;
	readonly assertLockOwned?: () => void;
}): Promise<{ readonly reports: readonly NogonSetupReport[]; readonly changed: boolean }> {
	const reports: NogonSetupReport[] = [];
	let changed = false;
	const binary = options.executable("nogon");
	const service = nogonServiceName(binary);
	for (const entry of options.entries) {
		if (binary === undefined) {
			reports.push({
				datasource: entry.name,
				installed: false,
				reason: "the nogon program is not installed",
				remediation: `Install it: ${INSTALL}. Then ${startCommand("nogon")} and install the Nogon browser extension.`,
			});
			continue;
		}
		const health = await (options.deps.health?.(entry.baseUrl) ?? Promise.resolve({ reachable: true }));
		const configPath = options.deps.configPath?.();
		const base: NogonSetupReport = {
			datasource: entry.name,
			installed: true,
			running: health.reachable,
			...(configPath === undefined ? {} : { configPath }),
			...(health.reachable ? {} : { reason: health.reason ?? "the Nogon server did not answer" }),
		};
		if (!entry.semantic) {
			reports.push(health.reachable ? base : { ...base, remediation: `Start it: ${startCommand(service)}` });
			continue;
		}
		const embedding = await syncEmbedding({ ...options, entry, configPath, health, binary });
		changed ||= embedding.applied;
		const remediation: string[] = [];
		if (!health.reachable) remediation.push(`Start it: ${startCommand(service)}`);
		if (!embedding.inSync && !embedding.applied && !options.sync && embedding.reason === undefined) {
			remediation.push("Make Nogon embed with the shared model: autorag setup --sync-nogon");
		}
		if (embedding.reason?.includes("inl serve"))
			remediation.push(
				SHARE_DAEMON.replace(
					"Nogon can only share a local embedding server. ",
					"Start `inl serve --idle-timeout 0` (docs/indexing/embedding-backends.md), then run `autorag setup --sync-nogon`.",
				),
			);
		if (embedding.restartRequired) remediation.push(`Restart Nogon to read its config: ${restartCommand(service)}`);
		if (embedding.reindexRequired) remediation.push("Re-embed existing pages: nogon reindex");
		reports.push({
			...base,
			embedding,
			...(remediation.length === 0 ? {} : { remediation: [...new Set(remediation)].join(" ") }),
		});
	}
	return { reports, changed };
}

async function syncEmbedding(args: {
	readonly entry: NogonEntry;
	readonly embedder: ManagedEmbedder;
	readonly deps: NogonServiceDeps;
	readonly sync: boolean;
	readonly configPath: string | undefined;
	readonly health: { readonly reachable: boolean };
	readonly binary: string;
	readonly assertLockOwned?: () => void;
}): Promise<NogonSetupEmbedding> {
	const { configPath } = args;
	if (configPath === undefined) {
		return {
			inSync: false,
			differs: [],
			applied: false,
			reason: "Nogon's config.yml was not found; start Nogon once or set NOGON_CONFIG, then run setup again",
		};
	}
	let text: string;
	try {
		text = readFileSync(configPath, "utf8");
	} catch (error) {
		return {
			inSync: false,
			differs: [],
			applied: false,
			reason: `cannot read ${configPath}: ${(error as Error).message}`,
		};
	}
	const current = readNogonSemanticSettings(text);
	if (!current.ok) return { inSync: false, differs: [], applied: false, reason: `${configPath}: ${current.reason}` };
	const endpoint = await endpointOf(args.embedder);
	if (endpoint === undefined) {
		return {
			inSync: false,
			differs: [],
			applied: false,
			reason:
				"AutoRAG embeds in-process, which Nogon cannot reach: it needs the `inl serve` daemon to share the model",
		};
	}
	const derived = deriveNogonSemanticSettings(endpoint);
	if (!derived.ok) return { inSync: false, differs: [], applied: false, reason: derived.reason };
	const differs = differingSemanticKeys(current.settings, derived.settings);
	if (differs.length === 0) return { inSync: true, differs, applied: false };
	if (!args.sync) return { inSync: false, differs, applied: false };

	const next = applyNogonSemanticSettings(text, derived.settings);
	if (!next.ok) return { inSync: false, differs, applied: false, reason: `${configPath}: ${next.reason}` };
	args.assertLockOwned?.();
	try {
		copyFileSync(configPath, backupPath(configPath, (args.deps.now ?? Date.now)()));
		writeFileSync(configPath, next.text);
	} catch (error) {
		return {
			inSync: false,
			differs,
			applied: false,
			reason: `cannot write ${configPath}: ${(error as Error).message}`,
		};
	}
	const needsReindex = reindexRequired(differs);
	let restartRequired = true;
	let reindexNeeded = needsReindex;
	let reason: string | undefined;
	let reloadedInPlace = false;
	if (args.health.reachable && args.deps.reload !== undefined) {
		const reloaded = await args.deps.reload(args.entry.baseUrl);
		if (reloaded.ok) {
			restartRequired = false;
			reloadedInPlace = true;
		} else if (args.deps.restart === undefined) {
			reason = `Nogon's config was updated but reload failed: ${reloaded.reason ?? "unknown error"}`;
		}
	}
	if (restartRequired && args.deps.restart !== undefined) {
		const restarted = await args.deps.restart();
		if (restarted.ok) restartRequired = false;
		else reason = `Nogon's config was updated but the restart failed: ${restarted.reason ?? "unknown error"}`;
	}
	if (!restartRequired && needsReindex && args.deps.reindex !== undefined) {
		const up = reloadedInPlace ? { ok: true as const } : await waitForServer(args.entry.baseUrl, args.deps);
		if (!up.ok) {
			reason = `Nogon was restarted but did not answer at ${args.entry.baseUrl} within ${up.waitedMs}ms: ${up.reason}`;
		} else {
			const reindexed = await args.deps.reindex(args.entry.baseUrl);
			if (reindexed.ok) reindexNeeded = false;
			else reason = `Nogon config was applied but reindexing failed: ${reindexed.reason ?? "unknown error"}`;
		}
	}
	return {
		inSync: true,
		differs,
		applied: true,
		restartRequired,
		reindexRequired: reindexNeeded,
		...(reason === undefined ? {} : { reason }),
	};
}

const DEFAULT_WAIT_MS = 30_000;
const POLL_MS = 500;

async function waitForServer(
	baseUrl: string,
	deps: NogonServiceDeps,
): Promise<{ readonly ok: true } | { readonly ok: false; readonly reason: string; readonly waitedMs: number }> {
	if (deps.health === undefined) return { ok: true };
	const limit = deps.waitMs ?? DEFAULT_WAIT_MS;
	const sleep = deps.sleep ?? ((ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms)));
	let waited = 0;
	let reason = "no answer";
	for (;;) {
		const health = await deps.health(baseUrl);
		if (health.reachable) return { ok: true };
		reason = health.reason ?? reason;
		if (waited >= limit) return { ok: false, reason, waitedMs: waited };
		await sleep(POLL_MS);
		waited += POLL_MS;
	}
}
