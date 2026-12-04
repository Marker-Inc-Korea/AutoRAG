import { accessSync, constants, existsSync } from "node:fs";
import { delimiter, isAbsolute, join, resolve } from "node:path";
import { resolveAutoRAGHome, resolveUserHome } from "../config/home.ts";
import { type ResolvedFileeBinary, type ResolveFileeBinaryOptions, resolveFileeBinary } from "../convert/index.ts";
import { canonicalDatasourceTemplate, datasourceSkillSupported } from "../datasource/skills/factory.ts";
import {
	findNogonEntries,
	type NogonServiceDeps,
	type NogonSetupReport,
	setupNogon,
	systemNogonDeps,
} from "../datasource/skills/nogon/setup.ts";
import { findWombatBinary } from "../datasource/skills/wombat/index.ts";
import {
	createEmbedderFromConfig,
	type EmbedderHealth,
	type EmbeddingBackend,
	type EmbeddingIdentity,
	type ManagedEmbedder,
	remoteEmbedderFromMinSync,
} from "../embedding/index.ts";
import {
	type CloudFileProbe,
	type CloudRootKind,
	canonicalPath,
	DarwinCloudProbe,
	isPathInside,
	WindowsCloudProbe,
} from "../filesystem/cloud-placeholder.ts";
import { acquireFileLock, type FileLockHandle } from "../filesystem/file-lock.ts";
import { resolveMinSyncBinary } from "../minsync/binary.ts";
import { AUTO_RETRIEVER_ID, isSparseOnlyEmbedder } from "../minsync/embedder-config.ts";
import type { MinSyncEmbedderConfig } from "../minsync/types.ts";
import { normalizeEmbedder, readRawConfigObject, writeConfigObject } from "./config.ts";

export type SetupDatasourceState = "configured" | "skipped" | "blocked";
export interface SetupDatasourceReport {
	readonly name: string;
	readonly state: SetupDatasourceState;
	readonly reason?: string;
}
export interface SetupEmbeddingReport {
	/** Where text is embedded: a configured remote endpoint, the `inl serve` daemon, or MinSync in-process. */
	readonly backend?: Exclude<EmbeddingBackend, "none">;
	readonly provider?: string;
	readonly model?: string;
	readonly dimension?: number;
	/** Why no embedding backend is available. */
	readonly reason?: string;
}
export type SetupFileeState = "installed" | "cached" | "path" | "configured" | "skipped" | "failed";
/**
 * One cloud or network folder detected on this machine that no `searchPaths`
 * entry covers. The path is the folder's own absolute location; the command is
 * the exact `autorag init` invocation that adds it to the config's
 * `searchPaths`. Detection reads directory metadata only (never file
 * contents) and a probe that fails is dropped, never fatal.
 */
export interface SetupCloudFolderReport {
	readonly path: string;
	readonly kind: CloudRootKind;
	/** Exact command that adds this folder to `searchPaths` on a fresh config. */
	readonly command: string;
}
/** The Filee command line behind `convert_files`; setup installs it unless the operator opted out. */
export interface SetupFileeReport {
	readonly state: SetupFileeState;
	readonly path?: string;
	readonly reason?: string;
}

export interface SetupReport {
	readonly ok: boolean;
	readonly mode: "semantic" | "sparse";
	readonly embedding: SetupEmbeddingReport;
	readonly datasources: readonly SetupDatasourceReport[];
	readonly remediation?: string;
	/** One entry per configured `nogon` datasource; absent when none is configured. */
	readonly nogon?: NogonSetupReport;
	/** Every configured `nogon` datasource, when there is more than one. */
	readonly nogons?: readonly NogonSetupReport[];
	/** Present on every run; `skipped` when `filee.enabled` or `filee.autoInstall` is false. */
	readonly filee?: SetupFileeReport;
	/**
	 * Cloud and network folders this machine has that no `searchPaths` entry
	 * covers, each with the command that adds it. Absent when there are none or
	 * on a platform without a probe. Never affects `ok`.
	 */
	readonly cloudFolders?: readonly SetupCloudFolderReport[];
	readonly changed: boolean;
}

export interface SetupDeps {
	/** Embedding backend probe; defaults to the one built from the config's `minSync.embedder`. */
	readonly embedder?: ManagedEmbedder;
	readonly env?: NodeJS.ProcessEnv;
	readonly pathExists?: (path: string) => boolean;
	/** Optional readability probe for TCC-protected native stores (e.g. macOS Messages chat.db). */
	readonly pathReadable?: (path: string) => boolean;
	readonly executable?: (name: string) => string | undefined;
	/** Host platform; defaults to `process.platform`. Decides which platform-bound datasources setup offers. */
	readonly platform?: NodeJS.Platform;
	readonly acquireLock?: (path: string) => FileLockHandle;
	/** Nogon's config path, health, restart and reindex; defaults to the real programs. */
	readonly nogon?: NogonServiceDeps;
	/** Finds or installs filee-cli; defaults to the pinned release download. */
	readonly filee?: (
		options: Pick<ResolveFileeBinaryOptions, "executable" | "autoInstall">,
	) => Promise<ResolvedFileeBinary>;
	/**
	 * Cloud/network root probe; defaults to the platform probe (`DarwinCloudProbe`
	 * on macOS, `WindowsCloudProbe` on Windows, none elsewhere). Injected by
	 * tests so they need no real cloud mounts.
	 */
	readonly cloudProbe?: CloudFileProbe;
}

const LOCK_TIMEOUT_MS = 10_000;
const LOCK_STALE_MS = 30_000;
const REMEDIATION =
	"Semantic search needs an embedding backend: run `inl serve --idle-timeout 0` as a service (docs/indexing/embedding-backends.md), or point `minSync.embedder` at a remote endpoint, then run `autorag setup` again.";
const BUILTIN_BINARIES: Readonly<Record<string, string>> = {
	kakao: "lazykatok",
	lark: "lark-cli",
	whatsapp: "wacrawl",
	telegram: "telecrawl",
	slack: "slacrawl",
	discord: "discrawl",
	notion: "notcrawl",
	mailcrawl: "mailcrawl",
	nogon: "nogon",
	wombat: "wombat",
};
/**
 * Connectors AutoRAG authenticates itself. Every other built-in datasource is
 * CLI-backed: the external CLI owns its archive, its index, and its
 * credentials, so the probe never requires an env token for one.
 */
const DEFAULT_CREDENTIALS: Readonly<Record<string, readonly string[]>> = {
	github: ["GITHUB_TOKEN"],
};

function executableInPath(name: string, env: NodeJS.ProcessEnv): string | undefined {
	// `cargo install wombat-sessions` lands in ~/.cargo/bin, which a desktop app's PATH often omits.
	if (name === "wombat") return findWombatBinary(env);
	if (name.includes("/") || name.includes("\\")) {
		try {
			accessSync(name, constants.X_OK);
			return name;
		} catch {
			return undefined;
		}
	}
	for (const dir of (env.PATH ?? "").split(delimiter)) {
		if (!dir) continue;
		const candidate = join(dir, process.platform === "win32" ? `${name}.exe` : name);
		try {
			accessSync(candidate, constants.X_OK);
			return candidate;
		} catch {}
	}
	return undefined;
}
function safeReason(value: unknown): string {
	const text = value instanceof Error ? value.message : String(value);
	return text
		.replace(/(?<![\w@.-])(?:[A-Za-z]:)?\/[^\s'"`]+/g, "<path>")
		.replace(/\b(?:token|key|secret|password)\s*[=:]\s*\S+/gi, "$1=<redacted>")
		.slice(0, 180);
}
function configuredCredentialNames(entry: Record<string, unknown> | undefined, datasource: string): string[] {
	const names = [...(DEFAULT_CREDENTIALS[datasource] ?? [])];
	for (const key of ["tokenEnv", "apiKeyEnv", "credentialEnv"]) {
		if (typeof entry?.[key] === "string") names.push(entry[key] as string);
	}
	return [...new Set(names)];
}
/**
 * Native-store locations a datasource may use; the store counts as present
 * when any of them exists. An explicit connector path wins. Discord reads
 * discrawl's own default store (the client never forces an AutoRAG-managed
 * config unless the operator configures one), so every documented discrawl
 * default is accepted, plus the AutoRAG-managed workspace store.
 */
function storesFor(
	name: string,
	entry: Record<string, unknown> | undefined,
	workspace: string,
	env: NodeJS.ProcessEnv,
): readonly string[] {
	for (const key of ["storePath", "databasePath", "dataDir", "vaultPath", "configPath"]) {
		if (typeof entry?.[key] === "string") return [entry[key] as string];
	}
	if (name === "discord") return discrawlStoreCandidates(workspace, env);
	if (name === "kakao") return [join(workspace, ".autorag", "datasources", "lazykatok")];
	if (name === "imessage") return [join(resolveUserHome(env), "Library", "Messages", "chat.db")];
	return [];
}

function discrawlStoreCandidates(workspace: string, env: NodeJS.ProcessEnv): readonly string[] {
	const home = resolveUserHome(env);
	// XDG_DATA_HOME must be absolute; a relative value is ignored per the spec.
	const xdgDataHome = env.XDG_DATA_HOME;
	return [
		...(xdgDataHome && isAbsolute(xdgDataHome) ? [join(xdgDataHome, "discrawl", "discrawl.db")] : []),
		join(home, "Library", "Application Support", "discrawl", "discrawl.db"),
		join(home, ".local", "share", "discrawl", "discrawl.db"),
		join(home, ".discrawl", "discrawl.db"),
		join(workspace, ".autorag", "datasources", "discrawl", "discrawl.db"),
	];
}
function datasourceNames(config: Record<string, unknown>, platform: NodeJS.Platform): string[] {
	const configured = Object.keys((config.datasources ?? {}) as Record<string, unknown>);
	return [
		...new Set([
			...configured,
			"discord",
			// Platform-bound datasources (kakao, imessage: macOS only) are offered only where their backend exists.
			...(datasourceSkillSupported("kakao", platform) ? ["kakao"] : []),
			...(datasourceSkillSupported("imessage", platform) ? ["imessage"] : []),
			"lark",
			"slack",
			"telegram",
			"whatsapp",
			"mailcrawl",
			"notion",
			"github",
			"obsidian",
			"rss",
			"wombat",
		]),
	];
}

/** A probe for this machine's non-physical roots; none on a platform AutoRAG does not detect them on. */
function defaultCloudProbe(platform: NodeJS.Platform, env: NodeJS.ProcessEnv): CloudFileProbe | undefined {
	if (platform === "darwin") return new DarwinCloudProbe({ home: resolveUserHome(env) });
	if (platform === "win32") return new WindowsCloudProbe();
	return undefined;
}

/** Absolute search paths a raw config's `searchPaths` resolves to; relative entries resolve against the workspace. */
function resolvedSearchPaths(raw: Record<string, unknown>, workspacePath: string): string[] {
	const paths = Array.isArray(raw.searchPaths)
		? raw.searchPaths.filter((path): path is string => typeof path === "string" && path.length > 0)
		: [];
	return paths.map((path) => (isAbsolute(path) ? path : resolve(workspacePath, path)));
}

/**
 * Quote a path for a copy-pasteable `autorag ... --search-paths` command. A folder name is user-controlled, so it
 * is single-quoted, which keeps quotes, backslashes, `$(...)` and backticks literal: POSIX shells end and reopen
 * the quote around an embedded `'` (`'\''`); PowerShell, Windows' default terminal, doubles it (`''`).
 */
function quoteCommandArg(value: string, platform: NodeJS.Platform): string {
	return platform === "win32" ? `'${value.replaceAll("'", "''")}'` : `'${value.replaceAll("'", "'\\''")}'`;
}

/**
 * Cloud and network folders this machine has that no search path covers, each with the command that adds it.
 * Reads directory metadata only and never fails setup: a probe error contributes no folders.
 */
async function detectCloudFolders(
	raw: Record<string, unknown>,
	workspacePath: string,
	probe: CloudFileProbe | undefined,
	platform: NodeJS.Platform,
): Promise<readonly SetupCloudFolderReport[]> {
	if (probe === undefined) return [];
	try {
		const searchPaths = resolvedSearchPaths(raw, workspacePath);
		const covered = searchPaths.map((path) => canonicalPath(path));
		const roots = await probe.cloudRoots(searchPaths);
		return roots
			.map((root) => ({ root, canonical: canonicalPath(root.path) }))
			.filter(({ canonical }) => !covered.some((path) => isPathInside(path, canonical)))
			.map(({ root }) => ({
				path: root.path,
				kind: root.kind,
				command: `autorag init --search-paths ${quoteCommandArg(root.path, platform)}`,
			}));
	} catch {
		return [];
	}
}

export async function runSetup(options: {
	configPath: string;
	workspacePath: string;
	/** Write Nogon's `semantic_search` to the shared embedding model (and restart/reindex it). Off by default. */
	syncNogon?: boolean;
	deps?: SetupDeps;
}): Promise<SetupReport> {
	const env = options.deps?.env ?? process.env;
	const home = resolveAutoRAGHome(env);
	const lock =
		options.deps?.acquireLock?.(join(home, "setup.lock")) ??
		acquireFileLock(join(home, "setup.lock"), {
			timeoutMs: LOCK_TIMEOUT_MS,
			staleMs: LOCK_STALE_MS,
			retryMs: 10,
			timeoutError: () => new Error("Timed out waiting for setup lock"),
		});
	let embedder: ManagedEmbedder | undefined;
	try {
		const raw = readRawConfigObject(options.configPath);
		const rawMinSync = raw.minSync && typeof raw.minSync === "object" ? (raw.minSync as Record<string, unknown>) : {};
		let configuredEmbedder: MinSyncEmbedderConfig | undefined;
		try {
			configuredEmbedder = normalizeEmbedder(rawMinSync.embedder, "minSync.embedder");
		} catch {
			configuredEmbedder = undefined;
		}
		const sparseOnly = isSparseOnlyEmbedder(configuredEmbedder);
		const isLocalEmbedder = !sparseOnly && remoteEmbedderFromMinSync(configuredEmbedder) === undefined;
		embedder =
			options.deps?.embedder ??
			createEmbedderFromConfig({
				embedder: configuredEmbedder,
				env,
				home: resolveUserHome(env),
				autoStart: rawMinSync.autoInstall !== false,
				resolveMinSyncBinary: () =>
					resolveMinSyncBinary({
						root: options.workspacePath,
						...(typeof rawMinSync.binaryPath === "string" ? { binaryPath: rawMinSync.binaryPath } : {}),
						autoInstall: rawMinSync.autoInstall !== false,
					}),
			});
		let embedding: SetupEmbeddingReport;
		// A sparse-only index asked for no dense embedder, so none is probed and its absence is not a fault.
		try {
			let health: EmbedderHealth = sparseOnly
				? { backend: "none", alive: false, detail: "sparse-only index: no dense embedder is configured" }
				: await embedder.health();
			if (
				!health.alive &&
				isLocalEmbedder &&
				options.deps?.embedder === undefined &&
				rawMinSync.autoInstall !== false
			) {
				// Auto-start `inl serve` (or `minsync serve`) on setup when no daemon is running (#2216).
				const identity: EmbeddingIdentity = await embedder.identity();
				health = await embedder.health();
				if (health.alive && health.backend !== "none") {
					embedding = {
						backend: health.backend,
						provider: identity.provider,
						model: identity.model,
						dimension: identity.dimension,
					};
				} else {
					embedding = {
						backend: "daemon",
						provider: identity.provider,
						model: identity.model,
						dimension: identity.dimension,
					};
				}
			} else if (health.alive && health.backend !== "none") {
				const identity: EmbeddingIdentity = await embedder.identity();
				embedding = {
					backend: health.backend,
					provider: identity.provider,
					model: identity.model,
					dimension: identity.dimension,
				};
			} else {
				// The way out is the report's own `remediation` field; the reason is only what was observed.
				embedding = { reason: safeReason(health.detail ?? "no embedding backend answers") };
			}
		} catch (error) {
			// Embedding is independent from datasource probes: the report stays useful in sparse mode, but the
			// failure reason must reach the caller instead of being discarded.
			embedding = { reason: safeReason(error) };
		}
		const semantic = embedding.backend !== undefined;
		const datasources: SetupDatasourceReport[] = [];
		const source = (raw.datasources ?? {}) as Record<string, unknown>;
		const exists = options.deps?.pathExists ?? existsSync;
		const readable =
			options.deps?.pathReadable ??
			(options.deps?.pathExists !== undefined
				? undefined
				: (target: string) => {
						try {
							accessSync(target, constants.R_OK);
							return true;
						} catch {
							return false;
						}
					});
		const resolveExecutable = options.deps?.executable ?? ((name: string) => executableInPath(name, env));
		// Nogon was `hister` before v0.22.0 and Homebrew keeps the old program until it relinks, so an install that
		// has not been upgraded yet still answers to the old name.
		const executable = (name: string): string | undefined =>
			resolveExecutable(name) ?? (name === "nogon" ? resolveExecutable("hister") : undefined);
		const platform = options.deps?.platform ?? process.platform;
		for (const name of datasourceNames(raw, platform)) {
			const value = source[name];
			if (value === false) {
				datasources.push({ name, state: "skipped", reason: "disabled by operator" });
				continue;
			}
			const entry = value && typeof value === "object" ? (value as Record<string, unknown>) : undefined;
			const type = canonicalDatasourceTemplate(typeof entry?.type === "string" ? entry.type : name);
			if (!datasourceSkillSupported(type, platform)) {
				datasources.push({ name, state: "skipped", reason: `not supported on ${platform}` });
				continue;
			}
			const binary = BUILTIN_BINARIES[type];
			if (
				binary &&
				executable(
					typeof entry?.connector === "object" &&
						entry.connector &&
						typeof (entry.connector as Record<string, unknown>).binaryPath === "string"
						? ((entry.connector as Record<string, unknown>).binaryPath as string)
						: binary,
				) === undefined
			) {
				datasources.push({ name, state: "skipped", reason: `missing ${binary} binary` });
				continue;
			}
			const connector = entry?.connector as Record<string, unknown> | undefined;
			// A CLI-backed datasource owns its own credentials (native store,
			// keychain, tool config), so an env credential is never a requirement for
			// it — the probe must mirror what a refresh actually needs.
			if (binary === undefined) {
				const missingCredential = configuredCredentialNames(connector, type).find(
					(key) => env[key] === undefined || env[key] === "",
				);
				if (missingCredential) {
					datasources.push({
						name,
						state: "skipped",
						reason: `credential ${missingCredential} is unavailable`,
					});
					continue;
				}
			}
			const stores = storesFor(
				type,
				entry?.connector as Record<string, unknown> | undefined,
				options.workspacePath,
				env,
			);
			const presentStores = stores.filter((store) => exists(store));
			if (stores.length > 0 && presentStores.length === 0) {
				datasources.push({ name, state: "skipped", reason: "native store is not present" });
				continue;
			}
			if (
				type === "imessage" &&
				readable !== undefined &&
				presentStores.length > 0 &&
				!presentStores.some(readable)
			) {
				datasources.push({
					name,
					state: "skipped",
					reason: "Full Disk Access permission required for Messages database",
				});
				continue;
			}
			if (value === undefined) {
				datasources.push({ name, state: "skipped", reason: "not configured" });
				continue;
			}
			const semanticDatasource = new Set([
				"discord",
				"imessage",
				"kakao",
				"slack",
				"telegram",
				"whatsapp",
				"mailcrawl",
				"wombat",
			]);
			const semanticDisabled =
				connector?.semantic === false ||
				(typeof connector?.semantic === "object" &&
					connector.semantic !== null &&
					(connector.semantic as { enabled?: unknown }).enabled === false);
			if (semanticDatasource.has(type) && !semanticDisabled && !semantic) {
				datasources.push({ name, state: "blocked", reason: "embedding model is unavailable" });
			} else {
				datasources.push({ name, state: "configured" });
			}
		}
		let changed = false;
		// An existing embedder block is operator-owned, including remote endpoints and dimensions. Only an
		// absent one is created, and it names MinSync's own local default rather than any AutoRAG runtime.
		if (
			semantic &&
			Object.keys(rawMinSync.embedder && typeof rawMinSync.embedder === "object" ? rawMinSync.embedder : {})
				.length === 0
		) {
			const next = {
				...raw,
				minSync: {
					...rawMinSync,
					enabled: true,
					autoInstall: rawMinSync.autoInstall !== false,
					embedder: { id: AUTO_RETRIEVER_ID },
				},
			};
			lock.assertOwned();
			writeConfigObject(options.configPath, next);
			changed = true;
		}
		const nogonEntries = findNogonEntries(raw);
		let nogonReports: readonly NogonSetupReport[] = [];
		if (nogonEntries.length > 0) {
			const nogonDeps = options.deps?.nogon ?? systemNogonDeps(env, executable("nogon"));
			const nogonResult = await setupNogon({
				entries: nogonEntries,
				embedder,
				executable,
				deps: nogonDeps,
				sync: options.syncNogon === true,
				assertLockOwned: () => lock.assertOwned(),
			});
			nogonReports = nogonResult.reports;
			changed ||= nogonResult.changed;
		}
		const fileeReport = await setupFilee(
			raw.filee,
			options.deps?.filee ?? ((o) => resolveFileeBinary({ ...o, env })),
		);
		// Cloud/network folders the user has not pointed `searchPaths` at: pure metadata detection, reported so
		// a mounted share (or a retired cloud datasource) can move to the folder-based path.
		const cloudFolders = await detectCloudFolders(
			raw,
			options.workspacePath,
			options.deps?.cloudProbe ?? defaultCloudProbe(platform, env),
			platform,
		);
		return {
			ok: semantic || datasources.some((d) => d.state === "configured"),
			mode: semantic ? "semantic" : "sparse",
			embedding,
			datasources,
			filee: fileeReport,
			...(cloudFolders.length === 0 ? {} : { cloudFolders }),
			...(semantic || sparseOnly ? {} : { remediation: REMEDIATION }),
			...(nogonReports[0] === undefined ? {} : { nogon: nogonReports[0] }),
			...(nogonReports.length > 1 ? { nogons: nogonReports } : {}),
			changed,
		};
	} finally {
		lock.release();
		// A caller-supplied embedder belongs to the caller; one built here is released with the process.
		if (options.deps?.embedder === undefined) await embedder?.close();
	}
}

/** Install filee-cli unless disabled; a failed install is reported, never fatal, because conversion is optional. */
async function setupFilee(rawFilee: unknown, resolve: NonNullable<SetupDeps["filee"]>): Promise<SetupFileeReport> {
	const filee = rawFilee !== null && typeof rawFilee === "object" ? (rawFilee as Record<string, unknown>) : {};
	if (filee.enabled === false) return { state: "skipped", reason: "disabled by operator (filee.enabled)" };
	if (filee.autoInstall === false) return { state: "skipped", reason: "filee.autoInstall is false" };
	try {
		const resolved = await resolve({
			executable: typeof filee.binaryPath === "string" ? filee.binaryPath : undefined,
			autoInstall: undefined,
		});
		return { state: resolved.source, path: resolved.path };
	} catch (error) {
		return { state: "failed", reason: safeReason(error) };
	}
}
