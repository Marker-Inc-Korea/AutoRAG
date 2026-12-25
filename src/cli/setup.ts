import { accessSync, constants, existsSync } from "node:fs";
import { delimiter, isAbsolute, join, resolve, win32 } from "node:path";
import { resolveAutoRAGHome, resolveUserHome } from "../config/home.ts";
import { type ResolvedFileeBinary, type ResolveFileeBinaryOptions, resolveFileeBinary } from "../convert/index.ts";
import {
	type BookmarkBrowser,
	type DiscoverBookmarkFilesOptions,
	discoverBookmarkFiles,
} from "../datasource/skills/bookmarks/paths.ts";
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
import { getEnvEntry } from "../process/controlled-env.ts";
import { pathEnvValue } from "../process/path-env.ts";
import { normalizeEmbedder, readRawConfigObject, writeConfigObject } from "./config.ts";

export type SetupDatasourceState = "configured" | "skipped" | "blocked";
export interface SetupDatasourceReport {
	readonly name: string;
	readonly state: SetupDatasourceState;
	readonly reason?: string;
}
export interface SetupEmbeddingReport {
	readonly backend?: Exclude<EmbeddingBackend, "none">;
	readonly provider?: string;
	readonly model?: string;
	readonly dimension?: number;
	readonly reason?: string;
}
export type SetupFileeState = "installed" | "cached" | "path" | "configured" | "skipped" | "failed";
export interface SetupCloudFolderReport {
	readonly path: string;
	readonly kind: CloudRootKind;
	readonly command: string;
}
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
	readonly nogon?: NogonSetupReport;
	readonly nogons?: readonly NogonSetupReport[];
	readonly filee?: SetupFileeReport;
	readonly cloudFolders?: readonly SetupCloudFolderReport[];
	readonly changed: boolean;
}

export interface SetupDeps {
	readonly embedder?: ManagedEmbedder;
	readonly env?: NodeJS.ProcessEnv;
	readonly pathExists?: (path: string) => boolean;
	readonly executable?: (name: string) => string | undefined;
	readonly platform?: NodeJS.Platform;
	readonly acquireLock?: (path: string) => FileLockHandle;
	readonly nogon?: NogonServiceDeps;
	readonly filee?: (
		options: Pick<ResolveFileeBinaryOptions, "executable" | "autoInstall">,
	) => Promise<ResolvedFileeBinary>;
	readonly cloudProbe?: CloudFileProbe;
}

const LOCK_TIMEOUT_MS = 10_000;
const LOCK_STALE_MS = 30_000;
const REMEDIATION =
	"Semantic search needs an embedding backend: run `inl serve --idle-timeout 0` as a service (docs/indexing/embedding-backends.md), or point `minSync.embedder` at a remote endpoint, then run `autorag setup` again.";
const BUILTIN_BINARIES: Readonly<Record<string, string>> = {
	kakao: "lazykatok",
	imessage: "imsgcrawl",
	lark: "lark-cli",
	whatsapp: "wacrawl",
	telegram: "telecrawl",
	teams: "teamscrawl",
	slack: "slacrawl",
	discord: "discrawl",
	notion: "notcrawl",
	mailcrawl: "mailcrawl",
	nogon: "nogon",
	wombat: "wombat",
};
const DEFAULT_CREDENTIALS: Readonly<Record<string, readonly string[]>> = {
	github: ["GITHUB_TOKEN"],
};

function executableInPath(name: string, env: NodeJS.ProcessEnv): string | undefined {
	if (name === "wombat") return findWombatBinary(env);
	if (name.includes("/") || name.includes("\\")) {
		try {
			accessSync(name, constants.X_OK);
			return name;
		} catch {
			return undefined;
		}
	}
	for (const dir of (pathEnvValue(env) ?? "").split(delimiter)) {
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
function bookmarkDiscoveryOptions(
	entry: Record<string, unknown> | undefined,
	platform: NodeJS.Platform,
	env: NodeJS.ProcessEnv,
): DiscoverBookmarkFilesOptions {
	const browsers = Array.isArray(entry?.browsers)
		? entry.browsers.filter((item): item is BookmarkBrowser => typeof item === "string" && item.trim().length > 0)
		: undefined;
	const profiles = Array.isArray(entry?.profiles)
		? entry.profiles.filter((item): item is string => typeof item === "string" && item.trim().length > 0)
		: undefined;
	return {
		...(typeof entry?.profilePath === "string" ? { profilePath: entry.profilePath } : {}),
		...(typeof entry?.profileLabel === "string" ? { profileLabel: entry.profileLabel } : {}),
		...(browsers !== undefined && browsers.length > 0 ? { browsers } : {}),
		...(profiles !== undefined && profiles.length > 0 ? { profiles } : {}),
		platform,
		env,
	};
}

function storesFor(
	name: string,
	entry: Record<string, unknown> | undefined,
	workspace: string,
	env: NodeJS.ProcessEnv,
	platform: NodeJS.Platform,
): readonly string[] {
	for (const key of ["storePath", "databasePath", "dataDir", "vaultPath", "configPath"]) {
		if (typeof entry?.[key] === "string") return [entry[key] as string];
	}
	if (name === "discord") return discrawlStoreCandidates(workspace, env, platform);
	if (name === "kakao") return [join(workspace, ".autorag", "datasources", "lazykatok")];
	return [];
}

function discrawlStoreCandidates(
	workspace: string,
	env: NodeJS.ProcessEnv,
	platform: NodeJS.Platform = process.platform,
): readonly string[] {
	const home = resolveUserHome(env);
	const xdgDataHome = env.XDG_DATA_HOME;
	const localAppData = platform === "win32" ? getEnvEntry(env, "LOCALAPPDATA", "win32") : undefined;
	return [
		...(localAppData && (win32.isAbsolute(localAppData) || isAbsolute(localAppData))
			? [join(localAppData, "discrawl", "discrawl.db")]
			: []),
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
			...(datasourceSkillSupported("kakao", platform) ? ["kakao"] : []),
			...(datasourceSkillSupported("imessage", platform) ? ["imessage"] : []),
			...(datasourceSkillSupported("apple-notes", platform) ? ["apple-notes"] : []),
			"lark",
			"slack",
			"teams",
			"telegram",
			"whatsapp",
			"mailcrawl",
			"notion",
			"github",
			"obsidian",
			"rss",
			"wombat",
			"bookmarks",
		]),
	];
}

function defaultCloudProbe(platform: NodeJS.Platform, env: NodeJS.ProcessEnv): CloudFileProbe | undefined {
	if (platform === "darwin") return new DarwinCloudProbe({ home: resolveUserHome(env) });
	if (platform === "win32") return new WindowsCloudProbe();
	return undefined;
}

function resolvedSearchPaths(raw: Record<string, unknown>, workspacePath: string): string[] {
	const paths = Array.isArray(raw.searchPaths)
		? raw.searchPaths.filter((path): path is string => typeof path === "string" && path.length > 0)
		: [];
	return paths.map((path) => (isAbsolute(path) ? path : resolve(workspacePath, path)));
}

function quoteCommandArg(value: string, platform: NodeJS.Platform): string {
	return platform === "win32" ? `'${value.replaceAll("'", "''")}'` : `'${value.replaceAll("'", "'\\''")}'`;
}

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
				embedding = { reason: safeReason(health.detail ?? "no embedding backend answers") };
			}
		} catch (error) {
			embedding = { reason: safeReason(error) };
		}
		const semantic = embedding.backend !== undefined;
		const datasources: SetupDatasourceReport[] = [];
		const source = (raw.datasources ?? {}) as Record<string, unknown>;
		const exists = options.deps?.pathExists ?? existsSync;
		const resolveExecutable = options.deps?.executable ?? ((name: string) => executableInPath(name, env));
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
			if (type === "bookmarks") {
				const discovered = discoverBookmarkFiles(bookmarkDiscoveryOptions(connector, platform, env));
				if (!discovered.files.some((file) => exists(file.filePath))) {
					datasources.push({
						name,
						state: "skipped",
						reason:
							discovered.explicitError === "permission"
								? "native store is not accessible (permission denied)"
								: "native store is not present",
					});
					continue;
				}
			} else {
				const stores = storesFor(type, connector, options.workspacePath, env, platform);
				if (stores.length > 0 && !stores.some((store) => exists(store))) {
					datasources.push({ name, state: "skipped", reason: "native store is not present" });
					continue;
				}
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
				"teams",
				"telegram",
				"whatsapp",
				"mailcrawl",
				"wombat",
			]);
			if (semanticDatasource.has(type) && !semantic) {
				datasources.push({ name, state: "blocked", reason: "embedding model is unavailable" });
			} else {
				datasources.push({ name, state: "configured" });
			}
		}
		let changed = false;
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
			const nogonDeps = options.deps?.nogon ?? systemNogonDeps(env, executable("nogon"), platform);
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
		if (options.deps?.embedder === undefined) await embedder?.close();
	}
}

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
