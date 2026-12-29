import { execFileSync } from "node:child_process";
import {
	cpSync,
	existsSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	rmSync,
	statSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, isAbsolute, join, normalize, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { writeFileAtomic } from "../mirror/atomic-write.ts";
import { removeAllMaterializedAutomations, syncMaterializedAutomationsEnabled } from "./automation-watch.ts";
import {
	checkExtensionCompatibility,
	compareSemver,
	type ResolvedRegistryRelease,
	selectCompatibleRegistryVersion,
} from "./compat.ts";
import type { ExtensionHealthcheckResult } from "./datasource-protocol.ts";
import { ExtensionDatasourceSkill } from "./datasource-skill.ts";
import { computeDirectoryIntegrity, normalizeSha256, sha256Buffer, verifyBufferSha256 } from "./integrity.ts";
import { defaultExtensionHostInfo } from "./loader.ts";
import { EXTENSION_MANIFEST_FILENAME, extensionInstallDir, extensionsRoot, registryCachePath } from "./paths.ts";
import {
	loadExtensionManifest,
	parseRegistryIndex,
	stripSecretFieldsFromConfig,
	validateExtensionConfig,
} from "./schema.ts";
import { createExtensionSecretManager, type ExtensionSecretManager } from "./secrets.ts";
import {
	getInstalledExtension,
	listInstalledExtensions,
	mutateInstalledLockfile,
	removeInstalledExtensionRecord,
	upsertInstalledExtension,
} from "./store.ts";
import type {
	ExtensionHostInfo,
	ExtensionKind,
	ExtensionManifest,
	ExtensionRegistryIndex,
	InstalledExtensionRecord,
	RegistryExtensionEntry,
	RevokedExtensionEntry,
} from "./types.ts";

export const DEFAULT_EXTENSION_REGISTRY_URL =
	"https://github.com/Marker-Inc-Korea/AutoRAG/releases/download/extensions-registry/registry.json";
export const EXTENSION_REGISTRY_URL_ENV = "AUTORAG_EXTENSION_REGISTRY_URL";

const REGISTRY_FETCH_TIMEOUT_MS = 15_000;
const ARCHIVE_FETCH_TIMEOUT_MS = 60_000;

export interface RegistryClientOptions {
	readonly registryUrl?: string;
	readonly env?: NodeJS.ProcessEnv;
	readonly home?: string;
	readonly fetchImpl?: typeof fetch;
	readonly host?: ExtensionHostInfo;
	readonly secrets?: ExtensionSecretManager;
}

export function resolveRegistryUrl(options: RegistryClientOptions = {}): string {
	const explicit = options.registryUrl?.trim();
	if (explicit && explicit.length > 0) return explicit;
	const fromEnv = (options.env ?? process.env)[EXTENSION_REGISTRY_URL_ENV]?.trim();
	if (fromEnv && fromEnv.length > 0) return fromEnv;
	return DEFAULT_EXTENSION_REGISTRY_URL;
}

async function readResourceBytes(urlOrPath: string, fetchImpl: typeof fetch, timeoutMs: number): Promise<Buffer> {
	if (urlOrPath.startsWith("file://")) {
		return readFileSync(fileURLToPath(urlOrPath));
	}
	if (isAbsolute(urlOrPath) || existsSync(urlOrPath)) {
		return readFileSync(urlOrPath);
	}
	const controller = new AbortController();
	const timer = setTimeout(() => controller.abort(), timeoutMs);
	timer.unref?.();
	try {
		const res = await fetchImpl(urlOrPath, { signal: controller.signal });
		if (!res.ok) {
			throw new Error(`HTTP ${res.status} fetching ${urlOrPath}`);
		}
		return Buffer.from(await res.arrayBuffer());
	} finally {
		clearTimeout(timer);
	}
}

function resolveTarballUrl(tarballUrl: string, registryUrl: string): string {
	if (/^https?:\/\//iu.test(tarballUrl) || tarballUrl.startsWith("file://") || isAbsolute(tarballUrl)) {
		return tarballUrl;
	}
	if (/^https?:\/\//iu.test(registryUrl) || registryUrl.startsWith("file://")) {
		return new URL(tarballUrl, registryUrl).toString();
	}
	return resolve(dirname(registryUrl), tarballUrl);
}

export function readCachedRegistryIndex(options: RegistryClientOptions = {}): ExtensionRegistryIndex | null {
	const cacheFile = registryCachePath(options.env, options.home);
	if (!existsSync(cacheFile)) return null;
	try {
		const parsed: unknown = JSON.parse(readFileSync(cacheFile, "utf8"));
		return parseRegistryIndex(parsed);
	} catch {
		return null;
	}
}

export function findExtensionRevocation(
	revoked: readonly RevokedExtensionEntry[] | undefined,
	id: string,
	version: string,
): RevokedExtensionEntry | undefined {
	if (revoked === undefined || revoked.length === 0) return undefined;
	return revoked.find(
		(entry) => entry.id === id && (entry.versions === "*" || entry.versions.includes(version)),
	);
}

export function enforceRegistryRevocations(
	index: ExtensionRegistryIndex,
	options: { readonly env?: NodeJS.ProcessEnv; readonly home?: string } = {},
): readonly { readonly id: string; readonly version: string; readonly reason: string }[] {
	if (index.revoked === undefined || index.revoked.length === 0) return [];
	const installed = listInstalledExtensions(options);
	const disabled: { readonly id: string; readonly version: string; readonly reason: string }[] = [];
	for (const rec of installed) {
		const hit = findExtensionRevocation(index.revoked, rec.id, rec.version);
		if (hit === undefined) continue;
		if (rec.enabled) {
			setExtensionEnabled(rec.id, false, options);
		}
		disabled.push({ id: rec.id, version: rec.version, reason: hit.reason });
	}
	return disabled;
}

export async function fetchRegistryIndex(
	options: RegistryClientOptions & { readonly useCacheFallback?: boolean } = {},
): Promise<ExtensionRegistryIndex> {
	const url = resolveRegistryUrl(options);
	const fetchImpl = options.fetchImpl ?? fetch;
	try {
		const rawBytes = await readResourceBytes(url, fetchImpl, REGISTRY_FETCH_TIMEOUT_MS);
		const parsed: unknown = JSON.parse(rawBytes.toString("utf8"));
		const index = parseRegistryIndex(parsed, url);
		try {
			const cacheFile = registryCachePath(options.env, options.home);
			mkdirSync(dirname(cacheFile), { recursive: true });
			writeFileAtomic(cacheFile, `${JSON.stringify(index, null, 2)}\n`);
		} catch {}
		try {
			enforceRegistryRevocations(index, { env: options.env, home: options.home });
		} catch {}
		return index;
	} catch (error) {
		if (options.useCacheFallback !== false) {
			const cached = readCachedRegistryIndex(options);
			if (cached !== null) return cached;
		}
		throw error;
	}
}

export interface RegistrySearchResult {
	readonly entry: RegistryExtensionEntry;
	readonly resolvedRelease: ResolvedRegistryRelease;
	readonly installed?: InstalledExtensionRecord;
	readonly updateAvailable: boolean;
}

export async function searchRegistryExtensions(
	options: RegistryClientOptions & {
		readonly query?: string;
		readonly kind?: ExtensionKind;
		readonly category?: string;
	} = {},
): Promise<readonly RegistrySearchResult[]> {
	const index = await fetchRegistryIndex(options);
	const host = options.host ?? defaultExtensionHostInfo();
	const installedList = listInstalledExtensions({ env: options.env, home: options.home });
	const installedById = new Map(installedList.map((r) => [r.id, r]));
	const needle = options.query?.trim().toLowerCase() ?? "";

	const results: RegistrySearchResult[] = [];
	for (const entry of index.extensions) {
		if (findExtensionRevocation(index.revoked, entry.id, entry.version) !== undefined) continue;
		if (options.kind !== undefined && entry.kind !== options.kind) continue;
		if (
			options.category !== undefined &&
			!entry.categories.some((c) => c.toLowerCase() === options.category?.toLowerCase())
		) {
			continue;
		}
		if (needle.length > 0) {
			const haystack = [entry.id, entry.title, entry.description, entry.author, ...entry.categories, ...entry.tags]
				.join(" ")
				.toLowerCase();
			if (!haystack.includes(needle)) continue;
		}
		const resolvedRelease = selectCompatibleRegistryVersion(entry, host);
		const installed = installedById.get(entry.id);
		const updateAvailable =
			installed !== undefined &&
			resolvedRelease.compatibility.compatible &&
			compareSemver(resolvedRelease.version, installed.version) > 0;
		results.push({
			entry,
			resolvedRelease,
			...(installed !== undefined ? { installed } : {}),
			updateAvailable,
		});
	}
	return results;
}

function isZipBuffer(buf: Buffer): boolean {
	return buf.length >= 4 && buf[0] === 0x50 && buf[1] === 0x4b && (buf[2] === 0x03 || buf[2] === 0x05);
}

async function extractArchiveToDir(archiveBytes: Buffer, filenameHint: string, destDir: string): Promise<void> {
	mkdirSync(destDir, { recursive: true });
	if (isZipBuffer(archiveBytes) || filenameHint.toLowerCase().endsWith(".zip")) {
		const { default: JSZip } = await import("jszip");
		const zip = await JSZip.loadAsync(archiveBytes);
		for (const [entryPath, zipEntry] of Object.entries(zip.files)) {
			const clean = normalize(entryPath).replace(/\\/gu, "/");
			if (clean.startsWith("/") || clean.startsWith("../") || clean === ".." || clean.includes("/../")) {
				throw new Error(`Archive contains unsafe path: ${entryPath}`);
			}
			const target = resolve(destDir, clean);
			const rel = relative(destDir, target);
			if (rel.startsWith("..") || isAbsolute(rel)) {
				throw new Error(`Archive entry escapes extraction root: ${entryPath}`);
			}
			if (zipEntry.dir) {
				mkdirSync(target, { recursive: true });
			} else {
				mkdirSync(dirname(target), { recursive: true });
				writeFileSync(target, await zipEntry.async("nodebuffer"));
			}
		}
		return;
	}

	const tmpArchive = join(tmpdir(), `autorag-ext-${Date.now()}-${Math.random().toString(16).slice(2)}.tgz`);
	try {
		writeFileSync(tmpArchive, archiveBytes);
		const listing = execFileSync("tar", ["-tzf", tmpArchive], { encoding: "utf8" });
		for (const rawLine of listing.split(/\r?\n/u)) {
			const entry = rawLine.trim();
			if (entry.length === 0) continue;
			const clean = normalize(entry).replace(/\\/gu, "/");
			if (clean.startsWith("/") || clean.startsWith("../") || clean === ".." || clean.includes("/../")) {
				throw new Error(`Tarball contains unsafe path: ${entry}`);
			}
		}
		execFileSync("tar", ["-xzf", tmpArchive, "-C", destDir], { stdio: "pipe" });
	} finally {
		rmSync(tmpArchive, { force: true });
	}
}

function locateExtractedManifestDir(extractRoot: string): string {
	if (existsSync(join(extractRoot, EXTENSION_MANIFEST_FILENAME))) {
		return extractRoot;
	}
	const children = readdirSync(extractRoot, { withFileTypes: true }).filter(
		(d) => d.isDirectory() && !d.name.startsWith("."),
	);
	if (children.length === 1) {
		const single = join(extractRoot, children[0]!.name);
		if (existsSync(join(single, EXTENSION_MANIFEST_FILENAME))) return single;
	}
	throw new Error(`Extracted archive does not contain ${EXTENSION_MANIFEST_FILENAME}`);
}

export interface InstallExtensionResult {
	readonly record: InstalledExtensionRecord;
	readonly manifest: ExtensionManifest;
}

export async function installExtensionFromLocal(
	localDirPath: string,
	options: RegistryClientOptions & { readonly copy?: boolean; readonly enabled?: boolean } = {},
): Promise<InstallExtensionResult> {
	const resolvedSource = resolve(localDirPath);
	if (!existsSync(resolvedSource) || !statSync(resolvedSource).isDirectory()) {
		throw new Error(`Local extension path is not a directory: ${resolvedSource}`);
	}
	const manifest = loadExtensionManifest(resolvedSource);
	const host = options.host ?? defaultExtensionHostInfo();
	const compat = checkExtensionCompatibility(manifest, host);
	if (!compat.compatible) {
		throw new Error(compat.message);
	}

	let installPath = resolvedSource;
	if (options.copy === true) {
		installPath = extensionInstallDir(manifest.id, options.env, options.home);
		mkdirSync(extensionsRoot(options.env, options.home), { recursive: true });
		rmSync(installPath, { recursive: true, force: true });
		cpSync(resolvedSource, installPath, { recursive: true });
	}

	const existing = getInstalledExtension(manifest.id, { env: options.env, home: options.home });
	const now = new Date().toISOString();
	const integrity = computeDirectoryIntegrity(installPath);
	const record: InstalledExtensionRecord = {
		id: manifest.id,
		version: manifest.version,
		kind: manifest.kind,
		enabled: options.enabled ?? existing?.enabled ?? true,
		installedAt: existing?.installedAt ?? now,
		updatedAt: now,
		installPath,
		integrity,
		source: { type: "local", localPath: resolvedSource },
		approvedPermissions: manifest.permissions,
		config: existing?.config ?? {},
		secretKeys: existing?.secretKeys ?? [],
		...(existing?.materializedAutomations !== undefined
			? { materializedAutomations: existing.materializedAutomations }
			: {}),
	};
	upsertInstalledExtension(record, { env: options.env, home: options.home });
	return { record, manifest };
}

export async function installExtensionFromArchiveBytes(
	archiveBytes: Buffer,
	meta: {
		readonly filenameHint: string;
		readonly expectedSha256?: string;
		readonly source: InstalledExtensionRecord["source"];
		readonly enabled?: boolean;
	},
	options: RegistryClientOptions = {},
): Promise<InstallExtensionResult> {
	if (meta.expectedSha256 !== undefined && !verifyBufferSha256(archiveBytes, meta.expectedSha256)) {
		throw new Error(
			`SHA-256 verification failed: expected ${normalizeSha256(meta.expectedSha256)}, got ${sha256Buffer(archiveBytes)}`,
		);
	}

	const stagingRoot = mkdtempSync(join(tmpdir(), "autorag-ext-stage-"));
	try {
		await extractArchiveToDir(archiveBytes, meta.filenameHint, stagingRoot);
		const manifestDir = locateExtractedManifestDir(stagingRoot);
		const manifest = loadExtensionManifest(manifestDir);
		const host = options.host ?? defaultExtensionHostInfo();
		const compat = checkExtensionCompatibility(manifest, host);
		if (!compat.compatible) {
			throw new Error(compat.message);
		}

		const targetDir = extensionInstallDir(manifest.id, options.env, options.home);
		mkdirSync(extensionsRoot(options.env, options.home), { recursive: true });
		rmSync(targetDir, { recursive: true, force: true });
		cpSync(manifestDir, targetDir, { recursive: true });

		const existing = getInstalledExtension(manifest.id, { env: options.env, home: options.home });
		const now = new Date().toISOString();
		const integrity = computeDirectoryIntegrity(targetDir);
		const record: InstalledExtensionRecord = {
			id: manifest.id,
			version: manifest.version,
			kind: manifest.kind,
			enabled: meta.enabled ?? existing?.enabled ?? true,
			installedAt: existing?.installedAt ?? now,
			updatedAt: now,
			installPath: targetDir,
			integrity,
			source: meta.source,
			approvedPermissions: manifest.permissions,
			config: existing?.config ?? {},
			secretKeys: existing?.secretKeys ?? [],
			...(existing?.materializedAutomations !== undefined
				? { materializedAutomations: existing.materializedAutomations }
				: {}),
		};
		upsertInstalledExtension(record, { env: options.env, home: options.home });
		return { record, manifest };
	} finally {
		rmSync(stagingRoot, { recursive: true, force: true });
	}
}

export async function installExtensionFromRegistry(
	id: string,
	options: RegistryClientOptions & { readonly enabled?: boolean } = {},
): Promise<InstallExtensionResult> {
	const index = await fetchRegistryIndex(options);
	const entry = index.extensions.find((e) => e.id === id);
	if (entry === undefined) {
		throw new Error(`Extension "${id}" not found in registry`);
	}
	const host = options.host ?? defaultExtensionHostInfo();
	const release = selectCompatibleRegistryVersion(entry, host);
	if (!release.compatibility.compatible) {
		throw new Error(release.compatibility.message);
	}
	const revoked = findExtensionRevocation(index.revoked, entry.id, release.version);
	if (revoked !== undefined) {
		throw new Error(`Extension "${entry.id}@${release.version}" has been revoked: ${revoked.reason}`);
	}
	const registryUrl = resolveRegistryUrl(options);
	const resolvedTarballUrl = resolveTarballUrl(release.tarballUrl, registryUrl);
	const archiveBytes = await readResourceBytes(
		resolvedTarballUrl,
		options.fetchImpl ?? fetch,
		ARCHIVE_FETCH_TIMEOUT_MS,
	);
	return installExtensionFromArchiveBytes(
		archiveBytes,
		{
			filenameHint: basename(resolvedTarballUrl),
			expectedSha256: release.sha256,
			source: {
				type: "registry",
				registryUrl,
				version: release.version,
				tarballUrl: resolvedTarballUrl,
				sha256: normalizeSha256(release.sha256),
				trustTier: entry.trustTier,
			},
			enabled: options.enabled,
		},
		options,
	);
}

export async function installExtensionFromUrl(
	url: string,
	options: RegistryClientOptions & { readonly expectedSha256?: string; readonly enabled?: boolean } = {},
): Promise<InstallExtensionResult> {
	const archiveBytes = await readResourceBytes(url, options.fetchImpl ?? fetch, ARCHIVE_FETCH_TIMEOUT_MS);
	const actualSha256 = sha256Buffer(archiveBytes);
	return installExtensionFromArchiveBytes(
		archiveBytes,
		{
			filenameHint: basename(url.split("?")[0] ?? "extension.tgz"),
			expectedSha256: options.expectedSha256,
			source: { type: "url", url, sha256: actualSha256 },
			enabled: options.enabled,
		},
		options,
	);
}

export function setExtensionEnabled(
	id: string,
	enabled: boolean,
	options: { readonly env?: NodeJS.ProcessEnv; readonly home?: string } = {},
): InstalledExtensionRecord {
	let updatedRecord: InstalledExtensionRecord | undefined;
	mutateInstalledLockfile((current) => {
		const rec = current.extensions[id];
		if (rec === undefined) {
			throw new Error(`Extension "${id}" is not installed`);
		}
		updatedRecord = {
			...rec,
			enabled,
			updatedAt: new Date().toISOString(),
		};
		return {
			...current,
			extensions: {
				...current.extensions,
				[id]: updatedRecord,
			},
		};
	}, options);
	if (updatedRecord === undefined) {
		throw new Error(`Extension "${id}" is not installed`);
	}
	syncMaterializedAutomationsEnabled(updatedRecord, enabled, options);
	return updatedRecord;
}

export function configureExtension(
	id: string,
	configPatch: Readonly<Record<string, unknown>>,
	options: { readonly env?: NodeJS.ProcessEnv; readonly home?: string; readonly replace?: boolean } = {},
): InstalledExtensionRecord {
	const existing = getInstalledExtension(id, options);
	if (existing === undefined) {
		throw new Error(`Extension "${id}" is not installed`);
	}
	const manifest = loadExtensionManifest(existing.installPath);
	const merged = options.replace === true ? { ...configPatch } : { ...existing.config, ...configPatch };
	const clean = stripSecretFieldsFromConfig(merged, manifest);
	const validated = validateExtensionConfig(clean, manifest);
	if (!validated.ok) {
		throw new Error(`Invalid configuration for "${id}": ${validated.errors.join("; ")}`);
	}
	let updatedRecord: InstalledExtensionRecord | undefined;
	mutateInstalledLockfile((current) => {
		const rec = current.extensions[id];
		if (rec === undefined) throw new Error(`Extension "${id}" is not installed`);
		updatedRecord = {
			...rec,
			config: validated.normalized,
			updatedAt: new Date().toISOString(),
		};
		return {
			...current,
			extensions: {
				...current.extensions,
				[id]: updatedRecord,
			},
		};
	}, options);
	return updatedRecord!;
}

export async function setExtensionSecretValue(
	id: string,
	secretKey: string,
	value: string | null,
	options: {
		readonly env?: NodeJS.ProcessEnv;
		readonly home?: string;
		readonly secrets?: ExtensionSecretManager;
	} = {},
): Promise<InstalledExtensionRecord> {
	const existing = getInstalledExtension(id, options);
	if (existing === undefined) {
		throw new Error(`Extension "${id}" is not installed`);
	}
	const manifest = loadExtensionManifest(existing.installPath);
	if (!manifest.permissions.secrets.includes(secretKey)) {
		throw new Error(`Secret key "${secretKey}" is not declared in "${id}" permissions.secrets`);
	}
	const secretManager = options.secrets ?? createExtensionSecretManager();
	if (value === null || value.length === 0) {
		await secretManager.delete(id, secretKey);
	} else {
		await secretManager.set(id, secretKey, value);
	}
	let updatedRecord: InstalledExtensionRecord | undefined;
	mutateInstalledLockfile((current) => {
		const rec = current.extensions[id];
		if (rec === undefined) throw new Error(`Extension "${id}" is not installed`);
		const nextKeys = new Set(rec.secretKeys);
		if (value === null || value.length === 0) nextKeys.delete(secretKey);
		else nextKeys.add(secretKey);
		updatedRecord = {
			...rec,
			secretKeys: [...nextKeys].sort(),
			updatedAt: new Date().toISOString(),
		};
		return {
			...current,
			extensions: {
				...current.extensions,
				[id]: updatedRecord,
			},
		};
	}, options);
	return updatedRecord!;
}

export async function healthcheckExtension(
	id: string,
	options: {
		readonly env?: NodeJS.ProcessEnv;
		readonly home?: string;
		readonly secrets?: ExtensionSecretManager;
		readonly signal?: AbortSignal;
		readonly requireOsSandbox?: boolean;
	} = {},
): Promise<ExtensionHealthcheckResult> {
	const existing = getInstalledExtension(id, options);
	if (existing === undefined) {
		return { ok: false, reason: "not-configured", message: `Extension "${id}" is not installed` };
	}
	const manifest = loadExtensionManifest(existing.installPath);
	if (manifest.datasource === undefined) {
		return { ok: true, message: `Extension "${id}" is not a datasource extension; manifest is valid.` };
	}
	const skill = new ExtensionDatasourceSkill({
		record: existing,
		manifest,
		secrets: options.secrets,
		env: options.env,
		requireOsSandbox: options.requireOsSandbox,
	});
	return skill.healthcheck(options.signal);
}

export async function updateInstalledExtension(
	id: string,
	options: RegistryClientOptions = {},
): Promise<{ readonly updated: boolean; readonly previousVersion: string; readonly version: string }> {
	const existing = getInstalledExtension(id, { env: options.env, home: options.home });
	if (existing === undefined) {
		throw new Error(`Extension "${id}" is not installed`);
	}
	if (existing.source.type === "local") {
		const refreshed = await installExtensionFromLocal(existing.source.localPath, {
			...options,
			copy: existing.installPath !== existing.source.localPath,
			enabled: existing.enabled,
		});
		return {
			updated: refreshed.record.integrity !== existing.integrity || refreshed.record.version !== existing.version,
			previousVersion: existing.version,
			version: refreshed.record.version,
		};
	}
	if (existing.source.type === "registry") {
		const index = await fetchRegistryIndex({
			...options,
			registryUrl: options.registryUrl ?? existing.source.registryUrl,
		});
		const entry = index.extensions.find((e) => e.id === id);
		if (entry === undefined) {
			throw new Error(`Extension "${id}" no longer exists in registry`);
		}
		const host = options.host ?? defaultExtensionHostInfo();
		const release = selectCompatibleRegistryVersion(entry, host);
		if (!release.compatibility.compatible) {
			throw new Error(release.compatibility.message);
		}
		if (compareSemver(release.version, existing.version) <= 0) {
			return { updated: false, previousVersion: existing.version, version: existing.version };
		}
		const installed = await installExtensionFromRegistry(id, {
			...options,
			registryUrl: options.registryUrl ?? existing.source.registryUrl,
			enabled: existing.enabled,
		});
		return {
			updated: true,
			previousVersion: existing.version,
			version: installed.record.version,
		};
	}
	const reinstalled = await installExtensionFromUrl(existing.source.url, {
		...options,
		enabled: existing.enabled,
	});
	return {
		updated: reinstalled.record.integrity !== existing.integrity || reinstalled.record.version !== existing.version,
		previousVersion: existing.version,
		version: reinstalled.record.version,
	};
}

export async function removeExtension(
	id: string,
	options: {
		readonly env?: NodeJS.ProcessEnv;
		readonly home?: string;
		readonly secrets?: ExtensionSecretManager;
	} = {},
): Promise<boolean> {
	const existing = getInstalledExtension(id, options);
	if (existing === undefined) return false;
	removeAllMaterializedAutomations(existing, options);
	const secretManager = options.secrets ?? createExtensionSecretManager();
	const keysToClear = new Set<string>([...existing.secretKeys, ...existing.approvedPermissions.secrets]);
	await secretManager.deleteAll(id, [...keysToClear]);
	if (
		existing.source.type !== "local" ||
		existing.installPath === extensionInstallDir(id, options.env, options.home)
	) {
		rmSync(existing.installPath, { recursive: true, force: true });
	}
	removeInstalledExtensionRecord(id, options);
	return true;
}
