import { join, resolve } from "node:path";
import { resolveAutoRAGHome } from "../config/home.ts";

export const EXTENSIONS_DIR_NAME = "extensions";
export const INSTALLED_LOCK_FILENAME = "installed.json";
export const INSTALLED_LOCK_GUARD_NAME = ".installed.lock";
export const REGISTRY_CACHE_FILENAME = "registry-cache.json";
export const EXTENSION_MANIFEST_FILENAME = "extension.json";
export const EXTENSION_DATA_DIR_NAME = ".data";

export function extensionsRoot(env: NodeJS.ProcessEnv = process.env, homeOverride?: string): string {
	const home = homeOverride !== undefined ? resolve(homeOverride) : resolveAutoRAGHome(env);
	return join(home, EXTENSIONS_DIR_NAME);
}

export function installedLockPath(env: NodeJS.ProcessEnv = process.env, homeOverride?: string): string {
	return join(extensionsRoot(env, homeOverride), INSTALLED_LOCK_FILENAME);
}

export function installedLockGuardPath(env: NodeJS.ProcessEnv = process.env, homeOverride?: string): string {
	return join(extensionsRoot(env, homeOverride), INSTALLED_LOCK_GUARD_NAME);
}

export function registryCachePath(env: NodeJS.ProcessEnv = process.env, homeOverride?: string): string {
	return join(extensionsRoot(env, homeOverride), REGISTRY_CACHE_FILENAME);
}

export function extensionInstallDir(id: string, env: NodeJS.ProcessEnv = process.env, homeOverride?: string): string {
	return join(extensionsRoot(env, homeOverride), id);
}

export function extensionManifestPath(installDir: string): string {
	return join(installDir, EXTENSION_MANIFEST_FILENAME);
}

export function extensionDataDir(id: string, env: NodeJS.ProcessEnv = process.env, homeOverride?: string): string {
	return join(extensionsRoot(env, homeOverride), EXTENSION_DATA_DIR_NAME, id);
}
