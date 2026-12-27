import { randomBytes } from "node:crypto";
import { mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, isAbsolute, join, relative, resolve } from "node:path";

export const AUTORAG_HOME_ENV = "AUTORAG_HOME";
export const AUTORAG_HOME_POINTER_FILENAME = "home-location.json";

export function resolveUserHome(env: NodeJS.ProcessEnv = process.env): string {
	const envHome = env.HOME ?? env.USERPROFILE;
	return envHome && isAbsolute(envHome) ? envHome : homedir();
}

export function defaultAutoRAGHome(env: NodeJS.ProcessEnv = process.env): string {
	return join(resolveUserHome(env), ".autorag");
}

export function autoRAGHomePointerPath(env: NodeJS.ProcessEnv = process.env): string {
	return join(defaultAutoRAGHome(env), AUTORAG_HOME_POINTER_FILENAME);
}

function normalizePathForCompare(target: string, platform: NodeJS.Platform = process.platform): string {
	const resolved = resolve(target);
	return platform === "win32" ? resolved.toLowerCase() : resolved;
}

export function readAutoRAGHomePointer(env: NodeJS.ProcessEnv = process.env): string | null {
	const pointerPath = autoRAGHomePointerPath(env);
	let text: string;
	try {
		text = readFileSync(pointerPath, "utf8");
	} catch {
		return null;
	}
	let parsed: unknown;
	try {
		parsed = JSON.parse(text);
	} catch {
		return null;
	}
	if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) return null;
	const rawHome = (parsed as { readonly home?: unknown }).home;
	if (typeof rawHome !== "string") return null;
	const trimmed = rawHome.trim();
	if (trimmed.length === 0 || !isAbsolute(trimmed)) return null;
	return resolve(trimmed);
}

export function writeAutoRAGHomePointer(targetHome: string | null, env: NodeJS.ProcessEnv = process.env): void {
	const pointerPath = autoRAGHomePointerPath(env);
	const defaultHome = defaultAutoRAGHome(env);
	const trimmed = targetHome?.trim() ?? "";
	if (trimmed.length === 0) {
		rmSync(pointerPath, { force: true });
		return;
	}
	if (!isAbsolute(trimmed)) {
		throw new Error(`AutoRAG home path must be absolute: ${trimmed}`);
	}
	const resolvedTarget = resolve(trimmed);
	if (normalizePathForCompare(resolvedTarget) === normalizePathForCompare(defaultHome)) {
		rmSync(pointerPath, { force: true });
		return;
	}
	mkdirSync(dirname(pointerPath), { recursive: true });
	const tmpPath = `${pointerPath}.${process.pid}.${randomBytes(4).toString("hex")}.tmp`;
	try {
		writeFileSync(tmpPath, `${JSON.stringify({ home: resolvedTarget }, null, 2)}\n`, { mode: 0o600 });
		renameSync(tmpPath, pointerPath);
	} catch (error) {
		rmSync(tmpPath, { force: true });
		throw error;
	}
}

export function resolveAutoRAGHome(env: NodeJS.ProcessEnv = process.env): string {
	const configured = env[AUTORAG_HOME_ENV]?.trim();
	if (configured) return resolve(configured);
	const pointed = readAutoRAGHomePointer(env);
	if (pointed) return pointed;
	return defaultAutoRAGHome(env);
}

function relocatePathWithinRoot(
	candidate: string,
	fromRoot: string,
	toRoot: string,
	platform: NodeJS.Platform = process.platform,
): string {
	const trimmed = candidate.trim();
	if (trimmed.length === 0 || !isAbsolute(trimmed)) return candidate;
	const resolvedCandidate = resolve(trimmed);
	const resolvedFrom = resolve(fromRoot);
	const resolvedTo = resolve(toRoot);
	if (normalizePathForCompare(resolvedCandidate, platform) === normalizePathForCompare(resolvedFrom, platform)) {
		return resolvedTo;
	}
	const rel = relative(resolvedFrom, resolvedCandidate);
	if (rel.length === 0) return resolvedTo;
	if (rel.startsWith("..") || isAbsolute(rel)) return candidate;
	return join(resolvedTo, rel);
}

export function rewriteRelocatedConfigPaths(
	rawConfig: Readonly<Record<string, unknown>>,
	fromHome: string,
	toHome: string,
	platform: NodeJS.Platform = process.platform,
): Record<string, unknown> {
	const next: Record<string, unknown> = { ...rawConfig };
	if (typeof rawConfig.workspacePath === "string") {
		next.workspacePath = relocatePathWithinRoot(rawConfig.workspacePath, fromHome, toHome, platform);
	}
	if (typeof rawConfig.memoryPath === "string") {
		next.memoryPath = relocatePathWithinRoot(rawConfig.memoryPath, fromHome, toHome, platform);
	}
	if (rawConfig.minSync !== null && typeof rawConfig.minSync === "object" && !Array.isArray(rawConfig.minSync)) {
		const minSyncRecord = rawConfig.minSync as Record<string, unknown>;
		if (typeof minSyncRecord.workspacePath === "string") {
			next.minSync = {
				...minSyncRecord,
				workspacePath: relocatePathWithinRoot(minSyncRecord.workspacePath, fromHome, toHome, platform),
			};
		}
	}
	return next;
}
