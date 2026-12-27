import { type Dirent, realpathSync } from "node:fs";
import { lstat, readdir } from "node:fs/promises";
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { isSystemDirectoryToSkip } from "./system-dirs.ts";

export interface FileNameSearchMatch {
	readonly path: string;
	readonly type: "file" | "folder";
}

export interface FileNameSearchDiagnostic {
	readonly code: string;
	readonly severity: "warning";
	readonly source: string;
	readonly message: string;
}

export interface FileNameSearchRequest {
	readonly query: string;
	readonly root?: string;
	readonly matchPath?: boolean;
	readonly matchCase?: boolean;
	readonly kind?: "files" | "folders";
	readonly maxResults?: number;
	readonly offset?: number;
	readonly signal?: AbortSignal;
}

export interface FileNameSearchResult {
	readonly ok: true;
	readonly backend: "filesystem" | "lightfind";
	readonly results: readonly FileNameSearchMatch[];
	readonly truncated: boolean;
	readonly diagnostics: readonly FileNameSearchDiagnostic[];
}

const SKIP_DIR_NAMES: Record<string, true> = {
	".git": true,
	".autorag": true,
	".jikji": true,
	node_modules: true,
};

const DEFAULT_MAX_RESULTS = 100;
const MAX_MAX_RESULTS = 1000;

function clampInt(value: unknown, min: number, max: number, fallback: number): number {
	if (typeof value !== "number" || !Number.isFinite(value)) return fallback;
	const truncated = Math.trunc(value);
	if (truncated < min) return min;
	if (truncated > max) return max;
	return truncated;
}

function fsErrorCode(error: unknown): string | undefined {
	if (typeof error !== "object" || error === null) return undefined;
	if (!("code" in error)) return undefined;
	const { code } = error;
	return typeof code === "string" ? code : undefined;
}

function isContained(childReal: string, parentReal: string): boolean {
	const prefix = parentReal.endsWith(sep) ? parentReal : `${parentReal}${sep}`;
	return childReal === parentReal || childReal.startsWith(prefix);
}

function pinExcludedPath(path: string): string {
	const resolvedPath = resolve(path);
	try {
		return join(realpathSync(dirname(resolvedPath)), basename(resolvedPath));
	} catch {
		return resolvedPath;
	}
}

function isExcluded(absPath: string, excluded: readonly string[]): boolean {
	for (const excludedPath of excluded) {
		const prefix = excludedPath.endsWith(sep) ? excludedPath : `${excludedPath}${sep}`;
		if (absPath === excludedPath || absPath.startsWith(prefix)) return true;
	}
	return false;
}

interface WalkContext {
	readonly rootReal: string;
	readonly query: string;
	readonly matchPath: boolean;
	readonly matchCase: boolean;
	readonly kind: "files" | "folders" | undefined;
	readonly limit: number;
	readonly excluded: readonly string[];
	readonly signal: AbortSignal | undefined;
	readonly matches: FileNameSearchMatch[];
	readonly diagnostics: FileNameSearchDiagnostic[];
	stopped: boolean;
}

function matchesEntry(context: WalkContext, absPath: string, name: string): boolean {
	const haystackRaw = context.matchPath ? relative(context.rootReal, absPath).split(sep).join("/") : name;
	const haystack = context.matchCase ? haystackRaw : haystackRaw.toLowerCase();
	const needle = context.matchCase ? context.query : context.query.toLowerCase();
	return haystack.includes(needle);
}

function isCancelled(context: WalkContext): boolean {
	return context.stopped || context.signal?.aborted === true;
}

async function walkDirectory(context: WalkContext, directory: string): Promise<void> {
	if (isCancelled(context)) {
		context.stopped = true;
		return;
	}
	let entries: Dirent[];
	try {
		entries = await readdir(directory, { withFileTypes: true });
	} catch (error) {
		if (context.signal?.aborted === true) {
			context.stopped = true;
			return;
		}
		const code = fsErrorCode(error);
		if (code === "ENOENT") return;
		context.diagnostics.push({
			code: code === "EACCES" || code === "EPERM" ? "permission-denied" : "read-error",
			severity: "warning",
			source: directory,
			message: `Could not read directory: ${error instanceof Error ? error.message : String(error)}`,
		});
		return;
	}
	entries.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
	for (const entry of entries) {
		if (isCancelled(context)) {
			context.stopped = true;
			return;
		}
		if (entry.isSymbolicLink()) continue;
		const absPath = join(directory, entry.name);
		if (entry.isDirectory()) {
			if (SKIP_DIR_NAMES[entry.name] === true) continue;
			if (isSystemDirectoryToSkip(entry.name, absPath)) continue;
			if (isExcluded(absPath, context.excluded)) continue;
			if (context.kind !== "files" && matchesEntry(context, absPath, entry.name)) {
				context.matches.push({ path: absPath, type: "folder" });
				if (context.matches.length >= context.limit) {
					context.stopped = true;
					return;
				}
			}
			await walkDirectory(context, absPath);
			if (context.stopped) return;
			continue;
		}
		if (!entry.isFile()) continue;
		if (isExcluded(absPath, context.excluded)) continue;
		if (context.kind !== "folders" && matchesEntry(context, absPath, entry.name)) {
			context.matches.push({ path: absPath, type: "file" });
			if (context.matches.length >= context.limit) {
				context.stopped = true;
				return;
			}
		}
	}
}

async function pinConfiguredRoots(
	roots: readonly string[],
	diagnostics: FileNameSearchDiagnostic[],
): Promise<string[]> {
	const pinned: string[] = [];
	const seen = new Set<string>();
	for (const root of roots) {
		if (typeof root !== "string" || root.length === 0) continue;
		const resolvedRoot = resolve(root);
		let real: string;
		try {
			real = realpathSync(resolvedRoot);
		} catch (error) {
			diagnostics.push({
				code: "root-unavailable",
				severity: "warning",
				source: resolvedRoot,
				message: `Configured search root could not be resolved: ${error instanceof Error ? error.message : String(error)}`,
			});
			continue;
		}
		if (seen.has(real)) continue;
		seen.add(real);
		pinned.push(real);
	}
	const outermost = pinned
		.slice()
		.sort((a, b) => a.length - b.length)
		.filter((candidate, index, all) => !all.slice(0, index).some((other) => isContained(candidate, other)));
	return outermost;
}

async function resolveRequestRoots(requestRoot: string, pinnedRoots: readonly string[]): Promise<string[] | undefined> {
	const candidates = isAbsolute(requestRoot) ? [requestRoot] : pinnedRoots.map((root) => resolve(root, requestRoot));
	const allowed: string[] = [];
	for (const candidate of candidates) {
		let real: string;
		try {
			real = realpathSync(candidate);
		} catch {
			continue;
		}
		if (!pinnedRoots.some((root) => isContained(real, root))) continue;
		if (!allowed.includes(real)) allowed.push(real);
	}
	return allowed.length === 0 ? undefined : allowed;
}

export async function resolveConfiguredFileSearchRoot(
	roots: readonly string[],
	requestRoot: string,
): Promise<string | undefined> {
	const diagnostics: FileNameSearchDiagnostic[] = [];
	const pinnedRoots = await pinConfiguredRoots(roots ?? [], diagnostics);
	const resolvedRoots = await resolveRequestRoots(requestRoot, pinnedRoots);
	return resolvedRoots?.length === 1 ? resolvedRoots[0] : undefined;
}

export async function filterFileNameSearchMatches(
	roots: readonly string[],
	candidates: readonly FileNameSearchMatch[],
	excludePaths: readonly string[] = [],
): Promise<FileNameSearchMatch[]> {
	const diagnostics: FileNameSearchDiagnostic[] = [];
	const pinnedRoots = await pinConfiguredRoots(roots ?? [], diagnostics);
	const excluded = (excludePaths ?? []).map(pinExcludedPath);
	const matches: FileNameSearchMatch[] = [];
	for (const candidate of candidates) {
		let stat: Awaited<ReturnType<typeof lstat>>;
		let real: string;
		try {
			stat = await lstat(candidate.path);
			if (stat.isSymbolicLink()) continue;
			real = realpathSync(candidate.path);
		} catch {
			continue;
		}
		if (!pinnedRoots.some((root) => isContained(real, root))) continue;
		if (isExcluded(real, excluded)) continue;
		const segments = real.split(sep);
		if (segments.some((segment) => SKIP_DIR_NAMES[segment] === true)) continue;
		matches.push({ path: real, type: stat.isDirectory() ? "folder" : "file" });
	}
	return matches;
}

export async function searchFileNames(
	roots: readonly string[],
	request: FileNameSearchRequest,
	excludePaths: readonly string[] = [],
): Promise<FileNameSearchResult> {
	const diagnostics: FileNameSearchDiagnostic[] = [];
	const signal = request.signal;

	const pinnedRoots = await pinConfiguredRoots(roots ?? [], diagnostics);
	const excluded = (excludePaths ?? []).map(pinExcludedPath);
	const maxResults = clampInt(request.maxResults, 1, MAX_MAX_RESULTS, DEFAULT_MAX_RESULTS);
	const offset = clampInt(request.offset, 0, Number.MAX_SAFE_INTEGER, 0);

	if (signal?.aborted === true) {
		diagnostics.push({
			code: "search-cancelled",
			severity: "warning",
			source: request.root ?? "",
			message: "The file-name search was cancelled before it completed.",
		});
		return { ok: true, backend: "filesystem", results: [], truncated: false, diagnostics };
	}

	let searchRoots = pinnedRoots;
	if (typeof request.root === "string" && request.root.length > 0) {
		const resolvedRoots = await resolveRequestRoots(request.root, pinnedRoots);
		if (resolvedRoots === undefined) {
			diagnostics.push({
				code: "root-out-of-scope",
				severity: "warning",
				source: request.root,
				message: "The requested search root is not inside any configured search root.",
			});
			return { ok: true, backend: "filesystem", results: [], truncated: false, diagnostics };
		}
		searchRoots = resolvedRoots;
	}
	searchRoots = searchRoots.filter((root) => !isExcluded(root, excluded));

	const matches: FileNameSearchMatch[] = [];
	const limit = offset + maxResults + 1;
	for (const rootReal of searchRoots) {
		if (signal?.aborted) break;
		const context: WalkContext = {
			rootReal,
			query: request.query ?? "",
			matchPath: request.matchPath === true,
			matchCase: request.matchCase === true,
			kind: request.kind,
			limit,
			excluded,
			signal,
			matches,
			diagnostics,
			stopped: false,
		};
		await walkDirectory(context, rootReal);
		if (context.stopped) break;
	}

	if (signal?.aborted) {
		diagnostics.push({
			code: "search-cancelled",
			severity: "warning",
			source: request.root ?? "",
			message: "The file-name search was cancelled before it completed.",
		});
	}

	const truncated = matches.length > offset + maxResults;
	const results = matches.slice(offset, offset + maxResults);
	return { ok: true, backend: "filesystem", results, truncated, diagnostics };
}
