import { stat } from "node:fs/promises";
import { basename, extname, sep } from "node:path";
import { createPathExclusionMatcher } from "../filesystem/path-exclusions.ts";
import type { LightFindEntry, LightFindRunner, LightFindSearchRequest, LightFindSort } from "./client.ts";

export type OsNativeSearchBackend = "spotlight" | "windows-search";

export interface OsNativeSearchOptions {
	readonly platform?: NodeJS.Platform;
	readonly excludeFolders?: readonly string[];
	readonly run?: LightFindRunner;
	readonly timeoutMs?: number;
	readonly maxCandidates?: number;
}

export interface OsNativeSearchResult {
	readonly backend: OsNativeSearchBackend;
	readonly entries: LightFindEntry[];
	readonly truncated: boolean;
}

export interface PortableFileQuery {
	readonly terms: readonly string[];
	readonly extensions: readonly string[];
}

const DEFAULT_OS_SEARCH_TIMEOUT_MS = 5_000;
const DEFAULT_MAX_CANDIDATES = 2_000;
const DEFAULT_MAX_RESULTS = 100;
const UNSUPPORTED_LIGHTFIND_SYNTAX = /(?:^|\s)(?:OR|!|\w+:)/u;

const SORT_ORDERS: Record<LightFindSort, (a: LightFindEntry, b: LightFindEntry) => number> = {
	"name-ascending": (a, b) => compare(a.name, b.name),
	"name-descending": (a, b) => compare(b.name, a.name),
	"path-ascending": (a, b) => compare(a.path, b.path),
	"path-descending": (a, b) => compare(b.path, a.path),
	"size-ascending": (a, b) => (a.size ?? -1) - (b.size ?? -1),
	"size-descending": (a, b) => (b.size ?? -1) - (a.size ?? -1),
	"date-modified-ascending": (a, b) => compare(a.dateModified ?? "", b.dateModified ?? ""),
	"date-modified-descending": (a, b) => compare(b.dateModified ?? "", a.dateModified ?? ""),
};

function compare(a: string, b: string): number {
	return a < b ? -1 : a > b ? 1 : 0;
}

export function normalizeExtensions(extensions: readonly string[] | undefined): string[] {
	if (extensions === undefined) return [];
	const seen = new Set<string>();
	const out: string[] = [];
	for (const raw of extensions) {
		for (const part of raw.split(/[;,\s]+/u)) {
			const cleaned = part.trim().replace(/^\.+/u, "").toLowerCase();
			if (cleaned.length === 0 || seen.has(cleaned)) continue;
			seen.add(cleaned);
			out.push(cleaned);
		}
	}
	return out;
}

export function parsePortableFileQuery(rawQuery: string, explicitExtensions?: readonly string[]): PortableFileQuery {
	const extensions: string[] = [];
	const seenExt = new Set<string>();
	const addExt = (values: readonly string[] | undefined): void => {
		for (const ext of normalizeExtensions(values)) {
			if (!seenExt.has(ext)) {
				seenExt.add(ext);
				extensions.push(ext);
			}
		}
	};
	const terms: string[] = [];
	const tokenPattern = /"([^"]+)"|(\S+)/gu;
	for (const match of rawQuery.normalize("NFC").matchAll(tokenPattern)) {
		const quoted = match[1];
		const bare = match[2];
		if (quoted !== undefined) {
			const trimmed = quoted.trim();
			if (trimmed.length > 0) terms.push(trimmed);
			continue;
		}
		if (bare === undefined) continue;
		const extMatch = /^ext:(.+)$/iu.exec(bare);
		if (extMatch?.[1] !== undefined) {
			addExt([extMatch[1]]);
			continue;
		}
		if (bare.length > 0) terms.push(bare);
	}
	addExt(explicitExtensions);
	return { terms, extensions };
}

function hasUnsupportedSyntax(terms: readonly string[]): boolean {
	for (const term of terms) {
		if (term === "OR" || term.startsWith("!")) return true;
		if (UNSUPPORTED_LIGHTFIND_SYNTAX.test(term)) return true;
	}
	return false;
}

function escapeSpotlightLiteral(value: string): string {
	return value.replaceAll("\\", "\\\\").replaceAll("'", "\\'");
}

function spotlightWildcardPattern(term: string): string {
	const escaped = escapeSpotlightLiteral(term);
	return term.includes("*") || term.includes("?") ? escaped : `*${escaped}*`;
}

export function buildSpotlightPredicate(request: LightFindSearchRequest): string | undefined {
	if (request.regex || request.matchPath) return undefined;
	const { terms, extensions } = parsePortableFileQuery(request.query, request.extensions);
	if (terms.length === 0 && extensions.length === 0) return undefined;
	if (hasUnsupportedSyntax(terms)) return undefined;

	const modifier = request.matchCase ? "d" : "cd";
	const clauses: string[] = [];
	for (const term of terms) {
		clauses.push(`kMDItemFSName == '${spotlightWildcardPattern(term)}'${modifier}`);
	}
	if (extensions.length === 1) {
		clauses.push(`kMDItemFSName == '*.${escapeSpotlightLiteral(extensions[0]!)}'cd`);
	} else if (extensions.length > 1) {
		const extOr = extensions.map((ext) => `kMDItemFSName == '*.${escapeSpotlightLiteral(ext)}'cd`).join(" || ");
		clauses.push(`(${extOr})`);
	}
	if (request.kind === "folders") {
		clauses.push("kMDItemContentTypeTree == 'public.folder'");
	} else if (request.kind === "files") {
		clauses.push("kMDItemContentTypeTree != 'public.folder'");
	}
	return clauses.join(" && ");
}

function escapeSqlSingleQuotes(value: string): string {
	return value.replaceAll("'", "''");
}

function toWindowsScopeUri(folder: string): string {
	const normalized = folder.replaceAll("\\", "/").replace(/\/+$/u, "");
	return `file:${escapeSqlSingleQuotes(normalized)}`;
}

export function buildWindowsSearchSql(folders: readonly string[], request: LightFindSearchRequest): string | undefined {
	if (request.regex || request.matchPath || request.matchCase) return undefined;
	if (folders.length === 0) return undefined;
	const { terms, extensions } = parsePortableFileQuery(request.query, request.extensions);
	if (terms.length === 0 && extensions.length === 0) return undefined;
	if (hasUnsupportedSyntax(terms)) return undefined;

	const scopes = folders.map((folder) => `SCOPE('${toWindowsScopeUri(folder)}')`).join(" OR ");
	const clauses: string[] = [folders.length > 1 ? `(${scopes})` : scopes];
	for (const term of terms) {
		const pattern = escapeSqlSingleQuotes(term).replaceAll("*", "%").replaceAll("?", "_");
		const wrapped = pattern.includes("%") || pattern.includes("_") ? pattern : `%${pattern}%`;
		clauses.push(`System.FileName LIKE '${wrapped}'`);
	}
	if (extensions.length === 1) {
		clauses.push(`System.FileExtension = '.${escapeSqlSingleQuotes(extensions[0]!)}'`);
	} else if (extensions.length > 1) {
		const extOr = extensions.map((ext) => `System.FileExtension = '.${escapeSqlSingleQuotes(ext)}'`).join(" OR ");
		clauses.push(`(${extOr})`);
	}
	if (request.kind === "folders") {
		clauses.push("System.ItemType = 'Directory'");
	} else if (request.kind === "files") {
		clauses.push("System.ItemType != 'Directory'");
	}
	const limit = Math.min(
		Math.max((request.offset ?? 0) + (request.maxResults ?? DEFAULT_MAX_RESULTS), 200),
		DEFAULT_MAX_CANDIDATES,
	);
	return `SELECT TOP ${limit} System.ItemPathDisplay FROM SystemIndex WHERE ${clauses.join(" AND ")}`;
}

function buildWindowsPowerShellScript(sql: string): string {
	const escaped = sql.replaceAll("'", "''");
	return [
		"$conn = New-Object -ComObject ADODB.Connection",
		"$rs = New-Object -ComObject ADODB.Recordset",
		"$conn.Open('Provider=Search.CollatorDSO;Extended Properties=\"Application=Windows\";')",
		`$rs.Open('${escaped}', $conn)`,
		"while (-not $rs.EOF) { $p = $rs.Fields.Item('System.ItemPathDisplay').Value; if ($p) { Write-Output $p }; $rs.MoveNext() }",
		"$rs.Close(); $conn.Close()",
	].join("; ");
}

function matchesExtensions(path: string, extensions: readonly string[]): boolean {
	if (extensions.length === 0) return true;
	const ext = extname(path).replace(/^\.+/u, "").toLowerCase();
	return extensions.includes(ext);
}

function withinScope(path: string, scope: string | undefined): boolean {
	if (scope === undefined) return true;
	const normalizedScope = scope.normalize("NFC");
	const prefix = normalizedScope.endsWith(sep) ? normalizedScope : `${normalizedScope}${sep}`;
	const normalizedPath = path.normalize("NFC");
	return normalizedPath === normalizedScope || normalizedPath.startsWith(prefix);
}

function scopeRoots(folders: readonly string[], requestedPath: string | undefined): string[] {
	if (requestedPath === undefined) return [...folders];
	const normalizedReq = requestedPath.normalize("NFC");
	const inside = folders.some((folder) => {
		const normalizedFolder = folder.normalize("NFC");
		const prefix = normalizedFolder.endsWith(sep) ? normalizedFolder : `${normalizedFolder}${sep}`;
		return normalizedReq === normalizedFolder || normalizedReq.startsWith(prefix);
	});
	return inside ? [requestedPath] : [...folders];
}

async function hydrateCandidates(
	rawPaths: readonly string[],
	request: LightFindSearchRequest,
	excludeFolders: readonly string[],
	maxCandidates: number,
): Promise<{ readonly entries: LightFindEntry[]; readonly truncated: boolean }> {
	const isExcluded = createPathExclusionMatcher(excludeFolders);
	const { extensions } = parsePortableFileQuery(request.query, request.extensions);
	const seen = new Set<string>();
	const collected: LightFindEntry[] = [];
	let truncated = false;

	const offset = request.offset ?? 0;
	const maxResults = request.maxResults ?? DEFAULT_MAX_RESULTS;
	const earlyStopLimit = request.sort === undefined ? offset + maxResults : maxCandidates;

	for (const raw of rawPaths) {
		const trimmed = raw.trim();
		if (trimmed.length === 0 || seen.has(trimmed)) continue;
		seen.add(trimmed);
		if (trimmed.includes(`${sep}.autorag${sep}`) || trimmed.endsWith(`${sep}.autorag`)) continue;
		if (isExcluded(trimmed)) continue;
		if (!withinScope(trimmed, request.path)) continue;
		try {
			const info = await stat(trimmed);
			const isDir = info.isDirectory();
			if (request.kind === "folders" && !isDir) continue;
			if (request.kind === "files" && isDir) continue;
			if (!isDir && !matchesExtensions(trimmed, extensions)) continue;
			collected.push({
				path: trimmed,
				name: basename(trimmed),
				type: isDir ? "folder" : "file",
				size: isDir ? undefined : info.size,
				dateModified: info.mtime.toISOString(),
			});
			if (collected.length >= earlyStopLimit) {
				if (collected.length >= maxCandidates) truncated = true;
				break;
			}
		} catch {}
	}

	if (request.sort !== undefined) collected.sort(SORT_ORDERS[request.sort]);
	return { entries: collected.slice(offset, offset + maxResults), truncated };
}

export async function osNativeFileSearch(
	folders: readonly string[],
	request: LightFindSearchRequest,
	options: OsNativeSearchOptions = {},
): Promise<OsNativeSearchResult | undefined> {
	const platform = options.platform ?? process.platform;
	const run = options.run;
	if (run === undefined || folders.length === 0) return undefined;
	const timeoutMs = options.timeoutMs ?? DEFAULT_OS_SEARCH_TIMEOUT_MS;
	const maxCandidates = options.maxCandidates ?? DEFAULT_MAX_CANDIDATES;
	const targets = scopeRoots(folders, request.path);

	if (platform === "darwin") {
		const predicate = buildSpotlightPredicate(request);
		if (predicate === undefined) return undefined;
		const rawPaths: string[] = [];
		for (const folder of targets) {
			const result = await run("mdfind", ["-onlyin", folder, predicate], timeoutMs);
			if (result.code !== 0) return undefined;
			for (const line of result.stdout.split(/\r?\n/u)) {
				if (line.trim().length > 0) rawPaths.push(line);
			}
		}
		if (rawPaths.length === 0) return undefined;
		const hydrated = await hydrateCandidates(rawPaths, request, options.excludeFolders ?? [], maxCandidates);
		if (hydrated.entries.length === 0) return undefined;
		return { backend: "spotlight", entries: hydrated.entries, truncated: hydrated.truncated };
	}

	if (platform === "win32") {
		const sql = buildWindowsSearchSql(targets, request);
		if (sql === undefined) return undefined;
		const script = buildWindowsPowerShellScript(sql);
		const result = await run(
			"powershell",
			["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
			timeoutMs,
		);
		if (result.code !== 0) return undefined;
		const rawPaths = result.stdout.split(/\r?\n/u).filter((line) => line.trim().length > 0);
		if (rawPaths.length === 0) return undefined;
		const hydrated = await hydrateCandidates(rawPaths, request, options.excludeFolders ?? [], maxCandidates);
		if (hydrated.entries.length === 0) return undefined;
		return { backend: "windows-search", entries: hydrated.entries, truncated: hydrated.truncated };
	}

	return undefined;
}
