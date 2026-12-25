import type { Dirent } from "node:fs";
import { readdir, stat } from "node:fs/promises";
import { basename, extname, join, sep } from "node:path";
import { createPathExclusionMatcher } from "../filesystem/path-exclusions.ts";
import { isSystemDirectoryToSkip } from "../filesystem/system-dirs.ts";
import type { LightFindEntry, LightFindSearchRequest, LightFindSort } from "./client.ts";
import { parsePortableFileQuery } from "./os-search.ts";

export interface LightFindWalkOptions {
	readonly excludeFolders?: readonly string[];
	readonly maxVisited?: number;
	readonly deadlineMs?: number;
	readonly maxMatches?: number;
}

export interface LightFindWalkResult {
	readonly entries: LightFindEntry[];
	readonly visited: number;
	readonly truncated: boolean;
}

const DEFAULT_MAX_VISITED = 500_000;
const DEFAULT_DEADLINE_MS = 20_000;
const DEFAULT_MAX_MATCHES = 10_000;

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

function wildcardToRegExp(term: string, matchCase: boolean): RegExp {
	const escaped = term
		.replace(/[.+^${}()|[\]\\]/gu, "\\$&")
		.replaceAll("*", ".*")
		.replaceAll("?", ".");
	return new RegExp(escaped, matchCase ? "" : "i");
}

export async function walkFileSearch(
	folders: readonly string[],
	request: LightFindSearchRequest,
	options: LightFindWalkOptions = {},
): Promise<LightFindWalkResult> {
	const isExcluded = createPathExclusionMatcher(options.excludeFolders ?? []);
	const maxVisited = options.maxVisited ?? DEFAULT_MAX_VISITED;
	const maxMatches = options.maxMatches ?? DEFAULT_MAX_MATCHES;
	const deadline = Date.now() + (options.deadlineMs ?? DEFAULT_DEADLINE_MS);
	const query = request.query.normalize("NFC");
	const portable = request.regex
		? { terms: [], extensions: parsePortableFileQuery("", request.extensions).extensions }
		: parsePortableFileQuery(query, request.extensions);
	const matches: (path: string) => boolean = request.regex
		? (() => {
				const pattern = new RegExp(query, request.matchCase ? "" : "i");
				return (path) => pattern.test((request.matchPath ? path : basename(path)).normalize("NFC"));
			})()
		: (() => {
				const matchers = portable.terms.map((term): ((haystack: string) => boolean) => {
					if (term.includes("*") || term.includes("?")) {
						const re = wildcardToRegExp(term, request.matchCase === true);
						return (haystack) => re.test(haystack);
					}
					const needle = request.matchCase ? term : term.toLowerCase();
					return (haystack) => (request.matchCase ? haystack : haystack.toLowerCase()).includes(needle);
				});
				return (path) => {
					const haystack = (request.matchPath ? path : basename(path)).normalize("NFC");
					return matchers.every((check) => check(haystack));
				};
			})();
	const matchesExtension = (path: string, isDir: boolean): boolean => {
		if (portable.extensions.length === 0) return true;
		if (isDir) return false;
		const ext = extname(path).replace(/^\.+/u, "").toLowerCase();
		return portable.extensions.includes(ext);
	};
	const scope = request.path?.normalize("NFC");
	const pathPrefix = scope === undefined ? undefined : scope.endsWith(sep) ? scope : `${scope}${sep}`;
	const underPath = (path: string) => {
		if (pathPrefix === undefined) return true;
		const normalized = path.normalize("NFC");
		return normalized === scope || normalized.startsWith(pathPrefix);
	};

	const collected: LightFindEntry[] = [];
	let visited = 0;
	let truncated = false;
	const pending: string[] = [...folders];
	outer: while (pending.length > 0) {
		const dir = pending.pop()!;
		if (isExcluded(dir)) continue;
		if (Date.now() >= deadline) {
			truncated = true;
			break;
		}
		let dirents: Dirent[];
		try {
			dirents = await readdir(dir, { withFileTypes: true });
		} catch {
			continue;
		}
		for (const dirent of dirents) {
			if (visited >= maxVisited) {
				truncated = true;
				break outer;
			}
			visited += 1;
			const path = join(dir, dirent.name);
			if (isExcluded(path)) continue;
			if (dirent.isDirectory()) {
				if (dirent.name === ".autorag" || isSystemDirectoryToSkip(dirent.name, path)) continue;
				pending.push(path);
			}
			if (!underPath(path)) continue;
			if (request.kind === "folders" && !dirent.isDirectory()) continue;
			if (request.kind === "files" && dirent.isDirectory()) continue;
			if (!matches(path)) continue;
			if (!matchesExtension(path, dirent.isDirectory())) continue;
			try {
				const info = await stat(path);
				if (request.kind === "folders" && !info.isDirectory()) continue;
				if (request.kind === "files" && info.isDirectory()) continue;
				if (!matchesExtension(path, info.isDirectory())) continue;
				collected.push({
					path,
					name: basename(path),
					type: info.isDirectory() ? "folder" : "file",
					size: info.isDirectory() ? undefined : info.size,
					dateModified: info.mtime.toISOString(),
				});
			} catch {}
			if (collected.length >= maxMatches) {
				truncated = true;
				break outer;
			}
		}
	}
	for (const folder of folders) {
		if (isExcluded(folder)) continue;
		if (!underPath(folder) || !matches(folder)) continue;
		if (request.kind === "files" || portable.extensions.length > 0) continue;
		try {
			const info = await stat(folder);
			if (!info.isDirectory()) continue;
			collected.push({
				path: folder,
				name: basename(folder),
				type: "folder",
				size: undefined,
				dateModified: info.mtime.toISOString(),
			});
		} catch {}
	}
	if (request.sort !== undefined) collected.sort(SORT_ORDERS[request.sort]);
	const offset = request.offset ?? 0;
	const maxResults = request.maxResults ?? 100;
	const entries = collected.slice(offset, offset + maxResults);
	return { entries, visited, truncated };
}
