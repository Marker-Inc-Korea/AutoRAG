import { realpathSync } from "node:fs";
import { basename, isAbsolute, relative, resolve, sep } from "node:path";

export interface SourceRoot {
	readonly rootPath: string;
	readonly prefix: string;
}

function stripTrailingSeparators(value: string): string {
	let end = value.length;
	while (end > 0) {
		const character = value[end - 1];
		if (character !== "/" && character !== "\\") break;
		end -= 1;
	}
	return end === value.length ? value : value.slice(0, end);
}

export function planSourceRoots(searchPaths: readonly string[]): readonly SourceRoot[] {
	const sorted = searchPaths.map((path) => resolve(path)).sort((a, b) => a.localeCompare(b));
	const used = new Set<string>();
	return sorted.map((rootPath) => {
		const base = basename(stripTrailingSeparators(rootPath)) || "root";
		let prefix = `/${base}`;
		let suffix = 2;
		while (used.has(prefix)) {
			prefix = `/${base}-${suffix}`;
			suffix += 1;
		}
		used.add(prefix);
		return { rootPath, prefix };
	});
}

export function sourceIdentifier(sourceRoot: SourceRoot, sourcePath: string): string {
	const rel = relative(sourceRoot.rootPath, resolve(sourcePath));
	const suffix = rel === "" ? "" : `/${rel.split(sep).join("/")}`;
	return `${sourceRoot.prefix}${suffix}`;
}

export interface ResolvedVirtualSource {
	readonly root: SourceRoot;
	readonly realPath: string;
	readonly sourceId: string;
}

const URL_SCHEME_RE = /^[a-z][a-z0-9+.-]*:/i;
const WINDOWS_DRIVE_PATH = /^[a-z]:[\\/]/iu;

export function isFilesystemAbsolutePath(source: string): boolean {
	return source.startsWith("/") || source.startsWith("\\\\") || WINDOWS_DRIVE_PATH.test(source);
}

export function normalizeVirtualPath(virtual: string | undefined | null): string | undefined {
	if (typeof virtual !== "string") return undefined;
	let v = virtual.trim();
	if (v.length === 0) return undefined;
	if (URL_SCHEME_RE.test(v)) return undefined;
	if (v.includes("\0")) return undefined;
	if (!v.startsWith("/")) return undefined;
	if (v.includes("\\")) return undefined;
	v = v.replace(/\/+/g, "/");
	if (v.length > 1 && v.endsWith("/")) v = v.slice(0, -1);
	const segments = v === "/" ? [] : v.slice(1).split("/");
	for (const segment of segments) {
		if (segment === ".." || segment === ".") return undefined;
	}
	return v;
}

export function normalizeSource(source: string, sourceRoots: readonly SourceRoot[]): string | undefined {
	if (typeof source !== "string" || source.length === 0) return undefined;
	for (const root of sourceRoots) {
		if (virtualRootMatches(source, root)) return normalizeVirtualPath(source);
	}
	if (isFilesystemAbsolutePath(source)) {
		const containing = sourceRoots
			.filter((root) => {
				const rel = relative(root.rootPath, resolve(source));
				return rel === "" || (!rel.startsWith("..") && !isAbsolute(rel));
			})
			.sort((a, b) => b.rootPath.length - a.rootPath.length);
		const selected = containing[0];
		if (selected !== undefined) return sourceIdentifier(selected, source);
		const canonical = source.replaceAll("\\", "/");
		const drive = /^([a-z]):(\/.*)$/iu.exec(canonical);
		if (drive !== null) {
			const rest = normalizeVirtualPath(drive[2] as string);
			return rest === undefined ? undefined : `${drive[1]}:${rest}`;
		}
		return normalizeVirtualPath(canonical);
	}
	return normalizeVirtualPath(source);
}

export function virtualRootMatches(virtual: string, root: SourceRoot): boolean {
	return virtual === root.prefix || virtual.startsWith(`${root.prefix}/`);
}

export function resolveVirtualSource(
	virtual: string,
	sourceRoots: readonly SourceRoot[],
): ResolvedVirtualSource | undefined {
	const normalized = normalizeVirtualPath(virtual);
	if (normalized === undefined) return undefined;
	const candidates = sourceRoots
		.filter((root) => virtualRootMatches(normalized, root))
		.sort((a, b) => b.prefix.length - a.prefix.length);
	for (const root of candidates) {
		const rel = normalized === root.prefix ? "" : normalized.slice(root.prefix.length + 1);
		const candidate = rel.length === 0 ? resolve(root.rootPath) : resolve(root.rootPath, ...rel.split("/"));
		let realPath: string;
		let rootReal: string;
		try {
			realPath = realpathSync(candidate);
			rootReal = realpathSync(root.rootPath);
		} catch {
			continue;
		}
		const relCheck = relative(rootReal, realPath);
		if (relCheck.startsWith("..") || isAbsolute(relCheck)) {
			continue;
		}
		return { root, realPath, sourceId: normalized };
	}
	return undefined;
}
