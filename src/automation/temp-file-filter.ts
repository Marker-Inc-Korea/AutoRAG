import { lstatSync, realpathSync } from "node:fs";
import { basename, dirname, isAbsolute, join, relative, resolve } from "node:path";
import type { AutomationEvent } from "./config.ts";

export const IN_PROGRESS_TEMP_EXTENSIONS: readonly string[] = [
	".crdownload",
	".download",
	".part",
	".partial",
	".opdownload",
	".filepart",
	".tmp",
];

const CANONICAL_ROOT_CACHE_TTL_MS = 10_000;
const CANONICAL_ROOT_CACHE_MAX = 256;
const canonicalRootCache = new Map<string, { readonly canonical: string; readonly expiresAt: number }>();

function canonicalizePath(target: string): string {
	const resolved = resolve(target);
	try {
		return realpathSync(resolved);
	} catch {
		const parent = dirname(resolved);
		if (parent === resolved) return resolved;
		return join(canonicalizePath(parent), basename(resolved));
	}
}

function cachedCanonicalRoot(resolvedRoot: string): string {
	const now = Date.now();
	const cached = canonicalRootCache.get(resolvedRoot);
	if (cached !== undefined && cached.expiresAt > now) return cached.canonical;
	const canonical = canonicalizePath(resolvedRoot);
	canonicalRootCache.delete(resolvedRoot);
	canonicalRootCache.set(resolvedRoot, { canonical, expiresAt: now + CANONICAL_ROOT_CACHE_TTL_MS });
	while (canonicalRootCache.size > CANONICAL_ROOT_CACHE_MAX) {
		const oldest = canonicalRootCache.keys().next().value;
		if (oldest === undefined) break;
		canonicalRootCache.delete(oldest);
	}
	return canonical;
}

function isRelativeInside(rel: string): boolean {
	return rel.length > 0 && rel !== "." && !rel.startsWith("..") && !isAbsolute(rel);
}

function hasTempExtension(segment: string): boolean {
	const lower = segment.toLowerCase();
	return IN_PROGRESS_TEMP_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

function isTempOrHiddenSegment(segment: string): boolean {
	if (segment.length === 0 || segment === "." || segment === "..") return false;
	if (segment.startsWith(".")) return true;
	if (segment.startsWith("~$")) return true;
	return hasTempExtension(segment);
}

export function hasTempOrHiddenRelativeSegment(relPosix: string): boolean {
	return relPosix.split("/").some((segment) => isTempOrHiddenSegment(segment));
}

export function relativePathInsideRoot(watchedRoot: string, filePath: string): string | null {
	const resolvedRoot = resolve(watchedRoot);
	const resolvedFile = resolve(filePath);
	let rel = relative(resolvedRoot, resolvedFile);
	if (!isRelativeInside(rel)) {
		const canonicalRoot = cachedCanonicalRoot(resolvedRoot);
		rel = relative(canonicalRoot, resolvedFile);
		if (!isRelativeInside(rel)) {
			rel = relative(canonicalRoot, canonicalizePath(resolvedFile));
			if (!isRelativeInside(rel)) return null;
		}
	}
	return rel.replaceAll("\\", "/");
}

export function isInProgressDownloadOrTempFile(filePath: string, watchedRoot?: string): boolean {
	if (filePath.trim().length === 0) return true;

	if (watchedRoot !== undefined) {
		const relPosix = relativePathInsideRoot(watchedRoot, filePath);
		if (relPosix !== null) {
			return hasTempOrHiddenRelativeSegment(relPosix);
		}
	}

	const normalized = filePath.replaceAll("\\", "/");
	const segments = normalized.split("/").filter((segment) => segment.length > 0);
	if (segments.length === 0) return true;

	const base = segments.at(-1) as string;
	if (isTempOrHiddenSegment(base)) return true;

	const checkLeadingDot = !isAbsolute(filePath) && !normalized.startsWith("/") && !/^[A-Za-z]:\//.test(normalized);
	for (const segment of segments) {
		if (segment === "." || segment === "..") continue;
		if (segment.startsWith("~$") || hasTempExtension(segment)) return true;
		if (checkLeadingDot && segment.startsWith(".")) return true;
	}
	return false;
}

export function isExistingRegularFile(filePath: string): boolean {
	try {
		return lstatSync(filePath).isFile();
	} catch {
		return false;
	}
}

export interface FilterSafeAutomationEventsOptions {
	readonly requireExistingRegularFile?: boolean;
}

export function filterSafeAutomationEvents(
	events: readonly AutomationEvent[],
	watchedRoots: readonly string[],
	options: FilterSafeAutomationEventsOptions = {},
): AutomationEvent[] {
	const requireRegular = options.requireExistingRegularFile === true;
	const safe: AutomationEvent[] = [];
	for (const ev of events) {
		let relInside: string | null = null;
		for (const root of watchedRoots) {
			relInside = relativePathInsideRoot(root, ev.path);
			if (relInside !== null) break;
		}
		if (relInside !== null ? hasTempOrHiddenRelativeSegment(relInside) : isInProgressDownloadOrTempFile(ev.path)) {
			continue;
		}
		if (requireRegular && ev.type !== "delete" && !isExistingRegularFile(ev.path)) continue;
		safe.push(ev);
	}
	return safe;
}
