import { realpathSync } from "node:fs";
import { basename, dirname, join, matchesGlob, posix, resolve, win32 } from "node:path";

export const ALLOW_EXCLUDED_TOOL_ACCESS_ENV = "AUTORAG_ALLOW_EXCLUDED_TOOL_ACCESS";

export function parseAllowExcludedToolAccessEnv(
	env: Readonly<Record<string, string | undefined>> = process.env,
): boolean | undefined {
	const value = env[ALLOW_EXCLUDED_TOOL_ACCESS_ENV]?.trim().toLowerCase();
	if (value === "0" || value === "false" || value === "off") return false;
	if (value === "1" || value === "true" || value === "on") return true;
	return undefined;
}

export function resolveAllowExcludedToolAccess(
	configured?: boolean,
	env: Readonly<Record<string, string | undefined>> = process.env,
): boolean {
	const override = parseAllowExcludedToolAccessEnv(env);
	if (override !== undefined) return override;
	return configured === true;
}

export function isGlobExclusion(entry: string): boolean {
	return /[*?[]/u.test(entry);
}

export function matchesGlobExclusion(path: string, glob: string): boolean {
	const slashed = path.replaceAll("\\", "/");
	if (matchesGlob(slashed, glob)) return true;
	return glob.startsWith("**/") && matchesGlob(slashed, glob.slice(3));
}

export function canonicalizeExclusionPath(entry: string): string[] {
	if (isGlobExclusion(entry)) return [entry];
	const resolved = resolve(entry);
	const variants = [resolved];
	try {
		const real = realpathSync(resolved);
		if (real !== resolved) variants.push(real);
		return variants;
	} catch {}
	try {
		const parentReal = realpathSync(dirname(resolved));
		const joined = join(parentReal, basename(resolved));
		if (joined !== resolved) variants.push(joined);
	} catch {}
	return variants;
}

function candidateRealpath(resolved: string): string | undefined {
	try {
		const real = realpathSync(resolved);
		return real !== resolved ? real : undefined;
	} catch {}
	try {
		const parentReal = realpathSync(dirname(resolved));
		const joined = join(parentReal, basename(resolved));
		return joined !== resolved ? joined : undefined;
	} catch {}
	return undefined;
}

export function createCanonicalPathExclusionMatcher(
	excludedPaths: readonly string[],
	platform: NodeJS.Platform = process.platform,
): (path: string) => boolean {
	if (excludedPaths.length === 0) return () => false;
	const expanded = [...new Set(excludedPaths.flatMap(canonicalizeExclusionPath))];
	const matches = createPathExclusionMatcher(expanded, platform);
	return (candidatePath: string) => {
		const resolved = resolve(candidatePath);
		if (matches(resolved)) return true;
		const real = candidateRealpath(resolved);
		return real !== undefined && matches(real);
	};
}

export function createCanonicalDirectoryExclusionMatcher(
	excludedPaths: readonly string[],
	platform: NodeJS.Platform = process.platform,
): (dirPath: string) => boolean {
	if (excludedPaths.length === 0) return () => false;
	const expanded = [...new Set(excludedPaths.flatMap(canonicalizeExclusionPath))];
	const matches = createDirectoryExclusionMatcher(expanded, platform);
	return (dirPath: string) => {
		const resolved = resolve(dirPath);
		if (matches(resolved)) return true;
		const real = candidateRealpath(resolved);
		return real !== undefined && matches(real);
	};
}

export function createDirectoryExclusionMatcher(
	excludedPaths: readonly string[],
	platform: NodeJS.Platform = process.platform,
): (dirPath: string) => boolean {
	const paths = platform === "win32" ? win32 : posix;
	const normalize = (path: string) => {
		const absolute = paths.resolve(path).normalize("NFC");
		return platform === "win32" ? absolute.toLowerCase() : absolute;
	};
	const globs = excludedPaths
		.filter(isGlobExclusion)
		.map((glob) => (platform === "win32" ? glob.toLowerCase() : glob).normalize("NFC"));
	const excluded = excludedPaths
		.filter((path) => !isGlobExclusion(path))
		.map((path) => {
			const absolute = normalize(path);
			return { absolute, prefix: absolute.endsWith(paths.sep) ? absolute : `${absolute}${paths.sep}` };
		});
	return (dirPath) => {
		const absolute = normalize(dirPath);
		if (excluded.some((entry) => absolute === entry.absolute || absolute.startsWith(entry.prefix))) return true;
		return globs.some(
			(glob) =>
				matchesGlobExclusion(absolute, glob) ||
				(glob.length > 3 && glob.endsWith("/**") && matchesGlobExclusion(absolute, glob.slice(0, -3))),
		);
	};
}

export function createPathExclusionMatcher(
	excludedPaths: readonly string[],
	platform: NodeJS.Platform = process.platform,
): (path: string) => boolean {
	const paths = platform === "win32" ? win32 : posix;
	const normalize = (path: string) => {
		const absolute = paths.resolve(path).normalize("NFC");
		return platform === "win32" ? absolute.toLowerCase() : absolute;
	};
	const globs = excludedPaths
		.filter(isGlobExclusion)
		.map((glob) => (platform === "win32" ? glob.toLowerCase() : glob).normalize("NFC"));
	const excluded = excludedPaths
		.filter((path) => !isGlobExclusion(path))
		.map((path) => {
			const absolute = normalize(path);
			return { absolute, prefix: absolute.endsWith(paths.sep) ? absolute : `${absolute}${paths.sep}` };
		});
	return (path) => {
		const absolute = normalize(path);
		return (
			excluded.some((entry) => absolute === entry.absolute || absolute.startsWith(entry.prefix)) ||
			globs.some((glob) => matchesGlobExclusion(absolute, glob))
		);
	};
}
