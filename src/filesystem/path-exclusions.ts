import { matchesGlob, posix, win32 } from "node:path";

export function isGlobExclusion(entry: string): boolean {
	return /[*?[]/u.test(entry);
}

export function matchesGlobExclusion(path: string, glob: string): boolean {
	const slashed = path.replaceAll("\\", "/");
	if (matchesGlob(slashed, glob)) return true;
	return glob.startsWith("**/") && matchesGlob(slashed, glob.slice(3));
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
