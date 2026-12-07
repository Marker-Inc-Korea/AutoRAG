export interface FactoredCommonRoot {
	readonly commonRoot: string | undefined;
	readonly relativePaths: ReadonlyMap<string, string>;
}

const WINDOWS_DRIVE_PREFIX = /^[A-Za-z]:[\\/]/u;
const MIN_COMMON_SEGMENTS = 2;

export function factorCommonRoot(paths: readonly string[]): FactoredCommonRoot {
	const relativePaths = new Map<string, string>();
	const unique = [...new Set(paths)];
	for (const p of unique) relativePaths.set(p, p);
	if (unique.length < 2) return { commonRoot: undefined, relativePaths };

	const isWindows = unique.every((p) => WINDOWS_DRIVE_PREFIX.test(p));
	const isPosix = !isWindows && unique.every((p) => p.startsWith("/"));
	if (!isWindows && !isPosix) return { commonRoot: undefined, relativePaths };

	const sep = isWindows ? "\\" : "/";
	const parsed = unique.map((raw) => {
		const drive = isWindows ? raw.slice(0, 2) : "";
		const body = isWindows ? raw.slice(2) : raw;
		const segments = body.split(/[\\/]+/u).filter(Boolean);
		const dirSegments = segments.length > 1 ? segments.slice(0, -1) : [];
		return { raw, drive, segments, dirSegments };
	});

	const first = parsed[0]!;
	if (isWindows && !parsed.every((entry) => entry.drive.toLowerCase() === first.drive.toLowerCase())) {
		return { commonRoot: undefined, relativePaths };
	}

	const minDirLen = Math.min(...parsed.map((entry) => entry.dirSegments.length));
	let commonLen = 0;
	while (commonLen < minDirLen) {
		const candidate = first.dirSegments[commonLen]!;
		const matchesAll = parsed.every((entry) =>
			isWindows
				? entry.dirSegments[commonLen]!.toLowerCase() === candidate.toLowerCase()
				: entry.dirSegments[commonLen] === candidate,
		);
		if (!matchesAll) break;
		commonLen++;
	}

	if (commonLen < MIN_COMMON_SEGMENTS) return { commonRoot: undefined, relativePaths };

	const commonRoot = `${isWindows ? first.drive : ""}${sep}${first.dirSegments.slice(0, commonLen).join(sep)}`;
	for (const entry of parsed) {
		const rel = entry.segments.slice(commonLen).join(sep);
		relativePaths.set(entry.raw, rel.length > 0 ? rel : entry.raw);
	}
	return { commonRoot, relativePaths };
}
