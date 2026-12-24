import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const PACKAGE_NAME = "@autorag/librarian";

export function readPackageVersion(fallback = "0.0.0"): string {
	let dir = dirname(fileURLToPath(import.meta.url));
	let firstVersion: string | undefined;
	for (let depth = 0; depth < 6; depth += 1) {
		const candidate = join(dir, "package.json");
		if (existsSync(candidate)) {
			try {
				const manifest = JSON.parse(readFileSync(candidate, "utf8")) as { name?: unknown; version?: unknown };
				if (typeof manifest.version === "string" && manifest.version.length > 0) {
					if (manifest.name === PACKAGE_NAME) return manifest.version;
					firstVersion ??= manifest.version;
				}
			} catch {}
		}
		const parent = dirname(dir);
		if (parent === dir) break;
		dir = parent;
	}
	return firstVersion ?? fallback;
}
