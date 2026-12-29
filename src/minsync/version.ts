import { spawnSync } from "node:child_process";
import { statSync } from "node:fs";

export const MINSYNC_MIN_VERSION = "0.8.3";

const VERSION_PROBE_TIMEOUT_MS = 5_000;

const VERSION_LINE = /^minsync\s+(\d+\.\d+\.\d+)(?:[-+][^\s]*)?\s*$/mu;

export interface OutdatedMinSyncBinary {
	readonly path: string;
	readonly version: string;
}

const probeCache = new Map<string, { readonly stamp: string; readonly version: string | undefined }>();

export function parseMinSyncVersion(output: string): string | undefined {
	return VERSION_LINE.exec(output)?.[1];
}

export function isSupportedMinSyncVersion(version: string): boolean {
	const have = version.split(".").map((part) => Number.parseInt(part, 10));
	const need = MINSYNC_MIN_VERSION.split(".").map((part) => Number.parseInt(part, 10));
	for (let index = 0; index < need.length; index += 1) {
		const left = have[index] ?? 0;
		const right = need[index] ?? 0;
		if (left !== right) return left > right;
	}
	return true;
}

export function outdatedMinSyncVersion(binaryPath: string): string | undefined {
	let stamp: string;
	try {
		const stat = statSync(binaryPath);
		stamp = `${stat.size}:${stat.mtimeMs}`;
	} catch {
		return undefined;
	}
	const cached = probeCache.get(binaryPath);
	let version: string | undefined;
	if (cached?.stamp === stamp) {
		version = cached.version;
	} else {
		const probed = spawnSync(binaryPath, ["--version"], {
			encoding: "utf8",
			timeout: VERSION_PROBE_TIMEOUT_MS,
			windowsHide: true,
		});
		version = probed.status === 0 ? parseMinSyncVersion(probed.stdout) : undefined;
		probeCache.set(binaryPath, { stamp, version });
	}
	return version !== undefined && !isSupportedMinSyncVersion(version) ? version : undefined;
}
