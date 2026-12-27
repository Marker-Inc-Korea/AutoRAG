import { existsSync } from "node:fs";
import { statfs } from "node:fs/promises";
import { dirname, resolve } from "node:path";

export const DEFAULT_MIN_FREE_DISK_BYTES = 256 * 1024 * 1024;

export interface StatFsLike {
	readonly bavail: number | bigint;
	readonly bsize: number | bigint;
}

export type StatFsFn = (path: string) => Promise<StatFsLike>;

export interface FreeDiskSpaceInfo {
	readonly availableBytes: number;
	readonly minFreeBytes: number;
}

function nearestExistingPath(target: string): string {
	let current = resolve(target);
	for (;;) {
		if (existsSync(current)) return current;
		const parent = dirname(current);
		if (parent === current) return current;
		current = parent;
	}
}

export async function checkWorkspaceFreeDiskSpace(
	workspaceRoot: string,
	minFreeBytes: number = DEFAULT_MIN_FREE_DISK_BYTES,
	statfsImpl: StatFsFn = statfs,
): Promise<FreeDiskSpaceInfo | undefined> {
	if (minFreeBytes <= 0) return undefined;
	try {
		const stats = await statfsImpl(nearestExistingPath(workspaceRoot));
		const availableBytes = Number(stats.bavail) * Number(stats.bsize);
		if (!Number.isFinite(availableBytes) || availableBytes < 0) return undefined;
		return { availableBytes, minFreeBytes };
	} catch {
		return undefined;
	}
}

export async function assertWorkspaceFreeDiskSpace(
	workspaceRoot: string,
	minFreeBytes: number = DEFAULT_MIN_FREE_DISK_BYTES,
	statfsImpl: StatFsFn = statfs,
): Promise<void> {
	const info = await checkWorkspaceFreeDiskSpace(workspaceRoot, minFreeBytes, statfsImpl);
	if (info === undefined || info.availableBytes >= info.minFreeBytes) return;
	const availableMb = Math.floor(info.availableBytes / (1024 * 1024));
	const requiredMb = Math.ceil(info.minFreeBytes / (1024 * 1024));
	const err = new Error(
		`Insufficient free disk space (${availableMb} MiB available, at least ${requiredMb} MiB required)`,
	) as NodeJS.ErrnoException;
	err.code = "ENOSPC";
	throw err;
}
