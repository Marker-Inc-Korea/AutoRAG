import { existsSync, type FSWatcher, mkdirSync, readFileSync, statSync, unwatchFile, watch, watchFile } from "node:fs";
import { basename, dirname } from "node:path";
import { acquireFileLock } from "../filesystem/file-lock.ts";
import { writeFileAtomic } from "../mirror/atomic-write.ts";
import { extensionsRoot, installedLockGuardPath, installedLockPath } from "./paths.ts";
import { emptyInstalledLockfile, parseInstalledLockfile, serializeInstalledLockfile } from "./schema.ts";
import type { InstalledExtensionRecord, InstalledExtensionsLockfile } from "./types.ts";

const LOCK_TIMEOUT_MS = 10_000;
const LOCK_STALE_MS = 30_000;
const WATCH_DEBOUNCE_MS = 120;
const WATCH_POLL_FALLBACK_MS = 2_000;

export interface ExtensionStoreOptions {
	readonly env?: NodeJS.ProcessEnv;
	readonly home?: string;
}

export function readInstalledLockfile(options: ExtensionStoreOptions = {}): InstalledExtensionsLockfile {
	const lockPath = installedLockPath(options.env, options.home);
	if (!existsSync(lockPath)) return emptyInstalledLockfile();
	let parsed: unknown;
	try {
		parsed = JSON.parse(readFileSync(lockPath, "utf8"));
	} catch {
		return emptyInstalledLockfile();
	}
	try {
		return parseInstalledLockfile(parsed);
	} catch {
		return emptyInstalledLockfile();
	}
}

export function writeInstalledLockfile(
	lockfile: InstalledExtensionsLockfile,
	options: ExtensionStoreOptions = {},
): InstalledExtensionsLockfile {
	const root = extensionsRoot(options.env, options.home);
	mkdirSync(root, { recursive: true });
	const lockPath = installedLockPath(options.env, options.home);
	const next: InstalledExtensionsLockfile = {
		...lockfile,
		updatedAt: new Date().toISOString(),
	};
	writeFileAtomic(lockPath, serializeInstalledLockfile(next));
	return next;
}

export function mutateInstalledLockfile(
	mutator: (current: InstalledExtensionsLockfile) => InstalledExtensionsLockfile,
	options: ExtensionStoreOptions = {},
): InstalledExtensionsLockfile {
	const root = extensionsRoot(options.env, options.home);
	mkdirSync(root, { recursive: true });
	const guardPath = installedLockGuardPath(options.env, options.home);
	const handle = acquireFileLock(guardPath, {
		timeoutMs: LOCK_TIMEOUT_MS,
		staleMs: LOCK_STALE_MS,
		timeoutError: () => new Error(`Timed out waiting for extensions lock: ${guardPath}`),
	});
	try {
		const current = readInstalledLockfile(options);
		const updated = mutator(current);
		handle.assertOwned();
		return writeInstalledLockfile(updated, options);
	} finally {
		handle.release();
	}
}

export function upsertInstalledExtension(
	record: InstalledExtensionRecord,
	options: ExtensionStoreOptions = {},
): InstalledExtensionsLockfile {
	return mutateInstalledLockfile(
		(current) => ({
			...current,
			extensions: {
				...current.extensions,
				[record.id]: record,
			},
		}),
		options,
	);
}

export function removeInstalledExtensionRecord(
	id: string,
	options: ExtensionStoreOptions = {},
): InstalledExtensionsLockfile {
	return mutateInstalledLockfile((current) => {
		const next = { ...current.extensions };
		delete next[id];
		return {
			...current,
			extensions: next,
		};
	}, options);
}

export function getInstalledExtension(
	id: string,
	options: ExtensionStoreOptions = {},
): InstalledExtensionRecord | undefined {
	return readInstalledLockfile(options).extensions[id];
}

export function listInstalledExtensions(options: ExtensionStoreOptions = {}): readonly InstalledExtensionRecord[] {
	const lock = readInstalledLockfile(options);
	return Object.values(lock.extensions).sort((a, b) => a.id.localeCompare(b.id));
}

export interface InstalledExtensionsWatchHandle {
	close(): void;
}

export function watchInstalledExtensions(
	onChange: (lockfile: InstalledExtensionsLockfile) => void,
	options: ExtensionStoreOptions = {},
): InstalledExtensionsWatchHandle {
	const root = extensionsRoot(options.env, options.home);
	mkdirSync(root, { recursive: true });
	const lockPath = installedLockPath(options.env, options.home);
	const lockName = basename(lockPath);

	const readStamp = (): string => {
		try {
			const s = statSync(lockPath);
			return `${s.size}:${s.mtimeMs}`;
		} catch {
			return "missing";
		}
	};

	let lastStamp = readStamp();
	let closed = false;
	let debounceTimer: NodeJS.Timeout | undefined;
	let fsWatcher: FSWatcher | undefined;
	let polling = false;

	const emitIfChanged = (): void => {
		if (closed) return;
		const nextStamp = readStamp();
		if (nextStamp === lastStamp) return;
		lastStamp = nextStamp;
		onChange(readInstalledLockfile(options));
	};

	const scheduleCheck = (): void => {
		if (closed) return;
		clearTimeout(debounceTimer);
		debounceTimer = setTimeout(() => {
			debounceTimer = undefined;
			emitIfChanged();
		}, WATCH_DEBOUNCE_MS);
		debounceTimer.unref?.();
	};

	const startPollFallback = (): void => {
		if (closed || polling) return;
		polling = true;
		watchFile(lockPath, { interval: WATCH_POLL_FALLBACK_MS, persistent: false }, () => {
			scheduleCheck();
		});
	};

	try {
		fsWatcher = watch(dirname(lockPath), { persistent: false }, (_eventType, filename) => {
			if (filename === null || filename === undefined || filename === lockName) {
				scheduleCheck();
			}
		});
		fsWatcher.on("error", () => {
			fsWatcher?.close();
			fsWatcher = undefined;
			startPollFallback();
		});
	} catch {
		startPollFallback();
	}

	return {
		close() {
			if (closed) return;
			closed = true;
			clearTimeout(debounceTimer);
			debounceTimer = undefined;
			fsWatcher?.close();
			fsWatcher = undefined;
			if (polling) {
				unwatchFile(lockPath);
				polling = false;
			}
		},
	};
}
