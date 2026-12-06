import { randomUUID } from "node:crypto";
import { mkdirSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";

/**
 * Errors a rename raises when the destination is momentarily held by someone else. On Windows
 * `MoveFileEx(REPLACE_EXISTING)` reports that as `ERROR_ACCESS_DENIED` (Node: `EPERM`) while an editor,
 * antivirus scan, search indexer, or another AutoRAG process has the destination open without delete-sharing.
 */
const RETRYABLE_RENAME_CODES: Record<string, true> = { EPERM: true, EACCES: true, EBUSY: true };
const DEFAULT_RENAME_RETRIES = 5;
const DEFAULT_RENAME_BACKOFF_MS = 25;

export interface RenameRetryOptions {
	readonly retries?: number;
	readonly backoffMs?: number;
}

export function isRetryableRenameError(error: unknown): boolean {
	if (typeof error !== "object" || error === null || !("code" in error)) return false;
	return typeof error.code === "string" && Object.hasOwn(RETRYABLE_RENAME_CODES, error.code);
}

export function renameWithRetry(from: string, to: string, options: RenameRetryOptions = {}): void {
	const retries = options.retries ?? DEFAULT_RENAME_RETRIES;
	const backoffMs = options.backoffMs ?? DEFAULT_RENAME_BACKOFF_MS;
	for (let attempt = 0; ; attempt += 1) {
		try {
			renameSync(from, to);
			return;
		} catch (error) {
			if (attempt >= retries || !isRetryableRenameError(error)) throw error;
			sleepSync(backoffMs * 2 ** attempt);
		}
	}
}

function sleepSync(milliseconds: number): void {
	if (milliseconds <= 0) return;
	Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, milliseconds);
}

export function writeFileAtomic(path: string, content: string): void {
	mkdirSync(dirname(path), { recursive: true });
	const tmp = `${path}.${randomUUID()}.tmp`;
	try {
		writeFileSync(tmp, content);
		try {
			renameWithRetry(tmp, path);
		} catch (error) {
			if (!isRetryableRenameError(error)) throw error;
			writeFileSync(path, content);
			rmSync(tmp, { force: true });
		}
	} catch (error) {
		try {
			rmSync(tmp, { force: true });
		} catch {}
		throw error;
	}
}
