import { createHash } from "node:crypto";
import { closeSync, openSync, readSync, realpathSync, statSync } from "node:fs";
import { isAbsolute, posix, win32 } from "node:path";
import { createPathExclusionMatcher } from "../filesystem/path-exclusions.ts";

/**
 * Phase 1 of #2443: provenance for local filesystem sources. A source version
 * is captured when evidence is collected and re-checked when the evidence is
 * reused in a later turn or conversation.
 */
export interface LocalFileSourceVersion {
	readonly kind: "local-file";
	/** File identity token at capture time: `${size}:${mtimeMs}`. */
	readonly version: string;
	/** SHA-256 of the whole source file at capture time. */
	readonly sha256: string;
}

export type SourceVersion = LocalFileSourceVersion;

export type SourceCheckStatus = "unchanged" | "modified" | "deleted" | "access-denied" | "unverifiable";

export type SourceCheckReason = "excluded" | "outside-search-scope" | "permission-denied" | "not-a-regular-file";

export interface SourceVerification {
	readonly status: SourceCheckStatus;
	readonly checkedAt: number;
	readonly reason?: SourceCheckReason;
	readonly currentVersion?: string;
	readonly currentSha256?: string;
}

export interface SourceScope {
	readonly searchPaths?: readonly string[];
	readonly excludePaths?: readonly string[];
}

export interface SourceProbeOptions {
	readonly scope?: SourceScope;
	readonly now?: () => number;
}

export interface SourceCaptureCacheEntry {
	readonly version: string;
	readonly sourceVersion: LocalFileSourceVersion;
}

export type SourceCaptureCache = Map<string, SourceCaptureCacheEntry>;

const SHA256_PATTERN = /^[0-9a-f]{64}$/u;
const URL_PATTERN = /^[a-z][a-z0-9+.-]*:\/\//iu;
const GLOB_PATTERN = /[*?[]/u;
const HASH_CHUNK_BYTES = 64 * 1024;
const PLATFORM_PATHS = process.platform === "win32" ? win32 : posix;

export function isLocalFileSourceVersion(value: unknown): value is LocalFileSourceVersion {
	if (typeof value !== "object" || value === null) return false;
	const candidate = value as Record<string, unknown>;
	return (
		candidate.kind === "local-file" &&
		typeof candidate.version === "string" &&
		candidate.version.length > 0 &&
		typeof candidate.sha256 === "string" &&
		SHA256_PATTERN.test(candidate.sha256)
	);
}

export function sourceCheckStatusLabel(status: SourceCheckStatus): string {
	switch (status) {
		case "unchanged":
			return "unchanged";
		case "modified":
			return "modified";
		case "deleted":
			return "deleted";
		case "access-denied":
			return "access denied";
		case "unverifiable":
			return "unverifiable (no recorded version)";
	}
}

function isLocalPath(source: string): boolean {
	return isAbsolute(source) && !URL_PATTERN.test(source);
}

function scopeNormalize(path: string): string {
	const absolute = PLATFORM_PATHS.resolve(path).normalize("NFC");
	return process.platform === "win32" ? absolute.toLowerCase() : absolute;
}

function pathVariants(path: string): string[] {
	const variants = [scopeNormalize(path)];
	try {
		const real = scopeNormalize(realpathSync(path));
		if (!variants.includes(real)) variants.push(real);
	} catch {
		// A missing or unreadable path keeps its spelled form; the existence check reports its status later.
	}
	return variants;
}

function isWithinRoot(root: string, target: string): boolean {
	const relation = PLATFORM_PATHS.relative(root, target);
	return (
		relation === "" ||
		(relation !== ".." && !relation.startsWith(`..${PLATFORM_PATHS.sep}`) && !PLATFORM_PATHS.isAbsolute(relation))
	);
}

function scopeBlockReason(
	source: string,
	scope: SourceScope | undefined,
): "excluded" | "outside-search-scope" | undefined {
	if (scope === undefined) return undefined;
	const targets = pathVariants(source);
	const excludePaths = scope.excludePaths ?? [];
	if (excludePaths.length > 0) {
		const excluded = createPathExclusionMatcher(
			excludePaths.flatMap((entry) => (GLOB_PATTERN.test(entry) ? [entry] : pathVariants(entry))),
		);
		if (targets.some((target) => excluded(target))) return "excluded";
	}
	if (scope.searchPaths !== undefined) {
		if (scope.searchPaths.length === 0) return "outside-search-scope";
		const roots = scope.searchPaths.flatMap((root) => pathVariants(root));
		if (!targets.some((target) => roots.some((root) => isWithinRoot(root, target)))) {
			return "outside-search-scope";
		}
	}
	return undefined;
}

/** True when a source is an absolute local path inside the configured search scope and not excluded. */
export function isLocalSourceInScope(source: string, scope?: SourceScope): boolean {
	if (!isLocalPath(source)) return false;
	return scopeBlockReason(source, scope) === undefined;
}

function fileSystemErrorCode(error: unknown): string | undefined {
	if (typeof error !== "object" || error === null) return undefined;
	const code = (error as { readonly code?: unknown }).code;
	return typeof code === "string" ? code : undefined;
}

function statusFromError(error: unknown): SourceCheckStatus {
	const code = fileSystemErrorCode(error);
	if (code === "ENOENT" || code === "ENOTDIR") return "deleted";
	if (code === "EACCES" || code === "EPERM") return "access-denied";
	return "unverifiable";
}

function sourceVersionToken(size: number, mtimeMs: number): string {
	return `${size}:${mtimeMs}`;
}

type HashFileResult = { readonly sha256: string } | { readonly status: SourceCheckStatus };

function hashFile(path: string, onRead: () => void): HashFileResult {
	let descriptor: number | undefined;
	try {
		descriptor = openSync(path, "r");
		const hash = createHash("sha256");
		const buffer = Buffer.allocUnsafe(HASH_CHUNK_BYTES);
		for (;;) {
			const bytes = readSync(descriptor, buffer, 0, buffer.length, null);
			if (bytes <= 0) break;
			hash.update(buffer.subarray(0, bytes));
		}
		onRead();
		return { sha256: hash.digest("hex") };
	} catch (error) {
		return { status: statusFromError(error) };
	} finally {
		if (descriptor !== undefined) {
			try {
				closeSync(descriptor);
			} catch {
				// Closing a read-only descriptor cannot affect the verification result.
			}
		}
	}
}

/**
 * Capture the version and SHA-256 of a local source file. Returns undefined
 * for URLs, virtual datasource paths, missing or unreadable sources. When a
 * shared cache is given, several chunks of the same unchanged file hash once.
 */
export function captureLocalSourceVersion(
	source: string,
	cache?: SourceCaptureCache,
): LocalFileSourceVersion | undefined {
	if (!isLocalPath(source)) return undefined;
	let stat: ReturnType<typeof statSync>;
	try {
		stat = statSync(source);
	} catch {
		return undefined;
	}
	if (!stat.isFile()) return undefined;
	const version = sourceVersionToken(stat.size, stat.mtimeMs);
	const key = source.normalize("NFC");
	const cached = cache?.get(key);
	if (cached !== undefined && cached.version === version) return cached.sourceVersion;
	const hashed = hashFile(source, () => undefined);
	if (!("sha256" in hashed)) return undefined;
	const sourceVersion: LocalFileSourceVersion = { kind: "local-file", version, sha256: hashed.sha256 };
	cache?.set(key, { version, sourceVersion });
	return sourceVersion;
}

function verifyUncached(
	source: string,
	stored: LocalFileSourceVersion | undefined,
	options: SourceProbeOptions,
	onRead: () => void,
): SourceVerification | undefined {
	const now = options.now ?? Date.now;
	if (stored === undefined) {
		if (!isLocalPath(source)) return undefined;
		if (scopeBlockReason(source, options.scope) !== undefined) return undefined;
		return { status: "unverifiable", checkedAt: now() };
	}
	const blocked = scopeBlockReason(source, options.scope);
	if (blocked !== undefined) return { status: "access-denied", checkedAt: now(), reason: blocked };
	let stat: ReturnType<typeof statSync>;
	try {
		stat = statSync(source);
	} catch (error) {
		const status = statusFromError(error);
		return {
			status,
			checkedAt: now(),
			...(status === "access-denied" ? { reason: "permission-denied" as const } : {}),
		};
	}
	const currentVersion = sourceVersionToken(stat.size, stat.mtimeMs);
	if (!stat.isFile()) {
		return { status: "modified", checkedAt: now(), reason: "not-a-regular-file", currentVersion };
	}
	const hashed = hashFile(source, onRead);
	if (!("sha256" in hashed)) {
		return {
			status: hashed.status,
			checkedAt: now(),
			...(hashed.status === "access-denied" ? { reason: "permission-denied" as const } : {}),
		};
	}
	if (hashed.sha256 === stored.sha256) {
		return { status: "unchanged", checkedAt: now(), currentVersion, currentSha256: hashed.sha256 };
	}
	return { status: "modified", checkedAt: now(), currentVersion, currentSha256: hashed.sha256 };
}

/**
 * Verify reused local evidence against its captured version. One instance
 * checks each distinct (source, stored version) pair once, so repeated
 * citations of the same source read the file once.
 */
export class SourceVerifier {
	private readonly options: SourceProbeOptions;
	private readonly cache = new Map<string, SourceVerification | undefined>();
	private readCount = 0;

	constructor(options: SourceProbeOptions = {}) {
		this.options = options;
	}

	/** Number of file content reads performed by this verifier. */
	get reads(): number {
		return this.readCount;
	}

	verify(source: string, stored: SourceVersion | undefined): SourceVerification | undefined {
		const key = `${source.normalize("NFC")}\0${stored?.kind ?? ""}\0${stored?.version ?? ""}\0${stored?.sha256 ?? ""}`;
		if (this.cache.has(key)) return this.cache.get(key);
		const verification = verifyUncached(source, stored, this.options, () => {
			this.readCount += 1;
		});
		this.cache.set(key, verification);
		return verification;
	}
}
