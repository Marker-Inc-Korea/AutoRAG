import { createHash } from "node:crypto";
import type { BigIntStats, Dir } from "node:fs";
import { opendir, readFile, stat } from "node:fs/promises";
import { basename, dirname, extname, join, resolve } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { type DupeyCliOptions, fingerprintWithDupey } from "../dupey/cli.ts";
import {
	type CloudFileProbe,
	canonicalPath,
	canonicalPathMapper,
	isPathInside,
} from "../filesystem/cloud-placeholder.ts";
import { createPathExclusionMatcher } from "../filesystem/path-exclusions.ts";
import { planSourceRoots, type SourceRoot, sourceIdentifier } from "../filesystem/source-paths.ts";
import { resolveMinSyncBinary } from "../minsync/binary.ts";
import { MinSyncStageSession } from "../minsync/stage.ts";
import { createDefaultParserRegistry, type DefaultParserRegistryOptions } from "../parser/defaults.ts";
import { ParseError, ParseIsolationError } from "../parser/errors.ts";
import {
	ISOLATED_PARSER_NAMES,
	IsolatedParseRunner,
	validateIsolationOptions,
	workerParserOptions,
} from "../parser/isolated.ts";
import { KORDOC_IMAGE_EXTENSIONS } from "../parser/kordoc.ts";
import { ocrImageTooSmallMessage } from "../parser/ocr-engines.ts";
import type { ParserRegistry } from "../parser/registry.ts";
import { normalizeMarkdown } from "../parser/text.ts";
import type { ParseOutput } from "../parser/types.ts";
import { abortReason } from "../process/abort-reason.ts";
import { writeFileAtomic } from "./atomic-write.ts";
import { CloudGate } from "./cloud.ts";
import { type CloudFingerprint, loadCloudFingerprints, saveCloudFingerprints } from "./cloud-fingerprints.ts";
import {
	loadMirrorIndex,
	mirrorIndexFromStage,
	mirrorStageKey,
	type ParsedMirrorIndex,
	type ParsedMirrorSkipReason,
} from "./index-store.ts";
import { writePagesSidecar } from "./pages-sidecar.ts";
import { parsedMirrorRoot, parsedOutputPath } from "./paths.ts";
import {
	AsyncSemaphore,
	createVisualMirrorSharedLimiters,
	DEFAULT_VISUAL_FILE_CONCURRENCY,
	isVisualMirrorUpToDate,
	removeVisualMirror,
	syncVisualMirrorForFile,
	type VisualMirrorSyncOptions,
} from "./visual-mirror.ts";

/** Refuse to fully load/parse sources larger than this. Keeps Node heap stable on home folders. */
export const DEFAULT_MAX_SOURCE_BYTES = 50 * 1024 * 1024;

/**
 * PDFs get a larger cap: they are the one format whose files routinely run past 50 MB (scanned books,
 * manuals, slide exports) and that parse in a bounded way, because a source over
 * {@link DEFAULT_LARGE_SOURCE_BYTES} is read by the parse worker, not the refresh. Measured on a
 * 300 MB, 1500-page PDF: 3.4 s and under 1 GB resident.
 */
export const DEFAULT_MAX_PDF_BYTES = 1024 * 1024 * 1024;

/**
 * A source over this size is parsed by path: the parse worker reads it, so the refresh process neither
 * holds the bytes nor copies them across the thread boundary. Measured on a 303 MB PDF under Node 24: the
 * refresh peaks about 300 MB lower (1.43 GB against 1.73 GB resident), at the same speed.
 */
export const DEFAULT_LARGE_SOURCE_BYTES = 32 * 1024 * 1024;

const DEFAULT_MAX_BYTES_BY_EXTENSION: Readonly<Record<string, number>> = { ".pdf": DEFAULT_MAX_PDF_BYTES };

/**
 * The largest source the refresh parses for `virtualPath`. An explicit `maxSourceBytes` caps every format;
 * otherwise a per-extension entry (`maxSourceBytesByExtension`, then the built-in PDF cap) wins over the
 * general {@link DEFAULT_MAX_SOURCE_BYTES}.
 */
export function sourceByteLimit(
	virtualPath: string,
	options: { readonly maxSourceBytes?: number; readonly maxSourceBytesByExtension?: Readonly<Record<string, number>> },
): number {
	if (options.maxSourceBytes !== undefined) return options.maxSourceBytes;
	const extension = normalizeExtension(extname(virtualPath));
	for (const [key, limit] of Object.entries(options.maxSourceBytesByExtension ?? {}))
		if (normalizeExtension(key) === extension) return limit;
	return DEFAULT_MAX_BYTES_BY_EXTENSION[extension] ?? DEFAULT_MAX_SOURCE_BYTES;
}

/** A refresh may delete at most this share of the indexed documents (above {@link MASS_DELETE_FLOOR}). */
export const DEFAULT_MAX_DELETE_RATIO = 0.3;

/** Deletions at or below this many documents are never treated as a mass delete. */
const MASS_DELETE_FLOOR = 100;

/** Directory entries examined per search root before the walk stops. */
export const DEFAULT_MAX_SCANNED_ENTRIES = 2_000_000;

/** Deepest directory level (search root = 0) the walk descends into. */
export const DEFAULT_MAX_WALK_DEPTH = 64;

/**
 * Sources parsed and committed per batch before {@link ParsedMirrorSyncOptions.onBatch}
 * runs. Small enough that the first batch starts the index sync soon after parsing
 * begins; later syncs fold every batch committed meanwhile into one run.
 */
export const DEFAULT_MIRROR_BATCH_SIZE = 25;

/**
 * Files AutoRAG's own tooling writes into a search root. They are product output,
 * not corpus sources: Jikji rewrites its agent map after the parsed phase, so
 * indexing it made an otherwise untouched corpus report as stale forever.
 */
const PRODUCT_ARTIFACT_FILE_NAMES = new Set([".jikji_agent_map.md"]);

const SKIP_DIR_NAMES = new Set([
	".autorag",
	".git",
	".jikji",
	".cache",
	".venv",
	"__pycache__",
	"node_modules",
	"dist",
	"build",
	"target",
	".Trash",
	".Spotlight-V100",
	".DocumentRevisions-V100",
	".fseventsd",
	"CacheStorage",
	"Service Worker",
	"Code Cache",
	"GPUCache",
	"GrShaderCache",
	"ShaderCache",
]);

export interface ParsedMirrorSyncOptions {
	readonly root: string;
	readonly searchPaths: readonly string[];
	readonly registry?: ParserRegistry;
	readonly parserOptions?: DefaultParserRegistryOptions;
	readonly force?: boolean;
	/** Embedded/test binary override; the normal path resolves the installed MinSync. */
	readonly minSyncBinaryPath?: string;
	/** Override max source size for parse attempts (bytes), for every format. */
	readonly maxSourceBytes?: number;
	/** Per-extension max source size (bytes), such as `{ ".pdf": 2147483648 }`; ignored when `maxSourceBytes` is set. */
	readonly maxSourceBytesByExtension?: Readonly<Record<string, number>>;
	/** Sources over this many bytes are parsed by path, read by the parse worker. Default {@link DEFAULT_LARGE_SOURCE_BYTES}. */
	readonly largeSourceBytes?: number;
	/** Absolute source paths omitted from parsed mirrors (for example exact duplicate copies). */
	readonly excludeSourcePaths?: ReadonlySet<string>;
	/**
	 * Read-only freshness checks only: omit the sources the last refresh already recorded as
	 * `duplicate-excluded` instead of requiring a fresh duplicate scan. Duplicate selection needs
	 * a content scan of every root, which is the dominant cost of a status or retrieve call.
	 * A recorded copy is only omitted while its mtime and size still match the record, so an
	 * edited copy is still reported stale. Copies that became duplicates after the last refresh
	 * are not known here; see `AutoRAGAgent.scanMirrorStaleness`.
	 */
	readonly reuseRecordedDuplicateExclusions?: boolean;
	/** Absolute source paths or directories omitted by the user. */
	readonly userExcludedSourcePaths?: ReadonlySet<string>;
	/**
	 * Retry sources that previously failed to parse or read once, ignoring their skip records.
	 * Healthy, unchanged mirrors are still left alone (unlike `force`).
	 */
	readonly retrySkipped?: boolean;
	/**
	 * Stops between files and kills an in-flight parse worker. Rejects with the signal's
	 * reason; MinSync's durable journal retains completed items for the next run.
	 */
	readonly signal?: AbortSignal;
	/** Called before each file and once more with `processed === total` when the parse phase ends. */
	readonly onProgress?: (progress: ParsedMirrorProgress) => void;
	/**
	 * Most sources parsed and committed per batch before {@link ParsedMirrorSyncOptions.onBatch}
	 * runs; a batch ends sooner when a cloud placeholder would exceed its download budget.
	 * Default {@link DEFAULT_MIRROR_BATCH_SIZE}.
	 */
	readonly batchSize?: number;
	/**
	 * Runs after each batch of sources is parsed and committed to the mirror, so
	 * a caller can make the batch's results searchable (sync the index). The next
	 * batch is read once the returned promise settles: a caller that wants parsing
	 * to carry on returns at once and indexes in the background, and waits only on
	 * the final batch. A thrown error aborts the
	 * refresh; returning `stop` ends the loop after this batch. Deletions of
	 * genuinely-removed sources wait for the final batch, so a mid-refresh call
	 * never drops a not-yet-reached document from the index.
	 */
	readonly onBatch?: (batch: ParsedMirrorBatch) => Promise<ParsedMirrorBatchOutcome | undefined>;
	/**
	 * Largest share of previously indexed documents one refresh may delete because their source
	 * disappeared. A larger deletion (above 100 documents) is suppressed with `mass-delete-suppressed`
	 * unless `force` is set. Default {@link DEFAULT_MAX_DELETE_RATIO}.
	 */
	readonly maxDeleteRatio?: number;
	/** Directory entries examined per search root before the walk stops with `walk-truncated`. */
	readonly maxScannedEntries?: number;
	/** Deepest directory level the walk descends into (search root = 0), else `walk-truncated`. */
	readonly maxDepth?: number;
	/**
	 * Retries for a transient I/O error (`EMFILE`, `EBUSY`, `EIO`, `ETIMEDOUT`) on one
	 * file's read or mirror write before the file is recorded as skipped. Default 3.
	 */
	readonly transientRetries?: number;
	/** Base delay between transient retries; doubles per retry. Default 50ms. */
	readonly transientRetryBackoffMs?: number;
	/**
	 * Cloud-aware handling of File Provider placeholders (files whose data is not on disk; reading one
	 * downloads it) and the roots — cloud or network — that other readers must skip or exclude. `undefined`
	 * means the platform default: macOS probes with `stat` and releases through a Foundation call, other
	 * platforms read every file as before. Tests inject their own probe.
	 */
	readonly cloudProbe?: CloudFileProbe;
	/**
	 * Most placeholders one batch may download; the next placeholder starts a new batch, so every placeholder is
	 * still read in the same refresh. Default {@link DEFAULT_CLOUD_MAX_FILES}.
	 */
	readonly cloudMaxFiles?: number;
	/**
	 * Most placeholder bytes one batch may download; a batch's first placeholder is always allowed, and the next
	 * one over the budget starts a new batch. Default {@link DEFAULT_CLOUD_MAX_BYTES}.
	 */
	readonly cloudMaxBytes?: number;
	/** Release a downloaded cloud file again once it is parsed and indexed. Default true. */
	readonly cloudEvictAfterParse?: boolean;
	/** Retries after a failed release (`evictUbiquitousItem`), with doubling waits; `0` tries once. Default 3. */
	readonly cloudEvictRetries?: number;
	/** First wait before retrying a failed release, doubled each retry. Default 500 ms. */
	readonly cloudEvictBackoffMs?: number;
	/** Wait used between release retries. Tests inject a recorder so they never really sleep. */
	readonly cloudSleep?: (ms: number) => Promise<void>;
	/**
	 * Record a dupey fingerprint for every cloud or network file parsed in this refresh, while it is on disk,
	 * into an AutoRAG-owned store under the workspace. The stored identity lets the next refresh's
	 * exact-duplicate exclusion group the file without reading its released placeholder or its share again.
	 * Absent keeps no fingerprints. Needs {@link ParsedMirrorSyncOptions.cloudProbe} for the machine's roots.
	 */
	readonly cloudFingerprints?: CloudFingerprintSyncOptions;
	/**
	 * Optional visual-rich page gating + VLM/OCR extraction pipeline. When provided, visually-rich pages are
	 * extracted incrementally into a second mirror (`parsed/visual/<hash>.md`) alongside the base text mirror.
	 */
	readonly visualParse?: VisualMirrorSyncOptions;
}

/** How a refresh fingerprints cloud and network files: the dupey CLI (or a test double) that reads the exact hash. */
export interface CloudFingerprintSyncOptions {
	readonly dupey?: DupeyCliOptions;
}

/** Parse-phase progress. Every scanned file counts as processed, whether parsed, unchanged, skipped or excluded. */
export interface ParsedMirrorProgress {
	readonly processed: number;
	readonly total: number;
	/** Running totals for the files processed so far; the final event carries the sync result's counts. */
	readonly written: number;
	readonly deleted: number;
	readonly skipped: number;
	/** The file about to be processed; absent on the final event. */
	readonly currentVirtualPath?: string;
}

export type ParsedMirrorDiagnosticCode =
	| "unsupported-file"
	| "parser-skipped"
	| "parser-failed"
	| "parser-crashed"
	| "source-changed"
	| "source-vanished"
	| "source-unreadable"
	| "source-read-failed"
	| "mirror-write-failed"
	| "duplicate-excluded"
	| "deleted-mirror"
	| "stale-index"
	| "pdf-extract-thin"
	| "parser-warning"
	| "search-root-unavailable"
	| "mass-delete-suppressed"
	| "walk-truncated"
	| "directory-unreadable"
	| "cloud-placeholder-skipped"
	| "cloud-evict-failed"
	| "cloud-fingerprint-failed"
	| "visual-render-failed"
	| "visual-gate-failed"
	| "visual-extract-failed";

/**
 * Refresh diagnostic. `source` is an opaque virtual path, never a real filesystem path.
 * `message` keeps the underlying error text, which may include a filesystem path.
 */
export interface ParsedMirrorDiagnostic {
	readonly code: ParsedMirrorDiagnosticCode;
	readonly severity: "info" | "warning";
	readonly message: string;
	readonly source: string;
	readonly reason?: string;
}

export interface ParsedMirrorSyncResult {
	readonly scanned: number;
	readonly written: number;
	readonly deleted: number;
	readonly skipped: number;
	readonly indexPath: string;
	readonly diagnostics: readonly ParsedMirrorDiagnostic[];
}

/**
 * One batch of the source listing, parsed and committed to the mirror before
 * {@link ParsedMirrorSyncOptions.onBatch} runs. The last batch is the only one
 * whose run reflects deletions of genuinely-removed sources.
 */
export interface ParsedMirrorBatch {
	/** 1-based index of this batch among the batches handed to `onBatch`. */
	readonly index: number;
	/** Virtual paths the refresh attempted in this batch. */
	readonly virtualPaths: readonly string[];
	/** The last batch: genuine deletions have by now been applied to the mirror. */
	readonly final: boolean;
}

/**
 * What {@link ParsedMirrorSyncOptions.onBatch} asks the refresh to do next.
 * A thrown error aborts the refresh; `stop` ends the loop after this batch, so a
 * systemic index failure never reads sources it knows it cannot index.
 */
export interface ParsedMirrorBatchOutcome {
	readonly stop?: boolean;
}

interface CurrentEntry {
	readonly virtualPath: string;
	readonly sourcePath: string;
	readonly sizeBytes: number;
	readonly mtimeNs: number;
	readonly sourceVersion: string;
	readonly statIdentity: string;
	/** Same as {@link statIdentity} without ctime; see {@link contentIdentity}. */
	readonly contentIdentity: string;
}

const PARSER_FAILURE_MESSAGE = "The registered parser failed on this file; it was skipped during indexing.";
const PARSER_CRASH_MESSAGE = "The registered parser crashed unexpectedly on this file; it was skipped during indexing.";

/** Default retries for a transient per-file I/O error. Mirrors the `refresh.transientRetries` config default. */
export const DEFAULT_TRANSIENT_RETRIES = 3;
const DEFAULT_TRANSIENT_BACKOFF_MS = 50;

/** Errors that usually clear on their own: descriptor exhaustion, busy files, flaky disks and mounts. */
const TRANSIENT_ERROR_CODES: Record<string, true> = { EMFILE: true, EBUSY: true, EIO: true, ETIMEDOUT: true };

/** Write errors that mean the workspace itself is unusable, not that one file is bad. */
const WORKSPACE_ERROR_CODES: Record<string, true> = {
	ENOSPC: true,
	EDQUOT: true,
	EACCES: true,
	EPERM: true,
	EROFS: true,
};

/**
 * A failure that makes continuing the refresh pointless: the workspace volume is full or the
 * workspace is not writable. Per-file failures never use this class.
 */
export class MirrorWorkspaceError extends Error {
	readonly code: string | undefined;

	constructor(workspace: string, cause: unknown) {
		const code = errorCode(cause);
		const detail = cause instanceof Error ? cause.message : String(cause);
		super(
			`Refresh aborted: workspace ${workspace} is not writable${code === undefined ? "" : ` (${code})`}: ${detail}`,
		);
		this.name = "MirrorWorkspaceError";
		this.code = code;
		this.cause = cause;
	}
}

function errorCode(error: unknown): string | undefined {
	if (!(error instanceof Error)) return undefined;
	const code = (error as NodeJS.ErrnoException).code;
	return typeof code === "string" ? code : undefined;
}

/** Run `operation`, retrying transient I/O errors up to `retries` times with doubling backoff. */
async function withTransientRetry<T>(operation: () => T | Promise<T>, retries: number, backoffMs: number): Promise<T> {
	for (let attempt = 0; ; attempt += 1) {
		try {
			return await operation();
		} catch (error) {
			const code = errorCode(error);
			if (attempt >= retries || code === undefined || !Object.hasOwn(TRANSIENT_ERROR_CODES, code)) throw error;
			if (backoffMs > 0) await sleep(backoffMs * 2 ** attempt);
		}
	}
}

const STANDALONE_OCR_IMAGE_EXTENSIONS: ReadonlySet<string> = new Set(KORDOC_IMAGE_EXTENSIONS);

function effectiveParserOptions(options: ParsedMirrorSyncOptions): DefaultParserRegistryOptions {
	const base = options.parserOptions ?? {};
	// When opt-in Stage-2 visual parsing is active with the default registry, claim standalone images with
	// ImageMetadataParser (unless eager Stage-1 OCR is already enabled or images were explicitly turned off)
	// so standalone images enter the mirror index and get routed through the vision gate.
	// Keep parseFingerprint unchanged when the caller supplied a custom registry (or didn't set parserOptions)
	// by only enabling `images` on the default registry construction rather than mutating unrelated base fingerprints.
	if (
		options.registry === undefined &&
		options.visualParse !== undefined &&
		base.images === undefined &&
		base.ocr?.enabled !== true
	) {
		return { ...base, images: true };
	}
	return base;
}

export async function syncParsedMirrors(options: ParsedMirrorSyncOptions): Promise<ParsedMirrorSyncResult> {
	if (options.parserOptions !== undefined) validateIsolationOptions(options.parserOptions);
	if (options.signal?.aborted) throw abortReason(options.signal);
	const resolvedParserOptions = effectiveParserOptions(options);
	const effectiveOptions: ParsedMirrorSyncOptions =
		resolvedParserOptions === options.parserOptions ? options : { ...options, parserOptions: resolvedParserOptions };
	const registry = effectiveOptions.registry ?? createDefaultParserRegistry(effectiveOptions.parserOptions);
	// Worker isolation applies to the default registry only: an injected registry or a function-valued
	// parser option cannot cross the thread boundary, so those parse in-process.
	const workerOptions =
		effectiveOptions.registry === undefined ? workerParserOptions(effectiveOptions.parserOptions ?? {}) : undefined;
	const isolated =
		workerOptions === undefined
			? undefined
			: new IsolatedParseRunner({
					parserOptions: workerOptions,
					fileTimeoutMs: effectiveOptions.parserOptions?.fileTimeoutMs,
					maxHeapMb: effectiveOptions.parserOptions?.maxHeapMb,
				});
	try {
		return await syncWithRegistry(effectiveOptions, registry, isolated);
	} finally {
		await isolated?.close();
	}
}

function parseFingerprint(options: ParsedMirrorSyncOptions): string {
	const stable = (value: unknown): unknown => {
		if (typeof value === "function") return String(value);
		if (Array.isArray(value)) return value.map(stable);
		if (value !== null && typeof value === "object") {
			return Object.fromEntries(
				Object.entries(value)
					.sort(([a], [b]) => a.localeCompare(b))
					.map(([key, item]) => [key, stable(item)]),
			);
		}
		return value;
	};
	return createHash("sha256")
		.update(JSON.stringify(stable({ format: 1, parser: outputParserOptions(options.parserOptions) })))
		.digest("hex");
}

function outputParserOptions(options: DefaultParserRegistryOptions = {}): unknown {
	const { fileTimeoutMs: _timeout, maxHeapMb: _heap, images: _images, ocr, ...parser } = options;
	return { ...parser, ...(ocr === undefined ? {} : { ocr: { enabled: ocr.enabled } }) };
}

function retryFingerprint(options: ParsedMirrorSyncOptions, fingerprint: string): string {
	const parser = options.parserOptions;
	return createHash("sha256")
		.update(
			JSON.stringify({
				fingerprint,
				fileTimeoutMs: parser?.fileTimeoutMs,
				maxHeapMb: parser?.maxHeapMb,
				ocrTimeoutMs: parser?.ocr?.timeoutMs,
				ocrCachePath: parser?.ocr?.cachePath,
			}),
		)
		.digest("hex");
}

function sourceVersion(info: { size: bigint; mtimeNs: bigint }): string {
	return `${info.size}:${info.mtimeNs}`;
}

/** Strong observation within this run; remounts and metadata edits are not content revisions. */
function statIdentity(info: BigIntStats): string {
	return [info.size, info.mtimeNs, info.ctimeNs, info.ino, info.dev].join(":");
}

/**
 * Identity of a placeholder's content across the download that reading it causes. Measured on macOS 26 with
 * iCloud Drive, Google Drive, and OneDrive: hydrating a file moves ctime every time, and the first hydrate of
 * a file can also shift mtime by tens of nanoseconds (size, inode and device stay put) because the provider
 * rounds the timestamp to the precision the cloud keeps. So ctime is left out and mtime is compared to the
 * second; a real edit changes size or the mtime second.
 */
function contentIdentity(info: BigIntStats): string {
	return [info.size, info.mtimeNs / 1_000_000_000n, info.ino, info.dev].join(":");
}

type SourceOmission = { reason: ParsedMirrorSkipReason; diagnostic?: Omit<ParsedMirrorDiagnostic, "source"> };

function sourcePlan(
	current: readonly CurrentEntry[],
	registry: ParserRegistry,
	options: ParsedMirrorSyncOptions,
	recordedDuplicateSources?: ReadonlySet<string>,
): {
	versions: Map<string, string>;
	omitted: Map<string, SourceOmission>;
} {
	const versions = new Map<string, string>();
	const omitted = new Map<string, SourceOmission>();
	for (const entry of current) {
		const parser = registry.getForVirtualPath(entry.virtualPath);
		if (isPathExcluded(entry.sourcePath, options.userExcludedSourcePaths))
			omitted.set(entry.virtualPath, { reason: "user-excluded" });
		else if (options.excludeSourcePaths?.has(entry.sourcePath) || recordedDuplicateSources?.has(entry.virtualPath))
			omitted.set(entry.virtualPath, {
				reason: "duplicate-excluded",
				diagnostic: {
					code: "duplicate-excluded",
					severity: "info",
					message: "An older exact duplicate was excluded from indexing; the newest copy remains indexed.",
				},
			});
		else if (!parser || entry.sizeBytes > sourceByteLimit(entry.virtualPath, options))
			omitted.set(entry.virtualPath, {
				reason: "parser-skipped",
				...(parser
					? {
							diagnostic: {
								code: "parser-skipped",
								severity: "warning",
								message: "Source exceeds the configured max parse size and was skipped during indexing.",
							},
						}
					: {}),
			});
		versions.set(
			entry.virtualPath,
			JSON.stringify({
				virtualPath: entry.virtualPath,
				sourcePath: entry.sourcePath,
				parserName: parser?.name ?? "unsupported",
				parserVersion: parser?.version,
				sourceMtimeNs: entry.mtimeNs,
				sourceSizeBytes: entry.sizeBytes,
				sourceVersion: entry.sourceVersion,
				...(omitted.has(entry.virtualPath) ? { omission: omitted.get(entry.virtualPath)!.reason } : {}),
			}),
		);
	}
	return { versions, omitted };
}

async function syncWithRegistry(
	options: ParsedMirrorSyncOptions,
	registry: ParserRegistry,
	isolated: IsolatedParseRunner | undefined,
): Promise<ParsedMirrorSyncResult> {
	const listing = await listCurrentFiles(options.searchPaths, supportedExtensionSet(registry), walkLimits(options));
	const current = listing.entries;
	const binaryPath = await resolveMinSyncBinary({ root: options.root, binaryPath: options.minSyncBinaryPath });
	const previous = loadMirrorIndex(options.root, { minSyncBinaryPath: binaryPath });
	const diagnostics: ParsedMirrorDiagnostic[] = [...listing.diagnostics];
	const preservedPrefixes = [...listing.unreliablePrefixes];
	for (const unavailable of listing.unavailableRoots) {
		if (unavailable.reason === "empty" && (options.force === true || !hasIndexedUnder(previous, unavailable.prefix)))
			continue;
		preservedPrefixes.push(unavailable.prefix);
		diagnostics.push({
			code: "search-root-unavailable",
			severity: "warning",
			message: SEARCH_ROOT_UNAVAILABLE_MESSAGES[unavailable.reason],
			source: unavailable.prefix,
			reason: unavailable.reason,
		});
	}
	const transientRetries = Math.max(0, options.transientRetries ?? DEFAULT_TRANSIENT_RETRIES);
	const transientBackoffMs = options.transientRetryBackoffMs ?? DEFAULT_TRANSIENT_BACKOFF_MS;
	const gate = new CloudGate({
		probe: options.cloudProbe,
		maxFiles: options.cloudMaxFiles,
		maxBytes: options.cloudMaxBytes,
		evictAfterParse: options.cloudEvictAfterParse,
		evictRetries: options.cloudEvictRetries,
		evictBackoffMs: options.cloudEvictBackoffMs,
		sleep: options.cloudSleep,
	});
	const fingerprint = parseFingerprint(options);
	const failureFingerprint = retryFingerprint(options, fingerprint);
	// Cloud and network roots are read only when this refresh is asked to fingerprint: listing them touches the
	// filesystem, and with no roots there is nothing to fingerprint (stored entries are then left untouched,
	// never pruned away because a mount was momentarily absent).
	const cloudRoots =
		options.cloudFingerprints === undefined
			? []
			: ((await options.cloudProbe?.cloudRoots(options.searchPaths)) ?? []);
	const fingerprintCloud = options.cloudFingerprints !== undefined && cloudRoots.length > 0;
	const cloudFingerprintEntries: Record<string, CloudFingerprint> = fingerprintCloud
		? { ...loadCloudFingerprints(options.root).entries }
		: {};
	// A walked path is compared in the canonical space of the roots: macOS reports a mount point at its real path
	// (`/private/var/…` for a mount made at `/var/…`), so both the search root's own symlinks and the roots
	// themselves are resolved before the prefix test.
	const toCanonical = canonicalPathMapper(options.searchPaths);
	const cloudRootPaths = cloudRoots.map((root) => canonicalPath(root.path));
	const cloudFilePaths = new Set(
		cloudRoots.length === 0
			? []
			: current
					.filter((entry) =>
						cloudRootPaths.some((rootPath) => isPathInside(toCanonical(entry.sourcePath), rootPath)),
					)
					.map((entry) => entry.sourcePath),
	);
	let cloudFingerprintsDirty = false;
	const { versions, omitted } = sourcePlan(current, registry, options);
	const currentPaths = new Set(current.map((entry) => entry.virtualPath));
	const pathsByKey = new Map([...currentPaths, ...(previous.known ?? [])].map((path) => [mirrorStageKey(path), path]));
	const staleCandidates = new Set(
		Object.keys(previous.entries).filter(
			(path) =>
				!currentPaths.has(path) &&
				!preservedPrefixes.some((prefix) => path === prefix || path.startsWith(`${prefix}/`)),
		),
	);
	const indexedCount = Object.keys(previous.entries).length;
	const maxDeleteRatio = options.maxDeleteRatio ?? DEFAULT_MAX_DELETE_RATIO;
	const massDelete =
		options.force !== true &&
		staleCandidates.size > MASS_DELETE_FLOOR &&
		staleCandidates.size / indexedCount > maxDeleteRatio;
	if (massDelete)
		diagnostics.push({
			code: "mass-delete-suppressed",
			severity: "warning",
			message: `This refresh would remove ${staleCandidates.size} of ${indexedCount} indexed documents, more than the allowed ${Math.round(maxDeleteRatio * 100)}%; their mirrors were kept. If the sources are really gone, run a forced refresh.`,
			source: "parsed-mirror",
		});
	const unknown = new Set<string>();
	for (const path of previous.known ?? []) {
		if (
			!currentPaths.has(path) &&
			((massDelete && staleCandidates.has(path)) ||
				preservedPrefixes.some((prefix) => path === prefix || path.startsWith(`${prefix}/`)))
		)
			unknown.add(mirrorStageKey(path));
	}
	const session = new MinSyncStageSession(
		binaryPath,
		join(parsedMirrorRoot(options.root), "stage"),
		options.root,
		options.signal,
	);
	let written = 0;
	let deleted = 0;
	let skipped = 0;
	const skipFile = async (
		entry: CurrentEntry,
		diagnostic: Omit<ParsedMirrorDiagnostic, "source">,
		reason?: ParsedMirrorSkipReason,
	): Promise<void> => {
		if (previous.entries[entry.virtualPath]) deleted += 1;
		skipped += 1;
		diagnostics.push({ ...diagnostic, source: entry.virtualPath });
		removeVisualMirror(options.root, entry.virtualPath);
		if (reason === "parser-skipped")
			await session.skip(mirrorStageKey(entry.virtualPath), versions.get(entry.virtualPath)!, reason);
		else
			await session.fail(mirrorStageKey(entry.virtualPath), versions.get(entry.virtualPath)!, diagnostic.code, {
				defer: reason === "parser-failed" || reason === "source-unreadable",
				discard_output: true,
			});
	};
	try {
		const plan = await session.open({
			stage: "parse",
			source_id: "autorag-parsed-mirror",
			fingerprint,
			retry_fingerprint: failureFingerprint,
			retry_failed: options.retrySkipped === true,
			output_root: join(parsedMirrorRoot(options.root), "files"),
			items: [...versions].map(([path, version]) => ({ key: mirrorStageKey(path), version })),
			unknown: [...unknown],
			full: options.force === true,
		});
		const pending = new Set(
			plan.decisions
				.filter((decision) => decision.action === "process" || decision.action === "retry")
				.map((decision) => decision.key),
		);
		const deferred = new Map(
			plan.decisions.filter((decision) => decision.deferred === true).map((decision) => [decision.key, decision]),
		);
		const applyDeleteDecisions = async (): Promise<void> => {
			for (const decision of plan.decisions) {
				if (decision.action !== "delete") continue;
				const path = pathsByKey.get(decision.key);
				await session.delete(decision.key);
				if (path === undefined) continue;
				writePagesSidecar(parsedOutputPath(options.root, path), "", undefined);
				removeVisualMirror(options.root, path);
				if (previous.entries[path]) deleted += 1;
				if (!currentPaths.has(path))
					diagnostics.push({
						code: "deleted-mirror",
						severity: "info",
						message: "A previously indexed document is gone; its parsed mirror was removed.",
						source: path,
					});
			}
		};
		// A batch caller stages and syncs after every batch, so genuine deletions
		// wait for the final batch: an earlier staging pass would otherwise drop a
		// removed source from the index before the rest of the listing was read.
		const deferDeletions = options.onBatch !== undefined;
		const batchSize = Math.max(1, Math.floor(options.batchSize ?? DEFAULT_MIRROR_BATCH_SIZE));
		let batchIndex = 0;
		let batchStopped = false;
		const runBatch = async (virtualPaths: readonly string[], final: boolean): Promise<void> => {
			if (options.onBatch === undefined) return;
			batchIndex += 1;
			const outcome = await options.onBatch({ index: batchIndex, virtualPaths, final });
			if (outcome?.stop === true) batchStopped = true;
		};
		const needsVisualEnrichment = (entry: CurrentEntry): boolean =>
			options.visualParse !== undefined &&
			!omitted.has(entry.virtualPath) &&
			!deferred.has(mirrorStageKey(entry.virtualPath)) &&
			(options.force === true ||
				!isVisualMirrorUpToDate(options.root, entry.virtualPath, entry.sourceVersion, options.visualParse));
		if (!deferDeletions) await applyDeleteDecisions();
		await gate.classify(
			current
				.filter((entry) => pending.has(mirrorStageKey(entry.virtualPath)) || needsVisualEnrichment(entry))
				.map((entry) => entry.sourcePath),
		);
		let batchStart = 0;
		const visualSharedLimiters =
			options.visualParse !== undefined ? createVisualMirrorSharedLimiters(options.visualParse) : undefined;
		const visualFileLimiter =
			options.visualParse !== undefined
				? new AsyncSemaphore(
						Math.max(1, Math.floor(options.visualParse.fileConcurrency ?? DEFAULT_VISUAL_FILE_CONCURRENCY)),
					)
				: undefined;
		for (;;) {
			const batchLimit = Math.min(batchStart + batchSize, current.length);
			// Ends early, before the placeholder that would exceed this batch's download budget.
			let batchEnd = batchLimit;
			const changedBefore = written + deleted;
			const batchVisualJobs: Promise<void>[] = [];
			gate.startBatch();
			for (let position = batchStart; position < batchLimit; position += 1) {
				const entry = current[position];
				options.onProgress?.({
					processed: position,
					total: current.length,
					written,
					deleted,
					skipped,
					currentVirtualPath: entry.virtualPath,
				});
				if (options.signal?.aborted) throw abortReason(options.signal);
				const omission = omitted.get(entry.virtualPath);
				if (omission !== undefined) {
					if (pending.has(mirrorStageKey(entry.virtualPath))) {
						if (previous.entries[entry.virtualPath]) deleted += 1;
						removeVisualMirror(options.root, entry.virtualPath);
						await session.skip(
							mirrorStageKey(entry.virtualPath),
							versions.get(entry.virtualPath)!,
							omission.reason,
						);
					}
					skipped += 1;
					if (omission.diagnostic) diagnostics.push({ ...omission.diagnostic, source: entry.virtualPath });
					continue;
				}
				const deferredFailure = deferred.get(mirrorStageKey(entry.virtualPath));
				if (deferredFailure !== undefined) {
					skipped += 1;
					const code = deferredFailure.error === "source-unreadable" ? "source-unreadable" : "parser-failed";
					diagnostics.push({
						code,
						severity: "warning",
						source: entry.virtualPath,
						message:
							code === "parser-failed"
								? PARSER_FAILURE_MESSAGE
								: "The source could not be read; retry is deferred until the source or settings change, or an explicit retry is requested.",
					});
					continue;
				}
				const parser = registry.getForVirtualPath(entry.virtualPath)!;
				const outputPath = parsedOutputPath(options.root, entry.virtualPath);
				const basePending = pending.has(mirrorStageKey(entry.virtualPath));
				const visualPending = !basePending && needsVisualEnrichment(entry);
				const cloudDecision =
					basePending || visualPending
						? await gate.decide(entry.sourcePath, entry.sizeBytes, dirname(entry.sourcePath))
						: ({ kind: "local" } as const);
				if (cloudDecision.kind === "skip") {
					skipped += 1;
					diagnostics.push({
						code: "cloud-placeholder-skipped",
						severity: "info",
						message: `The file is not downloaded and its provider has no verified release path, so it was not read; its last indexed copy was kept. Make it available offline to index it.`,
						source: entry.virtualPath,
						...(cloudDecision.provider === undefined ? {} : { reason: cloudDecision.provider }),
					});
					continue;
				}
				if (cloudDecision.kind === "next-batch") {
					batchEnd = position;
					break;
				}
				if (pending.has(mirrorStageKey(entry.virtualPath))) {
					// A large source is read by the parser (in its worker), never here: holding it and copying it
					// across the thread boundary costs about its size again at the refresh's peak.
					const byPath = entry.sizeBytes > (options.largeSourceBytes ?? DEFAULT_LARGE_SOURCE_BYTES);
					let bytes: Uint8Array | undefined;
					try {
						if (!byPath)
							bytes = await withTransientRetry(
								() => readFile(entry.sourcePath),
								transientRetries,
								transientBackoffMs,
							);
					} catch (error) {
						const failure = sourceReadFailure(error);
						await skipFile(
							entry,
							failure,
							failure.code === "source-unreadable" ? "source-unreadable" : undefined,
						);
						continue;
					}
					const tooSmallImage =
						parser.name === "kordoc" && bytes !== undefined
							? standaloneImageTooSmallMessage(entry.virtualPath, bytes)
							: undefined;
					if (tooSmallImage !== undefined) {
						await skipFile(
							entry,
							{ code: "parser-skipped", severity: "warning", message: tooSmallImage },
							"parser-skipped",
						);
						continue;
					}
					let parsed: ParseOutput;
					try {
						const useWorker = isolated !== undefined && ISOLATED_PARSER_NAMES.has(parser.name);
						if (bytes === undefined) {
							const input = { virtualPath: entry.virtualPath, sourcePath: entry.sourcePath };
							parsed = useWorker
								? await isolated.parseFile(parser.name, input, options.signal)
								: await parser.parseFile(input);
						} else {
							const input = { virtualPath: entry.virtualPath, sourcePath: entry.sourcePath, bytes };
							parsed = useWorker
								? await isolated.parse(parser.name, input, options.signal)
								: await parser.parse(input);
						}
					} catch (error) {
						if (options.signal?.aborted) throw abortReason(options.signal);
						if (error instanceof ParseError)
							await skipFile(
								entry,
								{
									code: "parser-failed",
									severity: "warning",
									message:
										error.cause instanceof ParseIsolationError
											? `${PARSER_FAILURE_MESSAGE} ${error.cause.message}.`
											: PARSER_FAILURE_MESSAGE,
								},
								"parser-failed",
							);
						else
							await skipFile(entry, {
								code: "parser-crashed",
								severity: "warning",
								message: PARSER_CRASH_MESSAGE,
								...(error instanceof Error ? { reason: error.name } : {}),
							});
						continue;
					}
					let info: BigIntStats;
					try {
						info = await stat(entry.sourcePath, { bigint: true });
					} catch (error) {
						await skipFile(entry, sourceReadFailure(error));
						continue;
					}
					const unchanged =
						cloudDecision.kind === "download"
							? contentIdentity(info) === entry.contentIdentity
							: statIdentity(info) === entry.statIdentity;
					if (!unchanged) {
						skipped += 1;
						diagnostics.push({
							code: "source-changed",
							severity: "warning",
							message:
								"The source changed while parsing; its last good mirror was kept and it will be retried on the next refresh.",
							source: entry.virtualPath,
						});
						await session.fail(
							mirrorStageKey(entry.virtualPath),
							versions.get(entry.virtualPath)!,
							"source-changed",
						);
						continue;
					}
					const markdown = normalizeMarkdown(parsed.markdown);
					try {
						await withTransientRetry(
							() => writeFileAtomic(outputPath, markdown),
							transientRetries,
							transientBackoffMs,
						);
					} catch (error) {
						const code = errorCode(error);
						if (code !== undefined && Object.hasOwn(WORKSPACE_ERROR_CODES, code))
							throw new MirrorWorkspaceError(options.root, error);
						await skipFile(entry, {
							code: "mirror-write-failed",
							severity: "warning",
							message: error instanceof Error ? error.message : String(error),
							...(code !== undefined ? { reason: code } : {}),
						});
						continue;
					}
					try {
						writePagesSidecar(outputPath, markdown, parsed.pages);
					} catch (error) {
						// Pages are an addition to the text: losing them leaves line locations intact, so the file
						// stays indexed, but the loss is reported rather than hidden.
						diagnostics.push({
							code: "mirror-write-failed",
							severity: "warning",
							message: `The page index could not be saved, so evidence from this document names no page: ${error instanceof Error ? error.message : String(error)}`,
							source: entry.virtualPath,
						});
					}
					await session.commit(mirrorStageKey(entry.virtualPath), versions.get(entry.virtualPath)!, {
						path: basename(outputPath),
						size: Buffer.byteLength(markdown),
					});
					for (const diagnostic of parsed.diagnostics ?? [])
						diagnostics.push({ ...diagnostic, source: entry.virtualPath });
					written += 1;
					if (fingerprintCloud && cloudFilePaths.has(entry.sourcePath)) {
						const existing = cloudFingerprintEntries[entry.sourcePath];
						// An unchanged file keeps its stored fingerprint without being read; a new or changed one is
						// fingerprinted now, while it is on disk, before the release below drops the local copy.
						if (existing === undefined || existing.sourceVersion !== entry.sourceVersion) {
							try {
								const fingerprintResult = await fingerprintWithDupey(
									entry.sourcePath,
									options.cloudFingerprints?.dupey ?? {},
								);
								cloudFingerprintEntries[entry.sourcePath] = {
									sourceVersion: entry.sourceVersion,
									exact: fingerprintResult.exact,
									modified: fingerprintResult.modified,
									revision: fingerprintResult.revision,
								};
								cloudFingerprintsDirty = true;
							} catch (error) {
								diagnostics.push({
									code: "cloud-fingerprint-failed",
									severity: "warning",
									message: `The cloud or network file was indexed but its duplicate fingerprint could not be read, so it will not take part in exact-duplicate exclusion: ${error instanceof Error ? error.message : String(error)}`,
									source: entry.virtualPath,
								});
							}
						}
					}
					if (options.visualParse !== undefined) {
						const visualOptions = options.visualParse;
						const releaseAfter = cloudDecision.kind === "download" && gate.evictAfterParse;
						const runVisual = async (): Promise<void> => {
							try {
								const visualOutcome = await syncVisualMirrorForFile({
									root: options.root,
									virtualPath: entry.virtualPath,
									sourcePath: entry.sourcePath,
									sourceVersion: entry.sourceVersion,
									baseMirrorPath: outputPath,
									readBytes: async () => bytes ?? readFile(entry.sourcePath),
									options: visualOptions,
									sharedLimiters: visualSharedLimiters,
									force: options.force,
									signal: options.signal,
								});
								for (const visualDiag of visualOutcome.diagnostics) {
									diagnostics.push({
										code: visualDiag.code,
										severity: "warning",
										message: visualDiag.message,
										source: entry.virtualPath,
									});
								}
							} catch (error) {
								if (options.signal?.aborted) throw abortReason(options.signal);
								diagnostics.push({
									code: "visual-render-failed",
									severity: "warning",
									message: error instanceof Error ? error.message : String(error),
									source: entry.virtualPath,
								});
							} finally {
								if (releaseAfter) {
									const released = await gate.release(entry.sourcePath);
									if (!released.ok) {
										diagnostics.push({
											code: "cloud-evict-failed",
											severity: "warning",
											message: `The file was indexed but its local copy could not be released: ${released.message}`,
											source: entry.virtualPath,
										});
									}
								}
							}
						};
						batchVisualJobs.push(visualFileLimiter ? visualFileLimiter.run(runVisual) : runVisual());
					} else if (cloudDecision.kind === "download" && gate.evictAfterParse) {
						const released = await gate.release(entry.sourcePath);
						if (!released.ok) {
							diagnostics.push({
								code: "cloud-evict-failed",
								severity: "warning",
								message: `The file was indexed but its local copy could not be released: ${released.message}`,
								source: entry.virtualPath,
							});
						}
					}
				} else if (visualPending && options.visualParse !== undefined) {
					const visualOptions = options.visualParse;
					const releaseAfter = cloudDecision.kind === "download" && gate.evictAfterParse;
					const runVisual = async (): Promise<void> => {
						try {
							const visualOutcome = await syncVisualMirrorForFile({
								root: options.root,
								virtualPath: entry.virtualPath,
								sourcePath: entry.sourcePath,
								sourceVersion: entry.sourceVersion,
								baseMirrorPath: outputPath,
								readBytes: () =>
									withTransientRetry(() => readFile(entry.sourcePath), transientRetries, transientBackoffMs),
								options: visualOptions,
								sharedLimiters: visualSharedLimiters,
								force: options.force,
								signal: options.signal,
							});
							for (const visualDiag of visualOutcome.diagnostics) {
								diagnostics.push({
									code: visualDiag.code,
									severity: "warning",
									message: visualDiag.message,
									source: entry.virtualPath,
								});
							}
							if (visualOutcome.changed) written += 1;
						} catch (error) {
							if (options.signal?.aborted) throw abortReason(options.signal);
							diagnostics.push({
								code: "visual-render-failed",
								severity: "warning",
								message: error instanceof Error ? error.message : String(error),
								source: entry.virtualPath,
							});
						} finally {
							if (releaseAfter) {
								const released = await gate.release(entry.sourcePath);
								if (!released.ok) {
									diagnostics.push({
										code: "cloud-evict-failed",
										severity: "warning",
										message: `The file was visually indexed but its local copy could not be released: ${released.message}`,
										source: entry.virtualPath,
									});
								}
							}
						}
					};
					batchVisualJobs.push(visualFileLimiter ? visualFileLimiter.run(runVisual) : runVisual());
				}
			}
			if (batchVisualJobs.length > 0) await Promise.all(batchVisualJobs);
			const finalBatch = batchEnd >= current.length;
			if (finalBatch && deferDeletions) await applyDeleteDecisions();
			// A batch that changed no mirror output has nothing new to index; the
			// final batch always runs so a previous failed sync is retried.
			if (finalBatch || written + deleted !== changedBefore) {
				await runBatch(
					current.slice(batchStart, batchEnd).map((item) => item.virtualPath),
					finalBatch,
				);
			}
			if (finalBatch || batchStopped) break;
			batchStart = batchEnd;
		}
		await session.finish();
		if (fingerprintCloud) {
			// A cloud file that is gone drops its fingerprint; the rest keep theirs for the next refresh's
			// exact-duplicate exclusion. A store write failure never fails the refresh.
			for (const path of Object.keys(cloudFingerprintEntries)) {
				if (!cloudFilePaths.has(path)) {
					delete cloudFingerprintEntries[path];
					cloudFingerprintsDirty = true;
				}
			}
			if (cloudFingerprintsDirty) {
				try {
					saveCloudFingerprints(options.root, cloudFingerprintEntries);
				} catch (error) {
					diagnostics.push({
						code: "cloud-fingerprint-failed",
						severity: "warning",
						message: `The cloud duplicate fingerprints could not be saved: ${error instanceof Error ? error.message : String(error)}`,
						source: "parsed-mirror",
					});
				}
			}
		}
		options.onProgress?.({ processed: current.length, total: current.length, written, deleted, skipped });
		return {
			scanned: current.length,
			written,
			deleted,
			skipped,
			indexPath: join(parsedMirrorRoot(options.root), "stage"),
			diagnostics,
		};
	} catch (error) {
		throw options.signal?.aborted ? abortReason(options.signal) : error;
	} finally {
		await session.close();
	}
}

/**
 * Virtual paths the last refresh recorded as `duplicate-excluded` whose file is unchanged since
 * (same mtime and size). A changed copy is left out so the normal freshness check reports it.
 */
function recordedDuplicateSources(previous: ParsedMirrorIndex, current: readonly CurrentEntry[]): ReadonlySet<string> {
	const recorded = new Set<string>();
	for (const entry of current) {
		const skip = previous.skipped?.[entry.virtualPath];
		if (
			skip?.reason === "duplicate-excluded" &&
			skip.sourceMtimeNs === entry.mtimeNs &&
			skip.sourceSizeBytes === entry.sizeBytes
		)
			recorded.add(entry.virtualPath);
	}
	return recorded;
}

/** Ask MinSync's read-only plan which current source revisions still need work. */
export async function detectMirrorStaleness(options: ParsedMirrorSyncOptions): Promise<ParsedMirrorDiagnostic[]> {
	const resolvedParserOptions = effectiveParserOptions(options);
	const effectiveOptions: ParsedMirrorSyncOptions =
		resolvedParserOptions === options.parserOptions ? options : { ...options, parserOptions: resolvedParserOptions };
	const registry = effectiveOptions.registry ?? createDefaultParserRegistry(effectiveOptions.parserOptions);
	const current = (
		await listCurrentFiles(
			effectiveOptions.searchPaths,
			supportedExtensionSet(registry),
			walkLimits(effectiveOptions),
		)
	).entries;
	if (current.length === 0) return [];
	const binaryPath = await resolveMinSyncBinary({
		root: effectiveOptions.root,
		binaryPath: effectiveOptions.minSyncBinaryPath,
		install: false,
	});
	const session = new MinSyncStageSession(
		binaryPath,
		join(parsedMirrorRoot(effectiveOptions.root), "stage"),
		effectiveOptions.root,
		effectiveOptions.signal,
	);
	try {
		const previous = mirrorIndexFromStage(
			effectiveOptions.root,
			await session.inspect({
				stage: "parse",
				source_id: "autorag-parsed-mirror",
				output_root: join(parsedMirrorRoot(effectiveOptions.root), "files"),
			}),
		);
		const recordedDuplicates = effectiveOptions.reuseRecordedDuplicateExclusions
			? recordedDuplicateSources(previous, current)
			: undefined;
		const { versions, omitted } = sourcePlan(current, registry, effectiveOptions, recordedDuplicates);
		const fingerprint = parseFingerprint(effectiveOptions);
		const plan = await session.plan({
			stage: "parse",
			source_id: "autorag-parsed-mirror",
			fingerprint,
			retry_fingerprint: retryFingerprint(effectiveOptions, fingerprint),
			output_root: join(parsedMirrorRoot(effectiveOptions.root), "files"),
			items: [...versions].map(([path, version]) => ({ key: mirrorStageKey(path), version })),
		});
		const work = new Set(
			plan.decisions
				.filter(
					(decision) =>
						decision.action === "process" ||
						decision.action === "retry" ||
						(decision.deferred && decision.error === "source-unreadable"),
				)
				.map((decision) => decision.key),
		);
		const diagnostics: ParsedMirrorDiagnostic[] = [];
		for (const entry of current) {
			const baseWork = work.has(mirrorStageKey(entry.virtualPath));
			const prev = previous.entries[entry.virtualPath];
			const visualPending =
				options.visualParse !== undefined &&
				prev !== undefined &&
				!isVisualMirrorUpToDate(options.root, entry.virtualPath, entry.sourceVersion, options.visualParse);
			if (omitted.has(entry.virtualPath) || (!baseWork && !visualPending)) continue;
			const skip = previous.skipped?.[entry.virtualPath];
			const known =
				prev ?? (skip?.reason === "user-excluded" || skip?.reason === "source-unreadable" ? undefined : skip);
			const parser = registry.getForVirtualPath(entry.virtualPath)!;
			const parserChanged =
				prev !== undefined &&
				(prev.parserName !== parser.name ||
					prev.parserVersion !== parser.version ||
					prev.parserFingerprint !== fingerprint);
			const reason =
				!baseWork && visualPending
					? "visual-parse-pending"
					: known === undefined
						? "source-added"
						: parserChanged
							? "parser-changed"
							: known.sourceMtimeNs !== entry.mtimeNs && known.sourceSizeBytes !== entry.sizeBytes
								? "mtime-and-size-changed"
								: known.sourceMtimeNs !== entry.mtimeNs
									? "mtime-changed"
									: known.sourceSizeBytes !== entry.sizeBytes
										? "size-changed"
										: "source-or-mirror-changed";
			diagnostics.push({
				code: "stale-index",
				severity: "warning",
				source: entry.virtualPath,
				reason,
				message: `Source ${entry.virtualPath} is ${reason.replaceAll("-", " ")} since the last refresh; indexes may be stale.`,
			});
		}
		return diagnostics;
	} finally {
		await session.close();
	}
}

function standaloneImageTooSmallMessage(virtualPath: string, bytes: Uint8Array): string | undefined {
	if (!STANDALONE_OCR_IMAGE_EXTENSIONS.has(normalizeExtension(extname(virtualPath)))) return undefined;
	return ocrImageTooSmallMessage(bytes);
}

/** Map any per-file read error to a diagnostic; unknown errors become `source-read-failed`. */
function sourceReadFailure(error: unknown): Omit<ParsedMirrorDiagnostic, "source"> {
	const code = errorCode(error);
	const message = error instanceof Error ? error.message : String(error);
	if (code === "ENOENT" || code === "ENOTDIR" || code === "EISDIR") {
		return { code: "source-vanished", severity: "info", message };
	}
	if (code === "EACCES" || code === "EPERM") {
		return { code: "source-unreadable", severity: "warning", message };
	}
	return { code: "source-read-failed", severity: "warning", message, ...(code !== undefined ? { reason: code } : {}) };
}

function supportedExtensionSet(registry: ParserRegistry): ReadonlySet<string> {
	const extensions = new Set<string>();
	for (const parser of registry.list()) {
		for (const extension of parser.extensions) {
			extensions.add(normalizeExtension(extension));
		}
	}
	return extensions;
}

function normalizeExtension(extension: string): string {
	const lower = extension.toLowerCase();
	return lower.startsWith(".") ? lower : `.${lower}`;
}

const matcherBySet = new WeakMap<ReadonlySet<string>, (path: string) => boolean>();

/** A path is excluded when it equals an excluded path, sits under one, or matches an excluded glob. */
export function isPathExcluded(sourcePath: string, excluded: ReadonlySet<string> | undefined): boolean {
	if (excluded === undefined || excluded.size === 0) return false;
	let matcher = matcherBySet.get(excluded);
	if (matcher === undefined) {
		matcher = createPathExclusionMatcher([...excluded]);
		matcherBySet.set(excluded, matcher);
	}
	return matcher(sourcePath);
}

type SearchRootUnavailableReason = "gone" | "not-a-directory" | "unreadable" | "empty";

const SEARCH_ROOT_UNAVAILABLE_MESSAGES: Readonly<Record<SearchRootUnavailableReason, string>> = {
	gone: "A search root no longer exists; its previously indexed documents were left untouched.",
	"not-a-directory": "A search root is no longer a directory; its previously indexed documents were left untouched.",
	unreadable:
		"A search root cannot be listed (unmounted, signed out, or permission denied); its previously indexed documents were left untouched.",
	empty: "A search root is empty although it previously held indexed documents; they were left untouched. If they were removed on purpose, run a forced refresh.",
};

interface UnavailableRoot {
	readonly prefix: string;
	readonly reason: SearchRootUnavailableReason;
}

interface WalkLimits {
	readonly maxScannedEntries: number;
	readonly maxDepth: number;
}

interface CurrentFileListing {
	readonly entries: CurrentEntry[];
	readonly diagnostics: ParsedMirrorDiagnostic[];
	/** Virtual prefixes the walk could not fully see; absence under them is not evidence of deletion. */
	readonly unreliablePrefixes: string[];
	/** Roots that were not walked because they were missing, unlistable, or empty. */
	readonly unavailableRoots: UnavailableRoot[];
}

interface WalkState {
	readonly sourceRoot: SourceRoot;
	readonly supportedExtensions: ReadonlySet<string>;
	readonly limits: WalkLimits;
	readonly listing: CurrentFileListing;
	readonly unreadableDirectories: Set<string>;
	readonly truncationReasons: Set<string>;
	visited: number;
	stopped: boolean;
}

function walkLimits(options: ParsedMirrorSyncOptions): WalkLimits {
	return {
		maxScannedEntries: options.maxScannedEntries ?? DEFAULT_MAX_SCANNED_ENTRIES,
		maxDepth: options.maxDepth ?? DEFAULT_MAX_WALK_DEPTH,
	};
}

function hasIndexedUnder(index: ParsedMirrorIndex, prefix: string): boolean {
	const inside = (virtualPath: string): boolean => virtualPath === prefix || virtualPath.startsWith(`${prefix}/`);
	return (index.known ?? []).some(inside);
}

function errnoCode(error: unknown): string | undefined {
	if (!(error instanceof Error)) return undefined;
	const code = (error as NodeJS.ErrnoException).code;
	return typeof code === "string" ? code : undefined;
}

/** Why a search root cannot be trusted as a listing, or `undefined` when it is a readable, non-empty directory. */
async function probeSearchRoot(rootPath: string): Promise<SearchRootUnavailableReason | undefined> {
	let isDirectory: boolean;
	try {
		isDirectory = (await stat(rootPath)).isDirectory();
	} catch (error) {
		const code = errnoCode(error);
		return code === "ENOENT" || code === "ENOTDIR" ? "gone" : "unreadable";
	}
	if (!isDirectory) return "not-a-directory";
	let dir: Dir;
	try {
		dir = await opendir(rootPath);
	} catch {
		return "unreadable";
	}
	try {
		return (await dir.read()) === null ? "empty" : undefined;
	} catch {
		return "unreadable";
	} finally {
		await dir.close().catch(() => undefined);
	}
}

async function listCurrentFiles(
	searchPaths: readonly string[],
	supportedExtensions: ReadonlySet<string>,
	limits: WalkLimits,
): Promise<CurrentFileListing> {
	const listing: CurrentFileListing = { entries: [], diagnostics: [], unreliablePrefixes: [], unavailableRoots: [] };
	for (const sourceRoot of planSourceRoots(searchPaths)) {
		const reason = await probeSearchRoot(sourceRoot.rootPath);
		if (reason !== undefined) {
			listing.unavailableRoots.push({ prefix: sourceRoot.prefix, reason });
			continue;
		}
		const state: WalkState = {
			sourceRoot,
			supportedExtensions,
			limits,
			listing,
			unreadableDirectories: new Set(),
			truncationReasons: new Set(),
			visited: 0,
			stopped: false,
		};
		await collectFiles(state, sourceRoot.rootPath, 0);
	}
	listing.entries.sort((a, b) => a.virtualPath.localeCompare(b.virtualPath));
	return listing;
}

function warnDirectoryUnreadable(state: WalkState, directory: string, code: string): void {
	if (state.unreadableDirectories.has(directory)) return;
	state.unreadableDirectories.add(directory);
	state.listing.diagnostics.push({
		code: "directory-unreadable",
		severity: "warning",
		message: `A directory could not be read (${code}); its previously indexed documents were left untouched.`,
		source: sourceIdentifier(state.sourceRoot, directory),
		reason: code,
	});
}

function warnWalkTruncated(state: WalkState, reason: "max-entries" | "max-depth"): void {
	if (state.truncationReasons.has(reason)) return;
	state.truncationReasons.add(reason);
	state.listing.diagnostics.push({
		code: "walk-truncated",
		severity: "warning",
		message:
			reason === "max-entries"
				? `A search root has more than ${state.limits.maxScannedEntries} entries; the walk stopped early and previously indexed documents it did not reach were left untouched.`
				: `A search root has directories nested deeper than ${state.limits.maxDepth} levels; documents below that depth were not scanned and previously indexed ones were left untouched.`,
		source: state.sourceRoot.prefix,
		reason,
	});
}

async function collectFiles(state: WalkState, directory: string, depth: number): Promise<void> {
	const { sourceRoot, listing } = state;
	let dir: Dir;
	try {
		dir = await opendir(directory);
	} catch (error) {
		const code = errnoCode(error);
		if (code === undefined) throw error;
		// A directory that vanished between listing and opening is genuinely gone.
		if (code === "ENOENT" || code === "ENOTDIR") return;
		listing.unreliablePrefixes.push(sourceIdentifier(sourceRoot, directory));
		warnDirectoryUnreadable(state, directory, code);
		return;
	}
	try {
		for await (const entry of dir) {
			if (state.visited >= state.limits.maxScannedEntries) {
				state.stopped = true;
				listing.unreliablePrefixes.push(sourceRoot.prefix);
				warnWalkTruncated(state, "max-entries");
				return;
			}
			state.visited += 1;
			if (SKIP_DIR_NAMES.has(entry.name)) continue;
			if (PRODUCT_ARTIFACT_FILE_NAMES.has(entry.name)) continue;
			const sourcePath = resolve(directory, entry.name);
			if (entry.isDirectory()) {
				if (depth + 1 > state.limits.maxDepth) {
					listing.unreliablePrefixes.push(sourceIdentifier(sourceRoot, sourcePath));
					warnWalkTruncated(state, "max-depth");
					continue;
				}
				await collectFiles(state, sourcePath, depth + 1);
				if (state.stopped) return;
				continue;
			}
			if (!entry.isFile()) continue;
			const extension = normalizeExtension(extname(entry.name));
			if (!state.supportedExtensions.has(extension)) continue;
			let fileStat: Awaited<ReturnType<typeof stat>>;
			try {
				fileStat = await stat(sourcePath, { bigint: true });
			} catch (error) {
				const code = errnoCode(error);
				if (code === undefined) throw error;
				if (code === "ENOENT" || code === "ENOTDIR") continue;
				// Present but unstat-able (for example a directory without search permission): keep its mirror.
				listing.unreliablePrefixes.push(sourceIdentifier(sourceRoot, sourcePath));
				warnDirectoryUnreadable(state, directory, code);
				continue;
			}
			listing.entries.push({
				virtualPath: sourceIdentifier(sourceRoot, sourcePath),
				sourcePath,
				sizeBytes: Number(fileStat.size),
				mtimeNs: Number(fileStat.mtimeNs),
				sourceVersion: sourceVersion(fileStat),
				statIdentity: statIdentity(fileStat),
				contentIdentity: contentIdentity(fileStat),
			});
		}
	} catch (error) {
		const code = errnoCode(error);
		if (code === undefined) throw error;
		listing.unreliablePrefixes.push(sourceIdentifier(sourceRoot, directory));
		warnDirectoryUnreadable(state, directory, code);
	}
}
