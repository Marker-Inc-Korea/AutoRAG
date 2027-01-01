import { createHash } from "node:crypto";
import { type BigIntStats, type Dir, existsSync } from "node:fs";
import { opendir, readFile, stat } from "node:fs/promises";
import { cpus, totalmem } from "node:os";
import { basename, dirname, extname, join, resolve } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import {
	canonicalTextSha256,
	type ExactDuplicateRecord,
	findByteExactDuplicates,
	saveExactDuplicateMap,
} from "../dupey/byte-exact.ts";
import { type DupeyCliOptions, fingerprintWithDupey } from "../dupey/cli.ts";
import {
	type CloudFileProbe,
	canonicalPath,
	canonicalPathMapper,
	isPathInside,
} from "../filesystem/cloud-placeholder.ts";
import { createDirectoryExclusionMatcher, createPathExclusionMatcher } from "../filesystem/path-exclusions.ts";
import { planSourceRoots, type SourceRoot, sourceIdentifier } from "../filesystem/source-paths.ts";
import { isSystemDirectoryToSkip } from "../filesystem/system-dirs.ts";
import { resolveMinSyncBinary } from "../minsync/binary.ts";
import { type MinSyncStageCommit, MinSyncStageSession } from "../minsync/stage.ts";
import { createDefaultParserRegistry, type DefaultParserRegistryOptions } from "../parser/defaults.ts";
import { ParseError, ParseIsolationError } from "../parser/errors.ts";
import {
	findDefaultParseWorkerUrl,
	IsolatedParseRunner,
	isolatedParserNames,
	ParseWorkerReadError,
	validateIsolationOptions,
	workerParserOptions,
} from "../parser/isolated.ts";
import { KORDOC_IMAGE_EXTENSIONS } from "../parser/kordoc.ts";
import { DEFAULT_MAX_MEDIA_BYTES } from "../parser/media-metadata.ts";
import { ocrImageTooSmallMessage } from "../parser/ocr-engines.ts";
import { extractPdfTextFallback, isPdfVirtualPath } from "../parser/pdf-fallback.ts";
import type { ParserRegistry } from "../parser/registry.ts";
import { normalizeMarkdown } from "../parser/text.ts";
import type { ParseOutput } from "../parser/types.ts";
import { redactSecrets, secretRedactionEnabled } from "../privacy/index.ts";
import { abortReason } from "../process/abort-reason.ts";
import { writeFileAtomic } from "./atomic-write.ts";
import { CloudGate } from "./cloud.ts";
import { type CloudFingerprint, loadCloudFingerprints, saveCloudFingerprints } from "./cloud-fingerprints.ts";
import { assertWorkspaceFreeDiskSpace } from "./disk-space.ts";
import {
	invalidateMirrorIndexCache,
	loadMirrorIndexAsync,
	mirrorIndexFromStage,
	mirrorStageKey,
	type ParsedMirrorEntry,
	type ParsedMirrorIndex,
	type ParsedMirrorSkipReason,
} from "./index-store.ts";
import { writePagesSidecar } from "./pages-sidecar.ts";
import { parsedMirrorRoot, parsedOutputPath } from "./paths.ts";
import {
	AsyncSemaphore,
	createVisualMirrorSharedLimiters,
	isVisualMirrorUpToDate,
	removeVisualMirror,
	resolveVisualMirrorConcurrencyDefaults,
	syncVisualMirrorForFile,
	type VisualMirrorSyncOptions,
} from "./visual-mirror.ts";

export const DEFAULT_MAX_SOURCE_BYTES = 50 * 1024 * 1024;

export const DEFAULT_MAX_DELETE_RATIO = 0.3;

const MASS_DELETE_FLOOR = 100;

export const DEFAULT_MAX_SCANNED_ENTRIES = 2_000_000;

export const DEFAULT_MAX_WALK_DEPTH = 64;

export const DEFAULT_MIRROR_BATCH_SIZE = 25;

export function resolveMirrorBatchSize(loopBatchIndex: number, explicitBatchSize?: number): number {
	if (explicitBatchSize !== undefined) return Math.max(1, Math.floor(explicitBatchSize));
	if (loopBatchIndex < 2) return DEFAULT_MIRROR_BATCH_SIZE;
	if (loopBatchIndex === 2) return 100;
	return 250;
}

const GIB = 1024 ** 3;

export function resolveDefaultParseConcurrency(
	totalMemoryBytes: number = totalmem(),
	cpuCount: number = cpus().length,
): number {
	if (totalMemoryBytes <= 8 * GIB || cpuCount <= 4) return 1;
	if (totalMemoryBytes <= 16 * GIB || cpuCount < 8) return 2;
	return Math.min(3, Math.max(2, Math.floor(cpuCount / 3)));
}

const PRODUCT_ARTIFACT_FILE_NAMES = new Set([".jikji_agent_map.md"]);

function isOfficeLockFile(name: string): boolean {
	return name.startsWith("~$");
}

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
	readonly minSyncBinaryPath?: string;
	readonly maxSourceBytes?: number;
	readonly maxMediaBytes?: number;
	readonly excludeSourcePaths?: ReadonlySet<string>;
	readonly singleParseExactDedup?: boolean;
	readonly reuseRecordedDuplicateExclusions?: boolean;
	readonly userExcludedSourcePaths?: ReadonlySet<string>;
	readonly retrySkipped?: boolean;
	readonly signal?: AbortSignal;
	readonly onProgress?: (progress: ParsedMirrorProgress) => void;
	readonly batchSize?: number;
	readonly commitInterval?: number;
	readonly parseConcurrency?: number;
	readonly onBatch?: (batch: ParsedMirrorBatch) => Promise<ParsedMirrorBatchOutcome | undefined>;
	readonly maxDeleteRatio?: number;
	readonly maxScannedEntries?: number;
	readonly maxDepth?: number;
	readonly transientRetries?: number;
	readonly transientRetryBackoffMs?: number;
	readonly cloudProbe?: CloudFileProbe;
	readonly cloudMaxFiles?: number;
	readonly cloudMaxBytes?: number;
	readonly cloudEvictAfterParse?: boolean;
	readonly cloudEvictRetries?: number;
	readonly cloudEvictBackoffMs?: number;
	readonly cloudSleep?: (ms: number) => Promise<void>;
	readonly cloudFingerprints?: CloudFingerprintSyncOptions;
	readonly visualParse?: VisualMirrorSyncOptions;
	readonly minFreeDiskBytes?: number;
}

export interface CloudFingerprintSyncOptions {
	readonly dupey?: DupeyCliOptions;
}

export interface ParsedMirrorProgress {
	readonly processed: number;
	readonly total: number;
	readonly written: number;
	readonly deleted: number;
	readonly skipped: number;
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
	| "duplicate-scan-failed"
	| "needs-ocr"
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
	| "visual-render-warning"
	| "visual-gate-failed"
	| "visual-extract-failed";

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

export interface ParsedMirrorBatch {
	readonly index: number;
	readonly virtualPaths: readonly string[];
	readonly final: boolean;
}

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
	readonly contentIdentity: string;
}

const PARSER_FAILURE_MESSAGE = "The registered parser failed on this file; it was skipped during indexing.";
const PARSER_CRASH_MESSAGE = "The registered parser crashed unexpectedly on this file; it was skipped during indexing.";

function needsOcrSkippedMessage(ocrEnabled: boolean): string {
	return ocrEnabled
		? "No text could be read from this document, so it was skipped instead of indexed empty."
		: "No text could be read from this document, so it was skipped instead of indexed empty. Scanned pages are read only when parserOptions.ocr.enabled is true.";
}

export const DEFAULT_TRANSIENT_RETRIES = 3;
const DEFAULT_TRANSIENT_BACKOFF_MS = 50;

const TRANSIENT_ERROR_CODES: Record<string, true> = { EMFILE: true, EBUSY: true, EIO: true, ETIMEDOUT: true };

const WORKSPACE_ERROR_CODES: Record<string, true> = {
	ENOSPC: true,
	EDQUOT: true,
	EACCES: true,
	EPERM: true,
	EROFS: true,
};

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
	const resolvedOptions = effectiveOptions.parserOptions ?? {};
	const workerUrl = effectiveOptions.registry === undefined ? findDefaultParseWorkerUrl() : undefined;
	const isolatedNames = isolatedParserNames(resolvedOptions);
	const isolated =
		workerUrl === undefined
			? undefined
			: new IsolatedParseRunner({
					parserOptions: workerParserOptions(resolvedOptions),
					fileTimeoutMs: effectiveOptions.parserOptions?.fileTimeoutMs,
					maxHeapMb: effectiveOptions.parserOptions?.maxHeapMb,
					workerUrl,
				});
	try {
		return await syncWithRegistry(effectiveOptions, registry, isolated, isolatedNames);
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
		.update(
			JSON.stringify(
				stable({
					format: 1,
					...(secretRedactionEnabled() ? { redact: true } : {}),
					parser: outputParserOptions(options.parserOptions),
				}),
			),
		)
		.digest("hex");
}

function outputKordocOptions(kordoc: DefaultParserRegistryOptions["kordoc"]): Record<string, unknown> | undefined {
	if (kordoc === undefined) return undefined;
	const { parse: _parse, ocr, ...rest } = kordoc;
	const normalized: Record<string, unknown> = { ...rest };
	if (ocr !== undefined) {
		normalized.ocr = typeof ocr === "function" ? "custom" : ocr;
	}
	return Object.keys(normalized).length === 0 ? undefined : normalized;
}

function outputParserOptions(options: DefaultParserRegistryOptions = {}): unknown {
	const {
		fileTimeoutMs: _timeout,
		maxHeapMb: _heap,
		images: _images,
		media: _media,
		audio: _audio,
		kordoc,
		ocr,
		...parser
	} = options;
	const normalizedKordoc = outputKordocOptions(kordoc);
	return {
		...parser,
		...(normalizedKordoc === undefined ? {} : { kordoc: normalizedKordoc }),
		...(ocr === undefined ? {} : { ocr: { enabled: ocr.enabled } }),
	};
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

function shouldPreserveAudioTranscription(
	entry: CurrentEntry,
	parserName: string | undefined,
	previousEntry: ParsedMirrorEntry | undefined,
	force: boolean | undefined,
	isOmitted: boolean,
): previousEntry is ParsedMirrorEntry {
	if (force === true || isOmitted || previousEntry === undefined) return false;
	if (parserName !== undefined && parserName !== "media-metadata") return false;
	return (
		previousEntry.parserName === "audio-transcription" &&
		previousEntry.sourcePath === entry.sourcePath &&
		previousEntry.sourceMtimeNs === entry.mtimeNs &&
		previousEntry.sourceSizeBytes === entry.sizeBytes &&
		previousEntry.sourceVersion === entry.sourceVersion &&
		existsSync(previousEntry.outputPath)
	);
}

function sourcePlan(
	current: readonly CurrentEntry[],
	registry: ParserRegistry,
	options: ParsedMirrorSyncOptions,
	recordedDuplicateSources?: ReadonlySet<string>,
	previousEntries?: Readonly<Record<string, ParsedMirrorEntry>>,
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
		else if (
			!parser ||
			entry.sizeBytes >
				(parser.readsBytes === false
					? (options.maxMediaBytes ?? DEFAULT_MAX_MEDIA_BYTES)
					: (options.maxSourceBytes ?? DEFAULT_MAX_SOURCE_BYTES))
		)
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
		const previousEntry = previousEntries?.[entry.virtualPath];
		const preserveAudio = shouldPreserveAudioTranscription(
			entry,
			parser?.name,
			previousEntry,
			options.force,
			omitted.has(entry.virtualPath),
		);
		versions.set(
			entry.virtualPath,
			JSON.stringify({
				virtualPath: entry.virtualPath,
				sourcePath: entry.sourcePath,
				parserName: preserveAudio ? previousEntry.parserName : (parser?.name ?? "unsupported"),
				parserVersion: preserveAudio ? previousEntry.parserVersion : parser?.version,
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
	isolatedNames: ReadonlySet<string>,
): Promise<ParsedMirrorSyncResult> {
	const listing = await listCurrentFiles(
		options.searchPaths,
		supportedExtensionSet(registry),
		walkLimits(options),
		options.userExcludedSourcePaths,
	);
	const current = listing.entries;
	const binaryPath = await resolveMinSyncBinary({ root: options.root, binaryPath: options.minSyncBinaryPath });
	const previous = await loadMirrorIndexAsync(options.root, { minSyncBinaryPath: binaryPath });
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
	const cloudRoots =
		options.cloudFingerprints === undefined
			? []
			: ((await options.cloudProbe?.cloudRoots(options.searchPaths)) ?? []);
	const fingerprintCloud = options.cloudFingerprints !== undefined && cloudRoots.length > 0;
	const cloudFingerprintEntries: Record<string, CloudFingerprint> = fingerprintCloud
		? { ...loadCloudFingerprints(options.root).entries }
		: {};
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
	const exactDuplicateRecords: ExactDuplicateRecord[] = [];
	const effectiveExcludeSourcePaths = new Set<string>(options.excludeSourcePaths ?? []);
	if (options.singleParseExactDedup === true) {
		const userExcludedMatcher = createPathExclusionMatcher([...(options.userExcludedSourcePaths ?? [])]);
		const byteCandidates = current
			.filter((entry) => !cloudFilePaths.has(entry.sourcePath) && !userExcludedMatcher(entry.sourcePath))
			.map((entry) => ({
				sourcePath: entry.sourcePath,
				sizeBytes: entry.sizeBytes,
				mtimeMs: entry.mtimeNs / 1_000_000,
			}));
		const byteDedup = await findByteExactDuplicates(byteCandidates);
		for (const dupPath of byteDedup.excluded) effectiveExcludeSourcePaths.add(dupPath);
		exactDuplicateRecords.push(...byteDedup.records);
	}
	const effectiveOptions =
		options.singleParseExactDedup === true
			? { ...options, excludeSourcePaths: effectiveExcludeSourcePaths }
			: options;
	const seenTextHashes = new Map<string, string>();
	const { versions, omitted } = sourcePlan(current, registry, effectiveOptions, undefined, previous.entries);
	const currentPaths = new Set(current.map((entry) => entry.virtualPath));
	const pathsByKey = new Map([...currentPaths, ...(previous.known ?? [])].map((path) => [mirrorStageKey(path), path]));
	const staleCandidates = new Set(
		Object.keys(previous.entries).filter((path) => {
			if (currentPaths.has(path)) return false;
			if (preservedPrefixes.some((prefix) => path === prefix || path.startsWith(`${prefix}/`))) return false;
			const prevEntry = previous.entries[path];
			if (prevEntry !== undefined && isPathExcluded(prevEntry.sourcePath, options.userExcludedSourcePaths)) {
				return false;
			}
			return true;
		}),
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
			message: `This refresh would remove ${staleCandidates.size} of ${indexedCount} indexed documents, more than the allowed ${Math.round(maxDeleteRatio * 100)}%; their mirrors were kept. If the sources are really gone, or their search root was removed from the config, set refresh.maxDeleteRatio to 1 for one refresh: it deletes them and re-parses only changed documents. A forced refresh also deletes them, but it re-parses and re-embeds every document.`,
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
	const commits: MinSyncStageCommit[] = [];
	const flushCommits = async (): Promise<void> => {
		if (commits.length === 0) return;
		await session.commitMany(commits.splice(0));
	};
	const skipFile = async (
		entry: CurrentEntry,
		diagnostic: Omit<ParsedMirrorDiagnostic, "source">,
		reason?: ParsedMirrorSkipReason,
	): Promise<void> => {
		await flushCommits();
		const preserveExistingMirror = diagnostic.code === "source-read-failed";
		if (!preserveExistingMirror && previous.entries[entry.virtualPath]) deleted += 1;
		skipped += 1;
		diagnostics.push({ ...diagnostic, source: entry.virtualPath });
		if (!preserveExistingMirror) removeVisualMirror(options.root, entry.virtualPath);
		if (reason === "parser-skipped")
			await session.skip(mirrorStageKey(entry.virtualPath), versions.get(entry.virtualPath)!, reason);
		else {
			const stageError =
				diagnostic.code === "source-read-failed" && diagnostic.reason
					? `${diagnostic.code}:${diagnostic.reason}`
					: diagnostic.code;
			await session.fail(mirrorStageKey(entry.virtualPath), versions.get(entry.virtualPath)!, stageError, {
				defer: reason === "parser-failed" || reason === "source-unreadable",
				discard_output: !preserveExistingMirror,
			});
		}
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
		if (options.force === true || options.retrySkipped === true) {
			for (const entry of current) {
				if (!omitted.has(entry.virtualPath) && previous.skipped?.[entry.virtualPath]?.reason === "needs-ocr") {
					pending.add(mirrorStageKey(entry.virtualPath));
				}
			}
		}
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
		const deferDeletions = options.onBatch !== undefined;
		const explicitBatchSize = options.batchSize;
		const parseConcurrency = Math.max(
			1,
			Math.floor(
				options.parseConcurrency ??
					((isolated === undefined || !isolatedNames.has("kordoc")) && options.registry === undefined
						? resolveDefaultParseConcurrency()
						: 1),
			),
		);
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
		const defaultVisualFileConcurrency = resolveVisualMirrorConcurrencyDefaults().file;
		const visualFileLimiter =
			options.visualParse !== undefined
				? new AsyncSemaphore(
						Math.max(1, Math.floor(options.visualParse.fileConcurrency ?? defaultVisualFileConcurrency)),
					)
				: undefined;
		const WORKER_DIRECT_READ_MIN_BYTES = 1024 * 1024;
		const ensureFreeDiskSpace = async (): Promise<void> => {
			try {
				await assertWorkspaceFreeDiskSpace(options.root, options.minFreeDiskBytes);
			} catch (error) {
				throw new MirrorWorkspaceError(options.root, error);
			}
		};
		if (pending.size > 0) await ensureFreeDiskSpace();
		type PrefetchedEntryOutcome =
			| { readonly kind: "read-error"; readonly error: unknown }
			| { readonly kind: "too-small-image"; readonly message: string }
			| { readonly kind: "parse-error"; readonly error: unknown }
			| { readonly kind: "stat-error"; readonly error: unknown }
			| {
					readonly kind: "ok";
					readonly parsed: ParseOutput;
					readonly info: BigIntStats;
					readonly bytes: Uint8Array;
			  };

		const readAndParseEntry = async (entry: CurrentEntry): Promise<PrefetchedEntryOutcome> => {
			const parser = registry.getForVirtualPath(entry.virtualPath)!;
			const useIsolated = isolated !== undefined && isolatedNames.has(parser.name);
			const isStandaloneImage =
				parser.name === "kordoc" &&
				STANDALONE_OCR_IMAGE_EXTENSIONS.has(normalizeExtension(extname(entry.virtualPath)));
			const readDirectlyInWorker =
				useIsolated &&
				parser.readsBytes !== false &&
				options.visualParse === undefined &&
				!isStandaloneImage &&
				entry.sizeBytes >= WORKER_DIRECT_READ_MIN_BYTES;
			let bytes: Uint8Array;
			if (parser.readsBytes === false || readDirectlyInWorker) {
				bytes = Buffer.alloc(0);
			} else {
				try {
					bytes = await withTransientRetry(() => readFile(entry.sourcePath), transientRetries, transientBackoffMs);
				} catch (error) {
					return { kind: "read-error", error };
				}
			}
			const tooSmallImage =
				parser.name === "kordoc" && !readDirectlyInWorker
					? standaloneImageTooSmallMessage(entry.virtualPath, bytes)
					: undefined;
			if (tooSmallImage !== undefined) {
				return { kind: "too-small-image", message: tooSmallImage };
			}
			let parsed: ParseOutput;
			try {
				const input = {
					virtualPath: entry.virtualPath,
					sourcePath: entry.sourcePath,
					bytes,
					...(parser.readsBytes === false ? { sizeBytes: entry.sizeBytes } : {}),
				};
				parsed = useIsolated
					? await isolated.parse(
							parser.name,
							input,
							options.signal,
							readDirectlyInWorker
								? { readFromSourcePath: true, transientRetries, transientBackoffMs }
								: undefined,
						)
					: await parser.parse(input);
			} catch (error) {
				if (error instanceof ParseWorkerReadError) return { kind: "read-error", error };
				if (
					!options.signal?.aborted &&
					isPdfVirtualPath(entry.virtualPath) &&
					options.parserOptions?.kordoc?.pdfFallback !== false &&
					options.parserOptions?.kordoc?.ocr !== "force"
				) {
					try {
						const fallbackBytes =
							bytes.length > 0
								? bytes
								: await withTransientRetry(
										() => readFile(entry.sourcePath),
										transientRetries,
										transientBackoffMs,
									);
						const fallbackFn =
							typeof options.parserOptions?.kordoc?.pdfFallback === "function"
								? options.parserOptions.kordoc.pdfFallback
								: extractPdfTextFallback;
						const fallbackParsed = await fallbackFn(
							{
								virtualPath: entry.virtualPath,
								sourcePath: entry.sourcePath,
								bytes: fallbackBytes,
								sizeBytes: entry.sizeBytes,
							},
							{
								reason: error instanceof Error ? error.message : String(error),
								signal: options.signal,
							},
						);
						if (fallbackParsed.markdown.trim().length > 0) {
							parsed = fallbackParsed;
							bytes = fallbackBytes;
						} else {
							return { kind: "parse-error", error };
						}
					} catch {
						return { kind: "parse-error", error };
					}
				} else {
					return { kind: "parse-error", error };
				}
			}
			let info: BigIntStats;
			try {
				info = await stat(entry.sourcePath, { bigint: true });
			} catch (error) {
				return { kind: "stat-error", error };
			}
			return {
				kind: "ok",
				parsed,
				info,
				bytes: options.visualParse !== undefined ? bytes : Buffer.alloc(0),
			};
		};

		let loopBatchIndex = 0;
		for (;;) {
			if (loopBatchIndex > 0 && pending.size > 0) await ensureFreeDiskSpace();
			const batchSize = resolveMirrorBatchSize(loopBatchIndex, explicitBatchSize);
			const batchLimit = Math.min(batchStart + batchSize, current.length);
			let batchEnd = batchLimit;
			const changedBefore = written + deleted;
			const batchVisualJobs: Promise<void>[] = [];
			const prefetched = new Map<number, Promise<PrefetchedEntryOutcome>>();
			let nextPrefetch = batchStart;
			const fillPrefetchWindow = (currentPosition: number): void => {
				if (parseConcurrency <= 1 || options.signal?.aborted) return;
				if (nextPrefetch < currentPosition) nextPrefetch = currentPosition;
				while (prefetched.size < parseConcurrency && nextPrefetch < batchLimit) {
					const candidateIndex = nextPrefetch;
					const candidate = current[candidateIndex];
					if (gate.isPlaceholder(candidate.sourcePath)) break;
					nextPrefetch += 1;
					if (
						omitted.has(candidate.virtualPath) ||
						deferred.has(mirrorStageKey(candidate.virtualPath)) ||
						!pending.has(mirrorStageKey(candidate.virtualPath))
					) {
						continue;
					}
					prefetched.set(candidateIndex, readAndParseEntry(candidate));
				}
			};
			gate.startBatch();
			try {
				for (let position = batchStart; position < batchLimit; position += 1) {
					const entry = current[position];
					if (
						commits.length > 0 &&
						((options.commitInterval !== undefined && position % options.commitInterval === 0) ||
							gate.isPlaceholder(entry.sourcePath) ||
							omitted.has(entry.virtualPath) ||
							!pending.has(mirrorStageKey(entry.virtualPath)))
					)
						await flushCommits();
					options.onProgress?.({
						processed: position,
						total: current.length,
						written,
						deleted,
						skipped,
						currentVirtualPath: entry.virtualPath,
					});
					if (options.signal?.aborted) throw abortReason(options.signal);
					fillPrefetchWindow(position);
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
					if (!basePending && previous.skipped?.[entry.virtualPath]?.reason === "needs-ocr") {
						skipped += 1;
						diagnostics.push({
							code: "needs-ocr",
							severity: "warning",
							source: entry.virtualPath,
							message: needsOcrSkippedMessage(options.parserOptions?.ocr?.enabled === true),
						});
					}
					if (pending.has(mirrorStageKey(entry.virtualPath))) {
						const prefetchedPromise = prefetched.get(position);
						if (prefetchedPromise !== undefined) prefetched.delete(position);
						const outcome =
							prefetchedPromise !== undefined ? await prefetchedPromise : await readAndParseEntry(entry);
						fillPrefetchWindow(position + 1);
						if (outcome.kind === "read-error") {
							const failure = sourceReadFailure(outcome.error);
							await skipFile(
								entry,
								failure,
								failure.code === "source-unreadable" ? "source-unreadable" : undefined,
							);
							continue;
						}
						if (outcome.kind === "too-small-image") {
							await skipFile(
								entry,
								{ code: "parser-skipped", severity: "warning", message: outcome.message },
								"parser-skipped",
							);
							continue;
						}
						if (outcome.kind === "parse-error") {
							if (options.signal?.aborted) throw abortReason(options.signal);
							const error = outcome.error;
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
						if (outcome.kind === "stat-error") {
							await skipFile(entry, sourceReadFailure(outcome.error));
							continue;
						}
						const { parsed, info, bytes } = outcome;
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
							await flushCommits();
							await session.fail(
								mirrorStageKey(entry.virtualPath),
								versions.get(entry.virtualPath)!,
								"source-changed",
							);
							continue;
						}
						const normalized = normalizeMarkdown(parsed.markdown);
						const markdown = secretRedactionEnabled() ? redactSecrets(normalized) : normalized;
						const unreadable =
							markdown.trim() === "" && parsed.diagnostics?.some((d) => d.reason === "NEEDS_OCR") === true;
						if (unreadable) {
							if (previous.entries[entry.virtualPath]) deleted += 1;
							await flushCommits();
							await session.skip(
								mirrorStageKey(entry.virtualPath),
								versions.get(entry.virtualPath)!,
								"needs-ocr",
							);
							skipped += 1;
							diagnostics.push({
								code: "needs-ocr",
								severity: "warning",
								message: needsOcrSkippedMessage(options.parserOptions?.ocr?.enabled === true),
								source: entry.virtualPath,
							});
							for (const diagnostic of parsed.diagnostics ?? [])
								diagnostics.push({ ...diagnostic, source: entry.virtualPath });
						} else {
							if (options.singleParseExactDedup === true) {
								const textHash = canonicalTextSha256(markdown);
								if (textHash !== null) {
									const existingKeeper = seenTextHashes.get(textHash);
									if (existingKeeper !== undefined && existingKeeper !== entry.sourcePath) {
										if (previous.entries[entry.virtualPath]) deleted += 1;
										removeVisualMirror(options.root, entry.virtualPath);
										await flushCommits();
										await session.skip(
											mirrorStageKey(entry.virtualPath),
											versions.get(entry.virtualPath)!,
											"duplicate-excluded",
										);
										skipped += 1;
										diagnostics.push({
											code: "duplicate-excluded",
											severity: "info",
											message: "Skipped exact duplicate document matching an indexed copy.",
											source: entry.virtualPath,
										});
										exactDuplicateRecords.push({
											duplicatePath: entry.sourcePath,
											keeperPath: existingKeeper,
										});
										continue;
									}
									seenTextHashes.set(textHash, entry.sourcePath);
								}
							}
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
								writePagesSidecar(outputPath, markdown, parsed.pages, parsed.outline);
							} catch (error) {
								diagnostics.push({
									code: "mirror-write-failed",
									severity: "warning",
									message: `The page index could not be saved, so evidence from this document names no page: ${error instanceof Error ? error.message : String(error)}`,
									source: entry.virtualPath,
								});
							}
							const key = mirrorStageKey(entry.virtualPath);
							const version = versions.get(entry.virtualPath)!;
							const output = { path: basename(outputPath), size: Buffer.byteLength(markdown) };
							if (
								options.signal === undefined &&
								session.supportsCommitMany &&
								(options.onProgress === undefined || options.commitInterval !== undefined) &&
								options.visualParse === undefined &&
								cloudDecision.kind === "local" &&
								!cloudFilePaths.has(entry.sourcePath)
							) {
								commits.push({ key, version, output });
								if (commits.length === 8) await flushCommits();
							} else {
								if (commits.length) await flushCommits();
								await session.commit(key, version, output);
							}
							for (const diagnostic of parsed.diagnostics ?? [])
								diagnostics.push({ ...diagnostic, source: entry.virtualPath });
							written += 1;
							if (fingerprintCloud && cloudFilePaths.has(entry.sourcePath)) {
								const existing = cloudFingerprintEntries[entry.sourcePath];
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
										readBytes: async () => bytes,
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
										withTransientRetry(
											() => readFile(entry.sourcePath),
											transientRetries,
											transientBackoffMs,
										),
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
			} finally {
				if (prefetched.size > 0) await Promise.allSettled(prefetched.values());
			}
			await flushCommits();
			if (batchVisualJobs.length > 0) await Promise.all(batchVisualJobs);
			const finalBatch = batchEnd >= current.length;
			if (finalBatch && deferDeletions) await applyDeleteDecisions();
			if (finalBatch || written + deleted !== changedBefore) {
				await runBatch(
					current.slice(batchStart, batchEnd).map((item) => item.virtualPath),
					finalBatch,
				);
			}
			if (finalBatch || batchStopped) break;
			batchStart = batchEnd;
			loopBatchIndex += 1;
		}
		await session.finish();
		invalidateMirrorIndexCache(options.root);
		if (options.singleParseExactDedup === true) {
			try {
				saveExactDuplicateMap(options.root, exactDuplicateRecords);
			} catch {}
		}
		if (fingerprintCloud) {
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
			effectiveOptions.userExcludedSourcePaths,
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
		const inspect = await session.inspect({
			stage: "parse",
			source_id: "autorag-parsed-mirror",
			output_root: join(parsedMirrorRoot(effectiveOptions.root), "files"),
		});
		const previous = mirrorIndexFromStage(effectiveOptions.root, inspect);
		const readFailures = new Map<string, string | undefined>();
		for (const item of inspect.failed) {
			if (item.error === "source-read-failed") {
				readFailures.set(item.key, undefined);
			} else if (item.error.startsWith("source-read-failed:")) {
				readFailures.set(item.key, item.error.slice("source-read-failed:".length) || undefined);
			}
		}
		const recordedDuplicates = effectiveOptions.reuseRecordedDuplicateExclusions
			? recordedDuplicateSources(previous, current)
			: undefined;
		const { versions, omitted } = sourcePlan(
			current,
			registry,
			effectiveOptions,
			recordedDuplicates,
			previous.entries,
		);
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
			const key = mirrorStageKey(entry.virtualPath);
			const baseWork = work.has(key);
			const prev = previous.entries[entry.virtualPath];
			const visualPending =
				options.visualParse !== undefined &&
				prev !== undefined &&
				!isVisualMirrorUpToDate(options.root, entry.virtualPath, entry.sourceVersion, options.visualParse);
			if (omitted.has(entry.virtualPath) || (!baseWork && !visualPending)) continue;
			const skip = previous.skipped?.[entry.virtualPath];
			const known =
				prev ?? (skip?.reason === "user-excluded" || skip?.reason === "source-unreadable" ? undefined : skip);
			if (known === undefined && readFailures.has(key)) {
				const readFailureErrno = readFailures.get(key);
				diagnostics.push({
					code: "stale-index",
					severity: "warning",
					source: entry.virtualPath,
					reason: "source-read-failed",
					message:
						readFailureErrno !== undefined
							? `Source ${entry.virtualPath} failed to read (${readFailureErrno}) during the last refresh; fix file readability before refreshing.`
							: `Source ${entry.virtualPath} failed to read during the last refresh; fix file readability before refreshing.`,
				});
				continue;
			}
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
const dirMatcherBySet = new WeakMap<ReadonlySet<string>, (path: string) => boolean>();

export function isPathExcluded(sourcePath: string, excluded: ReadonlySet<string> | undefined): boolean {
	if (excluded === undefined || excluded.size === 0) return false;
	let matcher = matcherBySet.get(excluded);
	if (matcher === undefined) {
		matcher = createPathExclusionMatcher([...excluded]);
		matcherBySet.set(excluded, matcher);
	}
	return matcher(sourcePath);
}

function isDirectoryExcluded(dirPath: string, excluded: ReadonlySet<string> | undefined): boolean {
	if (excluded === undefined || excluded.size === 0) return false;
	let matcher = dirMatcherBySet.get(excluded);
	if (matcher === undefined) {
		matcher = createDirectoryExclusionMatcher([...excluded]);
		dirMatcherBySet.set(excluded, matcher);
	}
	return matcher(dirPath);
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
	readonly unreliablePrefixes: string[];
	readonly unavailableRoots: UnavailableRoot[];
}

interface WalkState {
	readonly sourceRoot: SourceRoot;
	readonly supportedExtensions: ReadonlySet<string>;
	readonly limits: WalkLimits;
	readonly userExcludedSourcePaths: ReadonlySet<string> | undefined;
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
	userExcludedSourcePaths?: ReadonlySet<string>,
): Promise<CurrentFileListing> {
	const listing: CurrentFileListing = { entries: [], diagnostics: [], unreliablePrefixes: [], unavailableRoots: [] };
	for (const sourceRoot of planSourceRoots(searchPaths)) {
		if (isDirectoryExcluded(sourceRoot.rootPath, userExcludedSourcePaths)) continue;
		const reason = await probeSearchRoot(sourceRoot.rootPath);
		if (reason !== undefined) {
			listing.unavailableRoots.push({ prefix: sourceRoot.prefix, reason });
			continue;
		}
		const state: WalkState = {
			sourceRoot,
			supportedExtensions,
			limits,
			userExcludedSourcePaths,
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
				if (isSystemDirectoryToSkip(entry.name, sourcePath)) continue;
				if (isDirectoryExcluded(sourcePath, state.userExcludedSourcePaths)) continue;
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
			if (isOfficeLockFile(entry.name)) continue;
			const extension = normalizeExtension(extname(entry.name));
			if (!state.supportedExtensions.has(extension)) continue;
			let fileStat: Awaited<ReturnType<typeof stat>>;
			try {
				fileStat = await stat(sourcePath, { bigint: true });
			} catch (error) {
				const code = errnoCode(error);
				if (code === undefined) throw error;
				if (code === "ENOENT" || code === "ENOTDIR") continue;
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
