export type {
	CloudEvictResult,
	CloudFileProbe,
	CloudProvider,
	CloudRoot,
	CloudRootKind,
} from "../filesystem/cloud-placeholder.ts";
export { DEFAULT_CLOUD_MAX_BYTES, DEFAULT_CLOUD_MAX_FILES } from "./cloud.ts";
export type { CloudFingerprint, CloudFingerprintStore } from "./cloud-fingerprints.ts";
export {
	cloudFingerprintExclusions,
	cloudFingerprintStorePath,
	emptyCloudFingerprints,
	loadCloudFingerprints,
	saveCloudFingerprints,
} from "./cloud-fingerprints.ts";
export {
	assertWorkspaceFreeDiskSpace,
	checkWorkspaceFreeDiskSpace,
	DEFAULT_MIN_FREE_DISK_BYTES,
	type FreeDiskSpaceInfo,
	type StatFsFn,
	type StatFsLike,
} from "./disk-space.ts";
export type { ParsedMirrorEntry, ParsedMirrorIndex } from "./index-store.ts";
export { emptyMirrorIndex, invalidateMirrorIndexCache, loadMirrorIndex, loadMirrorIndexAsync } from "./index-store.ts";
export type {
	JitParseFailureReason,
	JitParseOptions,
	JitParseOutcome,
	JitParseTarget,
} from "./jit-parse.ts";
export { DEFAULT_STALE_JIT_PARSE_TIMEOUT_MS, parseDocumentOnDemand } from "./jit-parse.ts";
export { pagesSidecarPath, readOutlineSidecar, readPagesSidecar, writePagesSidecar } from "./pages-sidecar.ts";
export type { PersistedDuplicateScanWarning } from "./paths.ts";
export {
	isParsedRefreshComplete,
	PARSED_VISUAL_PAGES_SUBDIR,
	PARSED_VISUAL_SUBDIR,
	parsedMirrorRoot,
	parsedOutputPath,
	parsedVisualManifestPath,
	parsedVisualOutputPath,
	readPersistedDuplicateScanWarnings,
	refreshReadinessPath,
	writeParsedRefreshReadiness,
} from "./paths.ts";
export {
	inspectLocalIndexReadiness,
	isMinSyncUnindexedError,
	type LocalIndexReadiness,
} from "./readiness.ts";
export type {
	ParsedMirrorDiagnostic,
	ParsedMirrorDiagnosticCode,
	ParsedMirrorProgress,
	ParsedMirrorSyncOptions,
	ParsedMirrorSyncResult,
} from "./sync.ts";
export {
	DEFAULT_MAX_SOURCE_BYTES,
	DEFAULT_TRANSIENT_RETRIES,
	detectMirrorStaleness,
	isPathExcluded,
	MirrorWorkspaceError,
	resolveDefaultParseConcurrency,
	syncParsedMirrors,
} from "./sync.ts";
export type {
	VisualMirrorDiagnostic,
	VisualMirrorFileOutcome,
	VisualMirrorManifest,
	VisualMirrorSyncOptions,
	VisualPageRecord,
} from "./visual-mirror.ts";
export {
	accumulateVisualPages,
	extractBasePageTexts,
	isVisualMirrorUpToDate,
	loadVisualManifest,
	removeVisualMirror,
	renderVisualMirrorMarkdown,
	saveVisualManifest,
	syncVisualMirrorForFile,
} from "./visual-mirror.ts";
