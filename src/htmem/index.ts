export {
	findHtMemBinary,
	HTMEM_BINARY_ENV,
	HTMEM_INSTALL_HINT,
	HtMemBinaryMissingError,
	htMemExecutableName,
	lookupHtMemInPath,
	type ResolveHtMemBinaryOptions,
	resolveHtMemBinary,
} from "./binary.ts";
export {
	execHtMemCli,
	HtMemExecutionError,
	type InspectHtMemBundleOptions,
	inspectHtMemBundle,
	type RunHtMemCommandOptions,
	type SearchHtMemBundleOptions,
	searchHtMemBundle,
} from "./client.ts";
export {
	type ExportHtMemTrainingDataOptions,
	exportHtMemTrainingData,
	HTMEM_EXPORT_SCHEMA_VERSION,
} from "./export.ts";
export {
	HTMEM_DOC_METADATA_FILE,
	inspectMinSyncLanceDb,
	loadHtMemDocMetadata,
	normalizeHtMemBackboneId,
} from "./lancedb.ts";
export {
	applyHtMemPatch,
	type CheckVectorDbPrereqOptions,
	checkHtMemVectorDbPrereq,
	DEFAULT_HTMEM_BUNDLE_DIR,
	DEFAULT_HTMEM_TOP_K,
	type GetHtMemStatusOptions,
	getHtMemStatus,
	resolveHtMemBundlePath,
	resolveHtMemSettings,
	validateHtMemBundle,
} from "./manager.ts";
export {
	createHtMemBackedVectorMethod,
	HtMemRetrievalMethod,
	type HtMemRetrievalMethodOptions,
} from "./method.ts";
export { resolveHtMemPython, trainHtMemBundle } from "./train.ts";
export type {
	HtMemBundleManifest,
	HtMemBundleValidation,
	HtMemConfig,
	HtMemDevice,
	HtMemDocMetadataEntry,
	HtMemExportManifest,
	HtMemExportResult,
	HtMemInspectResult,
	HtMemLanceDbInfo,
	HtMemPatch,
	HtMemPositiveEvidence,
	HtMemScoredDocument,
	HtMemSearchResponse,
	HtMemSettings,
	HtMemStatus,
	HtMemStructuralStats,
	HtMemTrainingExample,
	HtMemTrainOptions,
	HtMemTrainResult,
	HtMemVectorDbPrereq,
} from "./types.ts";
