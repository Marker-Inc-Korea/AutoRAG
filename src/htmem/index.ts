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
export { HtMemRetrievalMethod, type HtMemRetrievalMethodOptions } from "./method.ts";
export type {
	HtMemBundleManifest,
	HtMemBundleValidation,
	HtMemConfig,
	HtMemDevice,
	HtMemExportManifest,
	HtMemExportResult,
	HtMemInspectResult,
	HtMemPatch,
	HtMemScoredDocument,
	HtMemSearchResponse,
	HtMemSettings,
	HtMemStatus,
	HtMemStructuralStats,
	HtMemTrainingExample,
	HtMemVectorDbPrereq,
} from "./types.ts";
