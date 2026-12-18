import { existsSync, readFileSync } from "node:fs";
import { isAbsolute, join, resolve } from "node:path";
import { countLoggedRuns, rankingLogPath } from "../memory/ranking-log.ts";
import { MINSYNC_SUBDIR } from "../minsync/paths.ts";
import { findHtMemBinary, HTMEM_INSTALL_HINT } from "./binary.ts";
import { inspectMinSyncLanceDb } from "./lancedb.ts";
import type {
	HtMemBundleManifest,
	HtMemBundleValidation,
	HtMemConfig,
	HtMemPatch,
	HtMemSettings,
	HtMemStatus,
	HtMemVectorDbPrereq,
} from "./types.ts";

export const DEFAULT_HTMEM_BUNDLE_DIR = ".autorag/htmem/active.htmem";
export const DEFAULT_HTMEM_TOP_K = 10;
const REQUIRED_BUNDLE_FILES = ["manifest.json", "index.htmm", "doc_ids.json"] as const;

export function resolveHtMemSettings(config?: HtMemConfig): HtMemSettings {
	return {
		enabled: config?.enabled === true,
		...(config?.bundlePath !== undefined ? { bundlePath: config.bundlePath } : {}),
		...(config?.binaryPath !== undefined ? { binaryPath: config.binaryPath } : {}),
		...(config?.pythonPath !== undefined ? { pythonPath: config.pythonPath } : {}),
		device: config?.device ?? "auto",
		topK: config?.topK ?? DEFAULT_HTMEM_TOP_K,
		...(config?.beams !== undefined ? { beams: config.beams } : {}),
		pureDocMix: config?.pureDocMix ?? true,
	};
}

export function applyHtMemPatch(current: HtMemConfig | undefined, patch: HtMemPatch): HtMemConfig {
	const base: HtMemConfig = { ...(current ?? {}) };
	if (patch.enabled !== undefined) base.enabled = patch.enabled;
	if (patch.bundlePath !== undefined) base.bundlePath = patch.bundlePath;
	if (patch.binaryPath !== undefined) base.binaryPath = patch.binaryPath;
	if (patch.pythonPath !== undefined) base.pythonPath = patch.pythonPath;
	if (patch.device !== undefined) base.device = patch.device;
	if (patch.topK !== undefined) base.topK = patch.topK;
	if (patch.beams !== undefined) base.beams = patch.beams;
	if (patch.pureDocMix !== undefined) base.pureDocMix = patch.pureDocMix;
	return base;
}

export function resolveHtMemBundlePath(workspacePath: string, bundlePath?: string): string {
	const raw = bundlePath ?? DEFAULT_HTMEM_BUNDLE_DIR;
	return isAbsolute(raw) ? raw : resolve(workspacePath, raw);
}

export interface CheckVectorDbPrereqOptions {
	readonly workspacePath: string;
	readonly embedderId?: string;
}

export function checkHtMemVectorDbPrereq(options: CheckVectorDbPrereqOptions): HtMemVectorDbPrereq {
	const minSyncDir = join(options.workspacePath, MINSYNC_SUBDIR);
	const embedderId = options.embedderId?.trim() || "default";
	if (embedderId.toLowerCase() === "none") {
		return {
			ok: false,
			minSyncDir,
			embedderId,
			reason: "HT-MEM requires a dense vector DB, but minSync.embedder.id is set to 'none' (sparse/BM25-only).",
		};
	}
	if (!existsSync(minSyncDir)) {
		return {
			ok: false,
			minSyncDir,
			embedderId,
			reason: `MinSync vector index directory not found at ${minSyncDir}. Run 'autorag refresh' first.`,
		};
	}
	return {
		ok: true,
		minSyncDir,
		embedderId,
	};
}

export function validateHtMemBundle(bundlePath: string): HtMemBundleValidation {
	if (!existsSync(bundlePath)) {
		return {
			ok: false,
			bundlePath,
			missingFiles: [...REQUIRED_BUNDLE_FILES],
			reason: `HT-MEM bundle directory not found at ${bundlePath}`,
		};
	}
	const missingFiles = REQUIRED_BUNDLE_FILES.filter((file) => !existsSync(join(bundlePath, file)));
	if (missingFiles.length > 0) {
		return {
			ok: false,
			bundlePath,
			missingFiles,
			reason: `HT-MEM bundle at ${bundlePath} is missing required files: ${missingFiles.join(", ")}`,
		};
	}
	let manifest: HtMemBundleManifest;
	try {
		const raw = JSON.parse(readFileSync(join(bundlePath, "manifest.json"), "utf8")) as HtMemBundleManifest;
		if (typeof raw !== "object" || raw === null || typeof raw.schema_version !== "number") {
			return {
				ok: false,
				bundlePath,
				missingFiles: [],
				reason: `Invalid manifest.json in ${bundlePath}: missing numeric schema_version`,
			};
		}
		manifest = raw;
	} catch (error) {
		return {
			ok: false,
			bundlePath,
			missingFiles: [],
			reason: `Failed to parse manifest.json in ${bundlePath}: ${error instanceof Error ? error.message : String(error)}`,
		};
	}
	return {
		ok: true,
		bundlePath,
		missingFiles: [],
		manifest,
	};
}

export interface GetHtMemStatusOptions {
	readonly workspacePath: string;
	readonly memoryPath: string;
	readonly embedderId?: string;
	readonly config?: HtMemConfig;
	readonly env?: NodeJS.ProcessEnv;
}

export function getHtMemStatus(options: GetHtMemStatusOptions): HtMemStatus {
	const settings = resolveHtMemSettings(options.config);
	const vectorDb = checkHtMemVectorDbPrereq({
		workspacePath: options.workspacePath,
		embedderId: options.embedderId,
	});
	const lancedb = inspectMinSyncLanceDb(options.workspacePath);
	const binaryPath = findHtMemBinary({
		workspacePath: options.workspacePath,
		binaryPath: settings.binaryPath,
		env: options.env,
	});
	const bundlePath = resolveHtMemBundlePath(options.workspacePath, settings.bundlePath);
	const bundle = validateHtMemBundle(bundlePath);
	const loggedRuns = countLoggedRuns(rankingLogPath(options.memoryPath));
	const readyToServe = settings.enabled && vectorDb.ok && binaryPath !== undefined && bundle.ok;

	return {
		enabled: settings.enabled,
		vectorDb,
		lancedb,
		binary: {
			available: binaryPath !== undefined,
			...(binaryPath !== undefined ? { path: binaryPath } : {}),
			installHint: HTMEM_INSTALL_HINT,
		},
		bundle,
		loggedRuns,
		settings,
		readyToServe,
	};
}
