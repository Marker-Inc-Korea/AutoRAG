export type HtMemDevice = "auto" | "cpu" | "metal" | "cuda";

export interface HtMemConfig {
	enabled?: boolean;
	bundlePath?: string;
	binaryPath?: string;
	device?: HtMemDevice;
	topK?: number;
	beams?: string;
	pureDocMix?: boolean;
}

export interface HtMemSettings {
	readonly enabled: boolean;
	readonly bundlePath?: string;
	readonly binaryPath?: string;
	readonly device: HtMemDevice;
	readonly topK: number;
	readonly beams?: string;
	readonly pureDocMix: boolean;
}

export interface HtMemPatch {
	readonly enabled?: boolean;
	readonly bundlePath?: string;
	readonly binaryPath?: string;
	readonly device?: HtMemDevice;
	readonly topK?: number;
	readonly beams?: string;
	readonly pureDocMix?: boolean;
}

export interface HtMemBundleManifest {
	readonly schema_version: number;
	readonly backbone?: string;
	readonly architecture?: string;
	readonly head_type?: string;
	readonly n_docs?: number;
	readonly dim?: number;
	readonly default_beams?: readonly number[];
	readonly [key: string]: unknown;
}

export interface HtMemStructuralStats {
	readonly n_docs: number;
	readonly n_branches_actual?: number;
	readonly n_leaves_total?: number;
	readonly fill_ratio_pct?: number;
	readonly total_ram_mb?: number;
	readonly [key: string]: unknown;
}

export interface HtMemInspectResult {
	readonly manifest: HtMemBundleManifest;
	readonly stats: HtMemStructuralStats;
}

export interface HtMemScoredDocument {
	readonly doc_id: string;
	readonly doc_index?: number;
	readonly score: number;
}

export interface HtMemSearchResponse {
	readonly query: string;
	readonly device: string;
	readonly latency_ms: number;
	readonly active_pct: number;
	readonly hits: readonly HtMemScoredDocument[];
}

export interface HtMemVectorDbPrereq {
	readonly ok: boolean;
	readonly minSyncDir: string;
	readonly embedderId: string;
	readonly reason?: string;
}

export interface HtMemBundleValidation {
	readonly ok: boolean;
	readonly bundlePath?: string;
	readonly missingFiles: readonly string[];
	readonly manifest?: HtMemBundleManifest;
	readonly reason?: string;
}

export interface HtMemStatus {
	readonly enabled: boolean;
	readonly vectorDb: HtMemVectorDbPrereq;
	readonly binary: {
		readonly available: boolean;
		readonly path?: string;
		readonly installHint: string;
	};
	readonly bundle: HtMemBundleValidation;
	readonly loggedRuns: number;
	readonly settings: HtMemSettings;
	readonly readyToServe: boolean;
}

export interface HtMemTrainingExample {
	readonly qid: string;
	readonly runId: string;
	readonly query: string;
	readonly positiveSources: readonly string[];
	readonly positiveChunkIds: readonly string[];
	readonly maxLabel: number;
	readonly startedAt: number;
}

export interface HtMemExportManifest {
	readonly schemaVersion: number;
	readonly minLabel: number;
	readonly validFraction: number;
	readonly pureDocMix: boolean;
	readonly totalRuns: number;
	readonly eligibleRuns: number;
	readonly skippedNoPositives: number;
	readonly skippedLeakage: number;
	readonly trainCount: number;
	readonly validCount: number;
	readonly workspacePath: string;
	readonly minSyncDir: string;
}

export interface HtMemExportResult {
	readonly outputDir: string;
	readonly trainPath: string;
	readonly validPath: string;
	readonly manifestPath: string;
	readonly manifest: HtMemExportManifest;
}
