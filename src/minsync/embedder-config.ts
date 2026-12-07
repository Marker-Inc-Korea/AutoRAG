import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parse, stringify } from "smol-toml";
import type { MinSyncBm25Config, MinSyncEmbedderConfig, MinSyncSparseConfig } from "./types.ts";

export interface MinSyncEmbeddingIdentity {
	readonly provider: string;
	readonly model: string;
	readonly artifactRevision: string;
	readonly dimension: number;
	readonly queryPrefix: string;
	readonly passagePrefix: string;
	readonly runtimeBuild: string;
}

export const EMBEDDING_IDENTITY_FILE = "autorag-embedding-identity.json";

export const DEFAULT_MINSYNC_EMBEDDER_ID = "native:google/embeddinggemma-2";
export const DEFAULT_MINSYNC_EMBEDDER_DIMENSION = 768;
export const DEFAULT_MINSYNC_EMBEDDER_CONFIG: MinSyncEmbedderConfig = {
	id: DEFAULT_MINSYNC_EMBEDDER_ID,
	dimension: DEFAULT_MINSYNC_EMBEDDER_DIMENSION,
};

export const MULTIMODAL_EMBEDDINGGEMMA2_ID = "native-multimodal:google/embeddinggemma-2";
export const MULTIMODAL_EMBEDDINGGEMMA2_DIMENSION = 768;

export const SPARSE_ONLY_EMBEDDER_ID = "none";

export const AUTO_RETRIEVER_ID = "auto";

export const NONE_SPARSE_ID = "none";

export const DEFAULT_MINSYNC_SPARSE_ID = "native:nlpai-lab/KURE-Sparse-nano";

export const DEFAULT_MINSYNC_BM25_LANGUAGE = "multilingual";

export const SUPPORTED_MINSYNC_BM25_LANGUAGES = ["multilingual", "simple", "ko", "ja", "zh", "ar"] as const;

export function isSparseOnlyEmbedder(embedder: MinSyncEmbedderConfig | undefined): boolean {
	return embedder?.id === SPARSE_ONLY_EMBEDDER_ID;
}

export function isNativeEmbedderId(id: string | undefined): boolean {
	return id !== undefined && (id.startsWith("native:") || id.startsWith("native-multimodal:"));
}

export function isMultimodalEmbedder(embedder: MinSyncEmbedderConfig | undefined): boolean {
	return embedder?.baseUrl === undefined && embedder?.id?.startsWith("native-multimodal:") === true;
}

export function stripNativeEmbedderPrefix(id: string): string {
	if (id.startsWith("native-multimodal:")) return id.slice("native-multimodal:".length);
	if (id.startsWith("native:")) return id.slice("native:".length);
	return id;
}

export function defaultNativeEmbedderDimension(id: string): number {
	const model = stripNativeEmbedderPrefix(id).toLowerCase();
	if (model === "google/embeddinggemma-2") return MULTIMODAL_EMBEDDINGGEMMA2_DIMENSION;
	if (model === "qwen/qwen3-embedding-0.6b") return 1024;
	return DEFAULT_MINSYNC_EMBEDDER_DIMENSION;
}

export function isSparseDisabled(sparse: MinSyncSparseConfig | undefined): boolean {
	return sparse?.id === NONE_SPARSE_ID;
}

export function isBm25OnlyConfig(
	embedder: MinSyncEmbedderConfig | undefined,
	sparse: MinSyncSparseConfig | undefined,
): boolean {
	return isSparseOnlyEmbedder(embedder) && isSparseDisabled(sparse);
}

export function isBm25Enabled(bm25: MinSyncBm25Config | undefined): boolean {
	return bm25?.enabled !== false;
}

export function configuredSparseId(workspacePath: string): string | undefined {
	let raw: string;
	try {
		raw = readFileSync(minSyncConfigPath(workspacePath), "utf8");
	} catch {
		return undefined;
	}
	const sparse = (parse(raw) as Record<string, unknown>).sparse;
	if (typeof sparse !== "object" || sparse === null || Array.isArray(sparse)) return undefined;
	const id = (sparse as Record<string, unknown>).id;
	return typeof id === "string" ? id : undefined;
}

export function configuredBm25Config(workspacePath: string): MinSyncBm25Config | undefined {
	let raw: string;
	try {
		raw = readFileSync(minSyncConfigPath(workspacePath), "utf8");
	} catch {
		return undefined;
	}
	const bm25 = (parse(raw) as Record<string, unknown>).bm25;
	if (typeof bm25 !== "object" || bm25 === null || Array.isArray(bm25)) return undefined;
	const record = bm25 as Record<string, unknown>;
	return {
		...(typeof record.enabled === "boolean" ? { enabled: record.enabled } : {}),
		...(typeof record.language === "string" ? { language: record.language } : {}),
	};
}

export function configuredEmbedderId(workspacePath: string): string | undefined {
	let raw: string;
	try {
		raw = readFileSync(minSyncConfigPath(workspacePath), "utf8");
	} catch {
		return undefined;
	}
	const embedder = (parse(raw) as Record<string, unknown>).embedder;
	if (typeof embedder !== "object" || embedder === null || Array.isArray(embedder)) return undefined;
	const id = (embedder as Record<string, unknown>).id;
	return typeof id === "string" ? id : undefined;
}

export const MINSYNC_CONFIG_DIR = ".minsync";
export const MINSYNC_CONFIG_FILE = "config.toml";

export function minSyncConfigPath(workspacePath: string): string {
	return join(workspacePath, MINSYNC_CONFIG_DIR, MINSYNC_CONFIG_FILE);
}

export function minSyncEmbeddingIdentityPath(workspacePath: string): string {
	return join(workspacePath, MINSYNC_CONFIG_DIR, EMBEDDING_IDENTITY_FILE);
}

export function configuredMaxChunkSize(workspacePath: string): number | undefined {
	let raw: string;
	try {
		raw = readFileSync(minSyncConfigPath(workspacePath), "utf8");
	} catch {
		return undefined;
	}
	const parsed = parse(raw) as Record<string, unknown>;
	const chunker = parsed.chunker;
	if (typeof chunker !== "object" || chunker === null || Array.isArray(chunker)) return undefined;
	const options = (chunker as Record<string, unknown>).options;
	if (typeof options !== "object" || options === null || Array.isArray(options)) return undefined;
	const maxChunkSize = (options as Record<string, unknown>).max_chunk_size;
	return typeof maxChunkSize === "number" ? maxChunkSize : undefined;
}

export function configuredVectorDimension(workspacePath: string): number | undefined {
	let raw: string;
	try {
		raw = readFileSync(minSyncConfigPath(workspacePath), "utf8");
	} catch {
		return undefined;
	}
	const parsed = parse(raw) as Record<string, unknown>;
	const vectorstore = parsed.vectorstore;
	if (typeof vectorstore !== "object" || vectorstore === null || Array.isArray(vectorstore)) return undefined;
	const options = (vectorstore as Record<string, unknown>).options;
	if (typeof options !== "object" || options === null || Array.isArray(options)) return undefined;
	const dimension = (options as Record<string, unknown>).dimension;
	return typeof dimension === "number" ? dimension : undefined;
}

export function rewriteEmbedderConfig(
	workspacePath: string,
	embedder: MinSyncEmbedderConfig,
	managed: {
		readonly maxChunkSize?: number;
		readonly sparse?: MinSyncSparseConfig;
		readonly bm25?: MinSyncBm25Config;
		readonly maxFileBytes?: number;
	} = {},
): boolean {
	const configPath = minSyncConfigPath(workspacePath);
	let raw: string;
	try {
		raw = readFileSync(configPath, "utf8");
	} catch {
		return false;
	}

	const parsed = parse(raw) as Record<string, Record<string, unknown>>;
	parsed.embedder ??= {};
	const embedderSection = parsed.embedder as Record<string, unknown>;
	parsed.vectorstore ??= {};
	const vectorstore = parsed.vectorstore as Record<string, unknown>;
	const options =
		typeof vectorstore.options === "object" && vectorstore.options !== null && !Array.isArray(vectorstore.options)
			? (vectorstore.options as Record<string, unknown>)
			: {};
	vectorstore.options = options;
	const chunker =
		typeof parsed.chunker === "object" && parsed.chunker !== null && !Array.isArray(parsed.chunker)
			? (parsed.chunker as Record<string, unknown>)
			: {};
	parsed.chunker = chunker;
	const chunkerOptions =
		typeof chunker.options === "object" && chunker.options !== null && !Array.isArray(chunker.options)
			? (chunker.options as Record<string, unknown>)
			: {};
	chunker.options = chunkerOptions;

	if (isNativeEmbedderId(embedder.id)) {
		delete embedderSection.base_url;
		delete embedderSection.query_prefix;
		delete embedderSection.passage_prefix;
	}
	if (embedder.id !== undefined) embedderSection.id = embedder.id;
	if (embedder.baseUrl !== undefined) embedderSection.base_url = embedder.baseUrl;
	if (embedder.queryPrefix !== undefined) embedderSection.query_prefix = embedder.queryPrefix;
	if (embedder.passagePrefix !== undefined) embedderSection.passage_prefix = embedder.passagePrefix;
	if (embedder.batchSize !== undefined) embedderSection.batch_size = embedder.batchSize;
	if (embedder.maxRetries !== undefined) embedderSection.max_retries = embedder.maxRetries;
	if (embedder.maxConcurrent !== undefined) embedderSection.max_concurrent = embedder.maxConcurrent;
	if (embedder.timeoutMs !== undefined) {
		embedderSection.timeout_seconds = Math.ceil(embedder.timeoutMs / 1000);
	}
	if (embedder.dimension !== undefined) options.dimension = embedder.dimension;
	if (managed.maxChunkSize !== undefined) chunkerOptions.max_chunk_size = managed.maxChunkSize;
	if (managed.maxFileBytes !== undefined) {
		parsed.sync ??= {};
		(parsed.sync as Record<string, unknown>).max_file_bytes = managed.maxFileBytes;
	}
	if (managed.sparse !== undefined) {
		parsed.sparse ??= {};
		const sparseSection = parsed.sparse as Record<string, unknown>;
		if (managed.sparse.id !== undefined) sparseSection.id = managed.sparse.id;
		if (managed.sparse.baseUrl !== undefined) sparseSection.base_url = managed.sparse.baseUrl;
		if (managed.sparse.batchSize !== undefined) sparseSection.batch_size = managed.sparse.batchSize;
		if (managed.sparse.maxRetries !== undefined) sparseSection.max_retries = managed.sparse.maxRetries;
		if (managed.sparse.timeoutMs !== undefined) {
			sparseSection.timeout_seconds = Math.ceil(managed.sparse.timeoutMs / 1000);
		}
	}
	if (managed.bm25 !== undefined) {
		parsed.bm25 ??= {};
		const bm25Section = parsed.bm25 as Record<string, unknown>;
		if (managed.bm25.enabled !== undefined) bm25Section.enabled = managed.bm25.enabled;
		if (managed.bm25.language !== undefined) bm25Section.language = managed.bm25.language;
	}
	delete parsed.lexical;

	writeFileSync(configPath, stringify(parsed));
	return true;
}
