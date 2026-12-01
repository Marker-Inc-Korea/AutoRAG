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

/** Local multimodal (text + image) EmbeddingGemma 2 id (768 dimensions). */
export const MULTIMODAL_EMBEDDINGGEMMA2_ID = "native-multimodal:google/embeddinggemma-2";
export const MULTIMODAL_EMBEDDINGGEMMA2_DIMENSION = 768;

/**
 * `minSync.embedder.id` for a workspace without dense vectors (SPLADE + BM25, or BM25-only when
 * `minSync.sparse.id` is also `"none"`).
 */
export const SPARSE_ONLY_EMBEDDER_ID = "none";

/** Reserved id for hardware-probed automatic retriever selection (`embedder.id` or `sparse.id`). */
export const AUTO_RETRIEVER_ID = "auto";

/** Reserved `minSync.sparse.id` that disables SPLADE encoding (zero-ML BM25-only when combined with `embedder.id: "none"`). */
export const NONE_SPARSE_ID = "none";

/** Default SPLADE model used by MinSync when sparse retrieval is enabled. */
export const DEFAULT_MINSYNC_SPARSE_ID = "native:nlpai-lab/KURE-Sparse-nano";

/** Default BM25 tokenizer language preset. */
export const DEFAULT_MINSYNC_BM25_LANGUAGE = "multilingual";

export const SUPPORTED_MINSYNC_BM25_LANGUAGES = ["multilingual", "simple", "ko", "ja", "zh", "ar"] as const;

/** True when the configured embedder disables dense vectors (`embedder.id === "none"`). */
export function isSparseOnlyEmbedder(embedder: MinSyncEmbedderConfig | undefined): boolean {
	return embedder?.id === SPARSE_ONLY_EMBEDDER_ID;
}

/** True when the configured embedder runs natively via im-not-llm (`native:` or `native-multimodal:`). */
export function isNativeEmbedderId(id: string | undefined): boolean {
	return id !== undefined && (id.startsWith("native:") || id.startsWith("native-multimodal:"));
}

/** True when the configured embedder supports direct multimodal image embeddings (`native-multimodal:`). */
export function isMultimodalEmbedder(embedder: MinSyncEmbedderConfig | undefined): boolean {
	return embedder?.baseUrl === undefined && embedder?.id?.startsWith("native-multimodal:") === true;
}

/** Strip `native:` / `native-multimodal:` from a native embedder id. */
export function stripNativeEmbedderPrefix(id: string): string {
	if (id.startsWith("native-multimodal:")) return id.slice("native-multimodal:".length);
	if (id.startsWith("native:")) return id.slice("native:".length);
	return id;
}

/** Default output dimension for well-known native embedder ids. */
export function defaultNativeEmbedderDimension(id: string): number {
	const model = stripNativeEmbedderPrefix(id).toLowerCase();
	if (model === "google/embeddinggemma-2") return MULTIMODAL_EMBEDDINGGEMMA2_DIMENSION;
	if (model === "qwen/qwen3-embedding-0.6b") return 1024;
	return DEFAULT_MINSYNC_EMBEDDER_DIMENSION;
}

/** True when SPLADE sparse encoding is explicitly disabled (`sparse.id === "none"`). */
export function isSparseDisabled(sparse: MinSyncSparseConfig | undefined): boolean {
	return sparse?.id === NONE_SPARSE_ID;
}

/** True when both dense and SPLADE are disabled: zero-ML BM25-only workspace. */
export function isBm25OnlyConfig(
	embedder: MinSyncEmbedderConfig | undefined,
	sparse: MinSyncSparseConfig | undefined,
): boolean {
	return isSparseOnlyEmbedder(embedder) && isSparseDisabled(sparse);
}

/** True when BM25 is enabled (defaults to true when omitted). */
export function isBm25Enabled(bm25: MinSyncBm25Config | undefined): boolean {
	return bm25?.enabled !== false;
}

/** The `[sparse].id` an initialized workspace was built with, or undefined when absent. */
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

/** The `[bm25]` section an initialized workspace was built with, or undefined when absent. */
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

/** The `[embedder].id` an initialized workspace was built with, or undefined when there is no config. */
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

/**
 * MinSync config.toml lives at `<workspace>/.minsync/config.toml`.
 * After `minsync init` runs, we rewrite allowlisted embedder fields so
 * the caller's configuration wins over init defaults.
 */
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

/**
 * Atomically rewrite allowlisted embedder fields in MinSync config.toml.
 * Reads the existing file, merges the allowlisted fields from `embedder`,
 * and writes the result back. Only fields present on `embedder` are applied;
 * absent fields are left untouched.
 *
 * Allowlisted [embedder] fields: id, base_url, query_prefix, passage_prefix,
 * batch_size, max_retries, max_concurrent, timeout_seconds (from timeoutMs / 1000 ceil).
 * Dimension is written under [vectorstore.options] as `dimension`.
 * `managed.maxChunkSize` goes to [chunker.options]. The `[lexical]` table of a BM25-era workspace is removed: MinSync
 * 0.6 replaced BM25 with SPLADE sparse retrieval and migrates such an index in place on its next sync.
 *
 * Returns true if the file was rewritten, false if the file does not exist.
 */
export function rewriteEmbedderConfig(
	workspacePath: string,
	embedder: MinSyncEmbedderConfig,
	managed: {
		readonly maxChunkSize?: number;
		readonly sparse?: MinSyncSparseConfig;
		readonly bm25?: MinSyncBm25Config;
		/** `[sync] max_file_bytes`: the largest file MinSync reads or hashes (its default is 64 MiB). */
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
