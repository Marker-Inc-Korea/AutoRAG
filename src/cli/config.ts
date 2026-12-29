import { randomUUID } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, unlinkSync, writeFileSync } from "node:fs";
import { basename, dirname, isAbsolute, join, resolve } from "node:path";
import { type Api, InMemoryCredentialStore, type Model } from "@earendil-works/pi-ai";
import { getEnvApiKey } from "@earendil-works/pi-ai/compat";
import { getAgentDir, ModelRuntime, SettingsManager } from "@earendil-works/pi-coding-agent";
import type { AutoRAGAgentOptions, AutoRAGRefreshLimits, AutoRAGRetrievalLimits } from "../agent/agent.ts";
import type { AudioParseAgentOptions } from "../agent/audio-parse-runtime.ts";
import {
	IMAGE_GENERATION_QUALITIES,
	type ImageGenerationConfig,
	type ImageGenerationQuality,
} from "../agent/image-generation-tool.ts";
import { type IndexSchedule, validateIndexSchedule } from "../agent/index-schedule.ts";
import type { IndexingScope } from "../agent/indexing-tool.ts";
import type { JevToolOptions } from "../agent/jev-extension.ts";
import {
	type LoadLocalAutoRAGModelOptions,
	type LocalAutoRAGModel,
	loadLocalAutoRAGModel,
} from "../agent/local-model.ts";
import {
	DEFAULT_PERMISSION_MODE,
	PERMISSION_MODES,
	type PermissionMode,
	parsePermissionMode,
} from "../agent/permission-gate.ts";
import type { DecompositionModel } from "../agent/query-decomposition.ts";
import type { SearchDocumentDiagnostic } from "../agent/search-documents.ts";
import { SLLM_BACKEND, type SllmDecisionModel } from "../agent/sllm-decision.ts";
import {
	applyWombatConnectionToDatasources,
	readWombatConnectionsFromDatasources,
	type WombatConnectionSnapshot,
} from "../agent/wombat-tool.ts";
import { refreshDazziCatalog } from "../cloud/catalog-refresh.ts";
import {
	DAZZI_INPUT_LIMITS,
	PROVIDER_ID as DAZZI_PROVIDER_ID,
	DEFAULT_DAZZI_CHAT_MODEL_ID,
	DEFAULT_DAZZI_QUERY_DECOMPOSITION_MODEL_ID,
	DEFAULT_DAZZI_TRANSCRIPTION_MODEL_ID,
} from "../cloud/config.ts";
import { isDazziSignedIn, readDazziLoginToken } from "../cloud/credential.ts";
import { registerDazziProvider } from "../cloud/provider.ts";
import { resolveAutoRAGHome } from "../config/home.ts";
import { embeddingEndpointSource } from "../datasource/embedding-env.ts";
import { discrawlEmbeddingRuntimeFor } from "../datasource/skills/discrawl/embedding.ts";
import { buildDatasourceSkills, type DatasourcesConfig } from "../datasource/skills/factory.ts";
import { wombatMirrorDir } from "../datasource/skills/wombat/index.ts";
import { createEmbedderFromConfig } from "../embedding/index.ts";
import { buildExtensionDatasourceSkills } from "../extensions/loader.ts";
import { acquireFileLock, type FileLockHandle } from "../filesystem/file-lock.ts";
import { isGlobExclusion, resolveAllowExcludedToolAccess } from "../filesystem/path-exclusions.ts";
import type { HtMemConfig, HtMemDevice } from "../htmem/types.ts";
import { LanguageError, type LanguageTag, normalizeLanguages } from "../language.ts";
import type { LtrSettings } from "../ltr/manager.ts";
import { type MessagingConfig, MessagingConfigError, normalizeMessagingConfig } from "../messaging/index.ts";
import { resolveMinSyncBinary } from "../minsync/binary.ts";
import {
	type EnsureMinSyncBinaryOptions,
	type MinSyncBm25Config,
	type MinSyncEmbedderConfig,
	type MinSyncSparseConfig,
	SUPPORTED_MINSYNC_BM25_LANGUAGES,
} from "../minsync/index.ts";
import { renameWithRetry } from "../mirror/atomic-write.ts";
import {
	DEFAULT_LOCAL_AUDIO_TRANSCRIPTION_MODEL,
	LOCAL_AUDIO_TRANSCRIPTION_PROVIDER,
} from "../parser/audio-transcribe.ts";
import {
	configureSecretRedaction,
	PII_REDACTION_MODES,
	type PiiRedactionMode,
	type SecretRedactionSettings,
} from "../privacy/index.ts";
import {
	OPENROUTER_PROVIDER_ID,
	refreshOpenRouterCatalog,
	registerOpenRouterDynamicCatalog,
	registerUpstageProvider,
} from "../providers/index.ts";
import { MAX_FUSION_DEPTH, MAX_PER_RECORD, type RecordCutOptions } from "../retrieval/record-cut.ts";
import {
	DECISION_RERANK_PROVIDER,
	DEFAULT_RERANK_PROVIDER,
	DEFAULT_RERANK_TOP_N,
	defaultRerankApiKeyEnv,
	SUPPORTED_RERANK_PROVIDERS,
} from "../retrieval/rerank.ts";
import { isSearchProviderId } from "../web/search/types.ts";
import {
	getProviderEnvKeys,
	hasProviderCredentialAsync,
	hasStoredCredentialForProvider,
	isEnvironmentOnlyAuth,
	resolveProviderEnvCredential,
	selectAvailableProviderChatModel,
	selectDefaultDecisionBackend,
	selectProviderCatalogModel,
} from "./provider-defaults.ts";

export const DEFAULT_CONFIG_FILENAME = "config.json";
export const LEGACY_CONFIG_FILENAME = "autorag.config.json";
export {
	AUTORAG_HOME_ENV,
	AUTORAG_HOME_POINTER_FILENAME,
	autoRAGHomePointerPath,
	defaultAutoRAGHome,
	readAutoRAGHomePointer,
	resolveAutoRAGHome,
	rewriteRelocatedConfigPaths,
	writeAutoRAGHomePointer,
} from "../config/home.ts";

const CONFIG_LOCK_RETRY_MS = 10;
const CONFIG_LOCK_TIMEOUT_MS = 10_000;
const CONFIG_LOCK_STALE_MS = 30_000;

export class ConfigError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "ConfigError";
	}
}

/**
 * Typed MinSync method config persisted in `config.json`. Missing `enabled`
 * means enabled (true); `autoInstall` defaults to true. `embedder` carries
 * the MinSync vector embedder settings validated by {@link normalizeEmbedder}.
 */
export interface MinSyncMethodConfig {
	/** Accepted as `true` so existing configs load; `false` is rejected, MinSync is required. */
	enabled?: true;
	autoInstall?: boolean;
	workspacePath?: string;
	maxChunkSize?: number;
	installer?: Omit<EnsureMinSyncBinaryOptions, "root">;
	embedder?: MinSyncEmbedderConfig;
	sparse?: MinSyncSparseConfig;
	bm25?: MinSyncBm25Config;
}

const MINSYNC_REQUIRED_MESSAGE =
	"MinSync is required and cannot be disabled; remove `minSync: false` / `minSync.enabled: false` from the config.";

/** Indexing method config as it appears in a raw config file (before normalization). */
export interface RawIndexingMethods {
	minSync?: MinSyncMethodConfig | false;
}

/** Result of {@link normalizeIndexingConfig}: always fully populated. */
export interface NormalizedIndexingConfig {
	minSync: MinSyncMethodConfig;
}

/**
 * Web tools (`web_search` + `web_fetch`) config. Secrets never appear here:
 * the shipped chain is credential-free (model-native providers reuse the
 * agent's resolved model credentials; perplexity/parallel need nothing), and
 * the only env-gated option is a self-hosted SEARXNG_ENDPOINT.
 */
export interface WebSearchCliConfig {
	enabled?: boolean;
	provider?: string;
	order?: string[];
	exclude?: string[];
	/** Per-provider transport hard timeout in seconds (1-300). */
	timeoutSeconds?: number;
	fetch?:
		| {
				enabled?: boolean;
				/** Total page fetch/render timeout in seconds (1-300). */
				timeoutSeconds?: number;
		  }
		| false;
}

/**
 * Decision-model config. The decision model is required: an absent section or `{}` uses
 * {@link defaultJevBackend}, and there is no opt-out. It is either Jev (`backend` names `dazzi` or a pi
 * provider with decision models) or the small chat LLM (`backend: "sllm"`, see {@link JevCliConfig.sllm}).
 * Secrets never appear here: a pi provider's credential comes from its
 * environment variable (`OPENROUTER_API_KEY`, `OPENAI_API_KEY`, ...) or pi's
 * `auth.json`, and the hosted Dazzi Models `dazzi` backend uses the credential
 * stored by `/login`.
 */
export interface PrivacyCliConfig extends SecretRedactionSettings {
	readonly allowExcludedToolAccess?: boolean;
}

export interface JevCliConfig {
	/**
	 * `dazzi`, or a pi provider with decision models: `openrouter`, `openai`, `typesafe`,
	 * `vercel-ai-gateway`, `cloudflare-workers-ai`, `opencode`, or `bivia` (`autorag models list --decision`).
	 * `sllm` decides with the small chat LLM ({@link JevCliConfig.sllm}) and never calls Jev.
	 */
	backend?: string;
	/** Jev model id within the backend, e.g. `openai/gpt-6-luna-decisions` on OpenRouter. Not valid with `backend: "sllm"`. */
	model?: string;
	/** Escalate verdicts below this confidence (0-1). Default: per-source thresholds. */
	confidenceThreshold?: number;
	/**
	 * The small chat LLM (sLLM). It is the decision model when `backend` is `sllm`, and otherwise the
	 * fallback a session moves to when Jev is unavailable. Absent or `{}` uses the question-decomposition model.
	 */
	sllm?: JevSllmConfig;
	/** Move to the sLLM when Jev is unavailable. Default true; `false` fails the session instead. Ignored with `backend: "sllm"`. */
	fallback?: boolean;
}

/** The sLLM; same model reference shape and auth rules as the top-level `model`. */
export interface JevSllmConfig {
	model?: AgentModelConfig;
}

/** Question-decomposition config. Secrets stay in env/pi auth like the main model. */
export interface QueryDecompositionConfig {
	/** Dedicated decomposition model; same shape and auth rules as the top-level `model`. */
	model?: AgentModelConfig;
}

/** Opt-in learning-to-rank serving and retraining. See docs/retrieval/learning-to-rank.md. */
export interface LtrConfig {
	/** Reorder the baseline with a trained model. Default false. */
	enabled?: boolean;
	/** A model id from `autorag ltr list`, or `latest` (default): the newest model that passed its holdout gate. */
	model?: string;
	/** Let the agent retrain by itself once enough new searches were logged. Default off. */
	autoTrain?: {
		enabled?: boolean;
		/** New logged runs since the last training attempt before the next one. @default 200 */
		minNewRuns?: number;
	};
}

/** Visual-rich page gating + VLM/OCR mirror extraction config (opt-in). */
export interface VisualParseGateCliConfig {
	/** Vision decision backend: `bivia`, `openrouter`, `openai`, `typesafe`, `cloudflare-workers-ai`, or `dazzi`. */
	backend?: string;
	/** Decision model id within `backend`, e.g. `dec-1` on Bivia or `typesafe/jev-1.14` on OpenRouter. */
	model?: string;
	/** Calibrated P(visually_rich) threshold in (0, 1]. Default 0.6. */
	threshold?: number;
}

export interface VisualParseExtractorCliConfig {
	/** Extraction engine for visually-rich pages: `"vlm"` (vision LLM) or `"ocr"` (local OCR). */
	kind: "vlm" | "ocr";
	/** Vision chat model reference for `kind: "vlm"`. Default: `dazzi` / `z-ai/glm-5.3-flash` (needs the Dazzi Models sign-in). */
	model?: AgentModelConfig;
	/** Local OCR engine when `kind` is `"ocr"` (`"auto"` | `"kordoc"` | `"tesseract"`). */
	engine?: "auto" | "kordoc" | "tesseract";
	/** Document languages for `"ocr"` extraction; inherits global `languages` when omitted. */
	languages?: LanguageTag[];
	/** Per-page extraction timeout in milliseconds. */
	timeoutMs?: number;
}

export interface VisualParseOcrCliConfig {
	/**
	 * `"auto"` (PP-OCRv5 for ko/en else Tesseract), `"kordoc"` (PP-OCRv5), `"tesseract"`,
	 * `"api"` (official provider OCR/document-parsing API: Mistral OCR, NVIDIA Nemotron Parse, Upstage Document Parse, Z.AI GLM-OCR),
	 * or `"vlm"` (generic remote vision model used as an OCR transcriber).
	 */
	engine?: "auto" | "kordoc" | "tesseract" | "api" | "vlm";
	/** Remote OCR model reference: required when `engine` is `"api"` (official OCR API); for `"vlm"` (vision chat model) it defaults to the extractor's model, else `dazzi` / `z-ai/glm-5.3-flash`. */
	model?: AgentModelConfig;
	/** Document languages for local OCR; inherits global `languages` when omitted. */
	languages?: LanguageTag[];
	/** Per-page OCR timeout in milliseconds. */
	timeoutMs?: number;
}

export interface VisualParseCliConfig {
	/** `false` disables visual-rich mirror enrichment; missing means enabled when the block is present. */
	enabled?: boolean;
	/** Calibrated P(visually_rich) threshold in (0, 1] for the unified decision model (`jev`). Default 0.6. */
	threshold?: number;
	/** Optional gate override (defaults to the single configured `jev` decision model). */
	gate?: VisualParseGateCliConfig;
	extractor?: VisualParseExtractorCliConfig;
	/** Independent OCR configuration for `ocr`-routed pages (local engine, remote OCR model, or `false` to disable). */
	ocr?: VisualParseOcrCliConfig | false;
	embeddedImages?: boolean;
	/** Cap on pages inspected per document (default 50). */
	maxPagesPerFile?: number;
	/** Maximum width in pixels for rendered pages (default 1024). */
	maxWidthPx?: number;
	/** Max concurrent VLM extraction API calls (default 8). */
	concurrency?: number;
	/** Max concurrent vision decision-gate API calls (default 12). */
	gateConcurrency?: number;
	/** Max concurrent local OCR workers (default 2). */
	ocrConcurrency?: number;
	/** Max files visually enriched concurrently across a batch (default 3). */
	fileConcurrency?: number;
}

/**
 * Post-merge reranking config. Opt-in: reranking runs only when a `model` is named, and a block without one is treated
 * as off (reported once at startup). `provider` is `openrouter` (default) or the hosted Dazzi Models plan (`dazzi`).
 * OpenRouter reads its key from `apiKeyEnv`; Dazzi uses the credential stored by `/login`. Secrets never appear
 * here, only the environment-variable name that holds a provider API key.
 */
export interface RerankConfig {
	/** `false` disables reranking. Missing means enabled when the block is present and names a model. */
	enabled?: boolean;
	/** Provider id (`openrouter` or `dazzi`). @default "openrouter" */
	provider?: string;
	/** Wire model id. Required to turn reranking on; there is no default model. */
	model?: string;
	/** Environment variable holding the provider API key (`openrouter` only). @default "OPENROUTER_API_KEY" */
	apiKeyEnv?: string;
	/** Override the provider base URL (e.g. a gateway); for `dazzi`, the API base including `/v1`. */
	baseUrl?: string;
	/** Return only the top N merged results. @default 25 (DEFAULT_RERANK_TOP_N) */
	topN?: number;
	/** Per-request timeout in milliseconds. */
	timeoutMs?: number;
}

export interface AgentModelConfig {
	/** Provider identity used for auth lookup and Model.provider (e.g. openrouter, fireworks, ollama). */
	provider: string;
	/** Wire model id sent to the provider API. */
	id: string;
	/** Optional display name; defaults to id when omitted. */
	name?: string;
	/**
	 * API wire format. Required only when `baseUrl` is set and you need something
	 * other than the default `openai-completions`.
	 */
	api?: Api;
	/**
	 * Endpoint base URL. For a pi-ai catalog `provider/id`, it overrides only the
	 * catalog endpoint and keeps the catalog's reasoning, compat, and limits. For an
	 * id outside the catalog, AutoRAG builds a generic Model from this config.
	 * Omit for catalog/local models that use the catalog endpoint.
	 */
	baseUrl?: string;
	/**
	 * Environment variable name holding the API key (never the secret itself).
	 * Defaults to `${PROVIDER}_API_KEY` when `baseUrl` is set.
	 */
	apiKeyEnv?: string;
	reasoning?: boolean;
	input?: Array<"text" | "image">;
	contextWindow?: number;
	maxTokens?: number;
}

export interface CliConfig {
	/** Absolute path of the config file this config was resolved from (it may not exist yet). */
	configPath?: string;
	searchPaths: string[];
	workspacePath: string;
	memoryPath: string;
	languages?: string[];
	model?: AgentModelConfig;
	minSync?: MinSyncMethodConfig;
	lightfind?:
		| {
				enabled?: boolean;
				binaryPath?: string;
				timeoutMs?: number;
				startupTimeoutMs?: number;
				indexTimeoutMs?: number;
				watch?: boolean;
		  }
		| false;
	webSearch?: WebSearchCliConfig;
	/**
	 * Outbound channels behind the `send_message` tool: chats, channels, and email addresses the agent may message
	 * when the user asks. Each channel names the environment variable that holds its secret; the secret itself never
	 * appears here. Absent means the tool is not offered.
	 */
	messaging?: MessagingConfig;
	/**
	 * Jev, the required decision model: query routing, the decomposition
	 * check, the post-fast-answer follow-up check, citation and evidence
	 * judgment, the `auto` permission gate, and the `jev` tool. Absent or `{}`
	 * uses the default backend. Secrets never appear here: `jev-use` reads the
	 * backend key from its own environment variable.
	 */
	jev?: JevCliConfig;
	/**
	 * Question decomposition for the Jev query pipeline. `model` names the LLM
	 * that splits one question into at most five search queries; absent or `{}`
	 * uses {@link defaultQueryDecompositionModel}, and `false` lets the
	 * agent's own model decompose.
	 */
	queryDecomposition?: QueryDecompositionConfig | false;
	/**
	 * Disk permission mode for the agent: `readonly` (default; OS-sandboxed read-only `bash` and write/edit/mutating
	 * tools blocked) or `full` (unrestricted read/write). `--permission-mode` and `AUTORAG_PERMISSION_MODE` override the file.
	 */
	permissionMode?: PermissionMode;
	/** Post-merge reranking. Absent ⇒ reranking disabled. `false` disables it. */
	rerank?: RerankConfig | false;
	/** Opt-in visual-rich page gating (Bivia/Jev vision decision model) + VLM/OCR supplementary mirror extraction. */
	visualParse?: VisualParseCliConfig | false;
	audioParse?: AudioParseAgentOptions | false;
	imageGeneration?: ImageGenerationConfig | false;
	/**
	 * Secret masking (API keys, passwords, one-time codes). Off by default for the CLI, TUI, library and app, because
	 * scanning costs time; on by default for the MCP server, which hands text to a remote agent.
	 * `AUTORAG_REDACT_SECRETS=0|1` overrides both.
	 */
	privacy?: PrivacyCliConfig;
	parserOptions?: Record<string, unknown>;
	dupey?: {
		enabled?: boolean;
		binaryPath?: string;
		timeoutMs?: number;
	};
	excludeExactDuplicates?: boolean;
	/** Learning-to-rank training log beside the memory file. Default on; `false` stops logging. */
	rankingLog?: boolean;
	/**
	 * Opt-in learning-to-rank serving. Absent or `enabled: false` leaves the retrieval order exactly as before.
	 * `model` is a trained model id (`autorag ltr list`) or `latest` (the default: the newest model that passed
	 * its holdout gate). `autoTrain` lets the agent retrain on its own once the log has grown.
	 */
	ltr?: LtrConfig;
	htmem?: HtMemConfig;
	/** Filee command line behind the `convert_files` tool. `enabled: false` removes the conversion tools. */
	filee?: {
		enabled?: boolean;
		binaryPath?: string;
		/** Download the pinned filee-cli into `<AUTORAG_HOME>/tools` when none is found. Default true. */
		autoInstall?: boolean;
		timeoutMs?: number;
		/** Folder for Filee's own settings and engines (`FILEE_DATA_DIR`); default is Filee's per-user folder. */
		dataDir?: string;
	};
	/** Absolute or workspace-relative files/directories omitted from local indexing. */
	excludePaths?: string[];
	/** Hard caps on retrieval, baseline prefetch, and model-facing candidate lists. */
	limits?: AutoRAGRetrievalLimits;
	/** Refresh limits (delete-ratio valve, walk caps) and `transientRetries` (default 3, EMFILE/EBUSY/EIO/ETIMEDOUT per file). */
	refresh?: AutoRAGRefreshLimits;
	/** Datasource skill configuration (skill name → config). */
	datasources?: DatasourcesConfig;
}

export interface ResolveConfigInput {
	flags: Record<string, string | boolean | undefined>;
	env?: NodeJS.ProcessEnv;
	cwd?: string;
	readOnly?: boolean;
	/**
	 * Mode when no flag, environment variable, or config file sets one. Commands that run with nobody to approve
	 * (`search`) or through a remote bridge pass `full`; the interactive TUI leaves it to the default (`auto`).
	 */
	defaultPermissionMode?: PermissionMode;
}

export interface ResolvedConfigPath {
	configPath: string;
	explicit: boolean;
	legacyPath?: string;
}

export function resolveConfigPath(input: ResolveConfigInput): ResolvedConfigPath {
	const flags = input.flags;
	const env = input.env ?? process.env;
	const cwd = input.cwd ?? process.cwd();

	const flagConfig = flags.config;
	if (typeof flagConfig === "string" && flagConfig.length > 0) {
		return { configPath: flagConfig, explicit: true };
	}
	const envConfig = env.AUTORAG_CONFIG;
	if (typeof envConfig === "string" && envConfig.length > 0) {
		return { configPath: envConfig, explicit: true };
	}
	return {
		configPath: join(resolveAutoRAGHome(env), DEFAULT_CONFIG_FILENAME),
		explicit: false,
		legacyPath: join(cwd, LEGACY_CONFIG_FILENAME),
	};
}

function readConfigFile(configPath: string, explicit: boolean): Partial<CliConfig> | undefined {
	let exists: boolean;
	try {
		exists = existsSync(configPath);
	} catch {
		exists = false;
	}
	if (!exists) {
		if (explicit) {
			throw new ConfigError(`Config file not found: ${configPath}`);
		}
		return undefined;
	}
	let text: string;
	try {
		text = readFileSync(configPath, "utf8");
	} catch (err) {
		throw new ConfigError(`Failed to read config file: ${(err as Error).message}`);
	}
	let parsed: unknown;
	try {
		parsed = JSON.parse(text);
	} catch (err) {
		throw new ConfigError(`Failed to parse config file: ${(err as Error).message}`);
	}
	if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
		throw new ConfigError("Config file must be a JSON object");
	}
	return parsed as Partial<CliConfig>;
}

function isEexistError(error: unknown): boolean {
	return typeof error === "object" && error !== null && "code" in error && error.code === "EEXIST";
}

function isEnoentError(error: unknown): boolean {
	return typeof error === "object" && error !== null && "code" in error && error.code === "ENOENT";
}

function removeFileIfPresent(path: string): void {
	try {
		unlinkSync(path);
	} catch (error) {
		if (!isEnoentError(error)) throw error;
	}
}
function acquireConfigWriteLock(configPath: string): FileLockHandle {
	return acquireFileLock(`${configPath}.lock`, {
		timeoutMs: CONFIG_LOCK_TIMEOUT_MS,
		staleMs: CONFIG_LOCK_STALE_MS,
		retryMs: CONFIG_LOCK_RETRY_MS,
		timeoutError: () => new ConfigError(`Timed out waiting to write config file: ${configPath}`),
	});
}

function replaceFileAtomically(
	path: string,
	contents: string | NodeJS.ArrayBufferView,
	assertCommitAllowed?: () => void,
): void {
	const temporaryPath = join(dirname(path), `.${basename(path)}.${process.pid}.${randomUUID()}.tmp`);
	try {
		writeFileSync(temporaryPath, contents, { encoding: "utf8", flag: "wx", flush: true, mode: 0o600 });
		assertCommitAllowed?.();
		renameWithRetry(temporaryPath, path);
	} finally {
		removeFileIfPresent(temporaryPath);
	}
}

function migrateLegacyConfig(configPath: string, legacyPath: string): Partial<CliConfig> | undefined {
	if (existsSync(configPath) || !existsSync(legacyPath)) return undefined;
	const legacy = readConfigFile(legacyPath, true);
	const legacyBytes = readFileSync(legacyPath);
	const migrated = normalizeLegacyConfigPaths(legacy ?? {}, dirname(legacyPath));
	const migratedPathsUnchanged =
		legacy?.workspacePath === migrated.workspacePath &&
		legacy?.memoryPath === migrated.memoryPath &&
		JSON.stringify(legacy?.searchPaths) === JSON.stringify(migrated.searchPaths) &&
		JSON.stringify(legacy?.excludePaths) === JSON.stringify(migrated.excludePaths);
	const migratedBytes = migratedPathsUnchanged ? legacyBytes : `${JSON.stringify(migrated, null, 2)}\n`;
	mkdirSync(dirname(configPath), { recursive: true });
	const lock = acquireConfigWriteLock(configPath);
	try {
		const winner = readConfigFile(configPath, false);
		if (winner !== undefined) return winner;
		try {
			replaceFileAtomically(configPath, migratedBytes, lock.assertOwned);
		} catch (error) {
			if (isEexistError(error)) {
				const concurrentWinner = readConfigFile(configPath, false);
				if (concurrentWinner !== undefined) return concurrentWinner;
			}
			throw error;
		}
	} finally {
		lock.release();
	}
	return migrated;
}
/**
 * Read-only config loading for health: never migrate, write, or lock. When the
 * implicit home config is missing but a legacy cwd config exists, read the
 * legacy file and normalize its paths in memory only.
 */
function resolveConfigFileReadOnly(
	configPath: string,
	explicit: boolean,
	legacyPath: string | undefined,
): Partial<CliConfig> {
	const home = readConfigFile(configPath, explicit);
	if (home !== undefined) return home;
	if (explicit || legacyPath === undefined) return {};
	const legacy = readConfigFile(legacyPath, false);
	if (legacy === undefined) return {};
	return normalizeLegacyConfigPaths(legacy, dirname(legacyPath));
}

function resolveSearchPaths(searchPaths: readonly string[], origin: string): string[] {
	return searchPaths.map((searchPath) => resolvePersistedPath(searchPath, origin));
}

/**
 * wombat parses coding-agent sessions into a text mirror and has MinSync embed it. That mirror sits under the home
 * directory, so a `searchPaths` entry that covers it would make the local-file index parse, chunk and embed every
 * conversation a second time under a file path. The datasource owns those conversations; the local index leaves
 * the mirror out.
 */
function wombatMirrorExclusions(datasources: CliConfig["datasources"]): string[] {
	const mirrors: string[] = [];
	for (const [name, raw] of Object.entries(datasources ?? {})) {
		if (raw === false || (typeof raw === "object" && raw !== null && raw.enabled === false)) continue;
		const entry = typeof raw === "object" && raw !== null ? raw : undefined;
		if ((entry?.type ?? name) !== "wombat") continue;
		const connector = entry?.connector as { dataDir?: unknown; env?: Record<string, string | undefined> } | undefined;
		mirrors.push(
			wombatMirrorDir({
				...(typeof connector?.dataDir === "string" ? { dataDir: connector.dataDir } : {}),
				...(connector?.env === undefined ? {} : { env: connector.env }),
			}),
		);
	}
	return mirrors;
}

function resolveExcludePaths(value: unknown, origin: string): string[] | undefined {
	if (value === undefined) return undefined;
	if (!Array.isArray(value) || value.some((path) => typeof path !== "string" || path.length === 0)) {
		throw new ConfigError("Config field 'excludePaths' must be a non-empty string array");
	}
	// A glob (`**/node_modules/**`) matches absolute paths anywhere; resolving it against the workspace would pin it
	// to one directory and it would silently stop matching.
	return (value as string[]).map((entry) => (isGlobExclusion(entry) ? entry : resolvePersistedPath(entry, origin)));
}

function resolvePersistedPath(path: string, origin: string): string {
	return isAbsolute(path) ? path : resolve(origin, path);
}

/** Normalize inherited legacy paths against the legacy workspace, not the caller's cwd. */
export function normalizeLegacyConfigPaths(partial: Partial<CliConfig>, origin: string): Partial<CliConfig> {
	const workspacePath = resolvePersistedPath(partial.workspacePath ?? ".", origin);
	const excludePaths = resolveExcludePaths(partial.excludePaths, workspacePath);
	return {
		...partial,
		workspacePath,
		...(partial.searchPaths === undefined
			? {}
			: { searchPaths: resolveSearchPaths(partial.searchPaths, workspacePath) }),
		...(excludePaths === undefined ? {} : { excludePaths }),
		...(partial.memoryPath === undefined
			? {}
			: { memoryPath: resolvePersistedPath(partial.memoryPath, workspacePath) }),
	};
}

function parseCsv(value: string | undefined): string[] | undefined {
	if (typeof value !== "string" || value.length === 0) return undefined;
	const parts = value
		.split(",")
		.map((part) => part.trim())
		.filter((part) => part.length > 0);
	return parts.length > 0 ? parts : undefined;
}

function flagString(flags: Record<string, string | boolean | undefined>, key: string): string | undefined {
	const value = flags[key];
	if (typeof value === "string" && value.length > 0) return value;
	return undefined;
}

function envString(env: NodeJS.ProcessEnv, key: string): string | undefined {
	const value = env[key];
	if (typeof value === "string" && value.length > 0) return value;
	return undefined;
}

function normalizeConfigLanguages(raw: unknown): LanguageTag[] {
	try {
		return normalizeLanguages(raw);
	} catch (error) {
		if (error instanceof LanguageError) throw new ConfigError(error.message);
		throw error;
	}
}

const AGENT_MODEL_APIS = new Set<Api>([
	"openai-completions",
	"openai-responses",
	"anthropic-messages",
	"openai-codex-responses",
	"azure-openai-responses",
]);

const AGENT_MODEL_INPUTS = new Set(["text", "image"]);

function modelReference(value: unknown, path: string): AgentModelConfig | undefined {
	if (value === undefined) return undefined;
	if (typeof value !== "object" || value === null || Array.isArray(value)) {
		throw new ConfigError(`${path} must be an object with provider and id`);
	}
	const record = value as Record<string, unknown>;
	const allowed = new Set([
		"provider",
		"id",
		"name",
		"api",
		"baseUrl",
		"apiKeyEnv",
		"reasoning",
		"input",
		"contextWindow",
		"maxTokens",
	]);
	for (const key of Object.keys(record)) {
		if (!allowed.has(key)) {
			throw new ConfigError(`${path}.${key} is not a recognized agent model field`);
		}
	}
	if (typeof record.provider !== "string" || record.provider.trim() === "") {
		throw new ConfigError(`${path}.provider must be a non-empty string`);
	}
	if (typeof record.id !== "string" || record.id.trim() === "") {
		throw new ConfigError(`${path}.id must be a non-empty string`);
	}
	const out: AgentModelConfig = {
		provider: record.provider.trim(),
		id: record.id.trim(),
	};
	if (record.name !== undefined) {
		if (typeof record.name !== "string" || record.name.trim() === "") {
			throw new ConfigError(`${path}.name must be a non-empty string`);
		}
		out.name = record.name.trim();
	}
	if (record.api !== undefined) {
		if (typeof record.api !== "string" || !AGENT_MODEL_APIS.has(record.api as Api)) {
			throw new ConfigError(`${path}.api must be one of: ${[...AGENT_MODEL_APIS].join(", ")}`);
		}
		out.api = record.api as Api;
	}
	if (record.baseUrl !== undefined) {
		if (typeof record.baseUrl !== "string" || record.baseUrl.trim() === "") {
			throw new ConfigError(`${path}.baseUrl must be a non-empty string`);
		}
		out.baseUrl = record.baseUrl.trim();
	}
	if (record.apiKeyEnv !== undefined) {
		if (out.provider === DAZZI_PROVIDER_ID) {
			throw new ConfigError(
				`${path}.apiKeyEnv is not supported for provider "${DAZZI_PROVIDER_ID}": it uses the credential stored by /login`,
			);
		}
		if (typeof record.apiKeyEnv !== "string" || !/^[A-Za-z_][A-Za-z0-9_]*$/.test(record.apiKeyEnv)) {
			throw new ConfigError(`${path}.apiKeyEnv must match /^[A-Za-z_][A-Za-z0-9_]*$/`);
		}
		out.apiKeyEnv = record.apiKeyEnv;
	}
	if (record.reasoning !== undefined) {
		if (typeof record.reasoning !== "boolean") {
			throw new ConfigError(`${path}.reasoning must be a boolean`);
		}
		out.reasoning = record.reasoning;
	}
	if (record.input !== undefined) {
		if (!Array.isArray(record.input) || record.input.length === 0) {
			throw new ConfigError(`${path}.input must be a non-empty array of "text" | "image"`);
		}
		const input: Array<"text" | "image"> = [];
		for (const item of record.input) {
			if (typeof item !== "string" || !AGENT_MODEL_INPUTS.has(item)) {
				throw new ConfigError(`${path}.input must contain only "text" and/or "image"`);
			}
			input.push(item as "text" | "image");
		}
		out.input = input;
	}
	if (record.contextWindow !== undefined) {
		if (
			typeof record.contextWindow !== "number" ||
			!Number.isInteger(record.contextWindow) ||
			record.contextWindow <= 0
		) {
			throw new ConfigError(`${path}.contextWindow must be a positive integer`);
		}
		out.contextWindow = record.contextWindow;
	}
	if (record.maxTokens !== undefined) {
		if (typeof record.maxTokens !== "number" || !Number.isInteger(record.maxTokens) || record.maxTokens <= 0) {
			throw new ConfigError(`${path}.maxTokens must be a positive integer`);
		}
		out.maxTokens = record.maxTokens;
	}
	return out;
}

function applyRoleFlagOverrides(
	fileRef: AgentModelConfig | undefined,
	provider: string | undefined,
	id: string | undefined,
	path: string,
): AgentModelConfig | undefined {
	if (provider === undefined && id === undefined) return fileRef;
	if (provider === undefined || id === undefined) {
		throw new ConfigError(`${path} requires both provider and id`);
	}
	if (fileRef !== undefined && fileRef.provider === provider && fileRef.id === id) {
		return fileRef;
	}
	// Flag overrides replace the role with a catalog-style provider/id pair.
	return { provider, id };
}

function pickString(
	flags: Record<string, string | boolean | undefined>,
	env: NodeJS.ProcessEnv,
	flagKey: string,
	envKey: string,
	fileValue: string | undefined,
): string | undefined {
	return flagString(flags, flagKey) ?? envString(env, envKey) ?? fileValue;
}

const API_KEY_ENV_PATTERN = /^[A-Za-z_][A-Za-z0-9_]*$/;
const POSITIVE_INT_FIELDS = ["dimension", "timeoutMs", "batchSize", "maxRetries", "maxConcurrent"] as const;
const EMBEDDER_ALLOWLIST = new Set<string>([
	"id",
	"baseUrl",
	"apiKeyEnv",
	"dimension",
	"queryPrefix",
	"passagePrefix",
	"timeoutMs",
	"batchSize",
	"maxRetries",
	"maxConcurrent",
]);

/**
 * `profile` selected AutoRAG's own llama-server runtime, which no longer exists. Configs written by
 * `autorag setup` may still carry it next to the GGUF file name as `id`; both are dropped on read so the
 * embedder falls back to MinSync's local Qwen3 instead of failing every command.
 */
const EMBEDDER_LEGACY_IGNORED = new Set<string>(["profile"]);
const LEGACY_GGUF_ID_PATTERN = /\.gguf$/i;

/**
 * Normalize and validate a raw MinSync embedder config object.
 * Rejects unknown fields (e.g. `extraArgs`), invalid `apiKeyEnv` names, and
 * non-positive numeric fields. Returns a cleaned {@link MinSyncEmbedderConfig}.
 */
export function normalizeEmbedder(raw: unknown, path: string): MinSyncEmbedderConfig {
	if (raw === undefined || raw === null) return {};
	if (typeof raw !== "object" || Array.isArray(raw)) {
		throw new ConfigError(`${path} must be an object`);
	}
	const record = raw as Record<string, unknown>;
	for (const key of Object.keys(record)) {
		if (!EMBEDDER_ALLOWLIST.has(key) && !EMBEDDER_LEGACY_IGNORED.has(key)) {
			throw new ConfigError(`${path}.${key} is not a recognized embedder field`);
		}
	}
	const out: {
		id?: string;
		baseUrl?: string;
		apiKeyEnv?: string;
		dimension?: number;
		queryPrefix?: string;
		passagePrefix?: string;
		timeoutMs?: number;
		batchSize?: number;
		maxRetries?: number;
		maxConcurrent?: number;
	} = {};
	if (record.id !== undefined) {
		if (typeof record.id !== "string" || record.id.trim() === "") {
			throw new ConfigError(`${path}.id must be a non-empty string`);
		}
		if (!LEGACY_GGUF_ID_PATTERN.test(record.id)) out.id = record.id;
	}
	if (record.baseUrl !== undefined) {
		if (typeof record.baseUrl !== "string" || record.baseUrl.trim() === "") {
			throw new ConfigError(`${path}.baseUrl must be a non-empty string`);
		}
		out.baseUrl = record.baseUrl;
	}
	if (record.apiKeyEnv !== undefined) {
		if (typeof record.apiKeyEnv !== "string" || !API_KEY_ENV_PATTERN.test(record.apiKeyEnv)) {
			throw new ConfigError(`${path}.apiKeyEnv must match /^[A-Za-z_][A-Za-z0-9_]*$/`);
		}
		out.apiKeyEnv = record.apiKeyEnv;
	}
	if (record.queryPrefix !== undefined) {
		if (typeof record.queryPrefix !== "string") {
			throw new ConfigError(`${path}.queryPrefix must be a string`);
		}
		out.queryPrefix = record.queryPrefix;
	}
	if (record.passagePrefix !== undefined) {
		if (typeof record.passagePrefix !== "string") {
			throw new ConfigError(`${path}.passagePrefix must be a string`);
		}
		out.passagePrefix = record.passagePrefix;
	}
	for (const field of POSITIVE_INT_FIELDS) {
		const value = record[field];
		if (value === undefined) continue;
		if (typeof value !== "number" || !Number.isInteger(value) || value <= 0) {
			throw new ConfigError(`${path}.${field} must be a positive integer`);
		}
		out[field] = value;
	}
	return out;
}
const SPARSE_ALLOWLIST = new Set<string>(["id", "baseUrl", "batchSize", "timeoutMs", "maxRetries"]);
const SPARSE_POSITIVE_INT_FIELDS = ["batchSize", "timeoutMs", "maxRetries"] as const;
const BM25_ALLOWLIST = new Set<string>(["enabled", "language"]);
const BM25_LANGUAGE_SET = new Set<string>(SUPPORTED_MINSYNC_BM25_LANGUAGES);

function normalizeSparse(raw: unknown, path: string): MinSyncSparseConfig {
	if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
		throw new ConfigError(`${path} must be an object`);
	}
	const record = raw as Record<string, unknown>;
	for (const key of Object.keys(record)) {
		if (!SPARSE_ALLOWLIST.has(key)) {
			throw new ConfigError(`${path}.${key} is not a recognized field`);
		}
	}
	const out: {
		id?: string;
		baseUrl?: string;
		batchSize?: number;
		timeoutMs?: number;
		maxRetries?: number;
	} = {};
	if (record.id !== undefined) {
		if (typeof record.id !== "string" || record.id.trim() === "") {
			throw new ConfigError(`${path}.id must be a non-empty string`);
		}
		out.id = record.id;
	}
	if (record.baseUrl !== undefined) {
		if (typeof record.baseUrl !== "string" || record.baseUrl.trim() === "") {
			throw new ConfigError(`${path}.baseUrl must be a non-empty string`);
		}
		out.baseUrl = record.baseUrl;
	}
	for (const field of SPARSE_POSITIVE_INT_FIELDS) {
		const value = record[field];
		if (value === undefined) continue;
		if (typeof value !== "number" || !Number.isInteger(value) || value <= 0) {
			throw new ConfigError(`${path}.${field} must be a positive integer`);
		}
		out[field] = value;
	}
	return out;
}

function normalizeBm25(raw: unknown, path: string): MinSyncBm25Config {
	if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
		throw new ConfigError(`${path} must be an object`);
	}
	const record = raw as Record<string, unknown>;
	for (const key of Object.keys(record)) {
		if (!BM25_ALLOWLIST.has(key)) {
			throw new ConfigError(`${path}.${key} is not a recognized field`);
		}
	}
	const out: { enabled?: boolean; language?: string } = {};
	if (record.enabled !== undefined) {
		if (typeof record.enabled !== "boolean") {
			throw new ConfigError(`${path}.enabled must be a boolean`);
		}
		out.enabled = record.enabled;
	}
	if (record.language !== undefined) {
		if (typeof record.language !== "string" || !BM25_LANGUAGE_SET.has(record.language)) {
			throw new ConfigError(`${path}.language must be one of: ${SUPPORTED_MINSYNC_BM25_LANGUAGES.join(", ")}`);
		}
		out.language = record.language;
	}
	return out;
}

const MINSYNC_ALLOWLIST = new Set<string>([
	"enabled",
	"autoInstall",
	"workspacePath",
	"maxChunkSize",
	"installer",
	"embedder",
	"sparse",
	"bm25",
]);

/**
 * Fields that older configs may still carry. MinSync is now resolved from PATH
 * and the workspace cache, so a persisted `binaryPath` is ignored rather than
 * rejected; failing here would break every command for existing installs.
 */
const MINSYNC_LEGACY_IGNORED = new Set<string>(["binaryPath"]);

function normalizeMinSyncMethod(raw: MinSyncMethodConfig | false | undefined): MinSyncMethodConfig {
	if (raw === false) throw new ConfigError(MINSYNC_REQUIRED_MESSAGE);
	if (raw === undefined || raw === null) return { enabled: true, autoInstall: true };
	if (typeof raw !== "object" || Array.isArray(raw)) {
		throw new ConfigError("minSync must be an object");
	}
	const record = raw as Record<string, unknown>;
	for (const key of Object.keys(record)) {
		if (MINSYNC_LEGACY_IGNORED.has(key)) continue;
		if (!MINSYNC_ALLOWLIST.has(key)) {
			throw new ConfigError(`minSync.${key} is not a recognized field`);
		}
	}
	if (record.enabled === false) throw new ConfigError(MINSYNC_REQUIRED_MESSAGE);
	const out: MinSyncMethodConfig = { enabled: true, autoInstall: record.autoInstall !== false };
	if (typeof record.workspacePath === "string" && record.workspacePath.length > 0) {
		out.workspacePath = record.workspacePath;
	}
	if (record.maxChunkSize !== undefined) {
		if (
			typeof record.maxChunkSize !== "number" ||
			!Number.isInteger(record.maxChunkSize) ||
			record.maxChunkSize <= 0
		) {
			throw new ConfigError("minSync.maxChunkSize must be a positive integer");
		}
		out.maxChunkSize = record.maxChunkSize;
	}
	if (record.installer !== undefined && record.installer !== null) {
		if (typeof record.installer !== "object" || Array.isArray(record.installer)) {
			throw new ConfigError("minSync.installer must be an object");
		}
		out.installer = record.installer as Omit<EnsureMinSyncBinaryOptions, "root">;
	}
	if (record.embedder !== undefined && record.embedder !== null) {
		out.embedder = normalizeEmbedder(record.embedder, "minSync.embedder");
	}
	if (record.sparse !== undefined && record.sparse !== null) {
		out.sparse = normalizeSparse(record.sparse, "minSync.sparse");
	}
	if (record.bm25 !== undefined && record.bm25 !== null) {
		out.bm25 = normalizeBm25(record.bm25, "minSync.bm25");
	}
	return out;
}

/**
 * Normalize raw indexing method config into a fully-populated shape.
 *
 * - `undefined` / missing key => `{ enabled: true, autoInstall: true }`
 * - object merges with `enabled: true` default and is validated
 * - `false` and `enabled: false` throw: MinSync is required
 *
 * Unknown fields, invalid embedder settings, and bad numeric values throw
 * {@link ConfigError}.
 */
export function normalizeIndexingConfig(raw: RawIndexingMethods): NormalizedIndexingConfig {
	return {
		minSync: normalizeMinSyncMethod(raw.minSync),
	};
}

const LIMITS_ALLOWLIST: Record<string, true> = {
	mergedEvidenceCeiling: true,
	singleDatasourceTopK: true,
	minSyncTopK: true,
	minSyncScopedQueryTopK: true,
	toolDescriptionInstanceScopes: true,
	prefetch: true,
	recordCut: true,
};

const LIMITS_RECORD_CUT_ALLOWLIST: Record<string, true> = {
	enabled: true,
	depth: true,
	newRecordShare: true,
	perRecordFloor: true,
	perRecordDivisor: true,
	resultChars: true,
	minReadChars: true,
};

const LIMITS_PREFETCH_ALLOWLIST: Record<string, true> = {
	minSyncTopK: true,
	datasourceTopK: true,
	sectionLimit: true,
};

function positiveLimitField(record: Record<string, unknown>, key: string, path: string): number | undefined {
	const value = record[key];
	if (value === undefined) return undefined;
	if (typeof value !== "number" || !Number.isInteger(value) || value <= 0) {
		throw new ConfigError(`${path}.${key} must be a positive integer`);
	}
	return value;
}

function boundedIntegerField(
	record: Record<string, unknown>,
	key: string,
	path: string,
	low: number,
	high: number,
): number | undefined {
	const value = record[key];
	if (value === undefined) return undefined;
	if (typeof value !== "number" || !Number.isInteger(value) || value < low || value > high) {
		throw new ConfigError(`${path}.${key} must be an integer from ${low} to ${high}`);
	}
	return value;
}

/** Validate `limits.recordCut`: the switch plus bounded tuning. Unknown keys fail, like every other limits field. */
function normalizeRecordCutConfig(raw: unknown): RecordCutOptions {
	if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
		throw new ConfigError("limits.recordCut must be an object");
	}
	const record = raw as Record<string, unknown>;
	for (const key of Object.keys(record)) {
		if (!Object.hasOwn(LIMITS_RECORD_CUT_ALLOWLIST, key)) {
			throw new ConfigError(`limits.recordCut.${key} is not a recognized field`);
		}
	}
	const path = "limits.recordCut";
	if (record.enabled !== undefined && typeof record.enabled !== "boolean") {
		throw new ConfigError(`${path}.enabled must be a boolean`);
	}
	const share = record.newRecordShare;
	if (share !== undefined && (typeof share !== "number" || !(share >= 0 && share <= 1))) {
		throw new ConfigError(`${path}.newRecordShare must be a number from 0 to 1`);
	}
	const depth = boundedIntegerField(record, "depth", path, 1, MAX_FUSION_DEPTH);
	const perRecordFloor = boundedIntegerField(record, "perRecordFloor", path, 1, MAX_PER_RECORD);
	const perRecordDivisor = boundedIntegerField(record, "perRecordDivisor", path, 1, MAX_PER_RECORD);
	const resultChars = positiveLimitField(record, "resultChars", path);
	const minReadChars = positiveLimitField(record, "minReadChars", path);
	return {
		...(record.enabled !== undefined ? { enabled: record.enabled as boolean } : {}),
		...(depth !== undefined ? { depth } : {}),
		...(share !== undefined ? { newRecordShare: share as number } : {}),
		...(perRecordFloor !== undefined ? { perRecordFloor } : {}),
		...(perRecordDivisor !== undefined ? { perRecordDivisor } : {}),
		...(resultChars !== undefined ? { resultChars } : {}),
		...(minReadChars !== undefined ? { minReadChars } : {}),
	};
}

/** Validate the `limits` section and map it onto the agent option. */
export function normalizeLimitsConfig(raw: unknown): AutoRAGRetrievalLimits {
	if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
		throw new ConfigError("Config field 'limits' must be an object");
	}
	const record = raw as Record<string, unknown>;
	for (const key of Object.keys(record)) {
		if (!Object.hasOwn(LIMITS_ALLOWLIST, key)) throw new ConfigError(`limits.${key} is not a recognized field`);
	}
	const mergedEvidenceCeiling = positiveLimitField(record, "mergedEvidenceCeiling", "limits");
	const singleDatasourceTopK = positiveLimitField(record, "singleDatasourceTopK", "limits");
	const minSyncTopK = positiveLimitField(record, "minSyncTopK", "limits");
	const minSyncScopedQueryTopK = positiveLimitField(record, "minSyncScopedQueryTopK", "limits");
	const toolDescriptionInstanceScopes = positiveLimitField(record, "toolDescriptionInstanceScopes", "limits");
	let prefetch: AutoRAGRetrievalLimits["prefetch"];
	const rawPrefetch = record.prefetch;
	if (rawPrefetch !== undefined) {
		if (typeof rawPrefetch !== "object" || rawPrefetch === null || Array.isArray(rawPrefetch)) {
			throw new ConfigError("limits.prefetch must be an object");
		}
		const prefetchRecord = rawPrefetch as Record<string, unknown>;
		for (const key of Object.keys(prefetchRecord)) {
			if (!Object.hasOwn(LIMITS_PREFETCH_ALLOWLIST, key)) {
				throw new ConfigError(`limits.prefetch.${key} is not a recognized field`);
			}
		}
		const prefetchMinSyncTopK = positiveLimitField(prefetchRecord, "minSyncTopK", "limits.prefetch");
		const datasourceTopK = positiveLimitField(prefetchRecord, "datasourceTopK", "limits.prefetch");
		const sectionLimit = positiveLimitField(prefetchRecord, "sectionLimit", "limits.prefetch");
		prefetch = {
			...(prefetchMinSyncTopK !== undefined ? { minSyncTopK: prefetchMinSyncTopK } : {}),
			...(datasourceTopK !== undefined ? { datasourceTopK } : {}),
			...(sectionLimit !== undefined ? { sectionLimit } : {}),
		};
	}
	const recordCut = record.recordCut === undefined ? undefined : normalizeRecordCutConfig(record.recordCut);
	return {
		...(mergedEvidenceCeiling !== undefined ? { mergedEvidenceCeiling } : {}),
		...(singleDatasourceTopK !== undefined ? { singleDatasourceTopK } : {}),
		...(minSyncTopK !== undefined ? { minSyncTopK } : {}),
		...(minSyncScopedQueryTopK !== undefined ? { minSyncScopedQueryTopK } : {}),
		...(toolDescriptionInstanceScopes !== undefined ? { toolDescriptionInstanceScopes } : {}),
		...(prefetch !== undefined ? { prefetch } : {}),
		...(recordCut !== undefined ? { recordCut } : {}),
	};
}

const REFRESH_ALLOWLIST: Record<string, true> = {
	maxDeleteRatio: true,
	maxScannedEntries: true,
	maxDepth: true,
	transientRetries: true,
	cloudMaxFiles: true,
	cloudMaxBytes: true,
	cloudEvictAfterParse: true,
	cloudEvictRetries: true,
	schedule: true,
};

export function normalizePrivacyConfig(raw: unknown): PrivacyCliConfig {
	if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
		throw new ConfigError("Config field 'privacy' must be an object");
	}
	const record = raw as Record<string, unknown>;
	const out: {
		redact?: boolean;
		redactMcp?: boolean;
		piiMode?: PiiRedactionMode;
		allowExcludedToolAccess?: boolean;
	} = {};
	for (const [key, value] of Object.entries(record)) {
		if (key === "redact" || key === "redactMcp" || key === "allowExcludedToolAccess") {
			if (typeof value !== "boolean") throw new ConfigError(`privacy.${key} must be true or false`);
			out[key] = value;
			continue;
		}
		if (key === "piiMode") {
			if (typeof value !== "string" || !PII_REDACTION_MODES.includes(value as PiiRedactionMode)) {
				throw new ConfigError(`privacy.piiMode must be one of ${PII_REDACTION_MODES.join(", ")}`);
			}
			out.piiMode = value as PiiRedactionMode;
			continue;
		}
		throw new ConfigError(`privacy.${key} is not a recognized field`);
	}
	return out;
}

/** Validate the `refresh` section and map it onto the agent option. */
export function normalizeRefreshConfig(raw: unknown): AutoRAGRefreshLimits {
	if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
		throw new ConfigError("Config field 'refresh' must be an object");
	}
	const record = raw as Record<string, unknown>;
	for (const key of Object.keys(record)) {
		if (!Object.hasOwn(REFRESH_ALLOWLIST, key)) throw new ConfigError(`refresh.${key} is not a recognized field`);
	}
	const maxDeleteRatio = record.maxDeleteRatio;
	if (
		maxDeleteRatio !== undefined &&
		(typeof maxDeleteRatio !== "number" ||
			!Number.isFinite(maxDeleteRatio) ||
			maxDeleteRatio < 0 ||
			maxDeleteRatio > 1)
	) {
		throw new ConfigError("refresh.maxDeleteRatio must be a number between 0 and 1");
	}
	const maxScannedEntries = positiveLimitField(record, "maxScannedEntries", "refresh");
	const maxDepth = record.maxDepth;
	if (maxDepth !== undefined && (typeof maxDepth !== "number" || !Number.isInteger(maxDepth) || maxDepth < 0)) {
		throw new ConfigError("refresh.maxDepth must be a non-negative integer");
	}
	const transientRetries = record.transientRetries;
	if (
		transientRetries !== undefined &&
		(typeof transientRetries !== "number" || !Number.isInteger(transientRetries) || transientRetries < 0)
	) {
		throw new ConfigError("refresh.transientRetries must be a non-negative integer");
	}
	const cloudMaxFiles = positiveLimitField(record, "cloudMaxFiles", "refresh");
	const cloudMaxBytes = positiveLimitField(record, "cloudMaxBytes", "refresh");
	const cloudEvictAfterParse = record.cloudEvictAfterParse;
	if (cloudEvictAfterParse !== undefined && typeof cloudEvictAfterParse !== "boolean") {
		throw new ConfigError("refresh.cloudEvictAfterParse must be a boolean");
	}
	const cloudEvictRetries = record.cloudEvictRetries;
	if (
		cloudEvictRetries !== undefined &&
		(typeof cloudEvictRetries !== "number" || !Number.isInteger(cloudEvictRetries) || cloudEvictRetries < 0)
	) {
		throw new ConfigError("refresh.cloudEvictRetries must be a non-negative integer");
	}
	let schedule: IndexSchedule | undefined;
	if (record.schedule !== undefined) {
		try {
			schedule = validateIndexSchedule(record.schedule);
		} catch (error) {
			throw new ConfigError((error as Error).message);
		}
	}
	return {
		...(schedule !== undefined ? { schedule } : {}),
		...(maxDeleteRatio !== undefined ? { maxDeleteRatio } : {}),
		...(maxScannedEntries !== undefined ? { maxScannedEntries } : {}),
		...(maxDepth !== undefined ? { maxDepth } : {}),
		...(transientRetries !== undefined ? { transientRetries } : {}),
		...(cloudMaxFiles !== undefined ? { cloudMaxFiles } : {}),
		...(cloudMaxBytes !== undefined ? { cloudMaxBytes } : {}),
		...(cloudEvictAfterParse !== undefined ? { cloudEvictAfterParse } : {}),
		...(cloudEvictRetries !== undefined ? { cloudEvictRetries } : {}),
	};
}

export function resolveConfig(input: ResolveConfigInput): CliConfig {
	const flags = input.flags;
	const env = input.env ?? process.env;
	const cwd = input.cwd ?? process.cwd();

	const { configPath, explicit, legacyPath } = resolveConfigPath(input);
	const readOnly = input.readOnly === true;
	const file = readOnly
		? resolveConfigFileReadOnly(configPath, explicit, legacyPath)
		: !explicit && legacyPath
			? (migrateLegacyConfig(configPath, legacyPath) ?? readConfigFile(configPath, explicit) ?? {})
			: (readConfigFile(configPath, explicit) ?? {});

	const defaultSearchPaths = ["."];
	const defaultWorkspacePath = cwd;
	const defaultMemoryPath = join(resolveAutoRAGHome(env), "memory.json");

	const flagSearchPaths = parseCsv(flagString(flags, "search-paths"));
	const envSearchPaths = parseCsv(envString(env, "AUTORAG_SEARCH_PATHS"));
	const configOrigin = dirname(resolve(configPath));
	const fileWorkspacePath =
		typeof file.workspacePath === "string" ? resolvePersistedPath(file.workspacePath, configOrigin) : undefined;
	const fileSearchPaths = file.searchPaths
		? resolveSearchPaths(file.searchPaths, fileWorkspacePath ?? configOrigin)
		: undefined;
	const fileExcludePaths = resolveExcludePaths(file.excludePaths, fileWorkspacePath ?? configOrigin);
	const searchPaths = flagSearchPaths ?? envSearchPaths ?? fileSearchPaths ?? defaultSearchPaths;

	const flagWorkspacePath = flagString(flags, "workspace");
	const envWorkspacePath = envString(env, "AUTORAG_WORKSPACE");
	const workspacePath = flagWorkspacePath ?? envWorkspacePath ?? fileWorkspacePath ?? defaultWorkspacePath;

	const flagMemoryPath = flagString(flags, "memory-path");
	const envMemoryPath = envString(env, "AUTORAG_MEMORY_PATH");
	// Persisted relative memory paths are workspace-relative so home/global configs remain stable across cwd changes.
	const fileMemoryPath =
		typeof file.memoryPath === "string" ? resolvePersistedPath(file.memoryPath, workspacePath) : undefined;
	const memoryPath = flagMemoryPath ?? envMemoryPath ?? fileMemoryPath ?? defaultMemoryPath;
	const flagLanguages = typeof flags.languages === "string" ? flags.languages : undefined;
	const envLanguages = env.AUTORAG_LANGUAGES;
	const languages =
		flagLanguages !== undefined
			? normalizeConfigLanguages(flagLanguages)
			: envLanguages !== undefined
				? normalizeConfigLanguages(envLanguages)
				: normalizeConfigLanguages(file.languages);

	const fileModel = modelReference(file.model, "model");
	const flagModelProvider = pickString(flags, env, "model-provider", "AUTORAG_MODEL_PROVIDER", undefined);
	const flagModelId = pickString(flags, env, "model-id", "AUTORAG_MODEL_ID", undefined);
	const model = applyRoleFlagOverrides(fileModel, flagModelProvider, flagModelId, "model");

	const config: CliConfig = {
		configPath: resolve(configPath),
		searchPaths,
		workspacePath,
		memoryPath,
		languages,
	};
	if (model) config.model = model;
	if (fileExcludePaths !== undefined) config.excludePaths = fileExcludePaths;
	if (file.limits !== undefined) config.limits = normalizeLimitsConfig(file.limits);
	if (file.refresh !== undefined) config.refresh = normalizeRefreshConfig(file.refresh);
	if (file.privacy !== undefined) config.privacy = normalizePrivacyConfig(file.privacy);
	// Masking is process-wide state read deep inside the mirror, embedder and agent, so a resolved config sets it.
	configureSecretRedaction(config.privacy);
	const normalized = normalizeIndexingConfig({
		minSync: file.minSync as MinSyncMethodConfig | false | undefined,
	});
	config.minSync = normalized.minSync;
	if (file.lightfind !== undefined) {
		if (
			file.lightfind !== false &&
			(typeof file.lightfind !== "object" || file.lightfind === null || Array.isArray(file.lightfind))
		) {
			throw new ConfigError("Config field 'lightfind' must be false or an object");
		}
		config.lightfind = file.lightfind as CliConfig["lightfind"];
	} else {
		const rawFile = file as Record<string, unknown>;
		const legacyNameSearch = rawFile.fsearch !== undefined ? rawFile.fsearch : rawFile.everything;
		if (legacyNameSearch === false) {
			config.lightfind = false;
		} else if (
			typeof legacyNameSearch === "object" &&
			legacyNameSearch !== null &&
			!Array.isArray(legacyNameSearch)
		) {
			const record = legacyNameSearch as Record<string, unknown>;
			config.lightfind = {
				...(typeof record.enabled === "boolean" ? { enabled: record.enabled } : {}),
				...(typeof record.timeoutMs === "number" ? { timeoutMs: record.timeoutMs } : {}),
				...(typeof record.startupTimeoutMs === "number" ? { startupTimeoutMs: record.startupTimeoutMs } : {}),
				...(typeof record.indexTimeoutMs === "number" ? { indexTimeoutMs: record.indexTimeoutMs } : {}),
				...(typeof record.watch === "boolean" ? { watch: record.watch } : {}),
			};
		}
	}
	if (file.jev !== undefined) config.jev = normalizeJevConfig(file.jev);
	if (file.webSearch !== undefined) config.webSearch = file.webSearch;
	if (file.messaging !== undefined) config.messaging = parseMessagingConfig(file.messaging);
	config.permissionMode = resolvePermissionMode(
		flags,
		env,
		file.permissionMode,
		input.defaultPermissionMode ?? DEFAULT_PERMISSION_MODE,
	);
	if (file.queryDecomposition !== undefined) {
		config.queryDecomposition = normalizeQueryDecompositionConfig(file.queryDecomposition);
	}
	if (file.parserOptions) config.parserOptions = file.parserOptions;
	if (file.dupey !== undefined) {
		if (typeof file.dupey !== "object" || file.dupey === null || Array.isArray(file.dupey)) {
			throw new ConfigError("Config field 'dupey' must be an object");
		}
		config.dupey = file.dupey as CliConfig["dupey"];
	}
	if (file.filee !== undefined) {
		if (typeof file.filee !== "object" || file.filee === null || Array.isArray(file.filee)) {
			throw new ConfigError("Config field 'filee' must be an object");
		}
		config.filee = file.filee as CliConfig["filee"];
	}
	if (file.excludeExactDuplicates !== undefined && typeof file.excludeExactDuplicates !== "boolean") {
		throw new ConfigError("Config field 'excludeExactDuplicates' must be a boolean");
	}
	config.excludeExactDuplicates = file.excludeExactDuplicates ?? true;
	if (file.rankingLog !== undefined) {
		if (typeof file.rankingLog !== "boolean") throw new ConfigError("Config field 'rankingLog' must be a boolean");
		config.rankingLog = file.rankingLog;
	}
	if (file.ltr !== undefined) config.ltr = normalizeLtrConfig(file.ltr, "ltr");
	if (file.htmem !== undefined) config.htmem = normalizeHtMemConfig(file.htmem, "htmem");
	if (file.datasources !== undefined) {
		if (typeof file.datasources !== "object" || file.datasources === null || Array.isArray(file.datasources)) {
			throw new ConfigError("Config field 'datasources' must be an object mapping skill names to their config");
		}
		config.datasources = file.datasources as DatasourcesConfig;
	}
	if (file.rerank !== undefined) config.rerank = normalizeRerankConfig(file.rerank, "rerank");
	if (file.visualParse !== undefined) config.visualParse = normalizeVisualParseConfig(file.visualParse, "visualParse");
	if (file.audioParse !== undefined) config.audioParse = normalizeAudioParseConfig(file.audioParse, "audioParse");
	if (file.imageGeneration !== undefined) {
		config.imageGeneration = normalizeImageGenerationConfig(file.imageGeneration, "imageGeneration");
	}
	return config;
}

/**
 * Resolve config without writing, migrating, or locking. Health and other
 * non-destructive preflights use this so legacy cwd configs are read as search
 * would resolve them but never copied into `~/.autorag/config.json`.
 */
export function resolveConfigReadOnly(input: ResolveConfigInput): CliConfig {
	return resolveConfig({ ...input, readOnly: true });
}

/**
 * Permission mode: `--permission-mode`, then `AUTORAG_PERMISSION_MODE`, then the config file, then the
 * command's own default (`readonly` unless the command says otherwise). An unknown value is an error from any
 * source, never a silent fallback to a weaker mode.
 */
function resolvePermissionMode(
	flags: Record<string, string | boolean | undefined>,
	env: NodeJS.ProcessEnv,
	fileValue: unknown,
	fallback: PermissionMode,
): PermissionMode {
	const valid = PERMISSION_MODES.join(", ");
	const flag = flagString(flags, "permission-mode");
	if (flag !== undefined) {
		const mode = parsePermissionMode(flag);
		if (mode === undefined) throw new ConfigError(`--permission-mode must be one of: ${valid}`);
		return mode;
	}
	const fromEnv = envString(env, "AUTORAG_PERMISSION_MODE");
	if (fromEnv !== undefined) {
		const mode = parsePermissionMode(fromEnv);
		if (mode === undefined) throw new ConfigError(`AUTORAG_PERMISSION_MODE must be one of: ${valid}`);
		return mode;
	}
	if (fileValue === undefined) return fallback;
	const mode = parsePermissionMode(fileValue);
	if (mode === undefined) throw new ConfigError(`Config field 'permissionMode' must be one of: ${valid}`);
	return mode;
}

const JEV_CONFIG_FIELDS: Record<string, true> = {
	backend: true,
	model: true,
	confidenceThreshold: true,
	sllm: true,
	fallback: true,
};

const JEV_REQUIRED_MESSAGE = `AutoRAG requires its decision model (Jev, or the sLLM with jev.backend "${SLLM_BACKEND}") and cannot run without it; remove the setting, or point jev.backend at a backend you can reach`;

/** Validate and normalize the `jev` config section. */
export function normalizeJevConfig(raw: unknown): JevCliConfig {
	if (raw === false) throw new ConfigError(`Config field 'jev' cannot be false: ${JEV_REQUIRED_MESSAGE}`);
	if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
		throw new ConfigError("Config field 'jev' must be an object");
	}
	const record = raw as Record<string, unknown>;
	if (record.enabled !== undefined)
		throw new ConfigError(`jev.enabled is no longer supported: ${JEV_REQUIRED_MESSAGE}`);
	for (const key of Object.keys(record)) {
		if (JEV_CONFIG_FIELDS[key] !== true) {
			throw new ConfigError(`jev.${key} is not a recognized field`);
		}
	}
	const out: JevCliConfig = {};
	if (record.backend !== undefined) {
		if (typeof record.backend !== "string" || record.backend.trim().length === 0) {
			throw new ConfigError("jev.backend must be a non-empty string: dazzi, or a pi provider with decision models");
		}
		const backend = record.backend.trim();
		// jev-use's name for Vercel AI Gateway; decision backends are pi provider ids now.
		if (backend === "vercel")
			throw new ConfigError('jev.backend "vercel" is now "vercel-ai-gateway", its pi provider id');
		out.backend = backend;
	}
	if (record.sllm !== undefined) {
		if (typeof record.sllm !== "object" || record.sllm === null || Array.isArray(record.sllm)) {
			throw new ConfigError("jev.sllm must be an object");
		}
		const sllm = record.sllm as Record<string, unknown>;
		for (const key of Object.keys(sllm)) {
			if (key !== "model") throw new ConfigError(`jev.sllm.${key} is not a recognized field`);
		}
		const model = modelReference(sllm.model, "jev.sllm.model");
		out.sllm = model === undefined ? {} : { model };
	}
	if (record.fallback !== undefined) {
		if (typeof record.fallback !== "boolean") {
			throw new ConfigError("jev.fallback must be true or false; name the fallback model in jev.sllm.model");
		}
		out.fallback = record.fallback;
	}
	if (out.backend === SLLM_BACKEND) {
		if (record.model !== undefined) {
			throw new ConfigError(`jev.model picks a Jev model; with jev.backend "${SLLM_BACKEND}" use jev.sllm.model`);
		}
		if (record.fallback !== undefined) {
			throw new ConfigError(
				`jev.fallback has no meaning with jev.backend "${SLLM_BACKEND}": the sLLM is the decision model`,
			);
		}
	}
	if (record.model !== undefined) {
		if (typeof record.model !== "string" || record.model.trim().length === 0) {
			throw new ConfigError("jev.model must be a non-empty string");
		}
		out.model = record.model.trim();
	}
	if (record.confidenceThreshold !== undefined) {
		if (
			typeof record.confidenceThreshold !== "number" ||
			!Number.isFinite(record.confidenceThreshold) ||
			record.confidenceThreshold < 0 ||
			record.confidenceThreshold > 1
		) {
			throw new ConfigError("jev.confidenceThreshold must be a number between 0 and 1");
		}
		out.confidenceThreshold = record.confidenceThreshold;
	}
	return out;
}

export function defaultJevBackend(
	agentDir: string = getAgentDir(),
	env: NodeJS.ProcessEnv = process.env,
	preferredProvider?: string,
): string {
	return selectDefaultDecisionBackend(agentDir, env, preferredProvider);
}

/** The OpenRouter fallback decomposition model, used when not signed in to Dazzi Models. */
export const OPENROUTER_QUERY_DECOMPOSITION_MODEL: AgentModelConfig = {
	provider: "openrouter",
	id: "qwen/qwen3.7-flash",
};

/**
 * Question-decomposition model used when the config names none: the hosted
 * Dazzi Models plan when signed in, else OpenRouter. The OpenRouter pick came
 * from a live bench (6 questions incl. Korean, 2 runs each): 12/12 valid,
 * covering, language-preserving decompositions at ~0.9s p50.
 */
export function defaultQueryDecompositionModel(agentDir: string = getAgentDir()): AgentModelConfig {
	return isDazziSignedIn(agentDir)
		? { provider: DAZZI_PROVIDER_ID, id: DEFAULT_DAZZI_QUERY_DECOMPOSITION_MODEL_ID }
		: { ...OPENROUTER_QUERY_DECOMPOSITION_MODEL };
}

/** Validate the `queryDecomposition` config section (`false` = decompose with the session model). */
export function normalizeQueryDecompositionConfig(raw: unknown): QueryDecompositionConfig | false {
	if (raw === false) return false;
	if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
		throw new ConfigError("Config field 'queryDecomposition' must be an object or false");
	}
	const record = raw as Record<string, unknown>;
	for (const key of Object.keys(record)) {
		if (key !== "model") throw new ConfigError(`queryDecomposition.${key} is not a recognized field`);
	}
	const model = modelReference(record.model, "queryDecomposition.model");
	return model === undefined ? {} : { model };
}

function buildJevAgentOption(
	raw: JevCliConfig | undefined,
	agentDir: string | undefined,
	env: NodeJS.ProcessEnv | undefined,
	preferredProvider: string | undefined,
): JevToolOptions {
	const { sllm: _sllm, fallback: _fallback, ...fields } = normalizeJevConfig(raw ?? {});
	return { backend: defaultJevBackend(agentDir, env, preferredProvider), ...fields };
}

/** Validate the `messaging` section; a bad one is a config error that names the field and never echoes a value. */
function parseMessagingConfig(raw: unknown): MessagingConfig {
	try {
		return normalizeMessagingConfig(raw);
	} catch (error) {
		if (error instanceof MessagingConfigError) throw new ConfigError(error.message);
		throw error;
	}
}

/** Validate and map the webSearch config section onto the agent option. */
function buildWebSearchAgentOption(
	raw: WebSearchCliConfig | undefined,
): (AutoRAGAgentOptions["webSearch"] & object) | false | undefined {
	if (raw === undefined) return undefined;
	if (raw.enabled === false) return false;
	if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
		throw new ConfigError("webSearch must be an object");
	}
	const out: Record<string, unknown> = {};
	if (raw.provider !== undefined) {
		if (typeof raw.provider !== "string" || !isSearchProviderId(raw.provider)) {
			throw new ConfigError(`webSearch.provider is not a recognized provider id: ${String(raw.provider)}`);
		}
		out.provider = raw.provider;
	}
	for (const key of ["order", "exclude"] as const) {
		const list = raw[key];
		if (list === undefined) continue;
		if (!Array.isArray(list) || list.some((id) => typeof id !== "string" || !isSearchProviderId(id))) {
			throw new ConfigError(`webSearch.${key} must be an array of recognized provider ids`);
		}
		out[key] = list;
	}
	if (raw.timeoutSeconds !== undefined) {
		if (
			typeof raw.timeoutSeconds !== "number" ||
			!Number.isInteger(raw.timeoutSeconds) ||
			raw.timeoutSeconds < 1 ||
			raw.timeoutSeconds > 300
		) {
			throw new ConfigError("webSearch.timeoutSeconds must be an integer between 1 and 300");
		}
		out.timeoutSeconds = raw.timeoutSeconds;
	}
	if (raw.fetch !== undefined) {
		if (raw.fetch === false) {
			out.fetch = false;
		} else {
			if (typeof raw.fetch !== "object" || raw.fetch === null || Array.isArray(raw.fetch)) {
				throw new ConfigError("webSearch.fetch must be an object or false");
			}
			if (raw.fetch.enabled === false) {
				out.fetch = false;
			} else {
				const fetchOut: Record<string, unknown> = {};
				if (raw.fetch.timeoutSeconds !== undefined) {
					if (
						typeof raw.fetch.timeoutSeconds !== "number" ||
						!Number.isInteger(raw.fetch.timeoutSeconds) ||
						raw.fetch.timeoutSeconds < 1 ||
						raw.fetch.timeoutSeconds > 300
					) {
						throw new ConfigError("webSearch.fetch.timeoutSeconds must be an integer between 1 and 300");
					}
					fetchOut.timeoutSeconds = raw.fetch.timeoutSeconds;
				}
				out.fetch = fetchOut;
			}
		}
	}
	return out as AutoRAGAgentOptions["webSearch"] & object;
}

const LTR_ALLOWLIST: Readonly<Record<string, true>> = { enabled: true, model: true, autoTrain: true };
const LTR_AUTO_TRAIN_ALLOWLIST: Readonly<Record<string, true>> = { enabled: true, minNewRuns: true };
const LTR_MODEL_ID_PATTERN = /^(latest|[A-Za-z0-9][A-Za-z0-9._-]{0,63})$/u;

function plainRecord(raw: unknown, path: string, allowed: Readonly<Record<string, true>>): Record<string, unknown> {
	if (typeof raw !== "object" || raw === null || Array.isArray(raw))
		throw new ConfigError(`${path} must be an object`);
	const record = raw as Record<string, unknown>;
	for (const key of Object.keys(record)) {
		if (!Object.hasOwn(allowed, key)) throw new ConfigError(`${path}.${key} is not a recognized field`);
	}
	return record;
}

/** Validate the `ltr` config section. Nothing is defaulted on: serving and auto-training are both explicit opt-ins. */
export function normalizeLtrConfig(raw: unknown, path: string): LtrConfig {
	const record = plainRecord(raw, path, LTR_ALLOWLIST);
	const out: LtrConfig = {};
	if (record.enabled !== undefined) {
		if (typeof record.enabled !== "boolean") throw new ConfigError(`${path}.enabled must be a boolean`);
		out.enabled = record.enabled;
	}
	if (record.model !== undefined) {
		if (typeof record.model !== "string" || !LTR_MODEL_ID_PATTERN.test(record.model)) {
			throw new ConfigError(
				`${path}.model must be a non-empty string: \`latest\` or a model id from \`autorag ltr list\``,
			);
		}
		out.model = record.model;
	}
	if (record.autoTrain !== undefined) {
		const auto = plainRecord(record.autoTrain, `${path}.autoTrain`, LTR_AUTO_TRAIN_ALLOWLIST);
		const autoTrain: NonNullable<LtrConfig["autoTrain"]> = {};
		if (auto.enabled !== undefined) {
			if (typeof auto.enabled !== "boolean") throw new ConfigError(`${path}.autoTrain.enabled must be a boolean`);
			autoTrain.enabled = auto.enabled;
		}
		if (auto.minNewRuns !== undefined) {
			if (typeof auto.minNewRuns !== "number" || !Number.isInteger(auto.minNewRuns) || auto.minNewRuns < 1) {
				throw new ConfigError(`${path}.autoTrain.minNewRuns must be a positive integer`);
			}
			autoTrain.minNewRuns = auto.minNewRuns;
		}
		out.autoTrain = autoTrain;
	}
	return out;
}

const HTMEM_ALLOWLIST: Readonly<Record<string, true>> = {
	enabled: true,
	bundlePath: true,
	binaryPath: true,
	pythonPath: true,
	device: true,
	topK: true,
	beams: true,
	pureDocMix: true,
};
const HTMEM_DEVICES = new Set<HtMemDevice>(["auto", "cpu", "metal", "cuda"]);
const HTMEM_BEAMS_PATTERN = /^\d+(,\d+)*$/u;

export function normalizeHtMemConfig(raw: unknown, path: string): HtMemConfig {
	const record = plainRecord(raw, path, HTMEM_ALLOWLIST);
	const out: HtMemConfig = {};
	if (record.enabled !== undefined) {
		if (typeof record.enabled !== "boolean") throw new ConfigError(`${path}.enabled must be a boolean`);
		out.enabled = record.enabled;
	}
	if (record.bundlePath !== undefined) {
		if (typeof record.bundlePath !== "string" || record.bundlePath.trim() === "") {
			throw new ConfigError(`${path}.bundlePath must be a non-empty string`);
		}
		out.bundlePath = record.bundlePath.trim();
	}
	if (record.binaryPath !== undefined) {
		if (typeof record.binaryPath !== "string" || record.binaryPath.trim() === "") {
			throw new ConfigError(`${path}.binaryPath must be a non-empty string`);
		}
		out.binaryPath = record.binaryPath.trim();
	}
	if (record.pythonPath !== undefined) {
		if (typeof record.pythonPath !== "string" || record.pythonPath.trim() === "") {
			throw new ConfigError(`${path}.pythonPath must be a non-empty string`);
		}
		out.pythonPath = record.pythonPath.trim();
	}
	if (record.device !== undefined) {
		if (typeof record.device !== "string" || !HTMEM_DEVICES.has(record.device as HtMemDevice)) {
			throw new ConfigError(`${path}.device must be one of: auto, cpu, metal, cuda`);
		}
		out.device = record.device as HtMemDevice;
	}
	if (record.topK !== undefined) {
		if (typeof record.topK !== "number" || !Number.isInteger(record.topK) || record.topK < 1 || record.topK > 1000) {
			throw new ConfigError(`${path}.topK must be an integer between 1 and 1000`);
		}
		out.topK = record.topK;
	}
	if (record.beams !== undefined) {
		if (typeof record.beams !== "string" || !HTMEM_BEAMS_PATTERN.test(record.beams.trim())) {
			throw new ConfigError(`${path}.beams must be comma-separated positive integers (e.g. "8,28")`);
		}
		out.beams = record.beams.trim();
	}
	if (record.pureDocMix !== undefined) {
		if (typeof record.pureDocMix !== "boolean") throw new ConfigError(`${path}.pureDocMix must be a boolean`);
		out.pureDocMix = record.pureDocMix;
	}
	return out;
}

const RERANK_ALLOWLIST = new Set<string>(["enabled", "provider", "model", "apiKeyEnv", "baseUrl", "topN", "timeoutMs"]);

/**
 * Normalize and validate the `rerank` config section, filling in the provider, key-env, and `topN` defaults. It never
 * invents a model: reranking is opt-in and runs only on a model the operator names.
 */
export function normalizeRerankConfig(raw: unknown, path: string): RerankConfig | false {
	if (raw === false) return false;
	let record: Record<string, unknown> = {};
	if (raw !== undefined && raw !== null) {
		if (typeof raw !== "object" || Array.isArray(raw)) {
			throw new ConfigError(`${path} must be an object or false`);
		}
		record = raw as Record<string, unknown>;
		for (const key of Object.keys(record)) {
			if (!RERANK_ALLOWLIST.has(key)) throw new ConfigError(`${path}.${key} is not a recognized field`);
		}
	}
	// The provider decides the key-env default, so resolve it first.
	let provider = DEFAULT_RERANK_PROVIDER;
	if (record.provider !== undefined) {
		if (typeof record.provider !== "string" || record.provider.trim() === "") {
			throw new ConfigError(`${path}.provider must be a non-empty string`);
		}
		provider = record.provider.trim();
	}
	if (!SUPPORTED_RERANK_PROVIDERS.includes(provider)) {
		throw new ConfigError(`${path}.provider must be one of: ${SUPPORTED_RERANK_PROVIDERS.join(", ")}`);
	}
	const defaultApiKeyEnv = defaultRerankApiKeyEnv(provider);
	const out: RerankConfig = {
		provider,
		...(defaultApiKeyEnv !== undefined ? { apiKeyEnv: defaultApiKeyEnv } : {}),
		topN: DEFAULT_RERANK_TOP_N,
	};
	if (record.enabled !== undefined) {
		if (typeof record.enabled !== "boolean") throw new ConfigError(`${path}.enabled must be a boolean`);
		out.enabled = record.enabled;
	}
	if (record.model !== undefined) {
		if (provider === DECISION_RERANK_PROVIDER) {
			throw new ConfigError(
				`${path}.model is not supported for provider "${provider}": it uses the configured decision model (jev)`,
			);
		}
		if (typeof record.model !== "string" || record.model.trim() === "") {
			throw new ConfigError(`${path}.model must be a non-empty string`);
		}
		out.model = record.model.trim();
	}
	if (record.apiKeyEnv !== undefined) {
		if (defaultApiKeyEnv === undefined) {
			throw new ConfigError(
				provider === DECISION_RERANK_PROVIDER
					? `${path}.apiKeyEnv is not supported for provider "${provider}": it uses the configured decision model (jev)`
					: `${path}.apiKeyEnv is not supported for provider "${provider}": it uses the credential stored by /login`,
			);
		}
		if (typeof record.apiKeyEnv !== "string" || !API_KEY_ENV_PATTERN.test(record.apiKeyEnv)) {
			throw new ConfigError(`${path}.apiKeyEnv must match ${API_KEY_ENV_PATTERN}`);
		}
		out.apiKeyEnv = record.apiKeyEnv;
	}
	if (record.baseUrl !== undefined) {
		if (provider === DECISION_RERANK_PROVIDER) {
			throw new ConfigError(
				`${path}.baseUrl is not supported for provider "${provider}": it uses the configured decision model (jev)`,
			);
		}
		if (typeof record.baseUrl !== "string" || record.baseUrl.trim() === "") {
			throw new ConfigError(`${path}.baseUrl must be a non-empty string`);
		}
		out.baseUrl = record.baseUrl.trim();
	}
	for (const field of ["topN", "timeoutMs"] as const) {
		const value = record[field];
		if (value === undefined) continue;
		if (typeof value !== "number" || !Number.isInteger(value) || value <= 0) {
			throw new ConfigError(`${path}.${field} must be a positive integer`);
		}
		out[field] = value;
	}
	return out;
}

const VISUAL_PARSE_FIELDS: Readonly<Record<string, true>> = {
	enabled: true,
	threshold: true,
	gate: true,
	extractor: true,
	ocr: true,
	embeddedImages: true,
	maxPagesPerFile: true,
	maxWidthPx: true,
	concurrency: true,
	gateConcurrency: true,
	ocrConcurrency: true,
	fileConcurrency: true,
};

const VISUAL_PARSE_GATE_FIELDS: Readonly<Record<string, true>> = {
	backend: true,
	model: true,
	threshold: true,
};

const VISUAL_PARSE_EXTRACTOR_FIELDS: Readonly<Record<string, true>> = {
	kind: true,
	model: true,
	engine: true,
	languages: true,
	timeoutMs: true,
};

const VISUAL_PARSE_OCR_FIELDS: Readonly<Record<string, true>> = {
	engine: true,
	model: true,
	languages: true,
	timeoutMs: true,
};

const VISUAL_PARSE_LOCAL_OCR_ENGINES: Readonly<Record<string, true>> = {
	auto: true,
	kordoc: true,
	tesseract: true,
};

const VISUAL_PARSE_OCR_ENGINES: Readonly<Record<string, true>> = {
	...VISUAL_PARSE_LOCAL_OCR_ENGINES,
	api: true,
	vlm: true,
};

export function normalizeAudioParseConfig(raw: unknown, path = "audioParse"): AudioParseAgentOptions | false {
	if (raw === false) return false;
	if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
		throw new ConfigError(`Config field '${path}' must be false or an object`);
	}
	const obj = raw as Record<string, unknown>;
	const enabled = obj.enabled === undefined ? true : Boolean(obj.enabled);
	if (!enabled) return false;
	const rawProvider =
		obj.provider === undefined
			? undefined
			: typeof obj.provider === "string" && obj.provider.trim() !== ""
				? obj.provider.trim()
				: (() => {
						throw new ConfigError(`Config field '${path}.provider' must be a non-empty string`);
					})();
	const provider = rawProvider === "inl" ? LOCAL_AUDIO_TRANSCRIPTION_PROVIDER : rawProvider;
	const defaultModel =
		provider === LOCAL_AUDIO_TRANSCRIPTION_PROVIDER
			? DEFAULT_LOCAL_AUDIO_TRANSCRIPTION_MODEL
			: DEFAULT_DAZZI_TRANSCRIPTION_MODEL_ID;
	const model =
		obj.model === undefined
			? defaultModel
			: typeof obj.model === "string" && obj.model.trim() !== ""
				? obj.model.trim()
				: (() => {
						throw new ConfigError(`Config field '${path}.model' must be a non-empty string`);
					})();
	const includeVideo = obj.includeVideo === undefined ? true : Boolean(obj.includeVideo);
	const vadObj =
		obj.vad === undefined
			? { enabled: true }
			: typeof obj.vad === "object" && obj.vad !== null && !Array.isArray(obj.vad)
				? { enabled: true, ...(obj.vad as Record<string, unknown>) }
				: (() => {
						throw new ConfigError(`Config field '${path}.vad' must be an object`);
					})();
	return {
		enabled: true,
		...(provider !== undefined ? { provider } : {}),
		model,
		...(typeof obj.device === "string" && obj.device.trim() !== "" ? { device: obj.device.trim() } : {}),
		...(typeof obj.dtype === "string" && obj.dtype.trim() !== "" ? { dtype: obj.dtype.trim() } : {}),
		...(typeof obj.baseUrl === "string" && obj.baseUrl.trim() !== "" ? { baseUrl: obj.baseUrl.trim() } : {}),
		...(typeof obj.apiKeyEnv === "string" && obj.apiKeyEnv.trim() !== "" ? { apiKeyEnv: obj.apiKeyEnv.trim() } : {}),
		...(typeof obj.language === "string" && obj.language.trim() !== "" ? { language: obj.language.trim() } : {}),
		includeVideo,
		vad: vadObj,
		...(typeof obj.concurrency === "number" && obj.concurrency >= 1 ? { concurrency: obj.concurrency } : {}),
		...(typeof obj.maxDurationSec === "number" && obj.maxDurationSec > 0
			? { maxDurationSec: obj.maxDurationSec }
			: {}),
	};
}

export function normalizeImageGenerationConfig(raw: unknown, path = "imageGeneration"): ImageGenerationConfig | false {
	if (raw === false) return false;
	if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
		throw new ConfigError(`Config field '${path}' must be an object or false`);
	}
	const obj = raw as Record<string, unknown>;
	const out: {
		provider?: string;
		model?: string;
		quality?: ImageGenerationQuality;
		size?: string;
		baseUrl?: string;
	} = {};
	if (obj.provider !== undefined) {
		if (typeof obj.provider !== "string" || obj.provider.trim().length === 0) {
			throw new ConfigError(`Config field '${path}.provider' must be a non-empty string`);
		}
		out.provider = obj.provider.trim();
	}
	if (obj.model !== undefined) {
		if (typeof obj.model !== "string" || obj.model.trim().length === 0) {
			throw new ConfigError(`Config field '${path}.model' must be a non-empty string`);
		}
		out.model = obj.model.trim();
	}
	if (obj.quality !== undefined) {
		if (
			typeof obj.quality !== "string" ||
			!IMAGE_GENERATION_QUALITIES.includes(obj.quality as ImageGenerationQuality)
		) {
			throw new ConfigError(
				`Config field '${path}.quality' must be one of: ${IMAGE_GENERATION_QUALITIES.join(", ")}`,
			);
		}
		out.quality = obj.quality as ImageGenerationQuality;
	}
	if (obj.size !== undefined) {
		if (typeof obj.size !== "string" || obj.size.trim().length === 0) {
			throw new ConfigError(`Config field '${path}.size' must be a non-empty string`);
		}
		out.size = obj.size.trim();
	}
	if (obj.baseUrl !== undefined) {
		if (typeof obj.baseUrl !== "string" || obj.baseUrl.trim().length === 0) {
			throw new ConfigError(`Config field '${path}.baseUrl' must be a non-empty string`);
		}
		out.baseUrl = obj.baseUrl.trim();
	}
	return out;
}

export function normalizeVisualParseConfig(raw: unknown, path = "visualParse"): VisualParseCliConfig | false {
	if (raw === false) return false;
	if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
		throw new ConfigError(`Config field '${path}' must be false or an object`);
	}
	const record = raw as Record<string, unknown>;
	for (const key of Object.keys(record)) {
		if (VISUAL_PARSE_FIELDS[key] !== true) {
			throw new ConfigError(`Unknown field '${path}.${key}'`);
		}
	}
	const out: VisualParseCliConfig = {};
	if (record.enabled !== undefined) {
		if (typeof record.enabled !== "boolean") {
			throw new ConfigError(`${path}.enabled must be a boolean`);
		}
		out.enabled = record.enabled;
	}
	if (record.embeddedImages !== undefined) {
		if (typeof record.embeddedImages !== "boolean") {
			throw new ConfigError(`${path}.embeddedImages must be a boolean`);
		}
		out.embeddedImages = record.embeddedImages;
	}
	if (record.threshold !== undefined) {
		if (
			typeof record.threshold !== "number" ||
			!Number.isFinite(record.threshold) ||
			record.threshold <= 0 ||
			record.threshold > 1
		) {
			throw new ConfigError(`${path}.threshold must be a number in (0, 1]`);
		}
		out.threshold = record.threshold;
	}
	if (record.gate !== undefined) {
		if (typeof record.gate !== "object" || record.gate === null || Array.isArray(record.gate)) {
			throw new ConfigError(`${path}.gate must be an object`);
		}
		const gateRecord = record.gate as Record<string, unknown>;
		for (const key of Object.keys(gateRecord)) {
			if (VISUAL_PARSE_GATE_FIELDS[key] !== true) {
				throw new ConfigError(`Unknown field '${path}.gate.${key}'`);
			}
		}
		const gate: VisualParseGateCliConfig = {};
		if (gateRecord.backend !== undefined) {
			if (typeof gateRecord.backend !== "string" || gateRecord.backend.trim().length === 0) {
				throw new ConfigError(`${path}.gate.backend must be a non-empty string`);
			}
			gate.backend = gateRecord.backend.trim();
		}
		if (gateRecord.model !== undefined) {
			if (typeof gateRecord.model !== "string" || gateRecord.model.trim().length === 0) {
				throw new ConfigError(`${path}.gate.model must be a non-empty string`);
			}
			gate.model = gateRecord.model.trim();
		}
		if (gateRecord.threshold !== undefined) {
			if (
				typeof gateRecord.threshold !== "number" ||
				!Number.isFinite(gateRecord.threshold) ||
				gateRecord.threshold <= 0 ||
				gateRecord.threshold > 1
			) {
				throw new ConfigError(`${path}.gate.threshold must be a number in (0, 1]`);
			}
			gate.threshold = gateRecord.threshold;
		}
		out.gate = gate;
	}
	if (record.extractor !== undefined) {
		if (typeof record.extractor !== "object" || record.extractor === null || Array.isArray(record.extractor)) {
			throw new ConfigError(`${path}.extractor must be an object`);
		}
		const extRecord = record.extractor as Record<string, unknown>;
		for (const key of Object.keys(extRecord)) {
			if (VISUAL_PARSE_EXTRACTOR_FIELDS[key] !== true) {
				throw new ConfigError(`Unknown field '${path}.extractor.${key}'`);
			}
		}
		if (extRecord.kind !== "vlm" && extRecord.kind !== "ocr") {
			throw new ConfigError(`${path}.extractor.kind must be "vlm" or "ocr"`);
		}
		const extractor: VisualParseExtractorCliConfig = { kind: extRecord.kind };
		if (extRecord.model !== undefined) {
			const parsedModel = modelReference(extRecord.model, `${path}.extractor.model`);
			if (parsedModel !== undefined) extractor.model = parsedModel;
		}
		if (extRecord.engine !== undefined) {
			if (typeof extRecord.engine !== "string" || VISUAL_PARSE_LOCAL_OCR_ENGINES[extRecord.engine] !== true) {
				throw new ConfigError(`${path}.extractor.engine must be "auto", "kordoc", or "tesseract"`);
			}
			extractor.engine = extRecord.engine as VisualParseExtractorCliConfig["engine"];
		}
		if (extRecord.languages !== undefined) {
			extractor.languages = normalizeConfigLanguages(extRecord.languages);
		}
		if (extRecord.timeoutMs !== undefined) {
			if (
				typeof extRecord.timeoutMs !== "number" ||
				!Number.isInteger(extRecord.timeoutMs) ||
				extRecord.timeoutMs <= 0
			) {
				throw new ConfigError(`${path}.extractor.timeoutMs must be a positive integer`);
			}
			extractor.timeoutMs = extRecord.timeoutMs;
		}
		out.extractor = extractor;
	}
	if (record.ocr !== undefined) {
		if (record.ocr === false) {
			out.ocr = false;
		} else {
			if (typeof record.ocr !== "object" || record.ocr === null || Array.isArray(record.ocr)) {
				throw new ConfigError(`${path}.ocr must be false or an object`);
			}
			const ocrRecord = record.ocr as Record<string, unknown>;
			for (const key of Object.keys(ocrRecord)) {
				if (VISUAL_PARSE_OCR_FIELDS[key] !== true) {
					throw new ConfigError(`Unknown field '${path}.ocr.${key}'`);
				}
			}
			const ocr: VisualParseOcrCliConfig = {};
			if (ocrRecord.engine !== undefined) {
				if (typeof ocrRecord.engine !== "string" || VISUAL_PARSE_OCR_ENGINES[ocrRecord.engine] !== true) {
					throw new ConfigError(`${path}.ocr.engine must be "auto", "kordoc", "tesseract", "api", or "vlm"`);
				}
				ocr.engine = ocrRecord.engine as VisualParseOcrCliConfig["engine"];
			}
			if (ocrRecord.model !== undefined) {
				const parsedModel = modelReference(ocrRecord.model, `${path}.ocr.model`);
				if (parsedModel !== undefined) ocr.model = parsedModel;
			}
			if (ocr.engine === "api" && ocr.model === undefined && out.enabled !== false) {
				throw new ConfigError(`${path}.ocr.model is required when ${path}.ocr.engine is "${ocr.engine}"`);
			}
			if (ocrRecord.languages !== undefined) {
				ocr.languages = normalizeConfigLanguages(ocrRecord.languages);
			}
			if (ocrRecord.timeoutMs !== undefined) {
				if (
					typeof ocrRecord.timeoutMs !== "number" ||
					!Number.isInteger(ocrRecord.timeoutMs) ||
					ocrRecord.timeoutMs <= 0
				) {
					throw new ConfigError(`${path}.ocr.timeoutMs must be a positive integer`);
				}
				ocr.timeoutMs = ocrRecord.timeoutMs;
			}
			out.ocr = ocr;
		}
	}
	for (const field of [
		"maxPagesPerFile",
		"maxWidthPx",
		"concurrency",
		"gateConcurrency",
		"ocrConcurrency",
		"fileConcurrency",
	] as const) {
		const value = record[field];
		if (value === undefined) continue;
		if (typeof value !== "number" || !Number.isInteger(value) || value <= 0) {
			throw new ConfigError(`${path}.${field} must be a positive integer`);
		}
		out[field] = value;
	}
	return out;
}

export function buildAgentOptions(
	config: CliConfig,
	agentDir?: string,
	env?: NodeJS.ProcessEnv,
): Omit<AutoRAGAgentOptions, "model"> {
	const opts: Record<string, unknown> = {
		searchPaths: config.searchPaths,
		languages: config.languages,
	};
	if (config.workspacePath) opts.workspacePath = config.workspacePath;
	if (config.memoryPath) opts.memoryPath = config.memoryPath;
	// MinSync is required, so options are always passed; `enabled` is config-only.
	const { enabled: _omitMinSyncEnabled, ...minSyncFields } = config.minSync ?? {};
	opts.minSync = minSyncFields;
	if (config.lightfind === false || config.lightfind?.enabled === false) {
		opts.lightfind = false;
	} else if (config.lightfind !== undefined) {
		const { enabled: _omitLightFindEnabled, ...lightfindFields } = config.lightfind;
		opts.lightfind = lightfindFields;
	}
	opts.webSearch = buildWebSearchAgentOption(config.webSearch);
	if (config.messaging !== undefined) opts.messaging = config.messaging;
	opts.jev = buildJevAgentOption(config.jev, agentDir, env, config.model?.provider);
	opts.permissionMode = config.permissionMode;
	// The Jev `config` branch edits the very file this process resolved, so the
	// option is always safe to pass.
	if (config.configPath !== undefined) {
		opts.selfConfig = {
			configPath: config.configPath,
			validate: (path: string) => validateAgentConfigFile(path),
		};
	}
	if (config.rerank !== undefined) {
		opts.rerank =
			config.rerank === false || config.rerank.enabled === false
				? false
				: {
						...(config.rerank.provider !== undefined ? { provider: config.rerank.provider } : {}),
						...(config.rerank.model !== undefined ? { model: config.rerank.model } : {}),
						...(config.rerank.apiKeyEnv !== undefined ? { apiKeyEnv: config.rerank.apiKeyEnv } : {}),
						...(config.rerank.baseUrl !== undefined ? { baseUrl: config.rerank.baseUrl } : {}),
						...(config.rerank.topN !== undefined ? { topN: config.rerank.topN } : {}),
						...(config.rerank.timeoutMs !== undefined ? { timeoutMs: config.rerank.timeoutMs } : {}),
					};
	}
	if (config.parserOptions) opts.parserOptions = config.parserOptions;
	if (config.audioParse !== undefined) opts.audioParse = config.audioParse;
	if (config.visualParse !== undefined) {
		opts.visualParse =
			config.visualParse === false || config.visualParse.enabled === false
				? false
				: {
						enabled: config.visualParse.enabled ?? true,
						...(config.visualParse.threshold !== undefined ? { threshold: config.visualParse.threshold } : {}),
						...(config.visualParse.gate !== undefined ? { gate: config.visualParse.gate } : {}),
						...(config.visualParse.extractor !== undefined ? { extractor: config.visualParse.extractor } : {}),
						...(config.visualParse.ocr !== undefined ? { ocr: config.visualParse.ocr } : {}),
						...(config.visualParse.embeddedImages !== undefined
							? { embeddedImages: config.visualParse.embeddedImages }
							: {}),
						...(config.visualParse.maxPagesPerFile !== undefined
							? { maxPagesPerFile: config.visualParse.maxPagesPerFile }
							: {}),
						...(config.visualParse.maxWidthPx !== undefined ? { maxWidthPx: config.visualParse.maxWidthPx } : {}),
						...(config.visualParse.concurrency !== undefined
							? { concurrency: config.visualParse.concurrency }
							: {}),
						...(config.visualParse.gateConcurrency !== undefined
							? { gateConcurrency: config.visualParse.gateConcurrency }
							: {}),
						...(config.visualParse.ocrConcurrency !== undefined
							? { ocrConcurrency: config.visualParse.ocrConcurrency }
							: {}),
						...(config.visualParse.fileConcurrency !== undefined
							? { fileConcurrency: config.visualParse.fileConcurrency }
							: {}),
					};
	}
	if (config.imageGeneration !== undefined) {
		opts.imageGeneration = config.imageGeneration;
	}
	if (config.dupey?.enabled === false) {
		opts.dupey = false;
	} else {
		opts.dupey = {
			...(config.dupey?.binaryPath ? { executable: config.dupey.binaryPath } : {}),
			...(config.dupey?.timeoutMs ? { timeoutMs: config.dupey.timeoutMs } : {}),
		};
	}
	if (config.filee?.enabled === false) {
		opts.filee = false;
	} else {
		opts.filee = {
			...(config.filee?.binaryPath ? { executable: config.filee.binaryPath } : {}),
			...(config.filee?.autoInstall === false ? { autoInstall: false } : {}),
			...(config.filee?.timeoutMs ? { timeoutMs: config.filee.timeoutMs } : {}),
			...(config.filee?.dataDir ? { dataDir: config.filee.dataDir } : {}),
		};
	}
	opts.excludeExactDuplicates = config.excludeExactDuplicates ?? true;
	if (config.rankingLog === false) opts.rankingLog = false;
	if (config.ltr !== undefined || config.configPath !== undefined) {
		const configPath = config.configPath;
		opts.ltr = {
			enabled: config.ltr?.enabled === true,
			...(config.ltr?.model !== undefined ? { model: config.ltr.model } : {}),
			...(config.ltr?.autoTrain !== undefined ? { autoTrain: config.ltr.autoTrain } : {}),
			// The agent's manage_ltr tool saves through the config file this run resolved from, and only if it exists:
			// it never creates a config, and rewrites nothing but the `ltr` block.
			...(configPath !== undefined && existsSync(configPath)
				? {
						persist: (settings: LtrSettings): void =>
							writeConfigObject(configPath, { ...readRawConfigObject(configPath), ltr: settings }),
					}
				: {}),
		};
	}
	if (config.htmem !== undefined) opts.htmem = config.htmem;
	const wombatMirrors = wombatMirrorExclusions(config.datasources);
	if (config.excludePaths !== undefined || wombatMirrors.length > 0) {
		opts.excludePaths = [...new Set([...(config.excludePaths ?? []), ...wombatMirrors])];
	}
	opts.allowExcludedToolAccess = resolveAllowExcludedToolAccess(config.privacy?.allowExcludedToolAccess);
	const userExclusionsSet = new Set(config.excludePaths ?? []);
	const reservedExclusions = wombatMirrors.filter((entry) => !userExclusionsSet.has(entry));
	const indexingConfigPath =
		config.configPath !== undefined && existsSync(config.configPath) ? config.configPath : undefined;
	if (indexingConfigPath !== undefined || reservedExclusions.length > 0) {
		opts.indexing = {
			...(indexingConfigPath !== undefined
				? {
						persist: (scope: IndexingScope): void => {
							const raw = readRawConfigObject(indexingConfigPath);
							const next: Record<string, unknown> = { ...raw, searchPaths: [...scope.searchPaths] };
							if (scope.excludePaths.length > 0) next.excludePaths = [...scope.excludePaths];
							else delete next.excludePaths;
							writeConfigObject(indexingConfigPath, next);
						},
					}
				: {}),
			...(reservedExclusions.length > 0 ? { reservedExclusions } : {}),
		};
	}
	const initialWombatConnections = readWombatConnectionsFromDatasources(
		config.datasources as Readonly<Record<string, unknown>> | undefined,
	);
	if (indexingConfigPath !== undefined || initialWombatConnections.length > 0) {
		opts.wombatConfig = {
			connections: initialWombatConnections,
			...(indexingConfigPath !== undefined
				? {
						read: (): readonly WombatConnectionSnapshot[] => {
							const raw = readRawConfigObject(indexingConfigPath);
							const datasources =
								typeof raw.datasources === "object" &&
								raw.datasources !== null &&
								!Array.isArray(raw.datasources)
									? (raw.datasources as Readonly<Record<string, unknown>>)
									: undefined;
							return readWombatConnectionsFromDatasources(datasources);
						},
						persist: (nextConnection: WombatConnectionSnapshot): WombatConnectionSnapshot => {
							const raw = readRawConfigObject(indexingConfigPath);
							const existing =
								typeof raw.datasources === "object" &&
								raw.datasources !== null &&
								!Array.isArray(raw.datasources)
									? (raw.datasources as Readonly<Record<string, unknown>>)
									: undefined;
							const datasources = applyWombatConnectionToDatasources(existing, nextConnection);
							writeConfigObject(indexingConfigPath, { ...raw, datasources });
							return (
								readWombatConnectionsFromDatasources(datasources).find(
									(entry) => entry.alias === nextConnection.alias,
								) ?? nextConnection
							);
						},
					}
				: {}),
		};
	}
	if (config.limits !== undefined) opts.limits = config.limits;
	if (config.refresh !== undefined) opts.refresh = config.refresh;
	// One embedder serves memory and every datasource, so a single `minSync.embedder` block (local MinSync or a
	// remote endpoint) decides where all of AutoRAG's text is embedded.
	const embedder = createEmbedderFromConfig({
		embedder: config.minSync?.embedder,
		autoStart: config.minSync?.autoInstall !== false,
		resolveMinSyncBinary: () =>
			resolveMinSyncBinary({
				root: config.workspacePath,
				...(config.minSync?.autoInstall === undefined ? {} : { autoInstall: config.minSync.autoInstall }),
				...(config.minSync?.installer === undefined ? {} : { installer: config.minSync.installer }),
			}),
	});
	opts.embedder = embedder;
	const datasourceEmbedding = {
		embedder,
		discrawl: async () => discrawlEmbeddingRuntimeFor(await embedder.describeEndpoint()),
		cliEndpoint: embeddingEndpointSource(embedder),
		minSync: {
			...(config.minSync?.autoInstall === undefined ? {} : { autoInstall: config.minSync.autoInstall }),
			...(config.minSync?.installer === undefined ? {} : { installer: config.minSync.installer }),
			...(config.minSync?.embedder === undefined ? {} : { embedder: config.minSync.embedder }),
			...(config.minSync?.sparse === undefined ? {} : { sparse: config.minSync.sparse }),
			...(config.minSync?.bm25 === undefined ? {} : { bm25: config.minSync.bm25 }),
			...(config.minSync?.maxChunkSize === undefined ? {} : { maxChunkSize: config.minSync.maxChunkSize }),
		},
	};
	const builtIn =
		config.datasources !== undefined
			? buildDatasourceSkills(config.datasources, config.workspacePath, datasourceEmbedding)
			: { skills: [], unknown: [], retired: [] };
	const existingNames = new Set(builtIn.skills.map((skill) => skill.describe().name));
	const extensionResult = buildExtensionDatasourceSkills({
		workspaceRoot: config.workspacePath,
		datasourcesConfig: config.datasources,
		embedding: datasourceEmbedding,
		existingSkillNames: existingNames,
	});
	const combinedSkills = [...builtIn.skills, ...extensionResult.skills];
	if (combinedSkills.length > 0) opts.datasourceSkills = combinedSkills;

	const loadedExtensionIds = new Set(extensionResult.loadedIds);
	const remainingUnknown = builtIn.unknown.filter((name) => !loadedExtensionIds.has(name));
	const diagnostics: SearchDocumentDiagnostic[] = [...extensionResult.diagnostics];
	if (builtIn.retired.length > 0) {
		const names = builtIn.retired.map((name) => name.replace(/[^A-Za-z0-9._-]/g, "?").slice(0, 80));
		diagnostics.push({
			code: "retired-datasource-skill",
			severity: "warning",
			message: `Datasource config ignored because the Spotlight datasource was removed: ${names.join(", ")}. Delete these entries; use lightfind/mirror search (searchPaths) instead.`,
			source: "datasources",
		});
	}
	if (remainingUnknown.length > 0) {
		const names = remainingUnknown.map((name) => name.replace(/[^A-Za-z0-9._-]/g, "?").slice(0, 80));
		diagnostics.push({
			code: "unknown-datasource-skill",
			severity: "warning",
			message: `Unknown datasource skill(s) in config were skipped: ${names.join(", ")}`,
			source: "datasources",
		});
	}
	if (diagnostics.length > 0) opts.startupDiagnostics = diagnostics;
	return opts as Omit<AutoRAGAgentOptions, "model">;
}

/** True when the role config declares an explicit OpenAI-compatible endpoint. */
function isConfiguredEndpoint(
	reference: AgentModelConfig | undefined,
): reference is AgentModelConfig & { baseUrl: string } {
	return typeof reference?.baseUrl === "string" && reference.baseUrl.trim().length > 0;
}

function configuredApiKeyEnv(reference: AgentModelConfig): string {
	return reference.apiKeyEnv ?? providerApiKeyEnvName(reference.provider);
}

/**
 * Build a pi-ai Model from a config-declared OpenAI-compatible endpoint.
 * Any provider works: OpenRouter, Fireworks, Ollama, LiteLLM, corporate proxies, etc.
 */
function buildModelFromConfiguredEndpoint(reference: AgentModelConfig & { baseUrl: string }): Model<Api> {
	const api = reference.api ?? "openai-completions";
	return {
		id: reference.id,
		name: reference.name ?? reference.id,
		api,
		provider: reference.provider,
		baseUrl: reference.baseUrl,
		reasoning: reference.reasoning === true,
		input: reference.input ?? ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: reference.contextWindow ?? 128_000,
		maxTokens: reference.maxTokens ?? reference.contextWindow ?? 128_000,
		// The hosted plan's limits hold even before its catalog is loaded.
		...(reference.provider === DAZZI_PROVIDER_ID ? { inputLimits: DAZZI_INPUT_LIMITS } : {}),
	};
}

/**
 * Merge a config model reference over the pi runtime catalog entry (built-in
 * provider catalog plus `models.json`, custom, and extension providers). The
 * catalog entry is the base; only fields the config declares override it, so a
 * configured endpoint keeps the catalog's reasoning, compat, thinking map, and
 * limits.
 */
function mergeCatalogModel(catalog: Model<Api>, reference: AgentModelConfig): Model<Api> {
	return {
		...catalog,
		...(reference.name !== undefined ? { name: reference.name } : {}),
		...(reference.api !== undefined ? { api: reference.api } : {}),
		...(isConfiguredEndpoint(reference) ? { baseUrl: reference.baseUrl } : {}),
		...(reference.reasoning !== undefined ? { reasoning: reference.reasoning } : {}),
		...(reference.input !== undefined ? { input: reference.input } : {}),
		...(reference.contextWindow !== undefined ? { contextWindow: reference.contextWindow } : {}),
		...(reference.maxTokens !== undefined ? { maxTokens: reference.maxTokens } : {}),
	};
}

/** Resolve a config model reference against the pi runtime catalog. */
function resolveRuntimeCatalogModel(runtime: ModelRuntime, reference: AgentModelConfig): Model<Api> | undefined {
	const catalog = runtime.getModel(reference.provider, reference.id) as Model<Api> | undefined;
	if (catalog === undefined) return undefined;
	return mergeCatalogModel(catalog, reference);
}

const UNKNOWN_MODEL_HINT =
	"Add baseUrl (and optional api/apiKeyEnv) for an OpenAI-compatible endpoint outside the pi-ai catalog, or use a pi-ai catalog model id.";

function resolveRegisteredModel(runtime: ModelRuntime, reference: AgentModelConfig): Model<Api> {
	const catalog = resolveRuntimeCatalogModel(runtime, reference);
	if (catalog !== undefined) return catalog;
	if (isConfiguredEndpoint(reference)) return buildModelFromConfiguredEndpoint(reference);
	throw new ConfigError(`Unknown configured model: ${reference.provider}/${reference.id}. ${UNKNOWN_MODEL_HINT}`);
}

function resolveBuiltInModel(runtime: ModelRuntime, reference: AgentModelConfig | undefined): Model<Api> | undefined {
	if (reference === undefined) return undefined;
	const catalog = resolveRuntimeCatalogModel(runtime, reference);
	if (catalog !== undefined) return catalog;
	if (isConfiguredEndpoint(reference)) return buildModelFromConfiguredEndpoint(reference);
	// Known catalog provider with an unknown model id is a hard config error.
	// Unknown providers fall through so a local runtime (e.g. codex proxy) can supply them.
	if (runtime.getProvider(reference.provider) !== undefined) {
		throw new ConfigError(`Unknown configured model: ${reference.provider}/${reference.id}. ${UNKNOWN_MODEL_HINT}`);
	}
	return undefined;
}

/**
 * Extra resolution inputs beyond the local codex-runtime options. `agentDir`
 * points at the pi agent home (`~/.pi/agent` by default) that owns
 * `auth.json`, `models.json`, and `settings.json`.
 */
export interface ResolveAgentModelOptions extends LoadLocalAutoRAGModelOptions {
	readonly agentDir?: string;
	readonly cwd?: string;
	/** Pre-built pi model runtime, for callers that already own one (and tests). */
	readonly runtime?: ModelRuntime;
}

const modelRuntimeCache = new Map<string, Promise<ModelRuntime>>();

function resolveAgentDir(options: ResolveAgentModelOptions): string {
	return options.agentDir ?? getAgentDir();
}

/**
 * Load the pi model runtime for an agent home. The runtime composes the
 * built-in catalog with `models.json`, custom, and extension providers and
 * reads stored credentials (`auth.json`, including OAuth). Network catalog
 * refresh is disabled so model resolution stays fast and offline-safe.
 */
function getModelRuntime(agentDir: string): Promise<ModelRuntime> {
	const environmentOnly = process.env.AUTORAG_AUTH_MODE === "environment";
	const cacheKey = `${environmentOnly ? "environment" : "stored"}:${agentDir}`;
	const cached = modelRuntimeCache.get(cacheKey);
	if (cached !== undefined) return cached;
	const created = (async () => {
		if (environmentOnly) {
			const envRuntime = await ModelRuntime.create({
				credentials: new InMemoryCredentialStore(),
				modelsPath: null,
				allowModelNetwork: false,
				refreshOnCreate: false,
			});
			await registerOpenRouterDynamicCatalog(envRuntime);
			await registerUpstageProvider(envRuntime);
			return envRuntime;
		}
		const runtime = await ModelRuntime.create({
			authPath: join(agentDir, "auth.json"),
			modelsPath: join(agentDir, "models.json"),
			allowModelNetwork: false,
		});
		// Register the hosted Dazzi Models plan so `model: { provider: "dazzi", id }`
		// resolves; the cache-only refresh below loads the persisted catalog
		// snapshot and never touches the network.
		await registerDazziProvider(runtime);
		await registerOpenRouterDynamicCatalog(runtime);
		await registerUpstageProvider(runtime);
		return runtime;
	})();
	modelRuntimeCache.set(cacheKey, created);
	created.catch(() => {
		modelRuntimeCache.delete(cacheKey);
	});
	return created;
}

/**
 * A hosted-plan model the server added after this runtime loaded its snapshot is not in the cached
 * catalog, and a long-lived process (the app, the daemon, a TUI) keeps that runtime for its lifetime.
 * Before reporting it unknown, ask the server for the list once (bounded, throttled; signed out or
 * offline it asks nothing or falls back to the snapshot). A model the runtime already lists never
 * costs a request.
 */
async function refreshDazziCatalogIfMissing(
	runtime: ModelRuntime,
	reference: AgentModelConfig | undefined,
	agentDir: string,
): Promise<void> {
	if (reference === undefined || reference.provider !== DAZZI_PROVIDER_ID) return;
	// A model with its own `baseUrl` is built from the config, not looked up in the catalog.
	if (isConfiguredEndpoint(reference)) return;
	if (runtime.getModel(DAZZI_PROVIDER_ID, reference.id) !== undefined) return;
	await refreshDazziCatalog(runtime, agentDir);
}

async function refreshOpenRouterCatalogIfMissing(
	runtime: ModelRuntime,
	reference: AgentModelConfig | undefined,
): Promise<void> {
	if (reference === undefined || reference.provider !== OPENROUTER_PROVIDER_ID) return;
	if (isConfiguredEndpoint(reference)) return;
	if (runtime.getModel(OPENROUTER_PROVIDER_ID, reference.id) !== undefined) return;
	await refreshOpenRouterCatalog(runtime);
}

export async function resolveModel(config: CliConfig, options: ResolveAgentModelOptions = {}): Promise<Model<Api>> {
	if (!config.model) {
		throw new ConfigError(
			'No model configured. Provide --model-provider and --model-id on the command line, or set the "model" key (with provider and id) in the config file.',
		);
	}
	const runtime = options.runtime ?? (await getModelRuntime(resolveAgentDir(options)));
	await refreshDazziCatalogIfMissing(runtime, config.model, resolveAgentDir(options));
	await refreshOpenRouterCatalogIfMissing(runtime, config.model);
	return resolveRegisteredModel(runtime, config.model);
}

export interface ResolvedAgentModel {
	readonly model: Model<Api>;
	readonly apiKey?: string;
	readonly providerApiKeys?: Readonly<Record<string, string>>;
}

export type AgentModelResolutionSource =
	"config" | "flags" | "env" | "local_runtime" | "catalog" | "configured_alias" | "mixed";

export interface AgentModelAuth {
	readonly present: boolean;
	readonly source: "env" | "local_runtime" | "pi_auth" | "catalog" | "none" | "unknown";
	readonly envName?: string;
}

export interface ResolvedAgentModelRole {
	readonly provider: string;
	readonly modelId: string;
	readonly displayName: string;
	readonly api: Api;
	readonly baseUrl: string | undefined;
	readonly contextWindow: number | undefined;
	readonly maxTokens: number | undefined;
	readonly capabilities: { readonly input: readonly string[]; readonly reasoning: boolean };
	readonly auth: AgentModelAuth;
	readonly resolutionSource: AgentModelResolutionSource;
}

export interface ResolvedAgentModelDetailed {
	readonly model: Model<Api>;
	readonly apiKey?: string;
	readonly providerApiKeys?: Readonly<Record<string, string>>;
	readonly role: ResolvedAgentModelRole;
}

interface ResolvedModelAuth {
	readonly apiKey?: string;
	readonly providerApiKeys?: Readonly<Record<string, string>>;
	readonly present: boolean;
	readonly source: AgentModelAuth["source"];
	readonly envName?: string;
}

interface AgentModelCore {
	readonly model: Model<Api>;
	readonly modelRef: AgentModelConfig | undefined;
	readonly fromLocal: boolean;
	readonly configuredEndpoint: boolean;
	readonly catalog: boolean;
	readonly local: LocalAutoRAGModel | undefined;
	readonly env: NodeJS.ProcessEnv;
	readonly auth: ResolvedModelAuth;
}

function noModelConfiguredMessage(localError: unknown): string {
	const reason = localError instanceof Error ? localError.message : String(localError);
	return (
		"No model configured. Sign in and pick one with `autorag tui` (`/login`, then `/model`), " +
		'or set "model": { "provider": ..., "id": ... } in the AutoRAG config (`autorag models list` shows the ids). ' +
		`The local Codex runtime fallback is unavailable: ${reason}`
	);
}

function localFallbackOptions(
	options: ResolveAgentModelOptions,
	modelId: string | undefined,
): LoadLocalAutoRAGModelOptions {
	return {
		...(options.configPath !== undefined ? { configPath: options.configPath } : {}),
		...(options.env !== undefined ? { env: options.env } : {}),
		...(modelId !== undefined ? { modelId } : {}),
	};
}

function localRuntimeAuth(local: LocalAutoRAGModel): ResolvedModelAuth {
	return {
		apiKey: local.apiKey,
		providerApiKeys: { [local.provider]: local.apiKey },
		present: true,
		source: "local_runtime",
	};
}

/**
 * Resolve the model selected through pi settings (`defaultProvider`/
 * `defaultModel`) when AutoRAG has no explicit model. Returns undefined when
 * settings name no model, the runtime does not know it, or the provider has no
 * configured credential — callers then fall back to the local codex runtime.
 */
async function resolvePiDefaultModel(
	runtime: ModelRuntime,
	options: ResolveAgentModelOptions,
): Promise<Model<Api> | undefined> {
	if (isEnvironmentOnlyAuth(options.env)) return undefined;
	let provider: string | undefined;
	let id: string | undefined;
	try {
		const settings = SettingsManager.create(options.cwd ?? process.cwd(), resolveAgentDir(options));
		provider = settings.getDefaultProvider();
		id = settings.getDefaultModel();
	} catch {
		return undefined;
	}
	if (provider === undefined || id === undefined) return undefined;
	const model = runtime.getModel(provider, id) as Model<Api> | undefined;
	if (model === undefined) return undefined;
	try {
		if ((await runtime.checkAuth(provider)) === undefined) return undefined;
	} catch {
		return undefined;
	}
	return model;
}

/**
 * Default chat model for a signed-in Dazzi Models user when neither AutoRAG's
 * config nor Pi's settings name one: {@link DEFAULT_DAZZI_CHAT_MODEL_ID} when
 * the catalog lists it, else the catalog's first model. Undefined when signed
 * out or when no catalog snapshot exists yet (the OpenRouter/local fallbacks
 * then apply).
 */
function resolveDazziDefaultModel(runtime: ModelRuntime, options: ResolveAgentModelOptions): Model<Api> | undefined {
	if (isEnvironmentOnlyAuth(options.env) || !isDazziSignedIn(resolveAgentDir(options))) return undefined;
	const catalog = runtime.getModels(DAZZI_PROVIDER_ID) as readonly Model<Api>[];
	return catalog.find((model) => model.id === DEFAULT_DAZZI_CHAT_MODEL_ID) ?? catalog[0];
}

function resolveConfiguredEndpointAuth(
	reference: AgentModelConfig & { baseUrl: string },
	model: Model<Api>,
	env: NodeJS.ProcessEnv,
	agentDir: string,
): ResolvedModelAuth {
	// Dazzi Models authenticates only with the credential `/login` stored; there
	// is no environment-variable key for it.
	if (model.provider === DAZZI_PROVIDER_ID) {
		const token = readDazziLoginToken(agentDir);
		return token === undefined
			? { present: false, source: "none" }
			: { apiKey: token, providerApiKeys: { [model.provider]: token }, present: true, source: "pi_auth" };
	}
	const envName = configuredApiKeyEnv(reference);
	const value = env[envName];
	const providerApiKeys = typeof value === "string" && value.length > 0 ? { [model.provider]: value } : undefined;
	const fromProcessEnv = process.env[envName];
	const present = providerApiKeys !== undefined || (typeof fromProcessEnv === "string" && fromProcessEnv.length > 0);
	return {
		...(providerApiKeys !== undefined ? { apiKey: providerApiKeys[model.provider], providerApiKeys } : {}),
		present,
		source: present ? "env" : "none",
		envName,
	};
}

async function resolveCatalogAuth(
	runtime: ModelRuntime,
	model: Model<Api>,
	env: NodeJS.ProcessEnv,
	strictEnv = false,
	agentDir: string = getAgentDir(),
): Promise<ResolvedModelAuth> {
	const envOnly = isEnvironmentOnlyAuth(env);
	if (!envOnly && (!strictEnv || hasStoredCredentialForProvider(model.provider, agentDir, env))) {
		try {
			const result = await runtime.getAuth(model);
			if (result !== undefined) {
				const apiKey = result.auth.apiKey;
				if (typeof apiKey === "string" && apiKey.length > 0) {
					return { apiKey, providerApiKeys: { [model.provider]: apiKey }, present: true, source: "pi_auth" };
				}
				return { present: true, source: "pi_auth" };
			}
		} catch {}
	}
	const envCred = resolveProviderEnvCredential(model.provider, env, !strictEnv);
	if (envCred !== undefined) {
		return {
			apiKey: envCred.apiKey,
			providerApiKeys: { [model.provider]: envCred.apiKey },
			present: true,
			source: "catalog",
			envName: envCred.envName,
		};
	}
	if (!strictEnv && getEnvApiKey(model.provider) !== undefined) {
		return { present: true, source: "catalog" };
	}
	const fallbackEnvName = getProviderEnvKeys(model.provider)[0] ?? providerApiKeyEnvName(model.provider);
	return { present: false, source: "none", envName: fallbackEnvName };
}

async function resolveAgentModelCore(
	config: CliConfig,
	options: ResolveAgentModelOptions = {},
): Promise<AgentModelCore> {
	const env = options.env ?? process.env;
	const strictEnv = options.env !== undefined;
	const agentDir = resolveAgentDir(options);
	const runtime = options.runtime ?? (await getModelRuntime(agentDir));
	const modelRef = config.model;
	await refreshDazziCatalogIfMissing(runtime, modelRef, agentDir);
	await refreshOpenRouterCatalogIfMissing(runtime, modelRef);

	if (modelRef !== undefined && isConfiguredEndpoint(modelRef)) {
		const catalogModel = resolveRuntimeCatalogModel(runtime, modelRef);
		const model = catalogModel ?? buildModelFromConfiguredEndpoint(modelRef);
		return {
			model,
			modelRef,
			fromLocal: false,
			configuredEndpoint: true,
			catalog: catalogModel !== undefined,
			local: undefined,
			env,
			auth: resolveConfiguredEndpointAuth(modelRef, model, env, agentDir),
		};
	}

	const registered = resolveBuiltInModel(runtime, modelRef);
	if (registered !== undefined) {
		return {
			model: registered,
			modelRef,
			fromLocal: false,
			configuredEndpoint: false,
			catalog: true,
			local: undefined,
			env,
			auth: await resolveCatalogAuth(runtime, registered, env, strictEnv, agentDir),
		};
	}

	if (modelRef === undefined) {
		const piDefault = await resolvePiDefaultModel(runtime, options);
		if (piDefault !== undefined) {
			return {
				model: piDefault,
				modelRef,
				fromLocal: false,
				configuredEndpoint: false,
				catalog: true,
				local: undefined,
				env,
				auth: await resolveCatalogAuth(runtime, piDefault, env, strictEnv, agentDir),
			};
		}
		const dazziDefault = resolveDazziDefaultModel(runtime, options);
		if (dazziDefault !== undefined) {
			return {
				model: dazziDefault,
				modelRef,
				fromLocal: false,
				configuredEndpoint: false,
				catalog: true,
				local: undefined,
				env,
				auth: await resolveCatalogAuth(runtime, dazziDefault, env, strictEnv, agentDir),
			};
		}
		const providerDefault = await selectAvailableProviderChatModel(runtime, env, agentDir, strictEnv);
		if (providerDefault !== undefined) {
			return {
				model: providerDefault,
				modelRef,
				fromLocal: false,
				configuredEndpoint: false,
				catalog: true,
				local: undefined,
				env,
				auth: await resolveCatalogAuth(runtime, providerDefault, env, strictEnv, agentDir),
			};
		}
		let local: LocalAutoRAGModel;
		try {
			local = loadLocalAutoRAGModel(localFallbackOptions(options, undefined));
		} catch (error) {
			throw new ConfigError(noModelConfiguredMessage(error));
		}
		return {
			model: local.model as Model<Api>,
			modelRef,
			fromLocal: true,
			configuredEndpoint: false,
			catalog: false,
			local,
			env,
			auth: localRuntimeAuth(local),
		};
	}

	const local = loadLocalAutoRAGModel(localFallbackOptions(options, modelRef.id));
	const fromLocal = modelRef.provider === local.provider;
	const model = fromLocal ? (local.model as Model<Api>) : resolveRegisteredModel(runtime, modelRef);
	return {
		model,
		modelRef,
		fromLocal,
		configuredEndpoint: false,
		catalog: !fromLocal,
		local: fromLocal ? local : undefined,
		env,
		auth: fromLocal ? localRuntimeAuth(local) : await resolveCatalogAuth(runtime, model, env, strictEnv, agentDir),
	};
}

export async function resolveAgentModel(
	config: CliConfig,
	options: ResolveAgentModelOptions = {},
): Promise<ResolvedAgentModel> {
	const core = await resolveAgentModelCore(config, options);
	return {
		model: core.model,
		...(core.auth.apiKey !== undefined ? { apiKey: core.auth.apiKey } : {}),
		...(core.auth.providerApiKeys !== undefined ? { providerApiKeys: core.auth.providerApiKeys } : {}),
	};
}

/**
 * Model for `autorag tui`. Same chain as {@link resolveAgentModel} (config model,
 * then Pi's settings default, then the signed-in Dazzi default) except that it
 * never falls back to the local runtime: with nothing to resolve it returns
 * undefined, so Pi's native `/login` and `/model` flows own first launch.
 */
export async function resolveTuiAgentModel(
	config: CliConfig,
	options: ResolveAgentModelOptions = {},
): Promise<ResolvedAgentModel | undefined> {
	if (config.model !== undefined) return resolveAgentModel(config, options);
	const env = options.env ?? process.env;
	const strictEnv = options.env !== undefined;
	const agentDir = resolveAgentDir(options);
	const runtime = options.runtime ?? (await getModelRuntime(agentDir));
	const model =
		(await resolvePiDefaultModel(runtime, options)) ??
		resolveDazziDefaultModel(runtime, options) ??
		(await selectAvailableProviderChatModel(runtime, env, agentDir, strictEnv));
	if (model === undefined) return undefined;
	const auth = await resolveCatalogAuth(runtime, model, env, strictEnv, agentDir);
	return {
		model,
		...(auth.apiKey !== undefined ? { apiKey: auth.apiKey } : {}),
		...(auth.providerApiKeys !== undefined ? { providerApiKeys: auth.providerApiKeys } : {}),
	};
}

/**
 * Check that a config file still resolves to a callable model, the way the
 * next `autorag` launch will read it: invalid JSON, a schema error, or a model
 * id that neither the pi catalog nor a declared endpoint knows is a problem.
 * A missing credential is not (that is `autorag health`'s `auth_missing`).
 * Resolves to a problem description, or `undefined` when the config is fine.
 */
export async function validateAgentConfigFile(
	configPath: string,
	options: ResolveAgentModelOptions = {},
): Promise<string | undefined> {
	// A launch-time model override would mask a broken file model; validate the file itself.
	const { AUTORAG_MODEL_PROVIDER: _provider, AUTORAG_MODEL_ID: _id, ...fileEnv } = options.env ?? process.env;
	try {
		const config = resolveConfig({ flags: { config: configPath }, env: fileEnv, readOnly: true });
		await resolveAgentModel(config, { ...options, env: fileEnv });
		return undefined;
	} catch (error) {
		return error instanceof Error ? error.message : String(error);
	}
}

async function resolveSessionAuxiliaryModel(
	config: CliConfig,
	options: ResolveAgentModelOptions,
	fallbackToSessionModel: boolean,
): Promise<DecompositionModel | undefined> {
	const env = options.env ?? process.env;
	const strictEnv = options.env !== undefined;
	const agentDir = resolveAgentDir(options);
	const runtime = options.runtime ?? (await getModelRuntime(agentDir));
	if (hasStoredCredentialForProvider(DAZZI_PROVIDER_ID, agentDir, env)) {
		const resolved = await resolveAgentModel(
			{ ...config, model: { provider: DAZZI_PROVIDER_ID, id: DEFAULT_DAZZI_QUERY_DECOMPOSITION_MODEL_ID } },
			{ ...options, runtime },
		);
		const apiKey = resolved.apiKey ?? resolved.providerApiKeys?.[resolved.model.provider];
		return { model: resolved.model, ...(apiKey !== undefined ? { apiKey } : {}) };
	}
	if (await hasProviderCredentialAsync(OPENROUTER_PROVIDER_ID, runtime, env, agentDir, strictEnv)) {
		const resolved = await resolveAgentModel(
			{ ...config, model: { ...OPENROUTER_QUERY_DECOMPOSITION_MODEL } },
			{ ...options, runtime },
		);
		const apiKey = resolved.apiKey ?? resolved.providerApiKeys?.[resolved.model.provider];
		return { model: resolved.model, ...(apiKey !== undefined ? { apiKey } : {}) };
	}
	let core: AgentModelCore | undefined;
	try {
		core = await resolveAgentModelCore(config, { ...options, runtime });
	} catch {
		core = undefined;
	}
	if (core !== undefined && (core.auth.present || core.configuredEndpoint)) {
		if (!core.configuredEndpoint && !core.fromLocal) {
			const fast = selectProviderCatalogModel(runtime, core.model.provider, "fast");
			if (fast !== undefined) {
				const fastAuth = await resolveCatalogAuth(runtime, fast, env, strictEnv, agentDir);
				const apiKey =
					fastAuth.apiKey ??
					fastAuth.providerApiKeys?.[fast.provider] ??
					core.auth.apiKey ??
					core.auth.providerApiKeys?.[fast.provider];
				return { model: fast, ...(apiKey !== undefined ? { apiKey } : {}) };
			}
		}
		if (!fallbackToSessionModel) return undefined;
		const apiKey = core.auth.apiKey ?? core.auth.providerApiKeys?.[core.model.provider];
		return { model: core.model, ...(apiKey !== undefined ? { apiKey } : {}) };
	}
	const resolved = await resolveAgentModel(
		{ ...config, model: { ...OPENROUTER_QUERY_DECOMPOSITION_MODEL } },
		{ ...options, runtime },
	);
	const apiKey = resolved.apiKey ?? resolved.providerApiKeys?.[resolved.model.provider];
	return { model: resolved.model, ...(apiKey !== undefined ? { apiKey } : {}) };
}

export async function resolveQueryDecompositionModel(
	config: CliConfig,
	options: ResolveAgentModelOptions = {},
): Promise<DecompositionModel | undefined> {
	if (config.queryDecomposition === false) return undefined;
	if (config.queryDecomposition?.model !== undefined) {
		const resolved = await resolveAgentModel({ ...config, model: config.queryDecomposition.model }, options);
		const apiKey = resolved.apiKey ?? resolved.providerApiKeys?.[resolved.model.provider];
		return { model: resolved.model, ...(apiKey !== undefined ? { apiKey } : {}) };
	}
	return resolveSessionAuxiliaryModel(config, options, false);
}

export async function resolveSllmDecisionModel(
	config: CliConfig,
	options: ResolveAgentModelOptions = {},
): Promise<SllmDecisionModel | undefined> {
	if (config.jev?.backend !== SLLM_BACKEND && config.jev?.fallback === false) return undefined;
	const explicit =
		config.jev?.sllm?.model ?? (config.queryDecomposition === false ? undefined : config.queryDecomposition?.model);
	if (explicit !== undefined) {
		const resolved = await resolveAgentModel({ ...config, model: explicit }, options);
		const apiKey = resolved.apiKey ?? resolved.providerApiKeys?.[resolved.model.provider];
		return { model: resolved.model, ...(apiKey !== undefined ? { apiKey } : {}) };
	}
	return resolveSessionAuxiliaryModel(config, options, true);
}

function providerApiKeyEnvName(provider: string): string {
	return `${provider.replace(/[^A-Za-z0-9_]/g, "_").toUpperCase()}_API_KEY`;
}

function resolveRoleSource(
	ref: AgentModelConfig | undefined,
	fromLocal: boolean,
	configuredEndpoint: boolean,
	catalog: boolean,
): AgentModelResolutionSource {
	if (configuredEndpoint) return "config";
	if (fromLocal) return "mixed";
	if (catalog) return "catalog";
	if (ref === undefined) return "local_runtime";
	return "config";
}

function buildResolvedRole(
	model: Model<Api>,
	auth: AgentModelAuth,
	resolutionSource: AgentModelResolutionSource,
): ResolvedAgentModelRole {
	return {
		provider: model.provider,
		modelId: model.id,
		displayName: model.name,
		api: model.api,
		baseUrl: model.baseUrl,
		contextWindow: model.contextWindow,
		maxTokens: model.maxTokens,
		capabilities: { input: model.input ?? [], reasoning: model.reasoning === true },
		auth,
		resolutionSource,
	};
}

export async function resolveAgentModelDetailed(
	config: CliConfig,
	options: ResolveAgentModelOptions = {},
): Promise<ResolvedAgentModelDetailed> {
	const core = await resolveAgentModelCore(config, options);
	const auth: AgentModelAuth = {
		present: core.auth.present,
		source: core.auth.source,
		...(core.auth.envName !== undefined ? { envName: core.auth.envName } : {}),
	};
	const source = resolveRoleSource(core.modelRef, core.fromLocal, core.configuredEndpoint, core.catalog);
	return {
		model: core.model,
		...(core.auth.apiKey !== undefined ? { apiKey: core.auth.apiKey } : {}),
		...(core.auth.providerApiKeys !== undefined ? { providerApiKeys: core.auth.providerApiKeys } : {}),
		role: buildResolvedRole(core.model, auth, source),
	};
}

export function readRawConfigObject(path: string): Record<string, unknown> {
	const parsed = readConfigFile(path, true);
	if (parsed === undefined) throw new ConfigError(`Config file not found: ${path}`);
	return { ...(parsed as Record<string, unknown>) };
}

/** Atomically replace a config file, preserving the caller's JSON object. */
export function writeConfigObject(path: string, config: unknown): void {
	if (config === null || typeof config !== "object" || Array.isArray(config)) {
		throw new ConfigError("Config file must be a JSON object");
	}
	mkdirSync(dirname(path), { recursive: true });
	const contents = `${JSON.stringify(config, null, 2)}\n`;
	const lock = acquireConfigWriteLock(path);
	try {
		replaceFileAtomically(path, contents, lock.assertOwned);
	} finally {
		lock.release();
	}
}

export function writeDefaultConfig(
	path: string,
	partial: Partial<CliConfig>,
	opts: {
		force?: boolean;
		atomicCreate?: boolean;
		cwd?: string;
		env?: NodeJS.ProcessEnv;
		/**
		 * Whether the target path was selected explicitly by the caller
		 * (`--config` / `AUTORAG_CONFIG`). When `false`, `force` refuses to
		 * replace an existing file: an implicit home config may only be
		 * replaced through an explicit config path. `undefined` (callers that
		 * do not distinguish) keeps the historical force semantics.
		 */
		explicit?: boolean;
	} = {},
): void {
	const cwd = resolve(opts.cwd ?? process.cwd());
	const workspacePath = resolvePersistedPath(partial.workspacePath ?? ".", cwd);
	const memoryPath =
		partial.memoryPath === undefined
			? join(resolveAutoRAGHome(opts.env), "memory.json")
			: resolvePersistedPath(partial.memoryPath, workspacePath);
	const full: CliConfig = {
		searchPaths: resolveSearchPaths(partial.searchPaths ?? ["."], cwd),
		workspacePath,
		memoryPath,
		languages: normalizeConfigLanguages(partial.languages),
	};
	if (partial.model) full.model = partial.model;
	// MinSync is always on; the normalizer rejects an attempt to disable it.
	// Never inject embedder id defaults; preserve partial embedder config as-is.
	const normalizedMethods = normalizeIndexingConfig({
		minSync: partial.minSync as MinSyncMethodConfig | false | undefined,
	});
	full.minSync = normalizedMethods.minSync;
	full.dupey = partial.dupey ?? { enabled: true };
	full.excludeExactDuplicates = partial.excludeExactDuplicates ?? true;
	if (partial.excludePaths !== undefined) full.excludePaths = resolveExcludePaths(partial.excludePaths, workspacePath);
	if (partial.limits !== undefined) full.limits = normalizeLimitsConfig(partial.limits);
	if (partial.refresh !== undefined) full.refresh = normalizeRefreshConfig(partial.refresh);
	if (partial.privacy !== undefined) full.privacy = normalizePrivacyConfig(partial.privacy);
	if (partial.parserOptions) full.parserOptions = partial.parserOptions;
	if (partial.visualParse !== undefined) {
		full.visualParse = normalizeVisualParseConfig(partial.visualParse, "visualParse");
	}
	if (partial.imageGeneration !== undefined) {
		full.imageGeneration = normalizeImageGenerationConfig(partial.imageGeneration, "imageGeneration");
	}
	// Reranking is opt-in and sends text to a remote model, so a new config carries no `rerank` block.
	if (partial.rerank !== undefined) full.rerank = partial.rerank;
	if (partial.jev !== undefined) full.jev = partial.jev;
	if (partial.queryDecomposition !== undefined) full.queryDecomposition = partial.queryDecomposition;
	mkdirSync(dirname(path), { recursive: true });
	const contents = `${JSON.stringify(full, null, 2)}\n`;
	const lock = acquireConfigWriteLock(path);
	try {
		const exists = existsSync(path);
		if (!opts.force && exists) {
			throw new ConfigError(`Config file already exists: ${path}`);
		}
		// `--force` must not silently replace an implicit home config: the
		// caller has to name the config explicitly (--config / AUTORAG_CONFIG).
		// The check runs inside the write lock so a concurrent first-time
		// writer still wins over a stale pre-lock existsSync.
		if (opts.force && opts.explicit === false && exists) {
			throw new ConfigError(
				`Refusing to overwrite existing config ${path} without an explicit config path. ` +
					"Pass --config <path> or set AUTORAG_CONFIG to select the config, or re-run without --force.",
			);
		}
		if (opts.force || opts.atomicCreate) replaceFileAtomically(path, contents, lock.assertOwned);
		else {
			lock.assertOwned();
			writeFileSync(path, contents, { encoding: "utf8", flag: "wx", flush: true, mode: 0o600 });
		}
	} catch (error) {
		if (!opts.force && isEexistError(error)) {
			throw new ConfigError(`Config file already exists: ${path}`);
		}
		throw error;
	} finally {
		lock.release();
	}
}
