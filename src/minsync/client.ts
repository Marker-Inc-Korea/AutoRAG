import { existsSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { resolveEmbeddingPrefixes } from "../embedding/prefixes.ts";
import {
	configuredEmbedderId,
	configuredMaxChunkSize,
	configuredVectorDimension,
	DEFAULT_MINSYNC_EMBEDDER_ID,
	defaultNativeEmbedderDimension,
	isNativeEmbedderId,
	isSparseOnlyEmbedder,
	type MinSyncEmbeddingIdentity,
	minSyncConfigPath,
	minSyncEmbeddingIdentityPath,
	rewriteEmbedderConfig,
	SPARSE_ONLY_EMBEDDER_ID,
	stripNativeEmbedderPrefix,
} from "./embedder-config.ts";
import {
	isWindowsDllNotFoundExitCode,
	minSyncBinaryMissingError,
	minSyncWindowsRuntimeMissingError,
} from "./errors.ts";
import { resolveMinSyncRetrieverPlan } from "./hardware.ts";
import { ensureLocalEmbedder } from "./local-embedder.ts";
import { type ProcessResult, spawnProcess } from "./process.ts";
import type {
	MinSyncBm25Config,
	MinSyncEmbedderConfig,
	MinSyncFileFailure,
	MinSyncQueryHit,
	MinSyncRetrievers,
	MinSyncSparseConfig,
	MinSyncSyncProgress,
	MinSyncSyncResult,
} from "./types.ts";

export interface MinSyncClientOptions {
	readonly binaryPath: string;
	readonly workspacePath: string;
	readonly embedder?: MinSyncEmbedderConfig;
	readonly sparse?: MinSyncSparseConfig;
	readonly bm25?: MinSyncBm25Config;
	readonly maxChunkSize?: number;
	/** `[sync] max_file_bytes` to write into the workspace config on sync (raised for audio and video). */
	readonly maxFileBytes?: number;
}

/**
 * MinSync's native query modes: dense vector, learned-sparse (SPLADE), Okapi BM25
 * (`bm25-index.inv`), and hybrid fusion. For arbitrary combinations of all three
 * retrievers, use {@link MinSyncClient.queryWithRetrievers}.
 */
export type MinSyncQueryMode = "vector" | "sparse" | "bm25" | "hybrid";

const API_KEY_ENV_PATTERN = /^[A-Za-z_][A-Za-z0-9_]*$/;

/** `minsync sync` exits 3 with "another sync is in progress" while another run holds `.minsync/lock`. */
const MINSYNC_LOCK_HELD_EXIT_CODE = 3;

/** `minsync check` exits 4 when the vector store preflight fails, and 5 when the embedder preflight fails. */
const MINSYNC_VECTORSTORE_UNHEALTHY_EXIT_CODE = 4;
const MINSYNC_EMBEDDER_UNHEALTHY_EXIT_CODE = 5;

/** `minsync sync` exits 6 when it completed but skipped files it could not read, chunk, or embed (`partial: true`). */
const MINSYNC_PARTIAL_SYNC_EXIT_CODE = 6;

export class MinSyncQueryError extends Error {
	readonly code: number | null;
	readonly stderr: string;
	readonly diagnostic = {
		code: "embedder-unavailable" as const,
		message: "Semantic embedder is unavailable.",
		retryable: true,
	};

	constructor(code: number | null, stderr: string, platform: NodeJS.Platform = process.platform) {
		const message = isWindowsDllNotFoundExitCode(code, platform)
			? minSyncWindowsRuntimeMissingError(stderr || undefined).message
			: stderr || `MinSync query failed with exit code ${code ?? "unknown"}`;
		super(message);
		this.name = "MinSyncQueryError";
		this.code = code;
		this.stderr = stderr;
	}
}

export class MinSyncClient {
	private readonly binaryPath: string;
	private readonly workspacePath: string;
	private readonly embedder: MinSyncEmbedderConfig | undefined;
	private readonly sparse: MinSyncSparseConfig | undefined;
	private readonly bm25: MinSyncBm25Config | undefined;
	private readonly maxChunkSize: number | undefined;
	private readonly maxFileBytes: number | undefined;

	constructor(options: MinSyncClientOptions) {
		this.binaryPath = options.binaryPath;
		this.workspacePath = options.workspacePath;
		const resolved = resolveMinSyncRetrieverPlan({
			...(options.embedder === undefined ? {} : { embedder: options.embedder }),
			...(options.sparse === undefined ? {} : { sparse: options.sparse }),
			...(options.bm25 === undefined ? {} : { bm25: options.bm25 }),
		});
		this.embedder = resolved.embedder;
		this.sparse = resolved.sparse;
		this.bm25 = options.bm25 === undefined ? undefined : resolved.bm25;
		this.maxChunkSize = options.maxChunkSize;
		this.maxFileBytes = options.maxFileBytes;
	}

	/**
	 * What MinSync is told to embed with. No `id`, or a `native:` id, is MinSync's own Qwen3 engine, which
	 * MinSync provisions and runs (in-process, or through an im-not-llm `inl serve` daemon it finds on its own).
	 * {@link SPARSE_ONLY_EMBEDDER_ID} is a sparse-only index: only the id is passed on, since a dimension or an
	 * endpoint left over from a dense setup would describe vectors MinSync no longer builds.
	 * Anything else is an endpoint the operator configured, passed through untouched.
	 */
	private effectiveEmbedder(): { config: MinSyncEmbedderConfig; identity?: MinSyncEmbeddingIdentity } {
		const configured = this.embedder;
		if (isSparseOnlyEmbedder(configured)) return { config: { id: SPARSE_ONLY_EMBEDDER_ID } };
		const isNative =
			configured?.baseUrl === undefined && (configured?.id === undefined || isNativeEmbedderId(configured.id));
		if (!isNative) return { config: configured ?? {} };
		const id = configured?.id ?? DEFAULT_MINSYNC_EMBEDDER_ID;
		const dimension = configured?.dimension ?? defaultNativeEmbedderDimension(id);
		// An operator value, including "", wins; otherwise the model's own default applies (Qwen3 / EmbeddingGemma 2).
		const prefixes = resolveEmbeddingPrefixes(configured);
		const isMultimodal = id.startsWith("native-multimodal:");
		return {
			config: {
				...configured,
				id,
				dimension,
				...(configured?.queryPrefix === undefined && prefixes.query !== "" ? { queryPrefix: prefixes.query } : {}),
				...(configured?.passagePrefix === undefined && prefixes.passage !== ""
					? { passagePrefix: prefixes.passage }
					: {}),
			},
			identity: {
				provider: isMultimodal ? "native-multimodal" : "native",
				model: stripNativeEmbedderPrefix(id),
				artifactRevision: "default",
				dimension,
				queryPrefix: prefixes.query,
				passagePrefix: prefixes.passage,
				runtimeBuild: isMultimodal ? "minsync-native-multimodal" : "minsync-native",
			},
		};
	}

	private readIdentity(): MinSyncEmbeddingIdentity | undefined {
		try {
			const value: unknown = JSON.parse(readFileSync(minSyncEmbeddingIdentityPath(this.workspacePath), "utf8"));
			return isIdentity(value) ? value : undefined;
		} catch {
			return undefined;
		}
	}

	private writeIdentity(identity: MinSyncEmbeddingIdentity): void {
		writeFileSync(minSyncEmbeddingIdentityPath(this.workspacePath), `${JSON.stringify(identity, null, 2)}\n`);
	}

	private identityMismatch(identity: MinSyncEmbeddingIdentity): boolean {
		const previous = this.readIdentity();
		if (previous === undefined) return true;
		// Document vectors do not depend on the query prefix, so changing it alone must not force a re-embed.
		const { queryPrefix: _previousQuery, ...previousDocuments } = previous;
		const { queryPrefix: _currentQuery, ...currentDocuments } = identity;
		return JSON.stringify(previousDocuments) !== JSON.stringify(currentDocuments);
	}

	async sync(
		force = false,
		signal?: AbortSignal,
		onProgress?: (progress: MinSyncSyncProgress) => void,
	): Promise<MinSyncSyncResult> {
		if (!existsSync(this.binaryPath)) throw minSyncBinaryMissingError();
		const effective = this.effectiveEmbedder();
		try {
			await ensureLocalEmbedder({ baseUrl: effective.config.baseUrl, timeoutMs: effective.config.timeoutMs });
		} catch (error) {
			const reason = error instanceof Error ? error.message : "Semantic embedder is unavailable.";
			return {
				ok: false,
				synced: 0,
				workspacePath: this.workspacePath,
				reason,
				diagnostic: { code: "embedder-unavailable", message: reason, retryable: true },
			};
		}
		const embedder = effective.config;
		if (embedder.apiKeyEnv) {
			const envName = embedder.apiKeyEnv;
			if (!API_KEY_ENV_PATTERN.test(envName)) {
				return { ok: false, synced: 0, workspacePath: this.workspacePath, reason: "invalid-api-key-env" };
			}
			const envValue = process.env[envName];
			if (typeof envValue !== "string" || envValue.length === 0) {
				return {
					ok: false,
					synced: 0,
					workspacePath: this.workspacePath,
					reason: `missing-api-key-env:${envName}`,
				};
			}
		}
		// The embedder `timeoutMs` is a per-request embedding timeout: it is
		// written to MinSync's config.toml as `timeout_seconds` and governs
		// individual embedding HTTP requests inside the MinSync binary. It must
		// never double as a process-wide kill timer: a full reindex legitimately
		// runs for minutes or hours, and a small embedder timeout previously
		// SIGTERM'd `minsync sync` mid-run. Spawn init, check, and sync without a
		// process timeout so a long sync always runs to completion; only the
		// caller's `signal` can stop them, and it takes the whole process tree.
		const spawnOptions = signal === undefined ? {} : { signal };
		const initialized = existsSync(minSyncConfigPath(this.workspacePath));
		// A dense index cannot become sparse-only in place (or back): the vector column's dimension differs, so
		// MinSync refuses the store. Switching re-initializes the workspace and rebuilds it from the staged files.
		const sparseOnly = isSparseOnlyEmbedder(this.embedder);
		const modeSwitched =
			initialized && (configuredEmbedderId(this.workspacePath) === SPARSE_ONLY_EMBEDDER_ID) !== sparseOnly;

		if (!initialized || modeSwitched) {
			const initArgs = ["init", "--format", "json"];
			if (modeSwitched) initArgs.push("--force");
			if (this.embedder?.id) {
				initArgs.push("--embedder", this.embedder.id);
			}
			// `[sparse]` and `[bm25]` are written via `rewriteEmbedderConfig` right below so
			// `minsync init` stays independent of which retriever tables a release knows.
			const init = await this.spawn(initArgs, spawnOptions);
			if (!init.ok || !existsSync(minSyncConfigPath(this.workspacePath))) {
				if (isWindowsDllNotFoundExitCode(init.code)) {
					throw minSyncWindowsRuntimeMissingError(init.stderr.trim() || undefined);
				}
				return {
					ok: false,
					synced: 0,
					workspacePath: this.workspacePath,
					reason: "init-failed",
					...(init.stderr.trim() === ""
						? {}
						: { diagnostic: { code: "sync-failed" as const, message: init.stderr.trim(), retryable: true } }),
				};
			}
			// The dense vectors this file describes are gone with the old store.
			if (modeSwitched) rmSync(minSyncEmbeddingIdentityPath(this.workspacePath), { force: true });
		}
		// Read before the rewrite below: the rewrite changes what these report.
		const chunkSizeChanged =
			this.maxChunkSize !== undefined && configuredMaxChunkSize(this.workspacePath) !== this.maxChunkSize;
		const dimensionChanged =
			embedder.dimension !== undefined && configuredVectorDimension(this.workspacePath) !== embedder.dimension;
		const configPath = minSyncConfigPath(this.workspacePath);
		const originalConfig = readConfigSnapshot(configPath);
		const configRewritten = rewriteEmbedderConfig(this.workspacePath, embedder, {
			...(this.maxChunkSize === undefined ? {} : { maxChunkSize: this.maxChunkSize }),
			...(this.maxFileBytes === undefined ? {} : { maxFileBytes: this.maxFileBytes }),
			...(this.sparse === undefined ? {} : { sparse: this.sparse }),
			...(this.bm25 === undefined ? {} : { bm25: this.bm25 }),
		});
		const restoreConfig = () => {
			if (configRewritten && originalConfig !== undefined) writeFileSync(configPath, originalConfig);
		};
		try {
			return await this.checkAndSync(
				force || modeSwitched || chunkSizeChanged || dimensionChanged,
				signal,
				effective,
				restoreConfig,
				onProgress,
			);
		} catch (error) {
			// An aborted run must not leave this run's embedder settings in the managed config.
			restoreConfig();
			throw error;
		}
	}

	private lockHeldResult(stderr: string): MinSyncSyncResult {
		return {
			ok: false,
			synced: 0,
			workspacePath: this.workspacePath,
			reason: "lock-held",
			diagnostic: {
				code: "minsync-lock-held",
				message: stderr ? stderr.trim() : "Another MinSync sync holds the workspace lock.",
				retryable: true,
			},
		};
	}

	private async checkAndSync(
		forceFull: boolean,
		signal: AbortSignal | undefined,
		effective: { config: MinSyncEmbedderConfig; identity?: MinSyncEmbeddingIdentity },
		restoreConfig: () => void,
		onProgress?: (progress: MinSyncSyncProgress) => void,
	): Promise<MinSyncSyncResult> {
		const spawnOptions = signal === undefined ? {} : { signal };
		const cursorPath = join(this.workspacePath, ".minsync", "cursor.json");
		const check = await this.spawn(["check", "--format", "json"], spawnOptions);
		// MinSync takes the workspace lock for `check` as well as `sync`, so a held lock surfaces at either stage.
		if (!check.ok && check.code === MINSYNC_LOCK_HELD_EXIT_CODE) {
			restoreConfig();
			return this.lockHeldResult(check.stderr);
		}
		const checkFailure = readCheckFailure(check.stdout, check.code);
		if (checkFailure || !check.ok) {
			restoreConfig();
			const reason = checkFailure ?? "check-failed";
			const isEmbedder =
				check.code === MINSYNC_EMBEDDER_UNHEALTHY_EXIT_CODE || (checkFailure?.includes("embedder") ?? false);
			const stderrMessage = check.stderr ? check.stderr.trim() : undefined;
			return {
				ok: false,
				synced: 0,
				workspacePath: this.workspacePath,
				reason,
				diagnostic: {
					// Only an embedder preflight failure is an embedder problem; a vector store or generic
					// preflight failure is not.
					code: isEmbedder ? "embedder-unavailable" : "sync-failed",
					message: stderrMessage || checkFailure || "MinSync check failed.",
					retryable: true,
				},
			};
		}
		const identityChanged = effective.identity !== undefined && this.identityMismatch(effective.identity);
		const fullReindex = forceFull || identityChanged;
		const syncArgs =
			existsSync(cursorPath) && !fullReindex
				? ["sync", "--format", "json", "--progress", "jsonl"]
				: ["sync", "--full", "--format", "json", "--progress", "jsonl"];
		const result = await this.spawn(syncArgs, {
			...spawnOptions,
			...(onProgress === undefined
				? {}
				: {
						onStdoutLine: (line: string) => {
							const update = readSyncProgress(line);
							if (update === undefined) return;
							try {
								onProgress(update);
							} catch {
								// Progress is observational; a host callback must not interrupt the sync.
							}
						},
					}),
		});
		if (!result.ok && result.code === MINSYNC_LOCK_HELD_EXIT_CODE) {
			restoreConfig();
			return this.lockHeldResult(result.stderr);
		}
		const partial =
			!result.ok && result.code === MINSYNC_PARTIAL_SYNC_EXIT_CODE ? readPartialSync(result.stdout) : undefined;
		if (!result.ok && partial === undefined) {
			restoreConfig();
			return {
				ok: false,
				synced: 0,
				workspacePath: this.workspacePath,
				reason: "sync-failed",
				diagnostic: {
					code: "sync-failed",
					message: result.stderr ? result.stderr.trim() : "MinSync sync failed.",
					retryable: true,
				},
			};
		}
		if (!existsSync(cursorPath)) {
			restoreConfig();
			return { ok: false, synced: 0, workspacePath: this.workspacePath, reason: "not-ready: missing cursor" };
		}
		if (effective.identity) this.writeIdentity(effective.identity);
		const filesFailed = partial?.filesFailed ?? [];
		return {
			ok: true,
			synced: readSyncedCount(result.stdout),
			workspacePath: this.workspacePath,
			...(filesFailed.length > 0 ? { filesFailed } : {}),
			...(identityChanged
				? {
						diagnostic: {
							code: "embedding-identity-mismatch" as const,
							message: "Embedding identity changed; MinSync performed a full reindex.",
						},
					}
				: {}),
		};
	}

	async query(
		text: string,
		topK: number,
		mode: MinSyncQueryMode = "vector",
		signal?: AbortSignal,
	): Promise<readonly MinSyncQueryHit[]> {
		if (!existsSync(this.binaryPath)) throw minSyncBinaryMissingError();
		const result = await this.spawn(["query", "--format", "json", "--mode", mode, "-k", String(topK), text], {
			...(signal === undefined ? {} : { signal }),
		});
		if (!result.ok) throw new MinSyncQueryError(result.code, result.stderr);
		return parseQueryHits(result.stdout);
	}

	/**
	 * Query MinSync using independent retriever on/off switches (`--vector`, `--sparse`, `--bm25`),
	 * enabling arbitrary multi-retriever combinations (including all three for LTR feature capture).
	 */
	async queryWithRetrievers(
		text: string,
		topK: number,
		retrievers: MinSyncRetrievers,
		signal?: AbortSignal,
	): Promise<readonly MinSyncQueryHit[]> {
		if (!existsSync(this.binaryPath)) throw minSyncBinaryMissingError();
		const args = ["query", "--format", "json", "-k", String(topK)];
		if (retrievers.vector !== undefined) args.push(retrievers.vector ? "--vector" : "--vector=false");
		if (retrievers.sparse !== undefined) args.push(retrievers.sparse ? "--sparse" : "--sparse=false");
		if (retrievers.bm25 !== undefined) args.push(retrievers.bm25 ? "--bm25" : "--bm25=false");
		args.push(text);
		const result = await this.spawn(args, {
			...(signal === undefined ? {} : { signal }),
		});
		if (!result.ok) throw new MinSyncQueryError(result.code, result.stderr);
		return parseQueryHits(result.stdout);
	}

	private async spawn(
		args: readonly string[],
		options: {
			readonly timeoutMs?: number;
			readonly signal?: AbortSignal;
			readonly onStdoutLine?: (line: string) => void;
		} = {},
	): Promise<ProcessResult> {
		return spawnProcess(this.binaryPath, args, this.workspacePath, { ...options, env: this.childEnv() });
	}

	/**
	 * MinSync's `openai:` embedder reads its bearer token from `OPENAI_API_KEY` only. The operator names the
	 * variable that holds their key with `apiKeyEnv`, so that value is what the child receives as
	 * `OPENAI_API_KEY`. A local `native:` embedder needs no key and the environment is left as it is.
	 */
	private childEnv(): NodeJS.ProcessEnv | undefined {
		const name = this.embedder?.apiKeyEnv;
		if (name === undefined || !API_KEY_ENV_PATTERN.test(name)) return undefined;
		const key = process.env[name];
		return key === undefined || key.length === 0 ? undefined : { ...process.env, OPENAI_API_KEY: key };
	}
}

function readConfigSnapshot(configPath: string): string | undefined {
	try {
		return readFileSync(configPath, "utf8");
	} catch (error) {
		if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
		throw error;
	}
}

function readPartialSync(stdout: string): { readonly filesFailed: readonly MinSyncFileFailure[] } | undefined {
	const parsed = parseSyncOutput(stdout);
	if (!isRecord(parsed) || parsed.partial !== true) return undefined;
	const failures = Array.isArray(parsed.files_failed) ? parsed.files_failed : [];
	return {
		filesFailed: failures.filter(isRecord).map((failure) => ({
			path: typeof failure.path === "string" ? failure.path : "(unknown)",
			stage: typeof failure.stage === "string" ? failure.stage : "unknown",
			error: typeof failure.error === "string" ? failure.error : "unknown error",
		})),
	};
}

function readSyncedCount(stdout: string): number {
	const parsed = parseSyncOutput(stdout);
	if (!isRecord(parsed)) return 0;
	for (const key of ["files_processed", "synced"]) {
		const count = parsed[key];
		if (typeof count === "number" && Number.isFinite(count)) return count;
	}
	return 0;
}

function readSyncProgress(line: string): MinSyncSyncProgress | undefined {
	const event = parseJson(line);
	if (!isRecord(event) || !["start", "batch", "heartbeat", "done"].includes(String(event.event))) return undefined;
	const total = event.total ?? event.total_files;
	const processed = event.event === "start" ? (event.resumed ?? 0) : event.processed;
	if (
		typeof processed !== "number" ||
		!Number.isInteger(processed) ||
		processed < 0 ||
		typeof total !== "number" ||
		!Number.isInteger(total) ||
		total < processed
	)
		return undefined;
	return { processed, total };
}

function parseSyncOutput(stdout: string): unknown {
	const direct = parseJson(stdout);
	if (direct !== undefined) return direct;
	const lines = stdout.trim().split("\n");
	for (let index = lines.length - 1; index >= 0; index -= 1) {
		const parsed = parseJson(lines[index]);
		if (parsed !== undefined) return parsed;
	}
	return undefined;
}

function readCheckFailure(stdout: string, exitCode: number | null): string | undefined {
	const parsed = parseJson(stdout);
	if (isRecord(parsed)) {
		if (parsed.embedder_ok !== true) return "check-failed: embedder unavailable";
		if (parsed.vectorstore_ok !== true) return "check-failed: vector store unavailable";
		if (parsed.all_passed === false) return "check-failed: preflight unhealthy";
		return undefined;
	}
	if (exitCode === MINSYNC_EMBEDDER_UNHEALTHY_EXIT_CODE) return "check-failed: embedder unavailable";
	if (exitCode === MINSYNC_VECTORSTORE_UNHEALTHY_EXIT_CODE) return "check-failed: vector store unavailable";
	if (exitCode === 0) return "check-failed: invalid response";
	return undefined;
}

function parseQueryHits(stdout: string): readonly MinSyncQueryHit[] {
	const parsed = parseJson(stdout);
	const candidates = Array.isArray(parsed) ? parsed : isRecord(parsed) ? parsed.results : [];
	if (!Array.isArray(candidates)) return [];
	return candidates.filter(isMinSyncQueryHit).map((hit) => {
		const record: Record<string, unknown> = isRecord(hit) ? hit : {};
		const docId = record.doc_id;
		const headingPath = record.heading_path;
		return {
			path: hit.path,
			score: hit.score,
			text: hit.text,
			...(typeof headingPath === "string" && headingPath.length > 0 ? { headingPath } : {}),
			...(typeof docId === "string" && docId.length > 0 ? { docId } : {}),
			...(typeof record.vector_rank === "number" ? { vectorRank: record.vector_rank } : {}),
			...(typeof record.sparse_rank === "number" ? { sparseRank: record.sparse_rank } : {}),
			...(typeof record.bm25_rank === "number" ? { bm25Rank: record.bm25_rank } : {}),
			...(typeof record.vector_score === "number" ? { vectorScore: record.vector_score } : {}),
			...(typeof record.sparse_score === "number" ? { sparseScore: record.sparse_score } : {}),
			...(typeof record.bm25_score === "number" ? { bm25Score: record.bm25_score } : {}),
		};
	});
}

function parseJson(text: string): unknown {
	try {
		return JSON.parse(text);
	} catch (error) {
		if (error instanceof SyntaxError) return undefined;
		throw error;
	}
}

function isMinSyncQueryHit(value: unknown): value is MinSyncQueryHit {
	if (!isRecord(value)) return false;
	return typeof value.path === "string" && typeof value.score === "number" && typeof value.text === "string";
}

function isIdentity(value: unknown): value is MinSyncEmbeddingIdentity {
	if (!isRecord(value)) return false;
	return ["provider", "model", "artifactRevision", "dimension", "queryPrefix", "passagePrefix", "runtimeBuild"].every(
		(key) => key in value,
	);
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null;
}
