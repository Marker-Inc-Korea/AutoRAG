import { existsSync } from "node:fs";
import { readFile, realpath, stat } from "node:fs/promises";
import { basename, join, normalize } from "node:path";
import { readPagesSidecarAsync } from "../mirror/pages-sidecar.ts";
import { DEFAULT_MAX_MEDIA_BYTES, mediaKindOfPath } from "../parser/media-metadata.ts";
import type { ParsedPages } from "../parser/pages.ts";
import { abortReason } from "../process/abort-reason.ts";
import {
	buildChunkLocationIndex,
	type ChunkLocation,
	type ChunkLocationIndex,
	locateChunkInIndex,
} from "../retrieval/chunk-location.ts";
import { OVERFETCH_ABSOLUTE_CAP, type RecordCut } from "../retrieval/record-cut.ts";
import { matchesVirtualPathScope } from "../retrieval/scope.ts";
import { describeRetrievalError } from "../retrieval/skip.ts";
import type {
	RetrievalMethod,
	RetrievalMethodDescriptor,
	RetrievalMissingSource,
	RetrievalOptions,
	RetrievalResult,
} from "../retrieval/types.ts";
import { isMinSyncBinaryMissing, resolveMinSyncBinary } from "./binary.ts";
import { type MinSyncChannelEntry, retrieveMinSyncChannelUnion } from "./channel-union.ts";
import type { MinSyncQueryMode } from "./client.ts";
import { MinSyncClient } from "./client.ts";
import {
	configuredEmbedderId,
	configuredSparseId,
	isBm25Enabled,
	isBm25OnlyConfig,
	isMultimodalEmbedder,
	isSparseDisabled,
	isSparseOnlyEmbedder,
	NONE_SPARSE_ID,
	SPARSE_ONLY_EMBEDDER_ID,
	stripNativeEmbedderPrefix,
} from "./embedder-config.ts";
import { type MinSyncIndexingTier, resolveMinSyncRetrieverPlan } from "./hardware.ts";
import type { EnsureMinSyncBinaryOptions } from "./installer.ts";
import { describeMediaHit, parseMediaWindowHeading } from "./media-hit.ts";
import { mediaIndexingEnabled } from "./media-support.ts";
import { minSyncWorkspaceRoot } from "./paths.ts";
import type {
	MinSyncBm25Config,
	MinSyncEmbedderConfig,
	MinSyncQueryHit,
	MinSyncSparseConfig,
	MinSyncSyncProgress,
	MinSyncSyncResult,
} from "./types.ts";
import { buildMinSyncPathMapAsync, syncMinSyncWorkspace } from "./workspace.ts";
import { beginFirstBuild, type FirstBuildSession, runWorkspaceQuery, runWorkspaceSync } from "./workspace-lock.ts";

export interface MinSyncVectorMethodOptions {
	readonly root: string;
	readonly binaryPath?: string;
	readonly workspacePath?: string;
	readonly installer?: Omit<EnsureMinSyncBinaryOptions, "root">;
	readonly autoInstall?: boolean;
	readonly embedder?: MinSyncEmbedderConfig;
	readonly sparse?: MinSyncSparseConfig;
	readonly bm25?: MinSyncBm25Config;
	readonly maxChunkSize?: number;
	readonly mode?: MinSyncQueryMode;
	readonly defaultTopK?: number;
	readonly scopedTopK?: number;
	readonly recordCut?: RecordCut;
}

export type MinSyncHybridMethodOptions = Omit<MinSyncVectorMethodOptions, "mode">;

export interface MinSyncHybridChannelProviders {
	readonly primary: () => MinSyncVectorMethod;
	readonly sparse?: () => MinSyncVectorMethod | undefined;
	readonly bm25?: () => MinSyncVectorMethod | undefined;
}

function readBuiltWorkspaceTier(workspacePath: string): "bm25-only" | "sparse+bm25" | undefined {
	const embedderId = configuredEmbedderId(workspacePath);
	if (embedderId !== SPARSE_ONLY_EMBEDDER_ID) return undefined;
	return configuredSparseId(workspacePath) === NONE_SPARSE_ID ? "bm25-only" : "sparse+bm25";
}

function fileSystemErrorCode(error: unknown): string | undefined {
	const code = error instanceof Error ? (error as NodeJS.ErrnoException).code : undefined;
	return typeof code === "string" ? code : undefined;
}

export class MinSyncVectorMethod implements RetrievalMethod {
	private readonly root: string;
	private readonly binaryPath: string | undefined;
	private readonly workspacePath: string;
	private readonly installer: Omit<EnsureMinSyncBinaryOptions, "root"> | undefined;
	private readonly autoInstall: boolean;
	private readonly embedder: MinSyncEmbedderConfig | undefined;
	private readonly sparse: MinSyncSparseConfig | undefined;
	private readonly bm25: MinSyncBm25Config | undefined;
	private readonly resolvedTierValue: MinSyncIndexingTier;
	private readonly maxChunkSize: number | undefined;
	private readonly mode: MinSyncQueryMode;
	private readonly defaultTopK: number;
	private readonly scopedTopK: number;
	private readonly recordCut: RecordCut | undefined;

	constructor(options: MinSyncVectorMethodOptions) {
		this.root = options.root;
		this.binaryPath = options.binaryPath;
		this.workspacePath = options.workspacePath ?? minSyncWorkspaceRoot(options.root);
		this.installer = options.installer;
		this.autoInstall = options.autoInstall ?? true;
		const resolved = resolveMinSyncRetrieverPlan({
			...(options.embedder === undefined ? {} : { embedder: options.embedder }),
			...(options.sparse === undefined ? {} : { sparse: options.sparse }),
			...(options.bm25 === undefined ? {} : { bm25: options.bm25 }),
		});
		this.embedder = resolved.embedder;
		this.sparse = resolved.sparse;
		this.bm25 = options.bm25 === undefined ? undefined : resolved.bm25;
		this.resolvedTierValue = resolved.tier;
		this.maxChunkSize = options.maxChunkSize;
		this.defaultTopK = options.defaultTopK ?? 50;
		this.scopedTopK = options.scopedTopK ?? 100;
		this.recordCut = options.recordCut;
		if (isBm25OnlyConfig(this.embedder, this.sparse)) {
			this.mode = "bm25";
		} else if (isSparseOnlyEmbedder(this.embedder)) {
			this.mode = options.mode === "bm25" ? "bm25" : "sparse";
		} else if (options.mode === "hybrid" && isSparseDisabled(this.sparse)) {
			this.mode = isBm25Enabled(this.bm25) ? "hybrid" : "vector";
		} else {
			this.mode = options.mode ?? "vector";
		}
	}

	describe(): RetrievalMethodDescriptor {
		return {
			name: "minsync",
			type: this.mode,
			description:
				this.mode === "bm25"
					? "MinSync-backed multilingual Okapi BM25 retrieval over parsed markdown mirrors"
					: this.mode === "sparse"
						? "MinSync-backed SPLADE sparse retrieval over parsed markdown mirrors"
						: this.mode === "hybrid"
							? "MinSync-backed hybrid retrieval over parsed markdown mirrors"
							: "MinSync-backed semantic vector retrieval over parsed markdown mirrors",
			status: "active",
			capabilities: [
				...(this.mode === "sparse" || this.mode === "bm25"
					? ["lexical"]
					: this.mode === "hybrid"
						? ["semantic", "lexical"]
						: ["semantic"]),
				"incremental",
				"parsed-mirrors",
				"virtual-paths",
			],
		};
	}

	resolvedTier(): MinSyncIndexingTier {
		return this.resolvedTierValue;
	}

	queryEmbedderModel(): string | undefined {
		if (readBuiltWorkspaceTier(this.workspacePath) !== undefined) return undefined;
		const id = this.embedder?.id;
		if (id === undefined || isSparseOnlyEmbedder(this.embedder)) return undefined;
		return stripNativeEmbedderPrefix(id);
	}

	beginFirstBuild(): FirstBuildSession | undefined {
		return beginFirstBuild(this.workspacePath);
	}

	async sync(
		force = false,
		signal?: AbortSignal,
		onProgress?: (progress: MinSyncSyncProgress) => void,
		session?: FirstBuildSession,
		options?: { readonly tierOverride?: MinSyncIndexingTier },
	): Promise<MinSyncSyncResult> {
		return runWorkspaceSync(
			this.workspacePath,
			() => this.syncUnlocked(force, signal, onProgress, options?.tierOverride),
			{
				...(session === undefined ? {} : { session }),
			},
		);
	}

	private async syncUnlocked(
		force: boolean,
		signal: AbortSignal | undefined,
		onProgress?: (progress: MinSyncSyncProgress) => void,
		tierOverride?: MinSyncIndexingTier,
	): Promise<MinSyncSyncResult> {
		if (signal?.aborted) throw abortReason(signal);
		const binaryPath = await this.resolveBinary();
		const effectiveEmbedder =
			tierOverride === "bm25-only" || tierOverride === "sparse+bm25" ? { id: "none" } : this.embedder;
		const effectiveSparse = tierOverride === "bm25-only" ? { id: "none" } : this.sparse;
		const effectiveBm25 =
			tierOverride === "bm25-only" || tierOverride === "sparse+bm25"
				? { enabled: true, language: this.bm25?.language ?? "multilingual" }
				: this.bm25;
		const staging = syncMinSyncWorkspace(this.root, {
			workspacePath: this.workspacePath,
			minSyncBinaryPath: binaryPath,
			stageRawImages: isMultimodalEmbedder(effectiveEmbedder),
			stageRawMedia: mediaIndexingEnabled(effectiveEmbedder),
		});
		const withStaging = (result: MinSyncSyncResult): MinSyncSyncResult => ({
			...result,
			...(staging.excluded.length > 0 ? { stagingExcluded: staging.excluded } : {}),
			...(staging.stagingFailed.length > 0 ? { stagingFailed: staging.stagingFailed } : {}),
		});
		const client = new MinSyncClient({
			binaryPath,
			workspacePath: this.workspacePath,
			embedder: effectiveEmbedder,
			sparse: effectiveSparse,
			bm25: effectiveBm25,
			maxChunkSize: this.maxChunkSize,
			...(mediaIndexingEnabled(effectiveEmbedder) ? { maxFileBytes: DEFAULT_MAX_MEDIA_BYTES } : {}),
		});
		return withStaging(await client.sync(force, signal, onProgress));
	}

	isBinaryMissing(): boolean {
		return isMinSyncBinaryMissing({ root: this.root, binaryPath: this.binaryPath });
	}

	needsManualInstall(): boolean {
		return (!this.autoInstall || this.binaryPath !== undefined) && this.isBinaryMissing();
	}

	isExplicitBinaryMissing(): boolean {
		return this.binaryPath !== undefined && !existsSync(this.binaryPath);
	}

	isReady(): boolean {
		return existsSync(join(this.workspacePath, ".minsync", "cursor.json"));
	}

	async retrieve(query: string, options: RetrievalOptions): Promise<RetrievalResult[]> {
		return runWorkspaceQuery(this.workspacePath, () => this.retrieveUnlocked(query, options), {
			signal: options.signal,
			mode: this.mode,
		});
	}

	private async retrieveUnlocked(query: string, options: RetrievalOptions): Promise<RetrievalResult[]> {
		const topK = options.topK ?? this.defaultTopK;
		const scopedK = options.scope ? Math.min(Math.max(topK * 5, topK + 20), this.scopedTopK) : topK;
		const baseQueryK =
			this.recordCut === undefined ? scopedK : this.recordCut.fusedLimit(scopedK, OVERFETCH_ABSOLUTE_CAP);
		const binaryPath = await this.resolveBinary({ install: false });
		const byPath = await buildMinSyncPathMapAsync(this.root, this.workspacePath, binaryPath);
		let hasVisualMirrors = false;
		for (const entry of byPath.values()) {
			if (entry.mirrorKind === "visual" || entry.mirrorKind === "image") {
				hasVisualMirrors = true;
				break;
			}
		}
		const queryK = hasVisualMirrors ? Math.min(baseQueryK + 8, OVERFETCH_ABSOLUTE_CAP) : baseQueryK;
		const builtTier = readBuiltWorkspaceTier(this.workspacePath);
		const effectiveMode: MinSyncQueryMode =
			builtTier === "bm25-only"
				? "bm25"
				: builtTier === "sparse+bm25" && (this.mode === "hybrid" || this.mode === "vector")
					? "sparse"
					: this.mode;
		const client = new MinSyncClient({
			binaryPath,
			workspacePath: this.workspacePath,
			embedder: builtTier !== undefined ? { id: SPARSE_ONLY_EMBEDDER_ID } : this.embedder,
			sparse: builtTier === "bm25-only" ? { id: NONE_SPARSE_ID } : this.sparse,
			bm25:
				builtTier === "bm25-only" ? { enabled: true, language: this.bm25?.language ?? "multilingual" } : this.bm25,
			maxChunkSize: this.maxChunkSize,
		});
		let hits: readonly MinSyncQueryHit[];
		try {
			if (effectiveMode === "hybrid" && isSparseDisabled(this.sparse) && isBm25Enabled(this.bm25)) {
				hits = await client.queryWithRetrievers(
					query,
					queryK,
					{ vector: true, sparse: false, bm25: true },
					options.signal,
				);
			} else {
				hits = await client.query(query, queryK, effectiveMode, options.signal);
			}
		} catch (error) {
			if (options.signal?.aborted) throw error;
			if (effectiveMode === "hybrid") {
				const primaryFallback: MinSyncQueryMode = isSparseDisabled(this.sparse) ? "bm25" : "sparse";
				try {
					hits = await client.query(query, queryK, primaryFallback, options.signal);
					options.onFallback?.({
						method: this.describe().name,
						fallback: primaryFallback,
						reason: describeRetrievalError(error),
					});
				} catch (secondaryError) {
					if (primaryFallback === "bm25" || !isBm25Enabled(this.bm25) || options.signal?.aborted) {
						throw secondaryError;
					}
					hits = await client.query(query, queryK, "bm25", options.signal);
					options.onFallback?.({
						method: this.describe().name,
						fallback: "bm25",
						reason: describeRetrievalError(secondaryError),
					});
				}
			} else if ((effectiveMode === "vector" || effectiveMode === "sparse") && isBm25Enabled(this.bm25)) {
				hits = await client.query(query, queryK, "bm25", options.signal);
				options.onFallback?.({
					method: this.describe().name,
					fallback: "bm25",
					reason: describeRetrievalError(error),
				});
			} else {
				throw error;
			}
		}
		const results: RetrievalResult[] = [];
		const missingSources: RetrievalMissingSource[] = [];
		const mirrorTexts = new Map<string, MirrorDocument | undefined>();
		const resolvedSources = new Map<string, string>();
		for (const hit of hits) {
			const entry = byPath.get(hit.path);
			if (!entry || !matchesVirtualPathScope(entry.virtualPath, options.scope)) continue;
			let resolvedSource = resolvedSources.get(entry.sourcePath);
			if (resolvedSource === undefined) {
				try {
					resolvedSource = await realpath(normalize(entry.sourcePath));
					resolvedSources.set(entry.sourcePath, resolvedSource);
				} catch (error) {
					const code = fileSystemErrorCode(error);
					if (code !== "ENOENT" && code !== "ENOTDIR") throw error;
					missingSources.push({ virtualPath: entry.virtualPath, sourcePath: entry.sourcePath, code });
					continue;
				}
			}
			const chunkDiscriminator = hit.docId ?? basename(hit.path);
			const chunkId = `minsync:${entry.virtualPath}:${chunkDiscriminator}`;
			const isImageHit = entry.mirrorKind === "image";
			const mediaKind = entry.mirrorKind === "media" ? mediaKindOfPath(entry.sourcePath) : undefined;
			const mediaSpan = mediaKind === undefined ? undefined : parseMediaWindowHeading(hit.headingPath);
			const location =
				isImageHit || mediaKind !== undefined
					? undefined
					: await locateChunkInMirrorAsync(
							mirrorTexts,
							entry,
							withoutHeading(hit.text, hit.headingPath ?? hit.path),
						);
			const content =
				mediaKind !== undefined
					? describeMediaHit(mediaKind, basename(entry.sourcePath), mediaSpan)
					: isImageHit
						? `Image file: ${basename(entry.sourcePath)} (direct multimodal visual embedding match — use \`read\` on this path to inspect the image directly)`
						: hit.text;
			results.push({
				id: chunkId,
				content,
				source: resolvedSource,
				score: hit.score,
				metadata: {
					method: this.mode === "vector" ? "minsync" : `minsync-${this.mode}`,
					virtualPath: entry.virtualPath,
					minsyncChunkId: chunkId,
					minsyncPath: hit.path,
					...(entry.mirrorKind === "visual" || entry.mirrorKind === "image"
						? { mirrorKind: entry.mirrorKind }
						: {}),
					...(mediaKind !== undefined
						? {
								mirrorKind: "media",
								mediaKind,
								...(mediaSpan !== undefined ? { startSec: mediaSpan.startSec, endSec: mediaSpan.endSec } : {}),
							}
						: {}),
					sourceMtimeMs: entry.sourceMtimeMs,
					...(location !== undefined
						? {
								lineNumber: location.lineStart,
								lineEnd: location.lineEnd,
								...(location.pageStart !== undefined && location.pageEnd !== undefined
									? { pageStart: location.pageStart, pageEnd: location.pageEnd }
									: {}),
								...(location.section !== undefined ? { section: location.section } : {}),
							}
						: {}),
				},
			});
			if (!hasVisualMirrors && this.recordCut === undefined && results.length >= topK) break;
		}
		if (missingSources.length > 0)
			options.onSourceMissing?.({ method: this.describe().name, missing: missingSources });
		const merged = hasVisualMirrors ? coalesceCrossMirrorPageHits(results) : results;
		if (this.recordCut === undefined) return merged.slice(0, topK);
		return this.recordCut.cut(merged, topK, (result) => result.source);
	}

	resolveBinary(options: { readonly install?: boolean } = {}): Promise<string> {
		return resolveMinSyncBinary({
			root: this.root,
			binaryPath: this.binaryPath,
			autoInstall: this.autoInstall,
			installer: this.installer,
			...(options.install === undefined ? {} : { install: options.install }),
		});
	}
}

export class MinSyncHybridMethod extends MinSyncVectorMethod {
	private readonly sparseOnly: boolean;
	private readonly bm25Only: boolean;
	private readonly sparseOff: boolean;
	private readonly bm25On: boolean;
	private readonly baseOptions: MinSyncHybridMethodOptions;
	private readonly channelProviders: MinSyncHybridChannelProviders | undefined;
	private ownedChannels:
		| {
				readonly primary: MinSyncVectorMethod;
				readonly sparse: MinSyncVectorMethod | undefined;
				readonly bm25: MinSyncVectorMethod | undefined;
		  }
		| undefined;

	constructor(options: MinSyncHybridMethodOptions, channels?: MinSyncHybridChannelProviders) {
		super({ ...options, mode: "hybrid" });
		this.baseOptions = options;
		this.channelProviders = channels;
		const resolved = resolveMinSyncRetrieverPlan({
			...(options.embedder === undefined ? {} : { embedder: options.embedder }),
			...(options.sparse === undefined ? {} : { sparse: options.sparse }),
			...(options.bm25 === undefined ? {} : { bm25: options.bm25 }),
		});
		this.bm25Only = isBm25OnlyConfig(resolved.embedder, resolved.sparse);
		this.sparseOnly = isSparseOnlyEmbedder(resolved.embedder) && !this.bm25Only;
		this.sparseOff = isSparseDisabled(resolved.sparse);
		this.bm25On = isBm25Enabled(options.bm25);
	}

	private resolveChannels(): {
		readonly primary: MinSyncVectorMethod;
		readonly sparse: MinSyncVectorMethod | undefined;
		readonly bm25: MinSyncVectorMethod | undefined;
	} {
		if (this.channelProviders !== undefined) {
			return {
				primary: this.channelProviders.primary(),
				sparse: this.channelProviders.sparse?.(),
				bm25: this.channelProviders.bm25?.(),
			};
		}
		if (this.ownedChannels === undefined) {
			this.ownedChannels = {
				primary: new MinSyncVectorMethod(this.baseOptions),
				sparse:
					this.sparseOnly || this.bm25Only || this.sparseOff
						? undefined
						: new MinSyncVectorMethod({ ...this.baseOptions, mode: "sparse" }),
				bm25:
					this.bm25Only || !this.bm25On
						? undefined
						: new MinSyncVectorMethod({ ...this.baseOptions, mode: "bm25" }),
			};
		}
		return this.ownedChannels;
	}

	async peekBm25(query: string, topK = 5, signal?: AbortSignal): Promise<RetrievalResult[]> {
		const bm25Method = this.bm25Only ? this : this.resolveChannels().bm25;
		if (bm25Method === undefined || !bm25Method.isReady()) return [];
		return bm25Method.retrieve(query, { topK, ...(signal !== undefined ? { signal } : {}) });
	}

	override async retrieve(query: string, options: RetrievalOptions): Promise<RetrievalResult[]> {
		if (options.forRerank !== true) {
			return super.retrieve(query, options);
		}
		if (
			readBuiltWorkspaceTier(this.baseOptions.workspacePath ?? minSyncWorkspaceRoot(this.baseOptions.root)) ===
			"bm25-only"
		) {
			const { forRerank: _forRerank, ...channelOptions } = options;
			return super.retrieve(query, channelOptions);
		}
		const { primary, sparse, bm25 } = this.resolveChannels();
		const activeBm25 = bm25?.isReady() ? bm25 : undefined;
		const entries: MinSyncChannelEntry[] = [
			{
				id: "minsync",
				channel: this.bm25Only ? "bm25" : this.sparseOnly ? "sparse" : "vector",
				label: "MinSync semantic search",
				method: primary,
			},
		];
		if (sparse !== undefined) {
			entries.push({
				id: "minsync-sparse",
				channel: "sparse",
				label: "MinSync SPLADE search",
				method: sparse,
			});
		}
		if (activeBm25 !== undefined) {
			entries.push({
				id: "minsync-bm25",
				channel: "bm25",
				label: "MinSync BM25 search",
				method: activeBm25,
			});
		}
		const { forRerank: _forRerank, onFallback, ...channelOptions } = options;
		if (entries.length <= 1) {
			return super.retrieve(query, channelOptions);
		}
		const union = await retrieveMinSyncChannelUnion(entries, query, {
			retrievalOptions: channelOptions,
			...(channelOptions.topK === undefined ? {} : { limit: channelOptions.topK }),
			rethrowWhenAllFail: true,
			onChannelFailure: ({ entry, error }) => {
				const survivors = entries
					.filter((candidate) => candidate.id !== entry.id)
					.map((candidate) => candidate.channel)
					.join("+");
				onFallback?.({
					method: entry.id,
					fallback: survivors,
					reason: describeRetrievalError(error),
				});
			},
		});
		const total = Math.max(union.length, 1);
		return union.map((result, index) => ({
			...result,
			score: 1 - index / total,
		}));
	}

	override describe(): RetrievalMethodDescriptor {
		if (this.bm25Only) {
			return {
				name: "hybrid",
				type: "bm25",
				description: "MinSync-backed multilingual Okapi BM25 retrieval over shared CDC chunks (BM25-only index)",
				status: "active",
				capabilities: ["lexical", "incremental", "parsed-mirrors", "virtual-paths"],
			};
		}
		return this.sparseOnly
			? {
					name: "hybrid",
					type: "sparse",
					description: "MinSync-backed SPLADE sparse retrieval over shared CDC chunks (sparse-only index)",
					status: "active",
					capabilities: ["lexical", "incremental", "parsed-mirrors", "virtual-paths"],
				}
			: {
					name: "hybrid",
					type: "hybrid",
					description: "MinSync-backed hybrid SPLADE sparse + dense vector retrieval over shared CDC chunks",
					status: "active",
					capabilities: ["semantic", "lexical", "incremental", "parsed-mirrors", "virtual-paths"],
				};
	}
}

const MAX_COALESCED_CONTENT_CHARS = 8_000;

export function coalesceCrossMirrorPageHits(results: readonly RetrievalResult[]): RetrievalResult[] {
	const out: RetrievalResult[] = [];
	const bySinglePage = new Map<string, number>();
	const byStandaloneImage = new Map<string, number>();

	for (const result of results) {
		const mirrorKind = result.metadata?.mirrorKind;
		const pageStart = typeof result.metadata?.pageStart === "number" ? result.metadata.pageStart : undefined;
		const pageEnd = typeof result.metadata?.pageEnd === "number" ? result.metadata.pageEnd : undefined;
		const isVisual = mirrorKind === "visual";
		const isImage = mirrorKind === "image";

		const isStandaloneImage = /\.(?:png|jpe?g|webp)$/iu.test(result.source);
		if (isImage || (isStandaloneImage && (isVisual || mirrorKind === undefined))) {
			const existingImgIdx = byStandaloneImage.get(result.source);
			if (existingImgIdx !== undefined) {
				const existing = out[existingImgIdx]!;
				const existingKind = existing.metadata?.mirrorKind;
				const existingIsRichest = existingKind === "visual";
				const nextKind =
					existingIsRichest || isVisual ? "visual" : isImage || existingKind === "image" ? "image" : existingKind;
				const nextContent =
					!existingIsRichest && isVisual && result.content.trim().length > 0
						? result.content
						: !existingIsRichest && existingKind === undefined && isImage
							? result.content
							: existing.content;
				out[existingImgIdx] = {
					...existing,
					content: nextContent,
					metadata: {
						...existing.metadata,
						...(nextKind !== undefined ? { mirrorKind: nextKind } : {}),
						...(isVisual || existingIsRichest ? { hasVisualComplement: true } : {}),
					},
				};
				continue;
			}
			byStandaloneImage.set(result.source, out.length);
			out.push(result);
			continue;
		}

		if (pageStart === undefined || pageEnd === undefined || pageStart !== pageEnd) {
			out.push(result);
			continue;
		}
		const key = `${result.source}\0${pageStart}`;
		const existingIndex = bySinglePage.get(key);
		if (existingIndex === undefined) {
			bySinglePage.set(key, out.length);
			out.push(result);
			continue;
		}
		const existing = out[existingIndex]!;
		const existingIsVisual = existing.metadata?.mirrorKind === "visual";
		if (!isVisual && !existingIsVisual) {
			out.push(result);
			continue;
		}
		const label = isVisual ? `[Visual extraction — p.${pageStart}]` : `[Base text — p.${pageStart}]`;
		const addition = result.content.trim();
		const combinedContent =
			existing.content.length < MAX_COALESCED_CONTENT_CHARS &&
			addition.length > 0 &&
			!existing.content.includes(addition)
				? `${existing.content}\n\n${label}\n${addition}`.slice(0, MAX_COALESCED_CONTENT_CHARS)
				: existing.content;
		out[existingIndex] = {
			...existing,
			content: combinedContent,
			metadata: {
				...existing.metadata,
				...(isVisual || existingIsVisual ? { hasVisualComplement: true } : {}),
			},
		};
	}

	return out;
}

function withoutHeading(text: string, heading: string): string {
	return text.startsWith(`${heading}\n`) ? text.slice(heading.length + 1) : text;
}

const MAX_MIRROR_BYTES = 16 * 1024 * 1024;

interface MirrorDocument {
	readonly index: ChunkLocationIndex;
	readonly pages: ParsedPages | undefined;
}

async function locateChunkInMirrorAsync(
	cache: Map<string, MirrorDocument | undefined>,
	entry: { readonly minSyncPath: string; readonly parsedOutputPath: string },
	chunk: string,
): Promise<ChunkLocation | undefined> {
	let path = entry.minSyncPath;
	let fileStat = await stat(path).catch(() => undefined);
	if (fileStat === undefined) {
		path = entry.parsedOutputPath;
		fileStat = await stat(path).catch(() => undefined);
	}
	let document: MirrorDocument | undefined;
	if (cache.has(path)) {
		document = cache.get(path);
	} else {
		try {
			if (fileStat !== undefined && fileStat.size <= MAX_MIRROR_BYTES) {
				const text = await readFile(path, "utf8");
				const pages = await readPagesSidecarAsync(entry.parsedOutputPath, text);
				document = { index: buildChunkLocationIndex(text), pages };
			}
		} catch {
			document = undefined;
		}
		cache.set(path, document);
	}
	return document === undefined ? undefined : locateChunkInIndex(document.index, chunk, document.pages);
}
