import { existsSync, readFileSync, realpathSync, statSync } from "node:fs";
import { basename, join, normalize } from "node:path";
import type { CloudRoot } from "../filesystem/cloud-placeholder.ts";
import { type ChangedSourceReader, createChangedSourceReader } from "../mirror/changed-source.ts";
import { readPagesSidecar } from "../mirror/pages-sidecar.ts";
import { DEFAULT_MAX_MEDIA_BYTES, mediaKindOfPath } from "../parser/media-metadata.ts";
import type { ParsedPages } from "../parser/pages.ts";
import { abortReason } from "../process/abort-reason.ts";
import { type ChunkLocation, locateChunk, locateLines } from "../retrieval/chunk-location.ts";
import { OVERFETCH_ABSOLUTE_CAP, type RecordCut } from "../retrieval/record-cut.ts";
import { matchesVirtualPathScope } from "../retrieval/scope.ts";
import { describeRetrievalError } from "../retrieval/skip.ts";
import type {
	RetrievalChangedSource,
	RetrievalMethod,
	RetrievalMethodDescriptor,
	RetrievalMissingSource,
	RetrievalOptions,
	RetrievalResult,
	RetrievalSourceKeptReason,
} from "../retrieval/types.ts";
import { isMinSyncBinaryMissing, resolveMinSyncBinary } from "./binary.ts";
import { type MinSyncChannelEntry, retrieveMinSyncChannelUnion } from "./channel-union.ts";
import type { MinSyncQueryMode } from "./client.ts";
import { MinSyncClient } from "./client.ts";
import {
	isBm25Enabled,
	isBm25OnlyConfig,
	isMultimodalEmbedder,
	isSparseDisabled,
	isSparseOnlyEmbedder,
} from "./embedder-config.ts";
import { resolveMinSyncRetrieverPlan } from "./hardware.ts";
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
import { buildMinSyncPathMap, type MinSyncWorkspaceEntry, syncMinSyncWorkspace } from "./workspace.ts";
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
	readonly cloudRoots?: () => Promise<readonly CloudRoot[]>;
	/** Reads sources that changed since the last refresh. Shared with `grep`/`read` when the agent passes one. */
	readonly changedSources?: ChangedSourceReader;
}

export type MinSyncHybridMethodOptions = Omit<MinSyncVectorMethodOptions, "mode">;

export interface MinSyncHybridChannelProviders {
	readonly primary: () => MinSyncVectorMethod;
	readonly sparse?: () => MinSyncVectorMethod | undefined;
	readonly bm25?: () => MinSyncVectorMethod | undefined;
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
	private readonly maxChunkSize: number | undefined;
	private readonly mode: MinSyncQueryMode;
	private readonly defaultTopK: number;
	private readonly scopedTopK: number;
	private readonly recordCut: RecordCut | undefined;
	private readonly changedSources: ChangedSourceReader;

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
		this.maxChunkSize = options.maxChunkSize;
		this.defaultTopK = options.defaultTopK ?? 50;
		this.scopedTopK = options.scopedTopK ?? 100;
		this.recordCut = options.recordCut;
		this.changedSources =
			options.changedSources ??
			createChangedSourceReader(options.cloudRoots === undefined ? {} : { cloudRoots: options.cloudRoots });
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

	beginFirstBuild(): FirstBuildSession | undefined {
		return beginFirstBuild(this.workspacePath);
	}

	async sync(
		force = false,
		signal?: AbortSignal,
		onProgress?: (progress: MinSyncSyncProgress) => void,
		session?: FirstBuildSession,
	): Promise<MinSyncSyncResult> {
		return runWorkspaceSync(this.workspacePath, () => this.syncUnlocked(force, signal, onProgress), {
			...(session === undefined ? {} : { session }),
		});
	}

	private async syncUnlocked(
		force: boolean,
		signal: AbortSignal | undefined,
		onProgress?: (progress: MinSyncSyncProgress) => void,
	): Promise<MinSyncSyncResult> {
		if (signal?.aborted) throw abortReason(signal);
		const binaryPath = await this.resolveBinary();
		const staging = syncMinSyncWorkspace(this.root, {
			workspacePath: this.workspacePath,
			minSyncBinaryPath: binaryPath,
			stageRawImages: isMultimodalEmbedder(this.embedder),
			stageRawMedia: mediaIndexingEnabled(this.embedder),
		});
		const withStaging = (result: MinSyncSyncResult): MinSyncSyncResult => ({
			...result,
			...(staging.excluded.length > 0 ? { stagingExcluded: staging.excluded } : {}),
			...(staging.stagingFailed.length > 0 ? { stagingFailed: staging.stagingFailed } : {}),
		});
		const client = new MinSyncClient({
			binaryPath,
			workspacePath: this.workspacePath,
			embedder: this.embedder,
			sparse: this.sparse,
			bm25: this.bm25,
			maxChunkSize: this.maxChunkSize,
			...(mediaIndexingEnabled(this.embedder) ? { maxFileBytes: DEFAULT_MAX_MEDIA_BYTES } : {}),
		});
		return withStaging(await client.sync(force, signal, onProgress));
	}

	isBinaryMissing(): boolean {
		return isMinSyncBinaryMissing({ root: this.root, binaryPath: this.binaryPath });
	}

	isExplicitBinaryMissing(): boolean {
		return this.binaryPath !== undefined && !existsSync(this.binaryPath);
	}

	isReady(): boolean {
		return existsSync(join(this.workspacePath, ".minsync", "cursor.json"));
	}

	async retrieve(query: string, options: RetrievalOptions): Promise<RetrievalResult[]> {
		const { results, changedHits } = await runWorkspaceQuery(this.workspacePath, () =>
			this.retrieveUnlocked(query, options),
		);
		return changedHits.size === 0 ? results : this.settleChangedHits(results, changedHits, options);
	}

	private async retrieveUnlocked(
		query: string,
		options: RetrievalOptions,
	): Promise<{ results: RetrievalResult[]; changedHits: Map<RetrievalResult, ChangedHit> }> {
		const topK = options.topK ?? this.defaultTopK;
		const scopedK = options.scope ? Math.min(Math.max(topK * 5, topK + 20), this.scopedTopK) : topK;
		const baseQueryK =
			this.recordCut === undefined ? scopedK : this.recordCut.fusedLimit(scopedK, OVERFETCH_ABSOLUTE_CAP);
		const binaryPath = await this.resolveBinary({ install: false });
		const byPath = buildMinSyncPathMap(this.root, this.workspacePath, binaryPath);
		let hasVisualMirrors = false;
		for (const entry of byPath.values()) {
			if (entry.mirrorKind === "visual" || entry.mirrorKind === "image") {
				hasVisualMirrors = true;
				break;
			}
		}
		const queryK = hasVisualMirrors ? Math.min(baseQueryK + 8, OVERFETCH_ABSOLUTE_CAP) : baseQueryK;
		const client = new MinSyncClient({
			binaryPath,
			workspacePath: this.workspacePath,
			embedder: this.embedder,
			sparse: this.sparse,
			bm25: this.bm25,
			maxChunkSize: this.maxChunkSize,
		});
		let hits: readonly MinSyncQueryHit[];
		try {
			if (this.mode === "hybrid" && isSparseDisabled(this.sparse) && isBm25Enabled(this.bm25)) {
				hits = await client.queryWithRetrievers(
					query,
					queryK,
					{ vector: true, sparse: false, bm25: true },
					options.signal,
				);
			} else {
				hits = await client.query(query, queryK, this.mode, options.signal);
			}
		} catch (error) {
			if (this.mode !== "hybrid" || options.signal?.aborted) throw error;
			const fallbackMode: MinSyncQueryMode = isSparseDisabled(this.sparse) ? "bm25" : "sparse";
			hits = await client.query(query, queryK, fallbackMode, options.signal);
			options.onFallback?.({
				method: this.describe().name,
				fallback: fallbackMode,
				reason: describeRetrievalError(error),
			});
		}
		const results: RetrievalResult[] = [];
		const missingSources: RetrievalMissingSource[] = [];
		const changedHits = new Map<RetrievalResult, ChangedHit>();
		const sourceChanges = new Map<string, boolean>();
		const mirrorTexts = new Map<string, MirrorDocument | undefined>();
		for (const hit of hits) {
			const entry = byPath.get(hit.path);
			if (!entry || !matchesVirtualPathScope(entry.virtualPath, options.scope)) continue;
			let resolvedSource: string;
			try {
				resolvedSource = realpathSync(normalize(entry.sourcePath));
			} catch (error) {
				const code = fileSystemErrorCode(error);
				if (code !== "ENOENT" && code !== "ENOTDIR") throw error;
				missingSources.push({ virtualPath: entry.virtualPath, sourcePath: entry.sourcePath, code });
				continue;
			}
			const chunkDiscriminator = hit.docId ?? basename(hit.path);
			const chunkId = `minsync:${entry.virtualPath}:${chunkDiscriminator}`;
			const isImageHit = entry.mirrorKind === "image";
			const mediaKind = entry.mirrorKind === "media" ? mediaKindOfPath(entry.sourcePath) : undefined;
			const mediaSpan = mediaKind === undefined ? undefined : parseMediaWindowHeading(hit.headingPath);
			const heading = hit.headingPath ?? hit.path;
			const document = isImageHit || mediaKind !== undefined ? undefined : loadMirrorDocument(mirrorTexts, entry);
			const location =
				document === undefined
					? undefined
					: locateChunk(document.text, withoutHeading(hit.text, heading), document.pages);
			const changed = this.sourceChangedSinceIndex(sourceChanges, entry, resolvedSource);
			const content =
				mediaKind !== undefined
					? describeMediaHit(mediaKind, basename(entry.sourcePath), mediaSpan)
					: isImageHit
						? `Image file: ${basename(entry.sourcePath)} (direct multimodal visual embedding match — use \`read\` on this path to inspect the image directly)`
						: hit.text;
			const result: RetrievalResult = {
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
					...(changed ? { sourceChange: "kept" } : {}),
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
			};
			results.push(result);
			if (changed) {
				changedHits.set(result, {
					entry,
					heading,
					indexedText: document?.text,
					textual: entry.mirrorKind === "text" && !isImageHit && mediaKind === undefined,
				});
			}
			if (!hasVisualMirrors && this.recordCut === undefined && results.length >= topK) break;
		}
		if (missingSources.length > 0)
			options.onSourceMissing?.({ method: this.describe().name, missing: missingSources });
		const merged = hasVisualMirrors ? coalesceCrossMirrorPageHits(results) : results;
		return {
			results:
				this.recordCut === undefined
					? merged.slice(0, topK)
					: this.recordCut.cut(merged, topK, (result) => result.source),
			changedHits,
		};
	}

	private async settleChangedHits(
		results: readonly RetrievalResult[],
		changedHits: ReadonlyMap<RetrievalResult, ChangedHit>,
		options: RetrievalOptions,
	): Promise<RetrievalResult[]> {
		const settled = await Promise.all(
			results.map(async (result) => {
				if (result.metadata.sourceChange !== "kept") return { result, change: undefined };
				const hit = changedHits.get(result);
				const change: SettledChange =
					hit === undefined
						? { outcome: "kept", reason: "unlocated" }
						: await this.settleChangedHit(result, hit, options.signal);
				return { result, change };
			}),
		);
		const changed = new Map<string, RetrievalChangedSource>();
		const kept: RetrievalResult[] = [];
		for (const { result, change } of settled) {
			if (change === undefined) {
				kept.push(result);
				continue;
			}
			const reason = change.outcome === "kept" ? change.reason : undefined;
			const error = change.outcome === "kept" ? change.error : undefined;
			changed.set(`${result.source}\0${change.outcome}\0${reason ?? ""}`, {
				virtualPath: String(result.metadata.virtualPath ?? ""),
				sourcePath: result.source,
				outcome: change.outcome,
				...(reason === undefined ? {} : { reason }),
				...(error === undefined ? {} : { error }),
			});
			if (change.outcome === "removed") continue;
			if (change.outcome === "kept") {
				kept.push(result);
				continue;
			}
			const {
				lineNumber: _lineNumber,
				lineEnd: _lineEnd,
				pageStart: _pageStart,
				pageEnd: _pageEnd,
				section: _section,
				...metadata
			} = result.metadata;
			kept.push({
				...result,
				content: change.content ?? result.content,
				metadata: {
					...metadata,
					sourceMtimeMs: change.mtimeMs,
					sourceChange: change.outcome,
					lineNumber: change.location.lineStart,
					lineEnd: change.location.lineEnd,
					...(change.location.pageStart !== undefined && change.location.pageEnd !== undefined
						? { pageStart: change.location.pageStart, pageEnd: change.location.pageEnd }
						: {}),
					...(change.location.section !== undefined ? { section: change.location.section } : {}),
				},
			});
		}
		if (changed.size > 0) options.onSourceChanged?.({ method: this.describe().name, changed: [...changed.values()] });
		return kept;
	}

	private async settleChangedHit(
		result: RetrievalResult,
		hit: ChangedHit,
		signal: AbortSignal | undefined,
	): Promise<SettledChange> {
		const indexed = hit.entry.indexed;
		if (indexed === undefined) return { outcome: "kept", reason: "unlocated" };
		if (!hit.textual) {
			return { outcome: "kept", reason: hit.entry.mirrorKind === "visual" ? "visual-mirror" : "not-rereadable" };
		}
		const reread = await this.changedSources.passage(
			indexed,
			{
				content: withoutHeading(result.content, hit.heading),
				...(hit.indexedText === undefined ? {} : { indexedText: hit.indexedText }),
			},
			signal,
		);
		if (reread.outcome === "removed" || reread.outcome === "kept") return reread;
		const location = locateLines(reread.source.lines, reread.startLine, reread.endLine, reread.source.pages);
		if (reread.outcome === "unchanged") return { outcome: "unchanged", location, mtimeMs: reread.source.mtimeMs };
		if (reread.content.length > MAX_REREAD_CONTENT_CHARS && reread.content.length > result.content.length)
			return { outcome: "kept", reason: "unlocated" };
		return {
			outcome: "reread",
			content: withHeading(result.content, hit.heading, reread.content),
			location,
			mtimeMs: reread.source.mtimeMs,
		};
	}

	private sourceChangedSinceIndex(
		cache: Map<string, boolean>,
		entry: MinSyncWorkspaceEntry,
		resolvedSource: string,
	): boolean {
		if (entry.indexed === undefined) return false;
		const known = cache.get(resolvedSource);
		if (known !== undefined) return known;
		const changed = this.changedSources.changed(entry.indexed);
		cache.set(resolvedSource, changed);
		return changed;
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

	override async retrieve(query: string, options: RetrievalOptions): Promise<RetrievalResult[]> {
		if (options.forRerank !== true) {
			return super.retrieve(query, options);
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

function withHeading(indexedText: string, heading: string, body: string): string {
	return indexedText.startsWith(`${heading}\n`) ? `${heading}\n${body}` : body;
}

interface ChangedHit {
	readonly entry: MinSyncWorkspaceEntry;
	readonly heading: string;
	readonly indexedText: string | undefined;
	readonly textual: boolean;
}

type SettledChange =
	| {
			readonly outcome: "reread" | "unchanged";
			readonly content?: string;
			readonly location: ChunkLocation;
			readonly mtimeMs: number;
	  }
	| { readonly outcome: "removed" }
	| { readonly outcome: "kept"; readonly reason: RetrievalSourceKeptReason; readonly error?: string };

const MAX_REREAD_CONTENT_CHARS = 8_000;

const MAX_MIRROR_BYTES = 16 * 1024 * 1024;

interface MirrorDocument {
	readonly text: string;
	readonly pages: ParsedPages | undefined;
}

function loadMirrorDocument(
	cache: Map<string, MirrorDocument | undefined>,
	entry: { readonly minSyncPath: string; readonly parsedOutputPath: string },
): MirrorDocument | undefined {
	const path = existsSync(entry.minSyncPath) ? entry.minSyncPath : entry.parsedOutputPath;
	let document: MirrorDocument | undefined;
	if (cache.has(path)) {
		document = cache.get(path);
	} else {
		try {
			if (statSync(path).size <= MAX_MIRROR_BYTES) {
				const text = readFileSync(path, "utf8");
				document = { text, pages: readPagesSidecar(entry.parsedOutputPath, text) };
			}
		} catch {
			document = undefined;
		}
		cache.set(path, document);
	}
	return document;
}
