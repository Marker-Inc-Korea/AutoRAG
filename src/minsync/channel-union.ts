import type { RetrievalOptions, RetrievalResult } from "../retrieval/types.ts";
import { MinSyncRequiredError } from "./errors.ts";

/** Ranked results of one MinSync query mode (`vector` or `sparse`), best first. */
export interface MinSyncChannelResults {
	readonly channel: string;
	readonly results: readonly RetrievalResult[];
}

export interface UnionChannelOptions {
	/** Keep at most this many chunks after interleaving. Unset keeps the whole union. */
	readonly limit?: number;
}

/** One active MinSync channel participating in a multi-channel candidate pool. */
export interface MinSyncChannelEntry {
	readonly id: string;
	readonly channel: "vector" | "sparse" | "bm25";
	readonly label: string;
	readonly method: {
		retrieve(query: string, options: RetrievalOptions): Promise<RetrievalResult[]>;
	};
}

export interface MinSyncChannelFailureEvent {
	readonly entry: MinSyncChannelEntry;
	readonly error: unknown;
}

export interface RetrieveMinSyncChannelUnionOptions {
	readonly retrievalOptions: RetrievalOptions;
	/** Cap the interleaved union after combining channels. Unset keeps the whole union. */
	readonly limit?: number;
	/** Optional progress hook wrapping each channel's promise (used by AutoRAGAgent progress tracking). */
	readonly track?: (entry: MinSyncChannelEntry, run: Promise<RetrievalResult[]>) => Promise<RetrievalResult[]>;
	/** Called when a channel fails while another channel is active. */
	readonly onChannelFailure?: (event: MinSyncChannelFailureEvent) => void;
}

/**
 * Query every active MinSync channel (`vector`, `sparse`, `bm25`) independently and interleave their
 * results via {@link unionChannelResults}. Shared by `AutoRAGAgent`, `MinSyncHybridMethod` (for-rerank
 * pool mode), `AutoRAGLite`, and MCP so every surface feeds the reranker the exact same candidate pool.
 *
 * Failure isolation matches the single MinSync contract:
 *  - {@link MinSyncRequiredError} always rethrows immediately (MinSync is required).
 *  - When multiple channels are active and a subset fail, each failure is reported through
 *    `onChannelFailure` and the surviving channels still answer.
 *  - When every active channel fails, the primary channel's error is rethrown (unless `rethrowWhenAllFail`
 *    is false, which keeps the agent prefetch behavior of reporting per-channel diagnostics and returning `[]`).
 */
export async function retrieveMinSyncChannelUnion(
	channels: readonly MinSyncChannelEntry[],
	query: string,
	options: RetrieveMinSyncChannelUnionOptions & { readonly rethrowWhenAllFail?: boolean },
): Promise<RetrievalResult[]> {
	if (channels.length === 0) return [];
	const multiChannel = channels.length > 1;
	const failures: MinSyncChannelFailureEvent[] = [];
	const runEntry = (entry: MinSyncChannelEntry): Promise<MinSyncChannelResults> => {
		const raw = entry.method.retrieve(query, options.retrievalOptions);
		const tracked = options.track === undefined ? raw : options.track(entry, raw);
		return tracked
			.then((results): MinSyncChannelResults => ({ channel: entry.channel, results }))
			.catch((error: unknown): MinSyncChannelResults => {
				if (error instanceof MinSyncRequiredError) throw error;
				failures.push({ entry, error });
				return { channel: entry.channel, results: [] };
			});
	};
	const outcomes = await Promise.all(channels.map(runEntry));
	if (failures.length === channels.length) {
		if (options.rethrowWhenAllFail === true) {
			throw failures[0]!.error;
		}
		if (multiChannel) {
			for (const failure of failures) options.onChannelFailure?.(failure);
		}
		return [];
	}
	if (multiChannel) {
		for (const failure of failures) options.onChannelFailure?.(failure);
	}
	if (!multiChannel) return [...(outcomes[0]?.results ?? [])];
	return unionChannelResults(outcomes, options.limit === undefined ? {} : { limit: options.limit });
}

/**
 * Union of independently ranked MinSync channels, built for a reranker that decides the final order.
 *
 * Channels are interleaved by rank (rank 1 of each channel, then rank 2, ...) so a limit never cuts one
 * channel's head to keep the other's tail, and a chunk found by several channels appears once, at its
 * best interleaved position. Scores are left as the first channel reported them: dense and SPLADE scores
 * are not comparable and nothing here ranks across them. Each chunk records which channels found it and
 * at what 1-based rank (`minsyncChannels`, `minsyncChannelRanks`).
 *
 * Identity is `source` + `id`, the same key the cross-method merger uses, so two chunks of one document
 * stay distinct while the same chunk reached by two channels collapses.
 */
export function unionChannelResults(
	channels: readonly MinSyncChannelResults[],
	options: UnionChannelOptions = {},
): RetrievalResult[] {
	const byChunk = new Map<string, { result: RetrievalResult; ranks: Record<string, number> }>();
	const depth = Math.max(0, ...channels.map((channel) => channel.results.length));
	for (let rank = 0; rank < depth; rank++) {
		for (const channel of channels) {
			const result = channel.results[rank];
			if (result === undefined) continue;
			const key = `${result.source}\0${result.id}`;
			const existing = byChunk.get(key);
			if (existing === undefined) byChunk.set(key, { result, ranks: { [channel.channel]: rank + 1 } });
			else existing.ranks[channel.channel] ??= rank + 1;
		}
	}
	const union = [...byChunk.values()].map(({ result, ranks }) => ({
		...result,
		metadata: {
			...result.metadata,
			minsyncChannels: Object.keys(ranks).sort(),
			minsyncChannelRanks: ranks,
		},
	}));
	return options.limit === undefined ? union : union.slice(0, options.limit);
}
