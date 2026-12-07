import type { RetrievalOptions, RetrievalResult } from "../retrieval/types.ts";
import { MinSyncRequiredError } from "./errors.ts";

export interface MinSyncChannelResults {
	readonly channel: string;
	readonly results: readonly RetrievalResult[];
}

export interface UnionChannelOptions {
	readonly limit?: number;
}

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
	readonly limit?: number;
	readonly track?: (entry: MinSyncChannelEntry, run: Promise<RetrievalResult[]>) => Promise<RetrievalResult[]>;
	readonly onChannelFailure?: (event: MinSyncChannelFailureEvent) => void;
}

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
