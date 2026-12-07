import { MinSyncRequiredError } from "../minsync/errors.ts";
import { describeRetrievalError } from "./skip.ts";
import type { RetrievalMethod, RetrievalMethodDescriptor, RetrievalOptions, RetrievalResult } from "./types.ts";

export class FallbackRetrievalMethod implements RetrievalMethod {
	private readonly primary: RetrievalMethod;
	private readonly fallbacks: readonly RetrievalMethod[];

	constructor(primary: RetrievalMethod, fallbacks: readonly RetrievalMethod[]) {
		this.primary = primary;
		this.fallbacks = fallbacks;
	}

	describe(): RetrievalMethodDescriptor {
		return this.primary.describe();
	}

	async retrieve(query: string, options: RetrievalOptions): Promise<RetrievalResult[]> {
		const { onFallback, ...inner } = options;
		try {
			return await this.primary.retrieve(query, inner);
		} catch (primaryError) {
			if (options.signal?.aborted || primaryError instanceof MinSyncRequiredError) throw primaryError;
			const fallbackFrom = this.primary.describe().name;
			const fallbackReason = describeRetrievalError(primaryError);
			for (const fallback of this.fallbacks) {
				try {
					const results = await fallback.retrieve(query, inner);
					onFallback?.({ method: fallbackFrom, fallback: fallback.describe().name, reason: fallbackReason });
					return results.map((result) => ({
						...result,
						metadata: { ...result.metadata, fallbackFrom, fallbackReason },
					}));
				} catch (fallbackError) {
					if (options.signal?.aborted || fallbackError instanceof MinSyncRequiredError) throw fallbackError;
				}
			}
			throw primaryError;
		}
	}
}
