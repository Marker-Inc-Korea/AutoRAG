// Ported from oh-my-pi (can1357/oh-my-pi, MIT).
import { formatForLLM, hasRenderableSearchContent, WEB_SEARCH_SYSTEM_PROMPT } from "./format.ts";
import type { ModelNativeSearchAuth } from "./model-auth.ts";
import {
	formatSearchProviderFailure,
	formatSearchProviderFailures,
	getSearchProvider,
	getSearchProviderLabel,
	resolveProviderCandidates,
	type SearchProviderCandidate,
	type SearchProviderContract,
} from "./provider.ts";
import { applyQueryConstraints, parseSearchQuery } from "./query.ts";
import {
	DEFAULT_WEB_SEARCH_TIMEOUT_SECONDS,
	MAX_WEB_SEARCH_TIMEOUT_SECONDS,
	SearchProviderError,
	type SearchProviderId,
	type SearchResponse,
	type SearchSource,
} from "./types.ts";

export interface WebSearchQueryParams {
	query: string;
	recency?: "day" | "week" | "month" | "year";
	limit?: number;
	max_tokens?: number;
	temperature?: number;
	num_search_results?: number;
	provider?: SearchProviderId | "auto";
}

export interface WebSearchResultDetails {
	response: SearchResponse;
	error?: string;
}

export interface WebSearchExecuteResult {
	content: Array<{ type: "text"; text: string }>;
	details: WebSearchResultDetails;
}

export interface WebSearchExecuteOptions {
	signal?: AbortSignal;
	timeoutMs?: number;
	totalTimeoutMs?: number;
	order?: readonly SearchProviderId[];
	exclude?: readonly SearchProviderId[];
	modelAuth?: ModelNativeSearchAuth;
	fetch?: (input: string | URL | Request, init?: RequestInit) => Promise<Response>;
	labelSources?: (sources: readonly SearchSource[]) => readonly string[];
}

function resolveTimeoutMs(timeoutMs: number | undefined): number {
	if (timeoutMs === undefined || !Number.isFinite(timeoutMs) || timeoutMs <= 0) {
		return DEFAULT_WEB_SEARCH_TIMEOUT_SECONDS * 1_000;
	}
	return Math.min(timeoutMs, MAX_WEB_SEARCH_TIMEOUT_SECONDS * 1_000);
}

const TOTAL_TIMEOUT_MULTIPLIER = 2;

function resolveTotalTimeoutMs(totalTimeoutMs: number | undefined, perProviderMs: number): number {
	if (totalTimeoutMs === undefined || !Number.isFinite(totalTimeoutMs) || totalTimeoutMs <= 0) {
		return perProviderMs * TOTAL_TIMEOUT_MULTIPLIER;
	}
	return totalTimeoutMs;
}

export async function executeWebSearch(
	params: WebSearchQueryParams,
	options: WebSearchExecuteOptions = {},
): Promise<WebSearchExecuteResult> {
	const { signal } = options;
	const explicitProvider = params.provider;
	const routing = { order: options.order, exclude: options.exclude };
	let candidates: SearchProviderCandidate[];
	if (explicitProvider && explicitProvider !== "auto") {
		candidates = [{ id: explicitProvider, explicit: true }];
	} else {
		candidates = resolveProviderCandidates(routing);
	}

	const parsedQuery = parseSearchQuery(params.query);
	const timeoutMs = resolveTimeoutMs(options.timeoutMs);
	const availabilityContext = { modelAuth: options.modelAuth };
	const chainDeadline = Date.now() + resolveTotalTimeoutMs(options.totalTimeoutMs, timeoutMs);

	const failures: Array<{ provider: Pick<SearchProviderContract, "id" | "label">; error: unknown }> = [];
	let availableProviderCount = 0;
	let lastProvider: Pick<SearchProviderContract, "id" | "label"> | undefined;
	for (const candidate of candidates) {
		let provider: SearchProviderContract | undefined;
		const providerMeta = { id: candidate.id, label: getSearchProviderLabel(candidate.id) };
		lastProvider = providerMeta;
		const remainingMs = chainDeadline - Date.now();
		if (remainingMs <= 0) {
			failures.push({
				provider: providerMeta,
				error: new SearchProviderError(candidate.id, "Web search deadline elapsed before this provider ran.", 504),
			});
			break;
		}
		try {
			provider = await getSearchProvider(candidate.id);
			const available = candidate.explicit
				? ((await provider.isExplicitlyAvailable?.(availabilityContext)) ??
					(await provider.isAvailable(availabilityContext)))
				: await provider.isAvailable(availabilityContext);
			if (!available && !candidate.explicit) continue;
			if (!available && candidate.explicit) {
				throw new SearchProviderError(
					provider.id,
					`${provider.label} web search is unavailable. Configure its credentials or select the automatic provider chain.`,
				);
			}
			availableProviderCount++;
			lastProvider = provider;

			const response = await provider.search({
				query: params.query,
				parsedQuery,
				limit: params.limit,
				recency: params.recency,
				systemPrompt: WEB_SEARCH_SYSTEM_PROMPT,
				maxOutputTokens: params.max_tokens,
				numSearchResults: params.num_search_results,
				temperature: params.temperature,
				signal,
				timeoutMs: Math.min(timeoutMs, remainingMs),
				fetch: options.fetch,
				...(options.modelAuth !== undefined ? { modelAuth: options.modelAuth } : {}),
				...(options.exclude !== undefined ? { excludedProviders: options.exclude } : {}),
			});

			let finalResponse = response;
			const constraintNotes: string[] = [];
			if (parsedQuery.hasConstraints && response.sources.length > 0) {
				const filtered = applyQueryConstraints(response.sources, parsedQuery);
				if (filtered.sources.length !== response.sources.length) {
					finalResponse = { ...response, sources: filtered.sources };
				}
				for (const label of filtered.dropped) {
					constraintNotes.push(`no results matched \`${label}\`; the constraint was relaxed`);
				}
			}

			if (!hasRenderableSearchContent(finalResponse)) {
				throw new SearchProviderError(provider.id, `${provider.label} returned no renderable search content.`, 204);
			}

			const text = formatForLLM(finalResponse, constraintNotes, options.labelSources?.(finalResponse.sources) ?? []);

			return {
				content: [{ type: "text" as const, text }],
				details: { response: finalResponse },
			};
		} catch (error) {
			if (signal?.aborted) {
				throw new DOMException("The operation was aborted.", "AbortError");
			}
			failures.push({ provider: provider ?? providerMeta, error });
		}
	}

	if (availableProviderCount === 0 && failures.length === 0) {
		const message = "No web search provider configured.";
		return {
			content: [{ type: "text" as const, text: `Error: ${message}` }],
			details: { response: { provider: "none", sources: [] }, error: message },
		};
	}

	const lastFailure = failures[failures.length - 1];
	const baseMessage = lastFailure
		? formatSearchProviderFailure(lastFailure.error, lastFailure.provider)
		: `Unknown error from ${lastProvider?.label ?? "web search provider"}`;
	const message =
		failures.length > 1 ? `All web search providers failed: ${formatSearchProviderFailures(failures)}` : baseMessage;

	return {
		content: [{ type: "text" as const, text: `Error: ${message}` }],
		details: {
			response: { provider: lastFailure?.provider.id ?? lastProvider?.id ?? "none", sources: [] },
			error: message,
		},
	};
}

export { getSearchProvider, type SearchProviderRouting } from "./provider.ts";
export type { SearchProviderId, SearchResponse } from "./types.ts";
export { isSearchProviderId, isSearchProviderPreference } from "./types.ts";
