// Ported from oh-my-pi (can1357/oh-my-pi, MIT).
import type { ModelNativeSearchAuth } from "../model-auth.ts";
import type { StructuredQuery } from "../query.ts";
import type { SearchProviderId, SearchResponse } from "../types.ts";

export type FetchImpl = (input: string | URL | Request, init?: RequestInit) => Promise<Response>;

export interface SearchParams {
	query: string;
	parsedQuery?: StructuredQuery;
	limit?: number;
	recency?: "day" | "week" | "month" | "year";
	systemPrompt?: string;
	signal?: AbortSignal;
	timeoutMs?: number;
	fetch?: FetchImpl;
	maxOutputTokens?: number;
	numSearchResults?: number;
	temperature?: number;
	modelAuth?: ModelNativeSearchAuth;
	excludedProviders?: readonly SearchProviderId[];
}

export interface SearchAvailabilityContext {
	readonly modelAuth?: ModelNativeSearchAuth;
}

export interface SearchProviderContract {
	readonly id: SearchProviderId;
	readonly label: string;
	isAvailable(context?: SearchAvailabilityContext): Promise<boolean> | boolean;
	isExplicitlyAvailable?(context?: SearchAvailabilityContext): Promise<boolean> | boolean;
	search(params: SearchParams): Promise<SearchResponse>;
}

export abstract class SearchProvider implements SearchProviderContract {
	abstract readonly id: SearchProviderId;
	abstract readonly label: string;

	abstract isAvailable(context?: SearchAvailabilityContext): Promise<boolean> | boolean;

	isExplicitlyAvailable(context?: SearchAvailabilityContext): Promise<boolean> | boolean {
		return this.isAvailable(context);
	}

	abstract search(params: SearchParams): Promise<SearchResponse>;
}
