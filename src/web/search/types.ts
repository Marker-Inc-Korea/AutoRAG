// Ported from oh-my-pi (can1357/oh-my-pi, MIT).

export const SEARCH_PROVIDER_OPTIONS = [
	{
		value: "auto",
		label: "Auto",
		description: "Automatically uses the first configured web-search provider",
	},
	{
		value: "gemini",
		label: "Gemini",
		description: "Google Search grounding via the agent's Gemini model credentials (GEMINI_API_KEY/GOOGLE_API_KEY)",
	},
	{
		value: "anthropic",
		label: "Anthropic",
		description: "Claude's built-in web_search via the agent's Anthropic model credentials (ANTHROPIC_API_KEY)",
	},
	{
		value: "codex",
		label: "OpenAI",
		description: "OpenAI Responses web_search via the agent's OpenAI model credentials (OPENAI_API_KEY)",
	},
	{
		value: "xai",
		label: "xAI",
		description: "xAI Responses web_search via the agent's xAI model credentials (XAI_API_KEY)",
	},
	{
		value: "alibaba",
		label: "Alibaba",
		description:
			"Alibaba Model Studio Responses web_search via the agent's Alibaba model credentials (ALIBABA_API_KEY/DASHSCOPE_API_KEY)",
	},
	{
		value: "parallel",
		label: "Parallel",
		description: "Parallel's keyless web search MCP endpoint; no key or signup required",
	},
	{
		value: "searxng",
		label: "SearXNG",
		description: "Advanced: requires a self-hosted SEARXNG_ENDPOINT; never part of the default experience",
	},
	{
		value: "duckduckgo",
		label: "DuckDuckGo",
		description: "Credential-free best-effort fallback; may be bot-challenged on datacenter/shared-egress IPs",
	},
	{
		value: "perplexity",
		label: "Perplexity",
		description: "Anonymous Perplexity ask endpoint; no key or signup required",
	},
	{
		value: "startpage",
		label: "Startpage",
		description: "Credential-free scrape of Startpage (Google-backed) results; may be bot-challenged",
	},
	{
		value: "ecosia",
		label: "Ecosia",
		description: "Credential-free scrape of Ecosia (Google-backed) results",
	},
	{
		value: "google",
		label: "Google",
		description: "Credential-free fallback; slower and may be bot-challenged",
	},
	{
		value: "mojeek",
		label: "Mojeek",
		description: "Credential-free scrape of Mojeek's independent index",
	},
	{
		value: "public",
		label: "Public Web",
		description: "Queries every credential-free engine in parallel and consolidates deduplicated results",
	},
] as const;

export const DEFAULT_WEB_SEARCH_TIMEOUT_SECONDS = 60;

export const MAX_WEB_SEARCH_TIMEOUT_SECONDS = 300;

export type SearchProviderId = Exclude<(typeof SEARCH_PROVIDER_OPTIONS)[number]["value"], "auto">;

export const SEARCH_PROVIDER_ORDER: readonly SearchProviderId[] = SEARCH_PROVIDER_OPTIONS.flatMap((option) =>
	option.value === "auto" ? [] : [option.value],
);

export const SEARCH_PROVIDER_CHOICES = SEARCH_PROVIDER_OPTIONS.filter((option) => option.value !== "auto");

export const SEARCH_PROVIDER_PREFERENCES = ["auto", ...SEARCH_PROVIDER_ORDER] as const;

export const SEARCH_PROVIDER_LABELS = Object.fromEntries(
	SEARCH_PROVIDER_OPTIONS.flatMap((option) =>
		option.value === "auto" ? [] : [[option.value, option.label] as const],
	),
) as Record<SearchProviderId, string>;

export function isSearchProviderId(value: string): value is SearchProviderId {
	return SEARCH_PROVIDER_ORDER.includes(value as SearchProviderId);
}

export function isSearchProviderPreference(value: string): value is SearchProviderId | "auto" {
	return SEARCH_PROVIDER_PREFERENCES.includes(value as SearchProviderId | "auto");
}

export interface SearchSource {
	title: string;
	url: string;
	snippet?: string;
	publishedDate?: string;
	ageSeconds?: number;
	author?: string;
}

export interface SearchCitation {
	url: string;
	title: string;
	citedText?: string;
}

export interface SearchUsage {
	inputTokens?: number;
	outputTokens?: number;
	searchRequests?: number;
	totalTokens?: number;
}

export interface SearchResponse {
	provider: SearchProviderId | "none";
	answer?: string;
	sources: SearchSource[];
	citations?: SearchCitation[];
	searchQueries?: string[];
	relatedQuestions?: string[];
	usage?: SearchUsage;
	model?: string;
	requestId?: string;
	authMode?: string;
}

export class SearchProviderError extends Error {
	public readonly provider: SearchProviderId;
	public readonly status?: number;

	constructor(provider: SearchProviderId, message: string, status?: number) {
		super(message);
		this.name = "SearchProviderError";
		this.provider = provider;
		this.status = status;
	}
}
