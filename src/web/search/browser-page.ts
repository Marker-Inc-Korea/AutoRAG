// Ported from oh-my-pi (can1357/oh-my-pi, MIT).
import { buildBrowserNavigationHeaders } from "./browser-headers.ts";
import { resolveWebSearchBrowserLoader, setWebSearchBrowserLoader } from "./browser-loader.ts";
import type { FetchImpl } from "./providers/base.ts";
import { SEARCH_HARD_TIMEOUT_MS } from "./providers/utils.ts";

export { setWebSearchBrowserLoader };

export interface LoadedHtmlPage {
	html: string;
	status: number;
	url: string;
}

export interface BrowserFallbackOptions {
	homeUrl?: string;
	ready?: { selector: string; timeoutMs: number };
	afterNavigation?: (page: unknown, signal: AbortSignal) => Promise<void>;
	shouldFallback: (page: LoadedHtmlPage) => boolean;
	attempts?: number;
	retryDelayMs?: number;
}

export interface BrowserFetchOptions {
	fetch?: FetchImpl;
	signal: AbortSignal;
	timeoutMs?: number;
	randomizeHeaders?: boolean;
	referer?: string;
	init?: Omit<RequestInit, "headers" | "signal">;
	headers?: Readonly<Record<string, string>>;
	browser?: BrowserFallbackOptions;
}

export type WebSearchBrowserLoader = (
	url: string,
	options: BrowserFallbackOptions,
	signal: AbortSignal,
	timeoutMs: number,
) => Promise<LoadedHtmlPage>;

async function fetchHtmlPage(url: string, options: BrowserFetchOptions, fetchImpl: FetchImpl): Promise<LoadedHtmlPage> {
	const response = await fetchImpl(url, {
		...options.init,
		headers: {
			...buildBrowserNavigationHeaders({ randomized: options.randomizeHeaders }),
			...(options.referer ? { Referer: options.referer, "Sec-Fetch-Site": "same-origin" } : {}),
			...options.headers,
		},
		signal: options.signal,
	});
	return { html: await response.text(), status: response.status, url: response.url || url };
}

export async function browserFetch(url: string, options: BrowserFetchOptions): Promise<LoadedHtmlPage> {
	const fetchImpl = options.fetch ?? fetch;
	const loader = options.browser && !options.fetch ? await resolveWebSearchBrowserLoader() : undefined;
	const escalate = options.browser && loader && !options.fetch;
	let page: LoadedHtmlPage;
	try {
		page = await fetchHtmlPage(url, options, fetchImpl);
	} catch (error) {
		if (!escalate) throw error;
		return loader!(url, options.browser!, options.signal, options.timeoutMs ?? SEARCH_HARD_TIMEOUT_MS);
	}

	if (!escalate) return page;
	const isSuccessful = page.status >= 200 && page.status < 300;
	if (isSuccessful && !options.browser!.shouldFallback(page)) return page;
	return loader!(url, options.browser!, options.signal, options.timeoutMs ?? SEARCH_HARD_TIMEOUT_MS);
}
