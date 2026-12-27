const DOCS_LINK = /^https:\/\/docs\.google\.com(?=\/)/iu;
const DOC_PATH = /^\/document\/(?:u\/[0-9]+\/)?d\/([A-Za-z0-9_-]{1,256})(?:\/(?:edit|view|preview))?\/?$/u;
const DEFAULT_TIMEOUT_MS = 10_000;
const MAX_RESPONSE_BYTES = 256 * 1024;
const EXPORT_HOST = /^doc-[a-z0-9]+-[a-z0-9]+-docstext\.googleusercontent\.com$/u;

export interface ReadGoogleDocOptions {
	readonly signal?: AbortSignal;
	readonly fetchImpl?: typeof fetch;
	readonly timeoutMs?: number;
}

type ReadFailure =
	| "unauthorized"
	| "forbidden"
	| "not-found"
	| "rate-limited"
	| "aborted"
	| "timeout"
	| "too-large"
	| "invalid-response"
	| "unavailable";

export type GoogleDocReadResult =
	| { readonly ok: true; readonly url: string; readonly text: string }
	| { readonly ok: false; readonly reason: "invalid-url" }
	| { readonly ok: false; readonly url: string; readonly reason: ReadFailure };

class DocumentTooLarge extends Error {}

function parseDocLink(url: string): { id: string; url: string } | undefined {
	if (url.length > 8192 || /[\s\\\p{Cc}]/u.test(url)) return undefined;
	const origin = DOCS_LINK.exec(url)?.[0];
	if (!origin) return undefined;
	const path = url.slice(origin.length).split(/[?#]/u, 1)[0] ?? "";
	const id = DOC_PATH.exec(path)?.[1];
	if (id !== undefined) return { id, url: `https://docs.google.com/document/d/${id}/edit` };
}

export function normalizeGoogleDocUrl(url: string): string | undefined {
	return parseDocLink(url)?.url;
}

function cancelBody(body: ReadableStream<Uint8Array> | null): void {
	void body?.cancel().catch(() => {});
}

async function readBoundedText(response: Response, signal: AbortSignal): Promise<string> {
	const length = response.headers.get("content-length");
	if (length !== null && Number(length) > MAX_RESPONSE_BYTES) {
		cancelBody(response.body);
		throw new DocumentTooLarge();
	}
	if (response.body === null) throw new Error("Document body unavailable");

	const reader = response.body.getReader();
	const cancel = () => void reader.cancel().catch(() => {});
	const decoder = new TextDecoder("utf-8", { fatal: true });
	let bytes = 0;
	let text = "";
	let finished = false;
	signal.addEventListener("abort", cancel, { once: true });
	try {
		while (true) {
			signal.throwIfAborted();
			const { done, value } = await reader.read();
			signal.throwIfAborted();
			if (done) {
				finished = true;
				return text + decoder.decode();
			}
			bytes += value.byteLength;
			if (bytes > MAX_RESPONSE_BYTES) throw new DocumentTooLarge();
			text += decoder.decode(value, { stream: true });
		}
	} finally {
		signal.removeEventListener("abort", cancel);
		if (!finished && !signal.aborted) cancel();
		reader.releaseLock();
	}
}

function resolveExportRedirect(location: string | null, base: string): URL | undefined {
	if (location === null) return undefined;
	try {
		const url = new URL(location, base);
		return url.protocol === "https:" && !url.port && !url.username && !url.password ? url : undefined;
	} catch {
		return undefined;
	}
}

function reasonForStatus(status: number): ReadFailure {
	switch (status) {
		case 401:
			return "unauthorized";
		case 403:
			return "forbidden";
		case 404:
			return "not-found";
		case 429:
			return "rate-limited";
		default:
			return "unavailable";
	}
}

export async function readGoogleDoc(url: string, options: ReadGoogleDocOptions = {}): Promise<GoogleDocReadResult> {
	const link = parseDocLink(url);
	if (link === undefined) return { ok: false, reason: "invalid-url" };
	const { id, url: canonicalUrl } = link;
	const fail = (reason: ReadFailure): GoogleDocReadResult => ({ ok: false, url: canonicalUrl, reason });
	if (options.signal?.aborted) return fail("aborted");
	const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
	if (!Number.isSafeInteger(timeoutMs) || timeoutMs < 0 || timeoutMs > 2_147_483_647) return fail("unavailable");

	const deadline = new AbortController();
	const timer = setTimeout(() => deadline.abort(), timeoutMs);
	const signal = options.signal === undefined ? deadline.signal : AbortSignal.any([deadline.signal, options.signal]);
	const interrupted = () => fail(options.signal?.aborted ? "aborted" : "timeout");
	let onAbort: (() => void) | undefined;
	const cancellation = new Promise<GoogleDocReadResult>((resolve) => {
		onAbort = () => resolve(interrupted());
		signal.addEventListener("abort", onAbort, { once: true });
	});

	const fetchImpl = options.fetchImpl ?? globalThis.fetch;
	const exportUrl = `https://docs.google.com/document/d/${id}/export?format=txt`;
	const init = {
		method: "GET",
		headers: { accept: "text/plain" },
		redirect: "manual",
		credentials: "omit",
		signal,
	} as const;

	async function request(): Promise<GoogleDocReadResult> {
		let response: Response;
		try {
			response = await fetchImpl(exportUrl, init);
			if (response.status >= 300 && response.status < 400 && !response.redirected) {
				const target = resolveExportRedirect(response.headers.get("location"), exportUrl);
				cancelBody(response.body);
				if (signal.aborted) return interrupted();
				if (target?.hostname === "accounts.google.com") return fail("forbidden");
				if (!target || !EXPORT_HOST.test(target.hostname) || !target.pathname.startsWith("/export/")) {
					return fail("unavailable");
				}
				response = await fetchImpl(target.href, init);
			}
		} catch {
			return signal.aborted ? interrupted() : fail("unavailable");
		}
		if (signal.aborted || response.redirected || !response.ok) {
			cancelBody(response.body);
			return signal.aborted ? interrupted() : fail(reasonForStatus(response.status));
		}
		if (response.headers.get("content-type")?.split(";")[0]?.trim().toLowerCase() !== "text/plain") {
			cancelBody(response.body);
			return fail("invalid-response");
		}
		try {
			const text = await readBoundedText(response, signal);
			return { ok: true, text, url: canonicalUrl };
		} catch (error) {
			if (signal.aborted) return interrupted();
			return fail(error instanceof DocumentTooLarge ? "too-large" : "invalid-response");
		}
	}

	try {
		return await Promise.race([cancellation, request()]);
	} finally {
		clearTimeout(timer);
		if (onAbort !== undefined) signal.removeEventListener("abort", onAbort);
	}
}
