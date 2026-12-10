import { asArray, asRecord, asString } from "../datasource/http.ts";

const DOCS_LINK = /^https:\/\/docs\.google\.com(?=\/)/iu;
const EDIT_PATH = /^\/document\/(?:u\/[0-9]+\/)?d\/([A-Za-z0-9_-]{1,256})\/edit\/?$/u;
const DOCS_API = "https://docs.googleapis.com/v1/documents/";
const DEFAULT_TIMEOUT_MS = 10_000;
const MAX_RESPONSE_BYTES = 2 * 1024 * 1024;
const MAX_TEXT_BYTES = 256 * 1024;
const MAX_NESTING = 64;
const BEARER = /^[A-Za-z0-9._~+/-]+=*$/u;

export interface ReadGoogleDocOptions {
	readonly accessToken: string;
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
	| { readonly ok: true; readonly url: string; readonly title: string; readonly text: string }
	| { readonly ok: false; readonly reason: "invalid-url" }
	| { readonly ok: false; readonly url: string; readonly reason: ReadFailure };

class DocumentTooLarge extends Error {}

function parseEditLink(url: string): { id: string; url: string } | undefined {
	if (url.length > 8192 || /[\s\\\p{Cc}]/u.test(url)) return undefined;
	const origin = DOCS_LINK.exec(url)?.[0];
	if (!origin) return undefined;
	const path = url.slice(origin.length).split(/[?#]/u, 1)[0] ?? "";
	const id = EDIT_PATH.exec(path)?.[1];
	if (id !== undefined) return { id, url: `https://docs.google.com/document/d/${id}/edit` };
}

export function normalizeGoogleDocUrl(url: string): string | undefined {
	return parseEditLink(url)?.url;
}

function cancelBody(body: ReadableStream<Uint8Array> | null): void {
	void body?.cancel().catch(() => {});
}

async function readBoundedJson(response: Response, signal: AbortSignal): Promise<unknown> {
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
				return JSON.parse(text + decoder.decode()) as unknown;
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

function documentText(input: unknown, id: string): { title: string; text: string } {
	const doc = asRecord(input);
	const title = asString(doc?.title);
	if (title === undefined || (doc?.documentId !== undefined && doc.documentId !== id)) {
		throw new Error("Document metadata unavailable");
	}

	let size = Buffer.byteLength(title);
	if (size > MAX_TEXT_BYTES) throw new DocumentTooLarge();
	const pieces: string[] = [];
	let foundBody = false;
	const append = (text: string) => {
		if (text.length === 0) return;
		size += Buffer.byteLength(text);
		if (size > MAX_TEXT_BYTES) throw new DocumentTooLarge();
		pieces.push(text);
	};
	const checkDepth = (depth: number) => {
		if (depth > MAX_NESTING) throw new DocumentTooLarge();
	};

	function walkBody(body: unknown, depth: number): void {
		const content = asRecord(body)?.content;
		if (!Array.isArray(content)) return;
		foundBody = true;
		walkContent(content, depth);
	}

	function walkContent(content: readonly unknown[], depth: number): void {
		checkDepth(depth);
		for (const item of content) {
			const node = asRecord(item);
			const paragraph = asRecord(node?.paragraph);
			if (paragraph !== undefined) {
				const start = pieces.length;
				for (const item of asArray(paragraph.elements)) {
					const element = asRecord(item);
					const run = asString(asRecord(element?.textRun)?.content);
					const person = asString(asRecord(asRecord(element?.person)?.personProperties)?.name);
					const richLink = asString(asRecord(asRecord(element?.richLink)?.richLinkProperties)?.title);
					append(run ?? person ?? richLink ?? "");
				}
				if (pieces.length > start && !pieces.at(-1)?.endsWith("\n")) append("\n");
			}
			for (const row of asArray(asRecord(node?.table)?.tableRows)) {
				for (const cell of asArray(asRecord(row)?.tableCells)) {
					walkContent(asArray(asRecord(cell)?.content), depth + 1);
				}
			}
			const contents = asRecord(node?.tableOfContents);
			if (contents !== undefined) walkContent(asArray(contents.content), depth + 1);
		}
	}

	function walkTabs(tabs: readonly unknown[], depth: number): void {
		if (tabs.length === 0) return;
		checkDepth(depth);
		for (const item of tabs) {
			const tab = asRecord(item);
			walkBody(asRecord(tab?.documentTab)?.body, depth);
			walkTabs(asArray(tab?.childTabs), depth + 1);
		}
	}

	const tabs = asArray(doc?.tabs);
	if (tabs.length > 0) walkTabs(tabs, 0);
	else walkBody(doc?.body, 0);
	if (!foundBody) throw new Error("Document contents unavailable");
	return { title, text: pieces.join("") };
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

export async function readGoogleDoc(url: string, options: ReadGoogleDocOptions): Promise<GoogleDocReadResult> {
	const link = parseEditLink(url);
	if (link === undefined) return { ok: false, reason: "invalid-url" };
	const { id, url: canonicalUrl } = link;
	const fail = (reason: ReadFailure): GoogleDocReadResult => ({ ok: false, url: canonicalUrl, reason });
	if (options.signal?.aborted) return fail("aborted");
	if (!BEARER.test(options.accessToken)) return fail("unauthorized");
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
	async function request(): Promise<GoogleDocReadResult> {
		let response: Response;
		try {
			response = await fetchImpl(
				`${DOCS_API}${id}?includeTabsContent=true&suggestionsViewMode=PREVIEW_WITHOUT_SUGGESTIONS`,
				{
					method: "GET",
					headers: { accept: "application/json", authorization: `Bearer ${options.accessToken}` },
					redirect: "error",
					credentials: "omit",
					signal,
				},
			);
		} catch {
			return signal.aborted ? interrupted() : fail("unavailable");
		}
		if (signal.aborted || response.redirected || !response.ok) {
			cancelBody(response.body);
			return signal.aborted ? interrupted() : fail(reasonForStatus(response.status));
		}
		try {
			const data = await readBoundedJson(response, signal);
			const { title, text } = documentText(data, id);
			return { ok: true, title, text, url: canonicalUrl };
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
