import { createHash } from "node:crypto";
import { removeQueryStopwords } from "../../../retrieval/stopwords.ts";
import { asArray, asNumber, asRecord, asString } from "../../http.ts";

const DOC_TYPE_WEB = 0;

const DEFAULT_BASE_URL = "http://127.0.0.1:4433";
const DEFAULT_TIMEOUT_MS = 30_000;
const DEFAULT_TOP_K = 20;
const MAX_TERMS = 24;
const WEB_ONLY = "type:web";

export interface NogonClientOptions {
	readonly baseUrl?: string;
	readonly tokenEnv?: string;
	readonly timeoutMs?: number;
	readonly fetchImpl?: typeof fetch;
	readonly env?: Readonly<Record<string, string | undefined>>;
}

export interface NogonHit {
	readonly url: string;
	readonly domain: string;
	readonly title: string;
	readonly snippet: string;
	readonly score: number;
	readonly updatedAt: number | undefined;
	readonly addedAt: number | undefined;
	readonly language: string | undefined;
	readonly description: string | undefined;
}

export type NogonFailureKind = "unavailable" | "auth" | "http" | "invalid-output" | "semantic-disabled";

export interface NogonFailure {
	readonly ok: false;
	readonly kind: NogonFailureKind;
	readonly message: string;
}

export type NogonResult<T> = { readonly ok: true; readonly value: T } | NogonFailure;

export interface NogonSearchOptions {
	readonly topK?: number;
	readonly signal?: AbortSignal;
	readonly domain?: string;
}

export class NogonClient {
	readonly baseUrl: string;
	private readonly tokenEnv: string | undefined;
	private readonly timeoutMs: number;
	private readonly fetchImpl: typeof fetch;
	private readonly env: Readonly<Record<string, string | undefined>>;

	constructor(options: NogonClientOptions = {}) {
		const raw = (options.baseUrl ?? DEFAULT_BASE_URL).trim();
		let parsed: URL;
		try {
			parsed = new URL(raw);
		} catch {
			throw new Error(`nogon baseUrl must be an http(s) URL, got ${JSON.stringify(raw)}`);
		}
		if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
			throw new Error(`nogon baseUrl must be an http(s) URL, got ${JSON.stringify(raw)}`);
		}
		this.tokenEnv = options.tokenEnv;
		this.env = options.env ?? process.env;
		if (this.tokenEnv !== undefined && parsed.protocol === "http:" && !isLoopback(parsed.hostname)) {
			throw new Error(
				`nogon baseUrl must use https when an access token is configured and the host is not loopback (${parsed.hostname})`,
			);
		}
		this.baseUrl = trimTrailingSlashes(raw);
		this.timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
		this.fetchImpl = options.fetchImpl ?? globalThis.fetch;
	}

	async searchLexical(query: string, options: NogonSearchOptions = {}): Promise<NogonResult<readonly NogonHit[]>> {
		const text = buildWebQuery(query, options.domain);
		if (text === undefined) return { ok: true, value: [] };
		const response = await this.search(
			{ text, highlight: "HTML", limit: options.topK ?? DEFAULT_TOP_K, semantic_enabled: false },
			options.signal,
		);
		if (!response.ok) return response;
		return { ok: true, value: webDocuments(response.value.documents) };
	}

	async searchSemantic(query: string, options: NogonSearchOptions = {}): Promise<NogonResult<readonly NogonHit[]>> {
		const question = buildSemanticQuery(query);
		if (question === undefined) return { ok: true, value: [] };
		const text = options.domain === undefined ? question : `${question} domain:${options.domain}`;
		const response = await this.search(
			{ text, highlight: "HTML", limit: options.topK ?? DEFAULT_TOP_K, semantic_enabled: true },
			options.signal,
		);
		if (!response.ok) return response;
		if (response.value.semanticEnabled !== true) {
			return {
				ok: false,
				kind: "semantic-disabled",
				message:
					"the Nogon server did not run a semantic search. Enable `semantic_search.enable` with an embedding endpoint in the Nogon server config (https://nogon.eu/docs/configuration), restart `nogon listen`, or set connector.semantic to false",
			};
		}
		const byUrl = new Map<string, Record<string, unknown>>();
		for (const document of response.value.documents) {
			const record = asRecord(document);
			const url = asString(record?.url);
			if (record !== undefined && url !== undefined) byUrl.set(url, record);
		}
		const hits: NogonHit[] = [];
		for (const raw of response.value.semanticHits) {
			const hit = asRecord(raw);
			if (hit === undefined) continue;
			const docId = asString(hit.doc_id);
			const similarity = asNumber(hit.similarity);
			if (docId === undefined || similarity === undefined) continue;
			const document = asRecord(hit.document) ?? byUrl.get(docId);
			if (document === undefined || asNumber(document.type) !== DOC_TYPE_WEB) continue;
			const mapped = toHit(document, similarity, asString(hit.matched_chunk));
			if (mapped !== undefined) hits.push(mapped);
		}
		return { ok: true, value: hits };
	}

	async count(text: string, signal?: AbortSignal): Promise<NogonResult<number>> {
		const response = await this.search({ text, limit: 1, semantic_enabled: false }, signal);
		return response.ok ? { ok: true, value: response.value.total } : response;
	}

	async config(signal?: AbortSignal): Promise<NogonResult<Record<string, unknown>>> {
		const response = await this.request("/api/config", signal);
		if (!response.ok) return response;
		const record = asRecord(response.value);
		if (record === undefined) {
			return { ok: false, kind: "invalid-output", message: "nogon /api/config did not return a JSON object" };
		}
		return { ok: true, value: record };
	}

	private async search(
		query: Record<string, unknown>,
		signal: AbortSignal | undefined,
	): Promise<
		NogonResult<{
			readonly total: number;
			readonly documents: readonly unknown[];
			readonly semanticHits: readonly unknown[];
			readonly semanticEnabled: boolean | undefined;
		}>
	> {
		const response = await this.request(`/search?query=${encodeURIComponent(JSON.stringify(query))}`, signal);
		if (!response.ok) return response;
		const body = asRecord(response.value);
		const documents = body?.documents;
		if (body === undefined || (documents !== null && !Array.isArray(documents))) {
			return { ok: false, kind: "invalid-output", message: "nogon /search did not return a search result object" };
		}
		const error = asString(body.error);
		if (error !== undefined && error.length > 0)
			return { ok: false, kind: "http", message: `nogon rejected the query: ${error}` };
		return {
			ok: true,
			value: {
				total: asNumber(body.total) ?? 0,
				documents: asArray(documents),
				semanticHits: asArray(body.semantic_hits),
				semanticEnabled: typeof body.semantic_enabled === "boolean" ? body.semantic_enabled : undefined,
			},
		};
	}

	private async request(path: string, signal: AbortSignal | undefined): Promise<NogonResult<unknown>> {
		const headers: Record<string, string> = {
			Accept: "application/json",
		};
		if (this.tokenEnv !== undefined) {
			const token = this.env[this.tokenEnv];
			if (token !== undefined && token.length > 0) headers["X-Access-Token"] = token;
		}
		const timeout = AbortSignal.timeout(this.timeoutMs);
		let response: Response;
		try {
			response = await this.fetchImpl(`${this.baseUrl}${path}`, {
				method: "GET",
				headers,
				signal: signal === undefined ? timeout : AbortSignal.any([timeout, signal]),
			});
		} catch (error) {
			const reason = error instanceof Error ? error.message : String(error);
			const cause = error instanceof Error && error.cause instanceof Error ? ` (${error.cause.message})` : "";
			return {
				ok: false,
				kind: "unavailable",
				message: `nogon server at ${this.baseUrl} is not reachable: ${reason}${cause}. Start it with \`nogon listen\` and check connector.baseUrl.`,
			};
		}
		let body: string;
		try {
			body = await response.text();
		} catch (error) {
			return { ok: false, kind: "unavailable", message: `nogon response body unreadable: ${String(error)}` };
		}
		if (!response.ok) {
			const kind: NogonFailureKind = response.status === 401 || response.status === 403 ? "auth" : "http";
			return {
				ok: false,
				kind,
				message: `nogon ${path.split("?")[0]} returned HTTP ${response.status}: ${body.trim()}`,
			};
		}
		try {
			return { ok: true, value: JSON.parse(body) as unknown };
		} catch {
			return {
				ok: false,
				kind: "invalid-output",
				message: `nogon ${path.split("?")[0]} did not return JSON (unexpected content: ${body.slice(0, 120).trim()})`,
			};
		}
	}
}

export function buildWebQuery(question: string, domain?: string): string | undefined {
	const tokens = tokenize(question);
	let sort: string | undefined;
	const words: string[] = [];
	for (const token of tokens) {
		if (/^sort:-?(relevance|date|visits|domain)$/u.test(token)) sort = token;
		else words.push(token);
	}
	const terms = words.map(normalizeTerm).filter((term): term is NormalizedTerm => term !== undefined);
	const structured = terms.some((term) => term.operator);
	const termWords = terms.flatMap((term) => term.parts);
	const flat = (structured ? termWords : removeQueryStopwords(termWords)).slice(0, MAX_TERMS);
	let group: string;
	if (structured) group = flat.join(" ");
	else group = flat.join("|");
	if (group.length === 0 && sort === undefined) return undefined;
	const parts: string[] = [];
	if (group.length > 0) parts.push(`(${group})`);
	if (domain !== undefined) parts.push(`domain:${domain}`);
	parts.push(WEB_ONLY);
	if (sort !== undefined) parts.push(sort);
	return parts.join(" ");
}

// Nogon parses even semantic queries with its keyword parser (HTTP 400 on unclosed parens/quotes or bare boolean ops); strip syntax operators and escape field colons while keeping URLs intact.
export function buildSemanticQuery(question: string): string | undefined {
	const words = question
		.replace(/[()|"\\]+/gu, " ")
		.split(/\s+/u)
		.map((word) => word.replace(/^-+/u, "").replace(/^([A-Za-z_.]+):/u, "$1\\:"))
		.filter((word) => word.length > 0 && !/^(?:AND|OR|NOT)$/u.test(word));
	return words.length === 0 ? undefined : words.join(" ");
}

function tokenize(input: string): string[] {
	const tokens: string[] = [];
	let i = 0;
	while (i < input.length) {
		if (/\s/u.test(input[i] ?? "")) {
			i += 1;
			continue;
		}
		const start = i;
		let quoted = false;
		while (i < input.length && !/\s/u.test(input[i] ?? "")) {
			if (input[i] === '"') {
				if (!quoted && isPhraseStart(input, start, i)) {
					const close = input.indexOf('"', i + 1);
					if (close !== -1) {
						i = close + 1;
						quoted = true;
						break;
					}
				}
			}
			i += 1;
		}
		tokens.push(input.slice(start, i));
	}
	return tokens;
}

function isPhraseStart(input: string, start: number, quote: number): boolean {
	let j = start;
	if (input[j] === "-") j += 1;
	let k = j;
	while (k < quote && /[A-Za-z_.]/u.test(input[k] ?? "")) k += 1;
	if (k > j && input[k] === ":") {
		j = k + 1;
		if (input[j] === "-") j += 1;
		return j === quote;
	}
	return start + (input[start] === "-" ? 1 : 0) === quote;
}

function trimTrailingSlashes(text: string): string {
	let end = text.length;
	while (end > 0 && text[end - 1] === "/") end -= 1;
	return text.slice(0, end);
}

interface NormalizedTerm {
	readonly operator: boolean;
	readonly parts: readonly string[];
}

function normalizeTerm(token: string): NormalizedTerm | undefined {
	if (token.startsWith('"') || /^-?[A-Za-z_.]+:/u.test(token) || token.startsWith("-")) {
		return { operator: true, parts: [token] };
	}
	const upper = token.toUpperCase();
	if (upper === "AND" || upper === "OR" || upper === "NOT") return undefined;
	const cleaned = token.replace(/[^\p{L}\p{N}*_]+/gu, " ").trim();
	if (cleaned.length === 0) return undefined;
	return { operator: false, parts: cleaned.split(/\s+/u) };
}

function webDocuments(documents: readonly unknown[]): NogonHit[] {
	const hits: NogonHit[] = [];
	for (const raw of documents) {
		const record = asRecord(raw);
		if (record === undefined) continue;
		if (asNumber(record.type) !== DOC_TYPE_WEB) continue;
		const score = asNumber(record.score) ?? 0;
		const hit = toHit(record, score, undefined);
		if (hit !== undefined) hits.push(hit);
	}
	return hits;
}

function toHit(record: Record<string, unknown>, score: number, chunk: string | undefined): NogonHit | undefined {
	const url = asString(record.url);
	if (url === undefined || !/^https?:\/\//iu.test(url)) return undefined;
	const metadata = asRecord(record.metadata);
	const updated = asNumber(record.updated);
	const added = asNumber(record.added);
	const language = asString(record.language);
	return {
		url,
		domain: asString(record.domain) ?? hostOf(url),
		title: asString(record.title) ?? url,
		snippet: plainSnippet(chunk ?? asString(record.text) ?? ""),
		score,
		updatedAt: updated === undefined ? undefined : updated * 1000,
		addedAt: added === undefined ? undefined : added * 1000,
		language: language === undefined || language === "unknown" ? undefined : language,
		description: asString(metadata?.description),
	};
}

function hostOf(url: string): string {
	try {
		return new URL(url).hostname;
	} catch {
		return "unknown";
	}
}

export function plainSnippet(snippet: string): string {
	return snippet
		.replace(/<\/?mark>/giu, "")
		.replace(/&#(\d+);/gu, (_m, code: string) => String.fromCodePoint(Number(code)))
		.replace(/&#x([0-9a-f]+);/giu, (_m, code: string) => String.fromCodePoint(Number.parseInt(code, 16)))
		.replace(/&quot;/gu, '"')
		.replace(/&apos;/gu, "'")
		.replace(/&lt;/gu, "<")
		.replace(/&gt;/gu, ">")
		.replace(/&amp;/gu, "&")
		.trim();
}

export function pageId(url: string): string {
	return createHash("sha256").update(url).digest("hex").slice(0, 16);
}

export function isLoopback(hostname: string): boolean {
	const host = hostname.replace(/^\[|\]$/gu, "").toLowerCase();
	return host === "localhost" || host === "::1" || host === "127.0.0.1" || /^127\.\d+\.\d+\.\d+$/u.test(host);
}
