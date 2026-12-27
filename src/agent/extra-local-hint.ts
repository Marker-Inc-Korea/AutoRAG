import { basename } from "node:path";
import type { LightFindSearchRequest, LightFindSearchResult } from "../lightfind/index.ts";
import type { RetrievalResult } from "../retrieval/types.ts";

export interface ExtraLocalHintHit {
	readonly path: string;
	readonly dateModified?: string;
}

export interface ExtraLocalHintOptions {
	readonly query: string;
	readonly searchLightfind?: (request: LightFindSearchRequest) => Promise<LightFindSearchResult>;
	readonly peekBm25?: (query: string, topK: number, signal?: AbortSignal) => Promise<readonly RetrievalResult[]>;
	readonly timeoutMs?: number;
	readonly maxHints?: number;
	readonly signal?: AbortSignal;
}

const DEFAULT_TIMEOUT_MS = 400;
const DEFAULT_MAX_HINTS = 5;
const MAX_KEYWORDS = 4;

const STOPWORDS = new Set([
	"about",
	"after",
	"again",
	"also",
	"always",
	"another",
	"around",
	"because",
	"before",
	"being",
	"between",
	"could",
	"does",
	"doing",
	"done",
	"during",
	"each",
	"either",
	"every",
	"explain",
	"find",
	"first",
	"from",
	"give",
	"good",
	"have",
	"hello",
	"help",
	"here",
	"into",
	"just",
	"know",
	"like",
	"list",
	"look",
	"make",
	"many",
	"might",
	"more",
	"most",
	"much",
	"must",
	"need",
	"never",
	"only",
	"other",
	"over",
	"please",
	"really",
	"same",
	"should",
	"show",
	"some",
	"start",
	"started",
	"still",
	"such",
	"tell",
	"than",
	"thank",
	"thanks",
	"that",
	"their",
	"them",
	"then",
	"there",
	"these",
	"they",
	"thing",
	"things",
	"think",
	"thinking",
	"this",
	"those",
	"through",
	"time",
	"today",
	"under",
	"usually",
	"very",
	"want",
	"well",
	"were",
	"what",
	"when",
	"where",
	"which",
	"while",
	"will",
	"with",
	"without",
	"would",
	"write",
	"your",
	"안녕",
	"설명",
	"알려줘",
	"해줘",
	"무엇",
	"어떻게",
	"관련",
	"대한",
	"에서",
	"으로",
]);

export function extractLocalHintKeywords(query: string): string[] {
	const rawTokens = query.match(/[\p{L}\p{N}][\p{L}\p{N}_-]*/gu) ?? [];
	const seen = new Set<string>();
	const scored: Array<{ readonly token: string; readonly priority: number }> = [];

	for (const raw of rawTokens) {
		const lower = raw.toLowerCase();
		const hasNonAscii = /[^\x00-\x7f]/u.test(raw);
		const minLen = hasNonAscii ? 2 : 4;
		if (lower.length < minLen || STOPWORDS.has(lower) || seen.has(lower)) continue;
		seen.add(lower);
		const isProperOrCode =
			(!hasNonAscii && /[A-Z]/u.test(raw.slice(0, 1)) && raw !== raw.toUpperCase()) ||
			/\d/u.test(raw) ||
			raw.includes("_") ||
			raw.includes("-");
		scored.push({ token: raw, priority: (isProperOrCode ? 10 : 0) + Math.min(raw.length, 16) });
	}

	scored.sort((a, b) => b.priority - a.priority);
	return scored.slice(0, MAX_KEYWORDS).map((entry) => entry.token);
}

export function buildExtraLocalHint(hits: readonly ExtraLocalHintHit[]): string | undefined {
	if (hits.length === 0) return undefined;
	const lines = hits.map((hit) =>
		hit.dateModified !== undefined ? `- ${hit.path} (modified=${hit.dateModified})` : `- ${hit.path}`,
	);
	return (
		`Potentially relevant local files were detected in the user's folders (check them with \`read\`/\`grep\`/\`search_all_documents\` if they bear on this question before relying only on general knowledge):\n` +
		lines.join("\n")
	);
}

function formatDateMs(value: unknown): string | undefined {
	if (typeof value !== "number" || !Number.isFinite(value)) return undefined;
	return new Date(value).toISOString().slice(0, 10);
}

function matchesAnyKeyword(text: string, keywordsLower: readonly string[]): boolean {
	const hay = text.toLowerCase();
	return keywordsLower.some((keyword) => hay.includes(keyword));
}

export async function probeExtraLocalHints(options: ExtraLocalHintOptions): Promise<string | undefined> {
	const keywords = extractLocalHintKeywords(options.query);
	if (keywords.length === 0) return undefined;
	const keywordsLower = keywords.map((keyword) => keyword.toLowerCase());
	const maxHints = options.maxHints ?? DEFAULT_MAX_HINTS;
	const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;

	const controller = new AbortController();
	const onExternalAbort = (): void => controller.abort(options.signal?.reason);
	if (options.signal?.aborted) return undefined;
	options.signal?.addEventListener("abort", onExternalAbort, { once: true });
	const timer = setTimeout(() => controller.abort(), timeoutMs);

	const hitsByPath = new Map<string, ExtraLocalHintHit>();
	const recordHit = (path: string, dateModified?: string): void => {
		if (hitsByPath.size >= maxHints || hitsByPath.has(path)) return;
		hitsByPath.set(path, { path, ...(dateModified !== undefined ? { dateModified } : {}) });
	};

	try {
		const tasks: Array<Promise<void>> = [];

		if (options.searchLightfind !== undefined) {
			for (const keyword of keywords.slice(0, 3)) {
				tasks.push(
					options
						.searchLightfind({ query: keyword, kind: "files", maxResults: 3 })
						.then((result) => {
							if (!result.ok || result.backend === "walk") return;
							for (const entry of result.results) {
								if (!matchesAnyKeyword(basename(entry.path), keywordsLower)) continue;
								recordHit(entry.path, entry.dateModified?.slice(0, 10));
							}
						})
						.catch(() => {}),
				);
			}
		}

		if (options.peekBm25 !== undefined) {
			tasks.push(
				options
					.peekBm25(options.query, maxHints, controller.signal)
					.then((results) => {
						for (const result of results) {
							const haystack = `${basename(result.source)} ${result.content.slice(0, 500)}`;
							if (!matchesAnyKeyword(haystack, keywordsLower)) continue;
							recordHit(result.source, formatDateMs(result.metadata.sourceMtimeMs));
						}
					})
					.catch(() => {}),
			);
		}

		if (tasks.length === 0) return undefined;
		await Promise.race([
			Promise.all(tasks),
			new Promise<void>((resolve) => {
				controller.signal.addEventListener("abort", () => resolve(), { once: true });
			}),
		]);
		return buildExtraLocalHint([...hitsByPath.values()]);
	} finally {
		clearTimeout(timer);
		options.signal?.removeEventListener("abort", onExternalAbort);
	}
}
