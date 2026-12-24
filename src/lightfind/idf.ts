import { removeQueryStopwords } from "../retrieval/stopwords.ts";
import type { LightFindEntry } from "./client.ts";

export const DEFAULT_LIGHTFIND_PREFETCH_TOP_K = 15;
export const DEFAULT_LIGHTFIND_PREFETCH_MAX_CHARS = 3_200;
export const DEFAULT_LIGHTFIND_IDF_MAX_TERMS = 32;
export const DEFAULT_LIGHTFIND_IDF_MAX_DF_RATIO = 0.5;

const MIN_CORPUS_FOR_DF_CAP = 20;
const WEIGHT_BASENAME_BOUNDARY = 1.5;
const WEIGHT_BASENAME_SUBSTRING = 1.0;

const IDENTIFIER_CODE = /[\p{L}\p{N}]+(?:[-_.][\p{L}\p{N}]+)+/gu;
const WORD_TOKEN = /[\p{L}\p{N}]+/gu;
const HAS_DIGIT = /\d/u;
const HAS_HANGUL = /\p{Script=Hangul}/u;
const HAS_CJK = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]/u;
const UPPERCASE_ACRONYM = /^[A-Z0-9]{2,}$/u;
const HAS_UPPER_ASCII = /[A-Z]/u;
const TITLE_CASE_WORD = /^[A-Z][\p{L}]+$/u;
const KOREAN_POSTPOSITIONS =
	/(?:에서는|으로는|에서도|부터는|까지는|에서의|으로서|으로써|이라는|이라고|에서|으로|부터|까지|이랑|하고|에게|한테|처럼|보다|마다|밖에|해야|하는|되는|했던|했는|인지|인가|은|는|을|를|의|에|과|와|도|만)$/u;
const KOREAN_NUMERIC_UNIT = /^(\d{2,4})(?:년|월|일|분기|호|차|권|페이지|쪽)$/u;

const FILE_DOMAIN_STOPWORDS: ReadonlySet<string> = new Set([
	"file",
	"files",
	"document",
	"documents",
	"doc",
	"docs",
	"folder",
	"folders",
	"directory",
	"path",
	"name",
	"names",
	"find",
	"locate",
	"search",
	"show",
	"tell",
	"list",
	"check",
	"read",
	"open",
	"give",
	"need",
	"needs",
	"require",
	"requires",
	"required",
	"must",
	"used",
	"using",
	"approves",
	"approve",
	"approval",
	"about",
	"from",
	"whether",
	"client",
	"asked",
	"explain",
	"explanation",
	"wondering",
	"confirm",
	"clarify",
	"understand",
	"draft",
	"language",
	"plain",
	"information",
	"company",
	"allowed",
	"permitted",
	"파일",
	"문서",
	"폴더",
	"경로",
	"이름",
	"목록",
	"자료",
	"내용",
	"확인",
	"누가",
	"누구",
	"어느",
	"무슨",
	"필요",
	"해야",
	"하는",
	"되는",
	"해서",
	"해줘",
	"주세요",
	"알려줘",
	"찾아줘",
	"보여줘",
]);

export interface LightFindIdfHit extends LightFindEntry {
	readonly score: number;
	readonly matched: readonly string[];
}

export interface PerTermLightFindResult {
	readonly term: string;
	readonly entries: readonly LightFindEntry[];
	readonly total: number | undefined;
}

function normalizeTerm(raw: string): string {
	return raw.normalize("NFKC").toLowerCase().trim();
}

function stripKoreanSuffix(token: string): string {
	const numericUnit = KOREAN_NUMERIC_UNIT.exec(token);
	if (numericUnit?.[1] !== undefined) return numericUnit[1];
	if (!HAS_HANGUL.test(token) || token.length < 3) return token;
	const stripped = token.replace(KOREAN_POSTPOSITIONS, "");
	return stripped.length >= 2 ? stripped : token;
}

function isUsableToken(token: string): boolean {
	if (token.length === 0) return false;
	if (FILE_DOMAIN_STOPWORDS.has(token)) return false;
	if (HAS_CJK.test(token)) return token.length >= 1;
	if (HAS_HANGUL.test(token)) return token.length >= 2;
	return token.length >= 2;
}

function termPriority(token: string, bonus: number): number {
	let score = Math.min(token.length, 10) + bonus;
	if (HAS_DIGIT.test(token) && /[\p{L}]/u.test(token)) score += 12;
	if (HAS_HANGUL.test(token) || HAS_CJK.test(token)) score += 4;
	return score;
}

export function extractLightFindIdfTerms(
	queries: readonly string[],
	maxTerms: number = DEFAULT_LIGHTFIND_IDF_MAX_TERMS,
): string[] {
	if (maxTerms <= 0) return [];
	const candidates = new Map<string, { readonly order: number; readonly priority: number }>();
	let order = 0;

	const record = (token: string, bonus: number): void => {
		if (!isUsableToken(token)) return;
		const priority = termPriority(token, bonus);
		const existing = candidates.get(token);
		if (existing === undefined) {
			candidates.set(token, { order, priority });
			order += 1;
		} else if (priority > existing.priority) {
			candidates.set(token, { order: existing.order, priority });
		}
	};

	for (const rawQuery of queries) {
		const nfkc = rawQuery.normalize("NFKC").trim();
		if (nfkc.length === 0) continue;

		for (const match of nfkc.matchAll(IDENTIFIER_CODE)) {
			const code = match[0];
			if (HAS_DIGIT.test(code) || code.includes("-")) {
				record(code.toLowerCase(), 25);
			}
		}

		const rawWords = [...nfkc.matchAll(WORD_TOKEN)].map((m, idx) => ({
			raw: m[0],
			stemmed: stripKoreanSuffix(m[0].toLowerCase()),
			idx,
		}));
		const kept = new Set(removeQueryStopwords(rawWords.map((w) => w.stemmed)));
		for (const { raw, stemmed, idx } of rawWords) {
			if (!kept.has(stemmed)) continue;
			let bonus = 0;
			if (UPPERCASE_ACRONYM.test(raw) && HAS_UPPER_ASCII.test(raw)) bonus += 30;
			else if (idx > 0 && TITLE_CASE_WORD.test(raw)) bonus += 20;
			record(stemmed, bonus);
		}
	}

	return [...candidates.entries()]
		.sort((a, b) => b[1].priority - a[1].priority || a[1].order - b[1].order)
		.slice(0, maxTerms)
		.map(([token]) => token);
}

function isTokenBoundaryChar(ch: string | undefined): boolean {
	if (ch === undefined) return true;
	return !/[\p{L}\p{N}]/u.test(ch);
}

function hasBoundaryMatch(haystack: string, needle: string): boolean {
	let start = 0;
	while (start < haystack.length) {
		const idx = haystack.indexOf(needle, start);
		if (idx === -1) return false;
		const before = idx > 0 ? haystack[idx - 1] : undefined;
		const after = idx + needle.length < haystack.length ? haystack[idx + needle.length] : undefined;
		if (isTokenBoundaryChar(before) && isTokenBoundaryChar(after)) return true;
		start = idx + 1;
	}
	return false;
}

export function fusePerTermLightFindHits(
	perTerm: readonly PerTermLightFindResult[],
	options?: {
		readonly limit?: number;
		readonly maxDfRatio?: number;
		readonly corpusFiles?: number;
	},
): LightFindIdfHit[] {
	const limit = options?.limit ?? DEFAULT_LIGHTFIND_PREFETCH_TOP_K;
	const maxDfRatio = options?.maxDfRatio ?? DEFAULT_LIGHTFIND_IDF_MAX_DF_RATIO;
	let inferredCorpus = options?.corpusFiles ?? 0;
	for (const item of perTerm) {
		const df = item.total ?? item.entries.length;
		if (df > inferredCorpus) inferredCorpus = df;
	}
	const n = Math.max(inferredCorpus, 1);

	const acc = new Map<
		string,
		{
			readonly entry: LightFindEntry;
			score: number;
			readonly matched: string[];
		}
	>();

	for (const item of perTerm) {
		const df = item.total ?? item.entries.length;
		if (df <= 0 || item.entries.length === 0) continue;
		if (inferredCorpus >= MIN_CORPUS_FOR_DF_CAP && df / n > maxDfRatio) continue;
		const idf = Math.log(1 + n / (df + 1));
		const termNorm = normalizeTerm(item.term);
		for (const entry of item.entries) {
			const nameNorm = normalizeTerm(entry.name);
			const weight = hasBoundaryMatch(nameNorm, termNorm) ? WEIGHT_BASENAME_BOUNDARY : WEIGHT_BASENAME_SUBSTRING;
			const contribution = idf * weight;
			const existing = acc.get(entry.path);
			if (existing === undefined) {
				acc.set(entry.path, { entry, score: contribution, matched: [item.term] });
			} else {
				existing.score += contribution;
				if (!existing.matched.includes(item.term)) existing.matched.push(item.term);
			}
		}
	}

	const hits: LightFindIdfHit[] = [...acc.values()].map(({ entry, score, matched }) => ({
		...entry,
		score: Math.round(score * 10_000) / 10_000,
		matched,
	}));

	hits.sort((a, b) => {
		if (b.score !== a.score) return b.score - a.score;
		if (b.matched.length !== a.matched.length) return b.matched.length - a.matched.length;
		const aMtime = a.dateModified === undefined ? 0 : Date.parse(a.dateModified);
		const bMtime = b.dateModified === undefined ? 0 : Date.parse(b.dateModified);
		if (bMtime !== aMtime) return bMtime - aMtime;
		return a.path.localeCompare(b.path);
	});

	return limit > 0 ? hits.slice(0, limit) : hits;
}

export function formatLightFindPrefetchSection(
	hits: readonly LightFindIdfHit[],
	options?: {
		readonly maxHits?: number;
		readonly maxChars?: number;
	},
): string {
	if (hits.length === 0) return "";
	const maxHits = options?.maxHits ?? DEFAULT_LIGHTFIND_PREFETCH_TOP_K;
	const maxChars = options?.maxChars ?? DEFAULT_LIGHTFIND_PREFETCH_MAX_CHARS;
	const header = "Matching file names (lightfind):";
	const lines: string[] = [header];
	let used = header.length;

	for (const [index, hit] of hits.slice(0, maxHits).entries()) {
		const matchedSuffix = hit.matched.length > 0 ? ` (matched: ${hit.matched.join(", ")})` : "";
		const line = `${index + 1}. ${hit.path}${matchedSuffix}`;
		if (used + 1 + line.length > maxChars) break;
		lines.push(line);
		used += 1 + line.length;
	}

	return lines.length > 1 ? lines.join("\n") : "";
}
