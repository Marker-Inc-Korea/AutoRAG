import { basename, extname } from "node:path";
import { tokenize } from "./bm25.ts";
import { removeQueryStopwords } from "./stopwords.ts";
import type { RetrievalResult } from "./types.ts";

export type IBPackCompressionMode = "off" | "grep" | "retrieval" | "unified";
export type IBPackMetadataMode = "full" | "mdpt" | "handle";

export interface IBPackOptions {
	readonly mode: IBPackCompressionMode;
	readonly metadataMode?: IBPackMetadataMode;
	readonly grepBudgetTokens?: number;
	readonly grepTriggerMatches?: number;
	readonly grepScanLimit?: number;
	readonly grepPivotDocs?: number;
	readonly grepPivotEnabled?: boolean;
	readonly retrievalBudgetTokens?: number;
	readonly retrievalTriggerTokens?: number;
	readonly coreMaxRatio?: number;
	readonly coreMinRatio?: number;
	readonly coreMaxChunks?: number;
	readonly scoreKneeRatio?: number;
	readonly emitStubs?: boolean;
}

export interface IBPackGrepInputHit {
	readonly mirrorPath: string;
	readonly sourcePath: string;
	readonly lineNumber: number;
	readonly text: string;
	readonly isMatch: boolean;
}

export interface IBPackGrepSelectedBlock {
	readonly mirrorPath: string;
	readonly sourcePath: string;
	readonly lineStart: number;
	readonly lineEnd: number;
	readonly snippet: string;
	readonly score: number;
	readonly foldedCount: number;
	readonly pivoted: boolean;
}

export interface IBPackGrepStats {
	readonly rawMatches: number;
	readonly rawFiles: number;
	readonly selectedBlocks: number;
	readonly selectedFiles: number;
	readonly foldedDuplicates: number;
	readonly rawTokensEstimate: number;
	readonly compressedTokensEstimate: number;
	readonly compressionRatio: number;
	readonly cpuMs: number;
	readonly pivoted: boolean;
}

export interface IBPackGrepCompressionResult {
	readonly blocks: readonly IBPackGrepSelectedBlock[];
	readonly mdptTags: ReadonlyMap<string, string>;
	readonly bucketSketch: string | undefined;
	readonly stats: IBPackGrepStats;
}

export interface IBPackRetrievalItem {
	readonly index: number;
	readonly evidenceId: string;
	readonly result: RetrievalResult;
	readonly content: string;
	readonly tier: "core" | "tail" | "stub";
	readonly compressed: boolean;
}

export interface IBPackRetrievalStats {
	readonly inputCount: number;
	readonly outputCount: number;
	readonly coreCount: number;
	readonly tailCount: number;
	readonly stubCount: number;
	readonly foldedDuplicates: number;
	readonly entropyNorm: number;
	readonly effectiveRank: number;
	readonly rawTokensEstimate: number;
	readonly compressedTokensEstimate: number;
	readonly compressionRatio: number;
	readonly cpuMs: number;
}

export interface IBPackRetrievalCompressionResult {
	readonly items: readonly IBPackRetrievalItem[];
	readonly mdptTags: ReadonlyMap<string, string>;
	readonly stats: IBPackRetrievalStats;
}

export const DEFAULT_GREP_BUDGET_TOKENS = 1_400;
export const DEFAULT_GREP_TRIGGER_MATCHES = 24;
export const DEFAULT_GREP_SCAN_LIMIT = 4_000;
export const DEFAULT_GREP_PIVOT_DOCS = 10;
export const DEFAULT_RETRIEVAL_BUDGET_TOKENS = 2_200;
export const DEFAULT_RETRIEVAL_TRIGGER_TOKENS = 2_600;

const HEX_OR_UUID = /^(?:dsid_[0-9a-f]{8,}|ch-[a-z0-9-]+-[0-9a-f]{4,}|[0-9a-f]{8,}|doc_\d+)$/iu;
const NUM_UNIT =
	/\b\d+(?:[.,]\d+)?(?:\s*(?:%|ms|s|sec|seconds|min|minutes|hrs?|hours|days|weeks|months|years|million|billion|thousand|usd|krw|sgd|eur|gb|mb|kb|tb|k|m|b))?\b/iu;
const CAP_ENTITY = /\b[A-Z][a-zA-Z0-9]{2,}\b/u;
const SENT_SPLIT = /(?<=[.!?。！？])\s+(?=[\p{L}\p{N}"'(])/u;
const LIST_LINE = /^\s*(?:[-*•+]|\d+[.)]|\|)\s+/u;
const ANAPHORA_START =
	/^(?:he|she|it|they|this|that|these|those|his|her|its|their|however|therefore|thus|moreover|furthermore|additionally|meanwhile|instead|also|still|yet|but|accordingly|in addition|as a result|그러나|하지만|따라서|또한|이는|그것은|해당)\b/iu;

const NUMERIC_QUERY_HINTS = new Set([
	"how",
	"many",
	"much",
	"long",
	"threshold",
	"percent",
	"percentage",
	"percentages",
	"weight",
	"rate",
	"latency",
	"time",
	"days",
	"minutes",
	"hours",
	"date",
	"when",
	"number",
	"count",
	"maximum",
	"minimum",
	"cost",
	"price",
	"budget",
	"limit",
	"total",
	"sum",
	"average",
	"ratio",
	"score",
	"amount",
	"fee",
	"salary",
	"revenue",
	"얼마",
	"몇",
	"언제",
	"비율",
	"합계",
	"평균",
]);

const ENTITY_QUERY_HINTS = new Set([
	"who",
	"whom",
	"whose",
	"which",
	"company",
	"companies",
	"vendor",
	"person",
	"individual",
	"team",
	"owner",
	"author",
	"customer",
	"customers",
	"organization",
	"product",
	"tool",
	"service",
	"name",
	"names",
	"누구",
	"어디",
	"회사",
	"이름",
]);

export function estimateIBPackTokens(text: string): number {
	return Math.max(1, Math.ceil(text.length / 4));
}

export function isGrepCompressionEnabled(options: IBPackOptions | undefined): boolean {
	return options !== undefined && (options.mode === "grep" || options.mode === "unified");
}

export function isRetrievalCompressionEnabled(options: IBPackOptions | undefined): boolean {
	return options !== undefined && (options.mode === "retrieval" || options.mode === "unified");
}

function popcount32(x: number): number {
	let v = x >>> 0;
	v = v - ((v >>> 1) & 0x55555555);
	v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
	return (((v + (v >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

function simhash64(text: string): readonly [number, number] {
	const v = new Int16Array(64);
	const tokens = tokenize(text);
	if (tokens.length === 0) return [0, 0];
	for (let i = 0; i < tokens.length; i++) {
		const token = tokens[i]!;
		let h1 = 0x811c9dc5;
		let h2 = 0x9e3779b9;
		for (let j = 0; j < token.length; j++) {
			const c = token.charCodeAt(j);
			h1 = Math.imul(h1 ^ c, 0x01000193);
			h2 = Math.imul(h2 ^ (c + 31), 0x85ebca6b);
		}
		for (let b = 0; b < 32; b++) {
			v[b] = v[b]! + ((h1 >>> b) & 1 ? 1 : -1);
			v[32 + b] = v[32 + b]! + ((h2 >>> b) & 1 ? 1 : -1);
		}
	}
	let lo = 0;
	let hi = 0;
	for (let b = 0; b < 32; b++) {
		if (v[b]! > 0) lo |= 1 << b;
		if (v[32 + b]! > 0) hi |= 1 << b;
	}
	return [lo >>> 0, hi >>> 0];
}

function simhashSimilarity(a: readonly [number, number], b: readonly [number, number]): number {
	const dist = popcount32(a[0] ^ b[0]) + popcount32(a[1] ^ b[1]);
	return 1 - dist / 64;
}

function escapeRegExp(literal: string): string {
	return literal.replace(/[.*+?^${}()|[\]\\]/gu, "\\$&");
}

function extractQueryTerms(query: string): string[] {
	const raw = tokenize(query).filter((t) => t.length >= 2);
	const filtered = removeQueryStopwords(raw);
	const seen = new Set<string>();
	const out: string[] = [];
	for (const t of filtered) {
		if (seen.has(t)) continue;
		seen.add(t);
		out.push(t);
		if (out.length >= 30) break;
	}
	return out;
}

function extractPathSemanticTokens(filePath: string): string[] {
	const segments = filePath.replace(/\\/gu, "/").split("/").filter(Boolean);
	const tail = segments.slice(-4);
	const out: string[] = [];
	for (const seg of tail) {
		const ext = extname(seg);
		const stem = ext.length > 0 && ext.length <= 6 ? seg.slice(0, -ext.length) : seg;
		for (const part of stem.split(/[._\-\s()[\]]+/u)) {
			const lower = part.toLowerCase();
			if (lower.length < 2) continue;
			if (HEX_OR_UUID.test(lower)) continue;
			if (lower === "md" || lower === "txt" || lower === "fullset" || lower === "corpus" || lower === "files") {
				continue;
			}
			out.push(lower);
		}
	}
	return out;
}

export function formatDiscriminatingPathTags(paths: readonly string[]): Map<string, string> {
	const unique = [...new Set(paths)];
	const out = new Map<string, string>();
	if (unique.length === 0) return out;
	if (unique.length === 1) {
		const only = unique[0]!;
		const base = basename(only);
		out.set(only, base.length <= 36 ? base : `${base.slice(0, 33)}…`);
		return out;
	}

	const splitPaths = unique.map((p) => p.replace(/\\/gu, "/").split("/").filter(Boolean));
	let commonPrefixLen = 0;
	const minLen = Math.min(...splitPaths.map((s) => s.length));
	while (commonPrefixLen < minLen - 1) {
		const cand = splitPaths[0]![commonPrefixLen];
		if (splitPaths.every((s) => s[commonPrefixLen] === cand)) {
			commonPrefixLen++;
		} else {
			break;
		}
	}

	const df = new Map<string, number>();
	const tokenLists = new Map<string, string[]>();
	for (let i = 0; i < unique.length; i++) {
		const p = unique[i]!;
		const relSegments = splitPaths[i]!.slice(commonPrefixLen);
		const relStr = relSegments.join("/");
		const toks = extractPathSemanticTokens(relStr);
		tokenLists.set(p, toks);
		for (const t of new Set(toks)) {
			df.set(t, (df.get(t) ?? 0) + 1);
		}
	}

	const n = unique.length;
	for (let i = 0; i < unique.length; i++) {
		const p = unique[i]!;
		const relSegments = splitPaths[i]!.slice(commonPrefixLen);
		const base = relSegments[relSegments.length - 1] ?? basename(p);
		if (base.length <= 42) {
			const parent = relSegments.length >= 2 ? relSegments[relSegments.length - 2] : undefined;
			const tag = parent !== undefined && parent.length <= 22 ? `${parent}/${base}` : base;
			out.set(p, tag);
			continue;
		}
		const toks = tokenLists.get(p) ?? [];
		const seen = new Set<string>();
		const scored: { ent: number; tok: string }[] = [];
		for (const tok of toks) {
			if (seen.has(tok)) continue;
			seen.add(tok);
			const freq = df.get(tok) ?? 1;
			if (n > 2 && freq === n) continue;
			scored.push({ ent: Math.log(1 + n / (freq + 0.5)), tok });
		}
		scored.sort((a, b) => b.ent - a.ent || a.tok.length - b.tok.length);
		const chosen = scored.slice(0, 4).map((s) => s.tok);
		const ext = extname(base);
		const compact = chosen.length > 0 ? `${chosen.join("/")}${ext}` : `${base.slice(0, 34)}…`;
		out.set(p, compact);
	}
	return out;
}

function elasticClauseTrim(line: string, pattern: string, querySet: ReadonlySet<string>, maxChars = 240): string {
	const clean = line.replace(/\s+/gu, " ").trim();
	if (clean.length <= maxChars) return clean;
	const lower = clean.toLowerCase();
	const patLower = pattern.toLowerCase();
	const anchors: { start: number; end: number; weight: number }[] = [];
	if (patLower.length >= 2) {
		let idx = lower.indexOf(patLower);
		while (idx !== -1 && anchors.length < 4) {
			anchors.push({ start: idx, end: idx + patLower.length, weight: 2.2 });
			idx = lower.indexOf(patLower, idx + patLower.length);
		}
	}
	for (const term of querySet) {
		if (term.length < 2) continue;
		const idx = lower.indexOf(term);
		if (idx !== -1) anchors.push({ start: idx, end: idx + term.length, weight: 1.5 });
	}
	if (anchors.length === 0) return `${clean.slice(0, maxChars - 1)}…`;
	let bestStart = 0;
	let bestScore = -1;
	for (let start = 0; start <= clean.length - maxChars; start += 28) {
		const end = start + maxChars;
		let sc = 0;
		for (const a of anchors) {
			if (a.start < end && a.end > start) sc += a.weight;
		}
		if (sc > bestScore) {
			bestScore = sc;
			bestStart = start;
		}
	}
	const end = Math.min(clean.length, bestStart + maxChars);
	const prefix = bestStart > 0 ? "…" : "";
	const suffix = end < clean.length ? "…" : "";
	return `${prefix}${clean.slice(bestStart, end).trim()}${suffix}`;
}

export function splitStructuredMicroBlocks(text: string): { text: string; lineStart: number; lineEnd: number }[] {
	const lines = text.split(/\r?\n/u);
	const blocks: { text: string; lineStart: number; lineEnd: number }[] = [];
	let buf: string[] = [];
	let bufType: "list" | "prose" | undefined;
	let startLine = 1;
	let lastLine = 1;

	const flush = (): void => {
		if (buf.length === 0) return;
		const joined = buf.join("\n").trim();
		const bStart = startLine;
		const bEnd = lastLine;
		buf = [];
		bufType = undefined;
		if (joined.length === 0) return;
		if (joined.length <= 340) {
			blocks.push({ text: joined, lineStart: bStart, lineEnd: bEnd });
			return;
		}
		const sents = joined
			.split(SENT_SPLIT)
			.map((s) => s.trim())
			.filter((s) => s.length > 0);
		if (sents.length <= 1) {
			for (let pos = 0; pos < joined.length; pos += 280) {
				const slice = joined.slice(pos, pos + 280).trim();
				if (slice.length > 0) blocks.push({ text: slice, lineStart: bStart, lineEnd: bEnd });
			}
			return;
		}
		let cur = "";
		for (const s of sents) {
			if (cur.length === 0) {
				cur = s;
			} else if (cur.length + s.length + 1 <= 280) {
				cur = `${cur} ${s}`;
			} else {
				blocks.push({ text: cur, lineStart: bStart, lineEnd: bEnd });
				cur = s;
			}
		}
		if (cur.length > 0) blocks.push({ text: cur, lineStart: bStart, lineEnd: bEnd });
	};

	for (let i = 0; i < lines.length; i++) {
		const raw = lines[i]!;
		const lineNo = i + 1;
		const trimmed = raw.trim();
		if (trimmed.length === 0) {
			flush();
			continue;
		}
		const isList =
			LIST_LINE.test(raw) || (trimmed.includes(":") && trimmed.indexOf(":") < 48 && trimmed.length < 120);
		const isHeading = trimmed.startsWith("#") || trimmed.endsWith(":");
		if (isHeading) {
			flush();
			buf = [trimmed];
			bufType = "list";
			startLine = lineNo;
			lastLine = lineNo;
			continue;
		}
		if (isList) {
			if (bufType === "prose") flush();
			if (buf.length === 0) startLine = lineNo;
			bufType = "list";
			buf.push(trimmed);
			lastLine = lineNo;
			if (buf.reduce((sum, x) => sum + x.length, 0) >= 340) flush();
			continue;
		}
		if (bufType === "list") {
			if (buf.length === 1 && (buf[0]!.startsWith("#") || buf[0]!.endsWith(":"))) {
				buf.push(trimmed);
				lastLine = lineNo;
				if (buf.reduce((sum, x) => sum + x.length, 0) >= 340) flush();
				continue;
			}
			flush();
		}
		if (buf.length === 0) startLine = lineNo;
		bufType = "prose";
		buf.push(trimmed);
		lastLine = lineNo;
	}
	flush();
	return blocks.length > 0
		? blocks
		: [{ text: text.trim().slice(0, 340), lineStart: 1, lineEnd: Math.max(1, lines.length) }];
}

function buildQueryRegex(terms: readonly string[]): RegExp | undefined {
	if (terms.length === 0) return undefined;
	return new RegExp(`(?:${terms.map(escapeRegExp).join("|")})`, "giu");
}

function scanMaskAndPositions(
	text: string,
	queryRe: RegExp | undefined,
	termIndex: ReadonlyMap<string, number>,
): { mask: number; positions: { pos: number; ti: number }[] } {
	if (queryRe === undefined) return { mask: 0, positions: [] };
	queryRe.lastIndex = 0;
	let mask = 0;
	const positions: { pos: number; ti: number }[] = [];
	for (let match = queryRe.exec(text); match !== null; match = queryRe.exec(text)) {
		const ti = termIndex.get(match[0].toLowerCase());
		if (ti !== undefined) {
			mask |= 1 << ti;
			if (positions.length < 14) positions.push({ pos: match.index, ti });
		}
		if (match[0].length === 0) queryRe.lastIndex++;
	}
	return { mask, positions };
}

function proximityScore(mask: number, positions: readonly { pos: number; ti: number }[]): number {
	const distinct = popcount32(mask);
	if (distinct < 2 || positions.length < 2) return 0;
	let minSpan = Number.MAX_SAFE_INTEGER;
	for (let i = 0; i < positions.length - 1; i++) {
		const a = positions[i]!;
		const b = positions[i + 1]!;
		if (a.ti !== b.ti) {
			const span = Math.max(1, Math.floor((b.pos - a.pos) / 5));
			if (span < minSpan) minSpan = span;
		}
	}
	if (minSpan === Number.MAX_SAFE_INTEGER) return 0;
	return distinct ** 1.25 / Math.log2(2 + minSpan);
}

interface SubmodularCandidate {
	readonly id: number;
	readonly docId: string;
	readonly score: number;
	readonly mask: number;
	readonly cost: number;
	readonly simhash: readonly [number, number];
	readonly rankPrior: number;
	readonly blockOrder?: number;
	readonly chunkIndex?: number;
}

function selectSubmodularKnapsack(
	candidates: readonly SubmodularCandidate[],
	cidf: Float64Array,
	budgetTokens: number,
	params: {
		readonly gamma: number;
		readonly costFloor: number;
		readonly docDecay: number;
		readonly aspectWeight: number;
		readonly relGateRatio: number;
		readonly simDedup: number;
		readonly entropyNorm: number;
	},
): { selectedIndices: number[]; foldedCounts: number[] } {
	const n = candidates.length;
	if (n === 0 || budgetTokens <= 0) return { selectedIndices: [], foldedCounts: [] };

	let maxScore = 0.05;
	for (const c of candidates) {
		if (c.score > maxScore) maxScore = c.score;
	}
	const relFloor = maxScore * params.relGateRatio;

	const used = new Uint8Array(n);
	const bestSim = new Float64Array(n);
	const bestDupSlot = new Int32Array(n).fill(-1);
	const termCov = new Int32Array(cidf.length);
	const docCnt = new Map<string, number>();
	const chosenBlockKeys = new Set<string>();
	const selectedIndices: number[] = [];
	const foldedCounts: number[] = [];
	let usedTokens = 0;

	while (usedTokens < budgetTokens) {
		let bestI = -1;
		let bestVal = -1;
		for (let i = 0; i < n; i++) {
			if (used[i]) continue;
			const c = candidates[i]!;
			if (usedTokens + c.cost > budgetTokens) continue;
			if (bestSim[i]! >= params.simDedup) {
				used[i] = 1;
				const slot = bestDupSlot[i]!;
				if (slot >= 0) foldedCounts[slot] = (foldedCounts[slot] ?? 0) + 1;
				continue;
			}
			let ag = 0;
			let tmp = c.mask;
			while (tmp !== 0) {
				const lsb = tmp & -tmp;
				const ti = 31 - Math.clz32(lsb);
				const prev = termCov[ti] ?? 0;
				ag += (cidf[ti] ?? 1) * (Math.log1p(prev + 1) - Math.log1p(prev));
				tmp ^= lsb;
			}
			const dc = docCnt.get(c.docId) ?? 0;
			const docPen = 1 / (1 + params.docDecay * dc);
			const novDoc = dc === 0 && c.score >= relFloor ? 1 + 0.35 * params.entropyNorm : 1;
			let adjBonus = 1;
			if (c.chunkIndex !== undefined && c.blockOrder !== undefined) {
				if (
					chosenBlockKeys.has(`${c.chunkIndex}:${c.blockOrder - 1}`) ||
					chosenBlockKeys.has(`${c.chunkIndex}:${c.blockOrder + 1}`)
				) {
					adjBonus = 1.18;
				}
			}
			const gain =
				(params.aspectWeight * ag +
					1.1 * Math.max(0.05, c.score) * docPen * adjBonus * novDoc +
					0.45 * c.rankPrior * docPen) *
				Math.max(0.05, 1 - 0.85 * bestSim[i]!);
			const val = gain / Math.max(params.costFloor, c.cost) ** params.gamma;
			if (val > bestVal) {
				bestVal = val;
				bestI = i;
			}
		}
		if (bestI === -1) break;
		used[bestI] = 1;
		const win = candidates[bestI]!;
		usedTokens += win.cost;
		let tmp = win.mask;
		while (tmp !== 0) {
			const lsb = tmp & -tmp;
			const ti = 31 - Math.clz32(lsb);
			termCov[ti] = (termCov[ti] ?? 0) + 1;
			tmp ^= lsb;
		}
		docCnt.set(win.docId, (docCnt.get(win.docId) ?? 0) + 1);
		if (win.chunkIndex !== undefined && win.blockOrder !== undefined) {
			chosenBlockKeys.add(`${win.chunkIndex}:${win.blockOrder}`);
		}
		const winSlot = selectedIndices.length;
		selectedIndices.push(bestI);
		foldedCounts.push(0);

		for (let i = 0; i < n; i++) {
			if (used[i]) continue;
			const sim = simhashSimilarity(candidates[i]!.simhash, win.simhash);
			const sameDoc = candidates[i]!.docId === win.docId;
			const effSim = sameDoc ? sim : sim >= 0.96 ? sim : Math.min(sim, params.simDedup - 0.05);
			if (effSim > bestSim[i]!) {
				bestSim[i] = effSim;
				bestDupSlot[i] = winSlot;
			}
		}
	}

	return { selectedIndices, foldedCounts };
}

function buildBucketSketch(
	allSources: readonly string[],
	shownSources: ReadonlySet<string>,
	totalMatches: number,
	shownMatches: number,
): string | undefined {
	if (totalMatches <= shownMatches) return undefined;
	const bucketCounts = new Map<string, number>();
	for (const source of allSources) {
		if (shownSources.has(source)) continue;
		const parts = source.replace(/\\/gu, "/").split("/").filter(Boolean);
		const bucket = parts.length >= 2 ? parts[parts.length - 2]! : (parts[0] ?? "root");
		bucketCounts.set(bucket, (bucketCounts.get(bucket) ?? 0) + 1);
	}
	const topBuckets = [...bucketCounts.entries()]
		.sort((a, b) => b[1] - a[1])
		.slice(0, 5)
		.map(([k, v]) => `${k}:${v}`);
	const remaining = Math.max(0, totalMatches - shownMatches);
	const bucketPart = topBuckets.length > 0 ? ` across ${bucketCounts.size} groups (${topBuckets.join(", ")})` : "";
	return `[+${remaining} more matches${bucketPart}; pass a handle like read(path="e1") to inspect full file path & surrounding context, or narrow path/pattern]`;
}

export function compressGrepHits(
	hits: readonly IBPackGrepInputHit[],
	params: {
		readonly pattern: string;
		readonly query?: string;
		readonly options: IBPackOptions;
		readonly readMirrorText?: (mirrorPath: string) => string | undefined;
	},
): IBPackGrepCompressionResult {
	const t0 = performance.now();
	const budgetTokens = params.options.grepBudgetTokens ?? DEFAULT_GREP_BUDGET_TOKENS;
	const metadataMode = params.options.metadataMode ?? "mdpt";
	const pivotDocs = params.options.grepPivotDocs ?? DEFAULT_GREP_PIVOT_DOCS;
	const pivotEnabled = params.options.grepPivotEnabled !== false && params.readMirrorText !== undefined;

	const matchHits = hits.filter((h) => h.isMatch);
	const effectiveHits = matchHits.length > 0 ? matchHits : hits;
	const rawTokensEstimate = effectiveHits
		.slice(0, 100)
		.reduce(
			(sum, h) => sum + estimateIBPackTokens(`[e1] ${h.sourcePath} L${h.lineNumber}: ${h.text.slice(0, 500)}`),
			0,
		);

	const effectiveQuery =
		params.query !== undefined && params.query.trim().length > 0
			? `${params.query} ${params.pattern}`
			: params.pattern;
	const qTerms = extractQueryTerms(effectiveQuery);
	const qIndex = new Map(qTerms.map((t, i) => [t, i]));
	const qSet = new Set(qTerms);
	const qRe = buildQueryRegex(qTerms);
	const allQueryTokens = new Set(tokenize(effectiveQuery));
	const wantsNum = [...allQueryTokens].some((t) => NUMERIC_QUERY_HINTS.has(t));
	const wantsEnt = [...allQueryTokens].some((t) => ENTITY_QUERY_HINTS.has(t));

	const mTotal = effectiveHits.length;
	const lineMasks = new Int32Array(mTotal);
	const linePositions: { pos: number; ti: number }[][] = new Array(mTotal);
	const termDf = new Int32Array(qTerms.length);
	const docIndices = new Map<string, number[]>();
	const docMirror = new Map<string, string>();

	for (let i = 0; i < mTotal; i++) {
		const h = effectiveHits[i]!;
		const list = docIndices.get(h.sourcePath);
		if (list !== undefined) list.push(i);
		else {
			docIndices.set(h.sourcePath, [i]);
			docMirror.set(h.sourcePath, h.mirrorPath);
		}
		const scanned = scanMaskAndPositions(h.text, qRe, qIndex);
		lineMasks[i] = scanned.mask;
		linePositions[i] = scanned.positions;
		let tmp = scanned.mask;
		while (tmp !== 0) {
			const lsb = tmp & -tmp;
			const ti = 31 - Math.clz32(lsb);
			termDf[ti] = (termDf[ti] ?? 0) + 1;
			tmp ^= lsb;
		}
	}

	const cidf = new Float64Array(qTerms.length);
	for (let ti = 0; ti < qTerms.length; ti++) {
		const df = termDf[ti] ?? 0;
		cidf[ti] = Math.log(1 + (mTotal - df + 0.5) / (df + 0.5));
	}

	const nDocs = docIndices.size;
	const docPathMask = new Map<string, number>();
	const pathDf = new Int32Array(qTerms.length);
	for (const sourcePath of docIndices.keys()) {
		let pMask = 0;
		for (const pt of extractPathSemanticTokens(sourcePath)) {
			const ti = qIndex.get(pt);
			if (ti !== undefined) pMask |= 1 << ti;
		}
		docPathMask.set(sourcePath, pMask);
		let tmp = pMask;
		while (tmp !== 0) {
			const lsb = tmp & -tmp;
			const ti = 31 - Math.clz32(lsb);
			pathDf[ti] = (pathDf[ti] ?? 0) + 1;
			tmp ^= lsb;
		}
	}
	const pidf = new Float64Array(qTerms.length);
	for (let ti = 0; ti < qTerms.length; ti++) {
		const df = pathDf[ti] ?? 0;
		pidf[ti] = Math.log(1 + (nDocs - df + 0.5) / (df + 0.5));
	}

	const docPrior = new Map<string, number>();
	const docUnionMask = new Map<string, number>();
	for (const [sourcePath, idxs] of docIndices) {
		const pm = docPathMask.get(sourcePath) ?? 0;
		let pathScore = 0;
		let tmp = pm;
		while (tmp !== 0) {
			const lsb = tmp & -tmp;
			pathScore += pidf[31 - Math.clz32(lsb)] ?? 1;
			tmp ^= lsb;
		}
		let dm = 0;
		for (const idx of idxs) dm |= lineMasks[idx] ?? 0;
		docUnionMask.set(sourcePath, dm | pm);
		let coScore = 0;
		tmp = dm;
		while (tmp !== 0) {
			const lsb = tmp & -tmp;
			coScore += cidf[31 - Math.clz32(lsb)] ?? 1;
			tmp ^= lsb;
		}
		docPrior.set(sourcePath, 1.65 * pathScore + 0.6 * coScore + 0.14 * Math.log1p(idxs.length));
	}

	interface ScoredLine {
		readonly hit: IBPackGrepInputHit;
		readonly score: number;
		readonly mask: number;
	}
	const scoredLines: ScoredLine[] = [];
	for (let i = 0; i < mTotal; i++) {
		const h = effectiveHits[i]!;
		const lm = lineMasks[i] ?? 0;
		let sc = 0;
		let tmp = lm;
		while (tmp !== 0) {
			const lsb = tmp & -tmp;
			sc += cidf[31 - Math.clz32(lsb)] ?? 1;
			tmp ^= lsb;
		}
		const prox = proximityScore(lm, linePositions[i] ?? []);
		let surp = 0;
		if (wantsNum && NUM_UNIT.test(h.text)) surp += 1.3;
		if (wantsEnt && CAP_ENTITY.test(h.text)) surp += 0.65;
		const total = sc + 1.15 * prox + 0.8 * (docPrior.get(h.sourcePath) ?? 0) + surp;
		scoredLines.push({ hit: h, score: total, mask: lm | (docPathMask.get(h.sourcePath) ?? 0) });
	}
	scoredLines.sort((a, b) => b.score - a.score);

	const sketchReserve = Math.min(80, Math.floor(budgetTokens * 0.08));
	const mainBudget = Math.max(120, budgetTokens - sketchReserve);
	const metaExtraTokens = metadataMode === "full" ? 28 : metadataMode === "mdpt" ? 8 : 3;

	const selectedBlocks: IBPackGrepSelectedBlock[] = [];
	let foldedTotal = 0;
	let didPivot = false;

	if (pivotEnabled && params.query !== undefined && params.query.trim().length > 0 && nDocs > 1) {
		const bestByDoc = new Map<string, ScoredLine>();
		for (const sl of scoredLines) {
			if (!bestByDoc.has(sl.hit.sourcePath)) bestByDoc.set(sl.hit.sourcePath, sl);
		}
		const docCands: SubmodularCandidate[] = [...bestByDoc.entries()]
			.map(([sourcePath, sl], idx) => ({
				id: idx,
				docId: sourcePath,
				score: sl.score + 0.45 * (docPrior.get(sourcePath) ?? 0),
				mask: docUnionMask.get(sourcePath) ?? sl.mask,
				cost: 1,
				simhash: simhash64(sl.hit.text.slice(0, 160)),
				rankPrior: 1 / Math.log2(2 + idx),
			}))
			.sort((a, b) => b.score - a.score)
			.slice(0, 80);

		const docSelection = selectSubmodularKnapsack(docCands, cidf, pivotDocs, {
			gamma: 0,
			costFloor: 1,
			docDecay: 10,
			aspectWeight: 1.6,
			relGateRatio: 0.2,
			simDedup: 1.01,
			entropyNorm: 0.8,
		});

		interface PivotUnit {
			readonly mirrorPath: string;
			readonly sourcePath: string;
			readonly lineStart: number;
			readonly lineEnd: number;
			readonly text: string;
			readonly mask: number;
			readonly score: number;
			readonly rankPrior: number;
			readonly blockOrder: number;
			readonly docRank: number;
		}
		const pivotUnits: PivotUnit[] = [];
		const sentDf = new Int32Array(qTerms.length);
		let totalBlocks = 0;
		const perDocRaw: {
			docRank: number;
			mirrorPath: string;
			sourcePath: string;
			blocks: {
				text: string;
				lineStart: number;
				lineEnd: number;
				mask: number;
				positions: { pos: number; ti: number }[];
			}[];
		}[] = [];

		for (let r = 0; r < docSelection.selectedIndices.length; r++) {
			const dc = docCands[docSelection.selectedIndices[r]!]!;
			const sourcePath = dc.docId;
			const mirrorPath = docMirror.get(sourcePath);
			if (mirrorPath === undefined) continue;
			const docText = params.readMirrorText?.(mirrorPath);
			if (docText === undefined || docText.length === 0) continue;
			const clipped = docText.length > 48_000 ? docText.slice(0, 48_000) : docText;
			const rawBlocks = splitStructuredMicroBlocks(clipped);
			const scannedBlocks = rawBlocks.map((b) => {
				totalBlocks++;
				const sc = scanMaskAndPositions(b.text, qRe, qIndex);
				let tmp = sc.mask;
				while (tmp !== 0) {
					const lsb = tmp & -tmp;
					const ti = 31 - Math.clz32(lsb);
					sentDf[ti] = (sentDf[ti] ?? 0) + 1;
					tmp ^= lsb;
				}
				return { ...b, mask: sc.mask, positions: sc.positions };
			});
			perDocRaw.push({ docRank: r, mirrorPath, sourcePath, blocks: scannedBlocks });
		}

		if (perDocRaw.length > 0) {
			didPivot = true;
			const scidf = new Float64Array(qTerms.length);
			for (let ti = 0; ti < qTerms.length; ti++) {
				const df = sentDf[ti] ?? 0;
				scidf[ti] = Math.log(1 + (totalBlocks - df + 0.5) / (df + 0.5));
			}

			for (const d of perDocRaw) {
				const rp = 1 / Math.log2(2 + d.docRank);
				const rawScores = new Float64Array(d.blocks.length);
				const anaFlags = new Uint8Array(d.blocks.length);
				for (let bi = 0; bi < d.blocks.length; bi++) {
					const b = d.blocks[bi]!;
					let sc = 0;
					let tmp = b.mask;
					while (tmp !== 0) {
						const lsb = tmp & -tmp;
						sc += scidf[31 - Math.clz32(lsb)] ?? 1;
						tmp ^= lsb;
					}
					const prox = proximityScore(b.mask, b.positions);
					const numBonus = wantsNum && NUM_UNIT.test(b.text) ? 0.65 : 0;
					const patBonus = b.text.toLowerCase().includes(params.pattern.toLowerCase()) ? 0.35 : 0;
					rawScores[bi] = sc + 0.95 * prox + numBonus + patBonus + 1.05 * rp;
					anaFlags[bi] = ANAPHORA_START.test(b.text) ? 1 : 0;
				}
				const rankedIndices = d.blocks
					.map((_, bi) => {
						let sm = rawScores[bi]!;
						if (bi > 0) sm += (anaFlags[bi] ? 0.48 : 0.24) * rawScores[bi - 1]!;
						if (bi + 1 < d.blocks.length) sm += (anaFlags[bi + 1] ? 0.45 : 0.22) * rawScores[bi + 1]!;
						return { bi, sm };
					})
					.sort((a, b) => b.sm - a.sm)
					.slice(0, 10);

				for (const { bi, sm } of rankedIndices) {
					const b = d.blocks[bi]!;
					pivotUnits.push({
						mirrorPath: d.mirrorPath,
						sourcePath: d.sourcePath,
						lineStart: b.lineStart,
						lineEnd: b.lineEnd,
						text: b.text,
						mask: b.mask | (docPathMask.get(d.sourcePath) ?? 0),
						score: sm,
						rankPrior: rp,
						blockOrder: bi,
						docRank: d.docRank,
					});
				}
			}

			const subCands: SubmodularCandidate[] = pivotUnits.map((u, idx) => ({
				id: idx,
				docId: u.sourcePath,
				score: u.score,
				mask: u.mask,
				cost: estimateIBPackTokens(u.text) + metaExtraTokens,
				simhash: simhash64(u.text),
				rankPrior: u.rankPrior,
				blockOrder: u.blockOrder,
				chunkIndex: u.docRank,
			}));

			const pivotBudget = nDocs > pivotDocs ? Math.floor(mainBudget * 0.7) : Math.floor(mainBudget * 0.82);
			const chosen = selectSubmodularKnapsack(subCands, scidf, pivotBudget, {
				gamma: 0.2,
				costFloor: 28,
				docDecay: 0.55,
				aspectWeight: 1.5,
				relGateRatio: 0.3,
				simDedup: 0.92,
				entropyNorm: 0.7,
			});

			for (let k = 0; k < chosen.selectedIndices.length; k++) {
				const u = pivotUnits[chosen.selectedIndices[k]!]!;
				const fc = chosen.foldedCounts[k] ?? 0;
				foldedTotal += fc;
				selectedBlocks.push({
					mirrorPath: u.mirrorPath,
					sourcePath: u.sourcePath,
					lineStart: u.lineStart,
					lineEnd: u.lineEnd,
					snippet: u.text,
					score: u.score,
					foldedCount: fc,
					pivoted: true,
				});
			}

			const usedPivotTokens = selectedBlocks.reduce(
				(sum, b) => sum + estimateIBPackTokens(b.snippet) + metaExtraTokens,
				0,
			);
			const tailLocatorBudget = Math.max(0, mainBudget - usedPivotTokens);
			const pivotedSources = new Set(selectedBlocks.map((b) => b.sourcePath));
			if (tailLocatorBudget >= 40 && pivotedSources.size < nDocs) {
				const remLines = scoredLines.filter((sl) => !pivotedSources.has(sl.hit.sourcePath)).slice(0, 200);
				if (remLines.length > 0) {
					const remSnips = remLines.map((sl) => elasticClauseTrim(sl.hit.text, params.pattern, qSet, 150));
					const remCands: SubmodularCandidate[] = remLines.map((sl, idx) => ({
						id: idx,
						docId: sl.hit.sourcePath,
						score: sl.score,
						mask: sl.mask,
						cost: estimateIBPackTokens(remSnips[idx]!) + metaExtraTokens,
						simhash: simhash64(remSnips[idx]!),
						rankPrior: 1 / Math.log2(2 + idx),
					}));
					const remChosen = selectSubmodularKnapsack(remCands, cidf, tailLocatorBudget, {
						gamma: 0.28,
						costFloor: 18,
						docDecay: 4.0,
						aspectWeight: 1.5,
						relGateRatio: 0.22,
						simDedup: 0.84,
						entropyNorm: 0.85,
					});
					for (let k = 0; k < remChosen.selectedIndices.length; k++) {
						const idx = remChosen.selectedIndices[k]!;
						const sl = remLines[idx]!;
						const fc = remChosen.foldedCounts[k] ?? 0;
						foldedTotal += fc;
						selectedBlocks.push({
							mirrorPath: sl.hit.mirrorPath,
							sourcePath: sl.hit.sourcePath,
							lineStart: sl.hit.lineNumber,
							lineEnd: sl.hit.lineNumber,
							snippet: remSnips[idx]!,
							score: sl.score,
							foldedCount: fc,
							pivoted: false,
						});
					}
				}
			}
		}
	}

	if (selectedBlocks.length === 0) {
		const pool = scoredLines.slice(0, 260);
		const trimmedSnips = pool.map((sl) => elasticClauseTrim(sl.hit.text, params.pattern, qSet, 240));
		const subCands: SubmodularCandidate[] = pool.map((sl, idx) => ({
			id: idx,
			docId: sl.hit.sourcePath,
			score: sl.score,
			mask: sl.mask,
			cost: estimateIBPackTokens(trimmedSnips[idx]!) + metaExtraTokens,
			simhash: simhash64(trimmedSnips[idx]!),
			rankPrior: 1 / Math.log2(2 + idx),
		}));

		const chosen = selectSubmodularKnapsack(subCands, cidf, mainBudget, {
			gamma: 0.25,
			costFloor: 22,
			docDecay: 0.5,
			aspectWeight: 1.6,
			relGateRatio: 0.28,
			simDedup: 0.86,
			entropyNorm: 0.75,
		});

		for (let k = 0; k < chosen.selectedIndices.length; k++) {
			const idx = chosen.selectedIndices[k]!;
			const sl = pool[idx]!;
			const fc = chosen.foldedCounts[k] ?? 0;
			foldedTotal += fc;
			selectedBlocks.push({
				mirrorPath: sl.hit.mirrorPath,
				sourcePath: sl.hit.sourcePath,
				lineStart: sl.hit.lineNumber,
				lineEnd: sl.hit.lineNumber,
				snippet: trimmedSnips[idx]!,
				score: sl.score,
				foldedCount: fc,
				pivoted: false,
			});
		}
	}

	const shownSources = new Set(selectedBlocks.map((b) => b.sourcePath));
	const mdptTags = formatDiscriminatingPathTags([...shownSources]);
	const bucketSketch = buildBucketSketch(
		effectiveHits.map((h) => h.sourcePath),
		shownSources,
		mTotal,
		selectedBlocks.length,
	);
	const compressedTokensEstimate =
		selectedBlocks.reduce((sum, b) => sum + estimateIBPackTokens(b.snippet) + metaExtraTokens, 0) +
		(bucketSketch !== undefined ? estimateIBPackTokens(bucketSketch) : 0);

	return {
		blocks: selectedBlocks,
		mdptTags,
		bucketSketch,
		stats: {
			rawMatches: mTotal,
			rawFiles: nDocs,
			selectedBlocks: selectedBlocks.length,
			selectedFiles: shownSources.size,
			foldedDuplicates: foldedTotal,
			rawTokensEstimate,
			compressedTokensEstimate,
			compressionRatio: rawTokensEstimate / Math.max(1, compressedTokensEstimate),
			cpuMs: performance.now() - t0,
			pivoted: didPivot,
		},
	};
}

export function compressRetrievalResults(
	results: readonly RetrievalResult[],
	evidenceIds: readonly string[],
	query: string,
	options: IBPackOptions,
): IBPackRetrievalCompressionResult {
	const t0 = performance.now();
	const budgetTokens = options.retrievalBudgetTokens ?? DEFAULT_RETRIEVAL_BUDGET_TOKENS;
	const triggerTokens = options.retrievalTriggerTokens ?? DEFAULT_RETRIEVAL_TRIGGER_TOKENS;
	const metadataMode = options.metadataMode ?? "mdpt";
	const rawTokensEstimate = results.reduce(
		(sum, r, i) => sum + estimateIBPackTokens(`[${evidenceIds[i] ?? "e1"}] ${r.source}\n${r.content}`),
		0,
	);

	if (results.length <= 2 || rawTokensEstimate <= triggerTokens) {
		const mdptTags = formatDiscriminatingPathTags(results.map((r) => r.source));
		const items: IBPackRetrievalItem[] = results.map((r, i) => ({
			index: i,
			evidenceId: evidenceIds[i]!,
			result: r,
			content: r.content.replace(/\s+/gu, " ").trim(),
			tier: "core",
			compressed: false,
		}));
		return {
			items,
			mdptTags,
			stats: {
				inputCount: results.length,
				outputCount: items.length,
				coreCount: items.length,
				tailCount: 0,
				stubCount: 0,
				foldedDuplicates: 0,
				entropyNorm: 0,
				effectiveRank: results.length,
				rawTokensEstimate,
				compressedTokensEstimate: rawTokensEstimate,
				compressionRatio: 1,
				cpuMs: performance.now() - t0,
			},
		};
	}

	const rawScores = results.map((r, i) => (Number.isFinite(r.score) && r.score > 0 ? r.score : 1 / Math.log2(2 + i)));
	const sMax = Math.max(...rawScores);
	const sMin = Math.min(...rawScores);
	const span = Math.max(1e-6, sMax - sMin);
	const exps = rawScores.map((s) => Math.exp((4 * (s - sMax)) / span));
	const z = exps.reduce((a, b) => a + b, 0) || 1;
	const probs = exps.map((e) => e / z);
	let entropy = 0;
	for (const p of probs) {
		if (p > 1e-12) entropy -= p * Math.log(p);
	}
	const entropyNorm = entropy / Math.log(Math.max(2, results.length));
	const effectiveRank = Math.exp(entropy);

	const minCore = options.coreMinRatio ?? 0.35;
	const maxCore = options.coreMaxRatio ?? 0.8;
	const maxCoreChunks = options.coreMaxChunks ?? 10;
	const scoreKneeRatio = options.scoreKneeRatio ?? 0.45;
	const emitStubs = options.emitStubs ?? false;
	const coreRatio = Math.max(minCore, Math.min(maxCore, 0.72 * (1 - entropyNorm) + 0.28));
	const stubReserve = emitStubs ? Math.min(280, results.length * 14) : 0;
	const effectiveBudget = Math.max(240, budgetTokens - stubReserve);
	const coreBudget = Math.floor(effectiveBudget * coreRatio);
	const metaExtraTokens = metadataMode === "full" ? 28 : metadataMode === "mdpt" ? 9 : 3;

	const coreIndices = new Set<number>();
	const coreItems: IBPackRetrievalItem[] = [];
	const coreSimHashes: { readonly source: string; readonly hash: readonly [number, number] }[] = [];
	let coreTokens = 0;
	let coreFoldedDuplicates = 0;

	for (let i = 0; i < results.length; i++) {
		const r = results[i]!;
		const isDirectMedia =
			r.metadata.mediaKind !== undefined ||
			r.metadata.evidenceType === "direct-media" ||
			r.metadata.evidenceType === "image" ||
			/\.(?:png|jpe?g|webp|gif|bmp|tiff?|heic|mp3|wav|m4a|mp4|mov)$/iu.test(r.source);
		const relScore = sMax > 0 ? (rawScores[i] ?? 0) / sMax : 1 / Math.log2(2 + i);
		if (!isDirectMedia && (coreIndices.size >= maxCoreChunks || (i > 0 && relScore < scoreKneeRatio))) continue;
		const clean = r.content.replace(/\s+/gu, " ").trim();
		const sh = simhash64(clean);
		if (
			!isDirectMedia &&
			coreSimHashes.some((prev) => prev.source === r.source && simhashSimilarity(sh, prev.hash) >= 0.96)
		) {
			coreIndices.add(i);
			coreFoldedDuplicates++;
			continue;
		}
		const tk = estimateIBPackTokens(clean) + metaExtraTokens;
		if (
			isDirectMedia ||
			coreTokens + tk <= coreBudget ||
			(coreItems.length === 0 && tk <= Math.floor(effectiveBudget * 0.6))
		) {
			coreIndices.add(i);
			coreSimHashes.push({ source: r.source, hash: sh });
			coreTokens += tk;
			coreItems.push({
				index: i,
				evidenceId: evidenceIds[i]!,
				result: r,
				content: clean,
				tier: "core",
				compressed: false,
			});
		}
	}

	const tailBudget = Math.max(160, effectiveBudget - coreTokens);
	const qTerms = extractQueryTerms(query);
	const qIndex = new Map(qTerms.map((t, i) => [t, i]));
	const qRe = buildQueryRegex(qTerms);

	interface TailBlock {
		readonly resultIndex: number;
		readonly blockOrder: number;
		readonly docId: string;
		readonly text: string;
		readonly mask: number;
		readonly positions: { pos: number; ti: number }[];
		rawScore: number;
		smoothScore: number;
		ana: boolean;
		cw: number;
	}

	const perChunkBlocks: TailBlock[][] = [];
	const blockDf = new Int32Array(qTerms.length);
	let totalBlocks = 0;

	for (let i = 0; i < results.length; i++) {
		if (coreIndices.has(i)) continue;
		const r = results[i]!;
		const pI = probs[i] ?? 0;
		const rI = 1 / Math.log2(2 + i);
		const cw = (1 - entropyNorm) * (4 * pI) + entropyNorm * rI + 0.35 * rI;
		const mbs = splitStructuredMicroBlocks(r.content);
		const group: TailBlock[] = [];
		for (let bi = 0; bi < mbs.length; bi++) {
			totalBlocks++;
			const b = mbs[bi]!;
			const sc = scanMaskAndPositions(b.text, qRe, qIndex);
			let tmp = sc.mask;
			while (tmp !== 0) {
				const lsb = tmp & -tmp;
				const ti = 31 - Math.clz32(lsb);
				blockDf[ti] = (blockDf[ti] ?? 0) + 1;
				tmp ^= lsb;
			}
			group.push({
				resultIndex: i,
				blockOrder: bi,
				docId: r.source,
				text: b.text,
				mask: sc.mask,
				positions: sc.positions,
				rawScore: 0,
				smoothScore: 0,
				ana: ANAPHORA_START.test(b.text),
				cw,
			});
		}
		perChunkBlocks.push(group);
	}

	const cidf = new Float64Array(qTerms.length);
	for (let ti = 0; ti < qTerms.length; ti++) {
		const df = blockDf[ti] ?? 0;
		cidf[ti] = Math.log(1 + (totalBlocks - df + 0.5) / (df + 0.5));
	}

	const allTailBlocks: TailBlock[] = [];
	for (const group of perChunkBlocks) {
		for (const b of group) {
			let sc = 0;
			let tmp = b.mask;
			while (tmp !== 0) {
				const lsb = tmp & -tmp;
				sc += cidf[31 - Math.clz32(lsb)] ?? 1;
				tmp ^= lsb;
			}
			const prox = proximityScore(b.mask, b.positions);
			const numBonus = NUM_UNIT.test(b.text) ? 0.55 : 0;
			b.rawScore = (sc + 0.85 * prox + numBonus + 0.6) * (0.45 + 1.35 * b.cw);
		}
		for (let bi = 0; bi < group.length; bi++) {
			const cur = group[bi]!;
			let sm = cur.rawScore;
			if (bi > 0) sm += (cur.ana ? 0.45 : 0.25) * group[bi - 1]!.rawScore;
			if (bi + 1 < group.length) sm += (group[bi + 1]!.ana ? 0.45 : 0.22) * group[bi + 1]!.rawScore;
			cur.smoothScore = sm;
			allTailBlocks.push(cur);
		}
	}

	allTailBlocks.sort((a, b) => b.smoothScore - a.smoothScore);
	const pool = allTailBlocks.slice(0, 140);
	const subCands: SubmodularCandidate[] = pool.map((b, idx) => ({
		id: idx,
		docId: b.docId,
		score: b.smoothScore,
		mask: b.mask,
		cost: Math.max(8, estimateIBPackTokens(b.text) + metaExtraTokens),
		simhash: simhash64(b.text),
		rankPrior: b.cw,
		blockOrder: b.blockOrder,
		chunkIndex: b.resultIndex,
	}));

	const chosen = selectSubmodularKnapsack(subCands, cidf, tailBudget, {
		gamma: 0.18,
		costFloor: 32,
		docDecay: 0.14 + 0.56 * entropyNorm,
		aspectWeight: 0.75 + 1.35 * entropyNorm,
		relGateRatio: 0.4 - 0.15 * entropyNorm,
		simDedup: 0.92,
		entropyNorm,
	});

	const byResultIndex = new Map<number, TailBlock[]>();
	let foldedDuplicates = 0;
	for (let k = 0; k < chosen.selectedIndices.length; k++) {
		const b = pool[chosen.selectedIndices[k]!]!;
		foldedDuplicates += chosen.foldedCounts[k] ?? 0;
		const list = byResultIndex.get(b.resultIndex);
		if (list !== undefined) list.push(b);
		else byResultIndex.set(b.resultIndex, [b]);
	}

	const tailItems: IBPackRetrievalItem[] = [];
	const sortedTailIndices = [...byResultIndex.keys()].sort((a, b) => a - b);
	for (const idx of sortedTailIndices) {
		const blocks = byResultIndex.get(idx)!.sort((a, b) => a.blockOrder - b.blockOrder);
		const parts: string[] = [];
		for (let j = 0; j < blocks.length; j++) {
			const b = blocks[j]!;
			const clean = b.text.replace(/\s+/gu, " ").trim();
			if (j === 0) parts.push(clean);
			else if (b.blockOrder === blocks[j - 1]!.blockOrder + 1) parts.push(` ${clean}`);
			else parts.push(` … ${clean}`);
		}
		tailItems.push({
			index: idx,
			evidenceId: evidenceIds[idx]!,
			result: results[idx]!,
			content: parts.join(""),
			tier: "tail",
			compressed: true,
		});
	}

	const coveredIndices = new Set<number>([...coreIndices, ...sortedTailIndices]);
	const stubItems: IBPackRetrievalItem[] = [];
	if (emitStubs) {
		const bestBlockByIndex = new Map<number, TailBlock>();
		for (const b of allTailBlocks) {
			const prev = bestBlockByIndex.get(b.resultIndex);
			if (prev === undefined || b.smoothScore > prev.smoothScore) bestBlockByIndex.set(b.resultIndex, b);
		}
		for (let i = 0; i < results.length; i++) {
			if (coveredIndices.has(i)) continue;
			const r = results[i]!;
			const bestBlock = bestBlockByIndex.get(i);
			const rawSnippet = (bestBlock?.text ?? r.content).replace(/\s+/gu, " ").trim();
			const shortLead = rawSnippet.length <= 105 ? rawSnippet : `${rawSnippet.slice(0, 102).trim()}…`;
			stubItems.push({
				index: i,
				evidenceId: evidenceIds[i]!,
				result: r,
				content: `(stub; read(path="${evidenceIds[i]!}") for full text) ${shortLead}`,
				tier: "stub",
				compressed: true,
			});
		}
	}

	const combined = [...coreItems, ...tailItems, ...stubItems].sort((a, b) => a.index - b.index);
	const mdptTags = formatDiscriminatingPathTags(combined.map((item) => item.result.source));
	const compressedTokensEstimate = combined.reduce(
		(sum, item) => sum + estimateIBPackTokens(item.content) + metaExtraTokens,
		0,
	);

	return {
		items: combined,
		mdptTags,
		stats: {
			inputCount: results.length,
			outputCount: combined.length,
			coreCount: coreItems.length,
			tailCount: tailItems.length,
			stubCount: stubItems.length,
			foldedDuplicates: foldedDuplicates + coreFoldedDuplicates,
			entropyNorm,
			effectiveRank,
			rawTokensEstimate,
			compressedTokensEstimate,
			compressionRatio: rawTokensEstimate / Math.max(1, compressedTokensEstimate),
			cpuMs: performance.now() - t0,
		},
	};
}
