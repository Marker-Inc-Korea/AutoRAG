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
	readonly coreRatio?: number;
	readonly coreMaxChunks?: number;
	readonly scoreKneeRatio?: number;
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
	readonly commonRoot: string | undefined;
	readonly mdptTags: ReadonlyMap<string, string>;
	readonly bucketSketch: string | undefined;
	readonly stats: IBPackGrepStats;
}

export interface IBPackRetrievalItem {
	readonly index: number;
	readonly evidenceId: string;
	readonly result: RetrievalResult;
	readonly content: string;
	readonly tier: "core" | "tail";
	readonly compressed: boolean;
}

export interface IBPackRetrievalStats {
	readonly inputCount: number;
	readonly outputCount: number;
	readonly coreCount: number;
	readonly tailCount: number;
	readonly foldedDuplicates: number;
	readonly rawTokensEstimate: number;
	readonly compressedTokensEstimate: number;
	readonly compressionRatio: number;
	readonly cpuMs: number;
}

export interface IBPackRetrievalCompressionResult {
	readonly items: readonly IBPackRetrievalItem[];
	readonly commonRoot: string | undefined;
	readonly mdptTags: ReadonlyMap<string, string>;
	readonly stats: IBPackRetrievalStats;
}

const DEFAULT_GREP_BUDGET_TOKENS = 1_800;
export const DEFAULT_GREP_TRIGGER_MATCHES = 20;
export const DEFAULT_GREP_SCAN_LIMIT = 2_000;
const DEFAULT_GREP_PIVOT_DOCS = 8;
const DEFAULT_RETRIEVAL_BUDGET_TOKENS = 4_800;
const DEFAULT_RETRIEVAL_TRIGGER_TOKENS = 5_000;
const DEFAULT_CORE_RATIO = 0.65;
const DEFAULT_CORE_MAX_CHUNKS = 8;
const DEFAULT_SCORE_KNEE_RATIO = 0.45;
const MAX_BITMASK_TERMS = 31;
const DIRECT_MEDIA_EXTENSION = /\.(?:png|jpe?g|webp|gif|bmp|tiff?|heic|mp3|wav|m4a|mp4|mov)$/iu;
const HEADING_OR_LIST_LINE = /^(?:#{1,6}\s+|[-*•]\s+|\d+[.)]\s+)/u;
const SENTENCE_BOUNDARY = /(?<=[.!?。！？])\s+/u;

export function isGrepCompressionEnabled(options: IBPackOptions | undefined): boolean {
	return options !== undefined && (options.mode === "grep" || options.mode === "unified");
}

export function isRetrievalCompressionEnabled(options: IBPackOptions | undefined): boolean {
	return options !== undefined && (options.mode === "retrieval" || options.mode === "unified");
}

export function estimateIBPackTokens(text: string): number {
	return Math.max(1, Math.ceil(text.length / 4));
}

function normalizeExactKey(text: string): string {
	return text.toLowerCase().replace(/\s+/gu, " ").trim().slice(0, 96);
}

function escapeRegex(value: string): string {
	return value.replace(/[.*+?^${}()|[\]\\]/gu, "\\$&");
}

function extractQueryTerms(query: string): string[] {
	const raw = removeQueryStopwords(tokenize(query)).filter((token) => token.length >= 2);
	const unique: string[] = [];
	const seen = new Set<string>();
	for (const token of raw) {
		if (!seen.has(token)) {
			seen.add(token);
			unique.push(token);
			if (unique.length >= MAX_BITMASK_TERMS) break;
		}
	}
	return unique;
}

function buildQueryRegex(terms: readonly string[]): RegExp | undefined {
	if (terms.length === 0) return undefined;
	const sorted = [...terms].sort((a, b) => b.length - a.length);
	return new RegExp(`(?<![a-z0-9_])(?:${sorted.map(escapeRegex).join("|")})(?![a-z0-9_])`, "giu");
}

function scanTermMask(text: string, queryRe: RegExp | undefined, qIndex: ReadonlyMap<string, number>): number {
	if (queryRe === undefined) return 0;
	queryRe.lastIndex = 0;
	let mask = 0;
	for (let match = queryRe.exec(text); match !== null; match = queryRe.exec(text)) {
		const ti = qIndex.get(match[0].toLowerCase());
		if (ti !== undefined) mask |= 1 << ti;
	}
	return mask;
}

function extractPathSemanticTokens(sourcePath: string): string[] {
	const ext = extname(sourcePath);
	const stripped = ext.length > 0 ? sourcePath.slice(0, -ext.length) : sourcePath;
	return removeQueryStopwords(tokenize(stripped.replace(/[\\/_.-]+/gu, " "))).filter((t) => t.length >= 2);
}

export function factorCommonPathPrefix(paths: readonly string[]): {
	readonly commonRoot: string | undefined;
	readonly relativePaths: Map<string, string>;
} {
	const relativePaths = new Map<string, string>();
	const unique = [...new Set(paths)];
	if (unique.length === 0) return { commonRoot: undefined, relativePaths };

	const splitDirs = unique.map((raw) => {
		const norm = raw.replace(/\\/gu, "/");
		const leadingSlash = norm.startsWith("/");
		const segs = norm.split("/").filter(Boolean);
		const dirSegs = segs.length > 1 ? segs.slice(0, -1) : [];
		return { raw, leadingSlash, segs, dirSegs };
	});

	if (splitDirs.length === 1) {
		const only = splitDirs[0]!;
		if (only.dirSegs.length === 0) {
			relativePaths.set(only.raw, only.segs[0] ?? only.raw);
			return { commonRoot: undefined, relativePaths };
		}
		const root = `${only.leadingSlash ? "/" : ""}${only.dirSegs.join("/")}`;
		relativePaths.set(only.raw, only.segs[only.segs.length - 1] ?? basename(only.raw));
		return { commonRoot: root, relativePaths };
	}

	const first = splitDirs[0]!;
	const allSameLeading = splitDirs.every((d) => d.leadingSlash === first.leadingSlash);
	let commonLen = 0;
	if (allSameLeading) {
		const minDirLen = Math.min(...splitDirs.map((d) => d.dirSegs.length));
		while (commonLen < minDirLen) {
			const seg = first.dirSegs[commonLen];
			if (splitDirs.every((d) => d.dirSegs[commonLen] === seg)) commonLen++;
			else break;
		}
	}

	const commonRoot =
		commonLen > 0 ? `${first.leadingSlash ? "/" : ""}${first.dirSegs.slice(0, commonLen).join("/")}` : undefined;
	for (const entry of splitDirs) {
		const rel = commonLen > 0 ? entry.segs.slice(commonLen).join("/") : entry.raw.replace(/\\/gu, "/");
		relativePaths.set(entry.raw, rel.length > 0 ? rel : basename(entry.raw));
	}
	return { commonRoot, relativePaths };
}

export function formatDiscriminatingPathTags(paths: readonly string[]): Map<string, string> {
	return factorCommonPathPrefix(paths).relativePaths;
}

export interface MicroBlock {
	readonly text: string;
	readonly lineStart: number;
	readonly lineEnd: number;
}

export function splitStructuredMicroBlocks(text: string): MicroBlock[] {
	const lines = text.split(/\r?\n/u);
	const blocks: MicroBlock[] = [];
	let paraLines: string[] = [];
	let paraStart = 1;
	let inCodeFence = false;
	let codeLines: string[] = [];
	let codeStart = 1;
	let tableHeader: string | undefined;

	const flushParagraph = (endLine: number): void => {
		if (paraLines.length === 0) return;
		const joined = paraLines.join(" ").replace(/\s+/gu, " ").trim();
		paraLines = [];
		if (joined.length === 0) return;
		const parts = joined.split(SENTENCE_BOUNDARY);
		for (const part of parts) {
			const clean = part.trim();
			if (clean.length < 12) continue;
			blocks.push({ text: clean.slice(0, 360), lineStart: paraStart, lineEnd: endLine });
		}
	};

	const flushCode = (endLine: number): void => {
		if (codeLines.length === 0) return;
		const joined = codeLines.join("\n").trim();
		codeLines = [];
		if (joined.length > 0) {
			blocks.push({ text: joined.slice(0, 400), lineStart: codeStart, lineEnd: endLine });
		}
	};

	for (let idx = 0; idx < lines.length; idx++) {
		const lineNo = idx + 1;
		const raw = lines[idx] ?? "";
		const trimmed = raw.trim();
		if (trimmed.startsWith("```")) {
			flushParagraph(lineNo - 1);
			if (inCodeFence) {
				flushCode(lineNo);
				inCodeFence = false;
			} else {
				inCodeFence = true;
				codeStart = lineNo;
				codeLines = [];
			}
			continue;
		}
		if (inCodeFence) {
			codeLines.push(raw);
			if (codeLines.length >= 12) {
				flushCode(lineNo);
				codeStart = lineNo + 1;
			}
			continue;
		}
		if (trimmed.length === 0) {
			flushParagraph(lineNo - 1);
			tableHeader = undefined;
			continue;
		}
		if (trimmed.startsWith("|") && trimmed.includes("|")) {
			flushParagraph(lineNo - 1);
			if (/^\|[\s:|-]+\|?$/u.test(trimmed)) continue;
			if (tableHeader === undefined) {
				tableHeader = trimmed.slice(0, 140);
			} else {
				const rowText = `${tableHeader} || ${trimmed}`.slice(0, 360);
				blocks.push({ text: rowText, lineStart: lineNo, lineEnd: lineNo });
			}
			continue;
		}
		tableHeader = undefined;
		if (HEADING_OR_LIST_LINE.test(trimmed)) {
			flushParagraph(lineNo - 1);
			if (trimmed.length >= 10) {
				blocks.push({ text: trimmed.slice(0, 360), lineStart: lineNo, lineEnd: lineNo });
			}
			continue;
		}
		if (paraLines.length === 0) paraStart = lineNo;
		paraLines.push(trimmed);
		if (paraLines.length >= 4) flushParagraph(lineNo);
	}
	flushParagraph(lines.length);
	if (inCodeFence) flushCode(lines.length);
	if (blocks.length === 0 && text.trim().length > 0) {
		blocks.push({ text: text.replace(/\s+/gu, " ").trim().slice(0, 360), lineStart: 1, lineEnd: lines.length });
	}
	return blocks;
}

interface SubmodularCandidate {
	readonly id: number;
	readonly docId: string;
	readonly score: number;
	readonly mask: number;
	readonly cost: number;
	readonly exactKey: string;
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
		readonly dedupExact: boolean;
	},
): { selectedIndices: number[]; foldedCounts: number[] } {
	const n = candidates.length;
	if (n === 0 || budgetTokens <= 0) return { selectedIndices: [], foldedCounts: [] };

	const used = new Uint8Array(n);
	const seenExact = new Map<string, number>();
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
			if (params.dedupExact) {
				const dupSlot = seenExact.get(c.exactKey);
				if (dupSlot !== undefined) {
					used[i] = 1;
					foldedCounts[dupSlot] = (foldedCounts[dupSlot] ?? 0) + 1;
					continue;
				}
			}
			let ag = 0;
			for (let tmp = c.mask; tmp !== 0; tmp &= tmp - 1) {
				const ti = 31 - Math.clz32(tmp & -tmp);
				const prev = termCov[ti] ?? 0;
				ag += (cidf[ti] ?? 1) * (Math.log1p(prev + 1) - Math.log1p(prev));
			}
			const dc = docCnt.get(c.docId) ?? 0;
			const docPen = 1 / (1 + params.docDecay * dc);
			let adjBonus = 1;
			if (c.chunkIndex !== undefined && c.blockOrder !== undefined) {
				if (
					chosenBlockKeys.has(`${c.chunkIndex}:${c.blockOrder - 1}`) ||
					chosenBlockKeys.has(`${c.chunkIndex}:${c.blockOrder + 1}`)
				) {
					adjBonus = 1.15;
				}
			}
			const gain =
				params.aspectWeight * ag + 1.1 * Math.max(0.05, c.score) * docPen * adjBonus + 0.45 * c.rankPrior * docPen;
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
		for (let tmp = win.mask; tmp !== 0; tmp &= tmp - 1) {
			const ti = 31 - Math.clz32(tmp & -tmp);
			termCov[ti] = (termCov[ti] ?? 0) + 1;
		}
		docCnt.set(win.docId, (docCnt.get(win.docId) ?? 0) + 1);
		if (win.chunkIndex !== undefined && win.blockOrder !== undefined) {
			chosenBlockKeys.add(`${win.chunkIndex}:${win.blockOrder}`);
		}
		const winSlot = selectedIndices.length;
		selectedIndices.push(bestI);
		foldedCounts.push(0);
		if (params.dedupExact && !seenExact.has(win.exactKey)) {
			seenExact.set(win.exactKey, winSlot);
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
	return `[+${remaining} more matches${bucketPart}; pass a handle like read(path="e1") to inspect surrounding context, or narrow path/pattern]`;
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
	const qRe = buildQueryRegex(qTerms);

	const mTotal = effectiveHits.length;
	const lineMasks = new Int32Array(mTotal);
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
		const mask = scanTermMask(h.text, qRe, qIndex);
		lineMasks[i] = mask;
		for (let tmp = mask; tmp !== 0; tmp &= tmp - 1) {
			const ti = 31 - Math.clz32(tmp & -tmp);
			termDf[ti] = (termDf[ti] ?? 0) + 1;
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
		for (let tmp = pMask; tmp !== 0; tmp &= tmp - 1) {
			const ti = 31 - Math.clz32(tmp & -tmp);
			pathDf[ti] = (pathDf[ti] ?? 0) + 1;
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
		for (let tmp = pm; tmp !== 0; tmp &= tmp - 1) pathScore += pidf[31 - Math.clz32(tmp & -tmp)] ?? 1;
		let dm = 0;
		for (const idx of idxs) dm |= lineMasks[idx] ?? 0;
		docUnionMask.set(sourcePath, dm | pm);
		let coScore = 0;
		for (let tmp = dm; tmp !== 0; tmp &= tmp - 1) coScore += cidf[31 - Math.clz32(tmp & -tmp)] ?? 1;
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
		for (let tmp = lm; tmp !== 0; tmp &= tmp - 1) sc += cidf[31 - Math.clz32(tmp & -tmp)] ?? 1;
		const total = sc + 0.8 * (docPrior.get(h.sourcePath) ?? 0);
		scoredLines.push({ hit: h, score: total, mask: lm | (docPathMask.get(h.sourcePath) ?? 0) });
	}
	scoredLines.sort((a, b) => b.score - a.score);

	const sketchReserve = Math.min(80, Math.floor(budgetTokens * 0.08));
	const mainBudget = Math.max(120, budgetTokens - sketchReserve);
	const metaExtraTokens = metadataMode === "full" ? 28 : metadataMode === "mdpt" ? 10 : 3;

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
				exactKey: sourcePath,
				rankPrior: 1 / Math.log2(2 + idx),
			}))
			.sort((a, b) => b.score - a.score)
			.slice(0, 80);

		const docSelection = selectSubmodularKnapsack(docCands, cidf, pivotDocs, {
			gamma: 0,
			costFloor: 1,
			docDecay: 10,
			aspectWeight: 1.6,
			dedupExact: false,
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
			blocks: { text: string; lineStart: number; lineEnd: number; mask: number }[];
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
				const mask = scanTermMask(b.text, qRe, qIndex);
				for (let tmp = mask; tmp !== 0; tmp &= tmp - 1) {
					const ti = 31 - Math.clz32(tmp & -tmp);
					sentDf[ti] = (sentDf[ti] ?? 0) + 1;
				}
				return { ...b, mask };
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
			const patLow = params.pattern.toLowerCase();

			for (const d of perDocRaw) {
				const rp = 1 / Math.log2(2 + d.docRank);
				const scored = d.blocks
					.map((b, bi) => {
						let sc = 0;
						for (let tmp = b.mask; tmp !== 0; tmp &= tmp - 1) sc += scidf[31 - Math.clz32(tmp & -tmp)] ?? 1;
						const patBonus = b.text.toLowerCase().includes(patLow) ? 0.35 : 0;
						return { bi, sc: sc + patBonus + 1.05 * rp };
					})
					.sort((a, b) => b.sc - a.sc)
					.slice(0, 10);

				for (const { bi, sc } of scored) {
					const b = d.blocks[bi]!;
					pivotUnits.push({
						mirrorPath: d.mirrorPath,
						sourcePath: d.sourcePath,
						lineStart: b.lineStart,
						lineEnd: b.lineEnd,
						text: b.text,
						mask: b.mask | (docPathMask.get(d.sourcePath) ?? 0),
						score: sc,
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
				exactKey: normalizeExactKey(u.text),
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
				dedupExact: true,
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
					const locSnips = remLines.map((sl) => sl.hit.text.replace(/\s+/gu, " ").trim().slice(0, 140));
					const locCands: SubmodularCandidate[] = remLines.map((sl, idx) => ({
						id: idx,
						docId: sl.hit.sourcePath,
						score: sl.score,
						mask: sl.mask,
						cost: estimateIBPackTokens(locSnips[idx]!) + metaExtraTokens,
						exactKey: normalizeExactKey(locSnips[idx]!),
						rankPrior: 1 / Math.log2(2 + idx),
					}));
					const tailChosen = selectSubmodularKnapsack(locCands, cidf, tailLocatorBudget, {
						gamma: 0.2,
						costFloor: 20,
						docDecay: 2.5,
						aspectWeight: 1.4,
						dedupExact: true,
					});
					for (let k = 0; k < tailChosen.selectedIndices.length; k++) {
						const idx = tailChosen.selectedIndices[k]!;
						const sl = remLines[idx]!;
						const fc = tailChosen.foldedCounts[k] ?? 0;
						foldedTotal += fc;
						selectedBlocks.push({
							mirrorPath: sl.hit.mirrorPath,
							sourcePath: sl.hit.sourcePath,
							lineStart: sl.hit.lineNumber,
							lineEnd: sl.hit.lineNumber,
							snippet: locSnips[idx]!,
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
		const pool = scoredLines.slice(0, 240);
		const trimmedSnips = pool.map((sl) => sl.hit.text.replace(/\s+/gu, " ").trim().slice(0, 180));
		const lineCands: SubmodularCandidate[] = pool.map((sl, idx) => ({
			id: idx,
			docId: sl.hit.sourcePath,
			score: sl.score,
			mask: sl.mask,
			cost: estimateIBPackTokens(trimmedSnips[idx]!) + metaExtraTokens,
			exactKey: normalizeExactKey(trimmedSnips[idx]!),
			rankPrior: 1 / Math.log2(2 + idx),
		}));
		const chosen = selectSubmodularKnapsack(lineCands, cidf, mainBudget, {
			gamma: 0.22,
			costFloor: 24,
			docDecay: 0.7,
			aspectWeight: 1.5,
			dedupExact: true,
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
	const { commonRoot, relativePaths: mdptTags } = factorCommonPathPrefix([...shownSources]);
	const bucketSketch = buildBucketSketch(
		effectiveHits.map((h) => h.sourcePath),
		shownSources,
		mTotal,
		selectedBlocks.length,
	);
	const rootTokens =
		metadataMode === "mdpt" && commonRoot !== undefined ? estimateIBPackTokens(`Root: ${commonRoot}`) : 0;
	const compressedTokensEstimate =
		rootTokens +
		selectedBlocks.reduce((sum, b) => sum + estimateIBPackTokens(b.snippet) + metaExtraTokens, 0) +
		(bucketSketch !== undefined ? estimateIBPackTokens(bucketSketch) : 0);

	return {
		blocks: selectedBlocks,
		commonRoot,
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
		const { commonRoot, relativePaths: mdptTags } = factorCommonPathPrefix(results.map((r) => r.source));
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
			commonRoot,
			mdptTags,
			stats: {
				inputCount: results.length,
				outputCount: items.length,
				coreCount: items.length,
				tailCount: 0,
				foldedDuplicates: 0,
				rawTokensEstimate,
				compressedTokensEstimate: rawTokensEstimate,
				compressionRatio: 1,
				cpuMs: performance.now() - t0,
			},
		};
	}

	const rawScores = results.map((r, i) => (Number.isFinite(r.score) && r.score > 0 ? r.score : 1 / Math.log2(2 + i)));
	const sMax = Math.max(...rawScores);
	const coreRatio = Math.max(0.25, Math.min(0.85, options.coreRatio ?? DEFAULT_CORE_RATIO));
	const maxCoreChunks = options.coreMaxChunks ?? DEFAULT_CORE_MAX_CHUNKS;
	const scoreKneeRatio = options.scoreKneeRatio ?? DEFAULT_SCORE_KNEE_RATIO;
	const coreBudget = Math.floor(budgetTokens * coreRatio);
	const metaExtraTokens = metadataMode === "full" ? 28 : metadataMode === "mdpt" ? 10 : 3;

	const coreIndices = new Set<number>();
	const coreItems: IBPackRetrievalItem[] = [];
	const coreExactSeen = new Set<string>();
	let coreTokens = 0;
	let coreFoldedDuplicates = 0;

	for (let i = 0; i < results.length; i++) {
		const r = results[i]!;
		const isDirectMedia =
			r.metadata.mediaKind !== undefined ||
			r.metadata.evidenceType === "direct-media" ||
			r.metadata.evidenceType === "image" ||
			DIRECT_MEDIA_EXTENSION.test(r.source);
		const relScore = sMax > 0 ? (rawScores[i] ?? 0) / sMax : 1 / Math.log2(2 + i);
		if (!isDirectMedia && (coreIndices.size >= maxCoreChunks || (i > 0 && relScore < scoreKneeRatio))) continue;
		const clean = r.content.replace(/\s+/gu, " ").trim();
		const exactKey = `${r.source}::${normalizeExactKey(clean)}`;
		if (!isDirectMedia && coreExactSeen.has(exactKey)) {
			coreIndices.add(i);
			coreFoldedDuplicates++;
			continue;
		}
		const tk = estimateIBPackTokens(clean) + metaExtraTokens;
		if (
			isDirectMedia ||
			coreTokens + tk <= coreBudget ||
			(coreItems.length === 0 && tk <= Math.floor(budgetTokens * 0.6))
		) {
			coreIndices.add(i);
			coreExactSeen.add(exactKey);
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

	const tailBudget = Math.max(160, budgetTokens - coreTokens);
	const qTerms = extractQueryTerms(query);
	const qIndex = new Map(qTerms.map((t, i) => [t, i]));
	const qRe = buildQueryRegex(qTerms);

	interface TailBlock {
		readonly resultIndex: number;
		readonly blockOrder: number;
		readonly docId: string;
		readonly text: string;
		readonly mask: number;
		readonly cw: number;
		score: number;
	}

	const allTailBlocks: TailBlock[] = [];
	const blockDf = new Int32Array(qTerms.length);

	for (let i = 0; i < results.length; i++) {
		if (coreIndices.has(i)) continue;
		const r = results[i]!;
		const cw = 1 / Math.log2(2 + i);
		const mbs = splitStructuredMicroBlocks(r.content);
		for (let bi = 0; bi < mbs.length; bi++) {
			const b = mbs[bi]!;
			const mask = scanTermMask(b.text, qRe, qIndex);
			for (let tmp = mask; tmp !== 0; tmp &= tmp - 1) {
				const ti = 31 - Math.clz32(tmp & -tmp);
				blockDf[ti] = (blockDf[ti] ?? 0) + 1;
			}
			allTailBlocks.push({
				resultIndex: i,
				blockOrder: bi,
				docId: r.source,
				text: b.text,
				mask,
				cw,
				score: 0,
			});
		}
	}

	const totalBlocks = allTailBlocks.length;
	const cidf = new Float64Array(qTerms.length);
	for (let ti = 0; ti < qTerms.length; ti++) {
		const df = blockDf[ti] ?? 0;
		cidf[ti] = Math.log(1 + (totalBlocks - df + 0.5) / (df + 0.5));
	}

	for (const b of allTailBlocks) {
		let sc = 0;
		for (let tmp = b.mask; tmp !== 0; tmp &= tmp - 1) sc += cidf[31 - Math.clz32(tmp & -tmp)] ?? 1;
		b.score = (sc + 0.6) * (0.45 + 1.35 * b.cw);
	}

	allTailBlocks.sort((a, b) => b.score - a.score);
	const pool = allTailBlocks.slice(0, 140);
	const subCands: SubmodularCandidate[] = pool.map((b, idx) => ({
		id: idx,
		docId: b.docId,
		score: b.score,
		mask: b.mask,
		cost: Math.max(8, estimateIBPackTokens(b.text) + metaExtraTokens),
		exactKey: normalizeExactKey(b.text),
		rankPrior: b.cw,
		blockOrder: b.blockOrder,
		chunkIndex: b.resultIndex,
	}));

	const chosen = selectSubmodularKnapsack(subCands, cidf, tailBudget, {
		gamma: 0.18,
		costFloor: 32,
		docDecay: 0.45,
		aspectWeight: 1.5,
		dedupExact: true,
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

	const allItems = [...coreItems, ...tailItems].sort((a, b) => a.index - b.index);
	const { commonRoot, relativePaths: mdptTags } = factorCommonPathPrefix(allItems.map((it) => it.result.source));
	const rootTokens =
		metadataMode === "mdpt" && commonRoot !== undefined ? estimateIBPackTokens(`Root: ${commonRoot}`) : 0;
	const compressedTokensEstimate =
		rootTokens + allItems.reduce((sum, it) => sum + estimateIBPackTokens(it.content) + metaExtraTokens, 0);

	return {
		items: allItems,
		commonRoot,
		mdptTags,
		stats: {
			inputCount: results.length,
			outputCount: allItems.length,
			coreCount: coreItems.length,
			tailCount: tailItems.length,
			foldedDuplicates: foldedDuplicates + coreFoldedDuplicates,
			rawTokensEstimate,
			compressedTokensEstimate,
			compressionRatio: rawTokensEstimate / Math.max(1, compressedTokensEstimate),
			cpuMs: performance.now() - t0,
		},
	};
}
