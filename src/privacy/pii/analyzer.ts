import { normalizeForPii, remapSpanToSource } from "./normalize.ts";
import { BUILTIN_PII_RECOGNIZERS, type PiiEntityType, type PiiLanguage, type PiiRecognizer } from "./recognizers.ts";

export interface PiiSpan {
	readonly entityType: PiiEntityType;
	readonly start: number;
	readonly end: number;
	readonly score: number;
	readonly recognizerName: string;
	readonly contextBoosted: boolean;
}

export interface ContextEnhancerConfig {
	readonly similarityFactor?: number;
	readonly minScoreWithContext?: number;
	readonly prefixTokens?: number;
	readonly suffixTokens?: number;
	readonly maxCharWindow?: number;
}

export interface AnalyzePiiOptions {
	readonly languages?: readonly PiiLanguage[];
	readonly entities?: readonly string[];
	readonly excludeEntities?: readonly string[];
	readonly scoreThreshold?: number;
	readonly context?: readonly string[];
	readonly customRecognizers?: readonly PiiRecognizer[];
	readonly contextEnhancer?: ContextEnhancerConfig;
}

export const DEFAULT_SCORE_THRESHOLD = 0.35;
const DEFAULT_SIMILARITY_FACTOR = 0.35;
const DEFAULT_MIN_SCORE_WITH_CONTEXT = 0.4;
const DEFAULT_PREFIX_TOKENS = 5;
const DEFAULT_SUFFIX_TOKENS = 2;
const DEFAULT_MAX_CHAR_WINDOW = 64;

const ASCII_WORD_RE = /^[a-z0-9]+$/i;

function selectRecognizers(options: AnalyzePiiOptions): readonly PiiRecognizer[] {
	const selectedLanguages =
		options.languages === undefined || options.languages.length === 0 ? (["auto"] as const) : options.languages;
	const includeAllLanguages = selectedLanguages.includes("auto");
	const allowSet = options.entities === undefined ? undefined : new Set(options.entities);
	const denySet = options.excludeEntities === undefined ? undefined : new Set(options.excludeEntities);
	const pool =
		options.customRecognizers === undefined || options.customRecognizers.length === 0
			? BUILTIN_PII_RECOGNIZERS
			: [...BUILTIN_PII_RECOGNIZERS, ...options.customRecognizers];

	return pool.filter((recognizer) => {
		if (!includeAllLanguages && recognizer.scope !== "universal" && !selectedLanguages.includes(recognizer.scope)) {
			return false;
		}
		if (allowSet !== undefined && !allowSet.has(recognizer.entityType)) return false;
		if (denySet?.has(recognizer.entityType)) return false;
		return true;
	});
}

function globalClone(regex: RegExp): RegExp {
	const flags = regex.flags.includes("g") ? regex.flags : `${regex.flags}g`;
	return new RegExp(regex.source, flags);
}

function trimToTokenCount(segment: string, maxTokens: number, fromEnd: boolean): string {
	if (maxTokens <= 0 || segment.length === 0) return "";
	const matches = [...segment.matchAll(/[^\s,.;:!?()[\]{}<>"'""''/\\]+/g)];
	if (matches.length <= maxTokens) return segment;
	if (fromEnd) {
		const anchor = matches[matches.length - maxTokens]!;
		return segment.slice(anchor.index ?? 0);
	}
	const last = matches[maxTokens - 1]!;
	return segment.slice(0, (last.index ?? 0) + last[0].length);
}

function extractSurroundingWindow(
	text: string,
	start: number,
	end: number,
	prefixTokens: number,
	suffixTokens: number,
	maxCharWindow: number,
): string {
	const rawPrefix = text.slice(Math.max(0, start - maxCharWindow), start);
	const linePrefix = rawPrefix.includes("\n") ? rawPrefix.slice(rawPrefix.lastIndexOf("\n") + 1) : rawPrefix;
	const prefix = trimToTokenCount(linePrefix, prefixTokens, true);

	const rawSuffix = text.slice(end, Math.min(text.length, end + maxCharWindow));
	const lineSuffix = rawSuffix.includes("\n") ? rawSuffix.slice(0, rawSuffix.indexOf("\n")) : rawSuffix;
	const suffix = trimToTokenCount(lineSuffix, suffixTokens, false);

	return `${prefix} ${suffix}`.toLowerCase();
}

function escapeRegExp(value: string): string {
	return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function windowMatchesKeyword(windowLower: string, keyword: string): boolean {
	const normalized = keyword.trim().toLowerCase();
	if (normalized.length === 0) return false;
	if (ASCII_WORD_RE.test(normalized)) {
		return new RegExp(`(?<![a-z0-9])${escapeRegExp(normalized)}(?![a-z0-9])`, "i").test(windowLower);
	}
	return windowLower.includes(normalized);
}

function hasMatchingContext(
	text: string,
	start: number,
	end: number,
	keywords: readonly string[],
	config: ContextEnhancerConfig | undefined,
): boolean {
	if (keywords.length === 0) return false;
	const prefixTokens = config?.prefixTokens ?? DEFAULT_PREFIX_TOKENS;
	const suffixTokens = config?.suffixTokens ?? DEFAULT_SUFFIX_TOKENS;
	const maxCharWindow = config?.maxCharWindow ?? DEFAULT_MAX_CHAR_WINDOW;
	const windowLower = extractSurroundingWindow(text, start, end, prefixTokens, suffixTokens, maxCharWindow);
	return keywords.some((keyword) => windowMatchesKeyword(windowLower, keyword));
}

function spansOverlap(a: PiiSpan, b: PiiSpan): boolean {
	return a.start < b.end && b.start < a.end;
}

export function resolveSpanConflicts(spans: readonly PiiSpan[]): PiiSpan[] {
	if (spans.length <= 1) return [...spans];
	const indexed = spans.map((span, order) => ({ span, order }));
	indexed.sort((a, b) => {
		if (b.span.score !== a.span.score) return b.span.score - a.span.score;
		const lengthDiff = b.span.end - b.span.start - (a.span.end - a.span.start);
		if (lengthDiff !== 0) return lengthDiff;
		if (a.span.start !== b.span.start) return a.span.start - b.span.start;
		return a.order - b.order;
	});

	const kept: PiiSpan[] = [];
	for (const { span } of indexed) {
		if (kept.some((existing) => spansOverlap(existing, span))) continue;
		kept.push(span);
	}
	return kept.sort((a, b) => a.start - b.start || a.end - b.end);
}

export function analyzePii(text: string, options: AnalyzePiiOptions = {}): PiiSpan[] {
	if (text.length === 0) return [];
	const normalized = normalizeForPii(text);
	const scanText = normalized.text;
	if (scanText.length === 0) return [];

	const threshold = options.scoreThreshold ?? DEFAULT_SCORE_THRESHOLD;
	const similarityFactor = options.contextEnhancer?.similarityFactor ?? DEFAULT_SIMILARITY_FACTOR;
	const minScoreWithContext = options.contextEnhancer?.minScoreWithContext ?? DEFAULT_MIN_SCORE_WITH_CONTEXT;
	const extraContext = options.context ?? [];
	const recognizers = selectRecognizers(options);
	const candidates: PiiSpan[] = [];

	for (const recognizer of recognizers) {
		const mergedContext =
			recognizer.context === undefined && extraContext.length === 0
				? []
				: [...(recognizer.context ?? []), ...extraContext];

		for (const pattern of recognizer.patterns) {
			const regex = globalClone(pattern.regex);
			for (const match of scanText.matchAll(regex)) {
				const fullMatch = match[0];
				const fullStart = match.index;
				if (fullMatch.length === 0 || fullStart === undefined) continue;

				let raw = fullMatch;
				let start = fullStart;
				if (pattern.captureGroup !== undefined) {
					const captured = match[pattern.captureGroup];
					if (captured === undefined || captured.length === 0) continue;
					const offsetInFull = fullMatch.lastIndexOf(captured);
					if (offsetInFull < 0) continue;
					raw = captured;
					start = fullStart + offsetInFull;
				}
				const end = start + raw.length;
				let score = pattern.score;

				if (recognizer.validate !== undefined) {
					const validation = recognizer.validate(raw);
					if (validation === false) continue;
					if (validation === true) {
						score = recognizer.validatedScore ?? 1;
					}
				}

				let contextBoosted = false;
				if (score < 1 && mergedContext.length > 0) {
					if (hasMatchingContext(scanText, start, end, mergedContext, options.contextEnhancer)) {
						score = Math.min(1, Math.max(score + similarityFactor, minScoreWithContext));
						contextBoosted = true;
					}
				}

				if (score < threshold) continue;
				const remapped = remapSpanToSource(start, end, normalized);
				candidates.push({
					entityType: recognizer.entityType,
					start: remapped.start,
					end: remapped.end,
					score,
					recognizerName: recognizer.name,
					contextBoosted,
				});
			}
		}
	}

	return resolveSpanConflicts(candidates);
}
