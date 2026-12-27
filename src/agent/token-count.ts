import { createHash } from "node:crypto";
import { createRequire } from "node:module";

type CountTokensFn = (input: string, options?: { readonly disallowedSpecial?: Set<string> }) => number;

let cachedCountTokens: CountTokensFn | undefined;

function loadCountTokens(): CountTokensFn {
	if (cachedCountTokens === undefined) {
		const mod = createRequire(import.meta.url)("gpt-tokenizer/encoding/o200k_base") as {
			readonly countTokens: CountTokensFn;
		};
		cachedCountTokens = mod.countTokens;
	}
	return cachedCountTokens;
}

const PLAIN_TEXT = { disallowedSpecial: new Set<string>() };
const CACHE_MIN_CHARS = 2_000;
const CACHE_ENTRIES = 64;
const cache = new Map<string, number>();

export function isTokenizerLoaded(): boolean {
	return cachedCountTokens !== undefined;
}

export function estimateTextTokensUpperBound(text: string): number {
	if (text.length === 0) return 0;
	return Math.max(Math.ceil(text.length / 4), Buffer.byteLength(text, "utf8"));
}

export function tokensBeyondCharGuessUpperBound(parts: readonly string[]): number {
	let excess = 0;
	for (const part of parts) {
		if (part.length === 0) continue;
		excess += Math.max(0, Buffer.byteLength(part, "utf8") - Math.ceil(part.length / 4));
	}
	return excess;
}

export function estimateTextTokens(text: string): number {
	if (text.length === 0) return 0;
	return Math.max(Math.ceil(text.length / 4), countText(text));
}

export function tokensBeyondCharGuess(parts: readonly string[]): number {
	let excess = 0;
	for (const part of parts) excess += Math.max(0, countText(part) - Math.ceil(part.length / 4));
	return excess;
}

function countText(text: string): number {
	if (text.length === 0) return 0;
	const countTokens = loadCountTokens();
	if (text.length < CACHE_MIN_CHARS) return countTokens(text, PLAIN_TEXT);
	const key = `${text.length}:${createHash("sha1").update(text).digest("base64")}`;
	const hit = cache.get(key);
	if (hit !== undefined) {
		cache.delete(key);
		cache.set(key, hit);
		return hit;
	}
	const count = countTokens(text, PLAIN_TEXT);
	cache.set(key, count);
	if (cache.size > CACHE_ENTRIES) cache.delete(cache.keys().next().value as string);
	return count;
}
