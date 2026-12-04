import { PII_RULES, type PiiLanguage, type PiiRule } from "./pii-rules.ts";

export type { PiiLanguage } from "./pii-rules.ts";

export interface RedactOptions {
	/** Languages whose rules apply on top of the universal rules. Default `["auto"]` applies every language. */
	readonly languages?: readonly PiiLanguage[];
}

export interface AsyncRedactOptions extends RedactOptions {
	/** Local NER/LLM augmentation run after the rule pass; return the text with remaining PII removed. */
	readonly customRedactor?: (text: string) => Promise<string>;
}

export interface RedactionCounts {
	readonly [label: string]: number;
}

export interface RedactTextResult {
	readonly text: string;
	readonly counts: RedactionCounts;
	readonly totalRedacted: number;
}

export interface RedactJsonResult<T> {
	readonly value: T;
	readonly counts: RedactionCounts;
	readonly totalRedacted: number;
}

function activeRules(languages: readonly PiiLanguage[] | undefined): readonly PiiRule[] {
	const selected = languages === undefined || languages.length === 0 ? ["auto" as const] : languages;
	if (selected.includes("auto")) return PII_RULES;
	return PII_RULES.filter((rule) => rule.scope === "universal" || selected.includes(rule.scope));
}

function result(text: string, counts: Record<string, number>): RedactTextResult {
	const totalRedacted = Object.values(counts).reduce((sum, count) => sum + count, 0);
	return { text, counts, totalRedacted };
}

export function redactText(text: string, options: RedactOptions = {}): RedactTextResult {
	const counts: Record<string, number> = {};
	let current = text;
	for (const rule of activeRules(options.languages)) {
		current = current.replace(rule.pattern, (match) => {
			if (rule.validate !== undefined && !rule.validate(match)) return match;
			counts[rule.label] = (counts[rule.label] ?? 0) + 1;
			return `[${rule.label}]`;
		});
	}
	return result(current, counts);
}

function mergeCounts(into: Record<string, number>, from: RedactionCounts): void {
	for (const [label, count] of Object.entries(from)) into[label] = (into[label] ?? 0) + count;
}

/** Redacts every string value (never keys) in arbitrary JSON, preserving structure and non-string leaves. */
export function redactJson<T>(value: T, options: RedactOptions = {}): RedactJsonResult<T> {
	const counts: Record<string, number> = {};
	const walk = (node: unknown): unknown => {
		if (typeof node === "string") {
			const redacted = redactText(node, options);
			mergeCounts(counts, redacted.counts);
			return redacted.text;
		}
		if (Array.isArray(node)) return node.map(walk);
		if (typeof node === "object" && node !== null) {
			return Object.fromEntries(Object.entries(node).map(([key, child]) => [key, walk(child)]));
		}
		return node;
	};
	const redacted = walk(value) as T;
	return { value: redacted, counts, totalRedacted: Object.values(counts).reduce((sum, count) => sum + count, 0) };
}

export async function redactTextAsync(text: string, options: AsyncRedactOptions = {}): Promise<RedactTextResult> {
	const ruled = redactText(text, options);
	if (options.customRedactor === undefined) return ruled;
	const augmented = await options.customRedactor(ruled.text);
	if (augmented === ruled.text) return ruled;
	return result(augmented, { ...ruled.counts, CUSTOM: 1 });
}

export async function redactJsonAsync<T>(value: T, options: AsyncRedactOptions = {}): Promise<RedactJsonResult<T>> {
	const counts: Record<string, number> = {};
	const walk = async (node: unknown): Promise<unknown> => {
		if (typeof node === "string") {
			const redacted = await redactTextAsync(node, options);
			mergeCounts(counts, redacted.counts);
			return redacted.text;
		}
		if (Array.isArray(node)) return Promise.all(node.map(walk));
		if (typeof node === "object" && node !== null) {
			const entries = await Promise.all(Object.entries(node).map(async ([key, child]) => [key, await walk(child)]));
			return Object.fromEntries(entries);
		}
		return node;
	};
	const redacted = (await walk(value)) as T;
	return { value: redacted, counts, totalRedacted: Object.values(counts).reduce((sum, count) => sum + count, 0) };
}
