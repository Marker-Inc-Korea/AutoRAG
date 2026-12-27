import { type AnonymizePiiOptions, anonymizePii, type PiiVault } from "../privacy/pii/index.ts";

export type { PiiLanguage } from "../privacy/pii/index.ts";

export interface RedactOptions extends AnonymizePiiOptions {
	readonly vault?: PiiVault;
}

export interface AsyncRedactOptions extends RedactOptions {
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

function result(text: string, counts: Record<string, number>): RedactTextResult {
	const totalRedacted = Object.values(counts).reduce((sum, count) => sum + count, 0);
	return { text, counts, totalRedacted };
}

export function redactText(text: string, options: RedactOptions = {}): RedactTextResult {
	if (options.vault !== undefined) {
		const anonymized = options.vault.anonymize(text);
		return { text: anonymized.text, counts: anonymized.counts, totalRedacted: anonymized.totalRedacted };
	}
	const anonymized = anonymizePii(text, options);
	return { text: anonymized.text, counts: anonymized.counts, totalRedacted: anonymized.totalRedacted };
}

function mergeCounts(into: Record<string, number>, from: RedactionCounts): void {
	for (const [label, count] of Object.entries(from)) into[label] = (into[label] ?? 0) + count;
}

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
