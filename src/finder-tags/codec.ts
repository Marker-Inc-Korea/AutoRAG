import type { FinderTagColor, FinderTagMatch } from "./types.ts";

export function isValidTagName(value: unknown): value is string {
	return (
		typeof value === "string" &&
		value.trim().length > 0 &&
		!value.includes("\0") &&
		!value.includes("\n") &&
		!value.includes("\r") &&
		Array.from(value).length <= 255
	);
}

function validateTags(tags: readonly string[]): void {
	if (!Array.isArray(tags) || tags.length === 0) throw new TypeError("Expected at least one tag");
	for (const tag of tags) {
		if (!isValidTagName(tag)) throw new TypeError("Invalid Finder tag name");
	}
}

export function parseFinderTag(raw: string): { name: string; color: FinderTagColor | null } {
	const suffix = /\n([0-7])$/.exec(raw);
	const name = suffix ? raw.slice(0, suffix.index) : raw;
	if (!isValidTagName(name)) throw new TypeError("Invalid stored Finder tag");
	return { name, color: suffix ? (Number(suffix[1]) as FinderTagColor) : null };
}

export function escapeSpotlightLiteral(value: string): string {
	return value.replace(/[\\"*]/g, "\\$&");
}

export function buildTagPredicate(tags: readonly string[], match: FinderTagMatch = "any"): string {
	validateTags(tags);
	if (match !== "any" && match !== "all") throw new TypeError("Invalid Finder tag match mode");
	const clauses = tags.map((tag) => `kMDItemUserTags == "${escapeSpotlightLiteral(tag)}"c`);
	return `(${clauses.join(match === "any" ? " || " : " && ")})`;
}

export function validateFinderTagColor(color: unknown): asserts color is FinderTagColor | undefined {
	if (color !== undefined && (typeof color !== "number" || !Number.isInteger(color) || color < 0 || color > 7))
		throw new TypeError("Invalid Finder tag color");
}

export function mergeFinderTags(
	existing: unknown,
	additions: readonly string[],
	color?: FinderTagColor,
): { tags: string[]; changed: boolean } {
	validateTags(additions);
	validateFinderTagColor(color);
	if (!Array.isArray(existing)) throw new TypeError("Expected a Finder tag array");
	const tags: string[] = [];
	const names = new Set<string>();
	for (const raw of existing) {
		if (typeof raw !== "string") throw new TypeError("Expected a stored Finder tag string");
		names.add(parseFinderTag(raw).name.normalize("NFC").toLowerCase());
		tags.push(raw);
	}
	for (const tag of additions) {
		const name = tag.normalize("NFC").toLowerCase();
		if (!names.has(name)) {
			names.add(name);
			tags.push(color === undefined ? tag : `${tag}\n${color}`);
		}
	}
	return { tags, changed: tags.length !== existing.length };
}
