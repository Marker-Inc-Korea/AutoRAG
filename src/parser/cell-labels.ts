export interface Periods {
	readonly years: Set<number>;
	readonly months: Set<number>;
	readonly quarters: Set<number>;
}

export const EMPTY_CELL = "-";
const PERIOD_KINDS = ["years", "months", "quarters"] as const;
const PARENTHETICAL = /\([^)]*\)/g;

function foldSpelling(text: string): string {
	return text
		.replace(/[·․‧∙•ㆍ・･]/g, " ")
		.normalize("NFKC")
		.replace(/[‘’`´]/g, "'")
		.replace(/[‐-―−]/g, "-")
		.replace(/[∼〜]/g, "~")
		.toLowerCase();
}

export function foldLabel(text: string): string {
	return foldSpelling(text).replace(/\s+/g, "");
}

export function parseCellNumber(text: string): string | undefined {
	const folded = foldLabel(text);
	if (folded === EMPTY_CELL) return folded;
	if (!/^[-+]?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?%?$/.test(folded) || /^(19|20)\d{2}$/.test(folded)) return undefined;
	return folded.replace(/[,%+]/g, "");
}

export function parsePeriods(text: string): Periods {
	const spelled = foldSpelling(text)
		.replace(/\d+\s*~\s*\d+\s*월/g, "")
		.replace(/\d{4}\s*=\s*\d+/g, "");
	const collect = (pattern: RegExp, toValue: (match: RegExpMatchArray) => number) =>
		new Set([...spelled.matchAll(pattern)].map(toValue));
	return {
		years: collect(/(?<!\d)(?:((?:19|20)\d{2})|'(\d{2}))(?!\d)/g, ([, full, short]) =>
			full ? Number(full) : Number(short) + (Number(short) < 50 ? 2000 : 1900),
		),
		months: collect(/(?<!\d)(1[0-2]|0?[1-9])\s*월/g, ([, month]) => Number(month)),
		quarters: collect(/(?<!\d)([1-4])\s*(?:\/\s*4|분기)|(?<![a-z])q\s*([1-4])(?!\d)/g, ([, korean, latin]) =>
			Number(korean ?? latin),
		),
	};
}

export function foldIdentifiers(identifiers: readonly string[]): string[] {
	return identifiers
		.map((identifier) =>
			foldLabel(identifier)
				.replace(/(?<=[^\d(])\d{1,2}\)$/, "")
				.replace(/^\(([^()]*[\p{L}\p{N}]{2}[^()]*)\)$/u, "$1"),
		)
		.filter((identifier) => identifier.replace(PARENTHETICAL, "") !== "");
}

export function mentions(label: string, identifier: string): boolean {
	const spelled = foldSpelling(label);
	const asWholeWords = (name: string) =>
		new RegExp(
			`(?<![\\p{L}\\p{N}])${[...name].map((char) => char.replace(/[\\^$.*+?()[\]{}|/]/, "\\$&")).join("\\s*")}(?![\\p{L}\\p{N}])`,
			"u",
		).test(spelled);
	return asWholeWords(identifier) || asWholeWords(identifier.replace(PARENTHETICAL, ""));
}

export function labelWords(label: string): string[] {
	return label
		.split(/\s+/)
		.map(foldLabel)
		.filter((word) => /[\p{L}\p{N}]{2}/u.test(word));
}

function isUndated(text: string): boolean {
	return PERIOD_KINDS.every((kind) => parsePeriods(text)[kind].size === 0);
}

export function printedWords(question: string, label: string): string[] {
	const asked = foldLabel(question);
	return labelWords(label).filter((word) => isUndated(word) && asked.includes(word));
}

export function prefersAnother(
	question: string,
	identifiers: readonly string[],
	label: string,
	others: readonly string[],
): boolean {
	const asked = foldLabel(question);
	const whole = (text: string) => {
		const folded = foldLabel(text).replace(PARENTHETICAL, "");
		return folded.length > 1 && isUndated(text) && asked.includes(folded);
	};
	const printed =
		whole(label) ||
		printedWords(question, label).length > 0 ||
		identifiers.some((identifier) => asked.includes(identifier) && mentions(label, identifier));
	return !printed && others.some(whole);
}

export function statedPeriods(question: string, proposed: readonly string[]): Periods {
	const asked = parsePeriods(question);
	const fallback = parsePeriods(proposed.join(" "));
	const pick = (kind: (typeof PERIOD_KINDS)[number]) => (asked[kind].size > 0 ? asked[kind] : fallback[kind]);
	return { years: pick("years"), months: pick("months"), quarters: pick("quarters") };
}

export function mergePeriods(a: Periods, b: Periods): Periods {
	return {
		years: new Set([...a.years, ...b.years]),
		months: new Set([...a.months, ...b.months]),
		quarters: new Set([...a.quarters, ...b.quarters]),
	};
}

export function periodsFit(stated: Periods, cell: Periods, caption: Periods, columns: readonly Periods[]): boolean {
	return PERIOD_KINDS.every((kind) => {
		const wanted = stated[kind];
		const carried = cell[kind].size > 0 ? cell[kind] : caption[kind];
		if (wanted.size === 0) return cell[kind].size === 0;
		if (carried.size === 0) return columns.every((column) => column[kind].size === 0);
		const named = [...carried].some((value) => wanted.has(value));
		return named && [...cell[kind]].every((value) => wanted.has(value));
	});
}

export function sharesPeriod(stated: Periods, label: Periods): boolean {
	return PERIOD_KINDS.some((kind) => [...label[kind]].some((value) => stated[kind].has(value)));
}
