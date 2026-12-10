export interface Periods {
	readonly years: Set<number>;
	readonly months: Set<number>;
	readonly quarters: Set<number>;
}

export const EMPTY_CELL = "-";
const PERIOD_KINDS = ["years", "months", "quarters"] as const;
const PARENTHETICAL = /\([^)]*\)/g;
const MONTH_NAMES = "janfebmaraprmayjunjulaugsepoctnovdec";
const MONTH_NAME =
	"\\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)(?:uary|ruary|ch|il|e|y|ust|t|tember|ober|ember)?\\.?\\s+";
const DAY = new RegExp(`${MONTH_NAME}(\\d{1,2})\\b|월\\s*(\\d{1,2})\\s*일`, "g");
const MONTH = new RegExp(
	`(?<!\\d)(1[0-2]|0?[1-9])\\s*월|(?:19|20)\\d{2}\\s*\\.\\s*(1[0-2]|0?[1-9])(?!\\d|\\.\\d)|(${MONTH_NAME})(?:\\d{1,2}|(?:19|20)\\d{2}[pr]?)\\b`,
	"g",
);
const FUNCTION_WORD = /^(an|and|as|at|by|for|from|in|of|on|or|the|to|with)$/;
const RANGE = /(?:19|20)?(\d{2})년?\s*(?:→|->)\s*'?(?:19|20)?(\d{2})/g;

function foldSpelling(text: string): string {
	return text
		.replace(/[·․‧∙•ㆍ・･]/g, " ")
		.replace(/[⁰¹²³⁴-⁹]+⁾|(?<=\p{L}{2})(?<!\([^)]*)\d{1,2}\)(?=\s|$)/gu, "")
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
	const folded = foldLabel(text).replace(/^[△▲](?=\d)/, "-");
	if (folded === EMPTY_CELL) return folded;
	const bare = folded.replace(/^\(|\)$/g, "");
	const spaced = /\d[.,]?\s+\d/.test(text);
	if (spaced || !/^[-+]?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?%?$/.test(bare) || /^(19|20)\d{2}$/.test(bare)) return undefined;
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
		months: collect(MONTH, ([, korean, dotted, english]) =>
			english ? MONTH_NAMES.indexOf(english.slice(0, 3)) / 3 + 1 : Number(korean ?? dotted),
		),
		quarters: collect(
			/(?<!\d)([1-4])\s*(?:\/\s*4|분기)|(?<![a-z])q\s*([1-4])(?!\d)|(?<![\d~-])([1-4])qp?(?![a-z\d])/g,
			([, korean, latin, leading]) => Number(korean ?? latin ?? leading),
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

function wholeWords(name: string, notBefore = ""): RegExp {
	const spelled = [...name].map((char) => char.replace(/[\\^$.*+?()[\]{}|/]/, "\\$&")).join("\\s*");
	return new RegExp(`(?<![\\p{L}\\p{N}])${spelled}(?![\\p{L}\\p{N}]${notBefore})`, "u");
}

export function mentions(label: string, identifier: string): boolean {
	const spelled = foldSpelling(label);
	const withoutNote = identifier.replace(PARENTHETICAL, "");
	return wholeWords(identifier).test(spelled) || wholeWords(withoutNote, "|\\s*\\(").test(spelled);
}

export function labelWords(label: string): string[] {
	return label
		.replace(/(?<!\S)([가-힣])\s+(?=[가-힣](?!\S))/g, "$1")
		.split(/\s+/)
		.map((word) =>
			foldLabel(word)
				.replace(/^(?:[a-z]|\d{1,2})\.(?=\p{L})/u, "")
				.replace(/^[([<]+|[)\]>,;:]+$/g, ""),
		)
		.filter((word) => /[\p{L}\p{N}]{2}/u.test(word) && !FUNCTION_WORD.test(word));
}

export function isDated(periods: Periods): boolean {
	return PERIOD_KINDS.some((kind) => periods[kind].size > 0);
}

function isUndated(text: string): boolean {
	return !isDated(parsePeriods(text));
}

export interface QuestionWords {
	readonly printed: readonly string[];
	readonly unprinted: readonly string[];
}

export function printedIn(question: string): (word: string) => boolean {
	const asked = foldLabel(question);
	return (word) => (/^[a-z]/.test(word) ? wholeWords(word).test(foldSpelling(question)) : asked.includes(word));
}

export function questionWords(question: string, label: string): QuestionWords {
	const words = labelWords(label).filter(isUndated);
	const prints = printedIn(question);
	return { printed: words.filter(prints), unprinted: words.filter((word) => !prints(word)) };
}

function isSubset(part: readonly string[], whole: readonly string[]): boolean {
	return part.every((word) => whole.includes(word));
}

export function fitsQuestionLess(cell: QuestionWords, other: QuestionWords): boolean {
	const printedBoth = isSubset(cell.printed, other.printed);
	const fewerPrinted = printedBoth && cell.printed.length < other.printed.length;
	const samePrinted = printedBoth && cell.printed.length === other.printed.length;
	const moreUnprinted = isSubset(other.unprinted, cell.unprinted) && other.unprinted.length < cell.unprinted.length;
	return fewerPrinted || (samePrinted && moreUnprinted);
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
		questionWords(question, label).printed.length > 0 ||
		identifiers.some((identifier) => asked.includes(identifier) && mentions(label, identifier));
	return !printed && others.some(whole);
}

export function namesAnother(question: string, label: string, others: readonly string[]): boolean {
	const asked = foldLabel(question);
	const mine = foldLabel(label);
	return others.map(foldLabel).some((other) => {
		const bare = other.replace(/^\((.+)\)$/, "$1");
		const longer = mine.length > 1 && other.includes(mine) && !asked.replaceAll(other, "").includes(mine);
		return other !== mine && bare.length > 1 && printedIn(question)(bare) && (bare !== other || longer);
	});
}

export function sharesItsOnlyPrintedPart(question: string, label: string, others: readonly string[]): boolean {
	const asked = foldLabel(question);
	const mine = foldLabel(label).replace(PARENTHETICAL, "");
	let part = "";
	for (let start = 0; start < mine.length && !asked.includes(mine); start++) {
		for (let end = mine.length; end - start > Math.max(1, part.length); end--) {
			const piece = mine.slice(start, end);
			if (/^\p{L}+$/u.test(piece) && asked.includes(piece)) part = piece;
		}
	}
	return part !== "" && others.some((other) => foldLabel(other).includes(part));
}

export function contradicts(question: string, label: string): boolean {
	return [DAY, RANGE].some((pattern) => {
		const read = (text: string) =>
			[...foldSpelling(text).matchAll(pattern)].map((match) => match.slice(1).filter(Boolean).join("→"));
		const asked = read(question);
		const printed = read(label);
		return asked.length > 0 && printed.length > 0 && !printed.every((each) => asked.includes(each));
	});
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
		if (wanted.size === 0) return cell[kind].size === 0;
		const wholeYear = kind !== "years" && cell.years.size > 0 && columns.some((column) => column[kind].size > 0);
		const captioned = caption[kind].size === 1 ? caption[kind] : cell[kind];
		const carried = cell[kind].size > 0 || wholeYear ? cell[kind] : captioned;
		return [...carried].some((value) => wanted.has(value)) && [...cell[kind]].every((value) => wanted.has(value));
	});
}

export function sharesPeriod(stated: Periods, label: Periods): boolean {
	return PERIOD_KINDS.some((kind) => [...label[kind]].some((value) => stated[kind].has(value)));
}
