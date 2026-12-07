export interface CitedLineRange {
	readonly lineStart?: number;
	readonly lineEnd?: number;
}

const NUMBER = String.raw`(\d{1,6})`;
const RANGE_JOINER = String.raw`\s*[-–~]\s*`;

const LINE_REFERENCES: readonly RegExp[] = [
	new RegExp(String.raw`\blines?\s*${NUMBER}(?:${RANGE_JOINER}${NUMBER})?`, "giu"),
	new RegExp(String.raw`\bL${NUMBER}(?:${RANGE_JOINER}L?${NUMBER})?\b`, "gu"),
	new RegExp(String.raw`${NUMBER}(?:${RANGE_JOINER}${NUMBER})?\s*(?:번째\s*)?[줄행]`, "gu"),
];

function claimedLines(prose: string): number[] {
	const found: { index: number; numbers: number[] }[] = [];
	for (const pattern of LINE_REFERENCES) {
		for (const match of prose.matchAll(pattern)) {
			const numbers = match
				.slice(1)
				.filter((value): value is string => value !== undefined)
				.map(Number);
			found.push({ index: match.index ?? 0, numbers });
		}
	}
	return found.sort((a, b) => a.index - b.index).flatMap((entry) => entry.numbers);
}

export function findUnverifiedLineClaims(prose: string, cited: readonly CitedLineRange[]): number[] {
	const ranges = cited.flatMap((range) =>
		range.lineStart === undefined ? [] : [{ start: range.lineStart, end: range.lineEnd ?? range.lineStart }],
	);
	if (ranges.length === 0) return [];
	const unverified: number[] = [];
	for (const line of claimedLines(prose)) {
		if (ranges.some((range) => line >= range.start && line <= range.end)) continue;
		if (!unverified.includes(line)) unverified.push(line);
	}
	return unverified;
}

export interface CitedPageRange {
	readonly pageStart?: number;
	readonly pageEnd?: number;
}

const PAGE_REFERENCES: readonly RegExp[] = [
	new RegExp(String.raw`\bpages?\s*${NUMBER}(?:${RANGE_JOINER}${NUMBER})?`, "giu"),
	new RegExp(String.raw`\bpp?\.\s*${NUMBER}(?:${RANGE_JOINER}${NUMBER})?`, "giu"),
	new RegExp(String.raw`${NUMBER}(?:${RANGE_JOINER}${NUMBER})?\s*(?:페이지|쪽)`, "gu"),
];

function claimedPages(prose: string): number[] {
	const found: { index: number; numbers: number[] }[] = [];
	for (const pattern of PAGE_REFERENCES) {
		for (const match of prose.matchAll(pattern)) {
			const numbers = match
				.slice(1)
				.filter((value): value is string => value !== undefined)
				.map(Number);
			found.push({ index: match.index ?? 0, numbers });
		}
	}
	return found.sort((a, b) => a.index - b.index).flatMap((entry) => entry.numbers);
}

export function findUnverifiedPageClaims(prose: string, cited: readonly CitedPageRange[]): number[] {
	const ranges = cited.flatMap((range) =>
		range.pageStart === undefined ? [] : [{ start: range.pageStart, end: range.pageEnd ?? range.pageStart }],
	);
	if (ranges.length === 0) return [];
	const unverified: number[] = [];
	for (const page of claimedPages(prose)) {
		if (ranges.some((range) => page >= range.start && page <= range.end)) continue;
		if (!unverified.includes(page)) unverified.push(page);
	}
	return unverified;
}
