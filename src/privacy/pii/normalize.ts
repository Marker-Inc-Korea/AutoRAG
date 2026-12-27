export interface NormalizedPiiText {
	readonly text: string;
	readonly startOffsets: readonly number[] | null;
	readonly endOffsets: readonly number[] | null;
}

const LETTER_RE = /\p{L}/u;

function isInvisibleCode(code: number): boolean {
	return (
		code === 0x00ad ||
		(code >= 0x200b && code <= 0x200f) ||
		(code >= 0x202a && code <= 0x202e) ||
		(code >= 0x2060 && code <= 0x206f) ||
		code === 0xfeff
	);
}

function isCombiningCode(code: number): boolean {
	return code >= 0x0300 && code <= 0x036f;
}

function isDashFoldCode(code: number): boolean {
	return (code >= 0x2010 && code <= 0x2015) || code === 0x2212 || code === 0xff0d;
}

function needsNormalization(source: string): boolean {
	for (let i = 0; i < source.length; i++) {
		const code = source.charCodeAt(i);
		if (
			isInvisibleCode(code) ||
			isCombiningCode(code) ||
			isDashFoldCode(code) ||
			code === 0x3000 ||
			(code >= 0xff01 && code <= 0xff5e)
		) {
			return true;
		}
	}
	return false;
}

export function normalizeForPii(source: string): NormalizedPiiText {
	if (!needsNormalization(source)) {
		return { text: source, startOffsets: null, endOffsets: null };
	}

	const chars: string[] = [];
	const startOffsets: number[] = [];
	const endOffsets: number[] = [];
	let prevWasLetter = false;

	for (let i = 0; i < source.length; ) {
		const codePoint = source.codePointAt(i)!;
		const step = codePoint > 0xffff ? 2 : 1;
		const rawChar = source.slice(i, i + step);

		if (isInvisibleCode(codePoint)) {
			i += step;
			continue;
		}
		if (isCombiningCode(codePoint) && !prevWasLetter) {
			i += step;
			continue;
		}

		const folded = isDashFoldCode(codePoint) ? "-" : codePoint === 0x3000 ? " " : rawChar.normalize("NFKC");

		for (let j = 0; j < folded.length; j++) {
			chars.push(folded[j]!);
			startOffsets.push(i);
			endOffsets.push(i + step);
		}
		prevWasLetter = LETTER_RE.test(rawChar);
		i += step;
	}

	return { text: chars.join(""), startOffsets, endOffsets };
}

export function remapSpanToSource(
	start: number,
	end: number,
	normalized: NormalizedPiiText,
): { readonly start: number; readonly end: number } {
	if (normalized.startOffsets === null || normalized.endOffsets === null || end <= start) {
		return { start, end };
	}
	const mappedStart = normalized.startOffsets[start] ?? start;
	const mappedEnd = normalized.endOffsets[end - 1] ?? end;
	return { start: mappedStart, end: mappedEnd };
}
