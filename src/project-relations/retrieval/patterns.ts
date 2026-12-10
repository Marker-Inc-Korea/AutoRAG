import type { ClueKind } from "../types.ts";

export interface LineMatch {
	readonly kind: ClueKind;
	readonly value: string;
}

const FILE_EXTENSIONS = "pdf|docx?|xlsx?|pptx?|hwpx?|txt|md|csv|zip|png|jpe?g|eml|key|numbers|pages";
const FILE_REFERENCE = new RegExp(`[^\\s"'<>()\\[\\]{}:,;]+\\.(?:${FILE_EXTENSIONS})(?![\\p{L}\\p{N}])`, "giu");
const IDENTIFIER = /(?<![\p{L}\p{N}_-])(?=[A-Z0-9_-]*[A-Z])[A-Z0-9]{2,12}(?:[-_][A-Z0-9]+){1,4}(?![\p{L}\p{N}_-])/gu;
const LABELLED_IDENTIFIER =
	/(?<![\p{L}\p{N}])(?:식별자|프로젝트\s?코드|과제\s?코드|코드|문서\s?번호|관리\s?번호|계약\s?번호|발주\s?번호|PO|ID)\s*[:：]\s*([^\s,;]+)/iu;
const DATE_TOKEN =
	"(?:\\d{4}[-./]\\s?\\d{1,2}[-./]\\s?\\d{1,2}\\.?|\\d{4}년\\s?\\d{1,2}월(?:\\s?\\d{1,2}일)?|\\d{1,2}월\\s?\\d{1,2}일)";
const DATE_RANGE = new RegExp(`(${DATE_TOKEN})\\s*(?:~|〜|–|—|부터|-\\s)\\s*(${DATE_TOKEN})(?:\\s*까지)?`, "gu");
const DATE = new RegExp(DATE_TOKEN, "gu");
const LABELLED: readonly { readonly kind: ClueKind; readonly pattern: RegExp }[] = [
	{ kind: "customer", pattern: /(?:고객사|고객|발주처|클라이언트|customer|client)\s*[:：]\s*(.+)/iu },
	{ kind: "project_name", pattern: /(?:프로젝트명|프로젝트|과제명|사업명|project)\s*[:：]\s*(.+)/iu },
	{ kind: "task", pattern: /(?:업무명|업무|건명|작업명|task)\s*[:：]\s*(.+)/iu },
	{ kind: "period", pattern: /(?:기간|일정|납기|period)\s*[:：]\s*(.+)/iu },
];

export function matchLine(line: string): LineMatch[] {
	const matches: LineMatch[] = [];
	const seen = new Set<string>();
	const push = (kind: ClueKind, value: string): void => {
		const trimmed = value.trim();
		const key = `${kind}\0${trimmed}`;
		if (trimmed.length === 0 || seen.has(key)) return;
		seen.add(key);
		matches.push({ kind, value: trimmed });
	};
	for (const { kind, pattern } of LABELLED) {
		const match = pattern.exec(line);
		if (match?.[1] !== undefined) push(kind, match[1]);
	}
	const labelledIdentifier = LABELLED_IDENTIFIER.exec(line)?.[1];
	if (labelledIdentifier !== undefined) push("identifier", labelledIdentifier);
	const fileReferences: string[] = [];
	for (const match of line.matchAll(FILE_REFERENCE)) {
		fileReferences.push(match[0]);
		push("file_reference", match[0]);
	}
	for (const match of line.matchAll(IDENTIFIER)) {
		if (fileReferences.some((reference) => reference.includes(match[0]))) continue;
		push("identifier", match[0]);
	}
	const rangeSpans: (readonly [number, number])[] = [];
	for (const match of line.matchAll(DATE_RANGE)) {
		push("period", `${match[1]} ~ ${match[2]}`);
		rangeSpans.push([match.index, match.index + match[0].length]);
	}
	for (const match of line.matchAll(DATE)) {
		if (rangeSpans.some(([start, end]) => match.index >= start && match.index < end)) continue;
		push("period", match[0]);
	}
	return matches;
}
