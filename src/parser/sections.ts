const ARTICLE_LINE = /^제\s*\d+(?:의\d+)?\s*[조장절관](?:\s|\(|$)/u;
const MARKDOWN_HEADING = /^#{1,6}\s+(.+?)\s*#*$/u;
const MAX_SECTION_CHARS = 80;

function sectionLabel(line: string): string | undefined {
	const text = line.trim();
	const heading = MARKDOWN_HEADING.exec(text);
	if (heading?.[1] !== undefined) return heading[1].slice(0, MAX_SECTION_CHARS);
	return ARTICLE_LINE.test(text) ? text.slice(0, MAX_SECTION_CHARS) : undefined;
}

export interface SectionIndex {
	readonly headingLines: readonly number[];
	readonly labels: readonly string[];
}

export function buildSectionIndex(lines: readonly string[]): SectionIndex {
	const headingLines: number[] = [];
	const labels: string[] = [];
	for (let index = 0; index < lines.length; index++) {
		const label = sectionLabel(lines[index] ?? "");
		if (label === undefined) continue;
		headingLines.push(index);
		labels.push(label);
	}
	return { headingLines, labels };
}

export function sectionAt(index: SectionIndex, lineIndex: number): string | undefined {
	let low = 0;
	let high = index.headingLines.length - 1;
	let found = -1;
	while (low <= high) {
		const mid = (low + high) >> 1;
		if ((index.headingLines[mid] as number) <= lineIndex) {
			found = mid;
			low = mid + 1;
		} else {
			high = mid - 1;
		}
	}
	return found === -1 ? undefined : index.labels[found];
}
