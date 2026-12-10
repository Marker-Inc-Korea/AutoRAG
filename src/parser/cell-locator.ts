import type { PagePointBox, PageWord, PageWords } from "./cell-words.ts";

export interface CellProposal {
	readonly value: string;
	readonly identifiers: readonly string[];
	readonly periods: readonly string[];
}

export type CellAbstainReason = "no-identifiers" | "value-not-on-page" | "no-cell-matches-names" | "ambiguous-cells";

export interface LocatedCell {
	readonly cell: PagePointBox;
	readonly row: PagePointBox;
	readonly column: PagePointBox;
	readonly table: PagePointBox;
	readonly rowLabel: string;
	readonly columnLabel: string;
}

export type CellLocation =
	| ({ readonly found: true } & LocatedCell)
	| { readonly found: false; readonly reason: CellAbstainReason };

interface Phrase extends PagePointBox {
	readonly text: string;
	readonly number: string | undefined;
}

interface Line {
	readonly mid: number;
	readonly phrases: readonly Phrase[];
	readonly dataStart: number;
}

interface Column {
	x0: number;
	x1: number;
	position: number;
	leafLine: number | undefined;
	periods: Periods;
	readonly chain: string[];
}

interface Table {
	readonly first: number;
	readonly last: number;
	readonly top: number;
	readonly columns: readonly Column[];
	readonly caption: string;
}

interface Periods {
	readonly years: Set<number>;
	readonly months: Set<number>;
	readonly quarters: Set<number>;
}

type VerticalExtent = Pick<PagePointBox, "y0" | "y1">;

const PERIOD_KINDS = ["years", "months", "quarters"] as const;
const MAX_ROW_GAP_EM = 3.5;
const MAX_OUTER_LABELS = 2;
const EMPTY_CELL = "-";
const PARENTHETICAL = /\([^)]*\)/g;

export function foldLabel(text: string): string {
	return text
		.replace(/[·․‧∙•]/g, "")
		.normalize("NFKC")
		.replace(/[‘’`´]/g, "'")
		.replace(/[‐-―−]/g, "-")
		.replace(/[∼〜]/g, "~")
		.replace(/\s+/g, "")
		.toLowerCase();
}

export function parseCellNumber(text: string): string | undefined {
	const folded = foldLabel(text);
	if (folded === EMPTY_CELL) return folded;
	if (!/^[-+]?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?%?$/.test(folded) || /^(19|20)\d{2}$/.test(folded)) return undefined;
	return folded.replace(/[,%+]/g, "");
}

export function parsePeriods(text: string): Periods {
	const folded = foldLabel(text)
		.replace(/\d+~\d+월/g, "")
		.replace(/\d{4}=\d+/g, "");
	const collect = (pattern: RegExp, toValue: (match: RegExpMatchArray) => number) =>
		new Set([...folded.matchAll(pattern)].map(toValue));
	return {
		years: collect(/(?<!\d)(?:((?:19|20)\d{2})|'(\d{2}))(?!\d)/g, ([, full, short]) =>
			full ? Number(full) : Number(short) + (Number(short) < 50 ? 2000 : 1900),
		),
		months: collect(/(?<!\d)(1[0-2]|0?[1-9])월/g, ([, month]) => Number(month)),
		quarters: collect(/(?<!\d)([1-4])(?:\/4|분기)|q([1-4])/g, ([, korean, latin]) => Number(korean ?? latin)),
	};
}

function median(values: readonly number[]): number {
	const sorted = [...values].sort((a, b) => a - b);
	return sorted[Math.floor(sorted.length / 2)] ?? 0;
}

function estimateEm(words: readonly PageWord[]): number {
	const widthInEm = (text: string) =>
		[...text].reduce((sum, char) => sum + (/[\p{Script=Hangul}\p{Script=Han}]/u.test(char) ? 1 : 0.5), 0);
	return median(words.map((word) => (word.x1 - word.x0) / widthInEm(word.text)));
}

function centre(box: { readonly x0: number; readonly x1: number }): number {
	return (box.x0 + box.x1) / 2;
}

function joinPhrases(left: Phrase, right: PagePointBox & { readonly text: string }, separator = " "): Phrase {
	const text = `${left.text}${separator}${right.text}`;
	return {
		text,
		number: parseCellNumber(text),
		x0: left.x0,
		y0: Math.min(left.y0, right.y0),
		x1: right.x1,
		y1: Math.max(left.y1, right.y1),
	};
}

function toPhrases(words: readonly PageWord[]): Phrase[] {
	const em = estimateEm(words);
	const hangul = (text: string) => /^[가-힣]+$/.test(text);
	const phrases: Phrase[] = [];
	let last = "";
	for (const word of [...words].sort((a, b) => a.x0 - b.x0)) {
		if (/^(\d{1,2}\)|[*†‡]+)$/.test(word.text)) continue;
		const previous = phrases.at(-1);
		const number = parseCellNumber(word.text);
		const gap = previous ? (word.x0 - previous.x1) / em : Number.POSITIVE_INFINITY;
		const bound = (hangul(last) && hangul(word.text)) || last === EMPTY_CELL || number === EMPTY_CELL;
		const twoCells = previous?.number !== undefined && number !== undefined && number !== EMPTY_CELL;
		if (previous && gap < (bound ? 0.7 : 0.45) && !twoCells) {
			phrases[phrases.length - 1] = joinPhrases(previous, word, gap < 0.15 ? "" : " ");
		} else {
			phrases.push({ ...word, number });
		}
		last = word.text;
	}
	return phrases;
}

function findDataStart(phrases: readonly Phrase[]): number {
	const start = phrases.findIndex(
		(phrase, at) => phrase.number !== undefined && phrases[at + 1]?.number !== undefined,
	);
	if (start < 0) return -1;
	const cells = phrases.slice(start);
	const numbers = cells.filter((phrase) => phrase.number !== undefined).length;
	const digits = cells.filter((phrase) => phrase.number !== undefined && phrase.number !== EMPTY_CELL).length;
	return digits > 1 && numbers > cells.length - numbers ? start : -1;
}

function toLines(words: readonly PageWord[], em: number): Line[] {
	const rows: { mid: number; words: PageWord[] }[] = [];
	const middle = (word: PageWord) => (word.y0 + word.y1) / 2;
	for (const word of [...words].sort((a, b) => middle(a) - middle(b))) {
		const row = rows.at(-1);
		if (row && Math.abs(middle(word) - row.mid) < 0.45 * em) {
			row.words.push(word);
			row.mid += (middle(word) - row.mid) / row.words.length;
		} else {
			rows.push({ mid: middle(word), words: [word] });
		}
	}
	return rows.map((row) => {
		const phrases = toPhrases(row.words);
		return { mid: row.mid, phrases, dataStart: findDataStart(phrases) };
	});
}

function labelPhrases(line: Line): Phrase[] {
	const labels: Phrase[] = [];
	for (const phrase of line.dataStart < 0 ? line.phrases : line.phrases.slice(0, line.dataStart)) {
		const previous = labels.at(-1);
		if (previous && /^[가-힣]$/.test(phrase.text) && /^[가-힣]( [가-힣])*$/.test(previous.text)) {
			labels[labels.length - 1] = joinPhrases(previous, phrase);
		} else {
			labels.push(phrase);
		}
	}
	return labels;
}

function lineText(phrases: readonly Phrase[]): string {
	return phrases.map((phrase) => phrase.text).join(" ");
}

function findBody(lines: readonly Line[], at: number, em: number): { first: number; last: number } {
	const numbersLeft = lines[at]!.phrases[lines[at]!.dataStart]!.x0;
	const belongs = (line: Line) =>
		line.dataStart >= 0 || line.phrases.every((phrase) => phrase.x1 < numbersLeft || phrase.number === EMPTY_CELL);
	const near = (upper: number) => lines[upper + 1]!.mid - lines[upper]!.mid < MAX_ROW_GAP_EM * em;
	let first = at;
	let last = at;
	while (first > 0 && belongs(lines[first - 1]!) && near(first - 1)) first--;
	while (last < lines.length - 1 && belongs(lines[last + 1]!) && near(last)) last++;
	while (lines[first]!.dataStart < 0) first++;
	while (lines[last]!.dataStart < 0) last--;
	return { first, last };
}

function findColumns(body: readonly Line[]): Column[] {
	const cells = body.flatMap((line) =>
		line.dataStart < 0 ? [] : line.phrases.slice(line.dataStart).filter((phrase) => phrase.number !== undefined),
	);
	const columns: Column[] = [];
	for (const cell of cells.sort((a, b) => b.x1 - b.x0 - (a.x1 - a.x0))) {
		const column = columns.find((candidate) => cell.x0 < candidate.x1 && candidate.x0 < cell.x1);
		if (column) {
			column.x0 = Math.min(column.x0, cell.x0);
			column.x1 = Math.max(column.x1, cell.x1);
		} else {
			columns.push({
				x0: cell.x0,
				x1: cell.x1,
				position: 0,
				leafLine: undefined,
				periods: parsePeriods(""),
				chain: [],
			});
		}
	}
	for (const column of columns) column.position = centre(column);
	return columns.sort((a, b) => a.x0 - b.x0);
}

function isNoteLine(line: Line): boolean {
	return /^[(<[][^)>\]]*[)>\]]$/.test(foldLabel(lineText(line.phrases)));
}

function spanHeaders(
	phrases: readonly Phrase[],
	columns: readonly Column[],
): (readonly [number, number] | undefined)[] | undefined {
	const pitch = (at: number) =>
		Math.min(
			...[at - 1, at + 1]
				.filter((side) => columns[side])
				.map((side) => Math.abs(centre(columns[side]!) - centre(columns[at]!))),
		);
	const owner = new Map<number, number>();
	let contested = false;
	const spans = phrases.map((phrase, index): [number, number] | undefined => {
		let best: { from: number; to: number; offset: number } | undefined;
		columns.forEach((column, at) => {
			const next = columns[at + 1];
			const headed = column.leafLine !== undefined;
			const single = Math.abs(centre(phrase) - column.position);
			if (single <= pitch(at) / (headed ? 4 : 2) && single < (best?.offset ?? Number.POSITIVE_INFINITY)) {
				best = { from: at, to: at, offset: single };
			}
			if (!next || (!headed && next.leafLine === undefined)) return;
			const pair = Math.abs(centre(phrase) - (column.position + next.position) / 2);
			if (pair <= pitch(at) / 4 && pair < (best?.offset ?? Number.POSITIVE_INFINITY)) {
				best = { from: at, to: at + 1, offset: pair };
			}
		});
		if (!best) return undefined;
		for (let at = best.from; at <= best.to; at++) {
			contested ||= owner.has(at);
			owner.set(at, index);
		}
		return [best.from, best.to];
	});
	for (let widened = true; widened; ) {
		widened = false;
		spans.forEach((span, index) => {
			if (!span) return;
			const leafLine = columns.slice(span[0], span[1] + 1).find((column) => column.leafLine !== undefined)?.leafLine;
			const sides = [columns[span[0] - 1], columns[span[1] + 1]];
			const free = [span[0] - 1, span[1] + 1].every((side) => !owner.has(side));
			const joinable = sides.every((side) => side && (side.leafLine === undefined || side.leafLine === leafLine));
			if (leafLine === undefined || !free || !joinable) return;
			owner.set(--span[0], index).set(++span[1], index);
			widened = true;
		});
	}
	const overflows =
		contested ||
		phrases.some((phrase, index) =>
			columns.some((column, at) => {
				const span = spans[index];
				return (
					(!span || at < span[0] || at > span[1]) && phrase.x0 < column.position && column.position < phrase.x1
				);
			}),
		);
	return overflows ? undefined : spans;
}

function readHeaders(lines: readonly Line[], first: number, columns: readonly Column[], em: number): number {
	let top = first;
	for (let at = first - 1; at >= 0; at--) {
		const line = lines[at]!;
		if (lines[top]!.mid - line.mid > MAX_ROW_GAP_EM * em || line.dataStart >= 0 || isNoteLine(line)) break;
		const spans = spanHeaders(line.phrases, columns);
		const spanned = spans?.filter((span) => span !== undefined) ?? [];
		const isTitle = spanned.length === 1 && spanned[0]![1] - spanned[0]![0] + 1 > columns.length / 2;
		if (!spans || isTitle) break;
		columns.forEach((column, index) => {
			const covers = (phrase: number) => spans[phrase] && spans[phrase][0] <= index && index <= spans[phrase][1];
			const mine = line.phrases.filter((_, phrase) => covers(phrase));
			if (mine.length === 0) return;
			column.chain.unshift(lineText(mine));
			if (column.leafLine !== undefined) return;
			column.leafLine = at;
			if (spanned.some((span) => span[0] === index && span[1] === index))
				column.position = (mine[0]!.x0 + mine.at(-1)!.x1) / 2;
		});
		top = at;
	}
	return top;
}

function carryYears(columns: readonly Column[]): void {
	let dated: Column | undefined;
	for (const column of columns) {
		column.periods = parsePeriods(column.chain.join(" "));
		if (column.periods.months.size === 0) continue;
		if (column.periods.years.size > 0) dated = column;
		else if (dated && dated.leafLine === column.leafLine)
			column.periods = { ...column.periods, years: dated.periods.years };
	}
}

function readTable(lines: readonly Line[], at: number, em: number): Table {
	const { first, last } = findBody(lines, at, em);
	const columns = findColumns(lines.slice(first, last + 1));
	const headerTop = readHeaders(lines, first, columns, em);
	carryYears(columns);
	const above = lines.slice(Math.max(0, headerTop - 2), headerTop).filter((line) => line.dataStart < 0);
	return { first, last, top: headerTop, columns, caption: lineText(above.flatMap((line) => line.phrases)) };
}

function readRowLabel(lines: readonly Line[], table: Table, at: number, em: number): { own: string; outer: string } {
	const mine = labelPhrases(lines[at]!);
	const outer = mine.slice(0, -1).map((phrase) => phrase.text);
	let edge = mine[0]?.x0 ?? lines[at]!.phrases[0]!.x0;
	let levels = 0;
	const further = (index: number) => labelPhrases(lines[index]!).filter((phrase) => phrase.x0 < edge - 0.25 * em);
	for (let index = at - 1; index >= table.first && levels < MAX_OUTER_LABELS; index--) {
		const found = further(index);
		if (found.length === 0) continue;
		const stacked = found.length === 1 && found[0]!.text.length === 1 && index > table.first ? found[0]! : undefined;
		const upper = stacked
			? labelPhrases(lines[index - 1]!).find(
					(phrase) => phrase.text.length === 1 && phrase.x0 < stacked.x1 && stacked.x0 < phrase.x1,
				)
			: undefined;
		outer.unshift(`${upper?.text ?? ""}${lineText(found)}`);
		edge = found[0]!.x0;
		levels++;
	}
	return { own: mine.at(-1)?.text ?? "", outer: outer.join(" ") };
}

function periodsFit(stated: Periods, cell: Periods, caption: Periods, columns: readonly Column[]): boolean {
	return PERIOD_KINDS.every((kind) => {
		const wanted = stated[kind];
		const carried = cell[kind].size > 0 ? cell[kind] : caption[kind];
		if (wanted.size === 0) return cell[kind].size === 0;
		if (carried.size === 0) return columns.every((column) => column.periods[kind].size === 0);
		const named = [...carried].some((value) => wanted.has(value));
		return named && [...cell[kind]].every((value) => wanted.has(value));
	});
}

function sharesPeriod(stated: Periods, label: Periods): boolean {
	return PERIOD_KINDS.some((kind) => [...label[kind]].some((value) => stated[kind].has(value)));
}

function labelWords(label: string): string[] {
	return label
		.split(/\s+/)
		.map(foldLabel)
		.filter((word) => /[\p{L}\p{N}]{2}/u.test(word));
}

function mergePeriods(a: Periods, b: Periods): Periods {
	return {
		years: new Set([...a.years, ...b.years]),
		months: new Set([...a.months, ...b.months]),
		quarters: new Set([...a.quarters, ...b.quarters]),
	};
}

function statedPeriods(question: string, proposal: CellProposal): Periods {
	const asked = parsePeriods(question);
	const proposed = parsePeriods(proposal.periods.join(" "));
	const pick = (kind: (typeof PERIOD_KINDS)[number]) => (asked[kind].size > 0 ? asked[kind] : proposed[kind]);
	return { years: pick("years"), months: pick("months"), quarters: pick("quarters") };
}

function mentions(label: string, identifier: string): boolean {
	const folded = foldLabel(label);
	return folded.includes(identifier) || folded.includes(identifier.replace(PARENTHETICAL, ""));
}

function foldIdentifier(identifier: string): string {
	return foldLabel(identifier)
		.replace(/(?<=[^\d(])\d{1,2}\)$/, "")
		.replace(/^\(([^()]*[\p{L}\p{N}]{2}[^()]*)\)$/u, "$1");
}

function isNamedApart(lines: readonly Line[], table: Table, at: number, question: string, em: number): boolean {
	const label = readRowLabel(lines, table, at, em);
	const distinct = (twin: readonly string[]) =>
		labelWords(label.outer).some((word) => !twin.includes(word) && foldLabel(question).includes(word));
	return lines.slice(table.first, table.last + 1).every((other, offset) => {
		if (table.first + offset === at || other.dataStart < 0) return true;
		const twin = readRowLabel(lines, table, table.first + offset, em);
		return foldLabel(twin.own) !== foldLabel(label.own) || distinct(labelWords(twin.outer));
	});
}

function verifyCell(
	lines: readonly Line[],
	table: Table,
	at: number,
	column: Column,
	ask: { readonly identifiers: readonly string[]; readonly stated: Periods; readonly question: string },
	em: number,
): Pick<LocatedCell, "rowLabel" | "columnLabel"> | undefined {
	const label = readRowLabel(lines, table, at, em);
	const rowLabel = `${label.outer} ${label.own}`.trim();
	const columnLabel = column.chain.join(" ");
	const rowPeriods = parsePeriods(rowLabel);
	const named = (text: string) => ask.identifiers.some((identifier) => mentions(text, identifier));
	const verified =
		ask.identifiers.every((identifier) => mentions(`${rowLabel} ${columnLabel} ${table.caption}`, identifier)) &&
		periodsFit(ask.stated, mergePeriods(rowPeriods, column.periods), parsePeriods(table.caption), table.columns) &&
		(named(rowLabel) || sharesPeriod(ask.stated, rowPeriods)) &&
		(named(columnLabel) || sharesPeriod(ask.stated, column.periods)) &&
		isNamedApart(lines, table, at, ask.question, em);
	return verified ? { rowLabel, columnLabel } : undefined;
}

function boxCell(lines: readonly Line[], table: Table, at: number, column: Column, em: number) {
	const noteTop = table.top > 0 && isNoteLine(lines[table.top - 1]!) ? table.top - 1 : table.top;
	const printed = lines.slice(noteTop, table.last + 1).flatMap((line) => line.phrases);
	const x0 = Math.min(...printed.map((phrase) => phrase.x0));
	const x1 = Math.max(...printed.map((phrase) => phrase.x1));
	const margin = (gap: number) => Math.min(0.3 * em, Math.max(0, gap / 2));
	const [above, text, below] = [at - 1, at, at + 1].map((index) => {
		const phrases = lines[index]?.phrases ?? [];
		return {
			y0: Math.min(...phrases.map((phrase) => phrase.y0)),
			y1: Math.max(...phrases.map((phrase) => phrase.y1)),
		};
	}) as [VerticalExtent, VerticalExtent, VerticalExtent];
	const side = table.columns.indexOf(column);
	const left = table.columns[side - 1]?.x1 ?? Number.NEGATIVE_INFINITY;
	const right = table.columns[side + 1]?.x0 ?? Number.POSITIVE_INFINITY;
	const row = { x0, y0: text.y0 - margin(text.y0 - above.y1), x1, y1: text.y1 + margin(below.y0 - text.y1) };
	const tableBox = { x0, y0: lines[noteTop]!.mid - em, x1, y1: lines[table.last]!.mid + em };
	const columnBox = {
		x0: column.x0 - margin(column.x0 - left),
		y0: lines[table.top]!.mid - em,
		x1: column.x1 + margin(right - column.x1),
		y1: tableBox.y1,
	};
	return { cell: { ...row, x0: columnBox.x0, x1: columnBox.x1 }, row, column: columnBox, table: tableBox };
}

export function locateCell(page: PageWords, proposal: CellProposal, question: string): CellLocation {
	const identifiers = proposal.identifiers
		.map(foldIdentifier)
		.filter((identifier) => identifier.replace(PARENTHETICAL, "") !== "");
	if (identifiers.length === 0) return { found: false, reason: "no-identifiers" };
	const ask = { identifiers, stated: statedPeriods(question, proposal), question };
	const value = parseCellNumber(proposal.value);
	const em = estimateEm(page.words);
	const lines = toLines(page.words, em);
	const tables: Table[] = [];
	const cells: LocatedCell[] = [];
	let printed = 0;
	lines.forEach((line, at) => {
		for (const phrase of line.dataStart < 0 ? [] : line.phrases.slice(line.dataStart)) {
			if (value === undefined || value === EMPTY_CELL || phrase.number !== value) continue;
			printed++;
			let table = tables.find((known) => known.first <= at && at <= known.last);
			if (!table) {
				table = readTable(lines, at, em);
				tables.push(table);
			}
			const column = table.columns.find((each) => phrase.x0 < each.x1 && each.x0 < phrase.x1);
			const labels = column && verifyCell(lines, table, at, column, ask, em);
			if (column && labels) cells.push({ ...boxCell(lines, table, at, column, em), ...labels });
		}
	});
	if (printed === 0) return { found: false, reason: "value-not-on-page" };
	if (cells.length === 0) return { found: false, reason: "no-cell-matches-names" };
	if (cells.length > 1) return { found: false, reason: "ambiguous-cells" };
	return { found: true, ...cells[0]! };
}
