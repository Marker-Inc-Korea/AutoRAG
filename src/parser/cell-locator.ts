import {
	contradicts,
	EMPTY_CELL,
	fitsQuestionLess,
	foldIdentifiers,
	foldLabel,
	isDated,
	labelWords,
	mentions,
	mergePeriods,
	namesAnother,
	type Periods,
	parseCellNumber,
	parsePeriods,
	periodsFit,
	prefersAnother,
	printedIn,
	type QuestionWords,
	questionWords,
	sharesItsOnlyPrintedPart,
	sharesPeriod,
	statedPeriods,
} from "./cell-labels.ts";
import type { PagePointBox, PageWord, PageWords } from "./cell-words.ts";

export interface CellProposal {
	readonly value: string;
	readonly identifiers: readonly string[];
	readonly periods: readonly string[];
}

export type CellAbstainReason = "cell-unverified" | "ambiguous-cells";

export interface LocatedCell {
	readonly cell: PagePointBox;
	readonly row: PagePointBox;
	readonly column: PagePointBox;
	readonly table: PagePointBox;
	readonly rowLabel: string;
	readonly columnLabel: string;
	readonly value: string;
}

type CellLocation =
	| ({ readonly found: true } & LocatedCell)
	| { readonly found: false; readonly reason: CellAbstainReason; readonly detail: string };

interface Phrase extends PagePointBox {
	readonly text: string;
	readonly number: string | undefined;
}

interface Line {
	readonly mid: number;
	readonly start: number;
	readonly phrases: readonly Phrase[];
	readonly tight: readonly Phrase[];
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
	readonly rightEdge: number;
}

type HeaderSpan = [from: number, to: number];

type CellLabels = Pick<LocatedCell, "rowLabel" | "columnLabel">;

interface Candidate {
	readonly table: Table;
	readonly at: number;
	readonly column: Column;
	readonly phrase: Phrase;
	readonly labels: CellLabels;
	readonly words: QuestionWords;
}

const MAX_ROW_GAP_EM = 3.5;
const NO_PERIODS = parsePeriods("");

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

function toPhrases(words: readonly PageWord[], loose = true): Phrase[] {
	const em = estimateEm(words);
	const hangul = (text: string) => /^[가-힣]+$/.test(text);
	const phrases: Phrase[] = [];
	let last = "";
	for (const word of [...words].sort((a, b) => a.x0 - b.x0)) {
		if (/^(\d{1,2}\)|[⁰¹²³⁴-⁹]+⁾|[*†‡]+|[$₩€£¥\u25A0-\u25FF])$/.test(word.text)) continue;
		const previous = phrases.at(-1);
		const number = parseCellNumber(word.text);
		const gap = previous ? (word.x0 - previous.x1) / em : Number.POSITIVE_INFINITY;
		const bound =
			(hangul(last) && hangul(word.text)) || last === EMPTY_CELL || number === EMPTY_CELL || /\d\.$|^\($/.test(last);
		const twoCells =
			(previous?.number !== undefined && number !== undefined && number !== EMPTY_CELL) ||
			(last.endsWith(")") && word.text.startsWith("("));
		if (previous && gap < (bound && loose ? 0.7 : 0.45) && !twoCells) {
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
		const start = Math.min(...row.words.map((word) => word.x0));
		return { mid: row.mid, start, phrases, tight: toPhrases(row.words, false), dataStart: findDataStart(phrases) };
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
	const near = (upper: number) => lines[upper + 1]!.mid - lines[upper]!.mid <= MAX_ROW_GAP_EM * em;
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

function seedSpan(phrase: Phrase, columns: readonly Column[]): HeaderSpan | undefined {
	const pitch = (at: number) =>
		Math.min(
			...[at - 1, at + 1]
				.filter((side) => columns[side])
				.map((side) => Math.abs(centre(columns[side]!) - centre(columns[at]!))),
		);
	let best: { span: HeaderSpan; offset: number } | undefined;
	const offer = (span: HeaderSpan, offset: number, reach: number) => {
		if (offset <= reach && offset < (best?.offset ?? Number.POSITIVE_INFINITY)) best = { span, offset };
	};
	columns.forEach((column, at) => {
		const next = columns[at + 1];
		offer([at, at], Math.abs(centre(phrase) - column.position), pitch(at) / 2);
		if (!next || (column.leafLine === undefined && next.leafLine === undefined)) return;
		offer([at, at + 1], Math.abs(centre(phrase) - (column.position + next.position) / 2), pitch(at) / 4);
	});
	return best?.span;
}

function spanHeaders(phrases: readonly Phrase[], columns: readonly Column[]): (HeaderSpan | undefined)[] | undefined {
	const spans = phrases.map((phrase) => seedSpan(phrase, columns));
	const owner = new Map<number, number>();
	let contested = false;
	spans.forEach((span, index) => {
		for (let at = span?.[0] ?? 0; span && at <= span[1]; at++) {
			contested ||= owner.has(at);
			owner.set(at, index);
		}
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
	const heads = (span: HeaderSpan | undefined, at: number) => span !== undefined && span[0] <= at && at <= span[1];
	const overruns = phrases.some((phrase, index) =>
		columns.some(
			(column, at) => !heads(spans[index], at) && phrase.x0 < column.position && column.position < phrase.x1,
		),
	);
	return contested || overruns ? undefined : spans;
}

function readHeaders(lines: readonly Line[], first: number, columns: readonly Column[], em: number): number {
	let top = first;
	let plain = false;
	for (let at = first - 1; at >= 0; at--) {
		const line = lines[at]!;
		const note = isNoteLine(line);
		if (lines[top]!.mid - line.mid > MAX_ROW_GAP_EM * em || line.dataStart >= 0 || (note && plain)) break;
		const phrases = [line.phrases, line.tight].find((each) => spanHeaders(each, columns));
		const spans = phrases && spanHeaders(phrases, columns);
		if (!phrases || !spans) break;
		plain ||= !note && spans.some(Boolean);
		columns.forEach((column, index) => {
			const covers = (phrase: number) => spans[phrase] && spans[phrase][0] <= index && index <= spans[phrase][1];
			const mine = phrases.filter((_, phrase) => covers(phrase));
			if (mine.length === 0) return;
			column.chain.unshift(lineText(mine));
			if (column.leafLine !== undefined) return;
			column.leafLine = at;
			if (spans.some((span) => span?.[0] === index && span[1] === index))
				column.position = (mine[0]!.x0 + mine.at(-1)!.x1) / 2;
		});
		top = at;
	}
	return top;
}

function carryYears(columns: readonly Column[]): void {
	let dated: Column | undefined;
	const yearsAbove = columns.some((column) => parsePeriods(column.chain.slice(0, -1).join(" ")).years.size > 0);
	for (const column of columns) {
		column.periods = parsePeriods(column.chain.join(" "));
		const leaf = parsePeriods(column.chain.at(-1) ?? "");
		const [month = 0] = column.periods.months;
		const follows = dated?.leafLine === column.leafLine && month > Math.max(...(dated?.periods.months ?? []));
		if (leaf.months.size > 0 && leaf.years.size > 0) {
			dated = column;
		} else if (dated && follows && !yearsAbove) {
			column.periods = { ...column.periods, years: dated.periods.years };
			column.chain.unshift(...[...dated.periods.years].map((year) => `${year}년`));
			dated = column;
		} else {
			dated = undefined;
		}
	}
}

function readTable(lines: readonly Line[], at: number, em: number): Table {
	const { first, last } = findBody(lines, at, em);
	const columns = findColumns(lines.slice(first, last + 1));
	const headerTop = readHeaders(lines, first, columns, em);
	carryYears(columns);
	const above = lines.slice(Math.max(0, headerTop - 2), headerTop).filter((line) => line.dataStart < 0);
	const secondLabels = lines
		.slice(first, last + 1)
		.flatMap((line) => (line.dataStart < 0 ? [] : line.phrases.slice(line.dataStart)))
		.filter((phrase) => phrase.number === undefined);
	const rightEdge = Math.min(...secondLabels.map((phrase) => phrase.x0));
	return { first, last, top: headerTop, columns, caption: lineText(above.flatMap((line) => line.phrases)), rightEdge };
}

function readRowLabel(
	lines: readonly Line[],
	table: Table,
	at: number,
	em: number,
): { own: string; outer: string; levels: readonly string[] } {
	const mine = labelPhrases(lines[at]!);
	const outer = mine.slice(0, -1).map((phrase) => phrase.text);
	let edge = mine[0]?.x0 ?? lines[at]!.phrases[0]!.x0;
	const indent = (index: number) => (table.first <= index && index <= table.last ? lines[index]!.start : undefined);
	const apart = (a: number | undefined, b: number | undefined) =>
		a === undefined || b === undefined || Math.abs(a - b) > 0.25 * em;
	const headsItsBlock = (index: number) => {
		const [above, own, below, second] = [index - 1, index, index + 1, index + 2].map(indent);
		const deeper = own !== undefined && below !== undefined && below - own > 0.25 * em;
		return deeper && !apart(below, second) && apart(above, own) && lines[index + 2]!.dataStart >= 0;
	};
	let inBlock = true;
	const further = (index: number) => {
		const line = lines[index]!;
		const heads = line.dataStart < 0 || (inBlock && headsItsBlock(index));
		if (line.dataStart >= 0) inBlock &&= !apart(line.start, lines[at]!.start);
		return labelPhrases(line)
			.slice(0, heads ? undefined : -1)
			.filter((phrase) => phrase.x0 < edge - 0.25 * em);
	};
	const headers = Math.max(table.top - 1, ...table.columns.map((column) => column.leafLine ?? -1));
	for (let index = at - 1; index > headers; index--) {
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
	}
	return { own: mine.at(-1)?.text ?? "", outer: outer.join(" "), levels: outer };
}

function isNamedApart(
	lines: readonly Line[],
	table: Table,
	at: number,
	ask: { readonly question: string; readonly orphans: readonly string[] },
	em: number,
): boolean {
	const label = readRowLabel(lines, table, at, em);
	const distinct = (twin: readonly string[]) => {
		const apart = (level: string) => labelWords(level).filter((word) => !twin.includes(word));
		const unshared = label.levels.filter((level) => apart(level).length > 0);
		const prints = printedIn(ask.question);
		return twin.length > 0 && unshared.length > 0 && unshared.every((level) => apart(level).some(prints));
	};
	const printed = (text: string) => questionWords(ask.question, text).printed.length > 0;
	const byGroupOnly = !printed(label.own) && printed(label.outer);
	if (ask.orphans.includes(foldLabel(label.own))) return false;
	return lines.slice(table.first, table.last + 1).every((other, offset) => {
		if (table.first + offset === at || other.dataStart < 0) return true;
		const twin = readRowLabel(lines, table, table.first + offset, em);
		if (byGroupOnly && twin.outer === label.outer) return false;
		return foldLabel(twin.own) !== foldLabel(label.own) || distinct(labelWords(twin.outer));
	});
}

function verifyCell(
	lines: readonly Line[],
	table: Table,
	at: number,
	column: Column,
	ask: {
		readonly identifiers: readonly string[];
		readonly stated: Periods;
		readonly question: string;
		readonly orphans: readonly string[];
		readonly worded?: boolean;
	},
	em: number,
): CellLabels | undefined {
	const label = readRowLabel(lines, table, at, em);
	const rowLabel = `${label.outer} ${label.own}`.trim();
	const columnLabel = column.chain.join(" ");
	const rowPeriods = parsePeriods(rowLabel);
	const named = (text: string) =>
		ask.worded
			? questionWords(ask.question, text).printed.length > 0
			: ask.identifiers.some((identifier) => mentions(text, identifier));
	const ownLine = lineText(labelPhrases(lines[at]!));
	const otherRows = lines
		.slice(table.first, table.last + 1)
		.filter((line, offset) => line.dataStart >= 0 && table.first + offset !== at)
		.map((line) => lineText(labelPhrases(line)));
	const otherColumns = table.columns.filter((each) => each !== column).map((each) => each.chain.at(-1) ?? "");
	const otherHeaders = table.columns
		.filter((each) => each !== column)
		.flatMap((each) => each.chain)
		.filter((header) => !column.chain.includes(header));
	const prints = printedIn(ask.question);
	const isMeasure = (header: string) =>
		foldLabel(header).length > 1 &&
		!isDated(parsePeriods(header)) &&
		!foldLabel(`${ownLine} ${columnLabel}`).includes(foldLabel(header));
	const verified =
		ask.identifiers.every((identifier) => mentions(`${rowLabel} ${columnLabel} ${table.caption}`, identifier)) &&
		periodsFit(
			ask.stated,
			mergePeriods(rowPeriods, column.periods),
			parsePeriods(table.caption),
			table.columns.map((each) => each.periods),
		) &&
		!contradicts(ask.question, `${rowLabel} ${columnLabel} ${table.caption}`) &&
		(named(ownLine) || sharesPeriod(ask.stated, rowPeriods)) &&
		(named(columnLabel) || sharesPeriod(ask.stated, column.periods)) &&
		!prefersAnother(ask.question, ask.identifiers, ownLine, otherRows) &&
		!prefersAnother(ask.question, ask.identifiers, columnLabel, otherHeaders) &&
		!namesAnother(ask.question, ownLine, otherRows) &&
		!sharesItsOnlyPrintedPart(ask.question, label.own, otherRows) &&
		!namesAnother(ask.question, column.chain.at(-1) ?? "", otherColumns) &&
		!otherHeaders.some((header) => isMeasure(header) && prints(foldLabel(header))) &&
		isNamedApart(lines, table, at, ask, em);
	return verified ? { rowLabel, columnLabel } : undefined;
}

function boxCell(lines: readonly Line[], table: Table, at: number, column: Column, em: number) {
	const noteTop = table.top > 0 && isNoteLine(lines[table.top - 1]!) ? table.top - 1 : table.top;
	const printed = lines.slice(noteTop, table.last + 1).flatMap((line) => line.phrases);
	const x0 = Math.min(...printed.map((phrase) => phrase.x0));
	const x1 = Math.max(...printed.map((phrase) => phrase.x1));
	const margin = (gap: number) => Math.min(0.3 * em, Math.max(0, gap / 2));
	const extent = (index: number) => {
		const phrases = lines[index]?.phrases ?? [];
		return {
			y0: Math.min(...phrases.map((phrase) => phrase.y0)),
			y1: Math.max(...phrases.map((phrase) => phrase.y1)),
		};
	};
	const text = extent(at);
	const side = table.columns.indexOf(column);
	const left = table.columns[side - 1]?.x1 ?? Number.NEGATIVE_INFINITY;
	const right = table.columns[side + 1]?.x0 ?? Number.POSITIVE_INFINITY;
	const row = {
		x0,
		y0: text.y0 - margin(text.y0 - extent(at - 1).y1),
		x1,
		y1: text.y1 + margin(extent(at + 1).y0 - text.y1),
	};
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
	const identifiers = foldIdentifiers(proposal.identifiers);
	if (identifiers.length === 0) {
		return { found: false, reason: "cell-unverified", detail: "the model named no row or column" };
	}
	const em = estimateEm(page.words);
	const lines = toLines(page.words, em);
	const tables: Table[] = [];
	lines.forEach((line, at) => {
		const known = tables.some((table) => table.first <= at && at <= table.last);
		if (line.dataStart >= 0 && !known) tables.push(readTable(lines, at, em));
	});
	const orphans = tables
		.filter((table) => table.columns.every((column) => column.chain.length === 0))
		.flatMap((table) => lines.slice(table.first, table.last + 1))
		.map((line) => foldLabel(labelPhrases(line).at(-1)?.text ?? ""));
	const ask = { identifiers, stated: statedPeriods(question, proposal.periods), question, orphans, worded: false };
	const collect = (asked: typeof ask) => {
		const cells: Candidate[] = [];
		lines.forEach((line, at) => {
			const table = tables.find((known) => known.first <= at && at <= known.last);
			if (line.dataStart < 0 || !table) return;
			for (const phrase of line.phrases.slice(line.dataStart)) {
				const column = table.columns.find((each) => phrase.x0 < each.x1 && each.x0 < phrase.x1);
				const read = phrase.number !== undefined && phrase.x0 < table.rightEdge && column;
				const labels = read && verifyCell(lines, table, at, read, asked, em);
				if (!labels || !read) continue;
				const words = questionWords(question, `${labels.rowLabel} ${labels.columnLabel} ${table.caption}`);
				cells.push({ table, at, column: read, phrase, labels, words });
			}
		});
		return cells;
	};
	const candidates = collect(ask);
	const printedNames = identifiers.filter((name) => foldLabel(question).includes(name));
	const rivals = [...candidates, ...collect({ ...ask, identifiers: printedNames })];
	const worded = collect({ ...ask, identifiers: [], worded: true });
	const [only] = candidates.filter(
		(cell) => ![...rivals, ...worded].some((other) => fitsQuestionLess(cell.words, other.words)),
	);
	const names = proposal.identifiers.join(", ");
	if (!only) {
		return { found: false, reason: "cell-unverified", detail: `no cell carries ${names} and the question's period` };
	}
	const tied = rivals.filter((other) => other.phrase !== only.phrase && !fitsQuestionLess(other.words, only.words));
	if (tied.length > 0) {
		return { found: false, reason: "ambiguous-cells", detail: `${tied.length + 1} cells fit the question equally` };
	}
	if (only.phrase.number === EMPTY_CELL || only.phrase.number !== parseCellNumber(proposal.value)) {
		const detail = `the cell under ${names} prints ${only.phrase.text}, not ${proposal.value}`;
		return { found: false, reason: "cell-unverified", detail };
	}
	const columnOf = (phrase: Phrase) => only.table.columns.find((each) => phrase.x0 < each.x1 && each.x0 < phrase.x1);
	const repeats = lines[only.at]!.phrases.filter(
		(phrase) =>
			phrase !== only.phrase &&
			phrase.number === only.phrase.number &&
			isDated(columnOf(phrase)?.periods ?? NO_PERIODS),
	);
	if (!isDated(parsePeriods(question)) && isDated(only.column.periods) && repeats.length > 0) {
		const detail = `the row prints ${only.phrase.text} under ${repeats.length + 1} periods and the question states none`;
		return { found: false, reason: "ambiguous-cells", detail };
	}
	const boxes = boxCell(lines, only.table, only.at, only.column, em);
	return { found: true, ...boxes, ...only.labels, value: only.phrase.text };
}
