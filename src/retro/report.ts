import type { RetrievalDiagnostic, RetrievalUnsearchedSurface } from "../retrieval/types.ts";
import type { RetroCollection, RetroEvidence } from "./collect.ts";
import { type RetroBar, type RetroSourceBar, type RetroTimeBar, sourceInsight, timeInsight } from "./insights.ts";
import {
	isWholeMonth,
	type RetroLanguage,
	type RetroStrings,
	rangeLabel,
	retroStrings,
	shortDay,
	shortTime,
	sourceKind,
} from "./labels.ts";
import { isSingleDay, localDateLabel, type RetroGranularity } from "./periods.ts";
import type { RetroHighlight, RetroPeriodSummary } from "./summarize.ts";

export const RETRO_LIST_EXCERPT_CHARS = 140;

export const RETRO_BAR_WIDTH = 20;

export const RETRO_DAILY_BUCKET_MAX_DAYS = 14;

export const RETRO_HOUR_BLOCK = 3;

const DAY_MS = 86_400_000;

export interface RetroReportEvidence {
	readonly ref: string;
	readonly source: string;
	readonly method: string;
	readonly kind: string;
	readonly title?: string;
	readonly date: string;
	readonly timeMs: number;
	readonly excerpt: string;
}

export interface RetroTimelineEntry extends RetroHighlight {
	readonly timeMs?: number;
	readonly date?: string;
}

export interface RetroReportPeriod {
	readonly label: string;
	readonly since: string;
	readonly until: string;
	readonly sinceMs: number;
	readonly untilMs: number;
	readonly headline?: RetroHighlight;
	readonly story: readonly RetroHighlight[];
	readonly highlights: readonly RetroTimelineEntry[];
	readonly learned: readonly RetroHighlight[];
	readonly next: readonly RetroHighlight[];
	readonly evidence: readonly RetroReportEvidence[];
	readonly untimed: number;
	readonly droppedCitations: number;
	readonly droppedHighlights: number;
}

export interface RetroReport {
	readonly ok: true;
	readonly since: string;
	readonly until: string;
	readonly sinceMs: number;
	readonly untilMs: number;
	readonly granularity: RetroGranularity;
	readonly language: RetroLanguage;
	readonly summarized: boolean;
	readonly probes: readonly string[];
	readonly periods: readonly RetroReportPeriod[];
	readonly diagnostics: readonly RetrievalDiagnostic[];
	readonly unsearched: readonly RetrievalUnsearchedSurface[];
}

export interface BuildRetroReportInput {
	readonly since: number;
	readonly until: number;
	readonly granularity: RetroGranularity;
	readonly language: RetroLanguage;
	readonly probes: readonly string[];
	readonly collection: RetroCollection;
	readonly summaries?: ReadonlyMap<string, RetroPeriodSummary>;
}

function flatExcerpt(content: string, limit: number): string {
	const flat = content.replace(/\s+/gu, " ").trim();
	return flat.length <= limit ? flat : `${flat.slice(0, limit)}…`;
}

function reportEvidence(item: RetroEvidence): RetroReportEvidence {
	return {
		ref: item.ref,
		source: item.source,
		method: item.method,
		kind: sourceKind(item.source, item.fromDatasource),
		...(item.title === undefined ? {} : { title: item.title }),
		date: localDateLabel(item.timeMs),
		timeMs: item.timeMs,
		excerpt: flatExcerpt(item.content, RETRO_LIST_EXCERPT_CHARS),
	};
}

function datedHighlights(
	highlights: readonly RetroHighlight[],
	evidence: readonly RetroReportEvidence[],
): RetroTimelineEntry[] {
	const timeByRef = new Map(evidence.map((item) => [item.ref, item.timeMs]));
	const entries = highlights.map((highlight, order) => {
		const times = highlight.citations.flatMap((ref) => {
			const time = timeByRef.get(ref);
			return time === undefined ? [] : [time];
		});
		const timeMs = times.length > 0 ? Math.min(...times) : undefined;
		const entry: RetroTimelineEntry =
			timeMs === undefined ? highlight : { ...highlight, timeMs, date: localDateLabel(timeMs) };
		return { entry, order };
	});
	entries.sort(
		(left, right) =>
			(left.entry.timeMs ?? Number.POSITIVE_INFINITY) - (right.entry.timeMs ?? Number.POSITIVE_INFINITY) ||
			left.order - right.order,
	);
	return entries.map(({ entry }) => entry);
}

export function buildRetroReport(input: BuildRetroReportInput): RetroReport {
	return {
		ok: true,
		since: localDateLabel(input.since),
		until: localDateLabel(input.until),
		sinceMs: input.since,
		untilMs: input.until,
		granularity: input.granularity,
		language: input.language,
		summarized: input.summaries !== undefined,
		probes: [...input.probes],
		periods: input.collection.periods.map(({ period, evidence, untimed }) => {
			const summary = input.summaries?.get(period.label);
			const items = evidence.map(reportEvidence);
			return {
				label: period.label,
				since: localDateLabel(period.since),
				until: localDateLabel(period.until),
				sinceMs: period.since,
				untilMs: period.until,
				...(summary?.headline === undefined ? {} : { headline: summary.headline }),
				story: summary?.story ?? [],
				highlights: datedHighlights(summary?.highlights ?? [], items),
				learned: summary?.learned ?? [],
				next: summary?.next ?? [],
				evidence: items,
				untimed,
				droppedCitations: summary?.droppedCitations ?? 0,
				droppedHighlights: summary?.droppedHighlights ?? 0,
			};
		}),
		diagnostics: [...input.collection.diagnostics],
		unsearched: [...input.collection.unsearched],
	};
}

function hasSummary(period: RetroReportPeriod): boolean {
	return (
		period.headline !== undefined ||
		period.story.length > 0 ||
		period.highlights.length > 0 ||
		period.learned.length > 0 ||
		period.next.length > 0
	);
}

export function isDailyReport(report: RetroReport): boolean {
	return report.periods.length === 1 && isSingleDay(report.sinceMs, report.untilMs);
}

function stringsFor(report: RetroReport): RetroStrings {
	return retroStrings(report.language, report.granularity, report.periods.length, isDailyReport(report));
}

function moment(timeMs: number, daily: boolean, language: RetroLanguage): string {
	return daily ? shortTime(timeMs) : shortDay(timeMs, language);
}

function cited(item: RetroHighlight): string {
	return item.text;
}

function inlineCode(text: string): string {
	return `\`${text.replaceAll("`", "'")}\``;
}

function kindLabel(kind: string, strings: RetroStrings): string {
	if (kind === "files") return strings.files;
	return strings.kinds[kind] ?? kind;
}

function isWide(codePoint: number): boolean {
	return (
		(codePoint >= 0x1100 && codePoint <= 0x115f) ||
		(codePoint >= 0x2e80 && codePoint <= 0xa4cf) ||
		(codePoint >= 0xac00 && codePoint <= 0xd7a3) ||
		(codePoint >= 0xf900 && codePoint <= 0xfaff) ||
		(codePoint >= 0xff00 && codePoint <= 0xff60)
	);
}

export function displayWidth(text: string): number {
	let width = 0;
	for (const char of text) width += isWide(char.codePointAt(0) ?? 0) ? 2 : 1;
	return width;
}

function padEnd(text: string, width: number): string {
	return `${text}${" ".repeat(Math.max(0, width - displayWidth(text)))}`;
}

export function renderBarChart(bars: readonly RetroBar[], width = RETRO_BAR_WIDTH, restLabel = "0"): string[] {
	if (bars.length === 0) return [];
	const labelWidth = Math.max(...bars.map((bar) => displayWidth(bar.label)));
	const max = Math.max(1, ...bars.map((bar) => bar.count));
	return bars.map((bar) => {
		const length = bar.count === 0 ? 0 : Math.max(1, Math.round((bar.count / max) * width));
		const fill = bar.count === 0 ? `· ${restLabel}` : `${"█".repeat(length)} ${bar.count}`;
		return `${padEnd(bar.label, labelWidth)}  ${fill}`;
	});
}

export function sourceBars(evidence: readonly RetroReportEvidence[], language: RetroLanguage): RetroSourceBar[] {
	const strings = retroStrings(language, "week", 1);
	const counts = new Map<string, number>();
	for (const item of evidence) counts.set(item.kind, (counts.get(item.kind) ?? 0) + 1);
	return [...counts.entries()]
		.sort((left, right) => right[1] - left[1] || left[0].localeCompare(right[0]))
		.map(([kind, count]) => ({ kind, label: kindLabel(kind, strings), count }));
}

function dayStart(timeMs: number): number {
	const date = new Date(timeMs);
	return new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime();
}

function addDays(timeMs: number, days: number): number {
	const date = new Date(timeMs);
	return new Date(date.getFullYear(), date.getMonth(), date.getDate() + days).getTime();
}

function countBetween(evidence: readonly RetroReportEvidence[], since: number, until: number): number {
	return evidence.filter((item) => item.timeMs >= since && item.timeMs < until).length;
}

function weekLabel(
	index: number,
	start: number,
	lastDay: number,
	partialLast: boolean,
	language: RetroLanguage,
): string {
	const from = new Date(start);
	const to = new Date(lastDay);
	if (language === "ko") {
		const end = from.getMonth() === to.getMonth() ? `${to.getDate()}` : `${to.getMonth() + 1}/${to.getDate()}`;
		return `${partialLast ? "마지막" : `${index + 1}주차`} (${from.getMonth() + 1}/${from.getDate()}~${end})`;
	}
	const startText = shortDay(start, "en").slice(4);
	const endText = from.getMonth() === to.getMonth() ? `${to.getDate()}` : shortDay(lastDay, "en").slice(4);
	return `${partialLast ? "Last" : `Week ${index + 1}`} (${startText}–${endText})`;
}

export function timeBars(report: RetroReport): RetroTimeBar[] {
	const evidence = report.periods.flatMap((period) => period.evidence);
	if (report.periods.length > 1) {
		return report.periods.map((period) => ({
			label: rangeLabel(period.sinceMs, period.untilMs, report.language),
			count: period.evidence.length,
			unit: "period" as const,
			startMs: period.sinceMs,
			days: Math.round((period.untilMs - period.sinceMs) / DAY_MS),
		}));
	}
	const bars: RetroTimeBar[] = [];
	if (isDailyReport(report)) {
		if (evidence.length === 0) return bars;
		const blocks = evidence.map((item) => Math.floor(new Date(item.timeMs).getHours() / RETRO_HOUR_BLOCK));
		const base = new Date(report.sinceMs);
		for (let block = Math.min(...blocks); block <= Math.max(...blocks); block++) {
			const from = block * RETRO_HOUR_BLOCK;
			const to = from + RETRO_HOUR_BLOCK;
			const start = new Date(base.getFullYear(), base.getMonth(), base.getDate(), from).getTime();
			const end = new Date(base.getFullYear(), base.getMonth(), base.getDate(), to).getTime();
			bars.push({
				label:
					report.language === "ko"
						? `${from}~${to}시`
						: `${String(from).padStart(2, "0")}–${String(to).padStart(2, "0")}h`,
				count: countBetween(evidence, start, end),
				unit: "hour",
				startMs: start,
				days: 0,
			});
		}
		return bars;
	}
	if (report.untilMs - report.sinceMs <= RETRO_DAILY_BUCKET_MAX_DAYS * DAY_MS) {
		for (let start = dayStart(report.sinceMs); start < report.untilMs; start = addDays(start, 1)) {
			bars.push({
				label: shortDay(start, report.language),
				count: countBetween(evidence, start, addDays(start, 1)),
				unit: "day",
				startMs: start,
				days: 1,
			});
		}
		return bars;
	}
	for (let start = dayStart(report.sinceMs), index = 0; start < report.untilMs; start = addDays(start, 7), index++) {
		const end = Math.min(addDays(start, 7), report.untilMs);
		const lastDay = addDays(end, -1);
		const days = Math.round((dayStart(lastDay) - start) / DAY_MS) + 1;
		const partialLast = days < 7 && index > 0;
		bars.push({
			label: weekLabel(index, start, lastDay, partialLast, report.language),
			count: countBetween(evidence, start, end),
			unit: "week",
			startMs: start,
			days,
		});
	}
	return bars;
}

function timelineLines(period: RetroReportPeriod, report: RetroReport, strings: RetroStrings): string[] {
	const daily = isSingleDay(period.sinceMs, period.untilMs);
	if (report.summarized && period.highlights.length > 0) {
		return period.highlights.map((entry) =>
			entry.timeMs === undefined
				? `- ${cited(entry)}`
				: `- **${moment(entry.timeMs, daily, report.language)}** ${cited(entry)}`,
		);
	}
	const lines = report.summarized && !hasSummary(period) ? [strings.unsupported, ""] : [];
	for (const item of period.evidence) {
		lines.push(
			`- **${moment(item.timeMs, daily, report.language)}** · ${kindLabel(item.kind, strings)} · ${item.excerpt}`,
		);
	}
	return lines;
}

function periodLines(period: RetroReportPeriod, report: RetroReport, strings: RetroStrings, depth: string): string[] {
	const lines: string[] = [];
	if (period.evidence.length === 0) {
		lines.push(strings.nothing, "");
		return lines;
	}
	if (period.headline !== undefined)
		lines.push(`${depth} 💬 ${strings.headline}`, "", `> ${cited(period.headline)}`, "");
	if (period.story.length > 0) {
		lines.push(`${depth} 📖 ${strings.story}`, "", period.story.map(cited).join(" "), "");
	}
	const icon = isSingleDay(period.sinceMs, period.untilMs) ? "⏱️" : "🗓️";
	lines.push(`${depth} ${icon} ${strings.timeline}`, "", ...timelineLines(period, report, strings), "");
	if (period.learned.length > 0) {
		lines.push(`${depth} 🌱 ${strings.learned}`, "");
		for (const item of period.learned) lines.push(`- ${cited(item)}`);
		lines.push("");
	}
	if (period.next.length > 0) {
		lines.push(`${depth} 🔜 ${strings.next}`, "");
		for (const item of period.next) lines.push(`- ${cited(item)}`);
		lines.push("");
	}
	return lines;
}

function citedRefs(report: RetroReport): Set<string> {
	const refs = new Set<string>();
	for (const period of report.periods) {
		if (report.summarized && period.highlights.length > 0) {
			const items = [
				...(period.headline === undefined ? [] : [period.headline]),
				...period.story,
				...period.highlights,
				...period.learned,
				...period.next,
			];
			for (const item of items) for (const ref of item.citations) refs.add(ref);
		} else {
			for (const item of period.evidence) refs.add(item.ref);
		}
	}
	return refs;
}

function chartBlock(title: string, bars: readonly RetroBar[], insight: string | undefined, rest: string): string[] {
	const chart = renderBarChart(bars, RETRO_BAR_WIDTH, rest);
	if (chart.length === 0) return [];
	return [title, "", "```text", ...chart, "```", ...(insight === undefined ? [] : [`→ ${insight}`]), ""];
}

function numbersHeading(report: RetroReport, strings: RetroStrings): string {
	return report.periods.length === 1 && isWholeMonth(report.sinceMs, report.untilMs)
		? strings.monthNumbers(new Date(report.sinceMs).getMonth())
		: strings.numbers;
}

function sourceLine(item: RetroReportEvidence, report: RetroReport, strings: RetroStrings): string {
	const label = item.title === undefined ? "" : ` · ${item.title}`;
	return `- [${item.ref}] ${moment(item.timeMs, isDailyReport(report), report.language)} · ${kindLabel(item.kind, strings)}${label} — ${inlineCode(item.source)}`;
}

export type RetroAudience = "file" | "blog";

export interface RenderRetroOptions {
	readonly audience?: RetroAudience;
}

export interface RetroPost {
	readonly title: string;
	readonly body: string;
	readonly tags: readonly string[];
	readonly urlSlug: string;
}

export function retroPost(report: RetroReport): RetroPost {
	const strings = stringsFor(report);
	const lastDay = localDateLabel(addDays(report.untilMs, -1));
	return {
		title: strings.postTitle(rangeLabel(report.sinceMs, report.untilMs, report.language)),
		body: renderRetroMarkdown(report, { audience: "blog" }),
		tags: strings.tags,
		urlSlug: `retro-${report.since}-to-${lastDay}`,
	};
}

export interface RetroRepoFile {
	readonly path: string;
	readonly content: string;
	readonly message: string;
}

const EN_MONTH_SLUGS = [
	"january",
	"february",
	"march",
	"april",
	"may",
	"june",
	"july",
	"august",
	"september",
	"october",
	"november",
	"december",
];

export function retroShortTitle(report: RetroReport): string {
	const ko = report.language === "ko";
	if (isDailyReport(report)) return ko ? "업무일지" : "work-log";
	if (report.periods.length === 1 && isWholeMonth(report.sinceMs, report.untilMs)) {
		const month = new Date(report.sinceMs).getMonth();
		return ko ? `${month + 1}월-회고` : `${EN_MONTH_SLUGS[month]}-retro`;
	}
	if (report.periods.length === 1 && report.granularity === "week") return ko ? "주간-회고" : "weekly-retro";
	return ko ? "회고" : "retro";
}

export function retroRepoFile(report: RetroReport, folder: string): RetroRepoFile {
	const strings = stringsFor(report);
	const range = rangeLabel(report.sinceMs, report.untilMs, report.language);
	return {
		path: `${folder}/${report.since}_${retroShortTitle(report)}.md`,
		content: `# ${strings.title(range)}\n\n${renderRetroMarkdown(report, { audience: "blog" })}`,
		message: `retro: ${strings.postTitle(range)}`,
	};
}

export function renderRetroMarkdown(report: RetroReport, options: RenderRetroOptions = {}): string {
	const blog = options.audience === "blog";
	const strings = stringsFor(report);
	const evidence = report.periods.flatMap((period) => period.evidence);
	const lines = blog ? [] : [`# ${strings.title(rangeLabel(report.sinceMs, report.untilMs, report.language))}`, ""];

	if (report.periods.length === 1) {
		const [period] = report.periods;
		if (period !== undefined) lines.push(...periodLines(period, report, strings, "##"));
	} else {
		for (const period of report.periods) {
			lines.push(`## ✨ ${rangeLabel(period.sinceMs, period.untilMs, report.language)}`, "");
			lines.push(...periodLines(period, report, strings, "###"));
		}
	}

	if (evidence.length > 0) {
		const where = sourceBars(evidence, report.language);
		const when = timeBars(report);
		const wholeMonth = isWholeMonth(report.sinceMs, report.untilMs);
		lines.push(`## 📊 ${numbersHeading(report, strings)}`, "");
		lines.push(...chartBlock(strings.whereTitle, where, sourceInsight(where, report.language), strings.rest));
		lines.push(...chartBlock(strings.whenTitle, when, timeInsight(when, wholeMonth, report.language), strings.rest));
	}

	const refs = citedRefs(report);
	const sources = evidence.filter((item) => refs.has(item.ref));
	if (!blog && sources.length > 0) {
		lines.push(`<details>`, `<summary>📎 ${strings.sources(sources.length)}</summary>`, "");
		for (const item of sources) lines.push(sourceLine(item, report, strings));
		lines.push("", `</details>`, "");
	}

	const untimed = report.periods.reduce((count, period) => count + period.untimed, 0);
	const droppedHighlights = report.periods.reduce((count, period) => count + period.droppedHighlights, 0);
	if (!blog && (report.unsearched.length > 0 || untimed > 0 || droppedHighlights > 0)) {
		lines.push(`## 🧭 ${strings.coverage}`, "");
		for (const entry of report.unsearched) {
			lines.push(`- ${strings.notSearched}: ${entry.surface} (${entry.methods.join(", ")}): ${entry.reason}`);
		}
		if (untimed > 0) lines.push(`- ${strings.undated(untimed)}`);
		if (droppedHighlights > 0) lines.push(`- ${strings.dropped(droppedHighlights)}`);
		lines.push("");
	}

	lines.push("---", "", `_${strings.footer(evidence.length, report.summarized)}_`);
	return `${lines.join("\n").trimEnd()}\n`;
}
