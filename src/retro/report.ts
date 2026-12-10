import type { RetrievalDiagnostic, RetrievalUnsearchedSurface } from "../retrieval/types.ts";
import type { RetroCollection, RetroEvidence } from "./collect.ts";
import { localDateLabel, type RetroGranularity } from "./periods.ts";
import type { RetroHighlight, RetroPeriodSummary } from "./summarize.ts";

export const RETRO_LIST_EXCERPT_CHARS = 140;

export interface RetroReportEvidence {
	readonly ref: string;
	readonly source: string;
	readonly method: string;
	readonly date: string;
	readonly timeMs: number;
	readonly excerpt: string;
}

export interface RetroReportPeriod {
	readonly label: string;
	readonly since: string;
	readonly until: string;
	readonly highlights: readonly RetroHighlight[];
	readonly evidence: readonly RetroReportEvidence[];
	readonly untimed: number;
	readonly droppedCitations: number;
	readonly droppedHighlights: number;
}

export interface RetroReport {
	readonly ok: true;
	readonly since: string;
	readonly until: string;
	readonly granularity: RetroGranularity;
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
		date: localDateLabel(item.timeMs),
		timeMs: item.timeMs,
		excerpt: flatExcerpt(item.content, RETRO_LIST_EXCERPT_CHARS),
	};
}

export function buildRetroReport(input: BuildRetroReportInput): RetroReport {
	return {
		ok: true,
		since: localDateLabel(input.since),
		until: localDateLabel(input.until),
		granularity: input.granularity,
		summarized: input.summaries !== undefined,
		probes: [...input.probes],
		periods: input.collection.periods.map(({ period, evidence, untimed }) => {
			const summary = input.summaries?.get(period.label);
			return {
				label: period.label,
				since: localDateLabel(period.since),
				until: localDateLabel(period.until),
				highlights: summary?.highlights ?? [],
				evidence: evidence.map(reportEvidence),
				untimed,
				droppedCitations: summary?.droppedCitations ?? 0,
				droppedHighlights: summary?.droppedHighlights ?? 0,
			};
		}),
		diagnostics: [...input.collection.diagnostics],
		unsearched: [...input.collection.unsearched],
	};
}

function citationMarks(refs: readonly string[]): string {
	return refs.map((ref) => `[${ref}]`).join("");
}

function inlineCode(text: string): string {
	return `\`${text.replaceAll("`", "'")}\``;
}

function periodLines(period: RetroReportPeriod, summarized: boolean): string[] {
	const lines = [`## ${period.label}`, ""];
	if (period.evidence.length === 0) {
		lines.push("_Nothing dated in this period was found._", "");
		return lines;
	}
	if (summarized && period.highlights.length > 0) {
		for (const highlight of period.highlights)
			lines.push(`- ${highlight.text} ${citationMarks(highlight.citations)}`);
	} else {
		if (summarized)
			lines.push("_No highlight could be supported by the evidence; the dated evidence is listed instead._", "");
		for (const item of period.evidence) lines.push(`- ${item.date} · ${item.excerpt} [${item.ref}]`);
	}
	lines.push("");
	return lines;
}

function citedRefs(report: RetroReport): Set<string> {
	const refs = new Set<string>();
	for (const period of report.periods) {
		if (report.summarized && period.highlights.length > 0) {
			for (const highlight of period.highlights) for (const ref of highlight.citations) refs.add(ref);
		} else {
			for (const item of period.evidence) refs.add(item.ref);
		}
	}
	return refs;
}

export function renderRetroMarkdown(report: RetroReport): string {
	const evidenceCount = report.periods.reduce((count, period) => count + period.evidence.length, 0);
	const lines = [
		`# Retrospective ${report.since} – ${report.until}`,
		"",
		`_${report.periods.length} ${report.granularity} period(s) · ${evidenceCount} dated evidence item(s) · ${
			report.summarized ? "summarized by the configured model" : "evidence only, no model"
		}. The end date is exclusive._`,
		"",
	];
	for (const period of report.periods) lines.push(...periodLines(period, report.summarized));

	const refs = citedRefs(report);
	const sources = report.periods.flatMap((period) => period.evidence.filter((item) => refs.has(item.ref)));
	if (sources.length > 0) {
		lines.push("## Sources", "");
		for (const item of sources)
			lines.push(`- [${item.ref}] ${item.date} · ${inlineCode(item.source)} (${item.method})`);
		lines.push("");
	}

	const untimed = report.periods.reduce((count, period) => count + period.untimed, 0);
	const droppedHighlights = report.periods.reduce((count, period) => count + period.droppedHighlights, 0);
	if (report.unsearched.length > 0 || untimed > 0 || droppedHighlights > 0) {
		lines.push("## Coverage", "");
		for (const entry of report.unsearched) {
			lines.push(`- Not searched: ${entry.surface} (${entry.methods.join(", ")}): ${entry.reason}`);
		}
		if (untimed > 0)
			lines.push(`- ${untimed} undated result(s) were excluded because they could not be placed on the timeline.`);
		if (droppedHighlights > 0) {
			lines.push(
				`- ${droppedHighlights} model highlight(s) were dropped because they cited no collected evidence or exceeded the per-period limit.`,
			);
		}
		lines.push("");
	}
	return `${lines.join("\n").trimEnd()}\n`;
}
