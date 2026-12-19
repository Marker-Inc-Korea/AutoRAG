import type { RetroEvidence, RetroTopics } from "./collect.ts";
import type { RetroLanguage } from "./labels.ts";
import { isSingleDay, localDateLabel, type RetroPeriod } from "./periods.ts";

export const RETRO_MAX_HIGHLIGHTS = 5;

export const RETRO_MAX_STORY_SENTENCES = 4;

export const RETRO_MAX_LEARNED = 3;

export const RETRO_MAX_NEXT = 3;

export const RETRO_EVIDENCE_EXCERPT_CHARS = 600;

export type RetroCompleter = (prompt: string) => Promise<string>;

export interface RetroHighlight {
	readonly text: string;
	readonly citations: readonly string[];
}

export interface RetroPeriodSummary {
	readonly headline?: RetroHighlight;
	readonly story: readonly RetroHighlight[];
	readonly highlights: readonly RetroHighlight[];
	readonly learned: readonly RetroHighlight[];
	readonly next: readonly RetroHighlight[];
	readonly droppedCitations: number;
	readonly droppedHighlights: number;
}

export const EMPTY_RETRO_SUMMARY: RetroPeriodSummary = {
	story: [],
	highlights: [],
	learned: [],
	next: [],
	droppedCitations: 0,
	droppedHighlights: 0,
};

const LANGUAGE_NAMES: Readonly<Record<RetroLanguage, string>> = { ko: "Korean", en: "English" };

function excerpt(content: string, limit: number): string {
	const flat = content.replace(/\s+/gu, " ").trim();
	return flat.length <= limit ? flat : `${flat.slice(0, limit)}…`;
}

function timeOfDay(timeMs: number): string {
	const date = new Date(timeMs);
	return `${String(date.getHours()).padStart(2, "0")}:${String(date.getMinutes()).padStart(2, "0")}`;
}

export function buildRetroPrompt(
	period: RetroPeriod,
	evidence: readonly RetroEvidence[],
	language?: RetroLanguage,
	topics: RetroTopics = "work",
): string {
	const daily = isSingleDay(period.since, period.until);
	const lines = evidence.map((item) => {
		const when = daily ? `${localDateLabel(item.timeMs)} ${timeOfDay(item.timeMs)}` : localDateLabel(item.timeMs);
		return `[${item.ref}] ${when} · ${item.title ?? item.source}\n${excerpt(item.content, RETRO_EVIDENCE_EXCERPT_CHARS)}`;
	});
	const voice =
		language === undefined
			? "Write in the language most of the evidence is written in."
			: `Write in ${LANGUAGE_NAMES[language]}.`;
	const intro =
		topics === "life"
			? `You are helping someone look back on their own life for the period ${period.label} ` +
				`(${localDateLabel(period.since)} to before ${localDateLabel(period.until)}). ` +
				`Write a warm, personal retrospective in their own voice ("I" or no subject), like a short journal entry, ` +
				`using only what the evidence below shows.\n\n`
			: daily
				? `You are writing someone's work log for ${localDateLabel(period.since)}, so they can skim it the next morning ` +
					`before a stand-up or meeting. Whatever their job, summarize what they worked on in their own voice ` +
					`("I" or no subject), plainly and concretely, using only what the evidence below shows.\n\n`
				: `You are writing someone's work retrospective for the period ${period.label} ` +
					`(${localDateLabel(period.since)} to before ${localDateLabel(period.until)}), so they can review what they ` +
					`worked on and plan what comes next. Whatever their job, write in their own voice ("I" or no subject), ` +
					`plainly and concretely, using only what the evidence below shows.\n\n`;
	const unit = daily ? "day" : "period";
	return (
		intro +
		`Return five parts:\n` +
		`- headline: one short line that captures the ${unit}.\n` +
		`- story: ${RETRO_MAX_STORY_SENTENCES} sentences at most that read as a small narrative of the ${unit}, in time order.\n` +
		`- highlights: at most ${RETRO_MAX_HIGHLIGHTS} concrete things that happened, one short sentence each.\n` +
		`- learned: at most ${RETRO_MAX_LEARNED} things learned or realized, only when the evidence shows it; otherwise an empty list.\n` +
		`- next: at most ${RETRO_MAX_NEXT} things to pick up next: unfinished work, follow-ups, or plans the evidence states; otherwise an empty list.\n\n` +
		`Rules:\n` +
		`- Every item, including the headline and each story sentence, cites the evidence it rests on by id, e.g. "e3".\n` +
		`- No speculation, no advice, no feelings or facts the evidence does not show.\n` +
		(topics === "work"
			? `- Leave out personal matters unrelated to work (family, health, money, private relationships), even when the evidence mentions them.\n`
			: "") +
		`- ${voice}\n` +
		`- If nothing notable happened, return empty lists and omit the headline.\n` +
		`- Reply with JSON only, no prose: {"headline": {"text": "...", "evidence": ["e1"]}, "story": [{"text": "...", "evidence": ["e1"]}], ` +
		`"highlights": [{"text": "...", "evidence": ["e1", "e2"]}], "learned": [{"text": "...", "evidence": ["e2"]}], ` +
		`"next": [{"text": "...", "evidence": ["e3"]}]}\n\n` +
		`Evidence:\n\n${lines.join("\n\n")}`
	);
}

function jsonObjectIn(text: string): unknown {
	const start = text.indexOf("{");
	const end = text.lastIndexOf("}");
	if (start === -1 || end <= start) return undefined;
	try {
		return JSON.parse(text.slice(start, end + 1));
	} catch {
		return undefined;
	}
}

function field(value: unknown, key: string): unknown {
	return typeof value === "object" && value !== null && key in value
		? (value as Record<string, unknown>)[key]
		: undefined;
}

function refsIn(value: unknown): string[] {
	if (typeof value === "number" && Number.isInteger(value) && value > 0) return [`e${value}`];
	if (typeof value !== "string") return [];
	return [...value.matchAll(/\be?(\d+)\b/giu)].map((match) => `e${match[1]}`);
}

function citationsOf(entry: unknown): string[] {
	const raw = field(entry, "evidence");
	const values = Array.isArray(raw) ? raw : raw === undefined ? [] : [raw];
	return values.flatMap(refsIn);
}

interface Tally {
	droppedCitations: number;
	droppedHighlights: number;
}

function citedItem(entry: unknown, validRefs: ReadonlySet<string>, tally: Tally): RetroHighlight | undefined {
	const body = field(entry, "text");
	if (typeof body !== "string" || body.trim() === "") return undefined;
	const cited = citationsOf(entry);
	const valid = cited.filter((ref) => validRefs.has(ref));
	tally.droppedCitations += cited.length - valid.length;
	if (valid.length === 0) {
		tally.droppedHighlights++;
		return undefined;
	}
	return { text: body.trim(), citations: [...new Set(valid)] };
}

function citedList(value: unknown, limit: number, validRefs: ReadonlySet<string>, tally: Tally): RetroHighlight[] {
	const items: RetroHighlight[] = [];
	for (const entry of Array.isArray(value) ? value : []) {
		const item = citedItem(entry, validRefs, tally);
		if (item === undefined) continue;
		if (items.length === limit) {
			tally.droppedHighlights++;
			continue;
		}
		items.push(item);
	}
	return items;
}

export function parseRetroSummary(text: string, validRefs: ReadonlySet<string>): RetroPeriodSummary {
	const parsed = jsonObjectIn(text);
	const tally: Tally = { droppedCitations: 0, droppedHighlights: 0 };
	const headlineRaw = field(parsed, "headline");
	const headline = headlineRaw === undefined ? undefined : citedItem(headlineRaw, validRefs, tally);
	const story = citedList(field(parsed, "story"), RETRO_MAX_STORY_SENTENCES, validRefs, tally);
	const highlights = citedList(field(parsed, "highlights"), RETRO_MAX_HIGHLIGHTS, validRefs, tally);
	const learned = citedList(field(parsed, "learned"), RETRO_MAX_LEARNED, validRefs, tally);
	const next = citedList(field(parsed, "next"), RETRO_MAX_NEXT, validRefs, tally);
	return {
		...(headline === undefined ? {} : { headline }),
		story,
		highlights,
		learned,
		next,
		droppedCitations: tally.droppedCitations,
		droppedHighlights: tally.droppedHighlights,
	};
}

export async function summarizeRetroPeriod(
	complete: RetroCompleter,
	period: RetroPeriod,
	evidence: readonly RetroEvidence[],
	language?: RetroLanguage,
	topics: RetroTopics = "work",
): Promise<RetroPeriodSummary> {
	if (evidence.length === 0) return EMPTY_RETRO_SUMMARY;
	const reply = await complete(buildRetroPrompt(period, evidence, language, topics));
	return parseRetroSummary(reply, new Set(evidence.map((item) => item.ref)));
}
