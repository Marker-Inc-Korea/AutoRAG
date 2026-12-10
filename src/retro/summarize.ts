import type { RetroEvidence } from "./collect.ts";
import { localDateLabel, type RetroPeriod } from "./periods.ts";

export const RETRO_MAX_HIGHLIGHTS = 5;

export const RETRO_EVIDENCE_EXCERPT_CHARS = 600;

export type RetroCompleter = (prompt: string) => Promise<string>;

export interface RetroHighlight {
	readonly text: string;
	readonly citations: readonly string[];
}

export interface RetroPeriodSummary {
	readonly highlights: readonly RetroHighlight[];
	readonly droppedCitations: number;
	readonly droppedHighlights: number;
}

function excerpt(content: string, limit: number): string {
	const flat = content.replace(/\s+/gu, " ").trim();
	return flat.length <= limit ? flat : `${flat.slice(0, limit)}…`;
}

export function buildRetroPrompt(period: RetroPeriod, evidence: readonly RetroEvidence[]): string {
	const lines = evidence.map(
		(item) =>
			`[${item.ref}] ${localDateLabel(item.timeMs)} · ${item.source}\n${excerpt(item.content, RETRO_EVIDENCE_EXCERPT_CHARS)}`,
	);
	return (
		`You are writing one section of a personal retrospective timeline for the period ${period.label} ` +
		`(${localDateLabel(period.since)} to before ${localDateLabel(period.until)}).\n\n` +
		`Rules:\n` +
		`- Pick at most ${RETRO_MAX_HIGHLIGHTS} things that actually happened in this period, most significant first.\n` +
		`- Every highlight must be supported by the evidence below and cite it by id, e.g. "e3".\n` +
		`- One short sentence per highlight. No speculation, no advice, nothing the evidence does not say.\n` +
		`- Write in the language most of the evidence is written in.\n` +
		`- If nothing notable happened, return an empty list.\n` +
		`- Reply with JSON only, no prose: {"highlights": [{"text": "...", "evidence": ["e1", "e2"]}]}\n\n` +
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

function rawHighlights(value: unknown): unknown[] {
	if (typeof value !== "object" || value === null || !("highlights" in value)) return [];
	const list = (value as { highlights: unknown }).highlights;
	return Array.isArray(list) ? list : [];
}

function refsIn(value: unknown): string[] {
	if (typeof value === "number" && Number.isInteger(value) && value > 0) return [`e${value}`];
	if (typeof value !== "string") return [];
	return [...value.matchAll(/\be?(\d+)\b/giu)].map((match) => `e${match[1]}`);
}

function citationsOf(entry: object): string[] {
	const raw = "evidence" in entry ? (entry as { evidence: unknown }).evidence : undefined;
	const values = Array.isArray(raw) ? raw : raw === undefined ? [] : [raw];
	return values.flatMap(refsIn);
}

export function parseRetroHighlights(text: string, validRefs: ReadonlySet<string>): RetroPeriodSummary {
	const highlights: RetroHighlight[] = [];
	let droppedCitations = 0;
	let droppedHighlights = 0;
	for (const entry of rawHighlights(jsonObjectIn(text))) {
		if (typeof entry !== "object" || entry === null) continue;
		const body = "text" in entry ? (entry as { text: unknown }).text : undefined;
		if (typeof body !== "string" || body.trim() === "") continue;
		const cited = citationsOf(entry);
		const kept = [...new Set(cited.filter((ref) => validRefs.has(ref)))];
		droppedCitations += cited.length - cited.filter((ref) => validRefs.has(ref)).length;
		if (kept.length === 0 || highlights.length === RETRO_MAX_HIGHLIGHTS) {
			droppedHighlights++;
			continue;
		}
		highlights.push({ text: body.trim(), citations: kept });
	}
	return { highlights, droppedCitations, droppedHighlights };
}

export async function summarizeRetroPeriod(
	complete: RetroCompleter,
	period: RetroPeriod,
	evidence: readonly RetroEvidence[],
): Promise<RetroPeriodSummary> {
	if (evidence.length === 0) return { highlights: [], droppedCitations: 0, droppedHighlights: 0 };
	const reply = await complete(buildRetroPrompt(period, evidence));
	return parseRetroHighlights(reply, new Set(evidence.map((item) => item.ref)));
}
