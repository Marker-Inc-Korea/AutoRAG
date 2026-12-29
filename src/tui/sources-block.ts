import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { visibleWidth } from "@earendil-works/pi-tui";
import { Type } from "typebox";
import { Value } from "typebox/value";
import { type AnswerSources, type CitedSourceItem, SOURCES_ENTRY } from "./contract.ts";
import { describeLocations, excerptText, type SourceRef } from "./source-ref.ts";
import { clip, formatDuration, GLYPH, joinDot, type Paint, pad, wrap } from "./style.ts";

const MAX_ROWS = 8;

const answerSourcesSchema = Type.Object({
	question: Type.String(),
	cited: Type.Array(
		Type.Object({
			number: Type.Integer({ minimum: 1 }),
			source: Type.String(),
			locations: Type.Array(
				Type.Object({
					lineStart: Type.Optional(Type.Number()),
					lineEnd: Type.Optional(Type.Number()),
					pageStart: Type.Optional(Type.Number()),
					pageEnd: Type.Optional(Type.Number()),
					startSec: Type.Optional(Type.Number()),
					endSec: Type.Optional(Type.Number()),
					section: Type.Optional(Type.String()),
					excerpt: Type.String(),
				}),
			),
		}),
	),
	checked: Type.Array(Type.String()),
	removed: Type.Integer({ minimum: 0 }),
	unresolved: Type.Optional(Type.Integer({ minimum: 0 })),
	rejected: Type.Optional(Type.Array(Type.String())),
	elapsedMs: Type.Number(),
});

const sessionEntrySchema = Type.Object({
	type: Type.Literal("custom"),
	customType: Type.Literal(SOURCES_ENTRY),
	data: Type.Unknown(),
});

const messageEntrySchema = Type.Object({
	type: Type.Literal("message"),
	message: Type.Object({ role: Type.String(), content: Type.Unknown() }),
});

const textBlockSchema = Type.Object({ type: Type.Literal("text"), text: Type.String() });

const NOTHING_REJECTED: ReadonlySet<string> = new Set();

function entrySources(entry: unknown): AnswerSources | undefined {
	return Value.Check(sessionEntrySchema, entry) ? parseAnswerSources(entry.data) : undefined;
}

function answerTexts(entry: unknown): readonly string[] | undefined {
	if (!Value.Check(messageEntrySchema, entry)) return undefined;
	const { role, content } = entry.message;
	if (role === "user") return [];
	if (role !== "assistant" || !Array.isArray(content)) return undefined;
	return content.flatMap((block: unknown) => (Value.Check(textBlockSchema, block) ? [block.text.trim()] : []));
}

function rejectedSources({ cited, rejected = [] }: AnswerSources): ReadonlySet<string> {
	const kept = new Set(cited.map(({ source }) => source.normalize("NFC")));
	return new Set(rejected.map((source) => source.normalize("NFC")).filter((source) => !kept.has(source)));
}

export function hasSourceNews({ cited, checked, removed, unresolved = 0 }: AnswerSources): boolean {
	return cited.length + checked.length + removed + unresolved > 0;
}

export function parseAnswerSources(data: unknown): AnswerSources | undefined {
	return Value.Check(answerSourcesSchema, data) ? data : undefined;
}

export class SourcesStore {
	private answers: AnswerSources[] = [];
	private rejectedByAnswer = new Map<string, ReadonlySet<string>>();

	add(sources: AnswerSources, branch: readonly unknown[] = []): void {
		const texts = branch.map(answerTexts).filter((found) => found !== undefined);
		this.record(sources, texts.at(-1) ?? []);
	}

	restore(entries: readonly unknown[]): void {
		this.answers = [];
		this.rejectedByAnswer = new Map();
		let texts: readonly string[] = [];
		for (const entry of entries) {
			texts = answerTexts(entry) ?? texts;
			const sources = entrySources(entry);
			if (sources !== undefined) this.record(sources, texts);
		}
	}

	rejectedIn(answer: string): ReadonlySet<string> {
		return this.rejectedByAnswer.get(answer.trim()) ?? NOTHING_REJECTED;
	}

	private record(sources: AnswerSources, texts: readonly string[]): void {
		this.answers.push(sources);
		const rejected = rejectedSources(sources);
		if (rejected.size > 0) for (const text of texts) this.rejectedByAnswer.set(text, rejected);
	}

	all(): readonly AnswerSources[] {
		return this.answers;
	}

	latest(): AnswerSources | undefined {
		return this.answers.at(-1);
	}
}

function titleWidth(width: number): number {
	if (width >= 80) return 32;
	return Math.max(8, Math.min(22, Math.floor(width * 0.4)));
}

export interface SourceRowOptions {
	readonly item: Pick<CitedSourceItem, "number" | "source" | "locations">;
	readonly ref: SourceRef;
	readonly labelWidth: number;
	readonly width: number;
	readonly paint: Paint;
}

export function sourceRow({ item, ref, labelWidth, width, paint }: SourceRowOptions): string {
	const label = labelWidth === 0 ? "" : `${paint.fg("mdLink", pad(`[${item.number}]`, labelWidth))} `;
	const details = [ref.detail ?? "", describeLocations(item.locations)].filter((part) => part !== "");
	const where = joinDot(
		details.map((part) => paint.fg("muted", part)),
		paint,
	);
	const column = titleWidth(width);
	const title =
		where === "" ? paint.fg("text", ref.title) : `${paint.fg("text", pad(clip(ref.title, column - 2), column))}`;
	return `${label}${title}${where}`;
}

export function labelWidth(items: readonly CitedSourceItem[]): number {
	return Math.max(0, ...items.map((item) => visibleWidth(`[${item.number}]`)));
}

export function renderSourcesBlock(
	sources: AnswerSources,
	refOf: (source: string) => SourceRef,
	width: number,
	expanded: boolean,
	paint: Paint,
): string[] {
	if (!hasSourceNews(sources)) return [];
	const { cited, checked, removed, unresolved = 0, elapsedMs } = sources;
	const total = cited.length + checked.length;
	const limit = expanded ? Number.POSITIVE_INFINITY : MAX_ROWS;
	const elapsed = paint.fg("dim", formatDuration(elapsedMs));
	const message = (color: "dim" | "warning", text: string): string[] =>
		wrap(text, width - 3).map((row) => `   ${paint.fg(color, row)}`);
	const dropped = (count: number, reason: string): string[] => {
		const noun = count === 1 ? "citation" : "citations";
		return count === 0 ? [] : message("warning", `${count} ${noun} removed ${GLYPH.separator} ${reason}`);
	};
	const more = (count: number): string[] => (count > 0 ? [`   ${paint.fg("dim", `+${count}`)}`] : []);
	const checkedRows = checked
		.slice(0, limit)
		.map((source) => refOf(source))
		.map((ref) => {
			const detail = ref.detail === undefined ? "" : paint.fg("dim", `  ${ref.detail}`);
			return `   ${paint.fg("muted", ref.title)}${detail}`;
		});
	const rows: string[] = [];
	if (cited.length === 0) {
		rows.push(
			` ${joinDot([paint.fg("warning", total === 0 ? "No sources" : "Checked, not cited"), elapsed], paint)}`,
		);
		rows.push(...checkedRows, ...more(checked.length - limit));
		rows.push(...message("dim", "No source was cited, so check this before you use it."));
	} else {
		const count = paint.fg("muted", `${cited.length} cited of ${total} checked`);
		rows.push(` ${joinDot([paint.fg("muted", paint.bold("Sources")), count, elapsed], paint)}`);
		const labels = labelWidth(cited);
		for (const item of cited.slice(0, limit)) {
			rows.push(`   ${sourceRow({ item, ref: refOf(item.source), labelWidth: labels, width, paint })}`);
			if (!expanded) continue;
			for (const { excerpt } of item.locations) {
				const text = excerptText(excerpt, item.source);
				if (text === "") continue;
				rows.push(...wrap(text, Math.max(1, width - 6)).map((row) => `     ${paint.fg("dim", row)}`));
			}
		}
		rows.push(...more(cited.length - limit));
		if (expanded && checked.length > 0) rows.push(`   ${paint.fg("dim", "Checked, not cited")}`, ...checkedRows);
	}
	rows.push(...dropped(removed, "judged unrelated"), ...dropped(unresolved, "no matching source"));
	if (cited.length > 0) rows.push(`   ${paint.fg("dim", "/sources to open one")}`);
	return rows.map((row) => clip(row, width));
}

export function registerSourcesBlock(
	pi: ExtensionAPI,
	store: SourcesStore,
	refOf: (source: string) => SourceRef,
): void {
	const restore = (_event: unknown, ctx: ExtensionContext): void => store.restore(ctx.sessionManager.getBranch());
	pi.on("session_start", restore);
	pi.on("session_tree", restore);
	pi.registerEntryRenderer(SOURCES_ENTRY, (entry, { expanded }, theme) => {
		const sources = parseAnswerSources(entry.data);
		if (sources === undefined || !hasSourceNews(sources)) return undefined;
		return {
			render: (width) => renderSourcesBlock(sources, refOf, width, expanded, theme),
			invalidate: () => undefined,
		};
	});
}
