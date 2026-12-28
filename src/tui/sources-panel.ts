import { existsSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";
import type { ExtensionContext } from "@earendil-works/pi-coding-agent";
import type { DatasourcePreview } from "../datasource/types.ts";
import type { AnswerSources, CitedSourceItem, TerminalHost } from "./contract.ts";
import { showPanel } from "./panel.ts";
import { excerptText, type SourceRef } from "./source-ref.ts";
import { labelWidth, type SourcesStore, sourceRow } from "./sources-block.ts";
import { GLYPH, joinDot, oneLine, type Paint, wrap } from "./style.ts";

type SourceHost = Pick<TerminalHost, "openTarget" | "previewSource">;

const MARKUP_ENTITIES: Readonly<Record<string, string>> = {
	amp: "&",
	lt: "<",
	gt: ">",
	quot: '"',
	apos: "'",
	nbsp: " ",
};
const HIDDEN_ELEMENTS: ReadonlySet<string> = new Set(["script", "style"]);
const LINE_ELEMENTS = /^(?:p|div|tr|li|h\d)$/u;

export function failureText(error: unknown): string {
	return oneLine(error instanceof Error ? error.message : String(error));
}

function plainMarkup(html: string): string {
	let hiddenBy: string | undefined;
	let text = "";
	for (const [index, part] of html.split(/<([^>]*)>/u).entries()) {
		if (index % 2 === 0) {
			if (hiddenBy === undefined) text += part;
			continue;
		}
		const [, closing, name] = /^(\/?)([a-z][a-z\d]*)/iu.exec(part)?.map((group) => group.toLowerCase()) ?? [];
		if (name === undefined) continue;
		if (hiddenBy !== undefined) {
			if (closing && name === hiddenBy) hiddenBy = undefined;
		} else if (!closing && HIDDEN_ELEMENTS.has(name)) hiddenBy = name;
		else if (name === "br" || (closing && LINE_ELEMENTS.test(name))) text += "\n";
	}
	return text
		.replace(/&(amp|lt|gt|quot|apos|nbsp);/giu, (raw, name: string) => MARKUP_ENTITIES[name.toLowerCase()] ?? raw)
		.replace(/\n{3,}/gu, "\n\n")
		.trim();
}

function paragraphs(text: string, width: number, paint: Paint, tone: "text" | "muted" = "text"): string[] {
	return text
		.split(/\r?\n/u)
		.flatMap((line) => wrap(oneLine(line), width))
		.map((row) => paint.fg(tone, row));
}

function previewTitle(preview: Exclude<DatasourcePreview, { kind: "file" }>): string {
	return oneLine(preview.kind === "mail" ? preview.subject : preview.title);
}

function previewBody(
	preview: Exclude<DatasourcePreview, { kind: "file" }>,
	width: number,
	paint: Paint,
): { readonly body: string[]; readonly focusRow?: number } {
	if (preview.kind === "web") {
		return {
			body: [...paragraphs(preview.url, width, paint, "muted"), "", ...paragraphs(preview.excerpt, width, paint)],
		};
	}
	if (preview.kind === "mail") {
		const fields: readonly (readonly [string, string])[] = [
			["From", preview.from.join(", ")],
			["To", preview.to.join(", ")],
			["Cc", preview.cc.join(", ")],
			["Date", preview.date ?? ""],
			["Files", preview.attachments.map((attachment) => attachment.name).join(", ")],
		];
		return {
			body: [
				...fields
					.filter(([, value]) => value !== "")
					.flatMap(([name, value]) => paragraphs(`${name}: ${value}`, width, paint, "muted")),
				"",
				...paragraphs(preview.text ?? plainMarkup(preview.html ?? ""), width, paint),
			],
		};
	}
	const body: string[] = [];
	if (preview.subtitle !== undefined) body.push(...paragraphs(preview.subtitle, width, paint, "muted"), "");
	let focusRow: number | undefined;
	for (const message of preview.messages) {
		const mark = message.highlighted === true ? paint.fg("accent", `${GLYPH.prompt} `) : "  ";
		const sender = paint.fg(message.highlighted === true ? "accent" : "muted", oneLine(message.sender));
		const time = message.timestamp === undefined ? "" : paint.fg("dim", oneLine(message.timestamp));
		if (message.highlighted === true) focusRow ??= body.length;
		body.push(`${mark}${joinDot([sender, time], paint)}`);
		body.push(...paragraphs(message.text, Math.max(1, width - 2), paint).map((row) => `  ${row}`));
	}
	return { body, ...(focusRow === undefined ? {} : { focusRow }) };
}

function openFile(url: string, title: string, host: SourceHost, ctx: ExtensionContext): void {
	if (existsSync(fileURLToPath(url))) host.openTarget(url);
	else ctx.ui.notify(`File not found: ${title}`, "warning");
}

export async function openSource(
	source: CitedSourceItem,
	ref: SourceRef,
	host: SourceHost,
	ctx: ExtensionContext,
): Promise<void> {
	if (ref.kind === "file" && ref.url !== undefined) return openFile(ref.url, ref.title, host, ctx);
	if (ref.kind === "web") {
		if (ref.url === undefined) ctx.ui.notify(`Cannot open ${ref.title}`, "warning");
		else host.openTarget(ref.url);
		return;
	}
	let preview: DatasourcePreview | null;
	try {
		preview = await host.previewSource(source.source);
	} catch (error) {
		ctx.ui.notify(`Cannot read ${ref.title}: ${failureText(error)}`, "warning");
		return;
	}
	if (preview === null) {
		ctx.ui.notify(`No preview for ${ref.title}`, "warning");
		return;
	}
	if (preview.kind === "file") return openFile(pathToFileURL(preview.path).href, ref.title, host, ctx);
	const shown = preview;
	const link = shown.kind === "web" && /^https?:\/\//iu.test(shown.url) ? shown.url : undefined;
	await showPanel(
		ctx,
		(width) => ({
			title: joinDot([ref.title, previewTitle(shown)], ctx.ui.theme),
			...previewBody(shown, width, ctx.ui.theme),
			hint: link === undefined ? "↑↓ scroll · esc close" : "↑↓ scroll · enter open · esc close",
		}),
		link === undefined ? {} : { enter: () => host.openTarget(link) },
	);
}

interface ItemListOptions {
	readonly items: readonly CitedSourceItem[];
	readonly selected: number;
	readonly numbered: boolean;
	readonly refOf: (source: string) => SourceRef;
	readonly width: number;
	readonly paint: Paint;
}

export function itemList({ items, selected, numbered, refOf, width, paint }: ItemListOptions): string[] {
	const labels = numbered ? labelWidth(items) : 0;
	const rows = items.map((item, index) => {
		const mark = index === selected ? paint.fg("accent", `${GLYPH.prompt} `) : "  ";
		return mark + sourceRow({ item, ref: refOf(item.source), labelWidth: labels, width, paint });
	});
	const excerpts = (items[selected]?.locations ?? [])
		.map((location) => excerptText(location.excerpt, items[selected]?.source ?? ""))
		.filter((excerpt) => excerpt !== "")
		.flatMap((excerpt) => ["", ...wrap(excerpt, Math.max(1, width - 2)).map((row) => `  ${row}`)]);
	return [...rows, ...excerpts.map((row) => paint.fg("muted", row))];
}

function openableItems(answer: AnswerSources): readonly CitedSourceItem[] {
	return answer.cited.length > 0
		? answer.cited
		: answer.checked.map((source) => ({ number: 0, source, locations: [] }));
}

function findCited(answers: readonly AnswerSources[], number: number): CitedSourceItem | undefined {
	for (const answer of [...answers].reverse()) {
		const found = answer.cited.find((item) => item.number === number);
		if (found !== undefined) return found;
	}
	return undefined;
}

export async function showSourcesPanel(
	ctx: ExtensionContext,
	store: SourcesStore,
	refOf: (source: string) => SourceRef,
	host: SourceHost,
	number?: number,
): Promise<void> {
	const answers = store.all().filter((answer) => openableItems(answer).length > 0);
	if (number !== undefined) {
		const found = findCited(answers, number);
		if (found === undefined) ctx.ui.notify("No source with that number. Run /sources to see the list.", "warning");
		else await openSource(found, refOf(found.source), host, ctx);
		return;
	}
	if (answers.length === 0) {
		ctx.ui.notify("No sources yet. Ask a question first.", "info");
		return;
	}
	let answerIndex = answers.length - 1;
	let selected = 0;
	const current = (): AnswerSources => answers[answerIndex] as AnswerSources;
	const showAnswer = (index: number): void => {
		const next = Math.max(0, Math.min(index, answers.length - 1));
		if (next !== answerIndex) selected = 0;
		answerIndex = next;
	};
	await showPanel(
		ctx,
		(width) => {
			const paint = ctx.ui.theme;
			const answer = current();
			const items = openableItems(answer);
			const position = answers.length > 1 ? ` · ←→ answer ${answerIndex + 1} of ${answers.length}` : "";
			return {
				title: joinDot(["Sources", oneLine(answer.question)], paint),
				body: itemList({ items, selected, numbered: answer.cited.length > 0, refOf, width, paint }),
				focusRow: selected,
				hint: `↑↓ choose · enter open${position} · esc close`,
			};
		},
		{
			up: () => {
				selected = Math.max(0, selected - 1);
			},
			down: () => {
				selected = Math.min(openableItems(current()).length - 1, selected + 1);
			},
			left: () => showAnswer(answerIndex - 1),
			right: () => showAnswer(answerIndex + 1),
			enter: () => {
				const item = openableItems(current())[selected];
				if (item === undefined) return;
				openSource(item, refOf(item.source), host, ctx).catch((error: unknown) =>
					ctx.ui.notify(failureText(error), "warning"),
				);
			},
		},
	);
}
