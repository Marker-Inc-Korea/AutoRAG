import { type ExtensionAPI, type ExtensionContext, keyText } from "@earendil-works/pi-coding-agent";
import { getKeybindings, isKeyRelease, visibleWidth } from "@earendil-works/pi-tui";
import { INTENT_FIELD, normalizeIntent } from "../agent/intent-tracing.ts";
import type { SearchProgressSnapshot, SearchProgressStep } from "../agent/search-progress.ts";
import type { TerminalHost } from "./contract.ts";
import { clip, formatDuration, GLYPH, oneLine, type Paint, plainLines, spinnerFrame, wrap } from "./style.ts";
import { originalUserText, renderQuestion } from "./user-text.ts";

export interface ActivityModel {
	readonly snapshot: SearchProgressSnapshot;
	readonly intent?: string;
	readonly thinking?: string;
	readonly pendingQuestion?: string;
	readonly queued: readonly string[];
	readonly now: number;
}

const WIDGET_KEY = "autorag-activity";
const FRAME_MS = 80;
const DATASOURCE_PREFIX = "datasource:";
const SHOWN_QUEUE = 3;
const HINT_MIN_TEXT = 12;
const THINKING_ROWS = 3;
const THINKING_KEPT = 1_000;

const PLANNING = "Chose where to look";
const DOCUMENTS = "Documents";
const FILE_NAMES = "File names";
const RANKED = "Ranked";
const WEB = "Web";

const LABELS: ReadonlyMap<string, string> = new Map([
	["decision-model", PLANNING],
	["route", PLANNING],
	["datasource-select", PLANNING],
	["decompose", PLANNING],
	["lightfind", FILE_NAMES],
	["rerank", RANKED],
	["web", WEB],
]);

const RUNNING_TEXT: ReadonlyMap<string, string> = new Map([
	[PLANNING, "Choosing where to look"],
	[DOCUMENTS, "Searching documents"],
	[FILE_NAMES, "Searching file names"],
	[RANKED, "Ranking results"],
	[WEB, "Searching the web"],
]);

const MODEL_STEPS: ReadonlySet<string> = new Set(["answer", "late-evidence", "organize", "extra", "recover"]);

export function stepLabel(id: string, fallback: string): string | undefined {
	if (MODEL_STEPS.has(id)) return undefined;
	if (id.startsWith("minsync")) return DOCUMENTS;
	return LABELS.get(id) ?? fallback.replace(/^Datasource /u, "");
}

function liveText({ intent, snapshot, thinking }: ActivityModel): string {
	if (thinking !== undefined) return "Thinking";
	if (intent !== undefined) return oneLine(intent);
	const step = snapshot.steps.filter((entry) => entry.status === "running").at(-1);
	if (step === undefined) return "Working";
	const label = stepLabel(step.id, step.label);
	if (label === undefined) return oneLine(step.label);
	return RUNNING_TEXT.get(label) ?? `Searching ${oneLine(label)}`;
}

function interruptKey(): string {
	const key = keyText("app.interrupt");
	return key === "" || key === "escape" ? "esc" : key;
}

function liveRow(model: ActivityModel, width: number, paint: Paint): string {
	const elapsed = formatDuration(model.now - model.snapshot.startedAt);
	const text = liveText(model);
	const lead = ` ${paint.fg("accent", spinnerFrame(model.now))} `;
	const room = (suffix: string): number => width - visibleWidth(lead) - visibleWidth(suffix);
	const separator = ` ${GLYPH.separator} `;
	const full = `${separator}${elapsed}${separator}${interruptKey()} to stop`;
	const suffix = room(full) >= Math.min(HINT_MIN_TEXT, visibleWidth(text)) ? full : `${separator}${elapsed}`;
	return clip(lead + paint.fg("text", clip(text, room(suffix))) + paint.fg("dim", suffix), width);
}

function hitCount(step: SearchProgressStep): number | undefined {
	const count = /^(\d+) hits?\b/u.exec(step.detail ?? "")?.[1];
	return count === undefined ? undefined : Number(count);
}

function trailEntries(steps: readonly SearchProgressStep[], paint: Paint): string[] {
	const groups = new Map<string, SearchProgressStep[]>();
	for (const step of steps) {
		const label = stepLabel(step.id, step.label);
		if (label !== undefined) groups.set(label, [...(groups.get(label) ?? []), step]);
	}
	return [...groups].flatMap(([label, group]) => {
		if (group.some((step) => step.status === "running")) return [];
		const name = oneLine(label);
		if (group.every((step) => step.status === "failed"))
			return [`${paint.fg("error", GLYPH.failed)} ${paint.fg("muted", name)}`];
		const counts = group.flatMap((step) => hitCount(step) ?? []);
		const text = counts.length === 0 ? name : `${name} ${Math.max(...counts)}`;
		return [`${paint.fg("success", GLYPH.done)} ${paint.fg("muted", text)}`];
	});
}

function trailRow(steps: readonly SearchProgressStep[], width: number, paint: Paint): string[] {
	const indent = "   ";
	const entries = trailEntries(steps, paint);
	while (entries.length > 1 && visibleWidth(indent + entries.join("  ")) > width) entries.shift();
	return entries.length === 0 ? [] : [clip(indent + entries.join("  "), width)];
}

function thinkingRows(thinking: string | undefined, width: number, paint: Paint): string[] {
	const text = oneLine(plainLines(thinking ?? ""));
	if (text === "") return [];
	const lead = `   ${GLYPH.branch} `;
	const indent = " ".repeat(visibleWidth(lead));
	return wrap(text, width - visibleWidth(lead))
		.slice(-THINKING_ROWS)
		.map((row, index) => paint.fg("dim", clip((index === 0 ? lead : indent) + row, width)));
}

function queueRows(queued: readonly string[], width: number, paint: Paint): string[] {
	const rows = queued.slice(0, SHOWN_QUEUE).map((question) => `${GLYPH.next} next: ${oneLine(question)}`);
	if (queued.length > SHOWN_QUEUE) rows.push(`${GLYPH.next} +${queued.length - SHOWN_QUEUE}`);
	return rows.map((row) => paint.fg("muted", clip(`   ${row}`, width)));
}

export function renderActivity(model: ActivityModel, width: number, paint: Paint): string[] {
	if (!model.snapshot.active) return [];
	const question = model.pendingQuestion?.trim() ?? "";
	return [
		...(question === "" ? [] : [...renderQuestion(question, width, paint), ""]),
		liveRow(model, width, paint),
		...thinkingRows(model.thinking, width, paint),
		...trailRow(model.snapshot.steps, width, paint),
		...queueRows(model.queued, width, paint),
	];
}

export interface ActivityOptions {
	readonly keysActive?: () => boolean;
	readonly sourceTitle?: (source: string) => string;
}

function messageText(content: unknown): string {
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	return content
		.flatMap((block: unknown) => {
			const text = block !== null && typeof block === "object" && "text" in block ? block.text : undefined;
			return typeof text === "string" ? [text] : [];
		})
		.join("\n");
}

function intentOf(args: unknown): string | undefined {
	return args !== null && typeof args === "object" && INTENT_FIELD in args
		? normalizeIntent(args[INTENT_FIELD])
		: undefined;
}

function withTitles(snapshot: SearchProgressSnapshot, title: (id: string) => string): SearchProgressSnapshot {
	return {
		...snapshot,
		steps: snapshot.steps.map((step) =>
			step.id.startsWith(DATASOURCE_PREFIX)
				? { ...step, label: title(step.id.slice(DATASOURCE_PREFIX.length)) }
				: step,
		),
	};
}

export function installActivity(pi: ExtensionAPI, host: TerminalHost, options: ActivityOptions = {}): void {
	let release: (() => void) | undefined;
	let intent: string | undefined;
	let thinking: string | undefined;
	let delivered = false;

	const title = (id: string): string =>
		options.sourceTitle?.(`/${id}`) ?? host.datasources().find((entry) => entry.datasourceId === id)?.name ?? id;

	const model = (): ActivityModel => {
		const snapshot = host.progress.snapshot();
		return {
			snapshot: withTitles(snapshot, title),
			...(intent === undefined ? {} : { intent }),
			...(thinking === undefined ? {} : { thinking }),
			...(delivered ? {} : { pendingQuestion: snapshot.query }),
			queued: host.queuedQuestions(),
			now: Date.now(),
		};
	};

	const bind = (ui: ExtensionContext["ui"]): (() => void) => {
		let shownSince: number | undefined;
		let shownQuery: string | undefined;
		const hide = (): void => {
			if (shownSince === undefined) return;
			shownSince = undefined;
			ui.setWidget(WIDGET_KEY, undefined);
			ui.setWorkingVisible(true);
		};
		const show = (): void => {
			ui.setWorkingVisible(false);
			ui.setWidget(WIDGET_KEY, (tui, theme) => {
				const timer = setInterval(() => tui.requestRender(), FRAME_MS);
				timer.unref();
				return {
					render: (width: number): string[] => {
						const rows = renderActivity(model(), width, theme);
						return rows.length === 0 ? rows : [...rows, ""];
					},
					invalidate: (): void => undefined,
					dispose: (): void => clearInterval(timer),
				};
			});
		};
		const sync = (snapshot: SearchProgressSnapshot): void => {
			if (!snapshot.active) {
				hide();
				return;
			}
			const started = shownSince !== snapshot.startedAt || shownQuery !== snapshot.query;
			if (!started) return;
			const visible = shownSince !== undefined;
			shownSince = snapshot.startedAt;
			shownQuery = snapshot.query;
			intent = undefined;
			thinking = undefined;
			delivered = false;
			if (!visible) show();
		};
		const unsubscribe = host.progress.subscribe(sync);
		const stopKeys = ui.onTerminalInput((data) => {
			if (isKeyRelease(data) || options.keysActive?.() === false) return undefined;
			if (!getKeybindings().matches(data, "app.message.dequeue") || host.queuedQuestions().length === 0)
				return undefined;
			const draft = ui.getEditorText();
			const restored = [...host.takeQueuedQuestions(), ...(draft.trim() === "" ? [] : [draft])];
			ui.setEditorText(restored.join("\n\n"));
			return { consume: true };
		});
		sync(host.progress.snapshot());
		return () => {
			unsubscribe();
			stopKeys();
			hide();
		};
	};

	pi.on("session_start", (_event, ctx) => {
		release?.();
		release = ctx.mode === "tui" ? bind(ctx.ui) : undefined;
	});
	pi.on("session_shutdown", () => {
		release?.();
		release = undefined;
	});
	pi.on("tool_execution_start", (event) => {
		intent = intentOf(event.args) ?? intent;
	});
	pi.on("message_update", ({ assistantMessageEvent: update }) => {
		if (update.type === "thinking_start") thinking = "";
		else if (update.type === "thinking_delta") thinking = ((thinking ?? "") + update.delta).slice(-THINKING_KEPT);
		else if (update.type !== "thinking_end") thinking = undefined;
	});
	pi.on("message_end", () => {
		thinking = undefined;
	});
	pi.on("message_start", (event) => {
		if (event.message.role === "assistant") delivered = true;
		if (event.message.role !== "user") return;
		const text = messageText(event.message.content);
		const query = host.progress.snapshot().query.trim();
		if ((originalUserText(text) ?? text).trim() === query) delivered = true;
	});
}
