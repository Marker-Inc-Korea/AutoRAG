import type { ExtensionContext } from "@earendil-works/pi-coding-agent";
import {
	type Component,
	type KeybindingsManager,
	replaceControlCharacters,
	sliceByColumn,
	type TUI,
	visibleWidth,
} from "@earendil-works/pi-tui";
import type { PermissionController } from "../agent/permission-gate.ts";
import { SEND_APPROVAL_HEADING } from "../messaging/approvers.ts";
import type { SelectDialog } from "./contract.ts";
import { FRAME_MAX_WIDTH, FRAME_MIN_WIDTH, frame, GLYPH, oneLine, type Paint, wrap } from "./style.ts";
import { typedText } from "./typing.ts";

export interface SingleRow {
	readonly row: string;
}

export interface DialogOptions {
	readonly title: string;
	readonly body: readonly (string | SingleRow)[];
	readonly choices: readonly string[];
	readonly tone?: "accent" | "warning";
	readonly initial?: number;
	readonly cancelHint?: string;
	readonly leaveOnTyping?: boolean;
}

const ROWS_OUTSIDE = 6;
const FRAME_ROWS = 5;
const MIN_ROWS = 10;
const HEADING_WIDTH = 60;

function wrapIndented(text: string, width: number): string[] {
	const indent = /^ */u.exec(text)?.[0] ?? "";
	return wrap(text.slice(indent.length), width - indent.length).map((row) => indent + row);
}

function inert(text: string): string {
	return oneLine(text.replace(/[\u115f\u1160\u2800\u3164\uffa0]/gu, " ")).replace(/\p{Cf}/gu, "\ufffd");
}

function clipMiddle(text: string, width: number): string {
	const total = visibleWidth(text);
	if (total <= width) return text;
	const tail = Math.floor((width - 1) / 2);
	const head = Math.max(0, width - tail - 1);
	return sliceByColumn(text, 0, head, true) + GLYPH.ellipsis + sliceByColumn(text, total - tail, tail, true);
}

function scrollStart(current: number, first: number, last: number, size: number, total: number): number {
	const shown = Math.max(last - size + 1, Math.min(current, first));
	return Math.max(0, Math.min(shown, total - size));
}

class DialogComponent implements Component {
	readonly capturesViewportInput = true;
	private selected: number;
	private typedOver = false;
	private bodyTop = 0;
	private bodyRows = 1;
	private bodyTotal = 0;
	private choiceTop = 0;
	private readonly tui: TUI;
	private readonly paint: Paint;
	private readonly keys: KeybindingsManager;
	private readonly options: DialogOptions;
	private readonly done: (choice: string | undefined) => void;
	private readonly type: (text: string) => void;

	constructor(
		tui: TUI,
		paint: Paint,
		keys: KeybindingsManager,
		options: DialogOptions,
		done: (choice: string | undefined) => void,
		type: (text: string) => void,
	) {
		this.tui = tui;
		this.paint = paint;
		this.keys = keys;
		this.options = options;
		this.done = done;
		this.type = type;
		this.selected = Math.max(0, Math.min(options.initial ?? 0, options.choices.length - 1));
	}

	invalidate(): void {}

	handleInput(data: string): void {
		const { choices } = this.options;
		if (this.keys.matches(data, "tui.select.cancel")) {
			this.done(undefined);
			return;
		}
		if (this.keys.matches(data, "tui.select.confirm")) {
			const choice = this.typedOver ? undefined : choices[this.selected];
			if (choice !== undefined) this.done(choice);
			return;
		}
		const typing = typedText(data);
		if (this.keys.matches(data, "tui.select.up")) this.selected = Math.max(0, this.selected - 1);
		else if (this.keys.matches(data, "tui.select.down"))
			this.selected = Math.min(choices.length - 1, this.selected + 1);
		else if (this.keys.matches(data, "tui.select.pageUp")) this.scroll(-1);
		else if (this.keys.matches(data, "tui.select.pageDown") || data === " ") this.scroll(1);
		else if (/^[1-9]$/u.test(data) && Number(data) <= choices.length) this.selected = Number(data) - 1;
		else if (typing !== undefined && this.options.leaveOnTyping === true) {
			this.done(undefined);
			this.type(typing);
			return;
		} else if (typing === undefined) return;
		this.typedOver = typing !== undefined && !/^[1-9]$/u.test(data);
		this.tui.requestRender();
	}

	render(width: number): string[] {
		const { title, body, tone = "accent", cancelHint = "cancel" } = this.options;
		const outer = Math.min(width, FRAME_MAX_WIDTH);
		const inner = Math.max(1, outer < FRAME_MIN_WIDTH ? width : outer - 4);
		const text = body.flatMap((line) =>
			typeof line === "string"
				? line.split("\n").flatMap((part) => wrapIndented(replaceControlCharacters(part), inner))
				: [`  ${clipMiddle(inert(line.row), Math.max(1, inner - 2))}`],
		);
		const choices = this.choiceRows(inner);
		const space = Math.max(MIN_ROWS, this.tui.terminal.rows - ROWS_OUTSIDE) - FRAME_ROWS;
		const forChoices = Math.min(choices.rows.length, Math.max(space - text.length, Math.ceil(space / 2)));
		this.bodyRows = Math.max(1, space - forChoices);
		this.bodyTotal = text.length;
		this.bodyTop = scrollStart(this.bodyTop, this.bodyTop, this.bodyTop, this.bodyRows, text.length);
		this.choiceTop = scrollStart(this.choiceTop, choices.first, choices.last, forChoices, choices.rows.length);
		const visible = text.slice(this.bodyTop, this.bodyTop + this.bodyRows);
		const scrolls = text.length > this.bodyRows;
		const position = `${this.bodyTop + 1}-${this.bodyTop + visible.length}/${text.length}`;
		const hint = this.typedOver
			? `Pick an answer with ↑↓, or press esc to ${cancelHint}`
			: scrolls
				? `pgup/pgdn ${position} · ↑↓ · enter · esc ${cancelHint}`
				: `↑↓ choose · enter confirm · esc ${cancelHint}`;
		return frame({
			title: this.paint.bold(replaceControlCharacters(title)),
			body: [
				...visible.map((row) => this.paint.fg("text", row)),
				...(text.length === 0 ? [] : [""]),
				...choices.rows.slice(this.choiceTop, this.choiceTop + forChoices),
			],
			width,
			paint: this.paint,
			border: tone,
			hint,
		});
	}

	private scroll(direction: 1 | -1): void {
		const step = Math.max(1, this.bodyRows - 1) * direction;
		this.bodyTop = Math.max(0, Math.min(this.bodyTop + step, this.bodyTotal - this.bodyRows));
	}

	private choiceRows(width: number): { rows: string[]; first: number; last: number } {
		const rows: string[] = [];
		let first = 0;
		let last = 0;
		for (const [index, choice] of this.options.choices.entries()) {
			const active = index === this.selected;
			const number = `${index + 1}. `;
			const lead = 2 + number.length;
			if (active) first = rows.length;
			for (const [line, part] of wrap(replaceControlCharacters(choice), width - lead).entries()) {
				const marker = active && line === 0 ? this.paint.fg("accent", GLYPH.prompt) : " ";
				const label = (line === 0 ? number : " ".repeat(number.length)) + part;
				rows.push(`${marker} ${this.paint.fg(active ? "accent" : "text", label)}`);
			}
			if (active) last = rows.length - 1;
		}
		return { rows, first, last };
	}
}

export function showDialog(ctx: ExtensionContext, options: DialogOptions): Promise<string | undefined> {
	const signal = ctx.signal;
	if (signal?.aborted === true) return Promise.resolve(undefined);
	let abort = (): void => undefined;
	return ctx.ui
		.custom<string | undefined>(
			(tui, theme, keybindings, done) => {
				abort = () => done(undefined);
				signal?.addEventListener("abort", abort, { once: true });
				return new DialogComponent(tui, theme, keybindings, options, done, (text) => ctx.ui.pasteToEditor(text));
			},
			{ blocked: { kind: options.tone === "warning" ? "permission" : "question", message: options.title } },
		)
		.finally(() => signal?.removeEventListener("abort", abort));
}

function splitHeading(title: string): { title: string; body: string[] } {
	const [first = "", ...rest] = title.split("\n");
	const sentence = /^(.{1,59}?[?.!])\s+(.+)$/u.exec(first);
	if (sentence !== null) return { title: sentence[1] ?? first, body: [sentence[2] ?? "", ...rest] };
	return first.length > HEADING_WIDTH ? { title: "Choose", body: [first, ...rest] } : { title: first, body: rest };
}

export function createSelectDialog(ctx: () => ExtensionContext | undefined): SelectDialog {
	return async (title, options, { leaveOnTyping = false } = {}) => {
		const current = ctx();
		if (current === undefined) return undefined;
		const sending = title.startsWith(SEND_APPROVAL_HEADING);
		return showDialog(current, {
			...splitHeading(title),
			choices: options,
			leaveOnTyping,
			...(sending ? { tone: "warning", cancelHint: "deny" } : {}),
		});
	};
}

export async function requestWriteAccess(
	ctx: ExtensionContext,
	permissions: PermissionController,
	reason: string,
): Promise<boolean> {
	if (!permissions.isReadOnly) return true;
	const accept = "Switch to full access and continue";
	const answer = await showDialog(ctx, {
		title: "Allow file changes?",
		body: [
			"This request changes files, and the session is read-only.",
			{ row: reason },
			"Full access lasts until you switch back. It includes shell commands.",
		],
		choices: ["Stay read-only", accept],
		tone: "warning",
		initial: 0,
		cancelHint: "stay read-only",
	});
	if (answer !== accept) return false;
	permissions.set("full");
	return true;
}
