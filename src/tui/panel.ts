import type { ExtensionContext } from "@earendil-works/pi-coding-agent";
import type { Component, KeybindingsManager, TUI } from "@earendil-works/pi-tui";
import { FRAME_MAX_WIDTH, FRAME_MIN_WIDTH, frame, GLYPH, type Paint } from "./style.ts";
import { typedText } from "./typing.ts";

const RESERVED_ROWS = 6;
const FRAME_ROWS = 4;

export interface PanelView {
	readonly title: string;
	readonly body: readonly string[];
	readonly hint?: string;
	readonly focusRow?: number;
}

export interface PanelKeys {
	readonly up?: () => void;
	readonly down?: () => void;
	readonly left?: () => void;
	readonly right?: () => void;
	readonly enter?: () => void;
}

interface PanelOptions {
	readonly tui: Pick<TUI, "terminal" | "requestRender">;
	readonly paint: Paint;
	readonly keybindings: Pick<KeybindingsManager, "matches">;
	readonly view: (bodyWidth: number) => PanelView;
	readonly keys: PanelKeys;
	readonly close: () => void;
	readonly type: (text: string) => void;
}

class Panel implements Component {
	private scroll = 0;
	private lastScroll = 0;
	private page = 1;
	private followFocus = true;
	private readonly options: PanelOptions;

	constructor(options: PanelOptions) {
		this.options = options;
	}

	render(width: number): string[] {
		const { tui, paint, view } = this.options;
		const outer = Math.min(width, FRAME_MAX_WIDTH);
		const { title, body, hint, focusRow } = view(outer < FRAME_MIN_WIDTH ? width : outer - 4);
		const page = Math.max(1, tui.terminal.rows - RESERVED_ROWS - FRAME_ROWS);
		if (page !== this.page) this.followFocus = true;
		this.page = page;
		this.lastScroll = Math.max(0, body.length - page);
		if (this.followFocus && focusRow !== undefined)
			this.scroll = Math.min(focusRow, Math.max(this.scroll, focusRow - page + 1));
		this.followFocus = false;
		this.scrollTo(this.scroll);
		const end = Math.min(body.length, this.scroll + page);
		const position = this.lastScroll > 0 ? `${end}/${body.length}` : "";
		const footer = [hint ?? "", position].filter((part) => part !== "").join(` ${GLYPH.separator} `);
		return frame({
			title,
			body: body.slice(this.scroll, end),
			width,
			paint,
			...(footer === "" ? {} : { hint: footer }),
		});
	}

	handleInput(data: string): void {
		const { keybindings, keys, close, tui } = this.options;
		if (keybindings.matches(data, "tui.select.cancel")) {
			close();
			return;
		}
		if (keybindings.matches(data, "tui.select.pageUp")) this.scrollTo(this.scroll - this.page);
		else if (keybindings.matches(data, "tui.select.pageDown")) this.scrollTo(this.scroll + this.page);
		else if (keybindings.matches(data, "tui.select.up"))
			this.route(keys.up ?? (() => this.scrollTo(this.scroll - 1)));
		else if (keybindings.matches(data, "tui.select.down"))
			this.route(keys.down ?? (() => this.scrollTo(this.scroll + 1)));
		else if (keybindings.matches(data, "tui.editor.cursorLeft")) this.route(keys.left);
		else if (keybindings.matches(data, "tui.editor.cursorRight")) this.route(keys.right);
		else if (keybindings.matches(data, "tui.select.confirm")) keys.enter?.();
		else {
			const text = typedText(data);
			if (text !== undefined) {
				close();
				this.options.type(text);
			}
			return;
		}
		tui.requestRender();
	}

	invalidate(): void {}

	private route(action: (() => void) | undefined): void {
		if (action === undefined) return;
		this.followFocus = true;
		action();
	}

	private scrollTo(row: number): void {
		this.scroll = Math.max(0, Math.min(row, this.lastScroll));
	}
}

export function showPanel(
	ctx: ExtensionContext,
	view: (bodyWidth: number) => PanelView,
	keys: PanelKeys = {},
	onOpen?: (redraw: () => void) => void,
): Promise<void> {
	return ctx.ui.custom<void>((tui, paint, keybindings, done) => {
		onOpen?.(() => tui.requestRender());
		return new Panel({
			tui,
			paint,
			keybindings,
			view,
			keys,
			close: () => done(),
			type: (text) => ctx.ui.pasteToEditor(text),
		});
	});
}
