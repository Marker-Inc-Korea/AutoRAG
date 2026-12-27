import { CustomEditor, type KeybindingsManager } from "@earendil-works/pi-coding-agent";
import {
	CURSOR_MARKER,
	type EditorTheme,
	renderFakeCursor,
	type TUI,
	type TuiMouseEvent,
	type TuiMouseEventResult,
} from "@earendil-works/pi-tui";
import { clip, GLYPH, type Paint, pad } from "./style.ts";

const MIN_BOX_WIDTH = 12;
const LEFT_COLUMNS = 4;
const SIDE_COLUMNS = LEFT_COLUMNS + 1;
const HISTORY_LIMIT = 100;

export interface PromptEditorOptions {
	readonly placeholder: string;
	readonly history: string[];
	readonly historyText: (text: string) => string;
	readonly paint: () => Paint;
	readonly onEmptyInterrupt: () => boolean;
}

export class PromptEditor extends CustomEditor {
	private readonly appKeys: KeybindingsManager;
	private readonly prompt: PromptEditorOptions;
	private outerWidth = 0;
	private bottomRow = "";

	constructor(tui: TUI, theme: EditorTheme, keybindings: KeybindingsManager, options: PromptEditorOptions) {
		super(tui, theme, keybindings, { paddingX: 0, embedWorkingStatus: true });
		this.appKeys = keybindings;
		this.prompt = options;
		for (const entry of options.history) super.addToHistory(entry);
	}

	override addToHistory(text: string): void {
		const entry = this.prompt.historyText(text).trim();
		if (entry === "") return;
		const { history } = this.prompt;
		const existing = history.indexOf(entry);
		if (existing !== -1) history.splice(existing, 1);
		history.push(entry);
		if (history.length > HISTORY_LIMIT) history.shift();
		super.addToHistory(entry);
	}

	override setPaddingX(_padding: number): void {
		super.setPaddingX(0);
	}

	override handleInput(data: string): void {
		if (this.appKeys.matches(data, "app.clear") && this.getText() === "" && this.prompt.onEmptyInterrupt()) return;
		super.handleInput(data);
	}

	override handleMouse(event: TuiMouseEvent): TuiMouseEventResult | undefined {
		if (event.width < MIN_BOX_WIDTH) return super.handleMouse(event);
		return super.handleMouse({
			...event,
			x: Math.max(0, event.x - LEFT_COLUMNS),
			width: event.width - SIDE_COLUMNS,
		});
	}

	override render(width: number): string[] {
		this.outerWidth = width;
		if (width < MIN_BOX_WIDTH) return super.render(width);
		const inner = width - SIDE_COLUMNS;
		const rows = super.render(inner);
		const bottom = rows.indexOf(this.bottomRow, 1);
		const side = this.borderColor("│");
		const glyph = this.prompt.paint().fg("accent", GLYPH.prompt);
		return rows.map((row, index) => {
			if (index === 0 || index === bottom) return row;
			if (index > bottom) return pad(" ".repeat(LEFT_COLUMNS) + row, width);
			const body = this.getText() === "" ? this.placeholderRow(inner) : row;
			return `${side} ${index === 1 ? glyph : " "} ${body}${side}`;
		});
	}

	protected override renderTopBorder(width: number, hiddenLineCount: number): string {
		if (this.outerWidth < MIN_BOX_WIDTH) return super.renderTopBorder(width, hiddenLineCount);
		const line = super.renderTopBorder(this.outerWidth - 2, hiddenLineCount);
		return this.borderColor("╭") + line + this.borderColor("╮");
	}

	protected override renderBottomBorder(width: number, hiddenLineCount: number): string {
		if (this.outerWidth < MIN_BOX_WIDTH) return super.renderBottomBorder(width, hiddenLineCount);
		const line = super.renderBottomBorder(this.outerWidth - 2, hiddenLineCount);
		this.bottomRow = this.borderColor("╰") + line + this.borderColor("╯");
		return this.bottomRow;
	}

	private placeholderRow(width: number): string {
		const marker = this.focused ? CURSOR_MARKER : "";
		const text = this.prompt.paint().fg("dim", clip(this.prompt.placeholder, width - 1));
		return pad(marker + renderFakeCursor(" ") + text, width);
	}
}
