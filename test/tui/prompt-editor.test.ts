import type { KeybindingsManager } from "@earendil-works/pi-coding-agent";
import {
	type AutocompleteProvider,
	CURSOR_MARKER,
	renderFakeCursor,
	type TUI,
	TUI_KEYBINDINGS,
	KeybindingsManager as TuiKeybindingsManager,
	type TuiMouseEvent,
	visibleWidth,
} from "@earendil-works/pi-tui";
import { describe, expect, it, vi } from "vitest";
import { PromptEditor, type PromptEditorOptions } from "../../src/tui/prompt-editor.ts";
import type { Paint } from "../../src/tui/style.ts";

const paint = {
	fg: (_token: string, text: string) => `\x1b[35m${text}\x1b[39m`,
	bg: (_token: string, text: string) => text,
	bold: (text: string) => text,
} as Paint;

const theme = {
	borderColor: (text: string) => `\x1b[90m${text}\x1b[39m`,
	selectList: {
		selectedPrefix: (text: string) => text,
		selectedText: (text: string) => text,
		description: (text: string) => text,
		scrollInfo: (text: string) => text,
		noMatch: (text: string) => text,
	},
};

const UP = "\x1b[A";
const CTRL_C = "\x03";
const PLACEHOLDER = "문서에 대해 ask";

function createEditor(overrides: Partial<PromptEditorOptions> = {}): PromptEditor {
	const tui = { requestRender: () => undefined, terminal: { rows: 40, columns: 110 } } as unknown as TUI;
	const keybindings = new TuiKeybindingsManager({
		...TUI_KEYBINDINGS,
		"app.clear": { defaultKeys: "ctrl+c", description: "clear" },
	}) as unknown as KeybindingsManager;
	const editor = new PromptEditor(tui, theme, keybindings, {
		placeholder: PLACEHOLDER,
		history: [],
		historyText: (text) => text,
		paint: () => paint,
		onEmptyInterrupt: () => false,
		...overrides,
	});
	editor.focused = true;
	return editor;
}

function click(x: number, y: number, width = 60): TuiMouseEvent {
	return {
		type: "click",
		button: "left",
		x,
		y,
		screenX: x,
		screenY: y,
		width,
		height: 3,
		shift: false,
		alt: false,
		ctrl: false,
		clickCount: 1,
	};
}

const markers = (rows: readonly string[]): number => rows.join("\n").split(CURSOR_MARKER).length - 1;

const provider: AutocompleteProvider = {
	getSuggestions: async () => ({
		items: [
			{ value: "sources", label: "sources", description: "출처 열기" },
			{ value: "status", label: "status" },
		],
		prefix: "/",
	}),
	applyCompletion: (_lines, cursorLine, _cursorCol, item) => ({
		lines: [`/${item.value} `],
		cursorLine,
		cursorCol: item.value.length + 2,
	}),
};

describe("PromptEditor", () => {
	const texts = {
		empty: "",
		korean: "임대차 계약의 해지 통보 기간은 언제까지인가요? ".repeat(6),
		english: "When does the lease notice period end? ".repeat(6),
		mixed: "계약 lease\n해지 notice 기간\n끝",
	};
	for (const width of [12, 60, 110]) {
		for (const [name, text] of Object.entries(texts)) {
			it(`fills ${width} columns on every row with one cursor for ${name} text`, () => {
				const editor = createEditor();
				editor.setText(text);
				const rows = editor.render(width);
				expect(rows.map((row) => visibleWidth(row))).toEqual(rows.map(() => width));
				expect(markers(rows)).toBe(1);
			});
		}
	}

	it("keeps completion rows at the full width and maps a click on them", async () => {
		const editor = createEditor();
		editor.setAutocompleteProvider(provider);
		editor.handleInput("/");
		await vi.waitFor(() => expect(editor.isShowingAutocomplete()).toBe(true));
		const rows = editor.render(60);
		expect(rows).toHaveLength(5);
		expect(rows.map((row) => visibleWidth(row))).toEqual(rows.map(() => 60));
		editor.handleMouse(click(8, 4));
		expect(editor.getText().trim()).toBe("/status");
	});

	it("stays within the terminal below twelve columns", () => {
		const editor = createEditor();
		editor.setText("계약 lease");
		for (const row of editor.render(9)) expect(visibleWidth(row)).toBeLessThanOrEqual(9);
	});

	it("shows the placeholder only while the text is empty", () => {
		const editor = createEditor();
		const hasPlaceholder = () => editor.render(60).join("").includes(PLACEHOLDER);
		expect(hasPlaceholder()).toBe(true);
		editor.handleInput("a");
		expect(hasPlaceholder()).toBe(false);
	});

	it("keeps the whole placeholder when the cursor cell is blanked on exit", () => {
		const row = createEditor().render(60)[1] ?? "";
		const [cursorStart = "", cursorEnd = ""] = renderFakeCursor("|").split("|");
		expect(row).toContain(cursorStart);
		expect(row.slice(row.indexOf(cursorEnd))).toContain(PLACEHOLDER);
	});

	it("clips a placeholder wider than the box", () => {
		const editor = createEditor({ placeholder: "문서에 대해 물어보세요 ".repeat(8) });
		expect(editor.render(24).map((row) => visibleWidth(row))).toEqual([24, 24, 24]);
	});

	it("puts the cursor marker at the first text column of an empty box", () => {
		const row = createEditor().render(60)[1] ?? "";
		expect(visibleWidth(row.slice(0, row.indexOf(CURSOR_MARKER)))).toBe(4);
	});

	it("ignores a padding setting that would shift the text", () => {
		const editor = createEditor();
		editor.setPaddingX(3);
		expect(editor.getPaddingX()).toBe(0);
	});

	it("maps history through historyText, drops empty results and shares it with a second editor", () => {
		const history: string[] = [];
		const historyText = (text: string) => (text === "generated" ? "" : text.replace(/^Query: /u, ""));
		const first = createEditor({ history, historyText });
		first.addToHistory("older");
		first.addToHistory("Query: 해지 기간은?");
		first.addToHistory("generated");
		first.addToHistory("older");
		expect(history).toEqual(["해지 기간은?", "older"]);
		const second = createEditor({ history, historyText });
		second.handleInput(UP);
		expect(second.getText()).toBe("older");
		second.handleInput(UP);
		expect(second.getText()).toBe("해지 기간은?");
	});

	it("bounds the shared history", () => {
		const history: string[] = [];
		const editor = createEditor({ history });
		for (let index = 0; index < 130; index += 1) editor.addToHistory(`q${index}`);
		expect(history).toHaveLength(100);
		expect(history.at(-1)).toBe("q129");
	});

	it("consumes ctrl+c only when the box is empty and a search was stopped", () => {
		for (const [text, stopped, cleared, asked] of [
			["", true, 0, 1],
			["", false, 1, 1],
			["draft", true, 1, 0],
		] as const) {
			const onEmptyInterrupt = vi.fn(() => stopped);
			const clear = vi.fn();
			const editor = createEditor({ onEmptyInterrupt });
			editor.onAction("app.clear", clear);
			editor.setText(text);
			editor.handleInput(CTRL_C);
			expect(clear).toHaveBeenCalledTimes(cleared);
			expect(onEmptyInterrupt).toHaveBeenCalledTimes(asked);
		}
	});

	it("maps a click to the character under it", () => {
		const editor = createEditor();
		editor.setText("계약 lease");
		editor.render(60);
		editor.handleMouse(click(4, 1));
		expect(editor.getCursor()).toEqual({ line: 0, col: 0 });
		editor.handleMouse(click(6, 1));
		expect(editor.getCursor()).toEqual({ line: 0, col: 1 });
		editor.handleMouse(click(9, 1));
		expect(editor.getCursor()).toEqual({ line: 0, col: 3 });
	});
});
