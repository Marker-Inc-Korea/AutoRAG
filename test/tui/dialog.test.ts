import type { ExtensionContext } from "@earendil-works/pi-coding-agent";
import { type Component, KeybindingsManager, TUI_KEYBINDINGS, visibleWidth } from "@earendil-works/pi-tui";
import { describe, expect, it } from "vitest";
import { PermissionController } from "../../src/agent/permission-gate.ts";
import { createSelectDialog, type DialogOptions, requestWriteAccess, showDialog } from "../../src/tui/dialog.ts";

const UP = "\x1b[A";
const DOWN = "\x1b[B";
const PAGE_DOWN = "\x1b[6~";
const PAGE_UP = "\x1b[5~";
const ENTER = "\r";
const ESC = "\x1b";

const plain = {
	fg: (_token: string, text: string) => text,
	bg: (_t: string, text: string) => text,
	bold: (t: string) => t,
};

function screen(rows = 30, signal?: AbortSignal) {
	let component: Component | undefined;
	const tokens: string[] = [];
	const typed: string[] = [];
	const ctx = {
		mode: "tui",
		hasUI: true,
		signal,
		ui: {
			pasteToEditor: (text: string) => void typed.push(text),
			custom: (factory: (...args: unknown[]) => Component) =>
				new Promise((resolve) => {
					component = factory(
						{ requestRender: () => undefined, terminal: { rows, columns: 110 } },
						{
							...plain,
							fg: (token: string, text: string) => {
								tokens.push(token);
								return text;
							},
						},
						new KeybindingsManager(TUI_KEYBINDINGS),
						resolve,
					);
				}),
		},
	} as unknown as ExtensionContext;
	return {
		ctx,
		typed,
		tokens,
		draw: (width = 60) => [...(component as Component).render(width)],
		press: (...keys: string[]) => {
			for (const key of keys) component?.handleInput?.(key);
		},
	};
}

const options: DialogOptions = { title: "Title", body: ["본문입니다"], choices: ["하나", "Two", "세 번째"] };

describe("showDialog", () => {
	it("returns exactly the chosen label by arrow, number and initial choice", async () => {
		const cases: [Partial<DialogOptions>, string[], string][] = [
			[{}, [ENTER], "하나"],
			[{}, [DOWN, ENTER], "Two"],
			[{}, [UP, ENTER], "하나"],
			[{}, [DOWN, DOWN, DOWN, ENTER], "세 번째"],
			[{}, ["2", ENTER], "Two"],
			[{}, ["9", ENTER], "하나"],
			[{ initial: 2 }, [ENTER], "세 번째"],
		];
		for (const [extra, keys, expected] of cases) {
			const view = screen();
			const answer = showDialog(view.ctx, { ...options, ...extra });
			view.press(...keys);
			await expect(answer).resolves.toBe(expected);
		}
	});

	it("confirms nothing after typed text until a choice is picked, and says so", async () => {
		const view = screen();
		const answer = showDialog(view.ctx, options);
		const before = view.draw().join("\n");
		view.press("납", "기", ENTER, ENTER);
		expect(view.draw().join("\n")).not.toBe(before);
		expect(view.draw().join("\n")).toContain("esc");
		expect(view.typed).toEqual([]);
		view.press(DOWN, ENTER);
		await expect(answer).resolves.toBe("Two");
	});

	it("closes a menu the user opened and hands typed text to the prompt", async () => {
		const view = screen();
		const answer = createSelectDialog(() => view.ctx)("Title", options.choices, { leaveOnTyping: true });
		view.press("납");
		await expect(answer).resolves.toBeUndefined();
		expect(view.typed).toEqual(["납"]);
	});

	it("does not decide on a number alone", async () => {
		const view = screen();
		let settled = false;
		void showDialog(view.ctx, options).then(() => {
			settled = true;
		});
		view.press("2");
		await Promise.resolve();
		expect(settled).toBe(false);
		expect(view.draw().filter((row) => row.includes("❯"))).toEqual([expect.stringContaining("❯ 2. Two")]);
	});

	it("returns undefined on escape and when the run is aborted", async () => {
		const escaped = screen();
		const first = showDialog(escaped.ctx, options);
		escaped.press(ESC);
		await expect(first).resolves.toBeUndefined();

		const controller = new AbortController();
		const second = showDialog(screen(30, controller.signal).ctx, options);
		controller.abort();
		await expect(second).resolves.toBeUndefined();
	});

	it("keeps every row inside the terminal", () => {
		const view = screen();
		void showDialog(view.ctx, { ...options, body: ["긴 한국어 문장과 English words ".repeat(12)] });
		for (const width of [20, 24, 60, 110]) {
			const rows = view.draw(width);
			for (const row of rows) expect(visibleWidth(row)).toBeLessThanOrEqual(width);
			if (width >= 24) expect(new Set(rows.map(visibleWidth)).size).toBe(1);
		}
	});

	it.each([12, 16, 30])("lets every character of a long body be read on %i rows", (rows) => {
		const text = Array.from({ length: 700 }, (_, index) => String.fromCodePoint(0xac00 + index)).join("");
		const view = screen(rows);
		void showDialog(view.ctx, { ...options, body: ["받는 사람", text] });
		const seen = new Set<string>();
		const collect = () => {
			const drawn = view.draw();
			expect(drawn.length).toBeLessThanOrEqual(Math.max(10, rows - 4));
			for (const char of drawn.join("")) seen.add(char);
		};
		collect();
		for (let page = 0; page < 200; page++) {
			view.press(PAGE_DOWN);
			collect();
		}
		expect([...text].filter((char) => !seen.has(char))).toEqual([]);
		view.press(...Array.from({ length: 200 }, () => PAGE_UP));
		expect(view.draw().join("")).toContain("받는 사람");
	});

	it("does not let control characters in the body hide text", () => {
		const view = screen();
		void showDialog(view.ctx, { ...options, body: ["before\x1b[8mhidden\x1b[2Kafter\rover\x9b1m"] });
		const drawn = view.draw().join("\n");
		expect(drawn).not.toMatch(/[\x1b\r\x9b]/u);
		for (const part of ["before", "hidden", "after", "over"]) expect(drawn).toContain(part);
	});

	it("keeps the selected choice visible in a long list", () => {
		const view = screen(16);
		const choices = Array.from({ length: 40 }, (_, index) => `choice-${index}`);
		void showDialog(view.ctx, { ...options, choices });
		for (let index = 0; index < 40; index++) {
			expect(view.draw().join("\n")).toContain(`❯ ${index + 1}. choice-${index} `);
			view.press(DOWN);
		}
	});
});

describe("createSelectDialog", () => {
	it("returns the option string and resolves undefined without a screen", async () => {
		const view = screen();
		const answer = createSelectDialog(() => view.ctx)("Heading?\nchannel: slack\n본문", ["Allow once", "Deny"]);
		const drawn = view.draw().join("\n");
		expect(drawn).toContain("channel: slack");
		expect(drawn).toContain("본문");
		view.press(DOWN, ENTER);
		await expect(answer).resolves.toBe("Deny");
		await expect(createSelectDialog(() => undefined)("x", ["a"])).resolves.toBeUndefined();
	});
});

describe("requestWriteAccess", () => {
	it("switches the mode only when accepted, and defaults to declining", async () => {
		const declined = new PermissionController("readonly");
		for (const key of [ENTER, ESC]) {
			const view = screen();
			const answer = requestWriteAccess(view.ctx, declined, "회의록 이름을 바꿔줘");
			expect(view.draw().join("\n")).toContain("회의록 이름을 바꿔줘");
			expect(view.tokens).toContain("warning");
			view.press(key);
			await expect(answer).resolves.toBe(false);
			expect(declined.mode).toBe("readonly");
		}
		const accepted = new PermissionController("readonly");
		const view = screen();
		const answer = requestWriteAccess(view.ctx, accepted, "바꿔줘");
		view.press(DOWN, ENTER);
		await expect(answer).resolves.toBe(true);
		expect(accepted.mode).toBe("full");
	});

	it("keeps a tool-supplied reason on one clipped row without control or bidi characters", () => {
		const rowsWith = (reason: string) => {
			const view = screen();
			void requestWriteAccess(view.ctx, new PermissionController("readonly"), reason);
			return view.draw();
		};
		const plainRows = rowsWith("write (summary.md)");
		const crafted = rowsWith(
			`write (summary.md)\n\nOnly\u2028this\u2800\u3164file\u202e\u2066\u200b\x1b[2J\x9b${"x".repeat(400)}/real.txt)`,
		);
		expect(crafted).toHaveLength(plainRows.length);
		expect(crafted.join("")).not.toMatch(/[\p{Cc}\p{Cf}\u2028\u2800\u3164]/u);
		const row = crafted.findIndex((line) => line.includes("write (summary.md)"));
		expect(crafted[row]).toContain("/real.txt)");
		expect(crafted.filter((_, index) => index !== row)).toEqual(plainRows.filter((_, index) => index !== row));
	});

	it("does not ask when the session already has full access", async () => {
		await expect(requestWriteAccess(screen().ctx, new PermissionController("full"), "x")).resolves.toBe(true);
	});
});
