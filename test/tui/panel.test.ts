import { visibleWidth } from "@earendil-works/pi-tui";
import { describe, expect, it } from "vitest";
import { showPanel } from "../../src/tui/panel.ts";
import { createPanelContext, KEY, overflowing, settle } from "./panel-harness.ts";

const lines = (count: number) => Array.from({ length: count }, (_, index) => `row-${index}`);
const visible = (rows: readonly string[]) => rows.flatMap((row) => row.match(/row-\d+/gu) ?? []);

describe("showPanel", () => {
	it("resolves on escape", async () => {
		const { ctx, panels } = createPanelContext();
		let done = false;
		const shown = showPanel(ctx, () => ({ title: "t", body: ["a"] })).then(() => {
			done = true;
		});
		await settle();
		expect(done).toBe(false);
		panels[0]?.press(KEY.escape);
		await shown;
		expect(panels[0]?.closed).toBe(true);
	});

	it("closes on typed text and hands it to the prompt", async () => {
		for (const [data, text] of [
			["납", "납"],
			["a", "a"],
			["\u001b[200~해지 통보\u001b[201~", "해지 통보"],
		] as const) {
			const { ctx, panels, typed } = createPanelContext();
			const shown = showPanel(ctx, () => ({ title: "t", body: ["a"] }));
			panels[0]?.press(KEY.down, " ");
			expect(panels[0]?.closed).toBe(false);
			panels[0]?.press(data);
			await shown;
			expect(typed).toEqual([text]);
		}
	});

	it("leaves six terminal rows free and scrolls to both ends", () => {
		const { ctx, panels } = createPanelContext({ rows: 20 });
		void showPanel(ctx, () => ({ title: "t", body: lines(30), hint: "h" }));
		const panel = panels[0]!;
		expect(panel.render()).toHaveLength(14);
		expect(visible(panel.render())[0]).toBe("row-0");
		panel.press(KEY.down);
		expect(visible(panel.render())[0]).toBe("row-1");
		for (let turn = 0; turn < 60; turn++) panel.press(KEY.down);
		expect(visible(panel.render()).at(-1)).toBe("row-29");
		panel.press(KEY.up);
		expect(visible(panel.render()).at(-1)).toBe("row-28");
		for (let turn = 0; turn < 10; turn++) panel.press(KEY.pageUp);
		expect(visible(panel.render())[0]).toBe("row-0");
	});

	it("reaches every row with page keys", () => {
		const { ctx, panels } = createPanelContext({ rows: 16 });
		void showPanel(ctx, () => ({ title: "t", body: lines(40), hint: "h" }));
		const seen = new Set<string>();
		for (let turn = 0; turn < 20; turn++) {
			for (const row of visible(panels[0]!.render())) seen.add(row);
			panels[0]!.press(KEY.pageDown);
		}
		expect(seen.size).toBe(40);
	});

	it("keeps the focused row visible", () => {
		const { ctx, panels } = createPanelContext({ rows: 16 });
		let focusRow = 0;
		void showPanel(ctx, () => ({ title: "t", body: lines(30), focusRow }), {
			down: () => {
				focusRow++;
			},
			up: () => {
				focusRow--;
			},
		});
		for (const key of [...Array(29).fill(KEY.down), ...Array(29).fill(KEY.up)]) {
			panels[0]!.press(key);
			expect(visible(panels[0]!.render())).toContain(`row-${focusRow}`);
		}
	});

	it("routes left, right and enter to the caller", () => {
		const { ctx, panels } = createPanelContext();
		const pressed: string[] = [];
		void showPanel(ctx, () => ({ title: "t", body: ["a"] }), {
			left: () => pressed.push("left"),
			right: () => pressed.push("right"),
			enter: () => pressed.push("enter"),
		});
		panels[0]!.press(KEY.left, KEY.right, KEY.enter);
		expect(pressed).toEqual(["left", "right", "enter"]);
	});

	it("reflows when the terminal is resized", () => {
		const { ctx, panels, size } = createPanelContext({ rows: 40 });
		const widths: number[] = [];
		void showPanel(ctx, (bodyWidth) => {
			widths.push(bodyWidth);
			return { title: "제목 ".repeat(40), body: ["한글".repeat(100), ...lines(30)], hint: "힌트".repeat(60) };
		});
		for (const width of [10, 23, 24, 60, 110]) {
			const rows = panels[0]!.render(width);
			expect(overflowing(rows, width)).toEqual([]);
			if (width >= 24) expect(new Set(rows.map(visibleWidth)).size).toBe(1);
		}
		expect(widths).toEqual([10, 23, 20, 56, 96]);
		size.rows = 12;
		expect(panels[0]!.render(60).length).toBeLessThanOrEqual(6);
	});

	it("lets the caller ask for a redraw while open", () => {
		const { ctx, counts } = createPanelContext();
		let redraw: (() => void) | undefined;
		void showPanel(
			ctx,
			() => ({ title: "t", body: [] }),
			{},
			(request) => {
				redraw = request;
			},
		);
		const before = counts.renders;
		redraw?.();
		expect(counts.renders).toBe(before + 1);
	});
});
