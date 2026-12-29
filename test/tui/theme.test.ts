import { Theme } from "@earendil-works/pi-coding-agent";
import { type Color, colorToOkhsl, colorToRgb } from "@earendil-works/pi-tui";
import { describe, expect, it } from "vitest";
import { logoInk, terminalThemes, withTerminalThemes } from "../../src/tui/theme.ts";

const PAPER = { dark: [24, 24, 28], light: [250, 250, 250] } as const;

function luminance(channels: readonly number[]): number {
	const [r = 0, g = 0, b = 0] = channels.map((channel) => {
		const value = channel / 255;
		return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
	});
	return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrast(color: Color, paper: readonly number[]): number {
	const { r, g, b } = colorToRgb(color);
	const [high = 0, low = 0] = [luminance([r, g, b]), luminance(paper)].sort((left, right) => right - left);
	return (high + 0.05) / (low + 0.05);
}

const hue = (color: Color): number => colorToOkhsl(color).h;
const inks = (text: string): string[] => text.match(/38;2;\d+;\d+;\d+/gu) ?? [];

describe("terminal themes", () => {
	const themes = terminalThemes("truecolor");

	it("replaces pi's dark and light themes", () => {
		expect(themes.map(({ name, appearance }) => [name, appearance])).toEqual([
			["dark", "dark"],
			["light", "light"],
		]);
	});

	it("uses a readable yellow that differs from warnings and errors", () => {
		for (const { colors, appearance } of themes) {
			expect(hue(colors.accent)).toBeGreaterThan(75);
			expect(hue(colors.accent)).toBeLessThan(100);
			expect(hue(colors.accent) - hue(colors.warning)).toBeGreaterThan(25);
			expect(hue(colors.warning) - hue(colors.error)).toBeGreaterThan(20);
			for (const token of ["accent", "warning", "error", "success", "muted"] as const)
				expect(contrast(colors[token], PAPER[appearance]), `${appearance} ${token}`).toBeGreaterThan(4);
			const { r, g, b } = colorToRgb(colors.userMessageBg);
			expect(contrast(colors.userMessageText, [r, g, b])).toBeGreaterThan(7);
			expect(contrast(colors.accent, [r, g, b])).toBeGreaterThan(4);
		}
	});

	it("keeps the user's own themes, also one named like a built-in", () => {
		const own = (name: string) => Object.assign(Object.create(Theme.prototype) as Theme, { name });
		const [dark, forest] = [own("dark"), own("forest")];
		const { themes: all } = withTerminalThemes({ themes: [dark, forest], diagnostics: [] }, "truecolor");
		expect(all.map(({ name }) => name)).toEqual(["dark", "forest", "light"]);
		expect(all[0]).toBe(dark);
	});

	it("shades the logo from bright to deep yellow", () => {
		for (const theme of themes) {
			const ink = logoInk(theme);
			const rows = Array.from({ length: 6 }, (_, row) => ink("█", row, 6));
			expect(new Set(rows.flatMap(inks)).size).toBe(6);
		}
		const [dark] = themes;
		if (dark === undefined) throw new Error("no dark theme");
		expect(inks(logoInk(dark)("█", 0, 6))).toEqual(["38;2;254;229;34"]);
	});
});
