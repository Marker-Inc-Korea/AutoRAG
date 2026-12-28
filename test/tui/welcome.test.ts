import { visibleWidth } from "@earendil-works/pi-tui";
import { describe, expect, it } from "vitest";
import type { FolderState, IndexState } from "../../src/tui/contract.ts";
import { describeIndex } from "../../src/tui/index-state.ts";
import type { Paint } from "../../src/tui/style.ts";
import { createWelcome, renderLogo, renderWelcome, type WelcomeModel } from "../../src/tui/welcome.ts";

const paint = {
	fg: (_token: string, text: string) => text,
	bg: (_token: string, text: string) => text,
	bold: (text: string) => text,
} as Paint;

const ink = (text: string) => text;

const folder = (path: string, available = true): FolderState => ({ path, available });

const ready: WelcomeModel = {
	version: "2.20.0",
	cwdName: "contracts",
	configured: true,
	model: "qwen/qwen3.7-flash",
	provider: "openrouter",
	folders: [folder("/home/me/docs"), folder("/home/me/계약서")],
	datasources: ["KakaoTalk", "Mail"],
	index: describeIndex({ kind: "ready", files: 4 }, 0),
	locale: "ko",
};

const text = (model: Partial<WelcomeModel>, width = 110, rows = 40): string =>
	renderWelcome({ ...ready, ...model }, width, rows, paint).join("\n");

describe("renderWelcome", () => {
	it("keeps the box aligned and inside the terminal", () => {
		const crowded = Array.from({ length: 30 }, (_, index) => folder(`/home/me/폴더-${index}`, index % 2 === 0));
		for (const model of [ready, { ...ready, folders: crowded, locale: "en" as const, model: undefined }]) {
			for (const width of [23, 60, 84, 110]) {
				const widths = renderWelcome(model, width, 40, paint).map((row) => visibleWidth(row));
				for (const value of widths) expect(value).toBeLessThanOrEqual(width);
				if (width >= 24) expect(new Set(widths.slice(0, -1))).toEqual(new Set([Math.min(width, 100)]));
			}
		}
	});

	it("uses two columns from 84 up", () => {
		const height = (width: number) => renderWelcome(ready, width, 40, paint).length;
		expect(height(84)).toBe(height(110));
		expect(height(83)).toBeGreaterThan(height(84));
	});

	it("offers /login only without a model", () => {
		expect(text({})).not.toContain("/login");
		expect(text({ model: undefined, provider: undefined })).toContain("/login");
	});

	it("offers /refresh only when the index needs it", () => {
		const states: readonly [IndexState, boolean][] = [
			[{ kind: "never" }, true],
			[{ kind: "interrupted" }, true],
			[{ kind: "failed" }, true],
			[{ kind: "engine-missing" }, false],
			[{ kind: "running", done: 1, total: 2 }, false],
			[{ kind: "ready", files: 4 }, false],
		];
		for (const [state, offered] of states)
			expect(text({ index: describeIndex(state, 0) }).includes("/refresh")).toBe(offered);
	});

	it("marks a missing folder and adds the parent only when names collide", () => {
		const folders = [folder("/a/docs"), folder("/b/docs"), folder("/a/archive", false)];
		const shown = text({ folders });
		expect(shown).toMatch(/archive ○/u);
		expect(shown).toContain("a/docs");
		expect(shown).toContain("b/docs");
		expect(shown).not.toContain("a/archive");
		expect(text({})).not.toContain("○");
	});

	it("still marks missing folders when the list does not fit", () => {
		const folders = [
			...Array.from({ length: 20 }, (_, index) => folder(`/x/folder-${index}`)),
			folder("/x/gone", false),
		];
		expect(text({ folders }, 60)).toMatch(/gone ○/u);
	});

	it("points to setup when there is no configuration", () => {
		const shown = text({ configured: false });
		expect(shown).toContain("autorag setup");
		expect(shown).toContain("contracts");
		expect(text({})).not.toContain("autorag setup");
		for (const width of [40, 60, 84])
			expect(text({ configured: false, cwdName: "아주-긴-폴더-이름".repeat(5) }, width)).toContain("autorag setup");
	});

	it("names the first available folder in the examples of both locales", () => {
		const folders = [folder("/x/gone", false), folder("/x/lease")];
		for (const locale of ["ko", "en"] as const) expect(text({ folders, locale })).toMatch(/❯[^\n]*lease/u);
	});

	it("prints three rows on a short terminal and keeps the most urgent state", () => {
		const short = (model: Partial<WelcomeModel>) => renderWelcome({ ...ready, ...model }, 110, 19, paint);
		expect(short({})).toHaveLength(3);
		expect(short({ model: undefined })[1]).toContain("/login");
		expect(short({ index: describeIndex({ kind: "never" }, 0) })[1]).toContain("/refresh");
		expect(renderWelcome(ready, 110, 20, paint).length).toBeGreaterThan(3);
	});

	it("lets no line break or escape code from names through", () => {
		const shown = text({ folders: [folder("/x/a\nb\x1b[31mc")], datasources: ["K\x1b[2Jakao"] });
		expect(shown).not.toContain("\x1b");
		expect(shown.split("\n")).toHaveLength(renderWelcome(ready, 110, 40, paint).length);
	});

	it("adds the gap below it only when the next row has none", () => {
		const last = (below: string | undefined) =>
			createWelcome(
				() => ready,
				() => 40,
				() => paint,
				() => ink,
				() => below,
			)
				.render(110)
				.at(-1)
				?.trim();
		expect(last("QUESTION")).toBe("");
		expect(last("\u001b]133;A\u0007 QUESTION")).toBe("");
		for (const below of [undefined, "", "  ", "\u001b[0m "]) expect(last(below)).not.toBe("");
	});

	it("puts the logo first and fits its size to the terminal", () => {
		const logo = (width: number, rows: number) => renderLogo(width, rows, ink);
		expect(logo(110, 40)).toHaveLength(6);
		expect(logo(80, 24)).toHaveLength(6);
		expect(logo(80, 23)).toHaveLength(4);
		expect(logo(50, 40)).toHaveLength(4);
		expect(logo(30, 40)).toEqual([]);
		expect(logo(110, 19)).toEqual([]);
		for (const width of [37, 60, 61, 110, 200])
			for (const row of logo(width, 40)) expect(visibleWidth(row)).toBeLessThanOrEqual(Math.min(width, 100));
		const shown = createWelcome(
			() => ready,
			() => 40,
			() => paint,
			() => ink,
		).render(110);
		expect(shown.slice(1, 7)).toEqual(logo(110, 40));
		expect(shown[7]).toBe("");
	});

	it("rereads the model and the terminal height on render", () => {
		let rows = 40;
		const welcome = createWelcome(
			() => ready,
			() => rows,
			() => paint,
			() => ink,
		);
		const tall = welcome.render(110).length;
		rows = 10;
		expect(welcome.render(110).length).toBeLessThan(tall);
	});
});
