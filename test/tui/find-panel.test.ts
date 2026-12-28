import { describe, expect, it, vi } from "vitest";
import type { RetrievalResult } from "../../src/retrieval/types.ts";
import type { FindResult, TerminalHost } from "../../src/tui/contract.ts";
import { showFindPanel } from "../../src/tui/find-panel.ts";
import { createPanelContext, KEY, overflowing, refOf, settle } from "./panel-harness.ts";

const passage = (source: string, content: string, lineNumber = 1): RetrievalResult => ({
	id: `${source}:${lineNumber}`,
	content,
	source,
	score: 1,
	metadata: { lineNumber, lineEnd: lineNumber + 2, section: "SECTION" },
});

const missing = `${import.meta.dirname}/no-such-file.md`;

function open(find: TerminalHost["find"]) {
	const host = { find: vi.fn(find), openTarget: vi.fn(), previewSource: vi.fn(async () => null) };
	const context = createPanelContext();
	const closed = showFindPanel(context.ctx, host, refOf, "QUERY");
	return { ...context, host, closed };
}

const found = (results: RetrievalResult[], problems: string[] = []): FindResult => ({ results, problems });

describe("showFindPanel", () => {
	it("groups passages by file and shows the text of the selected one", async () => {
		const { panels, host } = open(async () =>
			found([
				passage("/work/a.md", "ALPHA-ONE"),
				passage("/work/b.md", "BETA"),
				passage("/work/a.md", "ALPHA-TWO", 9),
			]),
		);
		await settle();
		expect(host.find).toHaveBeenCalledWith("QUERY", expect.any(AbortSignal));
		const first = panels[0]!.render(80);
		expect(first.filter((row) => row.includes("a.md"))).toHaveLength(1);
		expect(first.join("\n")).toMatch(/ALPHA-ONE[\s\S]*ALPHA-TWO/u);
		expect(first.join("\n")).not.toContain("BETA");
		panels[0]!.press(KEY.down);
		expect(panels[0]!.render(80).join("\n")).toContain("BETA");
		for (const width of [30, 60, 110]) expect(overflowing(panels[0]!.render(width), width)).toEqual([]);
	});

	it("opens the selected file", async () => {
		const { panels, host, notices } = open(async () =>
			found([passage(missing, "GONE"), passage(import.meta.filename, "HERE")]),
		);
		await settle();
		panels[0]!.press(KEY.enter);
		await settle();
		expect(notices.map((notice) => notice.type)).toEqual(["warning"]);
		panels[0]!.press(KEY.down, KEY.enter);
		await settle();
		expect(host.openTarget).toHaveBeenCalledTimes(1);
	});

	it("shows problems next to results, and the reason when nothing or an error came back", async () => {
		const partial = open(async () => found([passage("/work/a.md", "ALPHA")], ["E_ONE_METHOD"]));
		const failed = open(async () => {
			throw new Error("E_ENGINE\u001b[2J");
		});
		await settle();
		expect(partial.panels[0]!.render(80).join("\n")).toMatch(/ALPHA[\s\S]*E_ONE_METHOD/u);
		const text = failed.panels[0]!.render(80).join("\n");
		expect(text).toContain("E_ENGINE");
		expect(text).not.toContain("\u001b");
		failed.panels[0]!.press(KEY.enter, KEY.down);
		expect(failed.host.openTarget).not.toHaveBeenCalled();
	});

	it("stops the search when it is closed", async () => {
		let signal: AbortSignal | undefined;
		const { panels, closed } = open((_query, given) => {
			signal = given;
			return new Promise(() => undefined);
		});
		await settle();
		expect(signal?.aborted).toBe(false);
		panels[0]!.press(KEY.escape);
		await closed;
		expect(signal?.aborted).toBe(true);
	});
});
