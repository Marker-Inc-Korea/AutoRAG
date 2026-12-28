import { describe, expect, it, vi } from "vitest";
import type { ScanDuplicateDocumentsDetails } from "../../src/agent/dupey-tool.ts";
import type { DupeyScanFamily } from "../../src/dupey/index.ts";
import type { TerminalHost } from "../../src/tui/contract.ts";
import { showDuplicatesPanel } from "../../src/tui/duplicates-panel.ts";
import { createPanelContext, KEY, overflowing, refOf, settle } from "./panel-harness.ts";

const family = (relation: string, files: string[], latest?: string): DupeyScanFamily => ({
	id: 1,
	relation,
	files,
	members: [],
	edges: [],
	...(latest === undefined ? {} : { pick: { ranked: [{ path: latest }] } }),
});

const scan = (families: DupeyScanFamily[], errors: Record<string, unknown>[] = []): ScanDuplicateDocumentsDetails => ({
	scans: [{ dir: "/work", files: [], families, errors }],
	familyCount: families.length,
	exactDuplicateCount: 0,
});

function open(duplicates: TerminalHost["duplicates"]) {
	const host = { duplicates: vi.fn(duplicates), openTarget: vi.fn(), previewSource: vi.fn(async () => null) };
	const context = createPanelContext();
	void showDuplicatesPanel(context.ctx, host, refOf);
	return { ...context, host };
}

describe("showDuplicatesPanel", () => {
	it("lists each group, marks the latest file and opens the selected one", async () => {
		const { panels, host } = open(async () =>
			scan([
				family("near", ["/work/draft.md", "/work/final.md"], "/work/final.md"),
				family("exact", ["/work/copy.md", import.meta.filename]),
			]),
		);
		await settle();
		const rows = panels[0]!.render(80);
		const at = (name: string) => rows.findIndex((row) => row.includes(name));
		expect(at("copy.md")).toBeGreaterThan(-1);
		expect(at("copy.md")).toBeLessThan(at("draft.md"));
		const plainRow = rows[at("draft.md")]!.replace("draft.md", "").replace(/[\s│❯]/gu, "");
		const latestRow = rows[at("final.md")]!.replace("final.md", "").replace(/[\s│❯]/gu, "");
		expect(plainRow).toBe("");
		expect(latestRow).not.toBe("");
		panels[0]!.press(KEY.down, KEY.enter);
		await settle();
		expect(host.openTarget).toHaveBeenCalledTimes(1);
		for (const width of [30, 60, 110]) expect(overflowing(panels[0]!.render(width), width)).toEqual([]);
	});

	it("tells off, none, unread files and a failure apart", async () => {
		const views = [
			open(async () => undefined),
			open(async () => scan([])),
			open(async () => scan([], [{ path: "x" }])),
			open(async () => {
				throw new Error("E_DUPEY");
			}),
		];
		await settle();
		const texts = views.map(({ panels }) => panels[0]!.render(80).join("\n"));
		expect(new Set(texts).size).toBe(4);
		expect(texts[3]).toContain("E_DUPEY");
		for (const { panels, host } of views) {
			panels[0]!.press(KEY.down, KEY.enter);
			expect(host.openTarget).not.toHaveBeenCalled();
		}
	});
});
