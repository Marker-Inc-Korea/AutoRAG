import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { DatasourcePreview } from "../../src/datasource/types.ts";
import { SourcesStore } from "../../src/tui/sources-block.ts";
import { openSource, showSourcesPanel } from "../../src/tui/sources-panel.ts";
import { answer, createPanelContext, KEY, overflowing, refOf, settle } from "./panel-harness.ts";

let root = "";
let file = "";
beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-sources-panel-"));
	file = join(root, "lease 계약.md");
	writeFileSync(file, "x");
});
afterEach(() => rmSync(root, { recursive: true, force: true }));

const fileRef = (source: string) => ({ kind: "file" as const, title: "lease", url: pathToFileURL(source).href });
const item = (source: string, number = 1) => ({ number, source, locations: [] });

function fakeHost(preview: DatasourcePreview | null | Error = null) {
	return {
		openTarget: vi.fn(),
		previewSource: vi.fn(async () => {
			if (preview instanceof Error) throw preview;
			return preview;
		}),
	};
}

const chat: DatasourcePreview = {
	kind: "chat",
	platform: "kakao",
	platformLabel: "KakaoTalk",
	title: "계약 방",
	messages: [
		{ id: "1", sender: "김", role: "other", text: "BEFORE" },
		{ id: "2", sender: "나", role: "self", text: "HIGHLIGHT 가나다", highlighted: true },
	],
};

describe("openSource", () => {
	it("opens an existing file once with its URL", async () => {
		const host = fakeHost();
		const { ctx } = createPanelContext();
		await openSource(item(file), fileRef(file), host, ctx);
		expect(host.openTarget.mock.calls).toEqual([[pathToFileURL(file).href]]);
		expect(host.previewSource).not.toHaveBeenCalled();
	});

	it("warns instead of opening a file that is gone", async () => {
		const host = fakeHost();
		const { ctx, notices } = createPanelContext();
		const gone = join(root, "gone.md");
		await openSource(item(gone), fileRef(gone), host, ctx);
		expect(host.openTarget).not.toHaveBeenCalled();
		expect(notices.map((notice) => notice.type)).toEqual(["warning"]);
	});

	it("opens a web source once", async () => {
		const host = fakeHost();
		const { ctx } = createPanelContext();
		await openSource(
			item("https://example.com/"),
			{ kind: "web", title: "example.com", url: "https://example.com/" },
			host,
			ctx,
		);
		expect(host.openTarget.mock.calls).toEqual([["https://example.com/"]]);
	});

	it("shows a datasource source as text", async () => {
		const host = fakeHost(chat);
		const { ctx, panels } = createPanelContext();
		const source = "/kakao/default/chunks/482";
		const opened = openSource(item(source), refOf(source), host, ctx);
		await settle();
		expect(host.previewSource).toHaveBeenCalledWith(source);
		expect(host.openTarget).not.toHaveBeenCalled();
		const rows = panels[0]!.render(60);
		expect(rows.join("\n")).toContain("HIGHLIGHT");
		expect(overflowing(rows, 60)).toEqual([]);
		panels[0]!.press(KEY.escape);
		await opened;
	});

	it("shows mail text and strips markup when only HTML is stored", async () => {
		const mail: DatasourcePreview = {
			kind: "mail",
			subject: "SUBJECT",
			from: ["a@example.com"],
			to: [],
			cc: [],
			date: null,
			text: null,
			html: "<style>.x{}</style><p>BODY&amp;MORE</p><SCRIPT>HIDDEN</SCRIPT >AFTER<script>UNCLOSED",
			attachments: [],
		};
		const { ctx, panels } = createPanelContext();
		void openSource(item("/mailcrawl/a/chunks/1"), { kind: "datasource", title: "Mail" }, fakeHost(mail), ctx);
		await settle();
		const text = panels[0]!.render(60).join("\n");
		expect(text).toContain("BODY&MORE");
		expect(text).toContain("AFTER");
		expect(text).not.toMatch(/[<>]|\.x\{|HIDDEN|UNCLOSED/u);
	});

	it("warns when there is no preview or reading it fails", async () => {
		for (const result of [null, new Error("E_BROKEN_ARCHIVE")]) {
			const { ctx, panels, notices } = createPanelContext();
			await openSource(item("/kakao/a/chunks/1"), refOf("/kakao/a/chunks/1"), fakeHost(result), ctx);
			expect(panels).toHaveLength(0);
			expect(notices.map((notice) => notice.type)).toEqual(["warning"]);
			if (result instanceof Error) expect(notices[0]?.message).toContain("E_BROKEN_ARCHIVE");
		}
	});
});

describe("showSourcesPanel", () => {
	function storeWith(...answers: ReturnType<typeof answer>[]) {
		const store = new SourcesStore();
		for (const item of answers) store.add(item);
		return store;
	}

	it("opens a numbered source directly, also from an earlier answer", async () => {
		const store = storeWith(answer({ cited: [item(file, 2)] }), answer({ cited: [item(join(root, "x.md"), 5)] }));
		const host = fakeHost();
		const { ctx, panels } = createPanelContext();
		await showSourcesPanel(ctx, store, fileRef, host, 2);
		expect(host.openTarget.mock.calls).toEqual([[pathToFileURL(file).href]]);
		expect(panels).toHaveLength(0);
	});

	it("warns for a number no answer has", async () => {
		for (const number of [9, 0, Number.NaN]) {
			const host = fakeHost();
			const { ctx, panels, notices } = createPanelContext();
			await showSourcesPanel(ctx, storeWith(answer()), refOf, host, number);
			expect(notices.map((notice) => notice.type)).toEqual(["warning"]);
			expect(host.openTarget).not.toHaveBeenCalled();
			expect(panels).toHaveLength(0);
		}
	});

	it("opens nothing when there are no answers", async () => {
		const { ctx, panels, notices } = createPanelContext();
		await showSourcesPanel(ctx, new SourcesStore(), refOf, fakeHost());
		expect(panels).toHaveLength(0);
		expect(notices).toHaveLength(1);
	});

	it("moves between sources and opens the selected one", async () => {
		const second = join(root, "second.md");
		writeFileSync(second, "x");
		const store = storeWith(answer({ cited: [item(file, 1), item(second, 2)] }));
		const host = fakeHost();
		const { ctx, panels } = createPanelContext();
		void showSourcesPanel(ctx, store, fileRef, host);
		panels[0]!.press(KEY.down, KEY.down, KEY.enter);
		await settle();
		expect(host.openTarget.mock.calls).toEqual([[pathToFileURL(second).href]]);
		expect(
			panels[0]!
				.render(60)
				.filter((row) => row.includes("❯"))
				.join(""),
		).toContain("[2]");
	});

	it("changes the answer with left and right and stops at the ends", () => {
		const store = storeWith(
			answer({ cited: [item("/a", 1)] }),
			answer({ cited: [item("/b", 2)] }),
			answer({ cited: [item("/c", 3)] }),
		);
		const { ctx, panels } = createPanelContext();
		void showSourcesPanel(ctx, store, refOf, fakeHost());
		const panel = panels[0]!;
		const shown = () =>
			panel
				.render(80)
				.join("\n")
				.match(/\[\d\]/u)?.[0];
		expect(shown()).toBe("[3]");
		panel.press(KEY.left);
		expect(shown()).toBe("[2]");
		panel.press(KEY.left, KEY.left, KEY.left);
		expect(shown()).toBe("[1]");
		panel.press(KEY.right, KEY.right, KEY.right, KEY.right);
		expect(shown()).toBe("[3]");
	});

	it("shows the excerpt of the selected source", () => {
		const { ctx, panels } = createPanelContext();
		void showSourcesPanel(ctx, storeWith(answer()), refOf, fakeHost());
		const panel = panels[0]!;
		expect(panel.render(60).join("\n")).not.toContain("ANSWER-TWO");
		panel.press(KEY.down);
		expect(panel.render(60).join("\n")).toContain("ANSWER-TWO");
		for (const width of [20, 60, 110]) expect(overflowing(panel.render(width), width)).toEqual([]);
	});

	it("keeps the lines of an excerpt apart", () => {
		const excerpt = "# HEAD\nfirst: 1\nsecond: 2";
		const { ctx, panels } = createPanelContext();
		const store = storeWith(answer({ cited: [{ number: 1, source: "/a.md", locations: [{ excerpt }] }] }));
		void showSourcesPanel(ctx, store, refOf, fakeHost());
		const rows = panels[0]!.render(60).map((row) => row.replaceAll("│", "").trim());
		expect(rows).toEqual(expect.arrayContaining(["HEAD", "first: 1", "second: 2"]));
	});

	it("lets checked sources be opened when nothing was cited", async () => {
		const host = fakeHost();
		const { ctx, panels } = createPanelContext();
		void showSourcesPanel(ctx, storeWith(answer({ cited: [], checked: [file] })), fileRef, host);
		panels[0]!.press(KEY.enter);
		await settle();
		expect(host.openTarget).toHaveBeenCalledTimes(1);
	});
});
