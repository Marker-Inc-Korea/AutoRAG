import { type ExtensionAPI, type ExtensionContext, initTheme } from "@earendil-works/pi-coding-agent";
import {
	type Component,
	KeybindingsManager,
	setKeybindings,
	stripTerminalSequences,
	TUI_KEYBINDINGS,
	visibleWidth,
} from "@earendil-works/pi-tui";
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { type SearchProgressSnapshot, SearchProgressTracker } from "../../src/agent/search-progress.ts";
import { type ActivityModel, installActivity, renderActivity, stepLabel } from "../../src/tui/activity.ts";
import type { TerminalHost } from "../../src/tui/contract.ts";

const paint = {
	fg: (_t: string, text: string) => text,
	bg: (_t: string, text: string) => text,
	bold: (t: string) => t,
};

beforeAll(() => {
	initTheme("dark");
	setKeybindings(
		new KeybindingsManager({ ...TUI_KEYBINDINGS, "app.message.dequeue": { defaultKeys: "alt+up" } } as never),
	);
});

async function snapshot(): Promise<SearchProgressSnapshot> {
	const tracker = new SearchProgressTracker(() => 1_000);
	tracker.begin("질문");
	await tracker.step(
		"decision-model",
		"Checking the decision model",
		async () => 1,
		() => "secret-model-id",
	);
	await tracker.step("route", "Routing the question", async () => 1);
	const hits = (count: number) => Promise.resolve(Array.from({ length: count }));
	const count = (found: unknown[]) => found.length;
	await tracker.track("minsync", "MinSync semantic search", hits(4), { count, model: "secret-model-id" });
	await tracker.track("minsync-sparse", "MinSync SPLADE search", hits(9), { count });
	await tracker.track("minsync-bm25", "MinSync BM25 search", hits(2), { count });
	await tracker.track("datasource:kakao", "KakaoTalk", hits(2), { count });
	await tracker.track("lightfind", "LightFind file-name search", Promise.reject(new Error("no"))).catch(() => 0);
	await tracker.step("rerank", "Ranking the candidates", async () => 1);
	tracker.beginStep("answer", "Searching and verifying sources", "secret-model-id");
	return tracker.snapshot();
}

const model = async (extra: Partial<ActivityModel> = {}): Promise<ActivityModel> => ({
	snapshot: await snapshot(),
	queued: [],
	now: 10_000,
	...extra,
});

describe("stepLabel", () => {
	it("joins planning and document channels and leaves model turns to the live row", () => {
		const labels = (ids: string[]) => new Set(ids.map((id) => stepLabel(id, "fallback")));
		expect(labels(["decision-model", "route", "datasource-select"]).size).toBe(1);
		expect(labels(["minsync", "minsync-sparse", "minsync-bm25"]).size).toBe(1);
		expect(labels(["answer", "late-evidence", "organize", "extra", "recover"])).toEqual(new Set([undefined]));
		expect(stepLabel("datasource:kakao", "KakaoTalk")).toBe("KakaoTalk");
	});
});

describe("renderActivity", () => {
	it.each([40, 60, 110])("uses one live row and one trail row at %i columns", async (width) => {
		const rows = renderActivity(
			await model({ intent: "계약서에서 해지 조항을 확인하는 중입니다 그리고 더 긴 설명이 이어집니다" }),
			width,
			paint,
		);
		expect(rows).toHaveLength(2);
		for (const row of rows) expect(visibleWidth(row)).toBeLessThanOrEqual(width);
		expect(rows[0]).toContain("계약서");
		expect(rows[0]).toContain("9s");
	});

	it("adds one row per queued question", async () => {
		const rows = renderActivity(await model({ queued: ["첫 질문\n둘째 줄", "두 번째 질문"] }), 40, paint);
		expect(rows).toHaveLength(4);
		expect(rows.filter((row) => row.includes("↳"))).toEqual([
			expect.stringContaining("첫 질문"),
			expect.stringContaining("두 번째 질문"),
		]);
	});

	it("shows the highest channel count, failures, and no raw ids", async () => {
		const text = renderActivity(await model(), 200, paint).join("\n");
		expect(text).toMatch(/✓ \S+ 9 /u);
		expect(text).toContain("✓ KakaoTalk 2");
		expect(text.match(/✗/gu)).toHaveLength(1);
		for (const raw of ["minsync", "lightfind", "datasource:", "secret-model-id", "decision-model", "MinSync"]) {
			expect(text).not.toContain(raw);
		}
	});

	it("drops the oldest entries first", async () => {
		const full = renderActivity(await model(), 200, paint)[1] as string;
		const narrow = renderActivity(await model(), 40, paint)[1] as string;
		expect(narrow.length).toBeLessThan(full.length);
		expect(full.trimEnd().endsWith(narrow.trim())).toBe(true);
	});

	it("leaves one blank row between the pending question and the live row", async () => {
		const rows = renderActivity(await model({ pendingQuestion: "질문" }), 60, paint).map(stripTerminalSequences);
		expect(rows.map((row) => row.trim() === "").slice(0, 3)).toEqual([false, true, false]);
	});

	it("draws no bidi control from an intent or a queued question", async () => {
		const rows = renderActivity(await model({ intent: "a\u202eb", queued: ["c\u2066d"] }), 60, paint).join("");
		expect(rows).not.toMatch(/[\u202e\u2066]/u);
	});

	it("renders nothing when idle", async () => {
		const current = await snapshot();
		expect(
			renderActivity(
				{ snapshot: { ...current, active: false }, queued: ["x"], now: 1, pendingQuestion: "y" },
				60,
				paint,
			),
		).toEqual([]);
	});
});

type Handler = (event: Record<string, unknown>, ctx: ExtensionContext) => unknown;

function install(queued: string[] = [], keysActive?: () => boolean) {
	const handlers = new Map<string, Handler[]>();
	const progress = new SearchProgressTracker();
	const widgets = new Map<string, Component & { dispose?(): void }>();
	const working: boolean[] = [];
	const inputs = new Set<(data: string) => { consume?: boolean } | undefined>();
	const requestRender = vi.fn();
	let editor = "";
	const ctx = {
		mode: "tui",
		hasUI: true,
		ui: {
			theme: paint,
			setWidget: (key: string, factory?: (tui: unknown, theme: unknown) => Component & { dispose?(): void }) => {
				widgets.get(key)?.dispose?.();
				widgets.delete(key);
				if (factory !== undefined) widgets.set(key, factory({ requestRender }, paint));
			},
			setWorkingVisible: (visible: boolean) => working.push(visible),
			onTerminalInput: (listener: (data: string) => { consume?: boolean } | undefined) => {
				inputs.add(listener);
				return () => inputs.delete(listener);
			},
			getEditorText: () => editor,
			setEditorText: (text: string) => {
				editor = text;
			},
		},
	} as unknown as ExtensionContext;
	const host = {
		progress,
		datasources: () => [{ datasourceId: "kakao", name: "KakaoTalk" }],
		queuedQuestions: () => queued,
		takeQueuedQuestions: () => queued.splice(0),
	} as unknown as TerminalHost;
	installActivity(
		{
			on: (event: string, handler: Handler) => handlers.set(event, [...(handlers.get(event) ?? []), handler]),
		} as unknown as ExtensionAPI,
		host,
		keysActive === undefined ? {} : { keysActive },
	);
	return {
		progress,
		working,
		widgets,
		inputs,
		emit: (type: string, payload: object = {}, context = ctx) => {
			for (const handler of handlers.get(type) ?? []) handler({ type, ...payload }, context);
		},
		ctx,
		text: () =>
			[...widgets.values()]
				.flatMap((widget) => [...widget.render(60)])
				.map((row) => stripTerminalSequences(row))
				.join("\n"),
		press: (data: string) => [...inputs].some((listener) => listener(data)?.consume === true),
		editor: () => editor,
		type: (text: string) => {
			editor = text;
		},
	};
}

describe("installActivity", () => {
	beforeEach(() => {
		vi.useFakeTimers();
	});
	afterEach(() => {
		vi.useRealTimers();
	});

	it("shows the pending question until a user message with the same text starts", () => {
		const ui = install();
		ui.emit("session_start");
		ui.progress.begin("해지 통보 기간은?");
		expect(ui.text().match(/해지 통보 기간은/gu)).toHaveLength(1);
		ui.emit("message_start", { message: { role: "user", content: "다른 문장" } });
		expect(ui.text()).toContain("해지 통보 기간은?");
		ui.emit("message_start", { message: { role: "user", content: [{ type: "text", text: "해지 통보 기간은?" }] } });
		expect(ui.text()).not.toContain("해지 통보 기간은?");
		ui.progress.end();
		ui.progress.begin("둘째 질문");
		expect(ui.text()).toContain("둘째 질문");
	});

	it("shows what the model is thinking until it writes or calls a tool", () => {
		const ui = install();
		const update = (assistantMessageEvent: object) => ui.emit("message_update", { assistantMessageEvent });
		ui.emit("session_start");
		ui.progress.begin("q");
		ui.emit("tool_execution_start", { toolName: "read", args: { i: "계약서 확인" } });
		update({ type: "thinking_start" });
		expect(ui.text()).toContain("Thinking");
		update({ type: "thinking_delta", delta: "OLD ".repeat(200) });
		update({ type: "thinking_delta", delta: "두 계약서의\n\u001b[31m납기일이 다르다" });
		expect(ui.text()).toContain("납기일이 다르다");
		expect(ui.text()).not.toContain("계약서 확인");
		const rows = ui.text().split("\n");
		expect(rows.length).toBeLessThanOrEqual(8);
		for (const row of rows) expect(visibleWidth(row)).toBeLessThanOrEqual(60);
		for (const type of ["text_delta", "toolcall_start"]) {
			update({ type: "thinking_delta", delta: "새 생각" });
			expect(ui.text()).toContain("새 생각");
			update({ type, delta: "답" });
			expect(ui.text()).not.toContain("새 생각");
			expect(ui.text()).not.toContain("Thinking");
		}
	});

	it("shows the newest intent and the datasource title", () => {
		const ui = install();
		ui.emit("session_start");
		ui.progress.begin("q");
		void ui.progress.track("datasource:kakao", "Datasource kakao", new Promise(() => undefined));
		expect(ui.text()).toContain("KakaoTalk");
		ui.emit("tool_execution_start", { toolName: "read", args: { i: "첫 확인" } });
		ui.emit("tool_execution_start", { toolName: "read", args: { i: "둘째 확인" } });
		ui.emit("tool_execution_start", { toolName: "read", args: null });
		expect(ui.text()).toContain("둘째 확인");
		expect(ui.text()).not.toContain("첫 확인");
		ui.progress.end();
		ui.progress.begin("next");
		expect(ui.text()).not.toContain("둘째 확인");
	});

	it("replaces the working row only while a search runs and clears its timer", () => {
		const ui = install();
		ui.emit("session_start");
		expect(ui.widgets.size).toBe(0);
		ui.progress.begin("q");
		expect(ui.working.at(-1)).toBe(false);
		expect(vi.getTimerCount()).toBe(1);
		ui.progress.end();
		expect(ui.working.at(-1)).toBe(true);
		expect(ui.widgets.size).toBe(0);
		expect(vi.getTimerCount()).toBe(0);
		ui.progress.begin("q");
		ui.emit("session_shutdown");
		expect(vi.getTimerCount()).toBe(0);
		expect(ui.inputs.size).toBe(0);
		expect(ui.widgets.size).toBe(0);
	});

	it("keeps one set of listeners after a second session start", () => {
		const ui = install();
		ui.emit("session_start");
		ui.progress.begin("q");
		ui.emit("session_start");
		expect(vi.getTimerCount()).toBe(1);
		expect(ui.inputs.size).toBe(1);
		expect(ui.widgets.size).toBe(1);
	});

	it("does nothing outside the terminal", () => {
		const ui = install();
		ui.emit("session_start", {}, { ...ui.ctx, mode: "rpc" } as ExtensionContext);
		ui.progress.begin("q");
		expect(ui.widgets.size).toBe(0);
		expect(ui.inputs.size).toBe(0);
	});

	it("moves queued questions back into the editor in order", () => {
		const ui = install(["하나", "둘"]);
		ui.emit("session_start");
		ui.type("쓰던 글");
		expect(ui.press("x")).toBe(false);
		expect(ui.press("\x1b[1;3A")).toBe(true);
		expect(ui.editor()).toBe("하나\n\n둘\n\n쓰던 글");
		expect(ui.press("\x1b[1;3A")).toBe(false);
	});

	it("leaves the key alone while a dialog owns the keys", () => {
		const ui = install(["하나"], () => false);
		ui.emit("session_start");
		expect(ui.press("\x1b[1;3A")).toBe(false);
		expect(ui.editor()).toBe("");
	});
});
