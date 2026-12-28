import type { ExtensionAPI, ExtensionContext, MarkdownTransformer } from "@earendil-works/pi-coding-agent";
import {
	type AutocompleteProvider,
	type Component,
	type EditorTheme,
	KeybindingsManager,
	TUI_KEYBINDINGS,
} from "@earendil-works/pi-tui";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SearchProgressTracker } from "../../src/agent/search-progress.ts";
import {
	type FolderState,
	INTERRUPTED_ENTRY,
	SOURCES_ENTRY,
	type TerminalHost,
	type TerminalUi,
} from "../../src/tui/contract.ts";
import { createTerminalUi, exampleLocale } from "../../src/tui/index.ts";
import { answer, KEY, type OpenPanel, plain, settle } from "./panel-harness.ts";

type Handler = (event: unknown, ctx: ExtensionContext) => unknown;
type Factory = (...args: unknown[]) => Component & { focused?: boolean; dispose?(): void };

interface Command {
	handler(args: string, ctx: ExtensionContext): Promise<void>;
}

const editorTheme: EditorTheme = {
	borderColor: (text) => text,
	selectList: {
		selectedPrefix: (text) => text,
		selectedText: (text) => text,
		description: (text) => text,
		scrollInfo: (text) => text,
		noMatch: (text) => text,
	},
};

function fakeHost() {
	const progress = new SearchProgressTracker();
	const state = {
		running: false,
		interrupts: 0,
		refreshes: 0,
		refreshError: undefined as Error | undefined,
		healthChecks: 0,
		files: 4,
		quietStartup: undefined as boolean | undefined,
		folders: [{ path: "/work/docs", available: true }] as FolderState[],
	};
	const host = {
		version: "9.9.9",
		cwd: "/work",
		configured: true,
		settings: {
			getGlobalSettings: () => ({ quietStartup: state.quietStartup }),
			getProjectSettings: () => ({}),
		},
		progress,
		routeModes: { mode: "auto" },
		permissions: { mode: "readonly", isReadOnly: true, set: () => undefined },
		numbers: { peek: () => undefined, nextNumber: 1 },
		folders: () => state.folders,
		datasources: () => [],
		evidenceSource: () => undefined,
		isCitableFile: () => false,
		readIndex: () => ({
			progress: { state: "success", sourceFiles: { total: state.files } },
			ownerAlive: false,
			indexBuilt: true,
			engineMissing: false,
		}),
		embeddingHealth: async () => {
			state.healthChecks++;
			return { backend: "none", alive: false };
		},
		refresh: async () => {
			state.refreshes++;
			if (state.refreshError !== undefined) throw state.refreshError;
			return {};
		},
		searchRunning: () => state.running,
		interrupt: () => {
			state.interrupts++;
		},
		queuedQuestions: () => [],
		takeQueuedQuestions: () => [],
		whenIdle: async () => undefined,
	} as unknown as TerminalHost;
	return { host, state, progress };
}

function load(ui: TerminalUi) {
	const handlers = new Map<string, Handler[]>();
	const commands = new Map<string, Command>();
	const entries: { type: string; customType: string; data: unknown }[] = [];
	let transformers = 0;
	let assistant: MarkdownTransformer | undefined;
	for (const extension of ui.extensions) {
		let registered = 0;
		const pi = {
			on: (name: string, handler: Handler) => void handlers.set(name, [...(handlers.get(name) ?? []), handler]),
			registerCommand: (name: string, command: Command) => void commands.set(name, command),
			registerMarkdownTransformer: (transform: MarkdownTransformer, options?: { messageTypes?: string[] }) => {
				if (options?.messageTypes?.includes("assistant")) assistant = transform;
				registered++;
				transformers++;
			},
			registerToolRenderer: () => undefined,
			registerMessageRenderer: () => undefined,
			registerEntryRenderer: () => undefined,
			getCommands: () => [],
			appendEntry: (customType: string, data: unknown) => void entries.push({ type: "custom", customType, data }),
		};
		void extension(pi as unknown as ExtensionAPI);
		expect(registered).toBeLessThanOrEqual(1);
	}
	return {
		commands,
		entries,
		transformers,
		answer: (text: string) => assistant?.(text, { messageType: "assistant", isStreaming: false, availableWidth: 80 }),
		emit: async (name: string, event: object, ctx: ExtensionContext) => {
			for (const handler of handlers.get(name) ?? []) await handler({ type: name, ...event }, ctx);
		},
	};
}

function fakeContext(mode: "tui" | "rpc" | "print", branch: unknown[] = []) {
	const slots: Partial<Record<"editor" | "footer" | "header", Factory>> = {};
	const installs = { editor: 0, footer: 0, header: 0, completion: 0 };
	const notices: { text: string; type?: string }[] = [];
	const titles: string[] = [];
	const labels: string[] = [];
	const panels: OpenPanel[] = [];
	const statuses = new Map<string, string>();
	const tui = { children: [], terminal: { rows: 40, columns: 110 }, invalidate: vi.fn(), requestRender: vi.fn() };
	const keys = new KeybindingsManager({
		...TUI_KEYBINDINGS,
		"app.clear": { defaultKeys: "ctrl+c", description: "" },
	} as never);
	const slot =
		(name: "editor" | "footer" | "header") =>
		(factory: Factory): void => {
			installs[name]++;
			slots[name] = factory;
		};
	const ctx = {
		mode,
		hasUI: mode !== "print",
		cwd: "/work",
		model: { provider: "openrouter", id: "qwen/tiny" },
		modelRegistry: { hasConfiguredAuth: () => true },
		sessionManager: { getBranch: () => branch, getSessionName: () => "세션", getCwd: () => "/work" },
		getContextUsage: () => ({ percent: 12 }),
		ui: {
			theme: { ...plain, appearance: "dark", style: (text: string) => text },
			setEditorComponent: slot("editor"),
			setFooter: slot("footer"),
			setHeader: slot("header"),
			addAutocompleteProvider: (wrap: (inner: AutocompleteProvider) => AutocompleteProvider) => {
				installs.completion++;
				expect(wrap).toBeTypeOf("function");
			},
			setWidget: () => undefined,
			setHiddenThinkingLabel: (label: string) => void labels.push(label),
			setWorkingVisible: () => undefined,
			setTitle: (title: string) => void titles.push(title),
			onTerminalInput: () => () => undefined,
			notify: (text: string, type?: string) => void notices.push({ text, ...(type === undefined ? {} : { type }) }),
			getEditorText: () => "",
			setEditorText: () => undefined,
			custom: (factory: Factory) =>
				new Promise((resolve) => {
					const component = factory(tui, plain, keys, resolve);
					panels.push({
						render: (width = 80) => [...component.render(width)],
						press: (...pressed) => {
							for (const key of pressed) component.handleInput?.(key);
						},
						closed: false,
					});
				}),
		},
	};
	const make = (name: "editor" | "footer" | "header"): ReturnType<Factory> => {
		const factory = slots[name];
		if (factory === undefined) throw new Error(`${name} was not installed`);
		return name === "editor"
			? factory(tui, editorTheme, keys)
			: factory(tui, plain, { getExtensionStatuses: () => statuses });
	};
	return { ctx: ctx as unknown as ExtensionContext, installs, notices, titles, labels, panels, statuses, tui, make };
}

beforeEach(() => {
	vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval"] });
});

afterEach(() => {
	vi.useRealTimers();
});

describe("createTerminalUi", () => {
	it("installs its parts on every session start and keeps one set of timers", async () => {
		const { host } = fakeHost();
		const ui = createTerminalUi(host);
		const pi = load(ui);
		const { ctx, installs, labels } = fakeContext("tui");
		await pi.emit("session_start", { reason: "startup" }, ctx);
		const timers = vi.getTimerCount();
		expect(timers).toBeGreaterThan(0);
		await pi.emit("session_start", { reason: "reload" }, ctx);
		expect(vi.getTimerCount()).toBe(timers);
		expect(installs).toEqual({ editor: 2, footer: 2, header: 2, completion: 2 });
		expect(labels).toEqual(["", ""]);

		await pi.emit("session_shutdown", { reason: "new" }, ctx);
		expect(vi.getTimerCount()).toBe(0);
		const next = load(ui);
		await next.emit("session_start", { reason: "new" }, ctx);
		expect(installs.editor).toBe(3);
		expect(vi.getTimerCount()).toBe(timers);
	});

	it.each(["rpc", "print"] as const)("installs nothing in %s mode", async (mode) => {
		const { host, state } = fakeHost();
		const ui = createTerminalUi(host);
		const pi = load(ui);
		const { ctx, installs, titles } = fakeContext(mode);
		await pi.emit("session_start", { reason: "startup" }, ctx);
		ui.refreshTitle();
		expect(installs).toEqual({ editor: 0, footer: 0, header: 0, completion: 0 });
		expect(titles).toEqual([]);
		expect(state.healthChecks).toBe(0);
		expect(vi.getTimerCount()).toBe(0);
		expect(await ui.requestWriteAccess("rename")).toBe(false);
		expect(await ui.select("Choose", ["a"])).toBeUndefined();
	});

	it("accepts global keys only while the prompt has the focus", async () => {
		const { host } = fakeHost();
		const ui = createTerminalUi(host);
		const { ctx, make } = fakeContext("tui");
		await load(ui).emit("session_start", { reason: "startup" }, ctx);
		const editor = make("editor");
		editor.focused = true;
		expect(ui.acceptsGlobalKeys()).toBe(true);
		editor.focused = false;
		expect(ui.acceptsGlobalKeys()).toBe(false);
	});

	it("stops a search with ctrl+c only when the prompt is empty and a search runs", async () => {
		const { host, state } = fakeHost();
		const ui = createTerminalUi(host);
		const { ctx, make } = fakeContext("tui");
		await load(ui).emit("session_start", { reason: "startup" }, ctx);
		const editor = make("editor");
		editor.handleInput?.("\u0003");
		expect(state.interrupts).toBe(0);
		state.running = true;
		editor.handleInput?.("\u0003");
		expect(state.interrupts).toBe(1);
	});

	it("shows the state of the session in the footer", async () => {
		const { host } = fakeHost();
		const { ctx, make, statuses } = fakeContext("tui");
		await load(createTerminalUi(host)).emit("session_start", { reason: "startup" }, ctx);
		await settle();
		statuses.set("other", "x");
		const [row = ""] = make("footer").render(110);
		for (const token of ["auto", "● 4", "embeddings off", "+1", "tiny", "12%"]) expect(row).toContain(token);
	});

	it("shows neither model nor context use without a credential", async () => {
		const { host } = fakeHost();
		const { ctx, make } = fakeContext("tui");
		Object.assign(ctx.modelRegistry, { hasConfiguredAuth: () => false });
		await load(createTerminalUi(host)).emit("session_start", { reason: "startup" }, ctx);
		const [row = ""] = make("footer").render(110);
		expect(row).not.toContain("tiny");
		expect(row).not.toContain("%");
		expect(make("header").render(110).join("\n")).toContain("/login");
	});

	it("freezes the welcome once a conversation starts, so later changes do not redraw the top of the screen", async () => {
		const { host, state, progress } = fakeHost();
		const { ctx, make } = fakeContext("tui");
		await load(createTerminalUi(host)).emit("session_start", { reason: "startup" }, ctx);
		const header = make("header");
		expect(header.render(110).join("\n")).toContain("● 4 files");
		state.files = 7;
		await vi.advanceTimersByTimeAsync(60_000);
		expect(header.render(110).join("\n")).toContain("● 7 files");
		progress.begin("질문");
		state.files = 9;
		await vi.advanceTimersByTimeAsync(60_000);
		expect(header.render(110).join("\n")).toContain("● 7 files");
		progress.end();
	});

	it("leaves the welcome out when the user saved a quiet startup", async () => {
		const { host, state } = fakeHost();
		state.quietStartup = true;
		const { ctx, installs } = fakeContext("tui");
		await load(createTerminalUi(host)).emit("session_start", { reason: "startup" }, ctx);
		expect(installs).toMatchObject({ header: 0, footer: 1 });
	});

	it("records sources and stops as session entries and opens restored ones", async () => {
		const { host } = fakeHost();
		const ui = createTerminalUi(host);
		const pi = load(ui);
		const restored = answer({ question: "RESTORED" });
		const branch = [{ type: "custom", customType: SOURCES_ENTRY, data: restored }];
		const { ctx, panels } = fakeContext("tui", branch);
		await pi.emit("session_start", { reason: "resume" }, ctx);
		void pi.commands.get("sources")?.handler("", ctx);
		await settle();
		expect(panels[0]?.render().join("\n")).toContain("RESTORED");
		panels[0]?.press(KEY.escape);

		const shown = answer({ question: "LATEST" });
		ui.showSources(shown);
		ui.showSources(answer({ cited: [], checked: [] }));
		ui.showInterrupted("다시");
		ui.showInterrupted(undefined);
		expect(pi.entries.map(({ customType, data }) => [customType, data])).toEqual([
			[SOURCES_ENTRY, shown],
			[INTERRUPTED_ENTRY, { question: "다시" }],
			[INTERRUPTED_ENTRY, {}],
		]);
		void pi.commands.get("sources")?.handler("", ctx);
		await settle();
		expect(panels[1]?.render().join("\n")).toContain("LATEST");
	});

	it("removes the number of a rejected source from the answer it was rejected in", async () => {
		const { host } = fakeHost();
		const source = "/work/docs/lease.md";
		Object.assign(host, { evidenceSource: () => source, numbers: { peek: () => 1, nextNumber: 2 } });
		const ui = createTerminalUi(host);
		const pi = load(ui);
		const said = (role: string, text: string) => ({
			type: "message",
			message: { role, content: [{ type: "text", text }] },
		});
		const { ctx } = fakeContext("tui", [said("user", "q"), said("assistant", "live [e1]")]);
		await pi.emit("session_start", { reason: "startup" }, ctx);
		expect(pi.answer("live [e1]")).toContain("[1]");
		ui.showSources(answer({ cited: [], removed: 1, rejected: [source] }));
		expect(pi.answer("live [e1]")).toBe("live");
		expect(pi.answer("earlier [e1]")).toContain("[1]");
	});

	it("records an answer whose citations matched nothing", async () => {
		const { host } = fakeHost();
		const ui = createTerminalUi(host);
		const pi = load(ui);
		const { ctx } = fakeContext("tui");
		await pi.emit("session_start", { reason: "startup" }, ctx);
		ui.showSources(answer({ cited: [], checked: [], unresolved: 2 }));
		expect(pi.entries).toHaveLength(1);
	});

	it("names folders without bidi controls", async () => {
		const { host, state } = fakeHost();
		state.folders = [{ path: "/work/a\u202eb", available: false }];
		const pi = load(createTerminalUi(host));
		const { ctx, notices } = fakeContext("tui");
		await pi.emit("session_start", { reason: "startup" }, ctx);
		await pi.commands.get("refresh")?.handler("", ctx);
		expect(notices.at(-1)?.text).toContain("ab");
	});

	it("redraws everything once when a search settles and marks a running search in the title", async () => {
		const { host, state } = fakeHost();
		const ui = createTerminalUi(host);
		const { ctx, tui, titles, make } = fakeContext("tui");
		await load(ui).emit("session_start", { reason: "startup" }, ctx);
		make("editor");
		tui.invalidate.mockClear();
		state.running = true;
		ui.refreshTitle();
		expect(tui.invalidate).not.toHaveBeenCalled();
		state.running = false;
		ui.refreshTitle();
		ui.refreshTitle();
		expect(tui.invalidate).toHaveBeenCalledTimes(1);
		const [idle, running] = [titles.at(-1), titles.at(-3)];
		expect(idle).toContain("세션");
		expect(running).toBe(`◐ ${idle}`);
	});

	it("tolerates a stale context while a session is replaced", async () => {
		const { host } = fakeHost();
		const ui = createTerminalUi(host);
		const { ctx } = fakeContext("tui");
		await load(ui).emit("session_start", { reason: "startup" }, ctx);
		Object.defineProperty(ctx, "sessionManager", {
			get: () => {
				throw new Error("stale");
			},
		});
		expect(() => ui.refreshTitle()).not.toThrow();
	});

	it("starts a refresh once, reports how it ended, and aborts it on quit", async () => {
		const { host, state } = fakeHost();
		const ui = createTerminalUi(host);
		const pi = load(ui);
		const { ctx, notices } = fakeContext("tui");
		await pi.emit("session_start", { reason: "startup" }, ctx);
		const refresh = (args = ""): Promise<void> | undefined => pi.commands.get("refresh")?.handler(args, ctx);
		await refresh();
		await settle();
		expect(state.refreshes).toBe(1);
		expect(notices.map(({ type }) => type)).toEqual(["info", "info"]);
		state.refreshError = new Error("disk full");
		await refresh();
		await settle();
		expect(notices.at(-1)).toMatchObject({ type: "error", text: expect.stringContaining("disk full") });

		let signal: AbortSignal | undefined;
		Object.assign(host, {
			refresh: (options: { signal: AbortSignal }) => {
				signal = options.signal;
				return new Promise((_, reject) =>
					options.signal.addEventListener("abort", () => reject(options.signal.reason)),
				);
			},
		});
		await refresh();
		await pi.emit("session_shutdown", { reason: "new" }, ctx);
		expect(signal?.aborted).toBe(false);
		await pi.emit("session_shutdown", { reason: "quit" }, ctx);
		expect(signal?.aborted).toBe(true);
	});

	it("names a missing folder instead of refreshing", async () => {
		const { host, state } = fakeHost();
		state.folders = [{ path: "/work/archive", available: false }];
		const pi = load(createTerminalUi(host));
		const { ctx, notices } = fakeContext("tui");
		await pi.emit("session_start", { reason: "startup" }, ctx);
		await pi.commands.get("refresh")?.handler("", ctx);
		await settle();
		expect(state.refreshes).toBe(0);
		expect(notices.at(-1)?.text).toContain("archive");
	});
});

describe("exampleLocale", () => {
	it.each([
		[{ LANG: "ko_KR.UTF-8" }, "ko"],
		[{ LANG: "en_US.UTF-8" }, "en"],
		[{ LC_ALL: "en_US.UTF-8", LANG: "ko_KR.UTF-8" }, "en"],
		[{ LANG: "kok_IN.UTF-8" }, "en"],
	] as const)("follows the terminal locale %j", (env, expected) => {
		expect(exampleLocale(env)).toBe(expected);
	});
});
