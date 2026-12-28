import { pathToFileURL } from "node:url";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { describe, expect, it, vi } from "vitest";
import { isUnknownCommand, registerCommands } from "../../src/tui/commands.ts";
import type { TerminalHost } from "../../src/tui/contract.ts";
import { helpBody } from "../../src/tui/help-panel.ts";
import { SourcesStore } from "../../src/tui/sources-block.ts";
import { answer, createPanelContext, plain, refOf, settle } from "./panel-harness.ts";

interface Command {
	readonly handler: (args: string, ctx: ExtensionContext) => Promise<void>;
	readonly getArgumentCompletions?: (prefix: string) => { value: string }[] | null;
}

const PI_COMMANDS = ["new", "resume", "model", "login"];

function setup(overrides: Partial<TerminalHost> = {}) {
	const commands = new Map<string, Command>();
	let input:
		| ((event: { text: string; source: string }, ctx: ExtensionContext) => { action: string } | undefined)
		| undefined;
	const pi = {
		registerCommand: (name: string, command: Command) => commands.set(name, command),
		on: (event: string, handler: typeof input) => {
			if (event === "input") input = handler;
		},
		getCommands: () =>
			[...[...commands.keys()], "mode", "permissions", "skill:pdf", "template"].map((name) => ({ name })),
	} as unknown as ExtensionAPI;
	const host = {
		cwd: "/work",
		routeModes: { mode: "auto" },
		permissions: { mode: "readonly" },
		folders: () => [],
		datasources: () => [],
		runtimeState: async () => ({ model: "MODEL-ID", configPath: null, workspacePath: "/work" }),
		refreshStatus: async () => ({
			stale: true,
			diagnostics: [{ code: "stale-index" }, { code: "stale-index" }, { code: "other" }],
		}),
		embeddingHealth: async () => ({ backend: "remote", alive: true }),
		openTarget: vi.fn(),
		previewSource: vi.fn(async () => null),
		find: vi.fn(async () => ({ results: [], problems: [] })),
		duplicates: vi.fn(async () => undefined),
		...overrides,
	} as unknown as TerminalHost;
	const startRefresh = vi.fn(() => "START");
	const stopRefresh = vi.fn(() => "STOP");
	const store = new SourcesStore();
	registerCommands(pi, {
		host,
		store,
		refOf,
		indexLine: () => ({ tone: "success", glyph: "●", text: "ready" }),
		startRefresh,
		stopRefresh,
	});
	return { commands, input: input!, host, store, startRefresh, stopRefresh };
}

describe("registerCommands", () => {
	it("registers the AutoRAG commands", () => {
		expect([...setup().commands.keys()].sort()).toEqual([
			"clear",
			"config",
			"duplicates",
			"exit",
			"find",
			"help",
			"refresh",
			"sources",
			"status",
		]);
	});

	it("registers every command the help panel names", () => {
		const known = [...setup().commands.keys(), "mode", "permissions", "embedding", ...PI_COMMANDS];
		const named = helpBody(96, () => "k", plain).flatMap((row) =>
			[...row.matchAll(/(?:^|\s)\/([a-z]+)/gu)].map((match) => match[1] ?? ""),
		);
		expect(named.length).toBeGreaterThan(5);
		expect(named.filter((name) => !known.includes(name))).toEqual([]);
	});

	it("searches for the typed words and asks for them when there are none", async () => {
		const { commands, host } = setup();
		const { ctx, notices, panels } = createPanelContext();
		await commands.get("find")?.handler("  ", ctx);
		expect(notices.map((notice) => notice.type)).toEqual(["warning"]);
		expect(panels).toHaveLength(0);
		void commands.get("find")?.handler(" lease end ", ctx);
		await settle();
		expect(host.find).toHaveBeenCalledWith("lease end", expect.any(AbortSignal));
	});

	it("opens the config file only when there is one", async () => {
		const { ctx, notices } = createPanelContext();
		const absent = setup({ configPath: "/nonexistent/config.json" });
		await absent.commands.get("config")?.handler("", ctx);
		expect(absent.host.openTarget).not.toHaveBeenCalled();
		const present = setup({ configPath: import.meta.filename });
		await present.commands.get("config")?.handler("", ctx);
		expect(present.host.openTarget).toHaveBeenCalledWith(pathToFileURL(import.meta.filename).href);
		expect(notices.map((notice) => notice.type)).toEqual(["warning", "info"]);
	});

	it("routes refresh and refresh stop", async () => {
		const { commands, startRefresh, stopRefresh } = setup();
		const { ctx, notices } = createPanelContext();
		await commands.get("refresh")?.handler("", ctx);
		expect(startRefresh).toHaveBeenCalledTimes(1);
		await commands.get("refresh")?.handler(" stop ", ctx);
		expect(stopRefresh).toHaveBeenCalledTimes(1);
		expect(startRefresh).toHaveBeenCalledTimes(1);
		expect(notices.map((notice) => notice.message)).toEqual(["START", "STOP"]);
	});

	it("completes stop only once a letter of it was typed", () => {
		const complete = setup().commands.get("refresh")?.getArgumentCompletions;
		expect(["", " ", "x"].map((typed) => complete?.(typed))).toEqual([null, null, null]);
		expect(complete?.("s")?.map((item) => item.value)).toEqual(["stop"]);
	});

	it("rejects an unknown refresh argument", async () => {
		const { commands, startRefresh, stopRefresh } = setup();
		const { ctx, notices } = createPanelContext();
		await commands.get("refresh")?.handler("everything", ctx);
		expect(startRefresh).not.toHaveBeenCalled();
		expect(stopRefresh).not.toHaveBeenCalled();
		expect(notices[0]?.type).toBe("warning");
	});

	it("passes the source number on", async () => {
		const { commands, store, host } = setup();
		store.add(answer());
		const { ctx } = createPanelContext();
		await commands.get("sources")?.handler("[2]", ctx);
		expect(host.previewSource).toHaveBeenCalledWith("/kakao/default/chunks/482");
	});

	it("starts a new session and exits", async () => {
		const { commands } = setup();
		const { ctx, counts } = createPanelContext();
		await commands.get("clear")?.handler("", ctx);
		await commands.get("exit")?.handler("", ctx);
		expect(counts).toMatchObject({ newSession: 1, shutdown: 1 });
	});

	it("opens status before the slow values arrive, then fills them in", async () => {
		let finish: (value: unknown) => void = () => undefined;
		const { commands } = setup({
			refreshStatus: () => new Promise((resolve) => (finish = resolve as (value: unknown) => void)) as never,
		});
		const { ctx, panels, counts } = createPanelContext();
		void commands.get("status")?.handler("", ctx);
		expect(panels).toHaveLength(1);
		await settle();
		expect(panels[0]!.render(80).join("\n")).toContain("MODEL-ID");
		expect(panels[0]!.render(80).join("\n")).not.toContain("/refresh");
		const before = counts.renders;
		finish({ stale: true, diagnostics: [{ code: "stale-index" }, { code: "stale-index" }, { code: "x" }] });
		await settle();
		expect(counts.renders).toBeGreaterThan(before);
		expect(panels[0]!.render(80).some((row) => row.includes("/refresh") && /\b2\b/u.test(row))).toBe(true);
	});

	it("keeps the rest of status when each slow value fails", async () => {
		const fail = async () => {
			throw new Error("x");
		};
		for (const broken of ["runtimeState", "refreshStatus", "embeddingHealth"] as const) {
			const { commands } = setup({ [broken]: fail as never });
			const { ctx, panels } = createPanelContext();
			void commands.get("status")?.handler("", ctx);
			await settle();
			const text = panels[0]!.render(80).join("\n");
			expect(text.includes("MODEL-ID")).toBe(broken !== "runtimeState");
			expect(text.includes("/refresh")).toBe(broken !== "refreshStatus");
			expect(text.includes("remote")).toBe(broken !== "embeddingHealth");
		}
	});
});

describe("unknown commands", () => {
	it("are handled with a warning only when typed", () => {
		const { input } = setup();
		const { ctx, notices } = createPanelContext();
		expect(input({ text: "/statsu", source: "interactive" }, ctx)).toEqual({ action: "handled" });
		expect(notices.map((notice) => notice.type)).toEqual(["warning"]);
		expect(input({ text: "/statsu", source: "rpc" }, ctx)?.action).not.toBe("handled");
		expect(input({ text: "/statsu", source: "extension" }, ctx)?.action).not.toBe("handled");
	});

	it("let built-ins, skills, templates and questions through", () => {
		const { input } = setup();
		const { ctx, notices } = createPanelContext();
		for (const text of ["/settings now", "/skill:pdf a", "/template x", "/Users/me/a.pdf 요약해줘", "질문"])
			expect(input({ text, source: "interactive" }, ctx)?.action).not.toBe("handled");
		expect(notices).toEqual([]);
	});

	it("are told apart from paths", () => {
		const known = ["help"];
		expect(isUnknownCommand("/hepl", known)).toBe(true);
		expect(isUnknownCommand("  /hepl me\nplease", known)).toBe(true);
		for (const text of [
			"/help me",
			"help",
			"",
			"/",
			"/ a",
			"/Users/me/a.pdf 요약해줘",
			"/docs/계약",
			"/lease.md 요약",
			"/계약서 요약해줘",
			process.cwd().split(/[\\/]/u).slice(0, 2).join("/"),
		])
			expect(isUnknownCommand(text, known)).toBe(false);
	});
});
