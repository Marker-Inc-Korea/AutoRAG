import { existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { BashOperations, ExtensionAPI, ExtensionContext, ToolDefinition } from "@earendil-works/pi-coding-agent";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
	createPermissionGate,
	cyclePermissionMode,
	DEFAULT_PERMISSION_MODE,
	describeReadOnlyBlock,
	PERMISSION_MODES,
	PermissionController,
	type PermissionGateOptions,
	type PermissionMode,
	parsePermissionMode,
	READONLY_PROMPT_ADDENDUM,
	type ScratchPathFs,
	SEND_ALLOW_ONCE,
	SEND_APPROVAL_HEADING,
	SEND_DENY,
	SEND_DENY_WITH_NOTE,
	WriteApprovals,
} from "../../src/agent/permission-gate.ts";
import type { ReadOnlySandbox } from "../../src/agent/readonly-sandbox.ts";
import type { SendApprovalRequest, SendApprover } from "../../src/messaging/approvers.ts";
import { SEND_SHOWN_TEXT_CHARS } from "../../src/messaging/tool.ts";

let root: string;

beforeEach(() => {
	root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-permission-")));
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

type Handler = (event: Record<string, unknown>, ctx: ExtensionContext) => unknown;

interface HarnessOptions {
	readonly controller?: PermissionController;
	readonly mode?: PermissionMode;
	readonly hasUI?: boolean;
	readonly trustedPaths?: readonly string[];
	readonly answers?: (string | undefined)[];
	readonly inputAnswer?: string | undefined;
	readonly activeTools?: readonly string[];
	readonly approveSend?: SendApprover;
	readonly describeChannel?: (id: string) => string | undefined;
	readonly sandbox?: ReadOnlySandbox;
	readonly gate?: Partial<PermissionGateOptions>;
}

interface Verdict {
	block?: boolean;
	reason?: string;
	systemPrompt?: string;
	operations?: BashOperations;
}

function fakeSandbox(scratchDir: string): {
	readonly sandbox: ReadOnlySandbox;
	readonly execCalls: string[];
	readonly disposed: () => boolean;
} {
	const execCalls: string[] = [];
	let isDisposed = false;
	const sandbox: ReadOnlySandbox = {
		backend: "seatbelt",
		scratchDir,
		operations: {
			exec: async (command) => {
				execCalls.push(command);
				return { exitCode: 0 };
			},
		},
		powerShellOperations: {
			exec: async (command) => {
				execCalls.push(`ps:${command}`);
				return { exitCode: 0 };
			},
		},
		dispose() {
			isDisposed = true;
		},
	};
	return { sandbox, execCalls, disposed: () => isDisposed };
}

function harness(options: HarnessOptions = {}) {
	const handlers = new Map<string, Handler[]>();
	const commands = new Map<
		string,
		{
			handler: (args: string, ctx: ExtensionContext) => Promise<void>;
			getArgumentCompletions?: (prefix: string) => { value: string; label: string; description?: string }[] | null;
		}
	>();
	const registeredTools = new Map<string, ToolDefinition>();
	const controller = options.controller ?? new PermissionController(options.mode ?? "readonly");
	const pi = {
		on: (event: string, handler: Handler) => {
			handlers.set(event, [...(handlers.get(event) ?? []), handler]);
			return () => undefined;
		},
		registerTool: (tool: ToolDefinition) => {
			registeredTools.set(tool.name, tool);
		},
		registerCommand: (
			name: string,
			command: {
				handler: (args: string, ctx: ExtensionContext) => Promise<void>;
				getArgumentCompletions?: (
					prefix: string,
				) => { value: string; label: string; description?: string }[] | null;
			},
		) => {
			commands.set(name, command);
		},
		getSettings: () => ({}),
		getActiveTools: () => [...(options.activeTools ?? [])],
	} as unknown as ExtensionAPI;

	const answers = [...(options.answers ?? [])];
	const terminalListeners = new Set<(data: string) => { consume?: boolean } | undefined>();
	const statuses: (string | undefined)[] = [];
	const notices: { message: string; level?: string }[] = [];
	const dialogs: { title: string; options: string[] }[] = [];
	const select = vi.fn(async (title: string, opts: string[]) => {
		dialogs.push({ title, options: opts });
		return answers.shift();
	});
	const ctx = {
		hasUI: options.hasUI ?? true,
		cwd: root,
		ui: {
			select,
			confirm: vi.fn(async () => false),
			input: vi.fn(async () => options.inputAnswer),
			notify: (message: string, level?: string) => void notices.push({ message, level }),
			setStatus: (_key: string, text: string | undefined) => void statuses.push(text),
			onTerminalInput: (listener: (data: string) => { consume?: boolean } | undefined) => {
				terminalListeners.add(listener);
				return () => terminalListeners.delete(listener);
			},
			theme: { fg: (_color: string, text: string) => text },
		},
	} as unknown as ExtensionContext;

	createPermissionGate({
		controller,
		...(options.approveSend === undefined ? {} : { approveSend: options.approveSend }),
		...(options.describeChannel === undefined ? {} : { describeChannel: options.describeChannel }),
		...(options.trustedPaths === undefined ? {} : { trustedPaths: options.trustedPaths }),
		...(options.sandbox === undefined ? {} : { createSandbox: () => options.sandbox as ReadOnlySandbox }),
		...options.gate,
	})(pi);

	const emit = async (event: string, payload: Record<string, unknown> = {}) => {
		let result: unknown;
		for (const handler of handlers.get(event) ?? []) {
			const out = await handler({ type: event, ...payload }, ctx);
			if (out !== undefined && out !== null) result = out;
		}
		return result as Verdict | undefined;
	};

	return {
		controller,
		registeredTools,
		commands,
		dialogs,
		statuses,
		notices,
		select,
		ctx,
		emit,
		call: (toolName: string, input: Record<string, unknown>) =>
			emit("tool_call", { toolName, toolCallId: "c1", input }),
		start: () => emit("session_start", { reason: "startup" }),
		shutdown: () => emit("session_shutdown", { reason: "quit" }),
		press: (data: string) => [...terminalListeners].some((listener) => listener(data)?.consume === true),
		listenerCount: () => terminalListeners.size,
	};
}

describe("permission mode helpers", () => {
	it("defines only readonly and full, defaulting to readonly", () => {
		expect(PERMISSION_MODES).toEqual(["readonly", "full"]);
		expect(DEFAULT_PERMISSION_MODE).toBe("readonly");
	});

	it("parses modes case-insensitively, accepts read-only alias, and rejects everything else", () => {
		expect(parsePermissionMode("readonly")).toBe("readonly");
		expect(parsePermissionMode(" READONLY ")).toBe("readonly");
		expect(parsePermissionMode("read-only")).toBe("readonly");
		expect(parsePermissionMode("FULL")).toBe("full");
		expect(parsePermissionMode("auto")).toBeUndefined();
		expect(parsePermissionMode("ask")).toBeUndefined();
		expect(parsePermissionMode("yolo")).toBeUndefined();
		expect(parsePermissionMode(undefined)).toBeUndefined();
	});

	it("cycles between readonly and full", () => {
		expect(cyclePermissionMode("readonly")).toBe("full");
		expect(cyclePermissionMode("full")).toBe("readonly");
	});
});

describe("PermissionController", () => {
	it("notifies subscribers on mode change and ignores no-op sets", () => {
		const controller = new PermissionController("readonly");
		const seen: PermissionMode[] = [];
		const unsub = controller.subscribe((mode) => seen.push(mode));
		expect(controller.isReadOnly).toBe(true);
		controller.set("readonly");
		expect(seen).toEqual([]);
		controller.cycle();
		expect(controller.mode).toBe("full");
		expect(controller.isReadOnly).toBe(false);
		controller.cycle();
		expect(controller.mode).toBe("readonly");
		unsub();
		controller.set("full");
		expect(seen).toEqual(["full", "readonly"]);
	});
});

describe("describeReadOnlyBlock", () => {
	it("blocks write, edit, convert_files, and mutating automation/ltr actions", () => {
		const trusted = new Set<string>();
		expect(describeReadOnlyBlock("write", { path: "a.txt" }, root, trusted, undefined)).toBe("write (a.txt)");
		expect(describeReadOnlyBlock("edit", { path: "a.txt" }, root, trusted, undefined)).toBe("edit (a.txt)");
		expect(describeReadOnlyBlock("convert_files", { inputs: ["a.pdf"], to: "md" }, root, trusted, undefined)).toBe(
			"convert_files",
		);
		expect(describeReadOnlyBlock("manage_automations", { action: "save" }, root, trusted, undefined)).toBe(
			"manage_automations (save)",
		);
		expect(describeReadOnlyBlock("manage_automations", { action: "delete" }, root, trusted, undefined)).toBe(
			"manage_automations (delete)",
		);
		expect(describeReadOnlyBlock("manage_ltr", { action: "set" }, root, trusted, undefined)).toBe("manage_ltr (set)");
		expect(describeReadOnlyBlock("manage_ltr", { action: "train" }, root, trusted, undefined)).toBe(
			"manage_ltr (train)",
		);
		expect(describeReadOnlyBlock("manage_indexing", { action: "update" }, root, trusted, undefined)).toBe(
			"manage_indexing (update)",
		);
	});

	it("blocks Finder tag assignment even for trusted and scratch paths", () => {
		const scratch = join(root, "scratch");
		const trustedFile = join(root, "config.json");
		const trusted = new Set([trustedFile]);
		for (const path of [join(root, "report.txt"), trustedFile, join(scratch, "report.txt")]) {
			expect(
				describeReadOnlyBlock("finder_tags_assign", { paths: [path], tags: ["Review"] }, root, trusted, scratch),
			).toBeDefined();
		}
	});

	it.each(["finder_tags_list", "finder_tags_search"])("allows %s in readonly", (toolName) => {
		expect(describeReadOnlyBlock(toolName, {}, root, new Set(), undefined)).toBeUndefined();
	});

	it("allows read-only tools, bash/powershell (sandboxed at OS level), listing/status queries, trusted paths, and scratch-dir writes", () => {
		const configFile = join(root, "config.json");
		const scratch = join(root, "scratch");
		const trusted = new Set([configFile]);
		expect(describeReadOnlyBlock("read", { path: "a.txt" }, root, trusted, scratch)).toBeUndefined();
		expect(describeReadOnlyBlock("grep", { pattern: "x" }, root, trusted, scratch)).toBeUndefined();
		expect(describeReadOnlyBlock("bash", { command: "ls" }, root, trusted, scratch)).toBeUndefined();
		expect(describeReadOnlyBlock("powershell", { command: "Get-ChildItem" }, root, trusted, scratch)).toBeUndefined();
		expect(describeReadOnlyBlock("search_all_documents", { query: "q" }, root, trusted, scratch)).toBeUndefined();
		expect(describeReadOnlyBlock("manage_automations", { action: "list" }, root, trusted, scratch)).toBeUndefined();
		expect(describeReadOnlyBlock("manage_ltr", { action: "status" }, root, trusted, scratch)).toBeUndefined();
		expect(describeReadOnlyBlock("manage_indexing", { action: "status" }, root, trusted, scratch)).toBeUndefined();
		expect(describeReadOnlyBlock("write", { path: configFile }, root, trusted, scratch)).toBeUndefined();
		expect(describeReadOnlyBlock("edit", { path: configFile }, root, trusted, scratch)).toBeUndefined();
		expect(
			describeReadOnlyBlock("write", { path: join(scratch, "tmp.txt") }, root, trusted, scratch),
		).toBeUndefined();
		expect(
			describeReadOnlyBlock(
				"convert_files",
				{ inputs: ["a.pdf"], to: "md", outputDir: scratch },
				root,
				trusted,
				scratch,
			),
		).toBeUndefined();
	});

	it("blocks write, edit, and convert_files when a symlink inside scratch escapes the scratch directory", () => {
		const scratch = join(root, "scratch");
		const outside = join(root, "outside");
		mkdirSync(scratch, { recursive: true });
		mkdirSync(outside, { recursive: true });
		const existingOutside = join(outside, "existing.txt");
		writeFileSync(existingOutside, "original");
		const linkDir = join(scratch, "escape");
		symlinkSync(outside, linkDir, process.platform === "win32" ? "junction" : "dir");

		const trusted = new Set<string>();
		expect(describeReadOnlyBlock("write", { path: join(linkDir, "note.txt") }, root, trusted, scratch)).toBe(
			`write (${join(linkDir, "note.txt")})`,
		);
		expect(
			describeReadOnlyBlock("write", { path: join(linkDir, "nested", "note.txt") }, root, trusted, scratch),
		).toBe(`write (${join(linkDir, "nested", "note.txt")})`);
		expect(describeReadOnlyBlock("edit", { path: join(linkDir, "existing.txt") }, root, trusted, scratch)).toBe(
			`edit (${join(linkDir, "existing.txt")})`,
		);
		expect(
			describeReadOnlyBlock(
				"convert_files",
				{ inputs: ["a.pdf"], to: "md", outputDir: linkDir },
				root,
				trusted,
				scratch,
			),
		).toBe("convert_files");
		expect(
			describeReadOnlyBlock(
				"convert_files",
				{ inputs: ["a.pdf"], to: "md", outputDir: join(linkDir, "out") },
				root,
				trusted,
				scratch,
			),
		).toBe("convert_files");

		const innerDir = join(scratch, "inner");
		mkdirSync(innerDir, { recursive: true });
		const innerLinkDir = join(scratch, "inner-link");
		symlinkSync(innerDir, innerLinkDir, process.platform === "win32" ? "junction" : "dir");
		expect(
			describeReadOnlyBlock(
				"convert_files",
				{ inputs: ["a.pdf"], to: "md", outputDir: innerLinkDir },
				root,
				trusted,
				scratch,
			),
		).toBe("convert_files");
		expect(
			describeReadOnlyBlock("write", { path: join(innerDir, "ok.txt") }, root, trusted, scratch),
		).toBeUndefined();

		const innerFile = join(innerDir, "real.txt");
		writeFileSync(innerFile, "safe");
		const fileLinkOut = join(scratch, "file-out.txt");
		const fileLinkIn = join(scratch, "file-in.txt");
		const fileLinkDangling = join(scratch, "file-dangling.txt");
		let fileSymlinksCreated = false;
		try {
			symlinkSync(existingOutside, fileLinkOut);
			symlinkSync(innerFile, fileLinkIn);
			symlinkSync(join(outside, "missing.txt"), fileLinkDangling);
			fileSymlinksCreated = true;
		} catch {
			fileSymlinksCreated = false;
		}
		if (fileSymlinksCreated) {
			expect(describeReadOnlyBlock("write", { path: fileLinkOut }, root, trusted, scratch)).toBe(
				`write (${fileLinkOut})`,
			);
			expect(describeReadOnlyBlock("edit", { path: fileLinkOut }, root, trusted, scratch)).toBe(
				`edit (${fileLinkOut})`,
			);
			expect(describeReadOnlyBlock("write", { path: fileLinkIn }, root, trusted, scratch)).toBe(
				`write (${fileLinkIn})`,
			);
			expect(describeReadOnlyBlock("write", { path: fileLinkDangling }, root, trusted, scratch)).toBe(
				`write (${fileLinkDangling})`,
			);
		}
	});

	it("rejects symlink targets, dangling symlink ancestors, and fs errors while allowing symlinked scratch prefixes", () => {
		const scratchAlias = join(root, "var-scratch");
		const scratchReal = join(root, "private-var-scratch");
		const outsideReal = join(root, "outside");
		const symlinkTargetInside = join(scratchAlias, "self-link.txt");
		const danglingTarget = join(scratchAlias, "dangling.txt");
		const danglingDir = join(scratchAlias, "dangling-dir");
		const loopPath = join(scratchAlias, "loop.txt");
		const validNested = join(scratchAlias, "nested", "new.txt");
		const trusted = new Set<string>();
		const emptySubagents = new Set<string>();

		const enoent = (): Error & { code: string } => Object.assign(new Error("ENOENT"), { code: "ENOENT" });
		const eloop = (): Error & { code: string } => Object.assign(new Error("ELOOP"), { code: "ELOOP" });

		const fsOps: ScratchPathFs = {
			lstatSync: (target) => {
				if (target === symlinkTargetInside || target === danglingTarget || target === danglingDir) {
					return { isSymbolicLink: () => true };
				}
				if (target === loopPath) throw eloop();
				if (target === scratchAlias || target === scratchReal) {
					return { isSymbolicLink: () => false };
				}
				throw enoent();
			},
			realpathSync: (target) => {
				if (target === scratchAlias || target === scratchReal) return scratchReal;
				if (target === symlinkTargetInside) return join(scratchReal, "real.txt");
				if (target === danglingTarget || target === danglingDir) throw enoent();
				if (target === loopPath) throw eloop();
				return join(outsideReal, "fallback");
			},
		};

		expect(
			describeReadOnlyBlock(
				"write",
				{ path: symlinkTargetInside },
				root,
				trusted,
				scratchAlias,
				emptySubagents,
				fsOps,
			),
		).toBe(`write (${symlinkTargetInside})`);
		expect(
			describeReadOnlyBlock(
				"edit",
				{ path: symlinkTargetInside },
				root,
				trusted,
				scratchAlias,
				emptySubagents,
				fsOps,
			),
		).toBe(`edit (${symlinkTargetInside})`);
		expect(
			describeReadOnlyBlock("write", { path: danglingTarget }, root, trusted, scratchAlias, emptySubagents, fsOps),
		).toBe(`write (${danglingTarget})`);
		expect(
			describeReadOnlyBlock(
				"write",
				{ path: join(danglingDir, "note.txt") },
				root,
				trusted,
				scratchAlias,
				emptySubagents,
				fsOps,
			),
		).toBe(`write (${join(danglingDir, "note.txt")})`);
		expect(
			describeReadOnlyBlock(
				"convert_files",
				{ inputs: ["a.pdf"], to: "md", outputDir: join(danglingDir, "out") },
				root,
				trusted,
				scratchAlias,
				emptySubagents,
				fsOps,
			),
		).toBe("convert_files");
		expect(
			describeReadOnlyBlock("write", { path: loopPath }, root, trusted, scratchAlias, emptySubagents, fsOps),
		).toBe(`write (${loopPath})`);
		expect(
			describeReadOnlyBlock("write", { path: validNested }, root, trusted, scratchAlias, emptySubagents, fsOps),
		).toBeUndefined();
		expect(
			describeReadOnlyBlock(
				"convert_files",
				{ inputs: ["a.pdf"], to: "md", outputDir: join(scratchAlias, "out") },
				root,
				trusted,
				scratchAlias,
				emptySubagents,
				fsOps,
			),
		).toBeUndefined();
	});
});

describe("createPermissionGate extension", () => {
	it("registers a mode-aware bash tool override and routes user_bash through the sandbox in readonly", async () => {
		const sb = fakeSandbox(join(root, "scratch"));
		const h = harness({ mode: "readonly", sandbox: sb.sandbox });
		expect(h.registeredTools.has("bash")).toBe(true);

		const userBashReadOnly = await h.emit("user_bash", { command: "ls", cwd: root });
		expect(userBashReadOnly?.operations).toBe(sb.sandbox.operations);

		h.controller.set("full");
		const userBashFull = await h.emit("user_bash", { command: "ls", cwd: root });
		expect(userBashFull).toBeUndefined();

		await h.shutdown();
		expect(sb.disposed()).toBe(true);
	});

	it("also registers a mode-aware powershell tool override on Windows", () => {
		const registeredTools = new Map<string, ToolDefinition>();
		const pi = {
			on: () => () => undefined,
			registerTool: (tool: ToolDefinition) => void registeredTools.set(tool.name, tool),
			registerCommand: () => undefined,
			getSettings: () => ({}),
		} as unknown as ExtensionAPI;
		createPermissionGate({
			controller: new PermissionController("readonly"),
			sandboxOptions: { platform: "win32" },
			createSandbox: () => fakeSandbox(join(root, "scratch")).sandbox,
		})(pi);
		expect(registeredTools.has("bash")).toBe(true);
		expect(registeredTools.has("powershell")).toBe(true);
	});

	it("blocks write/edit/mutating tools in readonly and allows everything in full", async () => {
		const h = harness({ mode: "readonly" });
		const w = await h.call("write", { path: join(root, "x.txt"), content: "hi" });
		expect(w?.block).toBe(true);
		expect(w?.reason).toMatch(/read-only/i);
		expect(w?.reason).toMatch(/--permission-mode full/);

		const e = await h.call("edit", { path: join(root, "x.txt"), edits: [] });
		expect(e?.block).toBe(true);

		const c = await h.call("convert_files", { inputs: ["a.pdf"], to: "md" });
		expect(c?.block).toBe(true);

		const a = await h.call("manage_automations", { action: "save", id: "r1" });
		expect(a?.block).toBe(true);

		const aList = await h.call("manage_automations", { action: "list" });
		expect(aList).toBeUndefined();

		const bashCall = await h.call("bash", { command: "ls" });
		expect(bashCall).toBeUndefined();

		// Switch to full: previously blocked calls now pass.
		h.controller.set("full");
		expect(await h.call("write", { path: join(root, "x.txt"), content: "hi" })).toBeUndefined();
		expect(await h.call("edit", { path: join(root, "x.txt"), edits: [] })).toBeUndefined();
		expect(await h.call("convert_files", { inputs: ["a.pdf"], to: "md" })).toBeUndefined();
		expect(await h.call("manage_automations", { action: "save", id: "r1" })).toBeUndefined();
	});

	it("blocks Finder tag assignment in readonly and allows it in full mode", async () => {
		const scratch = join(root, "scratch");
		const trustedFile = join(root, "config.json");
		const h = harness({ mode: "readonly", trustedPaths: [trustedFile], sandbox: fakeSandbox(scratch).sandbox });
		const input = { paths: [trustedFile, join(scratch, "report.txt")], tags: ["Review"] };

		expect((await h.call("finder_tags_assign", input))?.block).toBe(true);
		h.controller.set("full");
		expect(await h.call("finder_tags_assign", input)).toBeUndefined();

		await h.shutdown();
	});

	it.each(["finder_tags_list", "finder_tags_search"])("allows %s through the readonly hook", async (toolName) => {
		const h = harness({ mode: "readonly" });

		expect(await h.call(toolName, {})).toBeUndefined();
	});

	it("still allows editing trustedPaths (such as config.json) in readonly mode", async () => {
		const cfg = join(root, "config.json");
		writeFileSync(cfg, "{}");
		const h = harness({ mode: "readonly", trustedPaths: [cfg] });
		expect(await h.call("edit", { path: cfg, edits: [] })).toBeUndefined();
		expect(await h.call("write", { path: cfg, content: "{}" })).toBeUndefined();
		const other = await h.call("write", { path: join(root, "other.json"), content: "{}" });
		expect(other?.block).toBe(true);
	});

	it("blocks readonly tool_call writes through symlinks inside the sandbox scratch directory", async () => {
		const scratch = join(root, "scratch");
		const outside = join(root, "outside");
		mkdirSync(scratch, { recursive: true });
		mkdirSync(outside, { recursive: true });
		const linkDir = join(scratch, "h");
		symlinkSync(outside, linkDir, process.platform === "win32" ? "junction" : "dir");
		const sb = fakeSandbox(scratch);
		const h = harness({ mode: "readonly", sandbox: sb.sandbox });

		await h.emit("user_bash", { command: "pwd", cwd: root });

		expect(await h.call("write", { path: join(scratch, "ok.txt"), content: "ok" })).toBeUndefined();
		expect((await h.call("write", { path: join(linkDir, "escape.txt"), content: "no" }))?.block).toBe(true);
		expect((await h.call("edit", { path: join(linkDir, "escape.txt"), edits: [] }))?.block).toBe(true);
		expect(
			(await h.call("convert_files", { inputs: ["a.pdf"], to: "md", outputDir: join(linkDir, "out") }))?.block,
		).toBe(true);
	});

	it("appends READONLY_PROMPT_ADDENDUM in readonly mode and nothing in full mode", async () => {
		const h = harness({ mode: "readonly" });
		const ro = await h.emit("before_agent_start", { systemPrompt: "BASE" });
		expect(ro?.systemPrompt).toContain("BASE");
		expect(ro?.systemPrompt).toContain(READONLY_PROMPT_ADDENDUM);

		h.controller.set("full");
		const full = await h.emit("before_agent_start", { systemPrompt: "BASE" });
		expect(full).toBeUndefined();
	});

	it("binds TUI footer status, Shift+Tab toggling, and /permissions command cleanly", async () => {
		const h = harness({ mode: "readonly", answers: ["full - full read and write access (no restrictions)"] });
		await h.start();
		expect(h.statuses.at(-1)).toBe("permissions: read-only");
		expect(h.listenerCount()).toBe(1);

		// Shift+Tab cycles readonly -> full -> readonly.
		expect(h.press("\x1b[Z")).toBe(true);
		expect(h.controller.mode).toBe("full");
		expect(h.statuses.at(-1)).toBe("permissions: full");
		expect(h.notices.at(-1)?.message).toMatch(/Permission mode: full/);

		expect(h.press("\x1b[Z")).toBe(true);
		expect(h.controller.mode).toBe("readonly");
		expect(h.statuses.at(-1)).toBe("permissions: read-only");

		// `/permissions` picker
		const cmd = h.commands.get("permissions");
		expect(cmd).toBeDefined();
		expect(cmd?.getArgumentCompletions?.("")?.map((c) => c.value)).toEqual(["readonly", "full"]);

		await cmd?.handler("", h.ctx);
		expect(h.controller.mode).toBe("full");

		await cmd?.handler("readonly", h.ctx);
		expect(h.controller.mode).toBe("readonly");

		await cmd?.handler("auto", h.ctx);
		expect(h.controller.mode).toBe("readonly");
		expect(h.notices.at(-1)?.level).toBe("warning");
		expect(h.notices.at(-1)?.message).toMatch(/readonly, full/);

		await h.shutdown();
		expect(h.listenerCount()).toBe(0);
	});
});

describe("sending a message", () => {
	const SEND = {
		channel: "ops",
		text: "Quarterly numbers are attached.",
		to: ["cfo@example.com"],
		subject: "Q3",
	};

	it("asks the user about every send in readonly mode with the fixed heading and choices", async () => {
		const h = harness({ mode: "readonly", answers: [SEND_ALLOW_ONCE] });
		expect(await h.call("send_message", SEND)).toBeUndefined();
		expect(h.dialogs).toHaveLength(1);
		expect(h.dialogs[0]?.title.startsWith(SEND_APPROVAL_HEADING)).toBe(true);
		expect(h.dialogs[0]?.options).toEqual([SEND_ALLOW_ONCE, SEND_DENY, SEND_DENY_WITH_NOTE]);
	});

	it("shows the channel, the recipients, the subject, and the whole text", async () => {
		const h = harness({ mode: "readonly", answers: [SEND_ALLOW_ONCE] });
		await h.call("send_message", SEND);
		const title = h.dialogs[0]?.title ?? "";
		expect(title).toContain("ops");
		expect(title).toContain("cfo@example.com");
		expect(title).toContain("Q3");
		expect(title).toContain("Quarterly numbers are attached.");
	});

	it("asks again for the next send: there is no allow-all for sending", async () => {
		const h = harness({ mode: "readonly", answers: [SEND_ALLOW_ONCE, SEND_ALLOW_ONCE] });
		await h.call("send_message", SEND);
		await h.call("send_message", SEND);
		expect(h.dialogs).toHaveLength(2);
		for (const dialog of h.dialogs) expect(dialog.options.join("|")).not.toMatch(/Allow all/i);
	});

	it("blocks a denied send and tells the model not to retry it", async () => {
		const h = harness({ mode: "readonly", answers: [SEND_DENY] });
		const result = await h.call("send_message", SEND);
		expect(result?.block).toBe(true);
		expect(result?.reason).toMatch(/not sent|did not send/i);
		expect(result?.reason).toMatch(/do not retry/i);
	});

	it("passes the user's note on a denial back to the model", async () => {
		const h = harness({ mode: "readonly", answers: [SEND_DENY_WITH_NOTE], inputAnswer: "use a copy" });
		const result = await h.call("send_message", SEND);
		expect(result?.block).toBe(true);
		expect(result?.reason).toContain("use a copy");
	});

	it("blocks every send when nobody can answer, in every mode, and says nothing can unlock it there", async () => {
		for (const mode of ["readonly", "full"] as const) {
			const h = harness({ mode, hasUI: false });
			const result = await h.call("send_message", SEND);
			expect(result?.block, mode).toBe(true);
			expect(result?.reason, mode).toMatch(/nobody to ask/i);
			expect(result?.reason, mode).not.toMatch(/--permission-mode full/);
			expect(h.select).not.toHaveBeenCalled();
		}
	});

	it("still asks in full mode: full lets the agent change files, it is not consent to send", async () => {
		const h = harness({ mode: "full", answers: [SEND_ALLOW_ONCE] });
		expect(await h.call("send_message", SEND)).toBeUndefined();
		expect(h.dialogs).toHaveLength(1);
		expect(h.dialogs[0]?.title.startsWith(SEND_APPROVAL_HEADING)).toBe(true);
	});

	it("blocks a denied send in full mode too", async () => {
		const h = harness({ mode: "full", answers: [SEND_DENY] });
		const result = await h.call("send_message", SEND);
		expect(result?.block).toBe(true);
		expect(result?.reason).toMatch(/do not retry/i);
	});

	it("switching to full mid-session does not stop the next send from being asked", async () => {
		const h = harness({ mode: "readonly", answers: [SEND_ALLOW_ONCE, SEND_ALLOW_ONCE] });
		await h.call("send_message", SEND);
		h.controller.set("full");
		await h.call("send_message", SEND);
		expect(h.dialogs).toHaveLength(2);
	});

	it("refuses to send a text it cannot show in full: the user approves exactly what leaves", async () => {
		const h = harness({ mode: "readonly", answers: [SEND_ALLOW_ONCE] });
		const result = await h.call("send_message", { ...SEND, text: "x".repeat(SEND_SHOWN_TEXT_CHARS + 1) });
		expect(result?.block).toBe(true);
		expect(result?.reason).toMatch(/too long to review/i);
		expect(h.select).not.toHaveBeenCalled();
	});

	it("tells the model in the prompt that each send needs approval, in full mode as well", async () => {
		const inFull = (
			await harness({ mode: "full", activeTools: ["send_message"] }).emit("before_agent_start", {
				messageType: "user",
				prompt: "hi",
				systemPrompt: "BASE",
			})
		)?.systemPrompt;
		expect(inFull).toMatch(/send_message/);
		expect(inFull).not.toMatch(/READ-ONLY/);

		const withTool = (
			await harness({ mode: "readonly", activeTools: ["send_message"] }).emit("before_agent_start", {
				messageType: "user",
				prompt: "hi",
				systemPrompt: "BASE",
			})
		)?.systemPrompt;
		expect(withTool).toMatch(/send_message/);

		const withoutTool = (
			await harness({ mode: "readonly", activeTools: ["bash"] }).emit("before_agent_start", {
				messageType: "user",
				prompt: "hi",
				systemPrompt: "BASE",
			})
		)?.systemPrompt;
		expect(withoutTool).not.toMatch(/send_message/);
	});
});

describe("sending a message through a host-supplied approver", () => {
	const SEND = { channel: "mail", text: "Attached.", to: ["cfo@example.com"], subject: "Q3" };
	const approver = (decision: Awaited<ReturnType<SendApprover>>) => {
		const seen: SendApprovalRequest[] = [];
		const approveSend: SendApprover = async (request) => {
			seen.push(request);
			return decision;
		};
		return { seen, approveSend };
	};

	it("asks the host's approver, with the draft and where the channel goes, and sends on a yes", async () => {
		const { seen, approveSend } = approver({ approved: true });
		const h = harness({ mode: "readonly", approveSend, describeChannel: (id) => `describes ${id}` });
		expect(await h.call("send_message", SEND)).toBeUndefined();
		expect(seen).toEqual([
			{ channel: "mail", destination: "describes mail", to: ["cfo@example.com"], subject: "Q3", text: "Attached." },
		]);
	});

	it("works where there is no terminal dialog at all: that is what the approver is for (search, MCP)", async () => {
		const { approveSend } = approver({ approved: true });
		for (const mode of ["readonly", "full"] as const) {
			const h = harness({ mode, hasUI: false, approveSend });
			expect(await h.call("send_message", SEND), mode).toBeUndefined();
		}
	});

	it("takes precedence over the dialog, so the host's own card is the only thing the person sees", async () => {
		const { approveSend } = approver({ approved: true });
		const h = harness({ mode: "readonly", approveSend, answers: ["Deny"] });
		expect(await h.call("send_message", SEND)).toBeUndefined();
		expect(h.select).not.toHaveBeenCalled();
	});

	it("blocks a refusal, tells the model not to retry, and passes the person's note on", async () => {
		const { approveSend } = approver({ approved: false, note: "shorten it first" });
		const h = harness({ mode: "readonly", approveSend });
		const result = await h.call("send_message", SEND);
		expect(result?.block).toBe(true);
		expect(result?.reason).toMatch(/not sent/i);
		expect(result?.reason).toMatch(/do not retry/i);
		expect(result?.reason).toContain("shorten it first");
		// The note is the person's own reply to the approval question, not text a tool or a document produced.
		expect(result?.reason).toMatch(/the user's own reply|user wrote this themselves/i);
	});

	it("never sends when the approver fails: an error is not a yes", async () => {
		const approveSend: SendApprover = async () => {
			throw new Error("the window closed");
		};
		const h = harness({ mode: "full", approveSend });
		const result = await h.call("send_message", SEND);
		expect(result?.block).toBe(true);
		expect(result?.reason).toMatch(/could not be asked|not sent/i);
	});

	it("asks one message at a time", async () => {
		let open = 0;
		let overlapped = false;
		const approveSend: SendApprover = async () => {
			open += 1;
			if (open > 1) overlapped = true;
			await new Promise((resolve) => setTimeout(resolve, 5));
			open -= 1;
			return { approved: true };
		};
		const h = harness({ mode: "readonly", approveSend });
		await Promise.all([h.call("send_message", SEND), h.call("send_message", SEND), h.call("send_message", SEND)]);
		expect(overlapped).toBe(false);
	});

	it("passes the whole text however long: an approver shows all of it, only the terminal dialog cannot", async () => {
		const { seen, approveSend } = approver({ approved: true });
		const h = harness({ mode: "readonly", approveSend });
		const long = "x".repeat(SEND_SHOWN_TEXT_CHARS * 3);
		expect(await h.call("send_message", { ...SEND, text: long })).toBeUndefined();
		expect(seen[0]?.text).toBe(long);
	});

	it("tells the model nobody can be asked only when there is neither an approver nor a dialog", async () => {
		const h = harness({ mode: "readonly", hasUI: false });
		const result = await h.call("send_message", SEND);
		expect(result?.block).toBe(true);
		expect(result?.reason).toMatch(/nobody to ask/i);
	});
});

describe.skipIf(process.platform === "win32")("createPermissionGate bash grep wrapper wiring", () => {
	it("prepends the grep wrapper bin directory to PATH in readonly mode and disposes it on session_shutdown", async () => {
		const seenPaths: (string | undefined)[] = [];
		const sb: ReadOnlySandbox = {
			backend: "seatbelt",
			scratchDir: root,
			operations: {
				exec: async (_command, _cwd, execOptions) => {
					seenPaths.push(execOptions.env?.PATH);
					return { exitCode: 0 };
				},
			},
			powerShellOperations: {
				exec: async () => ({ exitCode: 0 }),
			},
			dispose() {},
		};

		const h = harness({ mode: "readonly", sandbox: sb });
		const bashTool = h.registeredTools.get("bash");
		expect(bashTool).toBeDefined();

		await bashTool!.execute("call-1", { command: "grep --version" }, undefined, undefined, {
			...h.ctx,
			sessionManager: { getSessionId: () => "test-session", getSessionFile: () => undefined },
		} as never);

		expect(seenPaths).toHaveLength(1);
		const firstEntry = seenPaths[0]?.split(":")[0];
		expect(firstEntry).toBeDefined();
		expect(firstEntry).toContain("autorag-bash-bin-");

		await h.shutdown();
		expect(existsSync(firstEntry!)).toBe(false);
	});
});

describe("terminal options", () => {
	const write = { path: "a.txt", content: "x" };

	it("asks once per run and keeps the block text on a decline", async () => {
		const plain = await harness().call("write", write);
		const requestWriteAccess = vi.fn(async () => false);
		const h = harness({ gate: { requestWriteAccess } });
		await h.emit("agent_start");
		expect(await h.call("write", write)).toEqual(plain);
		expect(await h.call("edit", { path: "b.txt" })).toMatchObject({ block: true });
		expect(requestWriteAccess).toHaveBeenCalledTimes(1);
		await h.emit("agent_start");
		await h.call("write", write);
		expect(requestWriteAccess).toHaveBeenCalledTimes(2);
	});

	it("never asks for allowed tools", async () => {
		const requestWriteAccess = vi.fn(async () => true);
		const h = harness({ gate: { requestWriteAccess } });
		expect(await h.call("read", { path: "a.txt" })).toBeUndefined();
		expect(requestWriteAccess).not.toHaveBeenCalled();
	});

	it("allows after an accept, and blocks again once the user returns to read-only", async () => {
		const requestWriteAccess = vi.fn(async () => {
			h.controller.set("full");
			return true;
		});
		const h = harness({ gate: { requestWriteAccess } });
		const verdicts = await Promise.all([h.call("write", write), h.call("edit", { path: "b.txt" })]);
		expect(verdicts).toEqual([undefined, undefined]);
		expect(requestWriteAccess).toHaveBeenCalledTimes(1);
		h.controller.set("readonly");
		expect(await h.call("write", write)).toMatchObject({ block: true });
		expect(requestWriteAccess).toHaveBeenCalledTimes(1);
	});

	it("lets the current mode decide even when an old accept is handed back", async () => {
		const h = harness({ gate: { requestWriteAccess: async () => true } });
		await h.emit("agent_start");
		expect(await h.call("write", write)).toMatchObject({ block: true });
	});

	it("keeps a decline when the mode changes while the question is open", async () => {
		const requestWriteAccess = async () => {
			h.controller.set("full");
			return false;
		};
		const h = harness({ gate: { requestWriteAccess } });
		expect(await h.call("write", write)).toMatchObject({ block: true });
	});

	it("refuses an allowed write that starts after the return to read-only", async () => {
		const controller = new PermissionController("full");
		const writeApprovals = new WriteApprovals(controller);
		const h = harness({ controller, gate: { writeApprovals } });
		const tool = h.registeredTools.get("write") as unknown as {
			execute: (id: string, input: unknown, signal: undefined, update: undefined, ctx: unknown) => Promise<unknown>;
		};
		const target = join(root, "raced.txt");
		const input = { path: target, content: "x" };
		expect(await h.call("write", input)).toBeUndefined();
		controller.set("readonly");
		await expect(tool.execute("c1", input, undefined, undefined, h.ctx)).rejects.toThrow();
		expect(existsSync(target)).toBe(false);
		controller.set("full");
		expect(await h.call("write", input)).toBeUndefined();
		await tool.execute("c1", input, undefined, undefined, h.ctx);
		expect(existsSync(target)).toBe(true);
		expect(harness().registeredTools.has("write")).toBe(false);
	});

	it("blocks when the question cannot be asked", async () => {
		const h = harness({ gate: { requestWriteAccess: () => Promise.reject(new Error("closed")) } });
		expect(await h.call("write", write)).toMatchObject({ block: true });
	});

	it("leaves Shift+Tab alone while keys are inactive", async () => {
		let active = false;
		const h = harness({ gate: { keysActive: () => active } });
		await h.start();
		expect(h.press("\x1b[Z")).toBe(false);
		expect(h.controller.mode).toBe("readonly");
		active = true;
		expect(h.press("\x1b[Z")).toBe(true);
		expect(h.controller.mode).toBe("full");
	});

	it("asks through the given dialog and decides sends by its labels", async () => {
		const answers = [SEND_ALLOW_ONCE, SEND_DENY, undefined];
		const selectWith = vi.fn(async (_title: string, _options: readonly string[]) => answers.shift());
		const h = harness({ gate: { selectWith: () => selectWith } });
		const send = { channel: "slack", text: "hi" };
		expect(await h.call("send_message", send)).toBeUndefined();
		expect(await h.call("send_message", send)).toMatchObject({ block: true });
		expect(await h.call("send_message", send)).toMatchObject({ block: true });
		expect(h.select).not.toHaveBeenCalled();
		expect(selectWith.mock.calls[0]?.[1]).toEqual([SEND_ALLOW_ONCE, SEND_DENY, SEND_DENY_WITH_NOTE]);

		answers.push(undefined);
		selectWith.mockImplementationOnce(async (_title, options) => options.find((option) => option.startsWith("full")));
		await h.commands.get("permissions")?.handler("", h.ctx);
		expect(h.controller.mode).toBe("full");
	});

	it("uses the built-in dialog when no other is ready", async () => {
		const h = harness({ answers: [SEND_ALLOW_ONCE], gate: { selectWith: () => undefined } });
		expect(await h.call("send_message", { channel: "slack", text: "hi" })).toBeUndefined();
		expect(h.select).toHaveBeenCalledTimes(1);
	});

	it("writes no footer status in terminal mode", async () => {
		const h = harness({ gate: { terminal: true } });
		await h.start();
		h.controller.cycle();
		expect(h.statuses).toEqual([]);
	});
});
