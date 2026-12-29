import { type ExtensionAPI, initTheme, type ToolRenderers } from "@earendil-works/pi-coding-agent";
import { type Component, stripTerminalSequences, visibleWidth } from "@earendil-works/pi-tui";
import { beforeAll, describe, expect, it } from "vitest";
import { describeCall, describeResult, registerToolRows, type ToolRowDeps } from "../../src/tui/tool-rows.ts";

const deps: ToolRowDeps = {
	cwd: "/home/me/work",
	folders: () => [
		{ path: "/home/me/work/docs", available: true },
		{ path: "/data/계약서", available: true },
	],
	sourceTitle: (source) => (source.startsWith("/kakao") ? "KakaoTalk" : (source.split("/").at(-1) ?? source)),
};

const text = (value: string) => ({ content: [{ type: "text", text: value }] });

beforeAll(() => initTheme("dark"));

describe("describeCall", () => {
	it.each([
		["read", { path: "/home/me/work/docs/계약/a.md", offset: 1, limit: 80 }, "계약/a.md:1-80"],
		["read", { path: "docs/계약/a.md", offset: 20 }, "계약/a.md:20"],
		["read", { path: "/home/me/work/src/a.ts" }, "src/a.ts"],
		["read", { path: "/data/계약서/용역 계약.md".normalize("NFD") }, "용역 계약.md"],
		["read", { path: "/data/계약서" }, "계약서"],
		["edit", { path: "/home/me/work/notes.md", edits: [] }, "notes.md"],
		["write", { path: "notes.md", content: "a" }, "notes.md"],
		["bash", { command: "ls /home/me/work/docs/계약 && cat /home/me/work/a.txt" }, "ls docs/계약 && cat a.txt"],
		["search_all_documents", { query: "해지\n통보" }, "“해지 통보”"],
		["semantic_search_local_docs", { query: "a" }, "“a”"],
		["filename_search", { query: "a.pdf" }, "“a.pdf”"],
		["web_search", { query: "a" }, "“a”"],
		["grep", { pattern: "해지" }, "“해지”"],
		["find", { pattern: "*.pdf", path: "/home/me/work/docs" }, "“*.pdf”"],
		["ls", { path: "/home/me/work/docs/계약" }, "계약"],
		["search_datasource_kakao", { query: "a" }, "“a”"],
	])("%s %j", (name, args, target) => {
		const row = describeCall(name, { ...args, i: "읽는 중" }, deps);
		expect(row).toMatchObject({ intent: "읽는 중", failed: false });
		expect(row?.target?.normalize("NFC")).toBe(target);
	});

	it("gives each tool its own verb and names the datasource", () => {
		expect(describeCall("search_datasource_kakao", { query: "a" }, deps)?.verb).toContain("KakaoTalk");
		const verbs = ["read", "bash", "edit", "write", "inspect_runtime_state", "manage_indexing", "web_search"].map(
			(name) => describeCall(name, {}, deps)?.verb,
		);
		expect(new Set(verbs).size).toBe(verbs.length);
		expect(verbs).not.toContain(undefined);
	});

	it.each([
		["inspect_document_versions", { path: "/home/me/work/docs/계약/a.md" }, "계약/a.md"],
		["scan_duplicate_documents", { path: "/home/me/work/docs" }, "docs"],
		["scan_duplicate_documents", {}, undefined],
		["workspace_tree", { path: "/data/계약서" }, "계약서"],
		[
			"convert_files",
			{ inputs: ["/home/me/work/docs/a.hwp", "/home/me/work/docs/b.hwp"], to: "pdf" },
			"a.hwp +1 → pdf",
		],
		["generate_image", { prompt: "a cat" }, "“a cat”"],
		["read_past_chat", { session: "s1" }, undefined],
		["finder_tags_search", { tags: ["빨강"] }, undefined],
		["finder_tags_assign", { paths: ["/home/me/work/docs/a.md"] }, "a.md"],
		["subagent", { agent: "reviewer", task: "계약 비교" }, "“계약 비교”"],
		["manage_automations", { action: "list" }, undefined],
		["load_datasource_skill", { name: "kakao" }, "“kakao”"],
	])("names %s %j in words", (name, args, target) => {
		const row = describeCall(name, args, deps);
		expect(row?.verb).toMatch(/^[A-Z][a-z]+( [a-z]+)*$/u);
		expect(row?.target).toBe(target);
		expect(describeResult(name, args, text("one\ntwo"), false, deps)?.summary).toBe("2 lines");
	});

	it("does not shorten a sibling that only shares a prefix", () => {
		expect(describeCall("read", { path: "/home/me/work2/a.md" }, deps)?.target).toBe("/home/me/work2/a.md");
		expect(describeCall("bash", { command: "ls /home/me/work/docs2" }, deps)?.target).toBe("ls docs2");
	});

	it("ignores tools it does not own", () => {
		for (const name of ["ask_user", "mcp__github__search", "something_else", "toString"]) {
			expect(describeCall(name, { query: "a" }, deps)).toBeUndefined();
			expect(describeResult(name, {}, text("a"), false, deps)).toBeUndefined();
		}
	});
});

describe("describeResult", () => {
	it("takes counts from the result", () => {
		const search = describeResult(
			"search_all_documents",
			{ query: "a" },
			{ ...text("rows"), details: { resultCount: 3, sources: ["/d/lease.md", "/kakao/1", "/kakao/2"] } },
			false,
			deps,
		);
		expect(search?.summary).toContain("3");
		expect(search?.summary).toContain("lease.md, KakaoTalk");
		expect(search?.summary?.match(/KakaoTalk/gu)).toHaveLength(1);
		const read = "[e1 | Parsed document: /a/b.pdf]\n하나\n둘\n\n[Showing lines 1-2 of 90. Use offset=3 to continue.]";
		expect(describeResult("read", {}, text(read), false, deps)?.summary).toMatch(/^2 /u);
		expect(describeResult("bash", {}, text("a\nb\nc\n"), false, deps)?.summary).toMatch(/^3 /u);
		expect(
			describeResult("edit", {}, { ...text("ok"), details: { diff: " 1 a\n+2 b\n+3 c\n-2 d" } }, false, deps)
				?.summary,
		).toBe("+2 -1");
		expect(describeResult("write", { content: "a\nb" }, text("ok"), false, deps)?.summary).toMatch(/^2 /u);
	});

	it("reads an empty search the same with and without a count", () => {
		const counted = { ...text("No results."), details: { resultCount: 0, sources: [] } };
		expect(describeResult("grep", {}, text("No matches found"), false, deps)?.summary).toBe(
			describeResult("search_all_documents", {}, counted, false, deps)?.summary,
		);
	});

	it("reports failures without an absolute path under a folder or cwd", () => {
		const row = describeResult(
			"edit",
			{ path: "/home/me/work/docs/a.md" },
			text("Could not edit /home/me/work/docs/a.md in /home/me/work\nmore"),
			true,
			deps,
		);
		expect(row?.failed).toBe(true);
		expect(row?.summary).not.toContain("/home/me/work");
		expect(row?.summary).not.toContain("more");
		const exit = describeResult("bash", {}, text("oops\n\nCommand exited with code 7"), true, deps);
		expect(exit).toMatchObject({ failed: true, summary: expect.stringContaining("7") });
		const web = { ...text("x"), details: { available: false, error: "offline" } };
		expect(describeResult("web_search", {}, web, false, deps)).toMatchObject({ failed: true });
	});

	it("reads a call skipped by a correction as skipped, not failed", () => {
		const skipped = { ...text("Skipped"), details: { method: "search_all_documents", skipped: "steer" } };
		expect(describeResult("search_all_documents", {}, skipped, false, deps)?.failed).toBe(false);
	});

	it("counts found files and folder entries", () => {
		expect(describeResult("find", {}, text("a.md\nb.md"), false, deps)?.summary).toMatch(/^2 /u);
		expect(describeResult("ls", {}, text("a/\nb.md\nc.md"), false, deps)?.summary).toMatch(/^3 /u);
		const none = describeResult("grep", {}, text("No matches found"), false, deps)?.summary;
		expect(describeResult("find", {}, text("No files found matching pattern"), false, deps)?.summary).toBe(none);
	});

	it("reads a call the user stopped as stopped, not failed", () => {
		expect(describeResult("read", {}, text("Operation aborted"), true, deps)?.failed).toBe(false);
		expect(describeResult("bash", {}, text("partial\n\nCommand aborted"), true, deps)?.failed).toBe(false);
		expect(describeResult("read", {}, text("Operation aborted by a lock"), true, deps)?.failed).toBe(true);
	});

	it("never throws on malformed input", () => {
		const values = [undefined, null, 3, "x", [], {}, { path: 3, offset: "a", query: {}, command: [], content: 1 }];
		const results = [
			...values,
			{ content: null },
			{ content: [null, 3, { type: "text" }], details: { sources: [3] } },
		];
		for (const name of ["read", "bash", "edit", "write", "search_all_documents", "manage_indexing", "web_search"]) {
			for (const args of values) {
				expect(() => describeCall(name, args, deps)).not.toThrow();
				for (const result of results) expect(() => describeResult(name, args, result, true, deps)).not.toThrow();
			}
		}
	});
});

const theme = {
	fg: (_t: string, value: string) => value,
	bg: (_t: string, value: string) => value,
	bold: (t: string) => t,
};

function resolver() {
	let resolve: ((name: string, next: () => ToolRenderers | undefined) => ToolRenderers | undefined) | undefined;
	registerToolRows({ registerToolRenderer: (fn: never) => (resolve = fn) } as unknown as ExtensionAPI, deps);
	return resolve as NonNullable<typeof resolve>;
}

function drawRaw(name: string, args: unknown, result: unknown, width: number, extra: object = {}): string[] {
	const renderers = resolver()(name, () => undefined) as ToolRenderers;
	const context = {
		args,
		state: {},
		isError: false,
		isPartial: false,
		expanded: false,
		durationMs: 200,
		outputPad: 1,
		executionStarted: true,
		argsComplete: true,
		...extra,
	};
	const call = renderers.renderCall?.(args as never, theme as never, context as never) as Component;
	const body = renderers.renderResult?.(
		result as never,
		{ expanded: context.expanded, isPartial: context.isPartial },
		theme as never,
		context as never,
	) as Component;
	return [...call.render(width), ...body.render(width)];
}

function draw(...input: Parameters<typeof drawRaw>): string[] {
	return drawRaw(...input).map((row) => stripTerminalSequences(row));
}

describe("registerToolRows", () => {
	const args = {
		path: "/home/me/work/docs/계약/용역계약_한빛_최종본.md",
		i: "지급 조건을 꼼꼼하게 읽어 보는 중입니다",
	};
	const output = text(`${"가나다라마바사 ".repeat(30)}\n둘째 줄`);

	it("delegates unknown and MCP tools", () => {
		const mine: ToolRenderers = {};
		for (const name of ["ask_user", "mcp__x__y", "nope"]) expect(resolver()(name, () => mine)).toBe(mine);
		expect(resolver()("read", () => mine)?.renderShell).toBe("self");
	});

	it.each([24, 40, 60, 110])("draws two rows collapsed at %i columns", (width) => {
		const rows = draw("read", args, output, width);
		expect(rows).toHaveLength(2);
		for (const row of rows) expect(visibleWidth(row)).toBeLessThanOrEqual(width);
		expect(rows[0]).toContain("●");
		expect(rows[1]).toContain("⎿");
	});

	it("drops the intent when fewer than 20 columns remain", () => {
		const short = { path: "a.md", i: "지급 조건 읽기" };
		const base = visibleWidth(draw("read", { path: "a.md" }, output, 110)[0]?.trimEnd() ?? "");
		expect(draw("read", short, output, base + 25)[0]).toContain("지급");
		expect(draw("read", short, output, base + 15)[0]).not.toContain("지급");
	});

	it("shows intent, time and the whole output when expanded", () => {
		const rows = draw("read", args, output, 60, { expanded: true });
		const joined = rows.join("\n");
		expect(joined).toContain("0.2s");
		expect(joined).toContain("꼼꼼하게");
		const unwrapped = rows.map((row) => row.trim()).join("");
		expect(unwrapped.match(/가나다라마바사/gu)?.length).toBe(30);
		for (const row of rows) expect(visibleWidth(row)).toBeLessThanOrEqual(60);
	});

	it("shows the diff of an edit when expanded", () => {
		const result = { ...text("ok"), details: { diff: "-1 old\n+1 new" } };
		expect(draw("edit", { path: "a.md" }, result, 60, { expanded: true }).join("\n")).toMatch(
			/-1 old[\s\S]*\+1 new/u,
		);
	});

	it("marks failures without relying on colour", () => {
		expect(draw("read", args, text("ENOENT: no such file"), 60, { isError: true })[1]).toContain("✗");
	});

	it("uses the next renderer when the arguments have an unexpected shape", () => {
		const fallback = { render: () => ["fallback"], invalidate: () => undefined };
		const renderers = resolver()("read", () => ({ renderCall: () => fallback })) as ToolRenderers;
		expect(renderers.renderCall?.(null as never, theme as never, { state: {} } as never)).toBe(fallback);
	});

	it("removes terminal control sequences from output", () => {
		const link = "\x1b]8;;https://evil.example\x07LINK\x1b]8;;\x07";
		const hostile = `a\x1b[2Jb\x07\tc\x9b2J\n${link}\n\x1b]52;c;ZXZpbA==\x07d\n\x1b]52;c;ZXZpbA==\ne\u202ef\u200b`;
		const rows = drawRaw("bash", { command: hostile }, text(hostile), 200, { expanded: true });
		expect(rows.filter((row) => /[\p{Cc}\u202e\u200b]/u.test(row))).toEqual([]);
		const output = rows.map((row) => row.trim());
		expect(output).toEqual(expect.arrayContaining(["LINK", "d", "ef"]));
	});

	it("removes terminal control sequences from paths, intents and failures", () => {
		const hostile = "a\x1b[2J\x1b]8;;x\x07b\x1b]52;c;x\x07\u202ec.md";
		const expanded = { expanded: true, isError: true };
		for (const [name, target] of [
			["read", { path: hostile, i: hostile }],
			["search_all_documents", { query: hostile, i: hostile }],
			["web_fetch", { url: `https://${hostile}` }],
		] as const)
			for (const extra of [expanded, { isError: true }])
				expect(drawRaw(name, target, text(hostile), 200, extra).join("")).not.toMatch(/[\p{Cc}\u202e]/u);
	});
});
