import type { EntryRenderer, ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { describe, expect, it } from "vitest";
import { type AnswerSources, SOURCES_ENTRY } from "../../src/tui/contract.ts";
import {
	parseAnswerSources,
	registerSourcesBlock,
	renderSourcesBlock,
	SourcesStore,
} from "../../src/tui/sources-block.ts";
import { answer, overflowing, plain, refOf } from "./panel-harness.ts";

const entry = (data: unknown, customType: string = SOURCES_ENTRY) => ({ type: "custom", customType, data });
const block = (sources: AnswerSources, width = 80, expanded = false) =>
	renderSourcesBlock(sources, refOf, width, expanded, plain);

describe("renderSourcesBlock", () => {
	it("draws nothing when no source was checked", () => {
		expect(block(answer({ cited: [], checked: [] }))).toEqual([]);
	});

	it("counts cited and checked sources from the data", () => {
		const heading = block(answer())[0] ?? "";
		expect(heading.match(/\d+/gu)).toEqual(["2", "5", "14"]);
	});

	it("shows the numbers of the cited sources", () => {
		const cited = answer().cited.map((item, index) => ({ ...item, number: index === 0 ? 3 : 11 }));
		const numbers = block(answer({ cited })).flatMap((row) => row.match(/\[\d+\]/gu) ?? []);
		expect(numbers).toEqual(["[3]", "[11]"]);
	});

	it("keeps one tone for everything after the title", () => {
		const tagged = { ...plain, fg: (color: string, text: string) => `<${color}>${text}</>` };
		const lease = { kind: "file", title: "lease.md", detail: "finance" } as const;
		const rows = renderSourcesBlock(answer(), () => lease, 400, false, tagged);
		expect(rows[1]).toContain("<muted>finance</><dim> · </><muted>");
	});

	it("shows eight rows, then the number left out, and everything when expanded", () => {
		const cited = Array.from({ length: 11 }, (_, index) => ({
			number: index + 1,
			source: `/work/docs/${index}.md`,
			locations: [],
		}));
		const collapsed = block(answer({ cited }));
		expect(collapsed.filter((row) => /\[\d+\]/u.test(row))).toHaveLength(8);
		expect(collapsed.some((row) => /\+3\b/u.test(row))).toBe(true);
		expect(block(answer({ cited }), 80, true).filter((row) => /\[\d+\]/u.test(row))).toHaveLength(11);
	});

	it("lists the checked sources without numbers when nothing was cited", () => {
		const rows = block(answer({ cited: [] }));
		for (const name of ["a.txt", "b.txt", "c.txt"]) expect(rows.some((row) => row.includes(name))).toBe(true);
		expect(rows.some((row) => /\[\d+\]/u.test(row))).toBe(false);
	});

	it("adds excerpts and the checked list only when expanded", () => {
		expect(block(answer()).join("\n")).not.toContain("ANSWER-TWO");
		const expanded = block(answer(), 80, true).join("\n");
		expect(expanded).toContain("ANSWER-TWO");
		expect(expanded).toContain("b.txt");
	});

	it("reports removed citations only when there were some", () => {
		expect(block(answer({ removed: 7 })).some((row) => /\b7\b/u.test(row))).toBe(true);
		expect(block(answer()).length).toBe(block(answer({ removed: 7 })).length - 1);
	});

	it("reports unresolved citations apart from the removed ones", () => {
		const rowsWith = (overrides: Partial<AnswerSources>) =>
			block(answer(overrides)).filter((row) => /\b[67]\b/u.test(row));
		const [removed] = rowsWith({ removed: 7 });
		const [unresolved] = rowsWith({ unresolved: 7 });
		expect(removed).toBeDefined();
		expect(unresolved).toBeDefined();
		expect(unresolved).not.toBe(removed);
		expect(rowsWith({ removed: 7, unresolved: 6 })).toHaveLength(2);
	});

	it("reports unresolved citations when no source was checked", () => {
		expect(block(answer({ cited: [], checked: [], unresolved: 7 })).some((row) => /\b7\b/u.test(row))).toBe(true);
	});

	it.each([24, 40])("cuts no word of its messages at %i columns", (width) => {
		const sources = { cited: [], checked: [], removed: 1, unresolved: 2 };
		const words = (rows: readonly string[]) => rows.join(" ").split(/\s+/u).filter(Boolean);
		const rows = block(answer(sources), width);
		expect(overflowing(rows, width)).toEqual([]);
		expect(rows.join("")).not.toContain("…");
		expect(words(rows)).toEqual(words(block(answer(sources), 200)));
	});

	it("keeps the lines of an excerpt apart when expanded", () => {
		const cited = [{ number: 1, source: "/a.md", locations: [{ excerpt: "# HEAD\nfirst: 1\nsecond: 2" }] }];
		const rows = block(answer({ cited }), 80, true).map((row) => row.trim());
		expect(rows).toEqual(expect.arrayContaining(["HEAD", "first: 1", "second: 2"]));
	});

	it("stays within the width with Korean titles", () => {
		const cited = [
			{
				number: 12,
				source: "/work/아주 긴 이름을 가진 용역계약서 최종본 수정 완료.hwp",
				locations: [{ lineStart: 1, lineEnd: 900, section: "계약의 해지와 해제", excerpt: "가나다라".repeat(80) }],
			},
		];
		for (const width of [10, 23, 40, 60, 110])
			for (const expanded of [false, true])
				expect(overflowing(block(answer({ cited, removed: 2 }), width, expanded), width)).toEqual([]);
	});
});

describe("parseAnswerSources", () => {
	it("accepts what JSON storage returns", () => {
		expect(parseAnswerSources(JSON.parse(JSON.stringify(answer())))).toEqual(answer());
	});

	it("keeps the unresolved count and the rejected sources", () => {
		const sources = answer({ unresolved: 2, rejected: ["/work/docs/x.md"] });
		expect(parseAnswerSources(sources)).toEqual(sources);
		expect(parseAnswerSources({ ...sources, rejected: [1] })).toBeUndefined();
		expect(parseAnswerSources({ ...sources, unresolved: -1 })).toBeUndefined();
	});

	it("rejects malformed data", () => {
		for (const data of [
			undefined,
			null,
			3,
			{},
			{ ...answer(), cited: [{ number: "1" }] },
			{ ...answer(), checked: 1 },
		])
			expect(parseAnswerSources(data)).toBeUndefined();
	});
});

describe("SourcesStore", () => {
	it("restores valid entries in order and forgets the previous session", () => {
		const store = new SourcesStore();
		store.add(answer({ question: "old" }));
		store.restore([
			entry(answer({ question: "a" })),
			entry({ broken: true }),
			entry(answer({ question: "other" }), "another.type"),
			null,
			{ type: "message" },
			entry(answer({ question: "b" })),
		]);
		expect(store.all().map((item) => item.question)).toEqual(["a", "b"]);
		store.add(answer({ question: "c" }));
		expect(store.latest()?.question).toBe("c");
	});

	const said = (role: string, ...texts: string[]) => ({
		type: "message",
		message: { role, content: texts.map((text) => ({ type: "text", text })) },
	});
	const REJECTED = "/work/docs/거절.md";

	it("finds the sources rejected in one answer by its text", () => {
		const store = new SourcesStore();
		store.restore([
			said("user", "q"),
			said("assistant", "draft [e1]"),
			said("assistant", " first [e1] ", "second [e1]"),
			entry(answer({ rejected: [REJECTED.normalize("NFD"), "/work/docs/lease.md"] })),
			said("assistant", "later [e1]"),
		]);
		expect([...store.rejectedIn("first [e1]")]).toEqual([REJECTED.normalize("NFC")]);
		expect(store.rejectedIn("second [e1]").size).toBe(1);
		for (const text of ["draft [e1]", "later [e1]", "q"]) expect(store.rejectedIn(text).size).toBe(0);
	});

	it("does not tie sources to an answer of an earlier question", () => {
		const store = new SourcesStore();
		store.restore([said("assistant", "old [e1]"), said("user", "q"), entry(answer({ rejected: [REJECTED] }))]);
		expect(store.rejectedIn("old [e1]").size).toBe(0);
	});

	it("ties live sources to the last answer on the branch", () => {
		const store = new SourcesStore();
		store.add(answer({ rejected: [REJECTED] }), [said("user", "q"), said("assistant", "live [e1]")]);
		expect(store.rejectedIn("live [e1]").size).toBe(1);
		store.restore([]);
		expect(store.rejectedIn("live [e1]").size).toBe(0);
	});

	it("has no latest answer when empty", () => {
		expect(new SourcesStore().latest()).toBeUndefined();
	});
});

describe("registerSourcesBlock", () => {
	function register() {
		const store = new SourcesStore();
		const handlers = new Map<string, (event: unknown, ctx: unknown) => void>();
		let renderer: EntryRenderer | undefined;
		registerSourcesBlock(
			{
				on: (event: string, handler: (event: unknown, ctx: unknown) => void) => handlers.set(event, handler),
				registerEntryRenderer: (type: string, value: EntryRenderer) => {
					if (type === SOURCES_ENTRY) renderer = value;
				},
			} as unknown as ExtensionAPI,
			store,
			refOf,
		);
		const render = (data: unknown) => renderer?.(entry(data) as never, { expanded: false } as never, plain as never);
		return { store, handlers, render };
	}

	it("renders entries and skips malformed or empty ones", () => {
		const { render } = register();
		expect(render(answer())?.render(60).length).toBeGreaterThan(2);
		expect(render({ nope: 1 })).toBeUndefined();
		expect(render(answer({ cited: [], checked: [] }))).toBeUndefined();
	});

	it("restores the store from the current branch", () => {
		const { store, handlers } = register();
		const ctx = { sessionManager: { getBranch: () => [entry(answer({ question: "saved" }))] } };
		for (const event of ["session_start", "session_tree"]) {
			store.restore([]);
			handlers.get(event)?.({}, ctx);
			expect(store.latest()?.question).toBe("saved");
		}
	});
});
