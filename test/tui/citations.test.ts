import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import {
	type ExtensionAPI,
	getMarkdownTheme,
	initTheme,
	type MarkdownTransformer,
} from "@earendil-works/pi-coding-agent";
import { Markdown, resetCapabilitiesCache, setCapabilities, stripTerminalSequences } from "@earendil-works/pi-tui";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { deriveResultsFromAnswer } from "../../src/agent/answer-citations.ts";
import { CitationNumbers } from "../../src/agent/citation-numbers.ts";
import { EvidenceLedger } from "../../src/agent/evidence-ledger.ts";
import { type CitationDeps, registerCitations, renderCitations } from "../../src/tui/citations.ts";

const sources: Record<string, string> = {
	e1: "/data/q3 (final).pdf",
	e2: "https://example.com/a?b=1",
	e3: "/kakao/room/chunks/9",
	e4: "/data/q3 (final).pdf",
};
const urls: Record<string, string> = {
	"/data/q3 (final).pdf": "file:///data/q3%20(final).pdf",
	"https://example.com/a?b=1": "https://example.com/a?b=1",
};

function deps(overrides: Partial<CitationDeps> = {}): CitationDeps {
	return {
		numbers: new CitationNumbers(),
		sourceOf: (id) => sources[id],
		isCitableFile: () => false,
		refOf: (source) => ({ kind: "file", title: source, ...(urls[source] ? { url: urls[source] } : {}) }),
		running: () => true,
		hyperlinks: () => false,
		...overrides,
	};
}

describe("renderCitations", () => {
	beforeEach(() => {
		initTheme("dark");
		setCapabilities({ images: null, trueColor: true, hyperlinks: true });
	});
	afterEach(() => resetCapabilitiesCache());

	it("numbers sources in marker order while streaming, one number per source", () => {
		expect(renderCitations("a [e2] b [e1] c [e3] d [e4].", deps())).toBe("a [1] b [2] c [3] d [2].");
	});

	it("continues after the numbers already given in the conversation", () => {
		const numbers = new CitationNumbers();
		numbers.numberFor("/earlier.txt");
		numbers.numberFor(sources.e3 as string);
		expect(renderCitations("[e1] [e3]", deps({ numbers }))).toBe("[3] [2]");
		expect(numbers.nextNumber).toBe(3);
	});

	it("shows the same numbers while streaming and after the answer is settled", () => {
		const ledger = new EvidenceLedger();
		const register = (source: string, content: string) => ledger.register({ method: "minsync", source, content });
		const [a, otherA] = [register("/a.txt", "one"), register("/a.txt", "two")];
		const [b, c] = [register("/b.txt", "three"), register("/c.txt", "four")];
		const text = `\`[${c}]\` x [${b}] y [${a}, ${otherA}] z [${b}][${b}] w [${c}, ${a}] v [${a}].`;
		const numbers = new CitationNumbers();
		const sourceOf = (id: string) => ledger.lookup(id, { allowLocalFiles: false })[0]?.source;
		const streaming = renderCitations(text, deps({ numbers, sourceOf }));
		const derived = deriveResultsFromAnswer(text, ledger, { allowLocalFiles: false, numbers });
		const settled = renderCitations(text, deps({ numbers, sourceOf, running: () => false }));
		expect(settled).toBe(streaming);
		expect(settled.slice(settled.indexOf(" x "))).toBe(
			derived.details.answer.slice(derived.details.answer.indexOf(" x ")),
		);
	});

	it("removes unknown and uncommitted markers only when idle", () => {
		const text = "see [e1] and [e9] and [4].";
		expect(renderCitations(text, deps())).toBe("see [1] and [e9] and [4].");
		expect(renderCitations(text, deps({ running: () => false }))).toBe("see and and.");
	});

	it("keeps a committed number written by the model out of the settled answer", () => {
		const numbers = new CitationNumbers();
		numbers.numberFor(sources.e1 as string);
		expect(renderCitations("x [e1] y [1].", deps({ numbers, running: () => false }))).toBe("x [1] y.");
	});

	it("leaves code untouched, open or closed", () => {
		const d = deps();
		expect(renderCitations("`x [e1]` ``a ` [e1]``", d)).toBe("`x [e1]` ``a ` [e1]``");
		expect(renderCitations("`[4]` `[e1](` `[e1]`(x)", d)).toBe("`[4]` `[e1](` `[e1]`(x)");
		expect(renderCitations("```\n[e1]<br>|\n```\nx [e1]", d)).toBe("```\n[e1]<br>|\n```\nx [1]");
		expect(renderCitations("~~~ts\n```\n[e1]", d)).toBe("~~~ts\n```\n[e1]");
		expect(renderCitations("a ` lone tick [e1]\n\nb ` other [e1]", d)).toBe("a ` lone tick [1]\n\nb ` other [1]");
	});

	it("numbers markers that stand alone in inline backticks", () => {
		for (const running of [true, false]) {
			const numbers = new CitationNumbers();
			for (const id of ["e1", "e2"]) numbers.numberFor(sources[id] as string);
			const d = deps({ numbers, running: () => running });
			expect(renderCitations("0.1%. `[e1]`", d)).toBe("0.1%. [1]");
			expect(renderCitations("a (`[e1][e2]`) b `` [e2] [e1] `` c `[e1, e2]`.", d)).toBe(
				"a ([1][2]) b [2] [1] c [1][2].",
			);
		}
		expect(renderCitations("x `[e9]`.", deps({ running: () => false }))).toBe("x.");
	});

	it("numbers a named file only when it may be cited", () => {
		const text = "a [file:/docs/open.md] b [file:/docs/private/x.md].";
		const isCitableFile = (path: string) => path === "/docs/open.md";
		const shown = renderCitations(text, deps({ isCitableFile }));
		expect(shown).toContain("a [1] b");
		expect(shown).not.toContain("[2]");
	});

	it("drops a source rejected in that answer even when it has a number", () => {
		const numbers = new CitationNumbers();
		for (const id of ["e1", "e2"]) numbers.numberFor(sources[id] as string);
		const text = "a [e1] b [e2] c [e1, e2].";
		const rejectedIn = (answer: string) => new Set(answer === text ? [sources.e1 as string] : []);
		for (const running of [true, false]) {
			const d = deps({ numbers, rejectedIn, running: () => running });
			expect(renderCitations(text, d)).toBe("a b [2] c [2].");
			expect(renderCitations("other [e1]", d)).toBe("other [1]");
		}
	});

	it("puts line breaks of table cells on one line and leaves other text alone", () => {
		expect(renderCitations("| a<br>b<br/>c |\n\nx<br>y", deps())).toBe("| a · b · c |\n\nx<br>y");
	});

	it("does not touch markdown links or image embeds", () => {
		const text = "[e1](http://x) ![p](</p/[e1].png>)";
		expect(renderCitations(text, deps({ hyperlinks: () => true }))).toBe(text);
	});

	it("leaves out a trailing list that only repeats where each marker points", () => {
		const text = "a [e2].\n\n[e2]: [file:/data/a.pdf]\n[e3]: /kakao/room\n";
		expect(renderCitations(text, deps())).toBe("a [1].\n\n[2]\\: /kakao/room\n");
		expect(renderCitations("[e1]: [file:/data/a.pdf]", deps())).toContain("[1]");
		const fenced = "a [e2]\n```\n[e2]: [file:/data/a.pdf]\n```";
		expect(renderCitations(fenced, deps())).toBe(fenced.replace("[e2]", "[1]"));
	});

	it("keeps a marker before a colon visible once it is rendered", () => {
		for (const hyperlinks of [false, true]) {
			const markdown = renderCitations("[e1]: https://x.example [e2][e3]", deps({ hyperlinks: () => hyperlinks }));
			const lines = new Markdown(markdown, 0, 0, getMarkdownTheme()).render(200).map(stripTerminalSequences);
			expect(lines.join("").trimEnd()).toMatch(/^\[1\]: .*\[2\]\[3\]$/u);
		}
	});
});

describe("citation links", () => {
	it("links a number to its source when the terminal supports it", () => {
		expect(renderCitations("Cap is 28% [e1].", deps({ hyperlinks: () => true }))).toBe(
			"Cap is 28% [[1](<file:///data/q3%20(final).pdf>)].",
		);
		expect(renderCitations("x [e2, e3]", deps({ hyperlinks: () => true }))).toBe(
			"x [[1](<https://example.com/a?b=1>)][2]",
		);
	});

	it("writes no URL without hyperlink support", () => {
		expect(renderCitations("a [e1] b [e2]", deps())).not.toMatch(/file:\/\/|https:/u);
	});

	it("numbers a real [file:] marker", () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-citation-"));
		try {
			const path = join(root, "[final] a.txt");
			writeFileSync(path, "x");
			const url = pathToFileURL(path).href;
			const out = renderCitations(
				`see [file:${path}] here`,
				deps({
					hyperlinks: () => true,
					isCitableFile: existsSync,
					refOf: () => ({ kind: "file", title: "a", url }),
				}),
			);
			expect(out).toBe(`see [[1](<${url}>)] here`);
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});
});

describe("registerCitations", () => {
	it("transforms assistant text only", () => {
		let transform: MarkdownTransformer | undefined;
		registerCitations(
			{ registerMarkdownTransformer: (t: MarkdownTransformer) => (transform = t) } as unknown as ExtensionAPI,
			deps(),
		);
		const run = (messageType: "user" | "assistant" | "assistant-thinking") =>
			transform?.("[e1]", { messageType, isStreaming: true, availableWidth: 80 });
		expect(run("assistant")).toBe("[1]");
		expect(run("user")).toBe("[e1]");
		expect(run("assistant-thinking")).toBe("[e1]");
	});

	it("draws no bidi override from an answer", () => {
		let transform: MarkdownTransformer | undefined;
		registerCitations(
			{ registerMarkdownTransformer: (t: MarkdownTransformer) => (transform = t) } as unknown as ExtensionAPI,
			deps(),
		);
		for (const messageType of ["assistant", "assistant-thinking"] as const)
			expect(transform?.("a\u202eb\u200b", { messageType, isStreaming: false, availableWidth: 80 })).toBe("ab");
	});
});
