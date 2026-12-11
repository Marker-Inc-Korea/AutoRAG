import { createHash } from "node:crypto";
import {
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	rmSync,
	statSync,
	utimesSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
	type ChangedSourceReader,
	type ChangedSourceReaderOptions,
	createChangedSourceReader,
	type IndexedSource,
} from "../../src/mirror/changed-source.ts";
import { loadMirrorIndex, syncParsedMirrors } from "../../src/mirror/index.ts";
import { createDefaultParserRegistry } from "../../src/parser/defaults.ts";
import { pageRange } from "../../src/parser/pages.ts";
import { ParserRegistry } from "../../src/parser/registry.ts";
import { normalizeMarkdown } from "../../src/parser/text.ts";
import { type ParseInput, type ParseOutput, Parser } from "../../src/parser/types.ts";
import {
	createDocxFixture,
	createEmlFixture,
	createHwpxFixture,
	createPptxFixture,
	createXlsxFixture,
} from "../fixtures/document-formats.ts";
import { createMultiPagePdfBuffer } from "../fixtures/minimal-pdf.ts";

class CountingParser extends Parser {
	readonly name = "csv";
	readonly extensions = [".csv"] as const;
	override readonly rereadable = true;
	calls = 0;
	onParse: (() => void) | undefined;

	async parse(input: ParseInput): Promise<ParseOutput> {
		this.calls += 1;
		this.onParse?.();
		return { markdown: `rows: ${Buffer.from(input.bytes).toString("utf8").trim()}` };
	}
}

class ModelBackedParser extends Parser {
	readonly name = "describe";
	readonly extensions = [".png"] as const;

	async parse(): Promise<ParseOutput> {
		throw new Error("a parser that is not rereadable must not run on the query path");
	}
}

let root: string;
let docs: string;
let clock: number;
const readers: ChangedSourceReader[] = [];

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-changed-source-test-"));
	docs = join(root, "docs");
	mkdirSync(docs, { recursive: true });
	clock = Date.now() - 60_000;
});

afterEach(() => {
	for (const reader of readers.splice(0)) reader.release();
	rmSync(root, { recursive: true, force: true });
});

function reader(options: ChangedSourceReaderOptions = {}): ChangedSourceReader {
	const created = createChangedSourceReader({ registry: createDefaultParserRegistry(), ...options });
	readers.push(created);
	return created;
}

function write(name: string, bytes: string | Uint8Array): string {
	const sourcePath = join(docs, name);
	writeFileSync(sourcePath, bytes);
	clock += 2_000;
	utimesSync(sourcePath, new Date(clock), new Date(clock));
	return sourcePath;
}

function indexed(name: string, parserName: string, extra: Partial<IndexedSource> = {}): IndexedSource {
	const sourcePath = join(docs, name);
	const info = statSync(sourcePath, { bigint: true });
	return {
		virtualPath: `/docs/${name}`,
		sourcePath,
		parserName,
		sourceMtimeNs: Number(info.mtimeNs),
		sourceSizeBytes: Number(info.size),
		...extra,
	};
}

async function mirrorText(name: string): Promise<string> {
	const parser = createDefaultParserRegistry().getForVirtualPath(`/docs/${name}`);
	if (parser === undefined) throw new Error(`no parser for ${name}`);
	const sourcePath = join(docs, name);
	const parsed = await parser.parse({
		virtualPath: `/docs/${name}`,
		sourcePath,
		bytes: readFileSync(sourcePath),
	});
	return normalizeMarkdown(parsed.markdown);
}

function treeDigest(directory: string): string {
	const hash = createHash("sha256");
	const walk = (current: string): void => {
		for (const entry of readdirSync(current, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
			const path = join(current, entry.name);
			if (entry.isDirectory()) walk(path);
			else hash.update(path).update(readFileSync(path));
		}
	};
	walk(directory);
	return hash.digest("hex");
}

async function currentMarkdown(source: ChangedSourceReader, entry: IndexedSource): Promise<string> {
	const current = await source.current(entry);
	if (current.state !== "current") throw new Error(`expected current text, got ${JSON.stringify(current)}`);
	return current.markdown;
}

describe("createChangedSourceReader", () => {
	describe("changed", () => {
		it("is false while size and mtime match the index record", () => {
			write("plan.md", "# Plan\n");

			expect(reader().changed(indexed("plan.md", "plain-text"))).toBe(false);
		});

		it("is true when the source was edited after the last refresh", () => {
			write("plan.md", "# Plan\n- Launch date is December 23.\n");
			const entry = indexed("plan.md", "plain-text");
			write("plan.md", "# Plan\n- Launch date is December 30.\n");

			expect(reader().changed(entry)).toBe(true);
		});

		it("is true when only the size differs and mtime was restored", () => {
			const sourcePath = write("plan.md", "# Plan\n");
			const entry = indexed("plan.md", "plain-text");
			const before = statSync(sourcePath);
			writeFileSync(sourcePath, "# Plan\n- more\n");
			utimesSync(sourcePath, before.atime, before.mtime);

			expect(reader().changed(entry)).toBe(true);
		});
	});

	describe("current", () => {
		it("does not report parser-changed right after a refresh with the same options", async () => {
			write("plan.md", "# Plan\n- Launch date is December 23.\n");
			write("staff.csv", "name,team\nKim,Sales\n");
			await syncParsedMirrors({ root, searchPaths: [docs], parserOptions: {} });
			const entries = loadMirrorIndex(root).entries;
			const plan = entries["/docs/plan.md"];
			const staff = entries["/docs/staff.csv"];
			if (plan === undefined || staff === undefined) throw new Error("refresh did not index the fixtures");
			expect(plan.parserFingerprint).toBeDefined();
			write("plan.md", "# Plan\n- Launch date is December 30.\n");
			write("staff.csv", "name,team\nKim,Support\n");
			const source = createChangedSourceReader({ parserOptions: {} });
			readers.push(source);

			const [planNow, staffNow] = await Promise.all([source.current(plan), source.current(staff)]);

			expect(planNow.state).toBe("current");
			expect(staffNow.state).toBe("current");
			expect(planNow.state === "current" ? planNow.markdown : "").toContain("December 30");
			expect(staffNow.state === "current" ? staffNow.markdown : "").toContain("Support");
		});

		it("returns the text refresh would write for an edited plain-text source", async () => {
			write("plan.md", "# Plan\n- Launch date is December 23.\n");
			const entry = indexed("plan.md", "plain-text");
			write("plan.md", "\uFEFF# Plan\n- Launch date is December 30.\n");

			const current = await reader().current(entry);

			expect(current).toMatchObject({ state: "current", markdown: await mirrorText("plan.md") });
			expect(current.state === "current" ? current.lines[1] : "").toBe("- Launch date is December 30.");
		});

		it("re-parses an edited PDF, DOCX, HWPX, XLSX, CSV, PPTX and EML with the parser recorded in the index", async () => {
			const fixtures: readonly [string, string, (text: string) => Promise<Uint8Array> | Uint8Array][] = [
				["policy.pdf", "kordoc", (text) => createMultiPagePdfBuffer([["Refund policy"], [text]])],
				["sla.docx", "kordoc", createDocxFixture],
				["notice.hwpx", "kordoc", createHwpxFixture],
				["budget.xlsx", "spreadsheet", createXlsxFixture],
				["staff.csv", "csv", (text) => Buffer.from(`name,note\nKim,${text}\n`)],
				["kickoff.pptx", "pptx", createPptxFixture],
				["mail.eml", "eml", createEmlFixture],
			];
			const source = reader();
			for (const [name, parserName, build] of fixtures) {
				write(name, await build("Approval code ALPHA-1111"));
				const entry = indexed(name, parserName);
				write(name, await build("Approval code OMEGA-9999"));

				const markdown = await currentMarkdown(source, entry);

				expect(markdown, name).toContain("OMEGA-9999");
				expect(markdown, name).not.toContain("ALPHA-1111");
				expect(markdown, name).toBe(await mirrorText(name));
			}
		});

		it("keeps the mirror when the recorded parser version differs", async () => {
			write("staff.csv", "name\nKim\n");
			const entry = indexed("staff.csv", "csv", { parserVersion: "0-older" });
			write("staff.csv", "name\nLee\n");

			expect(await reader().current(entry)).toEqual({ state: "kept", reason: "parser-changed" });
		});

		it("keeps the mirror when the parser options fingerprint differs", async () => {
			write("staff.csv", "name\nKim\n");
			const entry = indexed("staff.csv", "csv", { parserFingerprint: "recorded-with-other-options" });
			write("staff.csv", "name\nLee\n");

			expect(await reader().current(entry)).toEqual({ state: "kept", reason: "parser-changed" });
		});

		it("keeps the mirror when the source was indexed by a different parser", async () => {
			write("plan.md", "# Plan\n");
			const entry = indexed("plan.md", "kordoc");
			write("plan.md", "# Plan 2\n");

			expect(await reader().current(entry)).toEqual({ state: "kept", reason: "parser-changed" });
		});

		it("keeps the mirror for a parser that is not rereadable without running it", async () => {
			write("photo.png", "not really an image");
			const entry = indexed("photo.png", "describe");
			write("photo.png", "edited");
			const source = reader({ registry: new ParserRegistry([new ModelBackedParser()]) });

			expect(await source.current(entry)).toEqual({ state: "kept", reason: "not-rereadable" });
		});

		it("keeps the mirror for scanned documents while OCR is enabled", async () => {
			write("scan.pdf", createMultiPagePdfBuffer([["Scanned"]]));
			const entry = indexed("scan.pdf", "kordoc");
			write("scan.pdf", createMultiPagePdfBuffer([["Scanned again"]]));
			const source = reader({ registry: createDefaultParserRegistry({ ocr: { enabled: true } }) });

			expect(await source.current(entry)).toEqual({ state: "kept", reason: "not-rereadable" });
		});

		it("keeps the mirror for a source under a cloud root", async () => {
			write("plan.md", "# Plan\n");
			const entry = indexed("plan.md", "plain-text");
			write("plan.md", "# Plan 2\n");
			const source = reader({
				cloudRoots: async () => [{ path: docs, provider: "icloud", kind: "file-provider" }],
			});

			expect(await source.current(entry)).toEqual({ state: "kept", reason: "cloud-source" });
		});

		it("keeps the mirror for a source above maxSourceBytes without parsing it", async () => {
			write("table.csv", "a\n");
			const entry = indexed("table.csv", "csv");
			write("table.csv", "a,b,c,d,e,f\n");
			const parser = new CountingParser();
			const source = reader({ registry: new ParserRegistry([parser]), maxSourceBytes: 4 });

			expect(await source.current(entry)).toEqual({ state: "kept", reason: "source-too-large" });
			expect(parser.calls).toBe(0);
		});

		it("reports source-changed when the file changes again during the parse", async () => {
			write("table.csv", "a\n");
			const entry = indexed("table.csv", "csv");
			write("table.csv", "a,b\n");
			const parser = new CountingParser();
			parser.onParse = () => write("table.csv", "a,b,c\n");
			const source = reader({ registry: new ParserRegistry([parser]) });

			expect(await source.current(entry)).toEqual({ state: "kept", reason: "source-changed" });
		});

		it("reports the parser's own error text when the parse fails", async () => {
			write("table.csv", "a\n");
			const entry = indexed("table.csv", "csv");
			write("table.csv", "a,b\n");
			const parser = new CountingParser();
			parser.onParse = () => {
				throw new Error("worker exceeded 120000ms");
			};
			const source = reader({ registry: new ParserRegistry([parser]) });

			expect(await source.current(entry)).toEqual({
				state: "kept",
				reason: "parser-failed",
				error: "worker exceeded 120000ms",
			});
		});

		it("reports missing when the source was deleted", async () => {
			write("plan.md", "# Plan\n");
			const entry = indexed("plan.md", "plain-text");
			rmSync(join(docs, "plan.md"));

			expect(await reader().current(entry)).toEqual({ state: "missing" });
		});

		it("reports unchanged when the file still matches the index record", async () => {
			write("plan.md", "# Plan\n");

			expect(await reader().current(indexed("plan.md", "plain-text"))).toEqual({ state: "unchanged" });
		});

		it("parses a source once when several callers ask for the same file version", async () => {
			write("table.csv", "a\n");
			const entry = indexed("table.csv", "csv");
			write("table.csv", "a,b\n");
			const parser = new CountingParser();
			const source = reader({ registry: new ParserRegistry([parser]) });

			const [first, second] = await Promise.all([source.current(entry), source.current(entry)]);
			await source.current(entry);

			expect(first).toMatchObject({ state: "current", markdown: "rows: a,b" });
			expect(second).toBe(first);
			expect(parser.calls).toBe(1);
		});

		it("parses again after release() and after the file changes once more", async () => {
			write("table.csv", "a\n");
			const entry = indexed("table.csv", "csv");
			write("table.csv", "a,b\n");
			const parser = new CountingParser();
			const source = reader({ registry: new ParserRegistry([parser]) });

			await source.current(entry);
			source.release();
			await source.current(entry);
			write("table.csv", "a,b,c\n");
			const latest = await source.current(entry);

			expect(parser.calls).toBe(3);
			expect(latest).toMatchObject({ state: "current", markdown: "rows: a,b,c" });
		});

		it("parses again for the next caller after an aborted parse", async () => {
			write("table.csv", "a\n");
			const entry = indexed("table.csv", "csv");
			write("table.csv", "a,b\n");
			const parser = new CountingParser();
			const controller = new AbortController();
			parser.onParse = () => {
				controller.abort();
				throw new Error("aborted");
			};
			const source = reader({ registry: new ParserRegistry([parser]) });

			await expect(source.current(entry, controller.signal)).rejects.toBeInstanceOf(Error);
			parser.onParse = undefined;
			const next = await source.current(entry);

			expect(next).toMatchObject({ state: "current", markdown: "rows: a,b" });
			expect(parser.calls).toBe(2);
		});

		it("does not run a failing parse again for the same file version", async () => {
			write("table.csv", "a\n");
			const entry = indexed("table.csv", "csv");
			write("table.csv", "a,b\n");
			const parser = new CountingParser();
			parser.onParse = () => {
				throw new Error("worker exceeded 120000ms");
			};
			const source = reader({ registry: new ParserRegistry([parser]) });

			const first = await source.current(entry);
			const second = await source.current(entry);

			expect(first).toMatchObject({ state: "kept", reason: "parser-failed" });
			expect(second).toEqual(first);
			expect(parser.calls).toBe(1);
		});

		it("writes nothing under .autorag", async () => {
			write("plan.md", "# Plan\n- Launch date is December 23.\n");
			write("staff.csv", "name,team\nKim,Sales\n");
			await syncParsedMirrors({ root, searchPaths: [docs], registry: createDefaultParserRegistry() });
			const entries = loadMirrorIndex(root).entries;
			const before = treeDigest(join(root, ".autorag"));
			write("plan.md", "# Plan\n- Launch date is December 30.\n");
			write("staff.csv", "name,team\nKim,Support\n");
			const source = reader();

			for (const entry of Object.values(entries)) {
				await source.passage(entry, { content: "- Launch date is December 23." });
			}

			expect(treeDigest(join(root, ".autorag"))).toBe(before);
		});
	});

	describe("passage", () => {
		const plan = [
			"# Launch plan",
			"- Launch date is December 23.",
			"- Owner: Kim",
			"",
			"## Notes",
			"- Budget 120",
		].join("\n");

		async function relocate(name: string, parserName: string, before: string, after: string, content: string) {
			write(name, before);
			const entry = indexed(name, parserName);
			const indexedText = await mirrorText(name);
			write(name, after);
			return reader().passage(entry, { content, indexedText });
		}

		it("returns the edited value with the new parsed line range", async () => {
			const reread = await relocate(
				"plan.md",
				"plain-text",
				plan,
				`# Changelog\n\n${plan.replace("December 23", "December 30")}`,
				"# Launch plan\n- Launch date is December 23.\n- Owner: Kim",
			);

			expect(reread).toMatchObject({
				outcome: "reread",
				content: "# Launch plan\n- Launch date is December 30.\n- Owner: Kim",
				startLine: 3,
				endLine: 5,
			});
		});

		it("returns unchanged content with shifted line numbers when lines were inserted above", async () => {
			const reread = await relocate(
				"plan.md",
				"plain-text",
				plan,
				`# Changelog\n- edited elsewhere\n\n${plan}`,
				"## Notes\n- Budget 120",
			);

			expect(reread).toMatchObject({
				outcome: "unchanged",
				content: "## Notes\n- Budget 120",
				startLine: 8,
				endLine: 9,
			});
		});

		it("follows a passage that moved to another place in the file", async () => {
			const reread = await relocate(
				"plan.md",
				"plain-text",
				plan,
				["## Notes", "- Budget 120", "", "# Launch plan", "- Launch date is December 23."].join("\n"),
				"## Notes\n- Budget 120",
			);

			expect(reread).toMatchObject({ outcome: "unchanged", startLine: 1, endLine: 2 });
		});

		it("reports removed when the passage no longer exists", async () => {
			const reread = await relocate(
				"plan.md",
				"plain-text",
				plan,
				["# Launch plan", "- Launch date is December 23.", "- Owner: Kim"].join("\n"),
				"## Notes\n- Budget 120",
			);

			expect(reread).toEqual({ outcome: "removed" });
		});

		it("re-reads each anchored row of a passage the index cut out of a table", async () => {
			const table = ["| name | price |", "| --- | --- |", "| apple | 100 |", "| pear | 200 |", "| plum | 300 |"];
			const reread = await relocate(
				"prices.md",
				"plain-text",
				table.join("\n"),
				table.join("\n").replace("| 200 |", "| 250 |"),
				"| name | price |\n| pear | 200 |",
			);

			expect(reread).toMatchObject({
				outcome: "reread",
				content: "| name | price |\n| pear | 250 |",
				startLine: 1,
				endLine: 4,
			});
		});

		it("returns the whole current text of a file rewritten without a shared line", async () => {
			const reread = await relocate(
				"door.txt",
				"plain-text",
				"Door code is 4821.\n",
				"Door code changed to 7755 on December 10.\n",
				"Door code is 4821.",
			);

			expect(reread).toMatchObject({
				outcome: "reread",
				content: "Door code changed to 7755 on December 10.",
				startLine: 1,
				endLine: 1,
			});
		});

		it("reports unlocated when the passage cannot be anchored at both ends", async () => {
			write("router.md", "# Router\n- name: home-6G");
			const entry = indexed("router.md", "plain-text");
			write("router.md", "# Router\n- name: home-7G");

			const reread = await reader().passage(entry, {
				content: "# Router\n- name: home-5G",
				indexedText: "# Router\n- name: office",
			});

			expect(reread).toEqual({ outcome: "kept", reason: "unlocated" });
		});

		it("reports unlocated when the changed part of the file is too large to align", async () => {
			const before = Array.from({ length: 2_100 }, (_, index) => `- before ${index}`);
			const after = Array.from({ length: 2_100 }, (_, index) => `- after ${index}`);
			write("ledger.md", ["# Ledger", ...before, "## End"].join("\n"));
			const entry = indexed("ledger.md", "plain-text");
			write("ledger.md", ["# Ledger", ...after, "## End"].join("\n"));

			const reread = await reader().passage(entry, {
				content: "- before 1000\n- before 1001",
				indexedText: ["# Ledger", ...before, "## End"].join("\n"),
			});

			expect(reread).toEqual({ outcome: "kept", reason: "unlocated" });
		});

		it("keeps a spreadsheet row hit to one row when a row is inserted above it", async () => {
			const rows = Array.from({ length: 30 }, (_, row) => `Staff ${row + 1},Team ${(row % 4) + 1},10${row}`);
			const before = ["name,team,extension", ...rows].join("\n");
			const after = ["name,team,extension", "New hire,Team 9,999", ...rows].join("\n");
			write("staff.csv", before);
			const entry = indexed("staff.csv", "csv");
			const indexedText = await mirrorText("staff.csv");
			const wanted = indexedText
				.split("\n")
				.find((line) => line.includes("Staff 20,") || line.includes("Staff 20 "));
			const content = wanted ?? indexedText.split("\n").find((line) => line.includes("Staff 20")) ?? "";
			write("staff.csv", after);

			const reread = await reader().passage(entry, { content, indexedText });

			expect(content).toContain("Staff 20");
			expect(reread.outcome).toBe("reread");
			if (reread.outcome !== "reread") return;
			expect(reread.startLine).toBe(reread.endLine);
			expect(reread.content.split("\n")).toHaveLength(1);
			expect(reread.content).toContain("Staff 20");
			expect(reread.content).not.toContain("Staff 19");
			expect(reread.content).not.toBe(content);
		});

		it("returns only the matching span of a long single-line table row", async () => {
			const cells = Array.from({ length: 60 }, (_, cell) => `cell ${cell + 1} holds value ${1000 + cell}`);
			const before = `# Table\n${cells.join(" | ")}\n`;
			const after = before.replace("value 1030", "value 7755");
			const content = cells.slice(28, 33).join(" | ");

			const reread = await relocate("table.md", "plain-text", before, after, content);

			expect(reread.outcome).toBe("reread");
			if (reread.outcome !== "reread") return;
			expect(reread.content).toBe(content.replace("value 1030", "value 7755"));
			expect(reread.startLine).toBe(2);
			expect(reread.endLine).toBe(2);
		});

		it("returns the unchanged span of a long line with the lines above it shifted", async () => {
			const cells = Array.from({ length: 60 }, (_, cell) => `cell ${cell + 1} holds value ${1000 + cell}`);
			const before = `# Table\n${cells.join(" | ")}\n`;
			const content = cells.slice(10, 14).join(" | ");

			const reread = await relocate("table.md", "plain-text", before, `# Notice\n\n${before}`, content);

			expect(reread).toMatchObject({ outcome: "unchanged", content, startLine: 4, endLine: 4 });
		});

		it("returns the current pages with the range so the page can be recomputed when earlier pages grew", async () => {
			write(
				"policy.pdf",
				createMultiPagePdfBuffer([["Refund Policy Overview"], ["Exception Code REF-7721-DIRECTOR"]]),
			);
			const entry = indexed("policy.pdf", "kordoc");
			const indexedText = await mirrorText("policy.pdf");
			write(
				"policy.pdf",
				createMultiPagePdfBuffer([
					["Refund Policy Overview"],
					["Notice added in December"],
					["Exception Code REF-7721-DIRECTOR"],
				]),
			);
			const content = indexedText.split("\n").find((line) => line.includes("REF-7721-DIRECTOR")) ?? "";

			const reread = await reader().passage(entry, { content, indexedText });

			expect(reread.outcome).toBe("unchanged");
			if (reread.outcome !== "unchanged") return;
			expect(reread.source.pages?.mode).toBe("layout");
			expect(reread.source.pages && pageRange(reread.source.pages, reread.startLine, reread.endLine)).toEqual({
				pageStart: 3,
				pageEnd: 3,
			});
		});

		it("passes the reader's reason through when the source cannot be re-read", async () => {
			write("plan.md", "# Plan\n");
			const entry = indexed("plan.md", "plain-text", { parserVersion: "0-older" });
			write("plan.md", "# Plan 2\n");

			expect(await reader().passage(entry, { content: "# Plan" })).toEqual({
				outcome: "kept",
				reason: "parser-changed",
			});
		});
	});
});
