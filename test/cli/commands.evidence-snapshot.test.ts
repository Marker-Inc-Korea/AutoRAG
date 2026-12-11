import { spawnSync } from "node:child_process";
import {
	existsSync,
	mkdirSync,
	mkdtempSync,
	readFileSync,
	realpathSync,
	rmSync,
	symlinkSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import type { AssistantMessage } from "@earendil-works/pi-ai";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { type EvidenceSnapshotTools, runEvidence } from "../../src/cli/commands/evidence.ts";
import type { CommandContext } from "../../src/cli/commands/types.ts";
import { main, parseArgs } from "../../src/cli/index.ts";
import type { PageWordsResult } from "../../src/parser/cell-words.ts";
import { MONTHS_UNDER_YEARS, onePagePdf } from "../fixtures/table-words.ts";

const VISION_MODEL = {
	provider: "example",
	id: "vision-1",
	baseUrl: "http://127.0.0.1:9/v1",
	apiKeyEnv: "EXAMPLE_VISION_KEY",
};
const CHUNK = { stableEvidenceId: "minsync:chunk-7", method: "minsync", source: "/docs/report.pdf" };
const ANSWER = { found: true, value: "63.4", identifiers: ["첫째아"], periods: ["2026년 9월"] };

let root: string;
let configPath: string;
let output: string;

function png(widthPx: number, heightPx: number): Uint8Array {
	const bytes = new Uint8Array(24);
	bytes.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, 0x49, 0x48, 0x44, 0x52]);
	new DataView(bytes.buffer).setUint32(16, widthPx);
	new DataView(bytes.buffer).setUint32(20, heightPx);
	return bytes;
}

function writeConfig(visualParse?: object, searchPath = join(root, "docs")): void {
	writeFileSync(
		configPath,
		JSON.stringify({
			searchPaths: [searchPath],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { autoInstall: false },
			...(visualParse !== undefined ? { visualParse } : {}),
		}),
	);
}

function writeSession(query: string, pages: readonly (number | number[])[] = [7], ...sources: string[]): void {
	const chunks = pages
		.map((span) => [span].flat())
		.map(([page, pageEnd = page], index) => ({
			...CHUNK,
			source: sources[index] ?? sources[0] ?? CHUNK.source,
			stableEvidenceId: `minsync:chunk-${page}${index > 0 ? `-${index}` : ""}`,
			content: "출산 순위별 구성비",
			excerptHash: "hash",
			firstSeenAt: 1,
			lastSeenAt: 1,
			pageStart: page,
			pageEnd,
		}));
	writeFileSync(
		join(root, "memory.json"),
		JSON.stringify({
			version: 5,
			curatedResults: [
				{
					resultId: "session-1:1",
					sessionId: "session-1",
					number: 1,
					query,
					title: "출산 순위별 구성비",
					summary: "summary",
					resultHash: "hash",
					evidenceIds: chunks.map((chunk) => chunk.stableEvidenceId),
					createdAt: 1,
				},
			],
			evidenceChunks: chunks,
			judgedEvidence: [],
			insights: [],
			pendingInsightEntries: [],
			warnings: [],
		}),
	);
}

function fakeTools(
	overrides: {
		words?: PageWordsResult;
		raster?: Uint8Array;
		answer?: object;
		blank?: number[];
		failOn?: number;
		relabelled?: number;
	} = {},
): EvidenceSnapshotTools & { readonly modelCalls: string[] } {
	const modelCalls: string[] = [];
	return {
		modelCalls,
		readWords: async (_pdfPath, page) => {
			if (overrides.blank?.includes(page)) return { ok: false, diagnostic: "no-text-layer" };
			const relabel = (text: string) => (page === overrides.relabelled && text === "첫째아" ? "첫째아(%)" : text);
			const words = MONTHS_UNDER_YEARS.words.map((word) => ({ ...word, text: relabel(word.text) }));
			return overrides.words ?? { ok: true, page: { ...MONTHS_UNDER_YEARS, words } };
		},
		renderer: {
			fingerprint: "fake",
			supports: () => true,
			renderPages: async ({ pageNumbers = [] }) =>
				pageNumbers.map((page) => ({
					page,
					data: overrides.raster ?? png(1190, 1684),
					mimeType: "image/png" as const,
					sha256: "",
				})),
		},
		complete: async (model): Promise<AssistantMessage> => {
			modelCalls.push(`${model.provider}/${model.id}`);
			if (modelCalls.length === overrides.failOn) throw new Error("Request aborted");
			return {
				role: "assistant",
				content: [{ type: "text", text: JSON.stringify(overrides.answer ?? ANSWER) }],
				api: model.api,
				provider: model.provider,
				model: model.id,
				usage: {
					input: 0,
					output: 0,
					cacheRead: 0,
					cacheWrite: 0,
					totalTokens: 0,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
				},
				stopReason: "stop",
				timestamp: 0,
			};
		},
	};
}

async function run(tools: Partial<EvidenceSnapshotTools>, flags: Record<string, string | boolean> = {}) {
	const stdout: string[] = [];
	const ctx: CommandContext = {
		positionals: ["session-1"],
		flags: { config: configPath, snapshot: true, output, ...flags },
		json: true,
		debug: false,
		cwd: root,
		stdout: (line) => stdout.push(line),
		stderr: (line) => stdout.push(line),
	};
	const code = await runEvidence(ctx, tools);
	return { code, view: JSON.parse(stdout.join("\n")) };
}

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-evidence-snapshot-"));
	configPath = join(root, "config.json");
	output = join(root, "cell.svg");
	mkdirSync(join(root, "docs"));
	writeFileSync(join(root, "docs", "report.pdf"), "%PDF-1.4");
	writeConfig({ extractor: { kind: "vlm", model: VISION_MODEL } });
	writeSession("2026년 9월 첫째아 구성비는?");
	vi.stubEnv("AUTORAG_AUTH_MODE", "environment");
	vi.stubEnv("EXAMPLE_VISION_KEY", "configured-key");
});

afterEach(() => {
	vi.unstubAllEnvs();
	rmSync(root, { recursive: true, force: true });
});

describe("autorag evidence --snapshot", () => {
	it("writes the verified cell and reports its region next to the unchanged evidence", async () => {
		const tools = fakeTools();
		const { code, view } = await run(tools);
		expect(code).toBe(0);
		expect(view.results[0].chunks[0]).toMatchObject({ ...CHUNK, stableEvidenceId: "minsync:chunk-7", pageStart: 7 });
		expect(view.snapshot).toEqual({
			status: "written",
			path: output,
			region: { page: 7, kind: "table-cell", boxPerMille: [768, 144, 812, 163] },
			value: "63.4",
			rowLabel: "첫째아",
			columnLabel: "2026년p 9월",
		});
		expect(tools.modelCalls).toEqual(["example/vision-1"]);
		const svg = readFileSync(output, "utf8");
		expect(svg).toContain('<rect x="914.0" y="242.0" width="52.0" height="32.0"');
		expect(svg).not.toContain(CHUNK.source);
		expect(svg).not.toContain("textLength");
	});

	it("maps a rotated page through its displayed size", async () => {
		const { view } = await run(fakeTools({ raster: png(1684, 1190) }));
		expect(view.snapshot.region).toEqual({ page: 7, kind: "table-cell", boxPerMille: [543, 203, 574, 230] });
		expect(readFileSync(output, "utf8")).toContain('<rect x="914.0" y="242.0" width="52.0" height="32.0"');
	});

	it.each([
		["pdftotext-unavailable", { words: { ok: false, diagnostic: "pdftotext-unavailable" } }, 0],
		["no-text-layer", { words: { ok: false, diagnostic: "no-text-layer" } }, 0],
		["geometry-mismatch", { words: { ok: false, diagnostic: "geometry-mismatch" } }, 0],
		["geometry-mismatch", { raster: png(1000, 1000) }, 0],
		["model-abstained", { answer: { found: false, value: null, identifiers: [], periods: [] } }, 1],
		["model-answer-unreadable", { answer: { found: true, value: 63.4 } }, 1],
		["cell-unverified", { answer: { ...ANSWER, value: "99.9" } }, 1],
	] as const)("keeps the evidence and writes nothing on %s", async (reason, overrides, modelCalls) => {
		const tools = fakeTools(overrides);
		const { code, view } = await run(tools);
		expect(code).toBe(0);
		expect(view.results[0].chunks[0]).toMatchObject(CHUNK);
		expect(view.snapshot).toMatchObject({ status: "skipped", reason });
		expect(tools.modelCalls).toHaveLength(modelCalls);
		expect(existsSync(output)).toBe(false);
	});

	it("reports the value as the page prints it, not as the model wrote it", async () => {
		const { view } = await run(fakeTools({ answer: { ...ANSWER, value: "63.4%" } }));
		expect(view.snapshot).toMatchObject({ status: "written", value: "63.4" });
	});

	it("refuses a cell from another year than the saved query asks for", async () => {
		writeSession("2025년 9월 첫째아 구성비는?");
		const { view } = await run(fakeTools());
		expect(view.snapshot).toMatchObject({ status: "skipped", reason: "cell-unverified" });
		expect(existsSync(output)).toBe(false);
	});

	it("replaces an existing file only with --force", async () => {
		writeFileSync(output, "earlier");
		const kept = await run(fakeTools());
		expect(kept.view.snapshot).toEqual({ status: "skipped", reason: "output-exists", detail: output });
		expect(readFileSync(output, "utf8")).toBe("earlier");
		const replaced = await run(fakeTools(), { force: true });
		expect(replaced.view.snapshot.status).toBe("written");
		expect(readFileSync(output, "utf8").startsWith("<svg")).toBe(true);
	});

	it("opens the written snapshot only with --open, and nothing when no snapshot was written", async () => {
		const opened: string[] = [];
		const open = (url: string) => void opened.push(url);
		await run({ ...fakeTools(), open }, { open: true });
		expect(opened).toEqual([pathToFileURL(output).href]);
		await run({ ...fakeTools(), open }, { force: true });
		await run({ ...fakeTools({ answer: { ...ANSWER, value: "99.9" } }), open }, { open: true, force: true });
		expect(opened).toHaveLength(1);
	});

	it("tries each cited page and writes the one that verifies, without a model call for a page without words", async () => {
		writeSession("2026년 9월 첫째아 구성비는?", [[6, 7]]);
		const tools = fakeTools({ blank: [6] });
		const { view } = await run(tools);
		expect(view.snapshot).toMatchObject({ status: "written", region: { page: 7 } });
		expect(tools.modelCalls).toHaveLength(1);
	});

	it.each([
		["two pages that verify cells under different labels", [7, 8, 9], { relabelled: 8 }, "ambiguous-citation"],
		["more pages than it will try", [[5, 8]], {}, "ambiguous-citation"],
		["pages that all fail", [6, 7], { blank: [6, 7] }, "no-text-layer"],
		["a verified page beside one it could not ask about", [7, 8], { failOn: 2 }, "model-call-failed"],
	])("does not guess on %s", async (_why, pages, overrides, reason) => {
		writeSession("2026년 9월 첫째아 구성비는?", pages);
		expect((await run(fakeTools(overrides))).view.snapshot).toMatchObject({ status: "skipped", reason });
		expect(existsSync(output)).toBe(false);
	});

	it("fits a caption that is wider than the table into its width", async () => {
		const long = "첫째아".repeat(30);
		const words = MONTHS_UNDER_YEARS.words.map((word) => (word.text === "첫째아" ? { ...word, text: long } : word));
		const tools = fakeTools({
			words: { ok: true, page: { ...MONTHS_UNDER_YEARS, words } },
			answer: { ...ANSWER, identifiers: [long] },
		});
		expect((await run(tools)).view.snapshot).toMatchObject({ status: "written", rowLabel: long });
		expect(readFileSync(output, "utf8")).toContain('lengthAdjust="spacingAndGlyphs"');
	});

	it("stops asking once two pages verify different cells", async () => {
		writeSession("2026년 9월 첫째아 구성비는?", [7, 8, 9]);
		const tools = fakeTools({ relabelled: 8 });
		await run(tools);
		expect(tools.modelCalls).toHaveLength(2);
	});

	it("writes the first page and names the others when they print the same cell", async () => {
		writeSession("2026년 9월 첫째아 구성비는?", [7, 8]);
		const { view } = await run(fakeTools());
		expect(view.snapshot).toMatchObject({ status: "written", region: { page: 7 }, otherPages: [8] });
	});

	it.each(["0", "x", "1.5"])("rejects --page %s before any page work", async (page) => {
		const tools = fakeTools();
		expect((await run(tools, { page })).code).toBe(2);
		expect(tools.modelCalls).toHaveLength(0);
	});

	it("finds a PDF cited by its real path under a search path that is a symlink", async () => {
		symlinkSync(join(root, "docs"), join(root, "linked"));
		writeConfig({ extractor: { kind: "vlm", model: VISION_MODEL } }, join(root, "linked"));
		writeSession("2026년 9월 첫째아 구성비는?", [7], realpathSync(join(root, "docs", "report.pdf")));
		expect((await run(fakeTools())).view.snapshot.status).toBe("written");
	});

	it("asks once about a page cited under two spellings of its path", async () => {
		writeSession("2026년 9월 첫째아 구성비는?", [7, 7], CHUNK.source, join(root, "docs", "report.pdf"));
		const tools = fakeTools();
		expect((await run(tools)).view.snapshot.status).toBe("written");
		expect(tools.modelCalls).toHaveLength(1);
	});

	it("looks only at the page --page names", async () => {
		writeSession("2026년 9월 첫째아 구성비는?", [7, 8]);
		const { view } = await run(fakeTools(), { page: "8" });
		expect(view.snapshot).toMatchObject({ status: "written", region: { page: 8 } });
	});

	it("leaves plain evidence output without a snapshot field", async () => {
		const { code, view } = await run(fakeTools(), { snapshot: false });
		expect(code).toBe(0);
		expect("snapshot" in view).toBe(false);
	});
});

const noPoppler = ["pdftotext", "pdftoppm"].some((tool) => spawnSync(tool, ["-v"]).error !== undefined);

describe.skipIf(noPoppler)("autorag evidence --snapshot on a PDF it reads and renders itself", () => {
	it("outlines the cell where the PDF draws its text", async () => {
		const [widthPt, heightPt, glyphPt, capPt] = [600, 800, 12 * 0.556, 12 * 0.718];
		const [label, earlier, asked] = [100, 300, 400];
		const [header, sales, costs] = [700, 670, 650];
		const drawn: [string, number][] = [
			["2025", earlier],
			["2026", asked],
			["Sales", label],
			["17", earlier],
			["22", asked],
			["Costs", label],
			["33", earlier],
			["44", asked],
		];
		const baselines = [header, header, sales, sales, sales, costs, costs, costs];
		writeFileSync(
			join(root, "docs", "report.pdf"),
			onePagePdf(`/MediaBox [0 0 ${widthPt} ${heightPt}]`, drawn, baselines),
		);
		writeSession("What were sales in 2026?", [1]);
		const answer = { found: true, value: "22", identifiers: ["Sales"], periods: ["2026"] };
		const { code, view } = await run({ complete: fakeTools({ answer }).complete });
		expect(code).toBe(0);
		expect(view.snapshot).toMatchObject({ status: "written", value: "22", rowLabel: "Sales", columnLabel: "2026" });
		const [x0, y0, x1, y1] = view.snapshot.region.boxPerMille.map(
			(perMille: number, index: number) => (perMille * (index % 2 === 0 ? widthPt : heightPt)) / 1000,
		);
		expect(x0).toBeGreaterThan(earlier + 2 * glyphPt);
		expect(x0).toBeLessThanOrEqual(asked + 1);
		expect(x1).toBeGreaterThanOrEqual(asked + 2 * glyphPt - 1);
		expect(y0).toBeGreaterThan(heightPt - header);
		expect(y0).toBeLessThanOrEqual(heightPt - sales - capPt + 1);
		expect(y1).toBeGreaterThanOrEqual(heightPt - sales - 1);
		expect(y1).toBeLessThan(heightPt - costs - capPt);
		expect(readFileSync(output, "utf8")).toContain("data:image/png;base64,");
	});
});

describe("autorag evidence --snapshot through the CLI entry point", () => {
	it("parses --snapshot and --open as flags", () => {
		expect(parseArgs(["evidence", "session-1", "--snapshot", "--open", "--page", "7"])).toMatchObject({
			positionals: ["evidence", "session-1"],
			flags: { snapshot: true, open: true, page: "7" },
		});
	});

	async function runMain(...flags: string[]) {
		writeConfig();
		const written: string[] = [];
		const write = vi.spyOn(process.stdout, "write").mockImplementation((chunk) => {
			written.push(String(chunk));
			return true;
		});
		try {
			const code = await main(["evidence", "session-1", "--snapshot", "--json", "--config", configPath, ...flags]);
			return { code, view: JSON.parse(written.join("")) };
		} finally {
			write.mockRestore();
		}
	}

	it("prints the evidence with the reason when no vision model is configured", async () => {
		const { code, view } = await runMain();
		expect(code).toBe(0);
		expect(view.results[0].chunks[0]).toMatchObject(CHUNK);
		expect(view.snapshot).toMatchObject({ status: "skipped", reason: "vision-model-not-configured" });
	});

	it("resolves a citation saved with its absolute path, and refuses one outside the search paths", async () => {
		writeSession("2026년 9월 첫째아 구성비는?", [7], join(root, "docs", "report.pdf"));
		expect((await runMain()).view.snapshot.reason).toBe("vision-model-not-configured");
		writeFileSync(join(root, "elsewhere.pdf"), "%PDF-1.4");
		writeSession("2026년 9월 첫째아 구성비는?", [7], join(root, "elsewhere.pdf"));
		expect((await runMain()).view.snapshot.reason).toBe("source-not-found");
	});
});
