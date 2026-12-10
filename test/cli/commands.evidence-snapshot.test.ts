import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import type { AssistantMessage } from "@earendil-works/pi-ai";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { type EvidenceSnapshotTools, runEvidence } from "../../src/cli/commands/evidence.ts";
import type { CommandContext } from "../../src/cli/commands/types.ts";
import { main, parseArgs } from "../../src/cli/index.ts";
import type { PageWordsResult } from "../../src/parser/cell-words.ts";
import { MONTHS_UNDER_YEARS } from "../fixtures/table-words.ts";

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

function writeConfig(visualParse?: object): void {
	writeFileSync(
		configPath,
		JSON.stringify({
			searchPaths: [join(root, "docs")],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { autoInstall: false },
			...(visualParse !== undefined ? { visualParse } : {}),
		}),
	);
}

function writeSession(query: string, pages: readonly number[] = [7], source = CHUNK.source): void {
	const chunks = pages.map((page) => ({
		...CHUNK,
		source,
		stableEvidenceId: `minsync:chunk-${page}`,
		content: "출산 순위별 구성비",
		excerptHash: "hash",
		firstSeenAt: 1,
		lastSeenAt: 1,
		pageStart: page,
		pageEnd: page,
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
	overrides: { words?: PageWordsResult; raster?: Uint8Array; answer?: object } = {},
): EvidenceSnapshotTools & { readonly modelCalls: string[] } {
	const modelCalls: string[] = [];
	return {
		modelCalls,
		readWords: async () => overrides.words ?? { ok: true, page: MONTHS_UNDER_YEARS },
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
		expect(svg.split("data:image/png;base64,")).toHaveLength(2);
		expect(svg).toContain('<rect x="914.0" y="242.0" width="52.0" height="32.0" fill="#10B981"');
	});

	it("maps a rotated page through its displayed size", async () => {
		const { view } = await run(fakeTools({ raster: png(1684, 1190) }));
		expect(view.snapshot.region).toEqual({ page: 7, kind: "table-cell", boxPerMille: [543, 203, 574, 230] });
		expect(readFileSync(output, "utf8")).toContain('<rect x="914.0" y="242.0" width="52.0" height="32.0"');
	});

	it.each([
		[
			"pdftotext-unavailable",
			{ words: { ok: false, diagnostic: "pdftotext-unavailable", detail: "spawn pdftotext ENOENT" } },
		],
		["no-text-layer", { words: { ok: false, diagnostic: "no-text-layer" } }],
		["geometry-mismatch", { raster: png(1000, 1000) }],
		["geometry-mismatch", { raster: new Uint8Array(24) }],
	] as const)("keeps the evidence and skips the model call on %s", async (reason, overrides) => {
		const tools = fakeTools(overrides);
		const { code, view } = await run(tools);
		expect(code).toBe(0);
		expect(view.results[0].chunks[0]).toMatchObject(CHUNK);
		expect(view.snapshot).toMatchObject({ status: "skipped", reason });
		expect(tools.modelCalls).toEqual([]);
		expect(existsSync(output)).toBe(false);
	});

	it.each([
		["model-abstained", { found: false, value: null, identifiers: [], periods: [] }],
		["model-answer-unreadable", { found: true, value: 63.4 }],
		["cell-unverified", { ...ANSWER, identifiers: [] }],
		["cell-unverified", { ...ANSWER, identifiers: ["둘째아"] }],
		["cell-unverified", { ...ANSWER, value: "99.9" }],
	] as const)("writes nothing when the model answer gives %s", async (reason, answer) => {
		const { code, view } = await run(fakeTools({ answer }));
		expect(code).toBe(0);
		expect(view.snapshot).toMatchObject({ status: "skipped", reason });
		expect(existsSync(output)).toBe(false);
	});

	it("finds the PDF when the citation saved its absolute path, and not one outside the search paths", async () => {
		writeSession("2026년 9월 첫째아 구성비는?", [7], join(root, "docs", "report.pdf"));
		expect((await run(fakeTools())).view.snapshot.status).toBe("written");
		writeFileSync(join(root, "elsewhere.pdf"), "%PDF-1.4");
		writeSession("2026년 9월 첫째아 구성비는?", [7], join(root, "elsewhere.pdf"));
		expect((await run(fakeTools(), { force: true })).view.snapshot).toMatchObject({
			status: "skipped",
			reason: "source-not-found",
		});
	});

	it("reports the value as the page prints it, not as the model wrote it", async () => {
		const { view } = await run(fakeTools({ answer: { ...ANSWER, value: "63.4%" } }));
		expect(view.snapshot).toMatchObject({ status: "written", value: "63.4" });
	});

	it("refuses a cell from another year than the saved query asks for", async () => {
		writeSession("2025년 9월 첫째아 구성비는?");
		const { view } = await run(fakeTools());
		expect(view.snapshot).toEqual({ status: "skipped", reason: "cell-unverified" });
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

	it("does not guess between two cited pages", async () => {
		writeSession("2026년 9월 첫째아 구성비는?", [7, 8]);
		const tools = fakeTools();
		const { code, view } = await run(tools);
		expect(code).toBe(0);
		expect(view.snapshot).toMatchObject({ status: "skipped", reason: "ambiguous-citation" });
		expect(tools.modelCalls).toEqual([]);
	});

	it.each([
		["vision-model-not-configured", undefined],
		["vision-model-not-configured", { extractor: { kind: "ocr" } }],
		["vision-model-not-configured", false],
	] as const)("needs a configured vision model: %s", async (reason, visualParse) => {
		writeConfig(
			visualParse === false ? { enabled: false, extractor: { kind: "vlm", model: VISION_MODEL } } : visualParse,
		);
		const tools = fakeTools();
		const { code, view } = await run(tools);
		expect(code).toBe(0);
		expect(view.snapshot).toMatchObject({ status: "skipped", reason });
		expect(tools.modelCalls).toEqual([]);
	});

	it("leaves plain evidence output without a snapshot field", async () => {
		const { code, view } = await run(fakeTools(), { snapshot: false });
		expect(code).toBe(0);
		expect("snapshot" in view).toBe(false);
	});
});

describe("autorag evidence --snapshot through the CLI entry point", () => {
	it("parses --snapshot and --open as flags", () => {
		expect(parseArgs(["evidence", "session-1", "--snapshot", "--open", "--output", "cell.svg"])).toMatchObject({
			positionals: ["evidence", "session-1"],
			flags: { snapshot: true, open: true, output: "cell.svg" },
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
		writeSession("2026년 9월 첫째아 구성비는?", [7], join(root, "elsewhere.pdf"));
		expect((await runMain()).view.snapshot.reason).toBe("source-not-found");
	});

	it("keeps an existing --output file unless --force is given", async () => {
		writeFileSync(output, "earlier");
		const kept = await runMain("--output", output);
		expect(kept.view.snapshot).toEqual({ status: "skipped", reason: "output-exists", detail: output });
		const forced = await runMain("--output", output, "--force");
		expect(forced.view.snapshot.reason).toBe("vision-model-not-configured");
		expect(readFileSync(output, "utf8")).toBe("earlier");
	});
});
