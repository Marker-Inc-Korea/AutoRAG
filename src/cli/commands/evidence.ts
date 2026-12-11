import { existsSync, realpathSync } from "node:fs";
import { writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { resolveVisualParseVlmModel } from "../../agent/visual-parse-runtime.ts";
import { normalizeSource, planSourceRoots, resolveVirtualSource } from "../../filesystem/source-paths.ts";
import type { EvidenceChunkRecord, MemorySchema } from "../../memory/memory.ts";
import { RetrievalMemory } from "../../memory/memory.ts";
import { proposeCell } from "../../parser/cell-proposer.ts";
import { type CellSnapshot, type CellSnapshotTools, snapshotCitedCell } from "../../parser/cell-snapshot.ts";
import { readPageWords } from "../../parser/cell-words.ts";
import { createDefaultPageRenderer } from "../../parser/page-render.ts";
import type { VlmCompleteFn } from "../../parser/visual-extractor.ts";
import { buildAgentOptions, type CliConfig, resolveConfig } from "../config.ts";
import { openCitationTarget } from "../open-target.ts";
import { renderError } from "../output.ts";
import type { CommandContext } from "./types.ts";

interface EvidenceView {
	readonly stableEvidenceId: string;
	readonly method: string;
	readonly source: string;
	readonly excerpt?: string;
	readonly content?: string;
	readonly retrievalResultId?: string;
	readonly chunkIndex?: number;
	readonly lineNumber?: number;
	readonly lineEnd?: number;
	readonly pageStart?: number;
	readonly pageEnd?: number;
	readonly section?: string;
	readonly metadata?: Record<string, unknown>;
}

type SnapshotView =
	| ({ readonly status: "written"; readonly path: string; readonly otherPages?: readonly number[] } & Omit<
			CellSnapshot,
			"svg"
	  >)
	| { readonly status: "skipped"; readonly reason: string; readonly detail?: string };

export interface EvidenceSnapshotTools extends Omit<CellSnapshotTools, "propose"> {
	readonly complete?: VlmCompleteFn;
	readonly open?: (url: string) => void;
}

const MAX_CANDIDATE_PAGES = 3;
const UNCHECKED_REASONS: ReadonlySet<string> = new Set(["model-call-failed", "model-answer-unreadable"]);

function skipped(reason: string, detail?: string): SnapshotView {
	return { status: "skipped", reason, ...(detail !== undefined ? { detail } : {}) };
}

function parseResultNumber(value: string | boolean | undefined): number | undefined {
	if (typeof value !== "string" || value.trim() === "") return undefined;
	const number = Number(value);
	return Number.isInteger(number) && number > 0 ? number : undefined;
}

export function evidenceFor(schema: MemorySchema, sessionId: string, resultNumber?: number) {
	const results = schema.curatedResults
		.filter((result) => result.sessionId === sessionId)
		.filter((result) => resultNumber === undefined || result.number === resultNumber)
		.sort((a, b) => a.number - b.number)
		.map((result) => {
			const chunks: EvidenceView[] = result.evidenceIds
				.map((id) => schema.evidenceChunks.find((chunk) => chunk.stableEvidenceId === id))
				.filter((chunk): chunk is EvidenceChunkRecord => chunk !== undefined)
				.map((chunk) => ({
					stableEvidenceId: chunk.stableEvidenceId,
					method: chunk.method,
					source: chunk.source,
					...(chunk.excerpt !== undefined ? { excerpt: chunk.excerpt } : {}),
					...(chunk.content !== undefined ? { content: chunk.content } : {}),
					...(chunk.retrievalResultId !== undefined ? { retrievalResultId: chunk.retrievalResultId } : {}),
					...(chunk.chunkIndex !== undefined ? { chunkIndex: chunk.chunkIndex } : {}),
					...(chunk.lineNumber !== undefined ? { lineNumber: chunk.lineNumber } : {}),
					...(chunk.lineEnd !== undefined ? { lineEnd: chunk.lineEnd } : {}),
					...(chunk.pageStart !== undefined ? { pageStart: chunk.pageStart } : {}),
					...(chunk.pageEnd !== undefined ? { pageEnd: chunk.pageEnd } : {}),
					...(chunk.section !== undefined ? { section: chunk.section } : {}),
					...(chunk.metadata !== undefined ? { metadata: chunk.metadata } : {}),
				}));
			return {
				number: result.number,
				title: result.title,
				summary: result.summary,
				chunks,
			};
		});
	return { sessionId, results };
}

async function writeSnapshot(
	view: ReturnType<typeof evidenceFor>,
	schema: MemorySchema,
	config: CliConfig,
	ctx: CommandContext,
	tools: Partial<EvidenceSnapshotTools>,
): Promise<SnapshotView> {
	const wanted = parseResultNumber(ctx.flags.page);
	const asConfigured = planSourceRoots(config.searchPaths);
	const asResolved = planSourceRoots(config.searchPaths.filter(existsSync).map((path) => realpathSync(path)));
	const cited = new Map<string, { number: number; source: string; pdfPath: string | undefined; page: number }>();
	for (const { number, chunks } of view.results) {
		for (const { source, pageStart, pageEnd = pageStart } of chunks) {
			if (!/\.pdf$/i.test(source) || pageStart === undefined) continue;
			const pdfPath = [asConfigured, asResolved]
				.map((roots) => resolveVirtualSource(normalizeSource(source, roots) ?? "", roots)?.realPath)
				.find((path) => path !== undefined);
			for (let page = pageStart; page <= (pageEnd ?? pageStart); page++) {
				if (wanted !== undefined && page !== wanted) continue;
				cited.set(JSON.stringify([number, pdfPath ?? source, page]), { number, source, pdfPath, page });
			}
		}
	}
	const candidates = [...cited.values()];
	const [first] = candidates;
	if (!first) return skipped("no-pdf-page-citation");
	const pages = (list: readonly { page: number }[]) => list.map((each) => each.page).join(", ");
	if (candidates.some((each) => each.number !== first.number)) {
		return skipped("ambiguous-citation", "several results cite PDF pages; choose one with --result <n>");
	}
	if (candidates.length > MAX_CANDIDATE_PAGES) {
		return skipped("ambiguous-citation", `cited PDF pages ${pages(candidates)}; choose one with --page <n>`);
	}
	const question = schema.curatedResults.find(
		(result) => result.sessionId === view.sessionId && result.number === first.number,
	)?.query;
	const lost = candidates.find((each) => each.pdfPath === undefined);
	if (!question || lost) return skipped("source-not-found", (lost ?? first).source);
	const output = resolve(
		ctx.cwd,
		typeof ctx.flags.output === "string"
			? ctx.flags.output
			: `evidence-${view.sessionId.replace(/[^\w.-]/g, "_")}-${first.number}.svg`,
	);
	const overwrite = ctx.flags.force === true;
	if (existsSync(output) && !overwrite) return skipped("output-exists", output);

	const visualParse = buildAgentOptions(config).visualParse;
	const vision = await resolveVisualParseVlmModel({ visualParse });
	if (!vision) return skipped("vision-model-not-configured", 'set visualParse.extractor.kind to "vlm"');
	const snapshotTools: CellSnapshotTools = {
		readWords: tools.readWords ?? readPageWords,
		renderer: tools.renderer ?? createDefaultPageRenderer(visualParse ? { maxWidthPx: visualParse.maxWidthPx } : {}),
		propose: (request) =>
			proposeCell(request, { ...vision, ...(tools.complete !== undefined ? { complete: tools.complete } : {}) }),
	};
	const verified: (CellSnapshot & { page: number })[] = [];
	const refused: { page: number; reason: string; detail?: string }[] = [];
	const differ = () =>
		new Set(verified.map((cell) => JSON.stringify([cell.value, cell.rowLabel, cell.columnLabel]))).size > 1;
	for (const { source, page, pdfPath = "" } of candidates) {
		if (differ()) break;
		const request = { pdfPath, virtualPath: source, pageNumber: page, question };
		const snapshot = await snapshotCitedCell(request, snapshotTools);
		if (snapshot.ok) verified.push({ ...snapshot, page });
		else refused.push({ page, reason: snapshot.diagnostic, detail: snapshot.detail });
	}
	const [only, ...others] = verified;
	if (differ()) {
		return skipped("ambiguous-citation", `pages ${pages(verified)} each verify a cell; choose one with --page <n>`);
	}
	const unchecked = refused.find((each) => UNCHECKED_REASONS.has(each.reason));
	const failed = unchecked ?? refused[0];
	if (failed && (!only || unchecked)) {
		const each = [...verified.map((page) => ({ ...page, reason: "verified" })), ...refused]
			.map((page) => `page ${page.page}: ${page.reason}`)
			.join("; ");
		return skipped(failed.reason, candidates.length > 1 ? each : failed.detail);
	}
	if (!only) return skipped("snapshot-failed");
	await writeFile(output, only.svg, { flag: overwrite ? "w" : "wx" });
	const { region, value, rowLabel, columnLabel } = only;
	const otherPages = others.length > 0 ? { otherPages: others.map((each) => each.page) } : {};
	return { status: "written", path: output, region, value, rowLabel, columnLabel, ...otherPages };
}

function renderEvidence(view: ReturnType<typeof evidenceFor> & { snapshot?: SnapshotView }, json: boolean): string {
	if (json) return JSON.stringify(view, null, 2);
	const lines = [`session: ${view.sessionId}`];
	for (const result of view.results) {
		lines.push(`[${result.number}] ${result.title}`);
		for (const chunk of result.chunks) {
			lines.push(`  source: ${chunk.source}`);
			lines.push(`  method: ${chunk.method}`);
			lines.push(`  evidenceId: ${chunk.stableEvidenceId}`);
			if (chunk.chunkIndex !== undefined) lines.push(`  chunkIndex: ${chunk.chunkIndex}`);
			if (chunk.lineNumber !== undefined) lines.push(`  lineNumber: ${chunk.lineNumber}`);
			if (chunk.lineEnd !== undefined) lines.push(`  lineEnd: ${chunk.lineEnd}`);
			if (chunk.pageStart !== undefined) lines.push(`  pageStart: ${chunk.pageStart}`);
			if (chunk.pageEnd !== undefined) lines.push(`  pageEnd: ${chunk.pageEnd}`);
			if (chunk.section !== undefined) lines.push(`  section: ${chunk.section}`);
			if (chunk.excerpt !== undefined) lines.push(`  excerpt: ${chunk.excerpt}`);
			if (chunk.content !== undefined) lines.push(`  content: ${chunk.content}`);
		}
	}
	if (view.snapshot?.status === "written") {
		const { path, columnLabel, rowLabel, value, otherPages = [] } = view.snapshot;
		lines.push(`snapshot: ${path}`, `  cell: ${columnLabel} · ${rowLabel} · ${value}`);
		if (otherPages.length > 0) lines.push(`  same cell on page: ${otherPages.join(", ")}`);
	} else if (view.snapshot) {
		const { reason, detail } = view.snapshot;
		lines.push(`snapshot: not written (${reason})`, ...(detail !== undefined ? [`  detail: ${detail}`] : []));
	}
	return lines.join("\n");
}

export async function runEvidence(ctx: CommandContext, tools: Partial<EvidenceSnapshotTools> = {}): Promise<number> {
	const sessionId = ctx.positionals[0]?.trim();
	const badPage = ctx.flags.page !== undefined && parseResultNumber(ctx.flags.page) === undefined;
	if (!sessionId || badPage) {
		ctx.stderr(
			renderError(new Error("Usage: autorag evidence <sessionId> [--result N] [--snapshot [--page N] [--open]]"), {
				json: ctx.json,
			}),
		);
		return 2;
	}
	try {
		const config = resolveConfig({ flags: ctx.flags, cwd: ctx.cwd });
		const memory = new RetrievalMemory({ storagePath: config.memoryPath });
		memory.load();
		const schema = memory.getSchema();
		const view = evidenceFor(schema, sessionId, parseResultNumber(ctx.flags.result));
		if (view.results.length === 0) {
			ctx.stderr(renderError(new Error(`No evidence found for session ${sessionId}.`), { json: ctx.json }));
			return 2;
		}
		const snapshot =
			ctx.flags.snapshot === true
				? await writeSnapshot(view, schema, config, ctx, tools).catch((error) =>
						skipped("snapshot-failed", error instanceof Error ? error.message : String(error)),
					)
				: undefined;
		ctx.stdout(renderEvidence(snapshot ? { ...view, snapshot } : view, ctx.json));
		if (snapshot?.status === "written" && ctx.flags.open === true) {
			(tools.open ?? openCitationTarget)(pathToFileURL(snapshot.path).href);
		}
		return 0;
	} catch (error) {
		ctx.stderr(renderError(error, { json: ctx.json }));
		return 1;
	}
}
