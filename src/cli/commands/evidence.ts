import { existsSync } from "node:fs";
import { writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { resolveVisualParseVlmModel } from "../../agent/visual-parse-runtime.ts";
import { normalizeSource, planSourceRoots, resolveVirtualSource } from "../../filesystem/source-paths.ts";
import type { EvidenceChunkRecord, MemorySchema } from "../../memory/memory.ts";
import { RetrievalMemory } from "../../memory/memory.ts";
import { proposeCell } from "../../parser/cell-proposer.ts";
import { type CellSnapshotTools, type EvidenceRegion, snapshotCitedCell } from "../../parser/cell-snapshot.ts";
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
	| {
			readonly status: "written";
			readonly path: string;
			readonly region: EvidenceRegion;
			readonly value: string;
			readonly rowLabel: string;
			readonly columnLabel: string;
	  }
	| { readonly status: "skipped"; readonly reason: string; readonly detail?: string };

export interface EvidenceSnapshotTools extends Omit<CellSnapshotTools, "propose"> {
	readonly complete?: VlmCompleteFn;
	readonly open?: (url: string) => void;
}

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
	const cited = new Map<string, { number: number; source: string; page: number }>();
	for (const result of view.results) {
		for (const { source, pageStart, pageEnd = pageStart } of result.chunks) {
			if (!/\.pdf$/i.test(source) || pageStart === undefined || pageEnd !== pageStart) continue;
			cited.set(JSON.stringify([result.number, source, pageStart]), {
				number: result.number,
				source,
				page: pageStart,
			});
		}
	}
	const [citation] = cited.values();
	if (!citation) return skipped("no-pdf-page-citation");
	if (cited.size > 1) return skipped("ambiguous-citation", `${cited.size} cited PDF pages; narrow with --result <n>`);
	const question = schema.curatedResults.find(
		(result) => result.sessionId === view.sessionId && result.number === citation.number,
	)?.query;
	const roots = planSourceRoots(config.searchPaths);
	const pdfPath = resolveVirtualSource(normalizeSource(citation.source, roots) ?? "", roots)?.realPath;
	if (!question || !pdfPath) return skipped("source-not-found", citation.source);
	const output = resolve(
		ctx.cwd,
		typeof ctx.flags.output === "string"
			? ctx.flags.output
			: `evidence-${view.sessionId.replace(/[^\w.-]/g, "_")}-${citation.number}.svg`,
	);
	const overwrite = ctx.flags.force === true;
	if (existsSync(output) && !overwrite) return skipped("output-exists", output);

	const visualParse = buildAgentOptions(config).visualParse;
	const vision = await resolveVisualParseVlmModel({ visualParse });
	if (!vision) return skipped("vision-model-not-configured", 'set visualParse.extractor.kind to "vlm"');
	const snapshot = await snapshotCitedCell(
		{ pdfPath, virtualPath: citation.source, pageNumber: citation.page, question },
		{
			readWords: tools.readWords ?? readPageWords,
			renderer:
				tools.renderer ?? createDefaultPageRenderer(visualParse ? { maxWidthPx: visualParse.maxWidthPx } : {}),
			propose: (request) =>
				proposeCell(request, { ...vision, ...(tools.complete !== undefined ? { complete: tools.complete } : {}) }),
		},
	);
	if (!snapshot.ok) return skipped(snapshot.diagnostic, snapshot.detail);
	await writeFile(output, snapshot.svg, { flag: overwrite ? "w" : "wx" });
	const { region, value, rowLabel, columnLabel } = snapshot;
	return { status: "written", path: output, region, value, rowLabel, columnLabel };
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
		const { path, columnLabel, rowLabel, value } = view.snapshot;
		lines.push(`snapshot: ${path}`, `  cell: ${columnLabel} · ${rowLabel} · ${value}`);
	} else if (view.snapshot) {
		const { reason, detail } = view.snapshot;
		lines.push(`snapshot: not written (${reason})`, ...(detail !== undefined ? [`  detail: ${detail}`] : []));
	}
	return lines.join("\n");
}

export async function runEvidence(ctx: CommandContext, tools: Partial<EvidenceSnapshotTools> = {}): Promise<number> {
	const sessionId = ctx.positionals[0]?.trim();
	if (!sessionId) {
		ctx.stderr(
			renderError(new Error("Usage: autorag evidence <sessionId> [--result N] [--snapshot [--open]]"), {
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
