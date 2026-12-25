import type { EvidenceChunkRecord, MemorySchema } from "../../memory/memory.ts";
import { RetrievalMemory } from "../../memory/memory.ts";
import {
	isLocalSourceInScope,
	type SourceScope,
	type SourceVerification,
	SourceVerifier,
	type SourceVersion,
	sourceCheckStatusLabel,
} from "../../retrieval/source-provenance.ts";
import { resolveConfig } from "../config.ts";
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
	readonly sourceVersion?: SourceVersion;
	readonly verification?: SourceVerification;
}

export interface EvidenceForOptions {
	readonly scope?: SourceScope;
}

function parseResultNumber(value: string | boolean | undefined): number | undefined {
	if (typeof value !== "string" || value.trim() === "") return undefined;
	const number = Number(value);
	return Number.isInteger(number) && number > 0 ? number : undefined;
}

export function evidenceFor(
	schema: MemorySchema,
	sessionId: string,
	resultNumber?: number,
	options: EvidenceForOptions = {},
) {
	const verifier = new SourceVerifier({ scope: options.scope });
	const results = schema.curatedResults
		.filter((result) => result.sessionId === sessionId)
		.filter((result) => resultNumber === undefined || result.number === resultNumber)
		.sort((a, b) => a.number - b.number)
		.map((result) => {
			const chunks: EvidenceView[] = result.evidenceIds
				.map((id) => schema.evidenceChunks.find((chunk) => chunk.stableEvidenceId === id))
				.filter((chunk): chunk is EvidenceChunkRecord => chunk !== undefined)
				.map((chunk) => {
					const verification =
						chunk.sourceVersion !== undefined || isLocalSourceInScope(chunk.source, options.scope)
							? verifier.verify(chunk.source, chunk.sourceVersion)
							: undefined;
					return {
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
						...(chunk.sourceVersion !== undefined ? { sourceVersion: chunk.sourceVersion } : {}),
						...(verification !== undefined ? { verification } : {}),
					};
				});
			return {
				number: result.number,
				title: result.title,
				summary: result.summary,
				chunks,
			};
		});
	return { sessionId, results };
}

function renderEvidence(view: ReturnType<typeof evidenceFor>, json: boolean): string {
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
			if (chunk.sourceVersion !== undefined) {
				lines.push(`  sourceVersion: ${chunk.sourceVersion.version}`);
				lines.push(`  sourceSha256: ${chunk.sourceVersion.sha256}`);
			}
			if (chunk.verification !== undefined) {
				lines.push(`  verification: ${sourceCheckStatusLabel(chunk.verification.status)}`);
				if (chunk.verification.reason !== undefined)
					lines.push(`  verificationReason: ${chunk.verification.reason}`);
				if (chunk.verification.status === "modified") {
					if (chunk.verification.currentVersion !== undefined) {
						lines.push(`  currentVersion: ${chunk.verification.currentVersion}`);
					}
					if (chunk.verification.currentSha256 !== undefined) {
						lines.push(`  currentSha256: ${chunk.verification.currentSha256}`);
					}
				}
			}
			if (chunk.excerpt !== undefined) lines.push(`  excerpt: ${chunk.excerpt}`);
			if (chunk.content !== undefined) lines.push(`  content: ${chunk.content}`);
		}
	}
	return lines.join("\n");
}

export async function runEvidence(ctx: CommandContext): Promise<number> {
	const sessionId = ctx.positionals[0]?.trim();
	if (!sessionId) {
		ctx.stderr(renderError(new Error("Usage: autorag evidence <sessionId> [--result N]"), { json: ctx.json }));
		return 2;
	}
	try {
		const config = resolveConfig({ flags: ctx.flags, cwd: ctx.cwd });
		const memory = new RetrievalMemory({ storagePath: config.memoryPath });
		memory.load();
		const view = evidenceFor(memory.getSchema(), sessionId, parseResultNumber(ctx.flags.result), {
			scope: { searchPaths: config.searchPaths, excludePaths: config.excludePaths ?? [] },
		});
		if (view.results.length === 0) {
			ctx.stderr(renderError(new Error(`No evidence found for session ${sessionId}.`), { json: ctx.json }));
			return 2;
		}
		ctx.stdout(renderEvidence(view, ctx.json));
		return 0;
	} catch (error) {
		ctx.stderr(renderError(error, { json: ctx.json }));
		return 1;
	}
}
