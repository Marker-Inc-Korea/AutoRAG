import {
	compressRetrievalResults,
	type IBPackOptions,
	type IBPackRetrievalStats,
	isRetrievalCompressionEnabled,
} from "../retrieval/ib-pack.ts";
import type { RecordCut } from "../retrieval/record-cut.ts";
import { planReadBudget } from "../retrieval/record-cut.ts";
import type { RetrievalResult } from "../retrieval/types.ts";
import type { EvidenceLedger } from "./evidence-ledger.ts";

export interface EvidenceRow {
	readonly id: string;
	readonly header: string;
	readonly content: string;
	readonly repeat: boolean;
}

export interface RenderedEvidence {
	readonly text: string;
	readonly delivered: ReadonlySet<string>;
}

export const REPEAT_NOTE = "(already shown earlier in this run; text not repeated)";
export const NOT_READ_NOTE = "(not read: result budget used up; narrow the query to read it)";

const collapse = (content: string): string => content.replace(/\s+/gu, " ");

export function renderEvidenceRows(rows: readonly EvidenceRow[], recordCut: RecordCut | undefined): RenderedEvidence {
	const delivered = new Set<string>();
	if (recordCut === undefined) {
		for (const row of rows) delivered.add(row.id);
		return {
			text: rows.map((row) => `[${row.id}] ${row.header}\n${collapse(row.content)}`).join("\n\n"),
			delivered,
		};
	}

	const fresh = rows.filter((row) => !row.repeat);
	const contents = fresh.map((row) => collapse(row.content));
	const framing = rows.reduce((sum, row) => sum + `[${row.id}] ${row.header}\n`.length + 2, 0);
	const plan = planReadBudget(
		contents.map((content) => content.length),
		recordCut.resultChars - framing,
		recordCut.minReadChars,
	);

	const bodyById = new Map<string, string>();
	for (const [index, row] of fresh.entries()) {
		const content = contents[index]!;
		const limit = plan[index];
		if (limit === undefined) {
			bodyById.set(row.id, NOT_READ_NOTE);
			continue;
		}
		const whole = content.length <= limit;
		if (whole) delivered.add(row.id);
		bodyById.set(
			row.id,
			whole
				? content
				: `${content.slice(0, limit)} …[+${content.length - limit} chars cut to fit the result budget]`,
		);
	}
	return {
		text: rows
			.map((row) => `[${row.id}] ${row.header}\n${row.repeat ? REPEAT_NOTE : bodyById.get(row.id)}`)
			.join("\n\n"),
		delivered,
	};
}

export interface RecordCutToolOptions {
	readonly recordCut?: RecordCut;
	readonly contextCompression?: IBPackOptions;
	readonly onRetrievalCompression?: (stats: IBPackRetrievalStats) => void;
}

export function registerAndRender(
	ledger: EvidenceLedger,
	tool: string,
	query: string,
	results: readonly RetrievalResult[],
	header: (result: RetrievalResult) => string,
	recordCut: RecordCut | undefined,
	contextCompression?: IBPackOptions,
	onRetrievalCompression?: (stats: IBPackRetrievalStats) => void,
): { readonly evidenceIds: string[]; readonly text: string } {
	const evidenceIds = ledger.registerResults(tool, query, results);
	if (isRetrievalCompressionEnabled(contextCompression) && results.length > 0) {
		const packed = compressRetrievalResults(results, evidenceIds, query, contextCompression!);
		onRetrievalCompression?.(packed.stats);
		const metadataMode = contextCompression!.metadataMode ?? "mdpt";
		const rootHeader =
			metadataMode === "mdpt" && packed.commonRoot !== undefined ? `Root: ${packed.commonRoot}\n` : "";
		const lines = packed.items.map((item) => {
			if (recordCut !== undefined && ledger.hasShown(item.evidenceId)) {
				return `[${item.evidenceId}] ${REPEAT_NOTE}`;
			}
			if (recordCut !== undefined) ledger.markShown(item.evidenceId);
			if (metadataMode === "handle") {
				return `[${item.evidenceId}] ${item.content}`;
			}
			if (metadataMode === "mdpt") {
				const tag = packed.mdptTags.get(item.result.source) ?? item.result.source;
				return `[${item.evidenceId}|${tag}] ${item.content}`;
			}
			return `[${item.evidenceId}] ${header(item.result)}\n${item.content}`;
		});
		const footer =
			metadataMode === "full"
				? ""
				: '\n\n[Compact evidence view; pass any handle like read(path="e1") to inspect surrounding context.]';
		return { evidenceIds, text: `${rootHeader}${lines.join("\n")}${footer}` };
	}
	const rendered = renderEvidenceRows(
		results.map((result, index) => ({
			id: evidenceIds[index]!,
			header: header(result),
			content: result.content,
			repeat: recordCut !== undefined && ledger.hasShown(evidenceIds[index]!),
		})),
		recordCut,
	);
	if (recordCut !== undefined) for (const id of rendered.delivered) ledger.markShown(id);
	return { evidenceIds, text: rendered.text };
}
