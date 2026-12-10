import type { Api, Model } from "@earendil-works/pi-ai";
import type { CellProposal } from "./cell-locator.ts";
import type { VisualImageMimeType } from "./page-render.ts";
import { completeVlm, extractAssistantText, type VlmCompleteFn } from "./visual-extractor.ts";

export interface CellProposerOptions {
	readonly model: Model<Api>;
	readonly apiKey?: string;
	readonly timeoutMs?: number;
	readonly complete?: VlmCompleteFn;
}

export interface CellProposalRequest {
	readonly question: string;
	readonly image: { readonly data: Uint8Array; readonly mimeType: VisualImageMimeType };
}

export type CellProposalDiagnostic = "model-abstained" | "model-answer-unreadable" | "model-call-failed";

export type CellProposalResult =
	| { readonly ok: true; readonly proposal: CellProposal }
	| { readonly ok: false; readonly diagnostic: CellProposalDiagnostic; readonly detail?: string };

const TIMEOUT_MS = 40_000;
const ATTEMPTS = 2;
const MAX_TOKENS = 2_048;

const CELL_PROPOSAL_PROMPT = [
	"You read one page image of a document and answer one question from it. The question may be in Korean or English; the page may be in either language.",
	"",
	"Reply with one JSON object only, no prose, no code fence:",
	'{"found": boolean, "value": string|null, "identifiers": string[], "periods": string[]}',
	"",
	"Rules:",
	"- found: true only if the page itself shows exactly one answer to the question. false if (a) the value is not on this page, or (b) the question fits more than one place on the page and nothing in the question tells them apart: for example the same row label appears in two or more blocks or sections of the table (such as a total block and a sub-block), or the same label and number appear in both a table and a chart. When in doubt between one place and several, answer found=false.",
	"- value: the answer exactly as printed on the page (keep sign, decimals, thousands commas; no unit, no extra words). null if found is false.",
	"- identifiers: the row, column or label texts that pick out the answer cell (for example a region, item or category name and the measure name), copied character for character as printed on the page, in the page's language even if the question is in another language. Do not put the period or the value here.",
	'- periods: the period or time labels that pick the answer (for example "2026년 9월", "2025", "Q3 2026"), copied as printed on the page. Empty array if the question names no period.',
].join("\n");

function isStringArray(value: unknown): value is string[] {
	return Array.isArray(value) && value.every((item) => typeof item === "string");
}

export function parseCellProposal(text: string): CellProposalResult {
	const json = text.slice(text.indexOf("{"), text.lastIndexOf("}") + 1);
	let answer: { found?: unknown; value?: unknown; identifiers?: unknown; periods?: unknown };
	try {
		answer = JSON.parse(json);
	} catch {
		return { ok: false, diagnostic: "model-answer-unreadable", detail: text.slice(0, 200) };
	}
	if (answer.found === false) return { ok: false, diagnostic: "model-abstained" };
	const { value, identifiers, periods = [] } = answer;
	if (answer.found !== true || typeof value !== "string" || !isStringArray(identifiers) || !isStringArray(periods)) {
		return { ok: false, diagnostic: "model-answer-unreadable", detail: text.slice(0, 200) };
	}
	return { ok: true, proposal: { value, identifiers, periods } };
}

export async function proposeCell(
	request: CellProposalRequest,
	options: CellProposerOptions,
): Promise<CellProposalResult> {
	const { model } = options;
	const complete = options.complete ?? completeVlm;
	const { data, mimeType } = request.image;
	const image = Buffer.from(data.buffer, data.byteOffset, data.byteLength).toString("base64");
	const timeoutMs = options.timeoutMs ?? TIMEOUT_MS;
	const context = {
		systemPrompt: CELL_PROPOSAL_PROMPT,
		messages: [
			{
				role: "user" as const,
				timestamp: Date.now(),
				content: [
					{ type: "text" as const, text: `Question: ${request.question}` },
					{ type: "image" as const, data: image, mimeType },
				],
			},
		],
	};
	for (let attempt = 1; ; attempt++) {
		const signal = AbortSignal.timeout(timeoutMs);
		try {
			const response = await complete(model, context, {
				...(options.apiKey !== undefined ? { apiKey: options.apiKey } : {}),
				maxTokens: MAX_TOKENS,
				signal,
				...(model.reasoning ? { reasoning: "minimal" as const } : {}),
			});
			if (response.stopReason === "aborted")
				throw new Error(response.errorMessage ?? "vision model call was aborted");
			return parseCellProposal(extractAssistantText(response));
		} catch (error) {
			if (signal.aborted && attempt < ATTEMPTS) continue;
			const waited = `the vision model did not answer within ${timeoutMs / 1000} s; run the command again`;
			const detail = signal.aborted ? waited : error instanceof Error ? error.message : String(error);
			return { ok: false, diagnostic: "model-call-failed", detail };
		}
	}
}
