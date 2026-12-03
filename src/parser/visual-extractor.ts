import { randomUUID } from "node:crypto";
import { basename } from "node:path";
import type { Api, AssistantMessage, Context, Model } from "@earendil-works/pi-ai";
import { completeSimple } from "@earendil-works/pi-ai/compat";
import { parse as kordocParse } from "kordoc";
import { DEFAULT_LANGUAGES, type LanguageTag } from "../language.ts";
import { redactSecrets, secretRedactionEnabled } from "../privacy/index.ts";
import { isStandaloneImagePath } from "./image-metadata.ts";
import { BUILTIN_OCR_LANGUAGES, createTesseractOcrProvider, type OcrProvider } from "./ocr-engines.ts";
import type { VisualImageMimeType } from "./page-render.ts";
import { normalizeMarkdown } from "./text.ts";

export type VisualExtractorKind = "vlm" | "ocr";
export type LocalOcrEngine = "auto" | "kordoc" | "tesseract";

export interface VisualExtractInput {
	readonly virtualPath: string;
	readonly page: number;
	readonly image: { readonly data: Uint8Array; readonly mimeType: VisualImageMimeType };
	/** Base parser's extracted text for this page, as context so identifiers and units stay faithful. */
	readonly extractedText?: string;
	readonly signal?: AbortSignal;
}

export interface VisualExtractResult {
	readonly markdown: string;
	readonly extractorKind: VisualExtractorKind;
	readonly extractorModel: string;
}

/** Pluggable extractor turning a visually-rich document page image into searchable Markdown. */
export interface VisualPageExtractor {
	readonly kind: VisualExtractorKind;
	readonly modelId: string;
	/** True when this extractor calls a remote API (so it runs in the high-concurrency HTTP lane rather than local CPU OCR lane). */
	readonly remote?: boolean;
	/** Stable identity for incremental caching; changes trigger re-extraction of visually rich pages. */
	readonly fingerprint: string;
	extract(input: VisualExtractInput): Promise<VisualExtractResult>;
}

const VLM_PROMPT_VERSION = "v4-focused-images";
const REMOTE_OCR_PROMPT_VERSION = "v1-ocr";
const OCR_PROMPT_VERSION = "v1";
const DEFAULT_VLM_TIMEOUT_MS = 60_000;
const DEFAULT_VLM_MAX_TOKENS = 4_096;
const DEFAULT_VLM_MAX_RETRIES = 2;
const DEFAULT_VLM_RETRY_BASE_MS = 750;
const MAX_CONTEXT_TEXT_CHARS = 3_000;

const REMOTE_OCR_SYSTEM_PROMPT = [
	"You are a precision document OCR engine building a searchable Markdown transcript for a scanned, handwritten, or text-missing page.",
	"Transcribe ALL visible text on this page faithfully in reading order:",
	"- Preserve headings, paragraphs, bullet lists, form labels/values, stamps, headers/footers, and simple tables as clean Markdown.",
	"- Preserve the original language (e.g., Korean, English, Japanese) and exact numbers, dates, codes, amounts, names, and punctuation.",
	"- If handwriting or low-contrast text is partially legible, transcribe what is visible without inventing missing words.",
	"- Do NOT summarize, interpret, or add commentary; output clean Markdown text only without wrapping code fences.",
].join("\n");

const VLM_SYSTEM_PROMPT = [
	"You are a precision document visual parser building a supplementary Markdown mirror for a retrieval system.",
	"A separate base text mirror already holds the page's plain prose. Your job is to extract the structured visual and data content that plain text parsing misses, flattens, or distorts — while keeping the figure's title, caption, and key topic label so the entry is self-contained when retrieved:",
	"- Charts, plots, and graphs: figure title/caption, axis labels, units, legend, EVERY visible series and numeric value as a clean Markdown table, plus concise trend/comparison takeaways.",
	"- Diagrams, flowcharts, org charts, infographics, and architecture figures: title, every node/component label, hierarchy, arrows/connections, and quantitative callouts.",
	"- Complex tables or calendars (multi-level headers, merged cells, column-aligned grids): exact Markdown table preserving column alignment, headers, units, totals, and footnotes.",
	"- Visual annotations, colored highlights, underlines, or red-marked sections: explicitly state what is highlighted/marked and quote the marked text verbatim.",
	"- Embedded screenshots, formulas, or data-bearing photos: verbatim visible text, equations, and concrete factual labels.",
	"Strict rules:",
	"- IGNORE purely decorative stock photos, page borders, background textures, watermarks, or generic icons that carry no factual data.",
	"- Do NOT copy long body paragraphs that are already faithfully present in the reference text; include only the concise heading/caption needed to contextualize the visual element.",
	"- Preserve the document's original language (e.g., Korean, English, Japanese) and exact numbers, dates, currencies, percentages, and identifiers.",
	"- Never invent numbers, labels, or facts not visible in the page image.",
	"- Output clean Markdown only, without meta-commentary or wrapping code fences.",
].join("\n");

const IMAGE_VLM_SYSTEM_PROMPT = [
	"You are a precision visual archivist building a searchable Markdown description for a standalone image file in a personal document retrieval system.",
	"Describe everything a user might later search for to find this exact image:",
	"- Scene, subject, setting, objects, people/animals (without guessing private identities), colors, materials, mood, and composition.",
	"- If the image is a chart, graph, diagram, map, UI mockup, whiteboard, or infographic: include the title, axis labels, units, nodes/connections, and EVERY visible number or label as a clean Markdown table or list.",
	"- Transcribe any visible text, signs, logos, timestamps, or labels verbatim in their original language (e.g., Korean, English, Japanese).",
	"- End with a concise comma-separated list of concrete search keywords (subjects, objects, place/type, visual attributes).",
	"Strict rules:",
	"- Never invent facts, names, dates, or numbers not visible in the image.",
	"- Output clean Markdown only, without meta-commentary or wrapping code fences.",
].join("\n");

export type VlmCompleteFn = (
	model: Model<Api>,
	context: Context,
	options?: {
		readonly apiKey?: string;
		readonly maxTokens?: number;
		readonly signal?: AbortSignal;
		/** Stable per-extractor id; providers such as OpenCode reject a request that carries none. */
		readonly sessionId?: string;
		/** Set for reasoning models, some of which reject a call that disables reasoning (Dazzi's GLM 5.3 Flash). */
		readonly reasoning?: "minimal";
	},
) => Promise<AssistantMessage>;

export interface VlmVisualPageExtractorOptions {
	readonly model: Model<Api>;
	readonly apiKey?: string;
	readonly timeoutMs?: number;
	readonly maxTokens?: number;
	/** `"vlm"` for visually rich charts/diagrams (default), or `"ocr"` for remote vision-model OCR transcription. */
	readonly mode?: VisualExtractorKind;
	/** Transient 429 / 5xx / timeout retry count per page call (default 2). */
	readonly maxRetries?: number;
	/** Initial backoff in ms before retrying a rate-limited/transient VLM call (default 750ms). */
	readonly retryBaseMs?: number;
	/** Programmatic seam for tests or custom transports. */
	readonly complete?: VlmCompleteFn;
	/** Optional sleep seam for retry tests. */
	readonly sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
}

function isRetryableVlmError(error: unknown): boolean {
	const message = error instanceof Error ? error.message : String(error);
	return /\b(429|500|502|503|504|529)\b|rate[\s-]?limit|too many requests|overloaded|temporar|econnreset|etimedout|fetch failed/iu.test(
		message,
	);
}

function defaultRetrySleep(ms: number, signal?: AbortSignal): Promise<void> {
	if (ms <= 0) return Promise.resolve();
	return new Promise<void>((resolve, reject) => {
		if (signal?.aborted) {
			reject(signal.reason ?? new Error("Aborted"));
			return;
		}
		const onAbort = () => {
			clearTimeout(timer);
			reject(signal?.reason ?? new Error("Aborted"));
		};
		const timer = setTimeout(() => {
			signal?.removeEventListener("abort", onAbort);
			resolve();
		}, ms);
		signal?.addEventListener("abort", onAbort, { once: true });
	});
}

function extractAssistantText(message: AssistantMessage): string {
	if (message.stopReason === "error") {
		throw new Error(message.errorMessage ?? "VLM visual extraction failed");
	}
	return message.content
		.filter((block): block is { type: "text"; text: string } => block.type === "text")
		.map((block) => block.text)
		.join("\n")
		.trim();
}

function buildVlmUserText(input: VisualExtractInput): string {
	if (isStandaloneImagePath(input.virtualPath)) {
		return [
			`Image file: ${basename(input.virtualPath)}`,
			"Generate a detailed, factual, searchable Markdown description of this image (subjects, objects, scene, colors, visible text/data, and concrete search keywords).",
		].join("\n\n");
	}
	const rawBaseText = input.extractedText?.trim() ?? "";
	const baseText = secretRedactionEnabled() ? redactSecrets(rawBaseText) : rawBaseText;
	const snippet =
		baseText.length > MAX_CONTEXT_TEXT_CHARS
			? `${baseText.slice(0, MAX_CONTEXT_TEXT_CHARS)}\n…(truncated)`
			: baseText;
	const parts = [
		`Document: ${basename(input.virtualPath)} (Page ${input.page})`,
		"Extract all visually rich content (charts, diagrams, figures, complex tables, and embedded/scanned text) from this page image into accurate Markdown.",
	];
	if (snippet.length > 0) {
		parts.push(
			"Reference text already extracted by the base parser (use it to preserve exact spellings/terms, and focus on capturing visual details, data values, layout tables, and image text accurately):",
			snippet,
		);
	}
	return parts.join("\n\n");
}

function cleanExtractedMarkdown(raw: string): string {
	return normalizeMarkdown(
		raw
			.replace(/\r\n?/gu, "\n")
			.split("\n")
			.map((line) => line.trimEnd())
			.join("\n")
			.trim(),
	);
}

/**
 * Create a VLM-backed visual page extractor over any vision-capable pi-ai chat model
 * (OpenRouter, OpenAI, Anthropic, Google, Dazzi Models, or local OpenAI-compatible VLM servers).
 */
export function createVlmVisualPageExtractor(options: VlmVisualPageExtractorOptions): VisualPageExtractor {
	const { model } = options;
	if (!model.input.includes("image")) {
		throw new Error(
			`VLM visual extractor requires a vision-capable model (input must include "image"), received "${model.provider}/${model.id}".`,
		);
	}
	const modelId = `${model.provider}/${model.id}`;
	const mode: VisualExtractorKind = options.mode ?? "vlm";
	const promptVersion = mode === "ocr" ? REMOTE_OCR_PROMPT_VERSION : VLM_PROMPT_VERSION;
	const timeoutMs = options.timeoutMs ?? DEFAULT_VLM_TIMEOUT_MS;
	const maxTokens = options.maxTokens ?? DEFAULT_VLM_MAX_TOKENS;
	const maxRetries = Math.max(0, Math.floor(options.maxRetries ?? DEFAULT_VLM_MAX_RETRIES));
	const retryBaseMs = Math.max(0, options.retryBaseMs ?? DEFAULT_VLM_RETRY_BASE_MS);
	const sleepFn = options.sleep ?? defaultRetrySleep;
	const complete: VlmCompleteFn =
		options.complete ??
		((targetModel, context, callOptions) =>
			completeSimple(targetModel, context, {
				...(callOptions?.apiKey !== undefined ? { apiKey: callOptions.apiKey } : {}),
				...(callOptions?.maxTokens !== undefined ? { maxTokens: callOptions.maxTokens } : {}),
				...(callOptions?.signal !== undefined ? { signal: callOptions.signal } : {}),
				...(callOptions?.sessionId !== undefined ? { sessionId: callOptions.sessionId } : {}),
				...(callOptions?.reasoning !== undefined ? { reasoning: callOptions.reasoning } : {}),
			}));
	// One id per extractor: providers that route by session (OpenCode, `x-opencode-session`) reject a call without it,
	// and a stable id keeps a document's pages on one route.
	const sessionId = `autorag-visual-${randomUUID()}`;

	return {
		kind: mode,
		modelId,
		remote: true,
		fingerprint: `${mode}:${promptVersion}:${modelId}`,
		async extract(input: VisualExtractInput): Promise<VisualExtractResult> {
			const base64 = Buffer.from(
				input.image.data.buffer,
				input.image.data.byteOffset,
				input.image.data.byteLength,
			).toString("base64");
			const standaloneImage = isStandaloneImagePath(input.virtualPath);
			const activeSystemPrompt =
				mode === "ocr" ? REMOTE_OCR_SYSTEM_PROMPT : standaloneImage ? IMAGE_VLM_SYSTEM_PROMPT : VLM_SYSTEM_PROMPT;
			const userText =
				mode === "ocr"
					? standaloneImage
						? `Image file: ${basename(input.virtualPath)}\nTranscribe all visible text, UI elements, labels, handwriting, and tables in this image into accurate Markdown.`
						: `Document: ${basename(input.virtualPath)} (Page ${input.page})\nTranscribe all visible text, handwriting, form fields, and tables on this page into accurate Markdown.`
					: buildVlmUserText(input);
			for (let attempt = 0; ; attempt += 1) {
				if (input.signal?.aborted) throw input.signal.reason ?? new Error("Aborted");
				const controller = new AbortController();
				const onAbort = () => controller.abort(input.signal?.reason);
				input.signal?.addEventListener("abort", onAbort, { once: true });
				const timer = setTimeout(
					() => controller.abort(new Error(`VLM visual extraction timed out after ${timeoutMs}ms`)),
					timeoutMs,
				);
				try {
					const response = await complete(
						model,
						{
							systemPrompt: activeSystemPrompt,
							messages: [
								{
									role: "user",
									timestamp: Date.now(),
									content: [
										{ type: "text", text: userText },
										{ type: "image", data: base64, mimeType: input.image.mimeType },
									],
								},
							],
						},
						{
							...(options.apiKey !== undefined ? { apiKey: options.apiKey } : {}),
							maxTokens,
							signal: controller.signal,
							sessionId,
							// Page reading needs no deliberation; minimal keeps the token budget for the markdown.
							...(model.reasoning ? { reasoning: "minimal" as const } : {}),
						},
					);
					return {
						markdown: cleanExtractedMarkdown(extractAssistantText(response)),
						extractorKind: mode,
						extractorModel: modelId,
					};
				} catch (error) {
					if (input.signal?.aborted || attempt >= maxRetries || !isRetryableVlmError(error)) {
						throw error;
					}
					const delayMs = retryBaseMs * 2 ** attempt;
					await sleepFn(delayMs, input.signal);
				} finally {
					clearTimeout(timer);
					input.signal?.removeEventListener("abort", onAbort);
				}
			}
		},
	};
}

export interface OcrVisualPageExtractorOptions {
	/** Local OCR engine: `"auto"` (PP-OCRv5 for ko/en, Tesseract otherwise), `"kordoc"` (PP-OCRv5), or `"tesseract"`. */
	readonly engine?: LocalOcrEngine;
	readonly languages?: readonly LanguageTag[];
	readonly timeoutMs?: number;
	readonly cachePath?: string;
	/** Programmatic seam for tests or custom OCR engines. */
	readonly ocrProvider?: OcrProvider;
}

function createKordocBuiltinOcrProvider(): OcrProvider {
	return async (pageImage) => {
		const buf = Buffer.from(pageImage.buffer, pageImage.byteOffset, pageImage.byteLength);
		const result = await kordocParse(buf, { ocr: true });
		if (!result.success) {
			throw new Error(result.error || "kordoc built-in PP-OCRv5 failed");
		}
		return result.markdown;
	};
}

/**
 * Create a local OCR-backed visual page extractor.
 * - `engine: "auto"` (default when omitted in runtime) uses kordoc's built-in PP-OCRv5 when all languages are Korean/English,
 *   and Tesseract otherwise.
 * - `engine: "kordoc"` forces kordoc's built-in PP-OCRv5.
 * - `engine: "tesseract"` forces local Tesseract (`tesseract.js`).
 */
export function createOcrVisualPageExtractor(options: OcrVisualPageExtractorOptions = {}): VisualPageExtractor {
	const languages = options.languages && options.languages.length > 0 ? options.languages : DEFAULT_LANGUAGES;
	const langKey = [...new Set(languages)].sort().join("+");
	const requestedEngine: LocalOcrEngine = options.engine ?? (options.ocrProvider !== undefined ? "tesseract" : "auto");
	const resolvedEngine: "kordoc" | "tesseract" =
		options.ocrProvider !== undefined
			? "tesseract"
			: requestedEngine === "kordoc"
				? "kordoc"
				: requestedEngine === "tesseract"
					? "tesseract"
					: languages.every((language) => BUILTIN_OCR_LANGUAGES.has(language))
						? "kordoc"
						: "tesseract";
	const modelId = resolvedEngine === "kordoc" ? `kordoc:pp-ocrv5:${langKey}` : `tesseract:${langKey}`;
	const provider =
		options.ocrProvider ??
		(resolvedEngine === "kordoc"
			? createKordocBuiltinOcrProvider()
			: createTesseractOcrProvider({
					languages,
					timeoutMs: options.timeoutMs,
					cachePath: options.cachePath,
				}));

	return {
		kind: "ocr",
		modelId,
		remote: false,
		fingerprint: `ocr:${OCR_PROMPT_VERSION}:${modelId}`,
		async extract(input: VisualExtractInput): Promise<VisualExtractResult> {
			const raw = await provider(input.image.data, input.page, input.image.mimeType);
			return {
				markdown: cleanExtractedMarkdown(raw),
				extractorKind: "ocr",
				extractorModel: modelId,
			};
		},
	};
}
