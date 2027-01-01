import { extname } from "node:path";
import { ParseError } from "./errors.ts";
import type { PageSpan, ParsedPages } from "./pages.ts";
import type { OutlineEntry, ParseDiagnostic, ParseInput, ParseOutput } from "./types.ts";

export const PDF_TEXT_FALLBACK_PARSER = "pdfjs-fallback";
export const PDF_TEXT_FALLBACK_REASON = "pdf-text-fallback";
const DEFAULT_PDF_FALLBACK_TIMEOUT_MS = 30_000;

interface PdfJsTextItem {
	readonly str?: unknown;
	readonly hasEOL?: unknown;
	readonly transform?: unknown;
}

interface PdfJsPage {
	getTextContent(): Promise<{ readonly items: readonly PdfJsTextItem[] }>;
}

interface PdfJsOutlineItem {
	readonly title?: unknown;
	readonly dest?: unknown;
	readonly items?: readonly PdfJsOutlineItem[];
}

interface PdfJsDocument {
	readonly numPages: number;
	getPage(pageNumber: number): Promise<PdfJsPage>;
	getOutline?(): Promise<readonly PdfJsOutlineItem[] | null>;
	getDestination?(dest: string): Promise<readonly unknown[] | null>;
	getPageIndex?(ref: unknown): Promise<number>;
}

interface PdfJsLoadingTask {
	readonly promise: Promise<PdfJsDocument>;
	destroy?(): Promise<void>;
}

interface PdfJsModule {
	getDocument(params: Record<string, unknown>): PdfJsLoadingTask;
}

export interface PdfFallbackOptions {
	readonly reason?: string;
	readonly timeoutMs?: number;
	readonly signal?: AbortSignal;
}

export type PdfFallbackFn = (input: ParseInput, options?: PdfFallbackOptions) => Promise<ParseOutput>;

let pdfJsModulePromise: Promise<PdfJsModule> | undefined;

async function loadPdfJs(): Promise<PdfJsModule> {
	pdfJsModulePromise ??= import("pdfjs-dist/legacy/build/pdf.mjs") as Promise<PdfJsModule>;
	return pdfJsModulePromise;
}

export function isPdfVirtualPath(virtualPath: string): boolean {
	return extname(virtualPath).toLowerCase() === ".pdf";
}

function itemY(item: PdfJsTextItem): number | undefined {
	if (!Array.isArray(item.transform) || item.transform.length < 6) return undefined;
	const y = item.transform[5];
	return typeof y === "number" && Number.isFinite(y) ? y : undefined;
}

function itemHeight(item: PdfJsTextItem): number {
	if (!Array.isArray(item.transform) || item.transform.length < 4) return 10;
	const h = Math.abs(Number(item.transform[3] ?? 0)) || Math.abs(Number(item.transform[0] ?? 0));
	return Number.isFinite(h) && h > 0 ? h : 10;
}

function extractPageLines(items: readonly PdfJsTextItem[]): string[] {
	const lines: string[] = [];
	let current = "";
	let prevY: number | undefined;
	let prevHeight = 10;
	const flush = (): void => {
		const trimmed = current.replace(/[ \t]+/gu, " ").trim();
		if (trimmed.length > 0) lines.push(trimmed);
		current = "";
	};
	for (const item of items) {
		if (typeof item.str !== "string") continue;
		const text = item.str;
		const y = itemY(item);
		const height = itemHeight(item);
		if (prevY !== undefined && y !== undefined) {
			const dy = Math.abs(y - prevY);
			const lineGap = Math.max(4, Math.min(prevHeight, height) * 0.6);
			if (dy > lineGap) {
				flush();
			}
		}
		if (text.length > 0) {
			if (current.length > 0 && !current.endsWith(" ") && !text.startsWith(" ")) {
				current += " ";
			}
			current += text;
		}
		if (item.hasEOL === true) {
			flush();
			prevY = undefined;
		} else if (y !== undefined) {
			prevY = y;
			prevHeight = height;
		}
	}
	flush();
	return lines;
}

async function resolveOutlinePage(doc: PdfJsDocument, dest: unknown): Promise<number | undefined> {
	try {
		const resolved = typeof dest === "string" ? await doc.getDestination?.(dest) : Array.isArray(dest) ? dest : null;
		const ref = resolved?.[0];
		if (ref === undefined || ref === null) return undefined;
		if (typeof ref === "number" && Number.isInteger(ref) && ref >= 0) return ref + 1;
		const idx = await doc.getPageIndex?.(ref);
		return typeof idx === "number" && Number.isInteger(idx) && idx >= 0 ? idx + 1 : undefined;
	} catch {
		return undefined;
	}
}

async function extractOutline(
	doc: PdfJsDocument,
	pageStartLines: ReadonlyMap<number, number>,
): Promise<readonly OutlineEntry[] | undefined> {
	let raw: readonly PdfJsOutlineItem[] | null | undefined;
	try {
		raw = await doc.getOutline?.();
	} catch {
		return undefined;
	}
	if (!Array.isArray(raw) || raw.length === 0) return undefined;
	const entries: OutlineEntry[] = [];
	const walk = async (items: readonly PdfJsOutlineItem[], level: number): Promise<void> => {
		for (const item of items) {
			if (entries.length >= 256) return;
			const title = typeof item.title === "string" ? item.title.trim() : "";
			if (title.length > 0) {
				const pageNumber = await resolveOutlinePage(doc, item.dest);
				const line = pageNumber !== undefined ? pageStartLines.get(pageNumber) : undefined;
				entries.push({
					level,
					text: title,
					...(pageNumber === undefined ? {} : { pageNumber }),
					...(line === undefined ? {} : { lineStart: line }),
				});
			}
			if (Array.isArray(item.items) && item.items.length > 0) {
				await walk(item.items, Math.min(6, level + 1));
			}
		}
	};
	await walk(raw, 1);
	return entries.length > 0 ? entries : undefined;
}

function withFallbackTimeout<T>(promise: Promise<T>, timeoutMs: number, signal?: AbortSignal): Promise<T> {
	const hasTimeout = Number.isFinite(timeoutMs) && timeoutMs > 0;
	if (!hasTimeout && signal === undefined) return promise;
	if (signal?.aborted) {
		promise.catch(() => {});
		return Promise.reject(new Error("PDF text fallback aborted"));
	}
	return new Promise<T>((resolve, reject) => {
		let settled = false;
		let timer: ReturnType<typeof setTimeout> | undefined;
		const cleanup = (): void => {
			if (timer !== undefined) {
				clearTimeout(timer);
				timer = undefined;
			}
			signal?.removeEventListener("abort", onAbort);
		};
		const onAbort = (): void => {
			if (settled) return;
			settled = true;
			cleanup();
			reject(new Error("PDF text fallback aborted"));
		};
		if (hasTimeout) {
			timer = setTimeout(() => {
				if (settled) return;
				settled = true;
				cleanup();
				reject(new Error(`PDF text fallback timed out after ${timeoutMs}ms`));
			}, timeoutMs);
		}
		signal?.addEventListener("abort", onAbort, { once: true });
		promise.then(
			(value) => {
				if (settled) return;
				settled = true;
				cleanup();
				resolve(value);
			},
			(error) => {
				if (settled) return;
				settled = true;
				cleanup();
				reject(error);
			},
		);
	});
}

export async function extractPdfTextFallback(
	input: ParseInput,
	options: PdfFallbackOptions = {},
): Promise<ParseOutput> {
	const timeoutMs = options.timeoutMs ?? DEFAULT_PDF_FALLBACK_TIMEOUT_MS;
	const run = async (): Promise<ParseOutput> => {
		const pdfjs = await loadPdfJs();
		const data = new Uint8Array(input.bytes.buffer, input.bytes.byteOffset, input.bytes.byteLength).slice();
		const task = pdfjs.getDocument({
			data,
			useSystemFonts: true,
			disableFontFace: true,
			isEvalSupported: false,
			verbosity: 0,
		});
		try {
			const doc = await task.promise;
			const totalPages = Math.max(0, doc.numPages);
			const allLines: string[] = [];
			const spans: PageSpan[] = [];
			const pageStartLines = new Map<number, number>();

			for (let pageNumber = 1; pageNumber <= totalPages; pageNumber += 1) {
				if (options.signal?.aborted) throw new Error("PDF text fallback aborted");
				const page = await doc.getPage(pageNumber);
				const content = await page.getTextContent();
				const pageLines = extractPageLines(content.items);
				if (pageLines.length === 0) continue;
				if (allLines.length > 0) allLines.push("");
				const lineStart = allLines.length + 1;
				allLines.push(...pageLines);
				const lineEnd = allLines.length;
				pageStartLines.set(pageNumber, lineStart);
				spans.push({ page: pageNumber, lineStart, lineEnd });
			}

			const markdown = allLines.join("\n").trim();
			const pages: ParsedPages | undefined =
				spans.length > 0 ? { mode: "layout", pageCount: totalPages, spans } : undefined;
			const outline = await extractOutline(doc, pageStartLines);
			const detail = options.reason?.trim();
			const diagnostics: readonly ParseDiagnostic[] = [
				{
					code: "parser-warning",
					severity: "warning",
					reason: PDF_TEXT_FALLBACK_REASON,
					message:
						detail && detail.length > 0
							? `Primary PDF parser failed (${detail}); extracted text via fast pdfjs fallback.`
							: "Primary PDF parser failed; extracted text via fast pdfjs fallback.",
				},
			];
			return {
				markdown,
				metadata: { parser: PDF_TEXT_FALLBACK_PARSER, format: "pdf", fallback: "true" },
				...(pages === undefined ? {} : { pages }),
				...(outline === undefined ? {} : { outline }),
				diagnostics,
			};
		} finally {
			await task.destroy?.().catch(() => {});
		}
	};

	try {
		return await withFallbackTimeout(run(), timeoutMs, options.signal);
	} catch (cause) {
		throw new ParseError(PDF_TEXT_FALLBACK_PARSER, input.virtualPath, cause);
	}
}
