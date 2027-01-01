import { lstat, readFile, stat, utimes } from "node:fs/promises";
import { createDefaultParserRegistry, type DefaultParserRegistryOptions } from "../parser/defaults.ts";
import type { ParsedPages } from "../parser/pages.ts";
import { extractPdfTextFallback, isPdfVirtualPath } from "../parser/pdf-fallback.ts";
import type { ParserRegistry } from "../parser/registry.ts";
import { normalizeMarkdown } from "../parser/text.ts";
import type { OutlineEntry } from "../parser/types.ts";
import { redactSecrets, secretRedactionEnabled } from "../privacy/index.ts";
import { writeFileAtomic } from "./atomic-write.ts";
import { writePagesSidecar } from "./pages-sidecar.ts";
import { DEFAULT_MAX_SOURCE_BYTES } from "./sync.ts";

export interface JitParseTarget {
	readonly sourcePath: string;
	readonly virtualPath?: string;
	readonly mirrorPath?: string;
	readonly pagesMirrorPath?: string;
}

export interface JitParseOptions {
	readonly workspaceRoot: string;
	readonly parserOptions?: DefaultParserRegistryOptions;
	readonly registry?: ParserRegistry;
	readonly maxSourceBytes?: number;
	readonly isCloudPlaceholder?: (sourcePath: string) => Promise<boolean>;
	readonly timeoutMs?: number;
	readonly rejectSymlinks?: boolean;
	readonly signal?: AbortSignal;
}

export type JitParseFailureReason =
	"cloud-placeholder" | "too-large" | "unsupported" | "empty" | "timed-out" | "parse-failed";

export type JitParseOutcome =
	| {
			readonly ok: true;
			readonly markdown: string;
			readonly persistedMirrorPath?: string;
			readonly pagesMirrorPath?: string;
			readonly pages?: ParsedPages;
			readonly outline?: readonly OutlineEntry[];
	  }
	| {
			readonly ok: false;
			readonly reason: JitParseFailureReason;
			readonly message: string;
	  };

const DEFAULT_JIT_PARSE_TIMEOUT_MS = 30_000;
export const DEFAULT_STALE_JIT_PARSE_TIMEOUT_MS = 2_000;

class JitParseTimeoutError extends Error {
	constructor(timeoutMs: number) {
		super(`On-demand parsing timed out after ${timeoutMs}ms`);
		this.name = "JitParseTimeoutError";
	}
}

function withTimeout<T>(promise: Promise<T>, timeoutMs: number, signal?: AbortSignal): Promise<T> {
	const hasTimeout = Number.isFinite(timeoutMs) && timeoutMs > 0;
	if (!hasTimeout && signal === undefined) return promise;
	if (signal?.aborted) {
		promise.catch(() => {});
		return Promise.reject(new Error("On-demand parsing aborted"));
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
			reject(new Error("On-demand parsing aborted"));
		};
		if (hasTimeout) {
			timer = setTimeout(() => {
				if (settled) return;
				settled = true;
				cleanup();
				reject(new JitParseTimeoutError(timeoutMs));
			}, timeoutMs);
		}
		if (signal !== undefined) {
			signal.addEventListener("abort", onAbort, { once: true });
		}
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

export async function parseDocumentOnDemand(
	target: JitParseTarget,
	options: JitParseOptions,
): Promise<JitParseOutcome> {
	const maxBytes = options.maxSourceBytes ?? DEFAULT_MAX_SOURCE_BYTES;
	let fileSize: number;
	let sourceMtimeMs: number;
	try {
		const info = options.rejectSymlinks ? await lstat(target.sourcePath) : await stat(target.sourcePath);
		if (options.rejectSymlinks && info.isSymbolicLink()) {
			return { ok: false, reason: "unsupported", message: "Path is a symbolic link; skipping on-demand parse." };
		}
		if (!info.isFile()) {
			return { ok: false, reason: "unsupported", message: "Path is not a regular file." };
		}
		fileSize = info.size;
		sourceMtimeMs = info.mtimeMs;
	} catch (error) {
		return {
			ok: false,
			reason: "parse-failed",
			message: error instanceof Error ? error.message : String(error),
		};
	}

	if (options.isCloudPlaceholder !== undefined) {
		try {
			if (await options.isCloudPlaceholder(target.sourcePath)) {
				return {
					ok: false,
					reason: "cloud-placeholder",
					message: "File is a cloud placeholder not currently materialized on disk; skipping on-demand download.",
				};
			}
		} catch {}
	}

	if (fileSize > maxBytes) {
		return {
			ok: false,
			reason: "too-large",
			message: `File size (${fileSize} bytes) exceeds on-demand parse limit (${maxBytes} bytes).`,
		};
	}

	const virtualPath = target.virtualPath ?? target.sourcePath;
	const registry = options.registry ?? createDefaultParserRegistry(options.parserOptions);
	const parser = registry.getForVirtualPath(virtualPath);
	if (parser === undefined) {
		return {
			ok: false,
			reason: "unsupported",
			message: `No document parser registered for ${target.sourcePath}.`,
		};
	}

	const timeoutMs = options.timeoutMs ?? options.parserOptions?.fileTimeoutMs ?? DEFAULT_JIT_PARSE_TIMEOUT_MS;
	let buffer: Buffer | undefined;
	try {
		buffer = await readFile(target.sourcePath);
		let parsed: Awaited<ReturnType<typeof parser.parse>>;
		try {
			parsed = await withTimeout(
				parser.parse({
					virtualPath,
					sourcePath: target.sourcePath,
					bytes: buffer,
					sizeBytes: fileSize,
				}),
				timeoutMs,
				options.signal,
			);
		} catch (primaryError) {
			if (
				options.signal?.aborted ||
				!isPdfVirtualPath(virtualPath) ||
				options.parserOptions?.kordoc?.pdfFallback === false
			) {
				throw primaryError;
			}
			const fallbackFn =
				typeof options.parserOptions?.kordoc?.pdfFallback === "function"
					? options.parserOptions.kordoc.pdfFallback
					: extractPdfTextFallback;
			const fallbackTimeoutMs =
				Number.isFinite(timeoutMs) && timeoutMs > 0 ? Math.min(15_000, Math.max(timeoutMs, 5_000)) : 15_000;
			try {
				const fallbackParsed = await fallbackFn(
					{
						virtualPath,
						sourcePath: target.sourcePath,
						bytes: buffer,
						sizeBytes: fileSize,
					},
					{
						reason: primaryError instanceof Error ? primaryError.message : String(primaryError),
						timeoutMs: fallbackTimeoutMs,
						signal: options.signal,
					},
				);
				if (fallbackParsed.markdown.trim().length === 0) throw primaryError;
				parsed = fallbackParsed;
			} catch {
				throw primaryError;
			}
		}
		let markdown = normalizeMarkdown(parsed.markdown);
		if (secretRedactionEnabled()) {
			markdown = redactSecrets(markdown);
		}
		if (markdown.trim().length === 0) {
			return {
				ok: false,
				reason: "empty",
				message: "Parser extracted no text content from this document (it may be scanned images or empty).",
			};
		}
		let persistedMirrorPath: string | undefined;
		if (target.mirrorPath !== undefined) {
			writeFileAtomic(target.mirrorPath, markdown);
			try {
				const writtenStat = await stat(target.mirrorPath);
				if (sourceMtimeMs > writtenStat.mtimeMs) {
					const targetTime = new Date(sourceMtimeMs);
					await utimes(target.mirrorPath, targetTime, targetTime);
				}
			} catch {}
			if (target.pagesMirrorPath !== undefined) {
				writePagesSidecar(target.pagesMirrorPath, markdown, parsed.pages, parsed.outline);
			}
			persistedMirrorPath = target.mirrorPath;
		}
		return {
			ok: true,
			markdown,
			...(persistedMirrorPath !== undefined ? { persistedMirrorPath } : {}),
			...(target.pagesMirrorPath !== undefined ? { pagesMirrorPath: target.pagesMirrorPath } : {}),
			...(parsed.pages !== undefined ? { pages: parsed.pages } : {}),
			...(parsed.outline !== undefined ? { outline: parsed.outline } : {}),
		};
	} catch (error) {
		return {
			ok: false,
			reason: error instanceof JitParseTimeoutError ? "timed-out" : "parse-failed",
			message: error instanceof Error ? error.message : String(error),
		};
	}
}
