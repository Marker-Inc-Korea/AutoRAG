import { readFile, stat } from "node:fs/promises";
import { createDefaultParserRegistry, type DefaultParserRegistryOptions } from "../parser/defaults.ts";
import type { ParsedPages } from "../parser/pages.ts";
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
}

export type JitParseFailureReason = "cloud-placeholder" | "too-large" | "unsupported" | "empty" | "parse-failed";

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

function withTimeout<T>(promise: Promise<T>, timeoutMs: number): Promise<T> {
	if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) return promise;
	let timer: ReturnType<typeof setTimeout> | undefined;
	return Promise.race([
		promise.finally(() => {
			if (timer !== undefined) clearTimeout(timer);
		}),
		new Promise<T>((_resolve, reject) => {
			timer = setTimeout(() => {
				reject(new Error(`On-demand parsing timed out after ${timeoutMs}ms`));
			}, timeoutMs);
		}),
	]);
}

export async function parseDocumentOnDemand(
	target: JitParseTarget,
	options: JitParseOptions,
): Promise<JitParseOutcome> {
	const maxBytes = options.maxSourceBytes ?? DEFAULT_MAX_SOURCE_BYTES;
	let fileSize: number;
	try {
		const info = await stat(target.sourcePath);
		if (!info.isFile()) {
			return { ok: false, reason: "unsupported", message: "Path is not a regular file." };
		}
		fileSize = info.size;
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
	try {
		const buffer = await readFile(target.sourcePath);
		const parsed = await withTimeout(
			parser.parse({
				virtualPath,
				sourcePath: target.sourcePath,
				bytes: buffer,
				sizeBytes: fileSize,
			}),
			timeoutMs,
		);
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
			reason: "parse-failed",
			message: error instanceof Error ? error.message : String(error),
		};
	}
}
