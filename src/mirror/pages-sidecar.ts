import { createHash } from "node:crypto";
import { readFileSync, rmSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { basename, dirname, join } from "node:path";
import type { PageSpan, ParsedPages } from "../parser/pages.ts";
import type { OutlineEntry } from "../parser/types.ts";
import { writeFileAtomic } from "./atomic-write.ts";

const SIDECAR_VERSION = 1;

interface PagesSidecar {
	readonly version: typeof SIDECAR_VERSION;
	readonly markdownSha256: string;
	readonly pages?: ParsedPages;
	readonly outline?: readonly OutlineEntry[];
}

export function pagesSidecarPath(mirrorPath: string): string {
	const hash = basename(mirrorPath).replace(/\.md$/u, "");
	const parentDir = dirname(mirrorPath);
	if (basename(parentDir) === "visual") {
		return join(dirname(parentDir), "visual-pages", `${hash}.pages.json`);
	}
	return join(dirname(parentDir), "pages", `${hash}.json`);
}

function digest(markdown: string): string {
	return createHash("sha256").update(markdown).digest("hex");
}

export function writePagesSidecar(
	mirrorPath: string,
	markdown: string,
	pages: ParsedPages | undefined,
	outline?: readonly OutlineEntry[],
): void {
	const path = pagesSidecarPath(mirrorPath);
	const hasOutline = outline !== undefined && outline.length > 0;
	if (pages === undefined && !hasOutline) {
		rmSync(path, { force: true });
		return;
	}
	const sidecar: PagesSidecar = {
		version: SIDECAR_VERSION,
		markdownSha256: digest(markdown),
		...(pages !== undefined ? { pages } : {}),
		...(hasOutline ? { outline } : {}),
	};
	writeFileAtomic(path, JSON.stringify(sidecar));
}

function isPositiveInteger(value: unknown): value is number {
	return typeof value === "number" && Number.isInteger(value) && value > 0;
}

function isSpan(value: unknown): value is PageSpan {
	if (typeof value !== "object" || value === null) return false;
	const span = value as Record<string, unknown>;
	return (
		isPositiveInteger(span.page) &&
		isPositiveInteger(span.lineStart) &&
		isPositiveInteger(span.lineEnd) &&
		span.lineEnd >= span.lineStart
	);
}

function parsePages(value: unknown): ParsedPages | undefined {
	if (typeof value !== "object" || value === null) return undefined;
	const pages = value as Record<string, unknown>;
	if (pages.mode !== "layout" && pages.mode !== "section") return undefined;
	if (!Array.isArray(pages.spans) || pages.spans.length === 0 || !pages.spans.every(isSpan)) return undefined;
	const spans = pages.spans as PageSpan[];
	for (let index = 1; index < spans.length; index++) {
		const previous = spans[index - 1] as PageSpan;
		const current = spans[index] as PageSpan;
		if (current.page <= previous.page || current.lineStart < previous.lineEnd) return undefined;
	}
	const pageCount = isPositiveInteger(pages.pageCount) ? pages.pageCount : undefined;
	return { mode: pages.mode, ...(pageCount !== undefined ? { pageCount } : {}), spans };
}

function parseOutline(value: unknown): readonly OutlineEntry[] | undefined {
	if (!Array.isArray(value) || value.length === 0) return undefined;
	const entries: OutlineEntry[] = [];
	for (const item of value) {
		if (typeof item !== "object" || item === null) continue;
		const entry = item as Record<string, unknown>;
		if (!isPositiveInteger(entry.level) || typeof entry.text !== "string" || entry.text.trim().length === 0) continue;
		const pageNumber = isPositiveInteger(entry.pageNumber) ? entry.pageNumber : undefined;
		const lineStart = isPositiveInteger(entry.lineStart) ? entry.lineStart : undefined;
		entries.push({
			level: Math.min(6, entry.level),
			text: entry.text.trim(),
			...(pageNumber !== undefined ? { pageNumber } : {}),
			...(lineStart !== undefined ? { lineStart } : {}),
		});
	}
	return entries.length > 0 ? entries : undefined;
}

function parseRawSidecar(rawText: string, markdown: string): Record<string, unknown> | undefined {
	let raw: unknown;
	try {
		raw = JSON.parse(rawText);
	} catch {
		return undefined;
	}
	if (typeof raw !== "object" || raw === null) return undefined;
	const sidecar = raw as Record<string, unknown>;
	if (sidecar.version !== SIDECAR_VERSION || sidecar.markdownSha256 !== digest(markdown)) return undefined;
	return sidecar;
}

function readRawSidecar(mirrorPath: string, markdown: string): Record<string, unknown> | undefined {
	try {
		return parseRawSidecar(readFileSync(pagesSidecarPath(mirrorPath), "utf8"), markdown);
	} catch {
		return undefined;
	}
}

async function readRawSidecarAsync(mirrorPath: string, markdown: string): Promise<Record<string, unknown> | undefined> {
	try {
		return parseRawSidecar(await readFile(pagesSidecarPath(mirrorPath), "utf8"), markdown);
	} catch {
		return undefined;
	}
}

export function readPagesSidecar(mirrorPath: string, markdown: string): ParsedPages | undefined {
	const sidecar = readRawSidecar(mirrorPath, markdown);
	return sidecar === undefined ? undefined : parsePages(sidecar.pages);
}

export async function readPagesSidecarAsync(mirrorPath: string, markdown: string): Promise<ParsedPages | undefined> {
	const sidecar = await readRawSidecarAsync(mirrorPath, markdown);
	return sidecar === undefined ? undefined : parsePages(sidecar.pages);
}

export function readOutlineSidecar(mirrorPath: string, markdown: string): readonly OutlineEntry[] | undefined {
	const sidecar = readRawSidecar(mirrorPath, markdown);
	return sidecar === undefined ? undefined : parseOutline(sidecar.outline);
}

export async function readOutlineSidecarAsync(
	mirrorPath: string,
	markdown: string,
): Promise<readonly OutlineEntry[] | undefined> {
	const sidecar = await readRawSidecarAsync(mirrorPath, markdown);
	return sidecar === undefined ? undefined : parseOutline(sidecar.outline);
}
