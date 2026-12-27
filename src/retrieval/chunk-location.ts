import {
	findEnclosingGfmTableHeader,
	isGfmTableHeader,
	isGfmTableRow,
	type ParsedPages,
	pageRange,
} from "../parser/pages.ts";

import { buildSectionIndex, type SectionIndex, sectionAt } from "../parser/sections.ts";

export interface ChunkLocation {
	readonly lineStart: number;
	readonly lineEnd: number;
	readonly pageStart?: number;
	readonly pageEnd?: number;
	readonly section?: string;
}

const MAX_CONTEXT_CHARS = 120;
const MAX_CONTEXT_VALUE_CHARS = 32;
const EPOCH_SECONDS_THRESHOLD = 100_000_000_000;
const DATE_ONLY_PATTERN = /^(\d{4})-(\d{2})-(\d{2})$/u;
const NUMERIC_TIMESTAMP_PATTERN = /^[+-]?\d+(?:\.\d+)?$/u;

const CHAT_KEYS = ["chatName", "channelName", "guildName"] as const;
const SENDER_KEYS = ["senderNickname", "senderName", "userName", "authorName", "from"] as const;
const TIME_KEYS = ["startedAt", "publishedAt", "timestamp", "date", "createdAt"] as const;
const MODIFIED_KEYS = ["sourceMtimeMs", "modifiedAt", "updatedAt"] as const;

export interface ResultContextFormatOptions {
	readonly locale?: string;
	readonly timeZone?: string;
}

export interface ChunkLocationIndex {
	readonly lines: readonly string[];
	readonly startsByLine: ReadonlyMap<string, readonly number[]>;
	readonly sections: SectionIndex;
}

export function buildChunkLocationIndex(document: string): ChunkLocationIndex {
	const lines = document.split("\n").map((line) => line.trim());
	const startsByLine = new Map<string, number[]>();
	for (let index = 0; index < lines.length; index++) {
		const line = lines[index] as string;
		if (line.length === 0) continue;
		const starts = startsByLine.get(line);
		if (starts === undefined) startsByLine.set(line, [index]);
		else starts.push(index);
	}
	return { lines, startsByLine, sections: buildSectionIndex(lines) };
}

function hasEnclosingTableHeader(
	lines: readonly string[],
	rowStart: number,
	header: string,
	delimiter: string,
): boolean {
	const top = findEnclosingGfmTableHeader(lines, rowStart);
	return top !== undefined && lines[top] === header && lines[top + 1] === delimiter;
}

function findUniqueContiguousMatch(
	index: ChunkLocationIndex,
	wanted: readonly string[],
	accept?: (start: number) => boolean,
): { readonly start: number; readonly end: number } | undefined {
	if (wanted.length === 0) return undefined;
	let found: { start: number; end: number } | undefined;
	const lines = index.lines;
	for (const start of index.startsByLine.get(wanted[0]!) ?? []) {
		if (accept !== undefined && !accept(start)) continue;
		let end = start;
		let matched = 1;
		for (let next = start + 1; matched < wanted.length && next < lines.length; next++) {
			if (lines[next] === "") continue;
			if (lines[next] !== wanted[matched]) break;
			matched++;
			end = next;
		}
		if (matched !== wanted.length) continue;
		if (found !== undefined) return undefined;
		found = { start, end };
	}
	return found;
}

export function locateChunkInIndex(
	index: ChunkLocationIndex,
	chunk: string,
	pages?: ParsedPages,
): ChunkLocation | undefined {
	const wanted = chunk
		.split("\n")
		.map((line) => line.trim())
		.filter((line) => line.length > 0);
	if (wanted.length === 0) return undefined;
	const lines = index.lines;

	let found = findUniqueContiguousMatch(index, wanted);
	if (wanted.length >= 3 && isGfmTableRow(wanted[2]!) && isGfmTableHeader(wanted[0]!, wanted[1]!)) {
		const rows = findUniqueContiguousMatch(index, wanted.slice(2), (start) =>
			hasEnclosingTableHeader(lines, start, wanted[0]!, wanted[1]!),
		);
		if (rows === undefined || (found !== undefined && found.end !== rows.end)) return undefined;
		found ??= rows;
	}
	if (found === undefined) return undefined;

	const section = sectionAt(index.sections, found.start);
	const lineStart = found.start + 1;
	const lineEnd = found.end + 1;
	const range = pages?.mode === "layout" ? pageRange(pages, lineStart, lineEnd) : undefined;
	return {
		lineStart,
		lineEnd,
		...(range ?? {}),
		...(section !== undefined ? { section } : {}),
	};
}

export function locateChunk(document: string, chunk: string, pages?: ParsedPages): ChunkLocation | undefined {
	return locateChunkInIndex(buildChunkLocationIndex(document), chunk, pages);
}

export function describeLocation(location: {
	readonly lineStart?: number;
	readonly lineEnd?: number;
	readonly pageStart?: number;
	readonly pageEnd?: number;
	readonly section?: string;
}): string | undefined {
	const parts: string[] = [];
	if (location.lineStart !== undefined) {
		parts.push(
			location.lineEnd !== undefined && location.lineEnd !== location.lineStart
				? `lines ${location.lineStart}-${location.lineEnd}`
				: `line ${location.lineStart}`,
		);
	}
	if (location.pageStart !== undefined) {
		parts.push(
			location.pageEnd !== undefined && location.pageEnd !== location.pageStart
				? `pages ${location.pageStart}-${location.pageEnd}`
				: `page ${location.pageStart}`,
		);
	}
	if (location.section !== undefined) parts.push(`section "${location.section}"`);
	return parts.length > 0 ? parts.join(", ") : undefined;
}

export function locationSuffix(metadata: Readonly<Record<string, unknown>>): string {
	const described = describeMeasuredLocation(metadata);
	return described === undefined ? "" : ` (${described})`;
}

export function resultContextSuffix(
	metadata: Readonly<Record<string, unknown>>,
	options?: ResultContextFormatOptions,
): string {
	const location = describeMeasuredLocation(metadata);
	const sourceContext = describeSourceMetadata(metadata, options);
	const parts = [location, sourceContext].filter((part): part is string => part !== undefined);
	return parts.length === 0 ? "" : ` (${parts.join("; ")})`;
}

function describeMeasuredLocation(metadata: Readonly<Record<string, unknown>>): string | undefined {
	const lineStart = typeof metadata.lineNumber === "number" ? metadata.lineNumber : undefined;
	const lineEnd = typeof metadata.lineEnd === "number" ? metadata.lineEnd : undefined;
	const pageStart = typeof metadata.pageStart === "number" ? metadata.pageStart : undefined;
	const pageEnd = typeof metadata.pageEnd === "number" ? metadata.pageEnd : undefined;
	const section = typeof metadata.section === "string" && metadata.section.length > 0 ? metadata.section : undefined;
	return describeLocation({
		...(lineStart !== undefined ? { lineStart } : {}),
		...(lineEnd !== undefined ? { lineEnd } : {}),
		...(pageStart !== undefined ? { pageStart } : {}),
		...(pageEnd !== undefined ? { pageEnd } : {}),
		...(section !== undefined ? { section } : {}),
	});
}

function describeSourceMetadata(
	metadata: Readonly<Record<string, unknown>>,
	options?: ResultContextFormatOptions,
): string | undefined {
	const parts: string[] = [];
	const chat = firstText(metadata, CHAT_KEYS);
	if (chat !== undefined) parts.push(`chat: ${quoted(chat)}`);

	const sender = firstText(metadata, SENDER_KEYS);
	if (sender !== undefined) parts.push(`from: ${quoted(sender)}`);

	const time = firstTime(metadata, TIME_KEYS, options);
	if (time !== undefined) parts.push(`at: ${quoted(time)}`);
	else {
		const modified = firstTime(metadata, MODIFIED_KEYS, options);
		if (modified !== undefined) parts.push(`modified: ${quoted(modified)}`);
	}

	const subject = firstText(metadata, ["subject"] as const);
	if (subject !== undefined) parts.push(`subject: ${quoted(subject)}`);

	return boundedParts(parts);
}

function firstText(metadata: Readonly<Record<string, unknown>>, keys: readonly string[]): string | undefined {
	for (const key of keys) {
		const value = metadata[key];
		if (typeof value !== "string") continue;
		const compact = compactText(value, MAX_CONTEXT_VALUE_CHARS);
		if (compact.length > 0) return compact;
	}
	return undefined;
}

function firstTime(
	metadata: Readonly<Record<string, unknown>>,
	keys: readonly string[],
	options?: ResultContextFormatOptions,
): string | undefined {
	for (const key of keys) {
		const normalized = normalizeTimestamp(metadata[key], options);
		if (normalized !== undefined) return normalized;
	}
	return undefined;
}

function normalizeTimestamp(value: unknown, options?: ResultContextFormatOptions): string | undefined {
	if (typeof value === "number" && Number.isFinite(value)) {
		return formatDateTime(toEpochMilliseconds(value), options);
	}
	if (typeof value !== "string") return undefined;
	const text = value.trim();
	if (text.length === 0) return undefined;

	const dateOnly = DATE_ONLY_PATTERN.exec(text);
	if (dateOnly !== null) {
		const formatted = formatDateOnly(Number(dateOnly[1]), Number(dateOnly[2]), Number(dateOnly[3]), options?.locale);
		if (formatted !== undefined) return formatted;
	}

	if (NUMERIC_TIMESTAMP_PATTERN.test(text)) {
		const numeric = Number(text);
		if (!Number.isFinite(numeric)) return undefined;
		return formatDateTime(toEpochMilliseconds(numeric), options);
	}

	const parsed = Date.parse(text);
	return Number.isFinite(parsed) ? formatDateTime(parsed, options) : compactText(text, MAX_CONTEXT_VALUE_CHARS);
}

function toEpochMilliseconds(value: number): number {
	return Math.abs(value) < EPOCH_SECONDS_THRESHOLD ? value * 1_000 : value;
}

function formatDateTime(milliseconds: number, options?: ResultContextFormatOptions): string | undefined {
	const date = new Date(milliseconds);
	if (!Number.isFinite(date.getTime())) return undefined;
	const formatted = new Intl.DateTimeFormat(options?.locale, {
		year: "numeric",
		month: "short",
		day: "numeric",
		hour: "numeric",
		minute: "2-digit",
		...(options?.timeZone !== undefined ? { timeZone: options.timeZone } : {}),
	}).format(date);
	return compactText(formatted, MAX_CONTEXT_VALUE_CHARS);
}

function formatDateOnly(year: number, month: number, day: number, locale?: string): string | undefined {
	const date = new Date(Date.UTC(year, month - 1, day));
	if (
		!Number.isFinite(date.getTime()) ||
		date.getUTCFullYear() !== year ||
		date.getUTCMonth() !== month - 1 ||
		date.getUTCDate() !== day
	) {
		return undefined;
	}
	const formatted = new Intl.DateTimeFormat(locale, {
		year: "numeric",
		month: "short",
		day: "numeric",
		timeZone: "UTC",
	}).format(date);
	return compactText(formatted, MAX_CONTEXT_VALUE_CHARS);
}

function quoted(value: string): string {
	return JSON.stringify(value);
}

function compactText(value: string, maxChars: number): string {
	const compact = value.replace(/\s+/gu, " ").trim();
	if (compact.length <= maxChars) return compact;
	return `${compact.slice(0, Math.max(0, maxChars - 1))}…`;
}

function boundedParts(parts: readonly string[]): string | undefined {
	if (parts.length === 0) return undefined;
	const shown: string[] = [];
	for (const part of parts) {
		const candidate = [...shown, part].join(", ");
		if (candidate.length <= MAX_CONTEXT_CHARS) {
			shown.push(part);
			continue;
		}
		if (shown.length === 0) return `${part.slice(0, MAX_CONTEXT_CHARS - 1)}…`;
		break;
	}
	const omitted = shown.length < parts.length;
	return `${shown.join(", ")}${omitted ? "…" : ""}`.slice(0, MAX_CONTEXT_CHARS);
}
