import { isGfmTableHeader, type ParsedPages, pageRange } from "../parser/pages.ts";

export interface ChunkLocation {
	readonly lineStart: number;
	readonly lineEnd: number;
	readonly pageStart?: number;
	readonly pageEnd?: number;
	readonly section?: string;
}

const ARTICLE_LINE = /^제\s*\d+(?:의\d+)?\s*[조장절관](?:\s|\(|$)/u;
const MARKDOWN_HEADING = /^#{1,6}\s+(.+?)\s*#*$/u;
const MAX_SECTION_CHARS = 80;
const MAX_CONTEXT_CHARS = 120;
const MAX_CONTEXT_VALUE_CHARS = 32;
const EPOCH_SECONDS_THRESHOLD = 100_000_000_000;
const DATE_ONLY_PATTERN = /^(\d{4})-(\d{2})-(\d{2})$/u;
const NUMERIC_TIMESTAMP_PATTERN = /^[+-]?\d+(?:\.\d+)?$/u;

const CHAT_KEYS = ["chatName", "channelName", "guildName"] as const;
const SENDER_KEYS = ["senderNickname", "senderName", "userName", "authorName", "from"] as const;
const TIME_KEYS = ["startedAt", "publishedAt", "timestamp", "date", "createdAt"] as const;

export interface ResultContextFormatOptions {
	readonly locale?: string;
	readonly timeZone?: string;
}

function sectionLabel(line: string): string | undefined {
	const text = line.trim();
	const heading = MARKDOWN_HEADING.exec(text);
	if (heading?.[1] !== undefined) return heading[1].slice(0, MAX_SECTION_CHARS);
	return ARTICLE_LINE.test(text) ? text.slice(0, MAX_SECTION_CHARS) : undefined;
}

function hasEnclosingTableHeader(
	lines: readonly string[],
	rowStart: number,
	header: string,
	delimiter: string,
): boolean {
	if (!(lines[rowStart]?.includes("|") ?? false)) return false;
	let top = rowStart;
	while (top > 0 && lines[top - 1] !== "" && (lines[top - 1]?.includes("|") ?? false)) {
		top--;
	}
	return top + 1 < rowStart && lines[top] === header && lines[top + 1] === delimiter;
}

function findUniqueContiguousMatch(
	lines: readonly string[],
	wanted: readonly string[],
	accept?: (start: number) => boolean,
): { readonly start: number; readonly end: number } | undefined {
	if (wanted.length === 0) return undefined;
	let found: { start: number; end: number } | undefined;
	for (let start = 0; start < lines.length; start++) {
		if (lines[start] !== wanted[0]) continue;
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

export function locateChunk(document: string, chunk: string, pages?: ParsedPages): ChunkLocation | undefined {
	const wanted = chunk
		.split("\n")
		.map((line) => line.trim())
		.filter((line) => line.length > 0);
	if (wanted.length === 0) return undefined;
	const lines = document.split("\n").map((line) => line.trim());

	let found = findUniqueContiguousMatch(lines, wanted);
	if (wanted.length >= 3 && wanted[2]!.includes("|") && isGfmTableHeader(wanted[0]!, wanted[1]!)) {
		const rows = findUniqueContiguousMatch(lines, wanted.slice(2), (start) =>
			hasEnclosingTableHeader(lines, start, wanted[0]!, wanted[1]!),
		);
		if (rows === undefined || (found !== undefined && found.end !== rows.end)) return undefined;
		found ??= rows;
	}
	if (found === undefined) return undefined;

	let section: string | undefined;
	for (let index = found.start; index >= 0 && section === undefined; index--) {
		section = sectionLabel(lines[index] ?? "");
	}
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
