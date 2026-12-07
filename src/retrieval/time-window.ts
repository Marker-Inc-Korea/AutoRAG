import type { RetrievalOptions, RetrievalResult } from "./types.ts";

export interface TimeWindow {
	readonly since?: number;
	readonly until?: number;
}

export class TimeWindowError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "TimeWindowError";
	}
}

export const TIME_WINDOW_FETCH_CEILING = 300;
const TIME_WINDOW_DEFAULT_BASE = 50;

const ISO = /^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d{1,9}))?)?(Z|[+-]\d{2}:?\d{2})?)?$/u;

function daysInMonth(year: number, month: number): number {
	return new Date(Date.UTC(year, month, 0)).getUTCDate();
}

function parseBound(field: "since" | "until", raw: string): number {
	const value = raw.trim();
	const fail = (): never => {
		throw new TimeWindowError(
			`Invalid ${field} "${raw}": expected an ISO-8601 date or datetime such as 2026-09-01, 2026-09-01T09:30, or 2026-09-01T00:00:00+09:00.`,
		);
	};
	const match = ISO.exec(value);
	if (match === null) return fail();
	const year = Number(match[1]);
	const month = Number(match[2]);
	const day = Number(match[3]);
	const hour = match[4] === undefined ? 0 : Number(match[4]);
	const minute = match[5] === undefined ? 0 : Number(match[5]);
	const second = match[6] === undefined ? 0 : Number(match[6]);
	const millis = match[7] === undefined ? 0 : Math.floor(Number(`0.${match[7]}`) * 1000);
	if (month < 1 || month > 12 || day < 1 || day > daysInMonth(year, month)) return fail();
	if (hour > 23 || minute > 59 || second > 59) return fail();
	const offset = match[8];
	if (offset === undefined) {
		const local = new Date(0);
		local.setFullYear(year, month - 1, day);
		local.setHours(hour, minute, second, millis);
		return local.getTime();
	}
	const utc = new Date(0);
	utc.setUTCFullYear(year, month - 1, day);
	utc.setUTCHours(hour, minute, second, millis);
	if (offset === "Z") return utc.getTime();
	const sign = offset.startsWith("-") ? -1 : 1;
	const digits = offset.slice(1).replace(":", "");
	const offsetHours = Number(digits.slice(0, 2));
	const offsetMinutes = Number(digits.slice(2));
	if (offsetHours > 23 || offsetMinutes > 59) return fail();
	return utc.getTime() - sign * (offsetHours * 60 + offsetMinutes) * 60_000;
}

export function parseTimeWindow(input: {
	readonly since?: string | undefined;
	readonly until?: string | undefined;
}): TimeWindow | undefined {
	const sinceRaw = input.since?.trim();
	const untilRaw = input.until?.trim();
	const since = sinceRaw === undefined || sinceRaw === "" ? undefined : parseBound("since", sinceRaw);
	const until = untilRaw === undefined || untilRaw === "" ? undefined : parseBound("until", untilRaw);
	if (since === undefined && until === undefined) return undefined;
	if (since !== undefined && until !== undefined && since >= until) {
		throw new TimeWindowError(
			`Invalid time window: since "${sinceRaw}" must be before until "${untilRaw}" (the window is [since, until)).`,
		);
	}
	return { ...(since === undefined ? {} : { since }), ...(until === undefined ? {} : { until }) };
}

export function windowFromOptions(options: RetrievalOptions): TimeWindow | undefined {
	if (options.since === undefined && options.until === undefined) return undefined;
	return {
		...(options.since === undefined ? {} : { since: options.since }),
		...(options.until === undefined ? {} : { until: options.until }),
	};
}

export function inTimeWindow(timeMs: number, window: TimeWindow): boolean {
	if (window.since !== undefined && timeMs < window.since) return false;
	if (window.until !== undefined && timeMs >= window.until) return false;
	return true;
}

function finite(value: unknown): number | undefined {
	return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

export function resultTimeMs(result: RetrievalResult): number | undefined {
	return finite(result.metadata.publishedAt) ?? finite(result.metadata.sourceMtimeMs);
}

const MIN_EPOCH_MS = 100_000_000_000;

export function parseTimestampMs(value: unknown): number | undefined {
	const trimmed = typeof value === "string" ? value.trim() : value;
	const epoch = typeof trimmed === "string" && /^\d+(?:\.\d+)?$/u.test(trimmed) ? Number(trimmed) : finite(trimmed);
	if (epoch !== undefined) return Math.round(epoch < MIN_EPOCH_MS ? epoch * 1000 : epoch);
	if (typeof trimmed !== "string" || trimmed === "") return undefined;
	return finite(Date.parse(trimmed));
}

export function publishedAtFrom(value: unknown): { publishedAt?: number } {
	const publishedAt = parseTimestampMs(value);
	return publishedAt === undefined ? {} : { publishedAt };
}

export function expandedWindowTopK(topK: number | undefined): number {
	if (topK === undefined) return TIME_WINDOW_DEFAULT_BASE * 5;
	return Math.min(Math.max(topK * 5, topK + 20), Math.max(TIME_WINDOW_FETCH_CEILING, topK));
}

export function describeTimeWindow(window: TimeWindow): string {
	const since = window.since === undefined ? "unbounded" : new Date(window.since).toISOString();
	const until = window.until === undefined ? "unbounded" : new Date(window.until).toISOString();
	return `[${since}, ${until})`;
}

export interface WindowedResults {
	readonly kept: RetrievalResult[];
	readonly untimed: number;
}

export function applyTimeWindow(results: readonly RetrievalResult[], window: TimeWindow): WindowedResults {
	const kept: RetrievalResult[] = [];
	let untimed = 0;
	for (const result of results) {
		const time = resultTimeMs(result);
		if (time === undefined) untimed += 1;
		else if (inTimeWindow(time, window)) kept.push(result);
	}
	return { kept, untimed };
}
