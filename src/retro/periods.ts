export type RetroGranularity = "month" | "week" | "day";

export const RETRO_GRANULARITIES: readonly RetroGranularity[] = ["month", "week", "day"];

export const RETRO_MAX_PERIODS = 60;

export interface RetroPeriod {
	readonly label: string;
	readonly since: number;
	readonly until: number;
}

export class RetroPeriodError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "RetroPeriodError";
	}
}

export function parseRetroGranularity(value: string | boolean | undefined, flag = "--by"): RetroGranularity {
	if (value === undefined) return "month";
	if (typeof value === "string" && (RETRO_GRANULARITIES as readonly string[]).includes(value)) {
		return value as RetroGranularity;
	}
	throw new RetroPeriodError(
		`Invalid ${flag} value: "${String(value)}". Use one of: ${RETRO_GRANULARITIES.join(", ")}.`,
	);
}

function pad(value: number): string {
	return String(value).padStart(2, "0");
}

export function localDateLabel(timeMs: number): string {
	const date = new Date(timeMs);
	return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
}

function monthLabel(timeMs: number): string {
	const date = new Date(timeMs);
	return `${date.getFullYear()}-${pad(date.getMonth() + 1)}`;
}

function nextMonthStart(timeMs: number): number {
	const date = new Date(timeMs);
	return new Date(date.getFullYear(), date.getMonth() + 1, 1).getTime();
}

function nextWeekStart(timeMs: number): number {
	const date = new Date(timeMs);
	const daysSinceMonday = (date.getDay() + 6) % 7;
	return new Date(date.getFullYear(), date.getMonth(), date.getDate() - daysSinceMonday + 7).getTime();
}

function nextDayStart(timeMs: number): number {
	const date = new Date(timeMs);
	return new Date(date.getFullYear(), date.getMonth(), date.getDate() + 1).getTime();
}

function startOfDay(timeMs: number): number {
	const date = new Date(timeMs);
	return new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime();
}

export function isSingleDay(since: number, until: number): boolean {
	return startOfDay(since) === since && nextDayStart(since) === until;
}

export function todayRange(nowMs: number): { since: number; until: number } {
	const since = startOfDay(nowMs);
	return { since, until: nextDayStart(since) };
}

export function splitRetroPeriods(since: number, until: number, granularity: RetroGranularity): RetroPeriod[] {
	if (!(since < until)) {
		throw new RetroPeriodError("The retrospective range is empty: --since must be before --until.");
	}
	const next = granularity === "month" ? nextMonthStart : granularity === "week" ? nextWeekStart : nextDayStart;
	const label = granularity === "month" ? monthLabel : localDateLabel;
	const periods: RetroPeriod[] = [];
	let start = since;
	while (start < until) {
		if (periods.length === RETRO_MAX_PERIODS) {
			throw new RetroPeriodError(
				`The range splits into more than ${RETRO_MAX_PERIODS} ${granularity} periods. Narrow --since/--until or use --by month.`,
			);
		}
		const end = Math.min(next(start), until);
		periods.push({ label: label(start), since: start, until: end });
		start = end;
	}
	return periods;
}

export function lastCompletedRange(granularity: RetroGranularity, nowMs: number): { since: number; until: number } {
	const now = new Date(nowMs);
	if (granularity === "day") {
		const until = startOfDay(nowMs);
		return { since: new Date(now.getFullYear(), now.getMonth(), now.getDate() - 1).getTime(), until };
	}
	if (granularity === "month") {
		return {
			since: new Date(now.getFullYear(), now.getMonth() - 1, 1).getTime(),
			until: new Date(now.getFullYear(), now.getMonth(), 1).getTime(),
		};
	}
	const daysSinceMonday = (now.getDay() + 6) % 7;
	return {
		since: new Date(now.getFullYear(), now.getMonth(), now.getDate() - daysSinceMonday - 7).getTime(),
		until: new Date(now.getFullYear(), now.getMonth(), now.getDate() - daysSinceMonday).getTime(),
	};
}

export function retroFileName(since: number, until: number): string {
	return `retro-${localDateLabel(since)}_${localDateLabel(until)}.md`;
}
