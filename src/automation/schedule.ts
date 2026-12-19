export type AutomationScheduleEvery = "day" | "week" | "month";

export const AUTOMATION_SCHEDULE_EVERY: readonly AutomationScheduleEvery[] = ["day", "week", "month"];

export const DEFAULT_SCHEDULE_AT = "09:00";

export const SCHEDULE_TICK_MS = 60_000;

export interface AutomationSchedule {
	readonly every: AutomationScheduleEvery;
	readonly at: string;
}

const AT_PATTERN = /^([01]\d|2[0-3]):([0-5]\d)$/u;
const SCHEDULE_KEYS: Readonly<Record<string, true>> = { every: true, at: true };

export class AutomationScheduleError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "AutomationScheduleError";
	}
}

export function parseAutomationSchedule(value: unknown, id: string): AutomationSchedule {
	if (typeof value !== "object" || value === null || Array.isArray(value)) {
		throw new AutomationScheduleError(`Automation "${id}.schedule" must be an object`);
	}
	const record = value as Record<string, unknown>;
	for (const key of Object.keys(record)) {
		if (!SCHEDULE_KEYS[key])
			throw new AutomationScheduleError(`Unknown field "${key}" in automation "${id}.schedule"`);
	}
	if (typeof record.every !== "string" || !(AUTOMATION_SCHEDULE_EVERY as readonly string[]).includes(record.every)) {
		throw new AutomationScheduleError(
			`Automation "${id}.schedule.every" must be one of: ${AUTOMATION_SCHEDULE_EVERY.join(", ")} (got ${JSON.stringify(record.every)})`,
		);
	}
	const at = record.at === undefined ? DEFAULT_SCHEDULE_AT : record.at;
	if (typeof at !== "string" || !AT_PATTERN.test(at)) {
		throw new AutomationScheduleError(
			`Automation "${id}.schedule.at" must be a local 24-hour time HH:MM (got ${JSON.stringify(record.at)})`,
		);
	}
	return { every: record.every as AutomationScheduleEvery, at };
}

function atParts(schedule: AutomationSchedule): { hour: number; minute: number } {
	const [hour, minute] = schedule.at.split(":").map(Number);
	return { hour: hour ?? 0, minute: minute ?? 0 };
}

function occurrenceInPeriod(schedule: AutomationSchedule, nowMs: number, periodsBack: number): number {
	const { hour, minute } = atParts(schedule);
	const now = new Date(nowMs);
	if (schedule.every === "day") {
		return new Date(now.getFullYear(), now.getMonth(), now.getDate() - periodsBack, hour, minute).getTime();
	}
	if (schedule.every === "week") {
		const daysSinceMonday = (now.getDay() + 6) % 7;
		return new Date(
			now.getFullYear(),
			now.getMonth(),
			now.getDate() - daysSinceMonday - 7 * periodsBack,
			hour,
			minute,
		).getTime();
	}
	return new Date(now.getFullYear(), now.getMonth() - periodsBack, 1, hour, minute).getTime();
}

export function previousScheduleOccurrence(schedule: AutomationSchedule, nowMs: number): number {
	const current = occurrenceInPeriod(schedule, nowMs, 0);
	return current <= nowMs ? current : occurrenceInPeriod(schedule, nowMs, 1);
}

export function nextScheduleOccurrence(schedule: AutomationSchedule, nowMs: number): number {
	const current = occurrenceInPeriod(schedule, nowMs, 0);
	return current > nowMs ? current : occurrenceInPeriod(schedule, nowMs, -1);
}

export function isScheduleDue(schedule: AutomationSchedule, lastRunMs: number, nowMs: number): boolean {
	return previousScheduleOccurrence(schedule, nowMs) > lastRunMs;
}

export function describeSchedule(schedule: AutomationSchedule): string {
	return `${schedule.every}@${schedule.at}`;
}
