import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutomationConfigError, parseAutomations } from "../../src/automation/config.ts";
import { startAutomationDaemon } from "../../src/automation/daemon.ts";
import { type AutomationRunRecord, appendAutomationRunLog } from "../../src/automation/run.ts";
import {
	type AutomationSchedule,
	AutomationScheduleError,
	isScheduleDue,
	nextScheduleOccurrence,
	parseAutomationSchedule,
	previousScheduleOccurrence,
} from "../../src/automation/schedule.ts";

const local = (year: number, month: number, day: number, hour = 0, minute = 0) =>
	new Date(year, month - 1, day, hour, minute).getTime();

const weekly: AutomationSchedule = { every: "week", at: "09:00" };
const monthly: AutomationSchedule = { every: "month", at: "09:00" };
const daily: AutomationSchedule = { every: "day", at: "21:30" };

describe("parseAutomationSchedule", () => {
	it("defaults at to 09:00", () => {
		expect(parseAutomationSchedule({ every: "week" }, "r")).toEqual({ every: "week", at: "09:00" });
	});

	it.each([
		[{ every: "hour" }],
		[{ every: "week", at: "9:00" }],
		[{ every: "week", at: "24:00" }],
		[{ every: "week", cron: "* * * * *" }],
		["week"],
	])("rejects %j", (value) => {
		expect(() => parseAutomationSchedule(value, "r")).toThrow(AutomationScheduleError);
	});
});

describe("schedule occurrences", () => {
	it("finds the latest Monday occurrence at or before now", () => {
		expect(previousScheduleOccurrence(weekly, local(2026, 12, 10, 12))).toBe(local(2026, 12, 7, 9));
		expect(previousScheduleOccurrence(weekly, local(2026, 12, 7, 8, 59))).toBe(local(2026, 11, 30, 9));
		expect(previousScheduleOccurrence(weekly, local(2026, 12, 7, 9))).toBe(local(2026, 12, 7, 9));
	});

	it("finds the next occurrence strictly after now", () => {
		expect(nextScheduleOccurrence(weekly, local(2026, 12, 10, 12))).toBe(local(2026, 12, 14, 9));
		expect(nextScheduleOccurrence(weekly, local(2026, 12, 7, 9))).toBe(local(2026, 12, 14, 9));
		expect(nextScheduleOccurrence(monthly, local(2026, 12, 10))).toBe(local(2027, 1, 1, 9));
		expect(nextScheduleOccurrence(daily, local(2026, 12, 10, 22))).toBe(local(2026, 12, 11, 21, 30));
	});

	it("uses the 1st of the month for monthly schedules, crossing years", () => {
		expect(previousScheduleOccurrence(monthly, local(2027, 1, 1, 8))).toBe(local(2026, 12, 1, 9));
		expect(previousScheduleOccurrence(monthly, local(2027, 1, 15))).toBe(local(2027, 1, 1, 9));
	});

	it("is due only when an occurrence passed after the last run", () => {
		expect(isScheduleDue(weekly, local(2026, 12, 7, 9, 1), local(2026, 12, 10))).toBe(false);
		expect(isScheduleDue(weekly, local(2026, 12, 6), local(2026, 12, 10))).toBe(true);
		expect(isScheduleDue(daily, local(2026, 12, 10, 21, 30), local(2026, 12, 10, 23))).toBe(false);
	});
});

describe("parseAutomations with schedule", () => {
	it("accepts a scheduled run rule without paths", () => {
		const [rule] = parseAutomations({
			automations: [{ id: "weekly", schedule: { every: "week" }, run: ["autorag", "retro", "--last", "week"] }],
		});
		expect(rule?.schedule).toEqual({ every: "week", at: "09:00" });
		expect(rule?.paths).toEqual([]);
	});

	it.each([
		[{ id: "x", schedule: { every: "week" }, paths: ["/tmp"], run: ["true"] }],
		[{ id: "x", schedule: { every: "week" }, agent: { profile: "organizer", task: "t" } }],
		[{ id: "x", schedule: { every: "week" } }],
		[{ id: "x", schedule: { every: "fortnight" }, run: ["true"] }],
	])("rejects %j", (entry) => {
		expect(() => parseAutomations({ automations: [entry] })).toThrow(AutomationConfigError);
	});

	it("still requires paths for file-triggered rules", () => {
		expect(() => parseAutomations({ automations: [{ id: "x", run: ["true"] }] })).toThrow(AutomationConfigError);
	});
});

describe("startAutomationDaemon scheduled rules", () => {
	let home: string;

	beforeEach(() => {
		home = mkdtempSync(join(tmpdir(), "autorag-automation-schedule-"));
		mkdirSync(home, { recursive: true });
		writeFileSync(
			join(home, "automations.json"),
			JSON.stringify({ automations: [{ id: "weekly", schedule: { every: "week", at: "09:00" }, run: ["true"] }] }),
			"utf8",
		);
	});

	afterEach(() => {
		rmSync(home, { recursive: true, force: true });
	});

	function record(startedAtMs: number): AutomationRunRecord {
		return {
			id: "weekly",
			startedAt: new Date(startedAtMs).toISOString(),
			durationMs: 1,
			eventCount: 0,
			filesOverflow: false,
			exitCode: 0,
			signal: null,
			timedOut: false,
			stdout: "",
			stderr: "",
		};
	}

	async function runsWith(now: number): Promise<number> {
		let runs = 0;
		const daemon = await startAutomationDaemon({
			home,
			watchConfigFile: false,
			now: () => now,
			runner: async () => {
				runs++;
				return record(now);
			},
		});
		await new Promise((resolve) => setTimeout(resolve, 0));
		await daemon.stop();
		return runs;
	}

	it("catches up once when an occurrence passed since the logged last run", async () => {
		appendAutomationRunLog(home, record(local(2026, 11, 30, 9)));
		expect(await runsWith(local(2026, 12, 10, 12))).toBe(1);
	});

	it("does not run when the last run is after the latest occurrence", async () => {
		appendAutomationRunLog(home, record(local(2026, 12, 7, 9)));
		expect(await runsWith(local(2026, 12, 10, 12))).toBe(0);
	});

	it("waits for the next occurrence on first start without a run log", async () => {
		expect(await runsWith(local(2026, 12, 10, 12))).toBe(0);
	});
});
