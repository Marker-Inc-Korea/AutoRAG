import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { PersistedRefreshProgress } from "../../src/agent/refresh-progress.ts";
import type { IndexReading, IndexState } from "../../src/tui/contract.ts";
import { describeIndex, indexStateFrom, watchIndex } from "../../src/tui/index-state.ts";

const record = (overrides: Partial<PersistedRefreshProgress>): PersistedRefreshProgress => ({
	version: 1,
	runId: "run",
	pid: 1,
	state: "running",
	phase: "parsed",
	startedAt: "2026-12-27T00:00:00.000Z",
	updatedAt: "2026-12-27T00:00:00.000Z",
	...overrides,
});

const reading = (overrides: Partial<IndexReading> = {}): IndexReading => ({
	progress: undefined,
	ownerAlive: false,
	indexBuilt: false,
	engineMissing: false,
	...overrides,
});

const finishedAt = "2026-12-27T01:00:00.000Z";

describe("indexStateFrom", () => {
	it("reports never, a built index without a record, and a missing engine", () => {
		expect(indexStateFrom(reading())).toEqual({ kind: "never" });
		expect(indexStateFrom(reading({ indexBuilt: true }))).toEqual({ kind: "ready" });
		expect(indexStateFrom(reading({ indexBuilt: true, engineMissing: true }))).toEqual({ kind: "engine-missing" });
	});

	it("counts files while parsing and passages while embedding", () => {
		const counts = { scanned: 120, written: 1, deleted: 0, skipped: 0 };
		const parsing = record({ sourceFiles: { total: 400 }, parsedCounts: counts });
		expect(indexStateFrom(reading({ progress: parsing, ownerAlive: true }))).toEqual({
			kind: "running",
			done: 120,
			total: 400,
		});
		const embedding = record({
			phase: "minsync",
			sourceFiles: { total: 400 },
			parsedCounts: counts,
			minsync: { synced: 5, total: 9 },
		});
		expect(indexStateFrom(reading({ progress: embedding, ownerAlive: true }))).toEqual({
			kind: "running",
			done: 5,
			total: 9,
		});
		expect(indexStateFrom(reading({ progress: record({ phase: "lightfind" }), ownerAlive: true }))).toEqual({
			kind: "running",
		});
	});

	it("treats a running record with a dead owner and an aborted run as interrupted", () => {
		expect(indexStateFrom(reading({ progress: record({}) }))).toEqual({ kind: "interrupted" });
		const aborted = record({ state: "failed", error: "Refresh failed: AbortError" });
		expect(indexStateFrom(reading({ progress: aborted }))).toEqual({ kind: "interrupted" });
	});

	it("reports success and failure with their details", () => {
		const success = record({ state: "success", finishedAt, sourceFiles: { total: 4 } });
		expect(indexStateFrom(reading({ progress: success, indexBuilt: true }))).toEqual({
			kind: "ready",
			files: 4,
			finishedAt: Date.parse(finishedAt),
		});
		const failed = record({ state: "failed", error: "disk full\nstack" });
		expect(indexStateFrom(reading({ progress: failed }))).toEqual({ kind: "failed", reason: "disk full stack" });
	});

	it("ignores malformed values", () => {
		const badDate = record({ state: "success", finishedAt: "yesterday" });
		expect(indexStateFrom(reading({ progress: badDate }))).toEqual({ kind: "ready" });
		const badState = { ...record({}), state: "paused" } as unknown as PersistedRefreshProgress;
		expect(indexStateFrom(reading({ progress: badState, indexBuilt: true }))).toEqual({ kind: "ready" });
	});
});

describe("describeIndex", () => {
	it("gives each state a tone and the command that fixes it", () => {
		const states: readonly [IndexState, string, string | undefined][] = [
			[{ kind: "never" }, "warning", "/refresh"],
			[{ kind: "engine-missing" }, "warning", "autorag setup"],
			[{ kind: "running" }, "accent", undefined],
			[{ kind: "ready", files: 4 }, "success", undefined],
			[{ kind: "ready", files: 0 }, "warning", undefined],
			[{ kind: "interrupted" }, "warning", "/refresh"],
			[{ kind: "failed" }, "error", "/refresh"],
		];
		for (const [state, tone, action] of states) {
			const line = describeIndex(state, 0);
			expect([line.tone, line.action]).toEqual([tone, action]);
			expect(line.glyph).not.toBe("");
			expect(line.text).not.toBe("");
		}
	});

	it("shows counts and the age from its input", () => {
		expect(describeIndex({ kind: "running", done: 120, total: 400 }, 0).text).toContain("120/400");
		const at = 1_000_000;
		const age = (ms: number) => describeIndex({ kind: "ready", files: 4, finishedAt: at }, at + ms).text;
		expect(age(120_000)).toContain("2m");
		expect(age(3 * 3_600_000)).toContain("3h");
		expect(age(5 * 86_400_000)).toContain("5d");
		expect(age(-5000)).not.toContain("-");
	});
});

describe("watchIndex", () => {
	beforeEach(() => {
		vi.useFakeTimers();
	});
	afterEach(() => {
		vi.useRealTimers();
	});

	it("reports only changes and polls faster while indexing", () => {
		let current = reading();
		const read = vi.fn(() => current);
		const changes: IndexState[] = [];
		const watcher = watchIndex(read, (state) => changes.push(state));
		expect(watcher.current()).toEqual({ kind: "never" });
		vi.advanceTimersByTime(15_000);
		expect(read).toHaveBeenCalledTimes(2);
		expect(changes).toEqual([]);
		current = reading({ progress: record({}), ownerAlive: true });
		watcher.refresh();
		expect(changes).toEqual([{ kind: "running" }]);
		current = reading({ indexBuilt: true });
		vi.advanceTimersByTime(2000);
		expect(changes).toEqual([{ kind: "running" }, { kind: "ready" }]);
		watcher.stop();
	});

	it("keeps the last state when reading fails", () => {
		let broken = false;
		const onChange = vi.fn();
		const watcher = watchIndex(
			() => {
				if (broken) throw new Error("EACCES");
				return reading({ indexBuilt: true });
			},
			onChange,
			100,
		);
		broken = true;
		vi.advanceTimersByTime(500);
		expect(watcher.current()).toEqual({ kind: "ready" });
		expect(onChange).not.toHaveBeenCalled();
		watcher.stop();
	});

	it("leaves no timer behind and stays silent after stop", () => {
		const read = vi.fn(() => reading());
		const watcher = watchIndex(read, () => undefined);
		watcher.stop();
		watcher.refresh();
		expect(vi.getTimerCount()).toBe(0);
		expect(read).toHaveBeenCalledTimes(1);
	});
});
