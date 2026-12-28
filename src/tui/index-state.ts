import { isDeepStrictEqual } from "node:util";
import type { PersistedRefreshProgress } from "../agent/refresh-progress.ts";
import type { IndexLine, IndexReading, IndexState } from "./contract.ts";
import { GLYPH, oneLine } from "./style.ts";

const RUNNING_POLL_MS = 2000;
const IDLE_POLL_MS = 15_000;
const ABORTED_RUN = /\bAbortError\b/u;

function runningState(progress: PersistedRefreshProgress): IndexState {
	const embedding = progress.phase === "minsync";
	const parsing = progress.phase === "parsed";
	const done = embedding ? progress.minsync?.synced : parsing ? progress.parsedCounts?.scanned : undefined;
	const total = embedding ? progress.minsync?.total : parsing ? progress.sourceFiles?.total : undefined;
	if (done === undefined || total === undefined || total <= 0) return { kind: "running" };
	return { kind: "running", done: Math.min(done, total), total };
}

function finishedState(progress: PersistedRefreshProgress): IndexState {
	const files = progress.sourceFiles?.total;
	const finishedAt = Date.parse(progress.finishedAt ?? "");
	return {
		kind: "ready",
		...(files === undefined ? {} : { files }),
		...(Number.isNaN(finishedAt) ? {} : { finishedAt }),
	};
}

export function indexStateFrom(reading: IndexReading): IndexState {
	const { progress, ownerAlive, indexBuilt, engineMissing } = reading;
	if (progress?.state === "running" && ownerAlive) return runningState(progress);
	if (engineMissing) return { kind: "engine-missing" };
	if (progress?.state === "running") return { kind: "interrupted" };
	if (progress?.state === "success") return finishedState(progress);
	if (progress?.state === "failed") {
		if (progress.error === undefined) return { kind: "failed" };
		if (ABORTED_RUN.test(progress.error)) return { kind: "interrupted" };
		return { kind: "failed", reason: oneLine(progress.error) };
	}
	return indexBuilt ? { kind: "ready" } : { kind: "never" };
}

function age(ms: number): string {
	const minutes = Math.floor(ms / 60_000);
	if (minutes < 1) return "just now";
	if (minutes < 60) return `${minutes}m ago`;
	const hours = Math.floor(minutes / 60);
	return hours < 24 ? `${hours}h ago` : `${Math.floor(hours / 24)}d ago`;
}

function describeReady(files: number | undefined, finishedAt: number | undefined, now: number): IndexLine {
	const count = files === undefined ? "ready" : `${files} ${files === 1 ? "file" : "files"}`;
	const text = finishedAt === undefined ? count : `${count} ${GLYPH.separator} ${age(now - finishedAt)}`;
	return files === 0
		? { tone: "warning", glyph: GLYPH.missing, text: count }
		: { tone: "success", glyph: GLYPH.ready, text };
}

export function describeIndex(state: IndexState, now: number): IndexLine {
	switch (state.kind) {
		case "never":
			return { tone: "warning", glyph: GLYPH.missing, text: "not built", action: "/refresh" };
		case "engine-missing":
			return { tone: "warning", glyph: GLYPH.missing, text: "engine missing", action: "autorag setup" };
		case "running": {
			const count = state.done === undefined || state.total === undefined ? "" : ` ${state.done}/${state.total}`;
			return { tone: "accent", glyph: GLYPH.busy, text: `indexing${count}` };
		}
		case "ready":
			return describeReady(state.files, state.finishedAt, now);
		case "interrupted":
			return { tone: "warning", glyph: GLYPH.missing, text: "interrupted", action: "/refresh" };
		case "failed":
			return { tone: "error", glyph: GLYPH.failed, text: "failed", action: "/refresh" };
	}
}

export function watchIndex(
	read: () => IndexReading,
	onChange: (state: IndexState) => void,
	intervalMs?: number,
): { current(): IndexState; refresh(): void; stop(): void } {
	let state: IndexState = { kind: "never" };
	let timer: NodeJS.Timeout | undefined;
	let stopped = false;

	const load = (): boolean => {
		try {
			const next = indexStateFrom(read());
			if (isDeepStrictEqual(next, state)) return false;
			state = next;
			return true;
		} catch {
			return false;
		}
	};
	const schedule = (): void => {
		clearTimeout(timer);
		if (stopped) return;
		timer = setTimeout(refresh, intervalMs ?? (state.kind === "running" ? RUNNING_POLL_MS : IDLE_POLL_MS));
		timer.unref();
	};
	const refresh = (): void => {
		if (stopped) return;
		const changed = load();
		schedule();
		if (changed) onChange(state);
	};

	load();
	schedule();
	return {
		current: () => state,
		refresh,
		stop: () => {
			stopped = true;
			clearTimeout(timer);
		},
	};
}
