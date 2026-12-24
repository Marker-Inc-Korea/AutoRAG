import type { ExtensionFactory, ExtensionUIContext, Theme } from "@earendil-works/pi-coding-agent";
import { truncateToWidth } from "@earendil-works/pi-tui";

export const SEARCH_PROGRESS_WIDGET_KEY = "autorag-search-progress";

const REFRESH_INTERVAL_MS = 100;
const SPINNER_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"] as const;
const MAX_LINES = 8;

export type SearchProgressStatus = "running" | "done" | "failed";

export interface SearchProgressStep {
	readonly id: string;
	readonly label: string;
	readonly model?: string;
	readonly status: SearchProgressStatus;
	readonly detail?: string;
	readonly startedAt: number;
	readonly endedAt?: number;
}

export interface SearchProgressSnapshot {
	readonly active: boolean;
	readonly query: string;
	readonly startedAt: number;
	readonly modelStreaming: boolean;
	readonly steps: readonly SearchProgressStep[];
}

interface MutableStep {
	id: string;
	label: string;
	model?: string;
	status: SearchProgressStatus;
	detail?: string;
	startedAt: number;
	endedAt?: number;
	pending: number;
	successes: number;
	failures: number;
	hits: number;
	counted: boolean;
	firstError?: string;
}

export interface TrackOptions<T> {
	readonly count?: (value: T) => number;
	readonly model?: string;
}

function normalizeStepModel(model: string | undefined): string | undefined {
	const trimmed = model?.trim();
	return trimmed === undefined || trimmed === "" ? undefined : trimmed;
}

export class SearchProgressTracker {
	private active = false;
	private query = "";
	private startedAt = 0;
	private modelStreaming = false;
	private run = 0;
	private steps: MutableStep[] = [];
	private readonly listeners = new Set<(snapshot: SearchProgressSnapshot) => void>();

	private readonly now: () => number;

	constructor(now: () => number = Date.now) {
		this.now = now;
	}

	begin(query: string): void {
		this.run += 1;
		this.active = true;
		this.query = query;
		this.startedAt = this.now();
		this.modelStreaming = false;
		this.steps = [];
		this.emit();
	}

	end(): void {
		if (!this.active) return;
		this.active = false;
		this.modelStreaming = false;
		this.emit();
	}

	setModelStreaming(streaming: boolean): void {
		if (!this.active || this.modelStreaming === streaming) return;
		this.modelStreaming = streaming;
		this.emit();
	}

	beginStep(id: string, label: string, model?: string): void {
		if (!this.active) return;
		this.open(id, label, false, normalizeStepModel(model));
		this.emit();
	}

	endStep(id: string, status: Exclude<SearchProgressStatus, "running">, detail?: string): void {
		if (!this.active) return;
		const step = this.steps.find((entry) => entry.id === id);
		if (step === undefined) return;
		step.status = status;
		step.endedAt = this.now();
		if (detail === undefined) delete step.detail;
		else step.detail = detail;
		this.emit();
	}

	discardStep(id: string): void {
		if (!this.active) return;
		const index = this.steps.findIndex((entry) => entry.id === id);
		if (index < 0) return;
		this.steps.splice(index, 1);
		this.emit();
	}

	async step<T>(
		id: string,
		label: string,
		work: () => Promise<T>,
		detail?: (value: T) => string | undefined,
		model?: string,
	): Promise<T> {
		const run = this.run;
		this.beginStep(id, label, model);
		try {
			const value = await work();
			if (this.run === run) this.endStep(id, "done", detail?.(value));
			return value;
		} catch (error) {
			if (this.run === run) this.endStep(id, "failed", error instanceof Error ? error.message : String(error));
			throw error;
		}
	}

	track<T>(id: string, label: string, work: Promise<T>, options: TrackOptions<T> = {}): Promise<T> {
		if (!this.active) return work;
		const run = this.run;
		const step = this.open(id, label, true, normalizeStepModel(options.model));
		step.pending += 1;
		this.emit();
		const settle = (): void => {
			if (this.run !== run || !this.active) return;
			step.pending -= 1;
			if (step.pending > 0) {
				this.emit();
				return;
			}
			step.endedAt = this.now();
			if (step.failures > 0 && step.successes === 0) {
				step.status = "failed";
				if (step.firstError !== undefined) step.detail = step.firstError;
			} else {
				step.status = "done";
				const parts: string[] = [];
				if (step.counted) parts.push(`${step.hits} ${step.hits === 1 ? "hit" : "hits"}`);
				if (step.failures > 0) parts.push(`${step.failures} failed: ${step.firstError ?? "unknown error"}`);
				if (parts.length > 0) step.detail = parts.join(", ");
			}
			this.emit();
		};
		return work.then(
			(value) => {
				if (this.run === run) {
					step.successes += 1;
					if (options.count !== undefined) {
						step.counted = true;
						step.hits += options.count(value);
					}
				}
				settle();
				return value;
			},
			(error: unknown) => {
				if (this.run === run) {
					step.failures += 1;
					step.firstError ??= error instanceof Error ? error.message : String(error);
				}
				settle();
				throw error;
			},
		);
	}

	snapshot(): SearchProgressSnapshot {
		return {
			active: this.active,
			query: this.query,
			startedAt: this.startedAt,
			modelStreaming: this.modelStreaming,
			steps: this.steps.map(({ id, label, model, status, detail, startedAt, endedAt }) => ({
				id,
				label,
				...(model === undefined ? {} : { model }),
				status,
				startedAt,
				...(detail === undefined ? {} : { detail }),
				...(endedAt === undefined ? {} : { endedAt }),
			})),
		};
	}

	subscribe(listener: (snapshot: SearchProgressSnapshot) => void): () => void {
		this.listeners.add(listener);
		return () => {
			this.listeners.delete(listener);
		};
	}

	private open(id: string, label: string, tracked = false, model?: string): MutableStep {
		const existing = this.steps.find((entry) => entry.id === id);
		if (existing !== undefined && tracked && existing.status === "running") {
			if (model !== undefined) existing.model = model;
			return existing;
		}
		const fresh: MutableStep = {
			id,
			label,
			...(model === undefined ? {} : { model }),
			status: "running",
			startedAt: this.now(),
			pending: 0,
			successes: 0,
			failures: 0,
			hits: 0,
			counted: false,
		};
		if (existing === undefined) this.steps.push(fresh);
		else this.steps[this.steps.indexOf(existing)] = fresh;
		return fresh;
	}

	private emit(): void {
		if (this.listeners.size === 0) return;
		const snapshot = this.snapshot();
		for (const listener of [...this.listeners]) listener(snapshot);
	}
}

export function formatElapsed(ms: number): string {
	const seconds = Math.max(0, Math.floor(ms / 1000));
	if (seconds < 60) return `${seconds}s`;
	return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

export interface SearchProgressPalette {
	readonly accent: (text: string) => string;
	readonly muted: (text: string) => string;
	readonly success: (text: string) => string;
	readonly error: (text: string) => string;
}

export function renderSearchProgress(
	snapshot: SearchProgressSnapshot,
	now: number,
	palette: SearchProgressPalette,
	width: number,
	interruptKey: string,
): string[] {
	const frame = SPINNER_FRAMES[Math.floor(now / 80) % SPINNER_FRAMES.length] ?? SPINNER_FRAMES[0];
	const elapsed = formatElapsed(now - snapshot.startedAt);
	const header = snapshot.modelStreaming
		? palette.muted(`Searching… ${elapsed}`)
		: `${palette.accent(frame)} ${palette.muted(`Searching… ${elapsed}${interruptKey === "" ? "" : ` · ${interruptKey} to stop`}`)}`;

	const stepLine = (step: SearchProgressStep): string => {
		const duration = formatElapsed((step.endedAt ?? now) - step.startedAt);
		const icon =
			step.status === "running"
				? palette.accent(frame)
				: step.status === "done"
					? palette.success("✓")
					: palette.error("✗");
		const model = step.model === undefined ? "" : ` · ${step.model}`;
		const detail = step.detail === undefined ? "" : ` — ${step.detail}`;
		return `  ${icon} ${palette.muted(`${step.label}${model}${detail} · ${duration}`)}`;
	};

	const stepBudget = MAX_LINES - 1;
	let shown = snapshot.steps;
	let hidden = 0;
	if (shown.length > stepBudget) {
		const room = stepBudget - 1;
		const running = snapshot.steps.filter((step) => step.status === "running").slice(-room);
		const chosen = new Set<SearchProgressStep>(running);
		for (let index = snapshot.steps.length - 1; index >= 0 && chosen.size < room; index--) {
			const step = snapshot.steps[index];
			if (step !== undefined) chosen.add(step);
		}
		shown = snapshot.steps.filter((step) => chosen.has(step));
		hidden = snapshot.steps.length - shown.length;
	}
	const lines = [header, ...shown.map(stepLine)];
	if (hidden > 0) lines.push(`  ${palette.muted(`… ${hidden} earlier ${hidden === 1 ? "step" : "steps"}`)}`);
	return lines.map((line) => truncateToWidth(line, width));
}

export function bindSearchProgressWidget(
	ui: Pick<ExtensionUIContext, "setWidget">,
	tracker: SearchProgressTracker,
	interruptKey: () => string,
): () => void {
	let shown = false;
	const sync = (snapshot: SearchProgressSnapshot): void => {
		if (snapshot.active === shown) return;
		shown = snapshot.active;
		if (!snapshot.active) {
			ui.setWidget(SEARCH_PROGRESS_WIDGET_KEY, undefined);
			return;
		}
		ui.setWidget(SEARCH_PROGRESS_WIDGET_KEY, (tui, theme: Theme) => {
			const palette: SearchProgressPalette = {
				accent: (text) => theme.fg("accent", text),
				muted: (text) => theme.fg("muted", text),
				success: (text) => theme.fg("success", text),
				error: (text) => theme.fg("error", text),
			};
			const timer = setInterval(() => tui.requestRender(), REFRESH_INTERVAL_MS);
			timer.unref();
			const unsubscribe = tracker.subscribe(() => tui.requestRender());
			return {
				render: (width: number): string[] =>
					renderSearchProgress(tracker.snapshot(), Date.now(), palette, width, interruptKey()),
				invalidate: (): void => undefined,
				dispose: (): void => {
					clearInterval(timer);
					unsubscribe();
				},
			};
		});
	};
	const unsubscribe = tracker.subscribe(sync);
	sync(tracker.snapshot());
	return () => {
		unsubscribe();
		if (shown) {
			shown = false;
			ui.setWidget(SEARCH_PROGRESS_WIDGET_KEY, undefined);
		}
	};
}

export function createSearchProgressExtension(
	tracker: SearchProgressTracker,
	interruptKey: () => string,
): ExtensionFactory {
	return (pi) => {
		let release: (() => void) | undefined;
		pi.on("session_start", (_event, ctx) => {
			release?.();
			release = ctx.hasUI ? bindSearchProgressWidget(ctx.ui, tracker, interruptKey) : undefined;
		});
		pi.on("session_shutdown", () => {
			release?.();
			release = undefined;
		});
		pi.on("agent_start", () => tracker.setModelStreaming(true));
		pi.on("agent_end", () => tracker.setModelStreaming(false));
	};
}
