import { existsSync, mkdirSync, unwatchFile, watchFile } from "node:fs";
import { join, resolve } from "node:path";
import parcelWatcher from "@parcel/watcher";
import { resolveAutoRAGHome } from "../config/home.ts";
import { acquireFileLock, type FileLockHandle } from "../filesystem/file-lock.ts";
import {
	type Automation,
	type AutomationEvent,
	filterSafeAutomationEvents,
	loadAutomations,
	matchesAutomationPath,
	PACKAGE_BUNDLE_EXCLUDES,
} from "./config.ts";
import { runRule } from "./dispatch.ts";
import { type AutomationRunRecord, readLastAutomationRun } from "./run.ts";
import { isScheduleDue, SCHEDULE_TICK_MS } from "./schedule.ts";

export const DEFAULT_MAX_RUNS_PER_MINUTE = 20;
export const DEFAULT_MAX_AGENT_RUNS_PER_MINUTE = 6;
const RUNAWAY_WINDOW_MS = 60_000;
const CONFIG_POLL_INTERVAL_MS = 1000;
const PARCEL_IGNORED_SEGMENTS = [
	"**/.git/**",
	"**/node_modules/**",
	"**/.autorag/**",
	"**/*.crdownload",
	"**/*.download",
	"**/*.download/**",
	"**/*.part",
	"**/*.partial",
	"**/*.opdownload",
	"**/*.filepart",
	"**/*.tmp",
	"**/~$*",
	"**/.DS_Store",
	...PACKAGE_BUNDLE_EXCLUDES,
];

export interface AutomationSubscription {
	unsubscribe(): Promise<void>;
}

export type AutomationWatcherBackend = (
	dir: string,
	onEvents: (events: readonly AutomationEvent[]) => void,
	onError?: (error: Error) => void,
) => Promise<AutomationSubscription>;

export type AutomationRunner = (
	automation: Automation,
	events: readonly AutomationEvent[],
) => Promise<AutomationRunRecord>;

export interface AutomationDaemonOptions {
	readonly home?: string;
	readonly env?: NodeJS.ProcessEnv;
	readonly selfCommand?: readonly string[];
	readonly watcher?: AutomationWatcherBackend;
	readonly runner?: AutomationRunner;
	readonly maxRunsPerMinute?: number;
	readonly watchConfigFile?: boolean;
	readonly verifyRegularFiles?: boolean;
	readonly now?: () => number;
	readonly scheduleTickMs?: number;
	readonly onRun?: (automation: Automation, record: AutomationRunRecord) => void;
	readonly onError?: (message: string) => void;
}

export interface AutomationDaemonHandle {
	reload(): Promise<void>;
	stop(): Promise<void>;
}

export class AutomationDaemonAlreadyRunningError extends Error {
	constructor(home: string) {
		super(`Automation daemon is already running for ${home}`);
		this.name = "AutomationDaemonAlreadyRunningError";
	}
}

export function automationDaemonLockPath(home: string = resolveAutoRAGHome()): string {
	return join(home, "automations", "daemon.lock");
}

export function isAutomationDaemonRunning(home: string = resolveAutoRAGHome()): boolean {
	const lockPath = automationDaemonLockPath(home);
	if (!existsSync(lockPath)) return false;
	try {
		const handle = acquireFileLock(lockPath, {
			timeoutMs: 0,
			staleMs: 0,
			timeoutError: () => new AutomationDaemonAlreadyRunningError(home),
		});
		handle.release();
		return false;
	} catch (error) {
		if (error instanceof AutomationDaemonAlreadyRunningError) return true;
		return false;
	}
}

const defaultParcelBackend: AutomationWatcherBackend = async (dir, onEvents, onError) => {
	return parcelWatcher.subscribe(
		dir,
		(err, events) => {
			if (err) {
				onError?.(err);
				return;
			}
			onEvents(events.map((ev) => ({ type: ev.type, path: ev.path })));
		},
		{ ignore: PARCEL_IGNORED_SEGMENTS },
	);
};

interface RuleScheduler {
	stop(): Promise<void>;
}

function createRuleScheduler(deps: {
	readonly automation: Automation;
	readonly home: string;
	readonly watcher: AutomationWatcherBackend;
	readonly runner: AutomationRunner;
	readonly maxRunsPerMinute: number;
	readonly verifyRegularFiles: boolean;
	readonly onRun?: (automation: Automation, record: AutomationRunRecord) => void;
	readonly onError: (message: string) => void;
}): Promise<RuleScheduler> {
	const { automation, home, watcher, runner, verifyRegularFiles, onRun, onError } = deps;
	const maxRunsPerMinute =
		automation.agent === undefined
			? deps.maxRunsPerMinute
			: Math.min(deps.maxRunsPerMinute, DEFAULT_MAX_AGENT_RUNS_PER_MINUTE);
	const pending = new Map<string, AutomationEvent>();
	const recentRuns: number[] = [];
	const subscriptions: AutomationSubscription[] = [];
	const homePrefix = `${resolve(home)}/`;
	let timer: NodeJS.Timeout | undefined;
	let inFlight = false;
	let stopped = false;
	let disabled = false;

	const schedule = (): void => {
		if (stopped || disabled || inFlight || pending.size === 0) return;
		clearTimeout(timer);
		timer = setTimeout(fire, automation.debounceMs);
		timer.unref?.();
	};

	const fire = (): void => {
		timer = undefined;
		if (stopped || disabled || inFlight) return;
		const matchedEvents = [...pending.values()].filter((ev) => automation.events.includes(ev.type));
		pending.clear();
		const batch = filterSafeAutomationEvents(matchedEvents, automation.paths, {
			requireExistingRegularFile: verifyRegularFiles,
		});
		if (batch.length === 0) return;

		const now = Date.now();
		while (recentRuns.length > 0 && now - (recentRuns[0] ?? 0) >= RUNAWAY_WINDOW_MS) {
			recentRuns.shift();
		}
		if (recentRuns.length >= maxRunsPerMinute) {
			disabled = true;
			onError(
				`Automation "${automation.id}" disabled after ${maxRunsPerMinute} runs within 60s (possible self-trigger loop)`,
			);
			return;
		}
		recentRuns.push(now);

		inFlight = true;
		void runner(automation, batch)
			.then((record) => {
				if (!stopped) onRun?.(automation, record);
			})
			.catch((err) => {
				onError(`Automation "${automation.id}" failed: ${err instanceof Error ? err.message : String(err)}`);
			})
			.finally(() => {
				inFlight = false;
				schedule();
			});
	};

	const ingest = (root: string, events: readonly AutomationEvent[]): void => {
		if (stopped || disabled) return;
		let added = false;
		for (const ev of events) {
			const abs = resolve(ev.path);
			if (abs === resolve(home) || abs.startsWith(homePrefix)) continue;
			if (!matchesAutomationPath(automation, root, ev.path)) continue;

			const prev = pending.get(ev.path);
			if (prev?.type === "create" && ev.type === "update") {
			} else if (prev?.type === "create" && ev.type === "delete") {
				pending.delete(ev.path);
				continue;
			} else {
				pending.set(ev.path, ev);
			}
			added = true;
		}
		if (added) schedule();
	};

	return (async () => {
		for (const rawRoot of automation.paths) {
			const root = resolve(rawRoot);
			if (!existsSync(root)) {
				onError(`Automation "${automation.id}": watch path does not exist: ${root}`);
				continue;
			}
			try {
				const sub = await watcher(
					root,
					(evs) => ingest(root, evs),
					(err) => onError(`Automation "${automation.id}" watcher error on ${root}: ${err.message}`),
				);
				subscriptions.push(sub);
			} catch (err) {
				onError(
					`Automation "${automation.id}" failed to watch ${root}: ${err instanceof Error ? err.message : String(err)}`,
				);
			}
		}

		return {
			async stop(): Promise<void> {
				stopped = true;
				clearTimeout(timer);
				timer = undefined;
				pending.clear();
				await Promise.allSettled(subscriptions.splice(0).map((s) => s.unsubscribe()));
			},
		};
	})();
}

function lastRunStartMs(home: string, id: string): number | undefined {
	const startedAt = readLastAutomationRun(home, id)?.startedAt;
	const parsed = startedAt === undefined ? Number.NaN : Date.parse(startedAt);
	return Number.isFinite(parsed) ? parsed : undefined;
}

function createScheduledRule(deps: {
	readonly automation: Automation;
	readonly home: string;
	readonly runner: AutomationRunner;
	readonly now: () => number;
	readonly tickMs: number;
	readonly onRun?: (automation: Automation, record: AutomationRunRecord) => void;
	readonly onError: (message: string) => void;
}): RuleScheduler {
	const { automation, home, runner, now, onRun, onError } = deps;
	const schedule = automation.schedule;
	if (schedule === undefined) throw new Error(`Automation "${automation.id}" has no schedule`);
	let lastRunMs = lastRunStartMs(home, automation.id) ?? now();
	let inFlight = false;
	let stopped = false;

	const tick = (): void => {
		if (stopped || inFlight) return;
		const current = now();
		if (!isScheduleDue(schedule, lastRunMs, current)) return;
		lastRunMs = current;
		inFlight = true;
		void runner(automation, [])
			.then((record) => {
				if (!stopped) onRun?.(automation, record);
			})
			.catch((err) => {
				onError(`Automation "${automation.id}" failed: ${err instanceof Error ? err.message : String(err)}`);
			})
			.finally(() => {
				inFlight = false;
			});
	};

	const interval = setInterval(tick, deps.tickMs);
	interval.unref?.();
	tick();

	return {
		async stop(): Promise<void> {
			stopped = true;
			clearInterval(interval);
		},
	};
}

export async function startAutomationDaemon(options: AutomationDaemonOptions = {}): Promise<AutomationDaemonHandle> {
	const env = options.env ?? process.env;
	const home = resolve(options.home ?? resolveAutoRAGHome(env));
	const configPath = join(home, "automations.json");
	const lockPath = automationDaemonLockPath(home);
	mkdirSync(join(home, "automations"), { recursive: true });

	const lock: FileLockHandle = acquireFileLock(lockPath, {
		timeoutMs: 0,
		staleMs: 0,
		timeoutError: () => new AutomationDaemonAlreadyRunningError(home),
	});

	const watcher = options.watcher ?? defaultParcelBackend;
	const runner: AutomationRunner =
		options.runner ??
		((automation, events) => runRule(automation, events, { home, env, selfCommand: options.selfCommand }));
	const maxRunsPerMinute = options.maxRunsPerMinute ?? DEFAULT_MAX_RUNS_PER_MINUTE;
	const verifyRegularFiles = options.verifyRegularFiles ?? options.watcher === undefined;
	const onError = options.onError ?? ((msg: string) => process.stderr.write(`[automate] ${msg}\n`));
	const now = options.now ?? Date.now;
	const scheduleTickMs = options.scheduleTickMs ?? SCHEDULE_TICK_MS;

	let schedulers: RuleScheduler[] = [];
	let stopped = false;

	const startRules = async (automations: readonly Automation[]): Promise<RuleScheduler[]> => {
		const built: RuleScheduler[] = [];
		for (const automation of automations) {
			if (!automation.enabled) continue;
			if (automation.schedule !== undefined) {
				built.push(
					createScheduledRule({
						automation,
						home,
						runner,
						now,
						tickMs: scheduleTickMs,
						onRun: options.onRun,
						onError,
					}),
				);
				continue;
			}
			built.push(
				await createRuleScheduler({
					automation,
					home,
					watcher,
					runner,
					maxRunsPerMinute,
					verifyRegularFiles,
					onRun: options.onRun,
					onError,
				}),
			);
		}
		return built;
	};

	const reload = async (): Promise<void> => {
		if (stopped) return;
		let automations: Automation[];
		try {
			automations = loadAutomations(configPath, env);
		} catch (error) {
			onError(error instanceof Error ? error.message : String(error));
			return;
		}
		const previous = schedulers.splice(0);
		await Promise.allSettled(previous.map((s) => s.stop()));
		if (stopped) return;
		schedulers = await startRules(automations);
	};

	try {
		await reload();
	} catch (error) {
		lock.release();
		throw error;
	}

	const watchingConfig = options.watchConfigFile !== false;
	if (watchingConfig) {
		watchFile(configPath, { interval: CONFIG_POLL_INTERVAL_MS, persistent: false }, (curr, prev) => {
			if (curr.mtimeMs !== prev.mtimeMs || curr.size !== prev.size) {
				void reload();
			}
		});
	}

	return {
		reload,
		async stop(): Promise<void> {
			if (stopped) return;
			stopped = true;
			if (watchingConfig) unwatchFile(configPath);
			const active = schedulers.splice(0);
			await Promise.allSettled(active.map((s) => s.stop()));
			lock.release();
		},
	};
}
