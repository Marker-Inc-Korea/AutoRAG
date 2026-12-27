import {
	copyFileSync,
	existsSync,
	type FSWatcher,
	mkdirSync,
	statSync,
	truncateSync,
	unwatchFile,
	watch,
	watchFile,
} from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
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
import { AutomationDaemonAlreadyRunningError, automationDaemonLockPath, isAutomationDaemonRunning } from "./lock.ts";
import type { AutomationRunRecord } from "./run.ts";

export { AutomationDaemonAlreadyRunningError, automationDaemonLockPath, isAutomationDaemonRunning };

export const DEFAULT_MAX_RUNS_PER_MINUTE = 20;
export const DEFAULT_MAX_AGENT_RUNS_PER_MINUTE = 6;
const RUNAWAY_WINDOW_MS = 60_000;
const CONFIG_WATCH_DEBOUNCE_MS = 150;
const CONFIG_POLL_FALLBACK_MS = 5_000;
const MAX_DAEMON_LOG_BYTES = 5 * 1024 * 1024;
const DAEMON_LOG_ROTATE_INTERVAL_MS = 5 * 60_000;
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
	readonly onRun?: (automation: Automation, record: AutomationRunRecord) => void;
	readonly onError?: (message: string) => void;
}

export interface AutomationDaemonHandle {
	reload(): Promise<void>;
	stop(): Promise<void>;
}

export function rotateDaemonLogIfOversized(home: string, maxBytes: number = MAX_DAEMON_LOG_BYTES): boolean {
	const logPath = join(home, "automations", "daemon.log");
	try {
		if (!existsSync(logPath) || statSync(logPath).size < maxBytes) return false;
		copyFileSync(logPath, `${logPath}.1`);
		truncateSync(logPath, 0);
		return true;
	} catch {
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

interface SharedRootEntry {
	readonly listeners: Set<(events: readonly AutomationEvent[]) => void>;
	readonly errorListeners: Set<(error: Error) => void>;
	subscription?: AutomationSubscription;
	opening?: Promise<void>;
}

class SharedRootWatcher {
	private readonly backend: AutomationWatcherBackend;
	private readonly roots = new Map<string, SharedRootEntry>();

	constructor(backend: AutomationWatcherBackend) {
		this.backend = backend;
	}

	async subscribe(
		dir: string,
		onEvents: (events: readonly AutomationEvent[]) => void,
		onError: (error: Error) => void,
	): Promise<AutomationSubscription> {
		let entry = this.roots.get(dir);
		if (entry === undefined) {
			entry = { listeners: new Set(), errorListeners: new Set() };
			this.roots.set(dir, entry);
			const activeEntry = entry;
			activeEntry.opening = this.backend(
				dir,
				(events) => {
					for (const listener of activeEntry.listeners) listener(events);
				},
				(error) => {
					for (const listener of activeEntry.errorListeners) listener(error);
				},
			).then(
				(subscription) => {
					activeEntry.subscription = subscription;
				},
				(error) => {
					if (this.roots.get(dir) === activeEntry) this.roots.delete(dir);
					throw error;
				},
			);
		}
		entry.listeners.add(onEvents);
		entry.errorListeners.add(onError);
		try {
			await entry.opening;
		} catch (error) {
			entry.listeners.delete(onEvents);
			entry.errorListeners.delete(onError);
			throw error;
		}
		const targetEntry = entry;
		let released = false;
		return {
			unsubscribe: async () => {
				if (released) return;
				released = true;
				targetEntry.listeners.delete(onEvents);
				targetEntry.errorListeners.delete(onError);
				if (targetEntry.listeners.size === 0 && this.roots.get(dir) === targetEntry) {
					this.roots.delete(dir);
					await targetEntry.subscription?.unsubscribe();
				}
			},
		};
	}

	async closeAll(): Promise<void> {
		const entries = [...this.roots.values()];
		this.roots.clear();
		await Promise.allSettled(
			entries.map(async (entry) => {
				entry.listeners.clear();
				entry.errorListeners.clear();
				await entry.opening?.catch(() => undefined);
				await entry.subscription?.unsubscribe();
			}),
		);
	}
}

interface RuleScheduler {
	stop(): Promise<void>;
}

function createRuleScheduler(deps: {
	readonly automation: Automation;
	readonly home: string;
	readonly sharedWatcher: SharedRootWatcher;
	readonly runner: AutomationRunner;
	readonly maxRunsPerMinute: number;
	readonly verifyRegularFiles: boolean;
	readonly onRun?: (automation: Automation, record: AutomationRunRecord) => void;
	readonly onError: (message: string) => void;
}): Promise<RuleScheduler> {
	const { automation, home, sharedWatcher, runner, verifyRegularFiles, onRun, onError } = deps;
	const maxRunsPerMinute =
		automation.agent === undefined
			? deps.maxRunsPerMinute
			: Math.min(deps.maxRunsPerMinute, DEFAULT_MAX_AGENT_RUNS_PER_MINUTE);
	const pending = new Map<string, AutomationEvent>();
	const recentRuns: number[] = [];
	const subscriptions: AutomationSubscription[] = [];
	const resolvedHome = resolve(home);
	const homePrefix = `${resolvedHome}/`;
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
			if (abs === resolvedHome || abs.startsWith(homePrefix)) continue;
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
				const sub = await sharedWatcher.subscribe(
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

	rotateDaemonLogIfOversized(home);

	const sharedWatcher = new SharedRootWatcher(options.watcher ?? defaultParcelBackend);
	const runner: AutomationRunner =
		options.runner ??
		((automation, events) => runRule(automation, events, { home, env, selfCommand: options.selfCommand }));
	const maxRunsPerMinute = options.maxRunsPerMinute ?? DEFAULT_MAX_RUNS_PER_MINUTE;
	const verifyRegularFiles = options.verifyRegularFiles ?? options.watcher === undefined;
	const onError = options.onError ?? ((msg: string) => process.stderr.write(`[automate] ${msg}\n`));

	let schedulers: RuleScheduler[] = [];
	let stopped = false;
	let reloading: Promise<void> | undefined;
	let reloadPending = false;
	let lastConfigStamp = "";

	const readConfigStamp = (): string => {
		try {
			const s = statSync(configPath);
			return `${s.size}:${s.mtimeMs}`;
		} catch {
			return "missing";
		}
	};

	const startRules = async (automations: readonly Automation[]): Promise<RuleScheduler[]> => {
		const built: RuleScheduler[] = [];
		for (const automation of automations) {
			if (!automation.enabled) continue;
			built.push(
				await createRuleScheduler({
					automation,
					home,
					sharedWatcher,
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

	const reloadOnce = async (): Promise<void> => {
		if (stopped) return;
		lastConfigStamp = readConfigStamp();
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

	const reload = async (): Promise<void> => {
		if (stopped) return;
		if (reloading !== undefined) {
			reloadPending = true;
			await reloading;
			return;
		}
		reloading = (async () => {
			try {
				do {
					reloadPending = false;
					await reloadOnce();
				} while (reloadPending && !stopped);
			} finally {
				reloading = undefined;
			}
		})();
		await reloading;
	};

	try {
		await reload();
	} catch (error) {
		await sharedWatcher.closeAll();
		lock.release();
		throw error;
	}

	const logRotateInterval = setInterval(() => rotateDaemonLogIfOversized(home), DAEMON_LOG_ROTATE_INTERVAL_MS);
	logRotateInterval.unref?.();

	let configWatcher: FSWatcher | undefined;
	let configDebounce: NodeJS.Timeout | undefined;
	let usingPollFallback = false;

	const scheduleConfigReload = (): void => {
		if (stopped) return;
		if (readConfigStamp() === lastConfigStamp) return;
		clearTimeout(configDebounce);
		configDebounce = setTimeout(() => {
			configDebounce = undefined;
			if (readConfigStamp() !== lastConfigStamp) void reload();
		}, CONFIG_WATCH_DEBOUNCE_MS);
		configDebounce.unref?.();
	};

	const watchingConfig = options.watchConfigFile !== false;
	if (watchingConfig) {
		const configName = basename(configPath);
		try {
			configWatcher = watch(dirname(configPath), { persistent: false }, (_eventType, filename) => {
				if (filename === null || filename === undefined || filename === configName) {
					scheduleConfigReload();
				}
			});
			configWatcher.on("error", () => {
				configWatcher?.close();
				configWatcher = undefined;
				if (!stopped && !usingPollFallback) {
					usingPollFallback = true;
					watchFile(configPath, { interval: CONFIG_POLL_FALLBACK_MS, persistent: false }, (curr, prev) => {
						if (curr.mtimeMs !== prev.mtimeMs || curr.size !== prev.size) {
							void reload();
						}
					});
				}
			});
		} catch {
			usingPollFallback = true;
			watchFile(configPath, { interval: CONFIG_POLL_FALLBACK_MS, persistent: false }, (curr, prev) => {
				if (curr.mtimeMs !== prev.mtimeMs || curr.size !== prev.size) {
					void reload();
				}
			});
		}
	}

	return {
		reload,
		async stop(): Promise<void> {
			if (stopped) return;
			stopped = true;
			clearInterval(logRotateInterval);
			clearTimeout(configDebounce);
			configDebounce = undefined;
			if (configWatcher !== undefined) {
				configWatcher.close();
				configWatcher = undefined;
			}
			if (usingPollFallback) {
				unwatchFile(configPath);
				usingPollFallback = false;
			}
			await reloading?.catch(() => undefined);
			const active = schedulers.splice(0);
			await Promise.allSettled(active.map((s) => s.stop()));
			await sharedWatcher.closeAll();
			lock.release();
		},
	};
}
