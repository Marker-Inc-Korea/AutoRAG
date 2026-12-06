import type { ChildProcess } from "node:child_process";
import { terminateProcessTree } from "./terminate-tree.ts";

const HOST_SIGNALS = ["SIGINT", "SIGTERM", "SIGHUP"] as const;

const liveChildren = new Set<ChildProcess>();
const hostSignalHandlers = new Map<NodeJS.Signals, () => void>();

function killLiveChildren(): void {
	for (const child of liveChildren) terminateProcessTree(child, "SIGKILL");
}

function installHostCleanup(): void {
	if (hostSignalHandlers.size > 0) return;
	process.on("exit", killLiveChildren);
	for (const signal of HOST_SIGNALS) {
		const handler = (): void => {
			killLiveChildren();
			// Listening for a signal replaces its default "terminate" action. When
			// nothing else listens, restore it so the host still dies from the signal.
			if (process.listenerCount(signal) === 1) {
				removeHostCleanup();
				process.kill(process.pid, signal);
			}
		};
		hostSignalHandlers.set(signal, handler);
		process.on(signal, handler);
	}
}

function removeHostCleanup(): void {
	process.off("exit", killLiveChildren);
	for (const [signal, handler] of hostSignalHandlers) process.off(signal, handler);
	hostSignalHandlers.clear();
}

/**
 * Track a spawned child so it cannot outlive the host: a host exit, and
 * SIGINT/SIGTERM/SIGHUP, kill its process tree. Windows has no process group to
 * signal, so it keeps the parent/child chain `taskkill /t` walks and tracks
 * nothing.
 */
export function trackLiveChild(child: ChildProcess): void {
	if (process.platform === "win32") return;
	liveChildren.add(child);
	installHostCleanup();
}

export function untrackLiveChild(child: ChildProcess): void {
	liveChildren.delete(child);
	if (liveChildren.size === 0) removeHostCleanup();
}
