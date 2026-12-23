import type { ChildProcess } from "node:child_process";
import { terminateProcessTree } from "./terminate-tree.ts";

const HOST_SIGNALS = ["SIGINT", "SIGTERM", "SIGHUP"] as const;

const liveChildren = new Set<ChildProcess>();
const hostSignalHandlers = new Map<NodeJS.Signals, () => void>();

export function killLiveChildren(): void {
	for (const child of liveChildren) terminateProcessTree(child, "SIGKILL");
}

function killLiveChildrenOnExit(): void {
	for (const child of liveChildren) {
		if (process.platform === "win32") {
			if (child.exitCode === null && child.signalCode === null) {
				try {
					child.kill();
				} catch {}
			}
		} else {
			terminateProcessTree(child, "SIGKILL");
		}
	}
}

function installHostCleanup(): void {
	if (hostSignalHandlers.size > 0) return;
	process.on("exit", killLiveChildrenOnExit);
	for (const signal of HOST_SIGNALS) {
		const handler = (): void => {
			killLiveChildren();
			if (process.listenerCount(signal) === 1) {
				removeHostCleanup();
				if (process.platform === "win32") {
					process.exit(signal === "SIGINT" ? 130 : 143);
				} else {
					process.kill(process.pid, signal);
				}
			}
		};
		hostSignalHandlers.set(signal, handler);
		process.on(signal, handler);
	}
}

function removeHostCleanup(): void {
	process.off("exit", killLiveChildrenOnExit);
	for (const [signal, handler] of hostSignalHandlers) process.off(signal, handler);
	hostSignalHandlers.clear();
}

export function trackLiveChild(child: ChildProcess): void {
	liveChildren.add(child);
	installHostCleanup();
}

export function untrackLiveChild(child: ChildProcess): void {
	liveChildren.delete(child);
	if (liveChildren.size === 0) removeHostCleanup();
}
