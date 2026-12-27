import { type ChildProcess, spawn } from "node:child_process";
import { win32 } from "node:path";
import { getEnvEntry } from "./controlled-env.ts";

export const TREE_KILL_GRACE_MS = 500;

export function resolveTaskkillCommand(env: NodeJS.ProcessEnv = process.env): string {
	const systemRoot = getEnvEntry(env, "SystemRoot", "win32");
	if (systemRoot !== undefined && systemRoot.length > 0) {
		return win32.join(systemRoot, "System32", "taskkill.exe");
	}
	return "taskkill";
}

export function terminateProcessTree(child: ChildProcess, signal: NodeJS.Signals = "SIGKILL"): boolean {
	const pid = child.pid;
	if (pid === undefined) return false;
	if (process.platform === "win32") {
		const killer = spawn(resolveTaskkillCommand(), ["/pid", String(pid), "/t", "/f"], {
			stdio: "ignore",
			windowsHide: true,
		});
		killer.on("error", () => killDirectChild(child, signal));
		killer.on("close", (code) => {
			if (code !== 0) killDirectChild(child, signal);
		});
		return true;
	}
	try {
		process.kill(-pid, signal);
		return true;
	} catch {
		return killDirectChild(child, signal);
	}
}

export function terminateProcessTreeWithEscalation(
	child: ChildProcess,
	graceMs: number = TREE_KILL_GRACE_MS,
): () => void {
	if (process.platform === "win32") {
		terminateProcessTree(child, "SIGKILL");
		return () => {};
	}
	terminateProcessTree(child, "SIGTERM");
	let cleared = false;
	const timer = setTimeout(
		() => {
			if (!cleared) terminateProcessTree(child, "SIGKILL");
		},
		Math.max(0, graceMs),
	);
	timer.unref?.();
	const cancel = (): void => {
		if (cleared) return;
		cleared = true;
		clearTimeout(timer);
	};
	child.once("close", cancel);
	return cancel;
}

function killDirectChild(child: ChildProcess, signal: NodeJS.Signals): boolean {
	if (child.exitCode !== null || child.signalCode !== null) return false;
	try {
		return child.kill(signal);
	} catch {
		return false;
	}
}
