import { type ChildProcess, spawn } from "node:child_process";

export const TREE_KILL_GRACE_MS = 500;

// Spawn with detached: true on POSIX so the process group stays addressable as -pid; Windows uses taskkill /t /f and requires detached: false. Default SIGKILL avoids descendants holding inherited stdio pipes open.
export function terminateProcessTree(child: ChildProcess, signal: NodeJS.Signals = "SIGKILL"): boolean {
	const pid = child.pid;
	if (pid === undefined) return false;
	if (process.platform === "win32") {
		const killer = spawn("taskkill", ["/pid", String(pid), "/t", "/f"], { stdio: "ignore", windowsHide: true });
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

function killDirectChild(child: ChildProcess, signal: NodeJS.Signals): boolean {
	if (child.exitCode !== null || child.signalCode !== null) return false;
	try {
		return child.kill(signal);
	} catch {
		return false;
	}
}
