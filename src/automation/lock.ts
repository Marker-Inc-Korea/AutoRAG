import { existsSync } from "node:fs";
import { join } from "node:path";
import { resolveAutoRAGHome } from "../config/home.ts";
import { acquireFileLock } from "../filesystem/file-lock.ts";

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
