import { existsSync, readdirSync, readFileSync } from "node:fs";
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

export function readAutomationDaemonPids(home: string = resolveAutoRAGHome()): number[] {
	const lockPath = automationDaemonLockPath(home);
	let names: string[];
	try {
		names = readdirSync(lockPath).filter((name) => name.startsWith("owner-") && name.endsWith(".json"));
	} catch {
		return [];
	}
	const pids = new Set<number>();
	for (const name of names) {
		try {
			const parsed: unknown = JSON.parse(readFileSync(join(lockPath, name), "utf8"));
			if (
				typeof parsed === "object" &&
				parsed !== null &&
				!Array.isArray(parsed) &&
				typeof (parsed as { pid?: unknown }).pid === "number" &&
				Number.isInteger((parsed as { pid: number }).pid) &&
				(parsed as { pid: number }).pid > 0
			) {
				pids.add((parsed as { pid: number }).pid);
			}
		} catch {}
	}
	return [...pids];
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
