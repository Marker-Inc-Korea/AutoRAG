import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = fileURLToPath(new URL(".", import.meta.url));
const REPO_ROOT = resolve(__dirname, "..", "..");
const E2E_DIR = join(REPO_ROOT, ".autorag-e2e");

const LOCK_DIR = join(E2E_DIR, "locks");
const LOCK_FILE = join(LOCK_DIR, "live-e2e.lock");

export function tryLock(holdMs = 0) {
	mkdirSync(LOCK_DIR, { recursive: true });

	for (let attempt = 0; attempt < 2; attempt++) {
		breakStaleLock();

		try {
			mkdirSync(LOCK_FILE);

			try {
				writeFileSync(join(LOCK_FILE, "pid"), String(process.pid));
			} catch {}

			sleepMs(holdMs);

			rmSync(LOCK_FILE, { recursive: true, force: true });

			return { kind: "acquired" };
		} catch (e) {
		}
	}

	let heldBy = "unknown";
	try {
		const pidPath = join(LOCK_FILE, "pid");
		if (existsSync(pidPath)) {
			heldBy = readFileSync(pidPath, "utf-8").trim();
		}
	} catch {}
	return { kind: "held", reason: "live-e2e-lock-held: lock held by pid " + heldBy };
}

function breakStaleLock() {
	if (!existsSync(LOCK_FILE)) {
		return;
	}

	let pid = 0;
	try {
		const pidPath = join(LOCK_FILE, "pid");
		if (existsSync(pidPath)) {
			pid = Number(readFileSync(pidPath, "utf-8").trim());
		} else {
			return;
		}
	} catch {
		return;
	}

	if (!Number.isFinite(pid) || pid <= 0) {
		rmSync(LOCK_FILE, { recursive: true, force: true });
		return;
	}

	if (pid === process.pid) {
		rmSync(LOCK_FILE, { recursive: true, force: true });
		return;
	}

	if (!isPidAlive(pid)) {
		rmSync(LOCK_FILE, { recursive: true, force: true });
	}
}

function sleepMs(ms) {
	if (ms <= 0) {
		return;
	}
	const end = Date.now() + ms;
	const sentinel = new Int32Array(new SharedArrayBuffer(4));
	let remaining = ms;
	while (remaining > 0) {
		Atomics.wait(sentinel, 0, 0, remaining);
		remaining = end - Date.now();
	}
}

function isPidAlive(pid) {
	try {
		process.kill(pid, 0);
		return true;
	} catch (error) {
		const code = error instanceof Error && "code" in error ? String(error.code) : "";
		return code === "EPERM" || code === "EACCES";
	}
}
