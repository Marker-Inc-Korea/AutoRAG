import { spawn } from "node:child_process";
import {
	appendFileSync,
	closeSync,
	existsSync,
	fstatSync,
	mkdirSync,
	openSync,
	readFileSync,
	readSync,
	renameSync,
	statSync,
} from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { resolveAutoRAGHome, resolveUserHome } from "../config/home.ts";
import { portableSpawnCommand } from "../process/portable-spawn.ts";
import { TREE_KILL_GRACE_MS, terminateProcessTreeWithEscalation } from "../process/terminate-tree.ts";
import type { Automation, AutomationEvent } from "./config.ts";

export const AUTOMATION_MAX_APPEND_FILES = 100;
const MAX_CAPTURE_BYTES = 16 * 1024;
const MAX_LOG_FILE_BYTES = 1024 * 1024;
const TAIL_READ_BYTES = 64 * 1024;
const POST_KILL_CLOSE_FALLBACK_MS = TREE_KILL_GRACE_MS + 1_000;

export interface AutomationRunRecord {
	readonly id: string;
	readonly startedAt: string;
	readonly durationMs: number;
	readonly eventCount: number;
	readonly files?: readonly AutomationEvent[];
	readonly filesOverflow: boolean;
	readonly exitCode: number | null;
	readonly signal: NodeJS.Signals | null;
	readonly timedOut: boolean;
	readonly stdout: string;
	readonly stderr: string;
	readonly error?: string;
}

export interface RunAutomationOptions {
	readonly home?: string;
	readonly env?: NodeJS.ProcessEnv;
	readonly selfCommand?: readonly string[];
}

export function automationLogPath(home: string = resolveAutoRAGHome(), id: string): string {
	return join(home, "automations", "logs", `${id}.jsonl`);
}

export function appendAutomationRunLog(home: string, record: AutomationRunRecord): void {
	const logPath = automationLogPath(home, record.id);
	mkdirSync(dirname(logPath), { recursive: true });
	try {
		if (existsSync(logPath) && statSync(logPath).size >= MAX_LOG_FILE_BYTES) {
			renameSync(logPath, `${logPath}.1`);
		}
	} catch {}
	appendFileSync(logPath, `${JSON.stringify(record)}\n`, "utf8");
}

function readLastLine(path: string): string | undefined {
	let fd: number;
	try {
		fd = openSync(path, "r");
	} catch {
		return undefined;
	}
	try {
		const size = fstatSync(fd).size;
		if (size === 0) return undefined;
		const windowSize = Math.min(size, TAIL_READ_BYTES);
		const start = size - windowSize;
		const buffer = Buffer.allocUnsafe(windowSize);
		const bytesRead = readSync(fd, buffer, 0, windowSize, start);
		const text = buffer.subarray(0, bytesRead).toString("utf8").trimEnd();
		if (text.length === 0) return undefined;
		const lastNewline = text.lastIndexOf("\n");
		if (lastNewline >= 0) return text.slice(lastNewline + 1);
		if (start === 0) return text;
	} finally {
		closeSync(fd);
	}
	const full = readFileSync(path, "utf8").trimEnd();
	const lastNewline = full.lastIndexOf("\n");
	return lastNewline >= 0 ? full.slice(lastNewline + 1) : full || undefined;
}

export function readLastAutomationRun(home: string, id: string): AutomationRunRecord | undefined {
	const logPath = automationLogPath(home, id);
	if (!existsSync(logPath)) return undefined;
	const last = readLastLine(logPath);
	if (!last) return undefined;
	try {
		return JSON.parse(last) as AutomationRunRecord;
	} catch {
		return undefined;
	}
}

export function autoragCliCommand(): readonly string[] {
	let dir = dirname(fileURLToPath(import.meta.url));
	for (let depth = 0; depth < 6; depth += 1) {
		for (const entry of [join(dir, "dist", "cli", "index.js"), join(dir, "src", "cli", "index.ts")]) {
			if (existsSync(join(dir, "package.json")) && existsSync(entry)) return [process.execPath, entry];
		}
		const parent = dirname(dir);
		if (parent === dir) break;
		dir = parent;
	}
	return ["autorag"];
}

function resolveSpawnArgv(
	run: readonly string[],
	events: readonly AutomationEvent[],
	appendFiles: boolean,
	selfCommand: readonly string[],
): { readonly command: string; readonly args: readonly string[]; readonly filesOverflow: boolean } {
	let head: readonly string[];
	if (run[0] === "autorag") {
		head = [...selfCommand, ...run.slice(1)];
	} else if (run[0] === "node") {
		head = [process.execPath, ...run.slice(1)];
	} else {
		head = run;
	}

	const filesOverflow = appendFiles && events.length > AUTOMATION_MAX_APPEND_FILES;
	const fileArgs = appendFiles ? events.slice(0, AUTOMATION_MAX_APPEND_FILES).map((ev) => ev.path) : [];
	const [rawCmd, ...rawArgs] = [...head, ...fileArgs];
	const portable = portableSpawnCommand(rawCmd, rawArgs);
	return { command: portable.command, args: portable.args, filesOverflow };
}

function appendBounded(current: string, chunk: Buffer): string {
	const next = current + chunk.toString("utf8");
	return next.length <= MAX_CAPTURE_BYTES ? next : next.slice(next.length - MAX_CAPTURE_BYTES);
}

export async function runAutomation(
	automation: Automation,
	events: readonly AutomationEvent[],
	options: RunAutomationOptions = {},
): Promise<AutomationRunRecord> {
	const run = automation.run;
	if (run === undefined) throw new Error(`Automation "${automation.id}" has no run command`);
	const env = options.env ?? process.env;
	const home = options.home ?? resolveAutoRAGHome(env);
	const selfCommand = options.selfCommand ?? autoragCliCommand();
	const { command, args, filesOverflow } = resolveSpawnArgv(run, events, automation.appendFiles, selfCommand);
	const cwd = existsSync(automation.paths[0]) ? automation.paths[0] : resolveUserHome(env);
	const startedAtMs = Date.now();
	const startedAt = new Date(startedAtMs).toISOString();

	const childEnv: NodeJS.ProcessEnv = {
		...env,
		AUTORAG_AUTOMATION_ID: automation.id,
		AUTORAG_EVENT_COUNT: String(events.length),
		...(filesOverflow ? { AUTORAG_FILES_OVERFLOW: "true" } : {}),
	};

	let resolve!: (record: AutomationRunRecord) => void;
	const promise = new Promise<AutomationRunRecord>((r) => {
		resolve = r;
	});
	let stdout = "";
	let stderr = "";
	let timedOut = false;
	let settled = false;

	const recordedFiles: readonly AutomationEvent[] = events
		.slice(0, AUTOMATION_MAX_APPEND_FILES)
		.map((ev) => ({ type: ev.type, path: ev.path }));

	let cancelKillEscalation: (() => void) | undefined;
	let fallbackCloseTimer: NodeJS.Timeout | undefined;

	const finish = (exitCode: number | null, signal: NodeJS.Signals | null, error?: string): void => {
		if (settled) return;
		settled = true;
		clearTimeout(timer);
		if (fallbackCloseTimer !== undefined) {
			clearTimeout(fallbackCloseTimer);
			fallbackCloseTimer = undefined;
		}
		cancelKillEscalation?.();
		const record: AutomationRunRecord = {
			id: automation.id,
			startedAt,
			durationMs: Math.max(0, Date.now() - startedAtMs),
			eventCount: events.length,
			...(recordedFiles.length > 0 ? { files: recordedFiles } : {}),
			filesOverflow,
			exitCode: timedOut ? null : exitCode,
			signal,
			timedOut,
			stdout,
			stderr,
			...(error ? { error } : {}),
		};
		appendAutomationRunLog(home, record);
		resolve(record);
	};

	const child = spawn(command, args, {
		cwd,
		env: childEnv,
		stdio: ["pipe", "pipe", "pipe"],
		detached: process.platform !== "win32",
		windowsHide: true,
	});

	const timer = setTimeout(() => {
		timedOut = true;
		cancelKillEscalation = terminateProcessTreeWithEscalation(child, TREE_KILL_GRACE_MS);
		fallbackCloseTimer = setTimeout(() => {
			finish(null, "SIGKILL");
		}, POST_KILL_CLOSE_FALLBACK_MS);
		fallbackCloseTimer.unref?.();
	}, automation.timeoutMs);
	timer.unref?.();

	child.stdout.on("data", (chunk: Buffer) => {
		stdout = appendBounded(stdout, chunk);
	});
	child.stderr.on("data", (chunk: Buffer) => {
		stderr = appendBounded(stderr, chunk);
	});
	child.stdin.on("error", () => {});
	child.stdin.end(`${JSON.stringify(events)}\n`);

	child.on("error", (err) => {
		finish(null, null, err.message);
	});
	child.on("close", (code, sig) => {
		finish(code, sig);
	});

	return promise;
}
