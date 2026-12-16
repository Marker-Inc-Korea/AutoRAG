import { spawn } from "node:child_process";
import { addAbortListener } from "node:events";
import { cpus, constants as osConstants, setPriority, totalmem } from "node:os";
import { abortReason } from "../process/abort-reason.ts";
import { trackLiveChild, untrackLiveChild } from "../process/lifecycle.ts";
import { portableSpawnCommand } from "../process/portable-spawn.ts";
import { terminateProcessTree } from "../process/terminate-tree.ts";

export interface ProcessResult {
	readonly ok: boolean;
	readonly stdout: string;
	readonly stderr: string;
	readonly code: number | null;
	readonly timedOut?: boolean;
}

const TERMINATE_GRACE_MS = 5_000;
const LOW_SPEC_RAM_BYTES = 8 * 1024 ** 3;

function buildMinSyncEnv(env: NodeJS.ProcessEnv | undefined): NodeJS.ProcessEnv | undefined {
	const base = env ?? process.env;
	if (base.LANCE_CPU_THREADS !== undefined) return env;
	if (cpus().length <= 4 || totalmem() <= LOW_SPEC_RAM_BYTES) {
		return { ...base, LANCE_CPU_THREADS: "1" };
	}
	return env;
}

export function spawnProcess(
	command: string,
	args: readonly string[],
	cwd: string,
	options: {
		readonly timeoutMs?: number;
		readonly signal?: AbortSignal;
		readonly env?: NodeJS.ProcessEnv;
		readonly onStdoutLine?: (line: string) => void;
	} = {},
): Promise<ProcessResult> {
	return new Promise((resolve, reject) => {
		const { signal } = options;
		if (signal?.aborted) {
			reject(abortReason(signal));
			return;
		}
		const portable = portableSpawnCommand(command, args);
		const posix = process.platform !== "win32";
		const env = buildMinSyncEnv(options.env);
		const child = spawn(portable.command, [...portable.args], {
			cwd,
			...(env === undefined ? {} : { env }),
			detached: posix,
			stdio: ["ignore", "pipe", "pipe"],
			windowsHide: true,
		});
		if (child.pid !== undefined) {
			try {
				setPriority(child.pid, osConstants.priority.PRIORITY_BELOW_NORMAL);
			} catch {}
		}
		trackLiveChild(child);
		let stdout = "";
		let stderr = "";
		let stdoutLine = "";
		let timedOut = false;
		let childError: string | undefined;
		let escalation: ReturnType<typeof setTimeout> | undefined;
		child.stdout.setEncoding("utf8");
		child.stderr.setEncoding("utf8");
		child.stdout.on("data", (chunk: string) => {
			stdout += chunk;
			if (options.onStdoutLine === undefined) return;
			stdoutLine += chunk;
			let newline = stdoutLine.indexOf("\n");
			while (newline >= 0) {
				options.onStdoutLine(stdoutLine.slice(0, newline).replace(/\r$/, ""));
				stdoutLine = stdoutLine.slice(newline + 1);
				newline = stdoutLine.indexOf("\n");
			}
		});
		child.stderr.on("data", (chunk: string) => {
			stderr += chunk;
		});
		const terminate = (): void => {
			terminateProcessTree(child, "SIGTERM");
			escalation ??= setTimeout(() => terminateProcessTree(child, "SIGKILL"), TERMINATE_GRACE_MS);
		};
		const timer =
			options.timeoutMs !== undefined
				? setTimeout(() => {
						timedOut = true;
						terminate();
					}, options.timeoutMs)
				: undefined;
		const abortListener = signal === undefined ? undefined : addAbortListener(signal, terminate);
		const settle = (): void => {
			clearTimeout(timer);
			clearTimeout(escalation);
			abortListener?.[Symbol.dispose]();
			untrackLiveChild(child);
		};
		child.on("error", (error) => {
			if (child.pid !== undefined) {
				childError = error.message;
				return;
			}
			settle();
			if (signal?.aborted) reject(abortReason(signal));
			else resolve({ ok: false, stdout, stderr: error.message, code: null });
		});
		child.on("close", (code) => {
			if (stdoutLine.length > 0) options.onStdoutLine?.(stdoutLine.replace(/\r$/, ""));
			settle();
			if (signal?.aborted) {
				reject(abortReason(signal));
			} else if (timedOut) {
				resolve({
					ok: false,
					stdout,
					stderr: ["process timed out", stderr, childError].filter(Boolean).join("\n"),
					code: null,
					timedOut: true,
				});
			} else if (childError !== undefined) {
				resolve({ ok: false, stdout, stderr: [stderr, childError].filter(Boolean).join("\n"), code });
			} else {
				resolve({ ok: code === 0, stdout, stderr, code });
			}
		});
	});
}
