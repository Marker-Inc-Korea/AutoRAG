import { spawn } from "node:child_process";
import { portableSpawnCommand } from "../process/portable-spawn.ts";

export interface CommandResult {
	readonly ok: boolean;
	readonly stdout: string;
	readonly stderr: string;
	readonly code: number | null;
}

/** Runs a program with no shell. `input` goes to its stdin. A missing program rejects with `code: "ENOENT"`. */
export type CommandRunner = (
	command: string,
	args: readonly string[],
	options?: { readonly input?: string; readonly timeoutMs?: number },
) => Promise<CommandResult>;

const RUN_TIMEOUT_MS = 60_000;

export const runCommand: CommandRunner = (command, args, options = {}) =>
	new Promise((resolve, reject) => {
		const portable = portableSpawnCommand(command, args);
		const child = spawn(portable.command, [...portable.args], { stdio: ["pipe", "pipe", "pipe"] });
		let stdout = "";
		let stderr = "";
		let settled = false;
		const timer = setTimeout(() => {
			child.kill("SIGKILL");
		}, options.timeoutMs ?? RUN_TIMEOUT_MS);
		child.stdout.setEncoding("utf8");
		child.stderr.setEncoding("utf8");
		child.stdout.on("data", (chunk: string) => {
			stdout += chunk;
		});
		child.stderr.on("data", (chunk: string) => {
			stderr += chunk;
		});
		child.on("error", (error) => {
			clearTimeout(timer);
			if (settled) return;
			settled = true;
			reject(error);
		});
		child.on("close", (code) => {
			clearTimeout(timer);
			if (settled) return;
			settled = true;
			resolve({ ok: code === 0, stdout, stderr, code });
		});
		child.stdin.on("error", () => undefined);
		child.stdin.end(options.input ?? "");
	});
