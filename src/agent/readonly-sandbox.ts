import { spawn, spawnSync } from "node:child_process";
import { constants, existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync, statSync } from "node:fs";
import { access as fsAccess } from "node:fs/promises";
import { constants as osConstants, tmpdir } from "node:os";
import { dirname, isAbsolute, join, resolve } from "node:path";
import type { BashOperations } from "@earendil-works/pi-coding-agent";
import { isGlobExclusion } from "../filesystem/path-exclusions.ts";
import {
	buildWindowsLowIlInvocation,
	prepareWindowsReadOnlySandbox,
	type WindowsSandboxPrepareOptions,
} from "./readonly-sandbox-win.ts";

export type ReadOnlySandboxBackend = "seatbelt" | "bwrap" | "windows-low-il" | "unavailable";

export interface ReadOnlySandboxInfo {
	readonly backend: ReadOnlySandboxBackend;
	readonly scratchDir: string;
	readonly unavailableReason?: string;
}

export interface ReadOnlySandbox {
	readonly backend: ReadOnlySandboxBackend;
	readonly scratchDir: string;
	readonly unavailableReason?: string;
	readonly operations: BashOperations;
	readonly powerShellOperations: BashOperations;
	dispose(): void;
}

export interface ReadOnlySandboxOptions {
	readonly platform?: NodeJS.Platform;
	readonly scratchDir?: string;
	readonly shellPath?: string;
	readonly probeBinary?: (name: string) => string | undefined;
	readonly runWindowsSetupCommand?: WindowsSandboxPrepareOptions["runCommand"];
	readonly extraWritablePaths?: readonly string[];
	readonly deniedReadPaths?: readonly string[];
}

const SEATBELT_BIN = "/usr/bin/sandbox-exec";

export function escapeSeatbeltString(value: string): string {
	return value.replaceAll("\\", "\\\\").replaceAll('"', '\\"');
}

export function buildSeatbeltProfile(
	writableDirs: readonly string[],
	writableFiles: readonly string[] = [],
	deniedReadPaths: readonly string[] = [],
): string {
	const rules: string[] = [
		"(version 1)",
		"(allow default)",
		"(deny file-write*)",
		'(allow file-write* (literal "/dev/null") (literal "/dev/zero") (literal "/dev/tty") (literal "/dev/dtracehelper"))',
		'(allow file-write* (regex #"^/dev/fd/") (regex #"^/dev/ttys"))',
		'(allow file-write-data (literal "/private/tmp"))',
		'(allow file-write* (regex #"^/private/tmp/sh-thd-[0-9]+$"))',
	];
	const seenDirs = new Set<string>();
	for (const raw of writableDirs) {
		for (const candidate of canonicalVariants(raw)) {
			if (seenDirs.has(candidate)) continue;
			seenDirs.add(candidate);
			rules.push(`(allow file-write* (subpath "${escapeSeatbeltString(candidate)}"))`);
		}
	}
	const seenFiles = new Set<string>();
	for (const raw of writableFiles) {
		for (const candidate of canonicalVariants(raw)) {
			if (seenFiles.has(candidate)) continue;
			seenFiles.add(candidate);
			rules.push(`(allow file-write* (literal "${escapeSeatbeltString(candidate)}"))`);
		}
	}
	const seenDenied = new Set<string>();
	for (const raw of deniedReadPaths) {
		if (isGlobExclusion(raw)) continue;
		for (const candidate of canonicalVariants(raw)) {
			if (candidate === "/" || seenDenied.has(candidate)) continue;
			seenDenied.add(candidate);
			rules.push(`(deny file-read* (subpath "${escapeSeatbeltString(candidate)}"))`);
		}
	}
	return rules.join("\n");
}

function canonicalVariants(path: string): string[] {
	const resolved = resolve(path);
	const out = [resolved];
	try {
		const real = realpathSync(resolved);
		if (real !== resolved) out.push(real);
	} catch {
		try {
			const parentReal = realpathSync(dirname(resolved));
			const joined = join(parentReal, resolved.slice(dirname(resolved).length + 1));
			if (joined !== resolved) out.push(joined);
		} catch {}
	}
	return out;
}

function defaultProbeBinary(name: string): string | undefined {
	if (isAbsolute(name) || /^[A-Za-z]:[\\/]/u.test(name)) {
		if (process.platform === "win32") {
			return existsSync(name) ? name : undefined;
		}
		const probe = spawnSync(name, ["--help"], { stdio: "ignore", timeout: 3000 });
		return probe.error === undefined ? name : undefined;
	}
	const locator = process.platform === "win32" ? "where" : "which";
	const res = spawnSync(locator, [name], { encoding: "utf8", timeout: 3000, windowsHide: true });
	if (res.status !== 0 || !res.stdout) return undefined;
	const first = res.stdout.trim().split(/\r?\n/)[0]?.trim();
	return first && first.length > 0 ? first : undefined;
}

function probeBwrapUsable(bwrapPath: string): { ok: true } | { ok: false; reason: string } {
	const probe = spawnSync(bwrapPath, ["--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--", "/bin/true"], {
		encoding: "utf8",
		timeout: 5000,
	});
	if (probe.status === 0 && probe.error === undefined) return { ok: true };
	const detail =
		probe.error?.message ??
		(probe.stderr?.trim() || probe.stdout?.trim() || `exit code ${probe.status ?? "unknown"}`);
	return { ok: false, reason: `bwrap (${bwrapPath}) cannot create a read-only mount namespace: ${detail}` };
}

function resolveBashShell(
	platform: NodeJS.Platform,
	customShellPath?: string,
	probeBinary: (name: string) => string | undefined = defaultProbeBinary,
): { shell: string; args: readonly string[] } {
	if (customShellPath) return { shell: customShellPath, args: ["-c"] };
	if (platform === "win32") {
		const candidates: string[] = [];
		if (process.env.ProgramFiles) candidates.push(join(process.env.ProgramFiles, "Git", "bin", "bash.exe"));
		if (process.env["ProgramFiles(x86)"]) {
			candidates.push(join(process.env["ProgramFiles(x86)"], "Git", "bin", "bash.exe"));
		}
		for (const candidate of candidates) {
			if (probeBinary(candidate) !== undefined) return { shell: candidate, args: ["-c"] };
		}
		const onPath = probeBinary("bash.exe") ?? probeBinary("sh.exe");
		if (onPath !== undefined) return { shell: onPath, args: ["-c"] };
		throw new Error(
			"No bash shell found on Windows. Install Git for Windows or configure shellPath in settings.json.",
		);
	}
	for (const candidate of ["/bin/bash", "/usr/bin/bash", "/bin/sh"]) {
		const probe = spawnSync(candidate, ["-c", ":"], { stdio: "ignore", timeout: 2000 });
		if (probe.status === 0) return { shell: candidate, args: ["-c"] };
	}
	return { shell: "sh", args: ["-c"] };
}

const WINDOWS_PS_ARGS = ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command"] as const;

function resolvePowerShellBinary(probeBinary: (name: string) => string | undefined = defaultProbeBinary): {
	shell: string;
	args: readonly string[];
} {
	const pwsh = probeBinary("pwsh.exe");
	if (pwsh !== undefined) return { shell: pwsh, args: WINDOWS_PS_ARGS };
	if (process.env.ProgramFiles) {
		const pwsh7 = join(process.env.ProgramFiles, "PowerShell", "7", "pwsh.exe");
		if (probeBinary(pwsh7) !== undefined) return { shell: pwsh7, args: WINDOWS_PS_ARGS };
	}
	const systemRoot = process.env.SystemRoot || "C:\\Windows";
	const winPs = join(systemRoot, "System32", "WindowsPowerShell", "v1.0", "powershell.exe");
	const found = probeBinary(winPs) ?? probeBinary("powershell.exe");
	if (found !== undefined) return { shell: found, args: WINDOWS_PS_ARGS };
	throw new Error("No PowerShell executable found on Windows.");
}

interface SandboxWrappedInvocation {
	readonly bin: string;
	readonly args: readonly string[];
	readonly env?: Readonly<Record<string, string>>;
}

function resolveSandboxInvocation(
	platform: NodeJS.Platform,
	scratchDir: string,
	extraWritablePaths: readonly string[],
	deniedReadPaths: readonly string[],
	probeBinary: (name: string) => string | undefined,
	runWindowsSetupCommand?: WindowsSandboxPrepareOptions["runCommand"],
): {
	readonly backend: ReadOnlySandboxBackend;
	readonly unavailableReason?: string;
	readonly cleanupPaths?: readonly string[];
	readonly wrap?: (
		shell: string,
		shellArgs: readonly string[],
		command: string,
		cwd: string,
	) => SandboxWrappedInvocation;
} {
	if (platform === "darwin") {
		const bin = probeBinary(SEATBELT_BIN);
		if (bin === undefined) {
			return {
				backend: "unavailable",
				unavailableReason: `macOS read-only sandbox binary not found at ${SEATBELT_BIN}`,
			};
		}
		const profile = buildSeatbeltProfile([scratchDir], extraWritablePaths, deniedReadPaths);
		return {
			backend: "seatbelt",
			wrap: (shell, shellArgs, command) => ({
				bin,
				args: ["-p", profile, shell, ...shellArgs, command],
			}),
		};
	}

	if (platform === "linux") {
		const bin = probeBinary("bwrap");
		if (bin === undefined) {
			return {
				backend: "unavailable",
				unavailableReason:
					"Linux read-only sandbox requires bubblewrap (`bwrap`), which was not found on PATH. Install `bubblewrap` or switch to `full` permission mode.",
			};
		}
		const check = probeBwrapUsable(bin);
		if (!check.ok) {
			return {
				backend: "unavailable",
				unavailableReason: `${check.reason}. Enable unprivileged user namespaces or switch to \`full\` permission mode.`,
			};
		}
		const realScratch = canonicalVariants(scratchDir).at(-1) ?? scratchDir;
		return {
			backend: "bwrap",
			wrap: (shell, shellArgs, command) => {
				const args: string[] = [
					"--ro-bind",
					"/",
					"/",
					"--dev",
					"/dev",
					"--proc",
					"/proc",
					"--bind",
					realScratch,
					realScratch,
				];
				if (realScratch !== scratchDir) {
					args.push("--bind", realScratch, scratchDir);
				}
				for (const extra of extraWritablePaths) {
					const resolved = resolve(extra);
					args.push("--bind", resolved, resolved);
				}
				const masked = new Set<string>();
				for (const raw of deniedReadPaths) {
					if (isGlobExclusion(raw)) continue;
					for (const candidate of canonicalVariants(raw)) {
						if (candidate === "/" || masked.has(candidate)) continue;
						try {
							const st = statSync(candidate);
							masked.add(candidate);
							if (st.isDirectory()) {
								args.push("--tmpfs", candidate);
							} else if (st.isFile()) {
								args.push("--ro-bind", "/dev/null", candidate);
							}
						} catch {}
					}
				}
				args.push("--", shell, ...shellArgs, command);
				return { bin, args };
			},
		};
	}

	if (platform === "win32") {
		const prepared = prepareWindowsReadOnlySandbox({
			scratchDir,
			extraWritablePaths,
			probeBinary,
			...(runWindowsSetupCommand === undefined ? {} : { runCommand: runWindowsSetupCommand }),
		});
		if (!prepared.ok) {
			return {
				backend: "unavailable",
				unavailableReason: prepared.reason,
			};
		}
		return {
			backend: "windows-low-il",
			cleanupPaths: [dirname(prepared.launcherScriptPath)],
			wrap: (shell, shellArgs, command, cwd) =>
				buildWindowsLowIlInvocation(
					prepared.powershellPath,
					prepared.launcherScriptPath,
					shell,
					shellArgs,
					command,
					cwd,
				),
		};
	}

	return {
		backend: "unavailable",
		unavailableReason: `OS-level read-only filesystem sandboxing for bash is not available on platform "${platform}". Use read-only tools (read, grep, find, ls, search tools) or switch to \`full\` permission mode.`,
	};
}

function killProcessTree(pid: number): void {
	if (process.platform === "win32") {
		try {
			const child = spawn(
				join(process.env.SystemRoot || "C:\\Windows", "System32", "taskkill.exe"),
				["/F", "/T", "/PID", String(pid)],
				{ stdio: "ignore", windowsHide: true },
			);
			child.once("error", () => undefined);
		} catch {}
		return;
	}
	try {
		process.kill(-pid, "SIGKILL");
	} catch {
		try {
			process.kill(pid, "SIGKILL");
		} catch {}
	}
}

export function createReadOnlySandbox(options: ReadOnlySandboxOptions = {}): ReadOnlySandbox {
	const platform = options.platform ?? process.platform;
	const probeBinary = options.probeBinary ?? defaultProbeBinary;
	const ownedScratch = options.scratchDir === undefined;
	const rawScratch =
		options.scratchDir !== undefined ? resolve(options.scratchDir) : mkdtempSync(join(tmpdir(), "autorag-readonly-"));
	if (!ownedScratch) mkdirSync(rawScratch, { recursive: true });
	const scratchDir = realpathSync(rawScratch);
	const extraWritablePaths = options.extraWritablePaths ?? [];
	const deniedReadPaths = options.deniedReadPaths ?? [];

	const resolved = resolveSandboxInvocation(
		platform,
		scratchDir,
		extraWritablePaths,
		deniedReadPaths,
		probeBinary,
		options.runWindowsSetupCommand,
	);

	const makeOperations = (kind: "bash" | "powershell"): BashOperations => ({
		exec: async (command, cwd, { onData, signal, timeout, env }) => {
			if (signal?.aborted) throw new Error("aborted");
			if (resolved.backend === "unavailable" || resolved.wrap === undefined) {
				throw new Error(
					`Read-only mode blocked ${kind} execution: ${resolved.unavailableReason ?? "no OS read-only sandbox available"}`,
				);
			}
			try {
				await fsAccess(cwd, constants.F_OK);
			} catch {
				throw new Error(`Working directory does not exist: ${cwd}\nCannot execute ${kind} commands.`);
			}

			const { shell, args: shellArgs } =
				kind === "powershell"
					? resolvePowerShellBinary(probeBinary)
					: resolveBashShell(platform, options.shellPath, probeBinary);
			const wrapped = resolved.wrap(shell, shellArgs, command, cwd);
			const childEnv: NodeJS.ProcessEnv = {
				...(env ?? process.env),
				TMPDIR: scratchDir,
				TEMP: scratchDir,
				TMP: scratchDir,
				AUTORAG_READONLY_SCRATCH: scratchDir,
				...(wrapped.env ?? {}),
			};

			const child = spawn(wrapped.bin, [...wrapped.args], {
				cwd,
				detached: process.platform !== "win32",
				env: childEnv,
				stdio: ["ignore", "pipe", "pipe"],
				windowsHide: true,
			});

			let timedOut = false;
			let timeoutHandle: NodeJS.Timeout | undefined;
			const onAbort = () => {
				if (child.pid !== undefined) killProcessTree(child.pid);
			};

			try {
				if (timeout !== undefined && Number.isFinite(timeout) && timeout > 0) {
					timeoutHandle = setTimeout(() => {
						timedOut = true;
						if (child.pid !== undefined) killProcessTree(child.pid);
					}, timeout * 1000);
				}

				child.stdout?.on("data", onData);
				child.stderr?.on("data", onData);

				if (signal !== undefined) {
					if (signal.aborted) onAbort();
					else signal.addEventListener("abort", onAbort, { once: true });
				}

				const exitCode = await new Promise<number | null>((resolveExit, rejectExit) => {
					child.once("error", rejectExit);
					child.once("close", (code) => resolveExit(code));
				});

				if (signal?.aborted) throw new Error("aborted");
				if (timedOut) throw new Error(`timeout:${timeout}`);

				const signalCode = child.signalCode;
				return {
					exitCode:
						exitCode ??
						(signalCode ? 128 + ((osConstants.signals as Record<string, number>)[signalCode] ?? 0) : 1),
				};
			} finally {
				if (timeoutHandle !== undefined) clearTimeout(timeoutHandle);
				if (signal !== undefined) signal.removeEventListener("abort", onAbort);
			}
		},
	});

	const operations = makeOperations("bash");
	const powerShellOperations = makeOperations("powershell");

	let disposed = false;
	return {
		backend: resolved.backend,
		scratchDir,
		...(resolved.unavailableReason === undefined ? {} : { unavailableReason: resolved.unavailableReason }),
		operations,
		powerShellOperations,
		dispose() {
			if (disposed) return;
			disposed = true;
			for (const extraPath of resolved.cleanupPaths ?? []) {
				try {
					rmSync(extraPath, { recursive: true, force: true });
				} catch {}
			}
			if (ownedScratch) {
				try {
					rmSync(scratchDir, { recursive: true, force: true });
				} catch {}
			}
		},
	};
}
