import { spawnSync } from "node:child_process";
import { accessSync, constants } from "node:fs";
import { delimiter, join, win32 } from "node:path";
import { pathEnvValue } from "../process/path-env.ts";

const GIT_FOR_WINDOWS_SHELL_SUFFIX = win32.join("usr", "bin", "sh.exe");

function shellPathExists(path: string): boolean {
	try {
		accessSync(path, constants.F_OK);
		return true;
	} catch {
		return false;
	}
}

function isExecutableFile(path: string, platform: NodeJS.Platform): boolean {
	try {
		accessSync(path, platform === "win32" ? constants.F_OK : constants.X_OK);
		return true;
	} catch {
		return false;
	}
}

function findExecutableOnPath(executable: string, platform: NodeJS.Platform): string | undefined {
	const rawPath = pathEnvValue(process.env);
	if (typeof rawPath === "string" && rawPath.length > 0) {
		const sep = platform === "win32" ? ";" : delimiter;
		const pathJoin = platform === "win32" ? win32.join : join;
		for (const dir of rawPath.split(sep)) {
			if (dir.length === 0) continue;
			const candidate = pathJoin(dir, executable);
			if (isExecutableFile(candidate, platform)) return candidate;
		}
	}
	if (platform === "win32") {
		try {
			const result = spawnSync("where", [executable], {
				encoding: "utf8",
				timeout: 5_000,
				windowsHide: true,
			});
			if (result.status === 0 && result.stdout) {
				const firstMatch = result.stdout.trim().split(/\r?\n/)[0];
				if (firstMatch && shellPathExists(firstMatch)) return firstMatch;
			}
		} catch {}
	}
	return undefined;
}

function findGitBashOfGitOnPath(): string | undefined {
	const git = findExecutableOnPath("git.exe", "win32");
	if (git === undefined) return undefined;
	try {
		const result = spawnSync(git, ["var", "GIT_SHELL_PATH"], {
			encoding: "utf8",
			timeout: 5_000,
			windowsHide: true,
		});
		if (result.status !== 0 || !result.stdout) return undefined;
		const gitShell = win32.normalize(result.stdout.trim());
		if (!gitShell.toLowerCase().endsWith(`\\${GIT_FOR_WINDOWS_SHELL_SUFFIX}`)) return undefined;
		const bash = win32.join(gitShell.slice(0, -GIT_FOR_WINDOWS_SHELL_SUFFIX.length), "bin", "bash.exe");
		return shellPathExists(bash) ? bash : undefined;
	} catch {
		return undefined;
	}
}

export type ShellToolName = "bash" | "powershell";

export const ALL_PI_BUILTIN_TOOL_NAMES = ["read", "bash", "powershell", "edit", "write", "grep", "find", "ls"] as const;

const BASE_BUILTIN_TOOL_NAMES = ["read", "bash", "edit", "write", "grep", "find", "ls"] as const;

export interface AvailableShells {
	readonly platform: NodeJS.Platform;
	readonly bash: string | undefined;
	readonly powershell: string | undefined;
}

export interface ShellDetectionOptions {
	readonly platform?: NodeJS.Platform;
	readonly customShellPath?: string;
	readonly resolveBash?: (customShellPath?: string) => string | undefined;
	readonly resolvePowerShell?: () => string | undefined;
}

function defaultResolveBash(
	customShellPath?: string,
	platform: NodeJS.Platform = process.platform,
): string | undefined {
	if (customShellPath !== undefined && customShellPath.length > 0) {
		return shellPathExists(customShellPath) ? customShellPath : undefined;
	}
	if (platform === "win32") {
		const candidates: string[] = [];
		const programFiles = process.env.ProgramFiles;
		if (programFiles) candidates.push(win32.join(programFiles, "Git", "bin", "bash.exe"));
		const programFilesX86 = process.env["ProgramFiles(x86)"];
		if (programFilesX86) candidates.push(win32.join(programFilesX86, "Git", "bin", "bash.exe"));
		for (const candidate of candidates) {
			if (shellPathExists(candidate)) return candidate;
		}
		const gitBash = findGitBashOfGitOnPath();
		if (gitBash !== undefined) return gitBash;
		return findExecutableOnPath("bash.exe", "win32");
	}
	if (isExecutableFile("/bin/bash", platform)) return "/bin/bash";
	if (isExecutableFile("/usr/bin/bash", platform)) return "/usr/bin/bash";
	const bashOnPath = findExecutableOnPath("bash", platform);
	if (bashOnPath !== undefined) return bashOnPath;
	if (isExecutableFile("/bin/sh", platform)) return "/bin/sh";
	const shOnPath = findExecutableOnPath("sh", platform);
	if (shOnPath !== undefined) return shOnPath;
	const envShell = process.env.SHELL?.trim();
	if (envShell && isExecutableFile(envShell, platform)) return envShell;
	return undefined;
}

function defaultResolvePowerShell(platform: NodeJS.Platform = process.platform): string | undefined {
	if (platform !== "win32") return undefined;
	const pwshOnPath = findExecutableOnPath("pwsh.exe", "win32");
	if (pwshOnPath !== undefined) return pwshOnPath;
	const programFiles = process.env.ProgramFiles;
	if (programFiles) {
		const pwsh7 = win32.join(programFiles, "PowerShell", "7", "pwsh.exe");
		if (shellPathExists(pwsh7)) return pwsh7;
	}
	const psOnPath = findExecutableOnPath("powershell.exe", "win32");
	if (psOnPath !== undefined) return psOnPath;
	const systemRoot = process.env.SystemRoot;
	if (systemRoot) {
		const windowsPs = win32.join(systemRoot, "System32", "WindowsPowerShell", "v1.0", "powershell.exe");
		if (shellPathExists(windowsPs)) return windowsPs;
	}
	return undefined;
}

export function detectAvailableShells(options: ShellDetectionOptions = {}): AvailableShells {
	const platform = options.platform ?? process.platform;
	const resolveBash = options.resolveBash ?? ((custom) => defaultResolveBash(custom, platform));
	const resolvePowerShell = options.resolvePowerShell ?? (() => defaultResolvePowerShell(platform));
	const bash = resolveBash(options.customShellPath);
	const powershell = platform === "win32" ? resolvePowerShell() : undefined;
	return { platform, bash, powershell };
}

export function resolveShellToolNames(options: ShellDetectionOptions = {}): readonly ShellToolName[] {
	const platform = options.platform ?? process.platform;
	if (platform !== "win32") return ["bash"];
	const shells = detectAvailableShells(options);
	if (shells.powershell !== undefined && shells.bash !== undefined) return ["powershell", "bash"];
	if (shells.powershell !== undefined) return ["powershell"];
	if (shells.bash !== undefined) return ["bash"];
	return ["powershell"];
}

export function replaceBashWithPlatformShells(
	tools: readonly string[],
	options: ShellDetectionOptions = {},
): readonly string[] {
	if (!tools.includes("bash")) return [...tools];
	const shells = resolveShellToolNames(options);
	const out: string[] = [];
	const seen = new Set<string>();
	for (const tool of tools) {
		const expanded = tool === "bash" ? shells : [tool];
		for (const name of expanded) {
			if (seen.has(name)) continue;
			seen.add(name);
			out.push(name);
		}
	}
	return out;
}

export function resolveBuiltinToolNames(options: ShellDetectionOptions = {}): readonly string[] {
	return replaceBashWithPlatformShells(BASE_BUILTIN_TOOL_NAMES, options);
}
