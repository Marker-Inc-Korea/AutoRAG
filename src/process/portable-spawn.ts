import { closeSync, openSync, readSync, statSync } from "node:fs";
import { extname, join } from "node:path";
import { getEnvEntry } from "./controlled-env.ts";

const NODE_SCRIPT_EXTENSIONS = new Set([".cjs", ".js", ".mjs"]);
const POWERSHELL_SCRIPT_EXTENSION = ".ps1";
const WINDOWS_DIRECT_EXECUTABLE_EXTENSIONS = new Set([".com", ".exe"]);
const WINDOWS_BATCH_EXTENSIONS = new Set([".bat", ".cmd"]);
const DEFAULT_WINDOWS_PATHEXT = ".COM;.EXE;.BAT;.CMD";
const SHEBANG_PEEK_BYTES = 128;

export interface PortableSpawnCommand {
	readonly command: string;
	readonly args: readonly string[];
	readonly windowsVerbatimArguments?: boolean;
}

export function portableSpawnCommand(
	command: string,
	args: readonly string[],
	platform: NodeJS.Platform = process.platform,
	env?: NodeJS.ProcessEnv,
): PortableSpawnCommand {
	if (platform !== "win32") return { command, args };

	const resolved = resolveWindowsCommand(command, env);
	const extension = extname(resolved).toLowerCase();
	if (WINDOWS_BATCH_EXTENSIONS.has(extension)) {
		const commandLine = [escapeCmdCommand(resolved), ...args.map(escapeCmdArg)].join(" ");
		return {
			command: resolveComSpec(env, platform),
			args: ["/d", "/s", "/c", `"${commandLine}"`],
			windowsVerbatimArguments: true,
		};
	}

	if (!isRegularFile(resolved)) return { command: resolved, args };
	if (WINDOWS_DIRECT_EXECUTABLE_EXTENSIONS.has(extension)) return { command: resolved, args };

	if (extension === POWERSHELL_SCRIPT_EXTENSION) {
		return {
			command: "powershell.exe",
			args: ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", resolved, ...args],
		};
	}

	if (NODE_SCRIPT_EXTENSIONS.has(extension)) {
		if (process.versions.bun) {
			return { command: process.execPath, args: ["run", resolved, "--", ...args] };
		}
		return { command: process.execPath, args: [resolved, ...args] };
	}

	const shebang = readShebangLine(resolved);
	if (shebang === null) return { command: resolved, args };

	if (shebang.includes("node")) {
		if (extension.length === 0) {
			return {
				command: process.versions.bun ? "node.exe" : process.execPath,
				args: [resolved, ...args],
			};
		}
		if (process.versions.bun) {
			return { command: process.execPath, args: ["run", resolved, "--", ...args] };
		}
		return { command: process.execPath, args: [resolved, ...args] };
	}
	if (extension.length === 0 && (shebang.includes("/bin/sh") || shebang.includes("/usr/bin/env sh"))) {
		return { command: "bash", args: [resolved, ...args] };
	}
	return { command: resolved, args };
}

function resolveWindowsCommand(command: string, env: NodeJS.ProcessEnv | undefined): string {
	if (isRegularFile(command)) return command;
	if (command.includes("/") || command.includes("\\") || env === undefined) return command;
	const pathValue = getEnvEntry(env, "PATH", "win32");
	if (pathValue === undefined || pathValue.length === 0) return command;
	const pathExtValue = getEnvEntry(env, "PATHEXT", "win32") || DEFAULT_WINDOWS_PATHEXT;
	const extensions = pathExtValue
		.split(";")
		.map((entry) => entry.trim())
		.filter((entry) => entry.length > 0);
	const hasExtension = extname(command).length > 0;
	for (const rawDir of pathValue.split(";")) {
		const dir = stripOuterQuotes(rawDir.trim());
		if (dir.length === 0) continue;
		if (hasExtension) {
			const candidate = join(dir, command);
			if (isRegularFile(candidate)) return candidate;
			continue;
		}
		for (const ext of extensions) {
			const lower = ext.toLowerCase();
			const lowerCandidate = join(dir, `${command}${lower}`);
			if (isRegularFile(lowerCandidate)) return lowerCandidate;
			if (lower !== ext) {
				const candidate = join(dir, `${command}${ext}`);
				if (isRegularFile(candidate)) return candidate;
			}
		}
		const bare = join(dir, command);
		if (isRegularFile(bare)) return bare;
	}
	return command;
}

function resolveComSpec(env: NodeJS.ProcessEnv | undefined, platform: NodeJS.Platform): string {
	const fromEnv = env === undefined ? undefined : getEnvEntry(env, "ComSpec", "win32");
	if (fromEnv !== undefined && fromEnv.length > 0) return fromEnv;
	if (platform === process.platform) {
		const fromProcess = getEnvEntry(process.env, "ComSpec", "win32");
		if (fromProcess !== undefined && fromProcess.length > 0) return fromProcess;
	}
	return "cmd.exe";
}

function escapeCmdCommand(command: string): string {
	return command.replace(/([()\][%!^"`<>&|;, *?])/gu, "^$1");
}

function escapeCmdArg(arg: string): string {
	let out = '"';
	let backslashes = 0;
	for (const ch of arg) {
		if (ch === "\\") {
			backslashes += 1;
			continue;
		}
		if (ch === '"') {
			out += `${"\\".repeat(backslashes * 2 + 1)}"`;
			backslashes = 0;
			continue;
		}
		if (backslashes > 0) {
			out += "\\".repeat(backslashes);
			backslashes = 0;
		}
		out += ch;
	}
	if (backslashes > 0) out += "\\".repeat(backslashes * 2);
	out += '"';
	return out.replace(/([()\][%!^"`<>&|;, *?])/gu, "^$1");
}

function stripOuterQuotes(value: string): string {
	return value.length >= 2 && value.startsWith('"') && value.endsWith('"') ? value.slice(1, -1) : value;
}

function isRegularFile(path: string): boolean {
	try {
		return statSync(path).isFile();
	} catch {
		return false;
	}
}

function readShebangLine(path: string): string | null {
	let fd: number | undefined;
	try {
		fd = openSync(path, "r");
		const buffer = Buffer.alloc(SHEBANG_PEEK_BYTES);
		const bytesRead = readSync(fd, buffer, 0, buffer.length, 0);
		if (bytesRead < 2 || buffer[0] !== 0x23 || buffer[1] !== 0x21) return null;
		return buffer.toString("utf8", 0, bytesRead).split("\n", 1)[0] ?? "";
	} catch {
		return null;
	} finally {
		if (fd !== undefined) {
			try {
				closeSync(fd);
			} catch {}
		}
	}
}
