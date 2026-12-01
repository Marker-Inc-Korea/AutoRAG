import { closeSync, existsSync, openSync, readSync } from "node:fs";
import { extname } from "node:path";

const NODE_SCRIPT_EXTENSIONS = new Set([".cjs", ".js", ".mjs"]);
const WINDOWS_EXECUTABLE_EXTENSIONS = new Set([".bat", ".cmd", ".com", ".exe"]);
const SHEBANG_PEEK_BYTES = 128;

export interface PortableSpawnCommand {
	readonly command: string;
	readonly args: readonly string[];
}

/**
 * Windows does not execute Unix shebang files or extensionless scripts through
 * child_process.spawn. Resolve test/dev script entrypoints through their
 * interpreter while leaving native executables untouched.
 */
export function portableSpawnCommand(
	command: string,
	args: readonly string[],
	platform: NodeJS.Platform = process.platform,
): PortableSpawnCommand {
	if (platform !== "win32" || !existsSync(command)) return { command, args };

	const extension = extname(command).toLowerCase();
	if (WINDOWS_EXECUTABLE_EXTENSIONS.has(extension)) return { command, args };

	if (NODE_SCRIPT_EXTENSIONS.has(extension)) {
		if (process.versions.bun) {
			return { command: process.execPath, args: ["run", command, "--", ...args] };
		}
		return { command: process.execPath, args: [command, ...args] };
	}

	const shebang = readShebangLine(command);
	if (shebang === null) return { command, args };

	if (shebang.includes("node")) {
		if (extension.length === 0) {
			return {
				command: process.versions.bun ? "node.exe" : process.execPath,
				args: [command, ...args],
			};
		}
		if (process.versions.bun) {
			return { command: process.execPath, args: ["run", command, "--", ...args] };
		}
		return { command: process.execPath, args: [command, ...args] };
	}
	if (extension.length === 0 && (shebang.includes("/bin/sh") || shebang.includes("/usr/bin/env sh"))) {
		return { command: "bash", args: [command, ...args] };
	}
	return { command, args };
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
			} catch {
				// ignore close errors
			}
		}
	}
}
