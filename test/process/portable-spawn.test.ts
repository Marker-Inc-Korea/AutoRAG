import { chmodSync, mkdtempSync, rmSync, truncateSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { portableSpawnCommand } from "../../src/process/portable-spawn.ts";

const tempDirs: string[] = [];

afterEach(() => {
	for (const dir of tempDirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

describe("portableSpawnCommand", () => {
	it("leaves commands unchanged on the current non-Windows platform", () => {
		expect(portableSpawnCommand("native-command", ["arg"])).toEqual({
			command: "native-command",
			args: ["arg"],
		});
	});

	it("keeps existing native executables unchanged", () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-portable-spawn-"));
		tempDirs.push(root);
		const binary = join(root, "tool.exe");
		writeFileSync(binary, "native-placeholder", "utf8");

		expect(portableSpawnCommand(binary, ["arg"])).toEqual({ command: binary, args: ["arg"] });
	});

	it("executes JavaScript fixtures with Node when running on Windows", () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-portable-spawn-"));
		tempDirs.push(root);
		const script = join(root, "tool.mjs");
		writeFileSync(script, "process.exit(0);", "utf8");
		chmodSync(script, 0o755);

		expect(portableSpawnCommand(script, ["arg"], "win32")).toEqual({
			command: process.execPath,
			args: process.versions.bun ? ["run", script, "--", "arg"] : [script, "arg"],
		});
	});

	it("executes extensionless Node shebang fixtures with Node on Windows", () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-portable-spawn-"));
		tempDirs.push(root);
		const script = join(root, "fake-tool");
		writeFileSync(script, "#!/usr/bin/env node\nprocess.exit(0);\n", "utf8");
		chmodSync(script, 0o755);

		expect(portableSpawnCommand(script, ["find"], "win32")).toEqual({
			command: process.versions.bun ? "node.exe" : process.execPath,
			args: [script, "find"],
		});
	});

	it.each([
		["/bin/sh with LF", "#!/bin/sh\n"],
		["/bin/sh with CRLF", "#!/bin/sh\r\n"],
		["env sh with LF", "#!/usr/bin/env sh\n"],
		["env sh with CRLF", "#!/usr/bin/env sh\r\n"],
	])("uses the %s shebang even when the body mentions node", (_name, shebang) => {
		const root = mkdtempSync(join(tmpdir(), "autorag-portable-spawn-"));
		tempDirs.push(root);
		const script = join(root, "shell-wrapper");
		writeFileSync(script, `${shebang}printf '%s\\n' 'node'\n`, "utf8");
		const args = ["argument with spaces", "--flag"];

		expect(portableSpawnCommand(script, args, "win32")).toEqual({
			command: "bash",
			args: [script, ...args],
		});
	});

	it.each(["node", "/bin/sh", "/usr/bin/env sh"])(
		"does not infer an interpreter from %s in the body of an unsupported script",
		(interpreter) => {
			const root = mkdtempSync(join(tmpdir(), "autorag-portable-spawn-"));
			tempDirs.push(root);
			const script = join(root, "python-wrapper");
			writeFileSync(script, `#!/usr/bin/env python3\nprint("${interpreter}")\n`, "utf8");

			expect(portableSpawnCommand(script, ["arg"], "win32")).toEqual({
				command: script,
				args: ["arg"],
			});
		},
	);

	it.each(["linux", "darwin"] as const)("leaves existing shebang scripts unchanged on %s", (platform) => {
		const root = mkdtempSync(join(tmpdir(), "autorag-portable-spawn-"));
		tempDirs.push(root);
		const script = join(root, "shell-wrapper");
		writeFileSync(script, "#!/bin/sh\nprintf '%s\\n' 'node'\n", "utf8");

		expect(portableSpawnCommand(script, ["arg"], platform)).toEqual({
			command: script,
			args: ["arg"],
		});
	});

	it.each([".exe", ".EXE", ".com"])("skips shebang inspection for Windows native %s executables", (ext) => {
		const root = mkdtempSync(join(tmpdir(), "autorag-portable-spawn-"));
		tempDirs.push(root);
		const binary = join(root, `tool${ext}`);
		writeFileSync(binary, "#!/usr/bin/env node\n", "utf8");

		expect(portableSpawnCommand(binary, ["arg"], "win32")).toEqual({
			command: binary,
			args: ["arg"],
		});
	});

	it.each([".bat", ".cmd", ".CMD"])("wraps Windows %s batch scripts with ComSpec /d /s /c", (ext) => {
		const root = mkdtempSync(join(tmpdir(), "autorag-portable-spawn-"));
		tempDirs.push(root);
		const script = join(root, `tool${ext}`);
		writeFileSync(script, "@echo off\r\necho ok\r\n", "utf8");

		const wrapped = portableSpawnCommand(script, ["hello world", "a&b"], "win32", {
			comspec: "C:\\Windows\\System32\\cmd.exe",
		});
		expect(wrapped.command).toBe("C:\\Windows\\System32\\cmd.exe");
		expect(wrapped.args.slice(0, 3)).toEqual(["/d", "/s", "/c"]);
		expect(wrapped.args[3]).toContain('^"hello^ world^"');
		expect(wrapped.args[3]).toContain('^"a^&b^"');
		expect(wrapped.windowsVerbatimArguments).toBe(true);
	});

	it("resolves bare command names against env PATH and PATHEXT on win32", () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-portable-spawn-"));
		tempDirs.push(root);
		const cmdShim = join(root, "mytool.cmd");
		const exeBin = join(root, "nativebin.exe");
		writeFileSync(cmdShim, "@echo off\r\n", "utf8");
		writeFileSync(exeBin, "MZ", "utf8");

		const env = { Path: root, PATHEXT: ".COM;.EXE;.BAT;.CMD", ComSpec: "C:\\Windows\\System32\\cmd.exe" };
		const fromCmd = portableSpawnCommand("mytool", ["--json"], "win32", env);
		expect(fromCmd.command).toBe("C:\\Windows\\System32\\cmd.exe");
		expect(fromCmd.args.slice(0, 3)).toEqual(["/d", "/s", "/c"]);
		expect(fromCmd.args[3]).toContain("mytool.cmd");
		expect(fromCmd.windowsVerbatimArguments).toBe(true);

		const fromExe = portableSpawnCommand("nativebin", ["--version"], "win32", env);
		expect(fromExe).toEqual({ command: exeBin, args: ["--version"] });
	});

	it("leaves extensionless binary executables unchanged on Windows", () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-portable-spawn-"));
		tempDirs.push(root);
		const binary = join(root, "minsync");
		writeFileSync(binary, Buffer.from([0x4d, 0x5a, 0x90, 0x00, 0x03, 0x00, 0x00, 0x00]));

		expect(portableSpawnCommand(binary, ["stage"], "win32")).toEqual({
			command: binary,
			args: ["stage"],
		});
	});

	it("reads only the leading shebang bytes instead of the whole file", () => {
		if (process.platform === "win32") return;
		const root = mkdtempSync(join(tmpdir(), "autorag-portable-spawn-"));
		tempDirs.push(root);
		const script = join(root, "huge-node-wrapper");
		writeFileSync(script, "#!/usr/bin/env node\nprocess.exit(0);\n", "utf8");
		// A >2 GiB sparse file causes readFileSync(..., "utf8") to throw ERR_FS_FILE_TOO_LARGE,
		// so succeeding proves only the leading prefix was read.
		truncateSync(script, 3 * 1024 * 1024 * 1024);

		expect(portableSpawnCommand(script, ["arg"], "win32")).toEqual({
			command: process.versions.bun ? "node.exe" : process.execPath,
			args: [script, "arg"],
		});
	});

	it("runs extensionless Node shebang fixtures with Node module semantics", async () => {
		if (process.platform !== "win32") return;
		const root = mkdtempSync(join(tmpdir(), "autorag-portable-spawn-"));
		tempDirs.push(root);
		const script = join(root, "tool");
		writeFileSync(script, "#!/usr/bin/env node\nprocess.stdout.write('ok');\n", "utf8");
		chmodSync(script, 0o755);

		const portable = portableSpawnCommand(script, [], "win32");
		const { spawnSync } = await import("node:child_process");
		const result = spawnSync(portable.command, [...portable.args], { encoding: "utf8" });

		expect(result.status).toBe(0);
		expect(result.stdout).toBe("ok");
	});

	it("wraps .ps1 scripts in powershell.exe on win32", () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-portable-spawn-"));
		tempDirs.push(root);
		const script = join(root, "rename.ps1");
		writeFileSync(script, "Write-Output 'ok'\n", "utf8");

		expect(portableSpawnCommand(script, ["C:\\Users\\a\\img.png"], "win32")).toEqual({
			command: "powershell.exe",
			args: [
				"-NoProfile",
				"-NonInteractive",
				"-ExecutionPolicy",
				"Bypass",
				"-File",
				script,
				"C:\\Users\\a\\img.png",
			],
		});
		expect(portableSpawnCommand(script, ["arg"], "darwin")).toEqual({
			command: script,
			args: ["arg"],
		});
	});
});
