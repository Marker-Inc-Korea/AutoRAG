import { describe, expect, it } from "vitest";
import { runtimeContextAddendum } from "../../src/agent/environment-prompt.ts";
import {
	detectAvailableShells,
	replaceBashWithPlatformShells,
	resolveBuiltinToolNames,
	resolveShellToolNames,
} from "../../src/agent/shell-tools.ts";

describe("detectAvailableShells", () => {
	it("resolves powershell on win32 even when no bash shell is installed", () => {
		const shells = detectAvailableShells({
			platform: "win32",
			resolveBash: () => undefined,
			resolvePowerShell: () => "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
		});
		expect(shells).toEqual({
			platform: "win32",
			bash: undefined,
			powershell: "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
		});
	});

	it("never probes powershell on darwin or linux", () => {
		let probedPowerShell = false;
		const shells = detectAvailableShells({
			platform: "darwin",
			resolveBash: () => "/bin/bash",
			resolvePowerShell: () => {
				probedPowerShell = true;
				return "pwsh.exe";
			},
		});
		expect(probedPowerShell).toBe(false);
		expect(shells).toEqual({ platform: "darwin", bash: "/bin/bash", powershell: undefined });
	});

	it.skipIf(process.platform === "win32")(
		"detects a real POSIX bash/sh shell without mocks and keeps runtimeContextAddendum healthy",
		() => {
			const shells = detectAvailableShells();
			expect(shells.bash).toBeTruthy();
			expect(shells.powershell).toBeUndefined();
			const addendum = runtimeContextAddendum("/tmp");
			expect(addendum).not.toContain("no shell could be found");
		},
	);
});

describe("resolveShellToolNames", () => {
	it("selects only powershell on win32 when bash is absent", () => {
		expect(
			resolveShellToolNames({
				platform: "win32",
				resolveBash: () => undefined,
				resolvePowerShell: () => "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
			}),
		).toEqual(["powershell"]);
	});

	it("selects powershell and bash on win32 when both exist", () => {
		expect(
			resolveShellToolNames({
				platform: "win32",
				resolveBash: () => "C:\\Program Files\\Git\\bin\\bash.exe",
				resolvePowerShell: () => "C:\\Program Files\\PowerShell\\7\\pwsh.exe",
			}),
		).toEqual(["powershell", "bash"]);
	});

	it("falls back to bash on win32 when only bash exists", () => {
		expect(
			resolveShellToolNames({
				platform: "win32",
				resolveBash: () => "C:\\Program Files\\Git\\bin\\bash.exe",
				resolvePowerShell: () => undefined,
			}),
		).toEqual(["bash"]);
	});

	it("falls back to powershell on win32 when neither probe succeeds", () => {
		expect(
			resolveShellToolNames({
				platform: "win32",
				resolveBash: () => undefined,
				resolvePowerShell: () => undefined,
			}),
		).toEqual(["powershell"]);
	});

	it("always selects bash on darwin and linux", () => {
		expect(resolveShellToolNames({ platform: "darwin", resolveBash: () => "/bin/bash" })).toEqual(["bash"]);
		expect(resolveShellToolNames({ platform: "linux", resolveBash: () => "/bin/bash" })).toEqual(["bash"]);
	});
});

describe("replaceBashWithPlatformShells", () => {
	it("replaces bash with powershell on win32 without bash", () => {
		const tools = replaceBashWithPlatformShells(["read", "grep", "find", "ls", "bash", "edit", "write"], {
			platform: "win32",
			resolveBash: () => undefined,
			resolvePowerShell: () => "powershell.exe",
		});
		expect(tools).toEqual(["read", "grep", "find", "ls", "powershell", "edit", "write"]);
	});

	it("leaves read-only tool lists without bash unchanged", () => {
		const tools = replaceBashWithPlatformShells(["read", "grep", "find", "ls"], {
			platform: "win32",
			resolveBash: () => undefined,
			resolvePowerShell: () => "powershell.exe",
		});
		expect(tools).toEqual(["read", "grep", "find", "ls"]);
	});

	it("deduplicates shell tool names", () => {
		const tools = replaceBashWithPlatformShells(["read", "powershell", "bash"], {
			platform: "win32",
			resolveBash: () => "bash.exe",
			resolvePowerShell: () => "powershell.exe",
		});
		expect(tools).toEqual(["read", "powershell", "bash"]);
	});
});

describe("resolveBuiltinToolNames", () => {
	it("exposes powershell instead of bash on win32 without bash", () => {
		expect(
			resolveBuiltinToolNames({
				platform: "win32",
				resolveBash: () => undefined,
				resolvePowerShell: () => "powershell.exe",
			}),
		).toEqual(["read", "powershell", "edit", "write", "grep", "find", "ls"]);
	});

	it("exposes both powershell and bash on win32 with Git Bash", () => {
		expect(
			resolveBuiltinToolNames({
				platform: "win32",
				resolveBash: () => "C:\\Program Files\\Git\\bin\\bash.exe",
				resolvePowerShell: () => "powershell.exe",
			}),
		).toEqual(["read", "powershell", "bash", "edit", "write", "grep", "find", "ls"]);
	});

	it("keeps standard POSIX built-in tools on darwin", () => {
		expect(resolveBuiltinToolNames({ platform: "darwin", resolveBash: () => "/bin/bash" })).toEqual([
			"read",
			"bash",
			"edit",
			"write",
			"grep",
			"find",
			"ls",
		]);
	});
});
