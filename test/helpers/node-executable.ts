import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { chmodSync, copyFileSync, existsSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const LAUNCHER_SOURCE = fileURLToPath(new URL("./node-launcher.cs", import.meta.url));

function compiledLauncher(): string {
	const digest = createHash("sha256").update(readFileSync(LAUNCHER_SOURCE)).digest("hex").slice(0, 16);
	const launcher = join(tmpdir(), `autorag-test-node-launcher-${digest}.exe`);
	if (existsSync(launcher)) return launcher;
	const compiler = join(
		process.env.SystemRoot ?? "C:\\Windows",
		"Microsoft.NET",
		"Framework64",
		"v4.0.30319",
		"csc.exe",
	);
	const building = join(tmpdir(), `autorag-test-node-launcher-${digest}-${process.pid}.exe`);
	execFileSync(compiler, ["/nologo", "/optimize", "/platform:x64", `/out:${building}`, LAUNCHER_SOURCE], {
		windowsHide: true,
	});
	try {
		renameSync(building, launcher);
	} catch (error) {
		rmSync(building, { force: true });
		if (!existsSync(launcher)) throw error;
	}
	return launcher;
}

export function executableName(name: string, platform: NodeJS.Platform = process.platform): string {
	return platform === "win32" ? `${name}.exe` : name;
}

export function writeNodeExecutable(directory: string, name: string, script: string): string {
	const executable = join(directory, executableName(name));
	if (process.platform !== "win32") {
		writeFileSync(executable, script.startsWith("#!") ? script : `#!/usr/bin/env node\n${script}`);
		chmodSync(executable, 0o755);
		return executable;
	}
	const scriptPath = `${executable}.cjs`;
	writeFileSync(scriptPath, script);
	copyFileSync(compiledLauncher(), executable);
	writeFileSync(`${executable}.target`, `${process.execPath}\n${scriptPath}\n`);
	return executable;
}
