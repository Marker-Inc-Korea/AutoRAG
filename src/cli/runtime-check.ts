import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { posix, win32 } from "node:path";

export const MIN_NODE_MAJOR = 24;
export const MIN_BUN_MAJOR = 1;
export const MIN_BUN_MINOR = 2;
const REEXEC_ENV = "AUTORAG_RUNTIME_REEXEC";

export type RuntimeCheckDecision =
	| { readonly action: "continue" }
	| { readonly action: "reexec"; readonly bunPath: string }
	| { readonly action: "unsupported"; readonly message: string };

export interface RuntimeCheckOptions {
	readonly versions?: Readonly<{ node?: string; bun?: string }>;
	readonly env?: NodeJS.ProcessEnv;
	readonly platform?: NodeJS.Platform;
	readonly homeDir?: string;
	readonly fileExists?: (path: string) => boolean;
}

function parseVersionParts(version: string): readonly [number, number] | undefined {
	const match = /^v?(\d+)\.(\d+)/u.exec(version.trim());
	if (match === null) return undefined;
	return [Number.parseInt(match[1], 10), Number.parseInt(match[2], 10)];
}

function isSupportedBun(version: string): boolean {
	const parts = parseVersionParts(version);
	if (parts === undefined) return false;
	const [major, minor] = parts;
	return major > MIN_BUN_MAJOR || (major === MIN_BUN_MAJOR && minor >= MIN_BUN_MINOR);
}

function isSupportedNode(version: string): boolean {
	const parts = parseVersionParts(version);
	if (parts === undefined) return false;
	return parts[0] >= MIN_NODE_MAJOR;
}

function readPathEnv(env: NodeJS.ProcessEnv): string | undefined {
	if (typeof env.PATH === "string" && env.PATH.length > 0) return env.PATH;
	for (const [key, value] of Object.entries(env)) {
		if (key.toLowerCase() === "path" && typeof value === "string" && value.length > 0) return value;
	}
	return undefined;
}

export function locateBunBinary(options: RuntimeCheckOptions = {}): string | undefined {
	const env = options.env ?? process.env;
	const platform = options.platform ?? process.platform;
	const fileExists = options.fileExists ?? existsSync;
	const pathApi = platform === "win32" ? win32 : posix;
	const executable = platform === "win32" ? "bun.exe" : "bun";
	const pathValue = readPathEnv(env);
	if (pathValue !== undefined) {
		for (const dir of pathValue.split(pathApi.delimiter)) {
			if (dir.length === 0) continue;
			const candidate = pathApi.join(dir, executable);
			if (fileExists(candidate)) return candidate;
		}
	}
	const installRoot = env.BUN_INSTALL?.trim();
	if (installRoot !== undefined && installRoot.length > 0) {
		const candidate = pathApi.join(installRoot, "bin", executable);
		if (fileExists(candidate)) return candidate;
	}
	const home = options.homeDir ?? env.HOME ?? env.USERPROFILE ?? homedir();
	if (home.length > 0) {
		const candidate = pathApi.join(home, ".bun", "bin", executable);
		if (fileExists(candidate)) return candidate;
	}
	return undefined;
}

export function evaluateRuntimeSupport(options: RuntimeCheckOptions = {}): RuntimeCheckDecision {
	const versions = options.versions ?? process.versions;
	const env = options.env ?? process.env;
	if (typeof versions.bun === "string" && versions.bun.length > 0) {
		if (isSupportedBun(versions.bun)) return { action: "continue" };
		return {
			action: "unsupported",
			message: `AutoRAG requires Node.js >= ${MIN_NODE_MAJOR} or Bun >= ${MIN_BUN_MAJOR}.${MIN_BUN_MINOR} (detected Bun v${versions.bun}). Upgrade Bun or install Node.js ${MIN_NODE_MAJOR}+ and retry.`,
		};
	}
	if (typeof versions.node === "string" && versions.node.length > 0) {
		if (isSupportedNode(versions.node)) return { action: "continue" };
		if (env[REEXEC_ENV] !== "1") {
			const bunPath = locateBunBinary(options);
			if (bunPath !== undefined) return { action: "reexec", bunPath };
		}
		return {
			action: "unsupported",
			message: `AutoRAG requires Node.js >= ${MIN_NODE_MAJOR} or Bun >= ${MIN_BUN_MAJOR}.${MIN_BUN_MINOR} (detected Node.js v${versions.node}). Install Node.js ${MIN_NODE_MAJOR}+ or Bun (https://bun.sh) and retry.`,
		};
	}
	return { action: "continue" };
}

export async function enforceSupportedRuntime(
	scriptPath: string | undefined = process.argv[1],
	args: readonly string[] = process.argv.slice(2),
): Promise<boolean> {
	const decision = evaluateRuntimeSupport();
	if (decision.action === "continue") return false;
	if (decision.action === "unsupported" || scriptPath === undefined) {
		const message =
			decision.action === "unsupported"
				? decision.message
				: `AutoRAG requires Node.js >= ${MIN_NODE_MAJOR} or Bun >= ${MIN_BUN_MAJOR}.${MIN_BUN_MINOR}.`;
		process.stderr.write(`${message}\n`);
		process.exitCode = 1;
		return true;
	}
	await new Promise<void>((resolve) => {
		const child = spawn(decision.bunPath, [scriptPath, ...args], {
			stdio: "inherit",
			env: { ...process.env, [REEXEC_ENV]: "1" },
		});
		const forwardSignal = (signal: NodeJS.Signals): void => {
			try {
				child.kill(signal);
			} catch {}
		};
		const onSigint = (): void => forwardSignal("SIGINT");
		const onSigterm = (): void => forwardSignal("SIGTERM");
		process.on("SIGINT", onSigint);
		process.on("SIGTERM", onSigterm);
		const cleanup = (): void => {
			process.off("SIGINT", onSigint);
			process.off("SIGTERM", onSigterm);
		};
		child.on("error", (error) => {
			cleanup();
			process.stderr.write(
				`AutoRAG requires Node.js >= ${MIN_NODE_MAJOR} or Bun >= ${MIN_BUN_MAJOR}.${MIN_BUN_MINOR} (detected Node.js v${process.versions.node ?? "unknown"}), and launching Bun at ${decision.bunPath} failed: ${error.message}\n`,
			);
			process.exitCode = 1;
			resolve();
		});
		child.on("exit", (code, signal) => {
			cleanup();
			if (signal !== null) {
				process.kill(process.pid, signal);
			} else {
				process.exitCode = code ?? 1;
			}
			resolve();
		});
	});
	return true;
}
