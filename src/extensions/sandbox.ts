import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, isAbsolute, join, relative, resolve } from "node:path";
import { escapeSeatbeltString } from "../agent/readonly-sandbox.ts";
import type { ExtensionPermissions } from "./types.ts";

const SEATBELT_BIN = "/usr/bin/sandbox-exec";
const SAFE_BASE_ENV_KEYS = new Set([
	"PATH",
	"HOME",
	"USERPROFILE",
	"LANG",
	"LC_ALL",
	"LC_CTYPE",
	"TERM",
	"TZ",
	"SYSTEMROOT",
	"COMSPEC",
	"PATHEXT",
	"WINDIR",
	"SSL_CERT_FILE",
	"SSL_CERT_DIR",
	"NODE_EXTRA_CA_CERTS",
]);

export type ExtensionSandboxBackend = "seatbelt" | "bwrap" | "process-isolated";

export interface ExtensionSubprocessOptions {
	readonly extensionDir: string;
	readonly command: readonly string[];
	readonly permissions: ExtensionPermissions;
	readonly writablePaths?: readonly string[];
	readonly stdin?: string;
	readonly extraEnv?: Readonly<Record<string, string>>;
	readonly secretEnv?: Readonly<Record<string, string>>;
	readonly baseEnv?: NodeJS.ProcessEnv;
	readonly cwd?: string;
	readonly timeoutMs?: number;
	readonly signal?: AbortSignal;
	readonly maxOutputBytes?: number;
	readonly platform?: NodeJS.Platform;
	readonly requireOsSandbox?: boolean;
}

export interface ExtensionSubprocessResult {
	readonly exitCode: number | null;
	readonly signal: NodeJS.Signals | null;
	readonly stdout: string;
	readonly stderr: string;
	readonly timedOut: boolean;
	readonly backend: ExtensionSandboxBackend;
	readonly spawnError?: string;
}

function canonicalVariants(targetPath: string): string[] {
	const resolved = resolve(targetPath);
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

export function buildExtensionSeatbeltProfile(
	permissions: ExtensionPermissions,
	writableDirs: readonly string[],
): string {
	const rules: string[] = [
		"(version 1)",
		"(allow default)",
		"(deny file-write*)",
		'(allow file-write* (literal "/dev/null") (literal "/dev/zero") (literal "/dev/tty") (literal "/dev/dtracehelper"))',
		'(allow file-write* (regex #"^/dev/fd/") (regex #"^/dev/ttys"))',
		'(allow file-write-data (literal "/private/tmp"))',
	];
	if (permissions.network === "none") {
		rules.push("(deny network*)");
	}
	const seenDirs = new Set<string>();
	for (const raw of writableDirs) {
		for (const candidate of canonicalVariants(raw)) {
			if (seenDirs.has(candidate)) continue;
			seenDirs.add(candidate);
			rules.push(`(allow file-write* (subpath "${escapeSeatbeltString(candidate)}"))`);
		}
	}
	return rules.join("\n");
}

function probeBinary(name: string): string | undefined {
	if (isAbsolute(name)) {
		return existsSync(name) ? name : undefined;
	}
	const locator = process.platform === "win32" ? "where" : "which";
	const res = spawnSync(locator, [name], { encoding: "utf8", timeout: 3000, windowsHide: true });
	if (res.status !== 0 || !res.stdout) return undefined;
	const first = res.stdout.trim().split(/\r?\n/)[0]?.trim();
	return first && first.length > 0 ? first : undefined;
}

function probeBwrapUsable(bwrapPath: string, unshareNet: boolean): boolean {
	const args = ["--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"];
	if (unshareNet) args.push("--unshare-net");
	args.push("--", "/bin/true");
	const probe = spawnSync(bwrapPath, args, { encoding: "utf8", timeout: 5000 });
	return probe.status === 0 && probe.error === undefined;
}

export function resolveExtensionCommand(
	extensionDir: string,
	command: readonly string[],
): { readonly bin: string; readonly args: readonly string[] } {
	if (command.length === 0) {
		throw new Error("Extension command must not be empty");
	}
	const root = realpathSync(extensionDir);
	const rawBin = command[0]!;
	const resolveInside = (token: string): string => {
		const candidate = resolve(root, token);
		const rel = relative(root, candidate);
		if (rel.startsWith("..") || isAbsolute(rel)) {
			throw new Error(`Extension command path escapes extension root: ${token}`);
		}
		return candidate;
	};

	const bin =
		rawBin === "node"
			? process.execPath
			: rawBin.startsWith(".") || rawBin.includes("/") || rawBin.includes("\\")
				? resolveInside(rawBin)
				: rawBin;

	const args = command.slice(1).map((token) => {
		if (token.startsWith("./") || token.startsWith("../")) {
			return resolveInside(token);
		}
		return token;
	});

	return { bin, args };
}

export function buildIsolatedExtensionEnv(
	permissions: ExtensionPermissions,
	scratchDir: string,
	options: {
		readonly baseEnv?: NodeJS.ProcessEnv;
		readonly extraEnv?: Readonly<Record<string, string>>;
		readonly secretEnv?: Readonly<Record<string, string>>;
	},
): Record<string, string> {
	const source = options.baseEnv ?? process.env;
	const out: Record<string, string> = {};
	for (const key of SAFE_BASE_ENV_KEYS) {
		const val = source[key];
		if (val !== undefined) out[key] = val;
	}
	out.TMPDIR = scratchDir;
	out.TEMP = scratchDir;
	out.TMP = scratchDir;
	out.AUTORAG_EXT_SCRATCH = scratchDir;
	out.AUTORAG_EXT_FILESYSTEM = permissions.filesystem;
	out.AUTORAG_EXT_NETWORK = permissions.network === "none" ? "none" : permissions.network.join(",");
	if (permissions.network !== "none") {
		out.AUTORAG_EXT_ALLOWED_HOSTS = permissions.network.join(",");
	}
	if (options.extraEnv !== undefined) {
		for (const [k, v] of Object.entries(options.extraEnv)) {
			out[k] = v;
		}
	}
	if (options.secretEnv !== undefined) {
		for (const [k, v] of Object.entries(options.secretEnv)) {
			out[k] = v;
		}
	}
	return out;
}

function killProcessTree(pid: number, platform: NodeJS.Platform): void {
	if (platform === "win32") {
		try {
			const child = spawn(join(process.env.SystemRoot || "C:\\Windows", "System32", "taskkill.exe"), [
				"/F",
				"/T",
				"/PID",
				String(pid),
			]);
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

export async function runExtensionSubprocess(options: ExtensionSubprocessOptions): Promise<ExtensionSubprocessResult> {
	const platform = options.platform ?? process.platform;
	const maxOutputBytes = options.maxOutputBytes ?? 16 * 1024 * 1024;
	const scratchDir = realpathSync(mkdtempSync(join(tmpdir(), "autorag-ext-")));
	const allowedWritableDirs: string[] = [scratchDir];
	if (options.permissions.filesystem === "scoped-write") {
		for (const p of options.writablePaths ?? []) {
			if (p.trim().length > 0) allowedWritableDirs.push(resolve(p));
		}
	}

	let resolvedCmd: { readonly bin: string; readonly args: readonly string[] };
	try {
		resolvedCmd = resolveExtensionCommand(options.extensionDir, options.command);
	} catch (error) {
		rmSync(scratchDir, { recursive: true, force: true });
		return {
			exitCode: null,
			signal: null,
			stdout: "",
			stderr: "",
			timedOut: false,
			backend: "process-isolated",
			spawnError: error instanceof Error ? error.message : String(error),
		};
	}

	const needsFsRestriction =
		options.permissions.filesystem === "none" ||
		options.permissions.filesystem === "read-only" ||
		options.permissions.filesystem === "scoped-write";
	const needsNetRestriction = options.permissions.network === "none";

	let backend: ExtensionSandboxBackend = "process-isolated";
	let spawnBin = resolvedCmd.bin;
	let spawnArgs: readonly string[] = resolvedCmd.args;

	if ((needsFsRestriction || needsNetRestriction) && platform === "darwin") {
		const seatbelt = probeBinary(SEATBELT_BIN);
		if (seatbelt !== undefined) {
			const profile = buildExtensionSeatbeltProfile(options.permissions, allowedWritableDirs);
			backend = "seatbelt";
			spawnBin = seatbelt;
			spawnArgs = ["-p", profile, resolvedCmd.bin, ...resolvedCmd.args];
		}
	} else if ((needsFsRestriction || needsNetRestriction) && platform === "linux") {
		const bwrap = probeBinary("bwrap");
		if (bwrap !== undefined && probeBwrapUsable(bwrap, needsNetRestriction)) {
			const args: string[] = ["--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"];
			if (needsNetRestriction) args.push("--unshare-net");
			for (const dir of allowedWritableDirs) {
				if (!existsSync(dir)) mkdirSync(dir, { recursive: true });
				const realDir = realpathSync(dir);
				args.push("--bind", realDir, realDir);
				if (realDir !== dir) args.push("--bind", realDir, dir);
			}
			args.push("--", resolvedCmd.bin, ...resolvedCmd.args);
			backend = "bwrap";
			spawnBin = bwrap;
			spawnArgs = args;
		}
	}

	if (options.requireOsSandbox === true && backend === "process-isolated") {
		rmSync(scratchDir, { recursive: true, force: true });
		return {
			exitCode: null,
			signal: null,
			stdout: "",
			stderr: "",
			timedOut: false,
			backend,
			spawnError: `OS sandbox required for extension permissions (filesystem=${options.permissions.filesystem}, network=${options.permissions.network === "none" ? "none" : "allowlist"}) but unavailable on ${platform}`,
		};
	}

	const env = buildIsolatedExtensionEnv(options.permissions, scratchDir, {
		baseEnv: options.baseEnv,
		extraEnv: options.extraEnv,
		secretEnv: options.secretEnv,
	});
	const cwd = options.cwd ?? options.extensionDir;

	try {
		const child = spawn(spawnBin, [...spawnArgs], {
			cwd,
			env,
			detached: platform !== "win32",
			stdio: ["pipe", "pipe", "pipe"],
			windowsHide: true,
		});

		let stdoutBytes = 0;
		let stderrBytes = 0;
		const stdoutChunks: Buffer[] = [];
		const stderrChunks: Buffer[] = [];
		let timedOut = false;
		let timeoutHandle: NodeJS.Timeout | undefined;
		let spawnError: string | undefined;

		const onAbort = (): void => {
			if (child.pid !== undefined) killProcessTree(child.pid, platform);
		};

		if (options.signal !== undefined) {
			if (options.signal.aborted) onAbort();
			else options.signal.addEventListener("abort", onAbort, { once: true });
		}

		if (options.timeoutMs !== undefined && Number.isFinite(options.timeoutMs) && options.timeoutMs > 0) {
			timeoutHandle = setTimeout(() => {
				timedOut = true;
				if (child.pid !== undefined) killProcessTree(child.pid, platform);
			}, options.timeoutMs);
			timeoutHandle.unref?.();
		}

		child.stdout?.on("data", (chunk: Buffer) => {
			if (stdoutBytes < maxOutputBytes) {
				const remaining = maxOutputBytes - stdoutBytes;
				stdoutChunks.push(chunk.length <= remaining ? chunk : chunk.subarray(0, remaining));
				stdoutBytes += chunk.length;
			}
		});
		child.stderr?.on("data", (chunk: Buffer) => {
			if (stderrBytes < maxOutputBytes) {
				const remaining = maxOutputBytes - stderrBytes;
				stderrChunks.push(chunk.length <= remaining ? chunk : chunk.subarray(0, remaining));
				stderrBytes += chunk.length;
			}
		});

		if (options.stdin !== undefined) {
			child.stdin?.end(options.stdin, "utf8");
		} else {
			child.stdin?.end();
		}

		const outcome = await new Promise<{ readonly exitCode: number | null; readonly signal: NodeJS.Signals | null }>(
			(resolveExit) => {
				child.once("error", (err) => {
					spawnError = err.message;
					resolveExit({ exitCode: null, signal: null });
				});
				child.once("close", (code, sig) => {
					resolveExit({ exitCode: code, signal: sig });
				});
			},
		);

		if (timeoutHandle !== undefined) clearTimeout(timeoutHandle);
		if (options.signal !== undefined) options.signal.removeEventListener("abort", onAbort);

		return {
			exitCode: outcome.exitCode,
			signal: outcome.signal,
			stdout: Buffer.concat(stdoutChunks).toString("utf8"),
			stderr: Buffer.concat(stderrChunks).toString("utf8"),
			timedOut,
			backend,
			...(spawnError !== undefined ? { spawnError } : {}),
		};
	} finally {
		try {
			rmSync(scratchDir, { recursive: true, force: true });
		} catch {}
	}
}
