import { spawn, spawnSync } from "node:child_process";
import { accessSync, constants, readdirSync, readFileSync, statSync } from "node:fs";
import { totalmem } from "node:os";
import { basename, delimiter, join } from "node:path";
import { resolveUserHome } from "../config/home.ts";
import { pathEnvValue } from "../process/path-env.ts";

export const DEFAULT_DAEMON_MODEL = "google/embeddinggemma-2";
export const DEFAULT_TRANSCRIBE_MODEL = "openai/whisper-small";

export type DaemonKind = "dense" | "sparse" | "multimodal" | "late" | "transcribe";

const DEFAULT_KIND_MODELS: Readonly<Record<DaemonKind, string>> = {
	dense: DEFAULT_DAEMON_MODEL,
	sparse: "nlpai-lab/KURE-Sparse-nano",
	multimodal: "google/embeddinggemma-2",
	late: "perplexity-ai/pplx-embed-v2-late-0.6b",
	transcribe: DEFAULT_TRANSCRIBE_MODEL,
};

export type DaemonLauncher = "inl" | "minsync";

const LOOPBACK_HOSTS = new Set(["127.0.0.1", "::1", "localhost"]);
const HEALTH_TIMEOUT_MS = 2_000;
const HELP_PROBE_TIMEOUT_MS = 3_000;
const DEFAULT_READY_TIMEOUT_MS = 10 * 60 * 1_000;
const POLL_INTERVAL_MS = 150;
const STDERR_LIMIT = 4_000;
const STOP_TIMEOUT_MS = 15_000;
const GIB = 1024 * 1024 * 1024;

export function resolveDefaultDaemonIdleTimeoutSeconds(totalMemoryBytes: number = totalmem()): number {
	if (!Number.isFinite(totalMemoryBytes) || totalMemoryBytes <= 8 * GIB) return 180;
	if (totalMemoryBytes <= 16 * GIB) return 300;
	return 600;
}

const modelIdleSupportCache = new Map<string, { readonly stamp: string; readonly supported: boolean }>();

export function probeInlModelIdleTimeoutSupport(binaryPath: string, env: NodeJS.ProcessEnv = process.env): boolean {
	let stamp = "";
	try {
		const info = statSync(binaryPath);
		stamp = `${info.mtimeMs}:${info.size}`;
	} catch {
		return false;
	}
	const cached = modelIdleSupportCache.get(binaryPath);
	if (cached !== undefined && cached.stamp === stamp) return cached.supported;
	let supported = false;
	try {
		const res = spawnSync(binaryPath, ["serve", "--help"], {
			encoding: "utf8",
			timeout: HELP_PROBE_TIMEOUT_MS,
			windowsHide: true,
			env,
		});
		if (res.status === 0) {
			const combined = `${res.stdout ?? ""}\n${res.stderr ?? ""}`;
			supported = combined.includes("--model-idle-timeout");
		}
	} catch {}
	modelIdleSupportCache.set(binaryPath, { stamp, supported });
	return supported;
}

export interface InlDaemon {
	readonly baseUrl: string;
	readonly kind: DaemonKind;
	readonly model: string;
	readonly dimension: number;
	readonly instance: string;
	readonly started: boolean;
	readonly launcher?: DaemonLauncher;
	readonly pid?: number;
}

export class InlDaemonError extends Error {
	constructor(message: string, options?: ErrorOptions) {
		super(message, options);
		this.name = "InlDaemonError";
	}
}

export interface ProbeOptions {
	readonly home?: string;
	readonly kind?: DaemonKind;
	readonly model?: string;
	readonly fetchImpl?: typeof fetch;
}

export function inlServeStateRoot(home: string = resolveUserHome()): string {
	if (process.platform === "win32") {
		const local = process.env.LOCALAPPDATA ?? join(home, "AppData", "Local");
		return join(local, "im-not-llm", "serve");
	}
	return join(home, ".cache", "im-not-llm", "serve");
}

interface Health {
	readonly status?: string;
	readonly kind?: string;
	readonly model_id?: string;
	readonly dimension?: number;
	readonly instance?: string;
	readonly pid?: number;
}

async function probeStateDir(
	root: string,
	instance: string,
	wantedKind: DaemonKind,
	wantedModel: string,
	fetchImpl: typeof fetch,
): Promise<InlDaemon | undefined> {
	const dir = join(root, instance);
	const port = Number(readText(join(dir, "port")));
	const host = readText(join(dir, "host")) ?? "127.0.0.1";
	if (!Number.isInteger(port) || port <= 0 || !LOOPBACK_HOSTS.has(host)) return undefined;
	const baseUrl = `http://${host.includes(":") ? `[${host}]` : host}:${port}`;
	try {
		const response = await fetchImpl(`${baseUrl}/health`, { signal: AbortSignal.timeout(HEALTH_TIMEOUT_MS) });
		if (!response.ok) return undefined;
		const health = (await response.json()) as Health;
		if (health.status !== "ok") return undefined;
		if ((health.kind ?? "dense") !== wantedKind) return undefined;
		if (typeof health.model_id !== "string" || health.model_id.toLowerCase() !== wantedModel.toLowerCase())
			return undefined;
		if (typeof health.dimension !== "number") return undefined;
		return {
			baseUrl,
			kind: wantedKind,
			model: health.model_id,
			dimension: health.dimension,
			instance: health.instance ?? instance,
			started: false,
			...(typeof health.pid === "number" ? { pid: health.pid } : {}),
		};
	} catch {
		return undefined;
	}
}

export async function probeInlDaemon(options: ProbeOptions = {}): Promise<InlDaemon | undefined> {
	const root = inlServeStateRoot(options.home);
	const wantedKind = options.kind ?? "dense";
	const wantedModel = options.model ?? DEFAULT_KIND_MODELS[wantedKind];
	const fetchImpl = options.fetchImpl ?? fetch;
	let instances: string[];
	try {
		instances = readdirSync(root);
	} catch {
		return undefined;
	}
	for (const instance of instances) {
		const found = await probeStateDir(root, instance, wantedKind, wantedModel, fetchImpl);
		if (found !== undefined) return found;
	}
	return undefined;
}

function readText(path: string): string | undefined {
	try {
		return readFileSync(path, "utf8").trim();
	} catch {
		return undefined;
	}
}

export interface EnsureDaemonOptions extends ProbeOptions {
	readonly env?: NodeJS.ProcessEnv;
	readonly cwd?: string;
	readonly device?: string;
	readonly dtype?: string;
	readonly readyTimeoutMs?: number;
	readonly idleTimeoutSeconds?: number;
	readonly modelIdleTimeoutSeconds?: number;
	readonly launcher?: { readonly path: string; readonly kind?: DaemonLauncher };
	readonly resolveMinSyncBinary?: () => Promise<string>;
}

function lookupExecutableInPath(env: NodeJS.ProcessEnv, name: string): string | undefined {
	const pathEnv = pathEnvValue(env);
	if (typeof pathEnv !== "string" || pathEnv.length === 0) return undefined;
	const execName = process.platform === "win32" ? `${name}.exe` : name;
	for (const dir of pathEnv.split(delimiter)) {
		if (dir.length === 0) continue;
		const candidate = join(dir, execName);
		try {
			accessSync(candidate, constants.X_OK);
			return candidate;
		} catch {}
	}
	return undefined;
}

function inferLauncherKind(path: string): DaemonLauncher {
	const name = basename(path)
		.replace(/\.exe$/i, "")
		.toLowerCase();
	return name.includes("minsync") ? "minsync" : "inl";
}

async function resolveLauncher(
	options: EnsureDaemonOptions,
	env: NodeJS.ProcessEnv,
): Promise<{ readonly path: string; readonly kind: DaemonLauncher }> {
	if (options.launcher !== undefined) {
		return { path: options.launcher.path, kind: options.launcher.kind ?? inferLauncherKind(options.launcher.path) };
	}
	const inl = lookupExecutableInPath(env, "inl");
	if (inl !== undefined) return { path: inl, kind: "inl" };
	if (options.kind === "transcribe") {
		throw new InlDaemonError(
			"`inl` is not on PATH: install im-not-llm (`cargo install inl-server --locked`) to run local audio transcription",
		);
	}
	if (options.resolveMinSyncBinary !== undefined) {
		const path = await options.resolveMinSyncBinary();
		return { path, kind: inferLauncherKind(path) };
	}
	const minsync = lookupExecutableInPath(env, "minsync");
	if (minsync !== undefined) return { path: minsync, kind: "minsync" };
	throw new InlDaemonError(
		"neither `inl` nor `minsync` is on PATH: install im-not-llm (`cargo install inl-server --locked`) or MinSync, then retry",
	);
}

function launcherArgs(
	kind: DaemonLauncher,
	options: EnsureDaemonOptions,
	supportsModelIdleTimeout: boolean,
): readonly string[] {
	if (kind === "inl") {
		const args = ["serve"];
		if (options.idleTimeoutSeconds !== undefined) {
			args.push("--idle-timeout", String(options.idleTimeoutSeconds));
		}
		if (options.modelIdleTimeoutSeconds !== undefined) {
			if (supportsModelIdleTimeout) {
				args.push("--model-idle-timeout", String(options.modelIdleTimeoutSeconds));
			} else if (options.idleTimeoutSeconds === undefined && options.modelIdleTimeoutSeconds > 0) {
				args.push("--idle-timeout", String(options.modelIdleTimeoutSeconds));
			}
		} else if (options.idleTimeoutSeconds === undefined && supportsModelIdleTimeout) {
			args.push("--model-idle-timeout", String(resolveDefaultDaemonIdleTimeoutSeconds()));
		}
		const engine = options.kind ?? "dense";
		if (engine === "sparse") args.push("--sparse");
		else if (engine === "multimodal") args.push("--multimodal");
		else if (engine === "late") args.push("--late");
		else if (engine === "transcribe") args.push("--transcribe");
		if (options.model !== undefined) args.push("--model", options.model);
		if (options.device !== undefined && options.device.trim() !== "") args.push("--device", options.device.trim());
		if (options.dtype !== undefined && options.dtype.trim() !== "") args.push("--dtype", options.dtype.trim());
		return args;
	}
	const args = ["serve", "--format", "json", "--quiet"];
	const engine = options.kind ?? "dense";
	if (engine === "sparse") args.push("--sparse");
	else if (engine === "multimodal") args.push("--multimodal");
	if (options.model !== undefined) {
		const prefix = engine === "multimodal" ? "native-multimodal:" : "native:";
		const id = options.model.includes(":") ? options.model : `${prefix}${options.model}`;
		args.push("--embedder", id);
	}
	const effectiveIdle =
		options.idleTimeoutSeconds ??
		(options.modelIdleTimeoutSeconds !== undefined && options.modelIdleTimeoutSeconds > 0
			? options.modelIdleTimeoutSeconds
			: undefined);
	if (effectiveIdle !== undefined) args.push("--idle-timeout", String(effectiveIdle));
	return args;
}

export async function ensureInlDaemon(options: EnsureDaemonOptions): Promise<InlDaemon> {
	const running = await probeInlDaemon(options);
	if (running !== undefined) return running;

	const env = options.env ?? process.env;
	const launcher = await resolveLauncher(options, env);
	const label = launcher.kind === "inl" ? "inl serve" : "minsync serve";
	const supportsModelIdleTimeout =
		launcher.kind === "inl" &&
		(options.modelIdleTimeoutSeconds !== undefined || options.idleTimeoutSeconds === undefined)
			? probeInlModelIdleTimeoutSupport(launcher.path, env)
			: false;
	const child = spawn(launcher.path, launcherArgs(launcher.kind, options, supportsModelIdleTimeout), {
		env,
		...(options.cwd === undefined ? {} : { cwd: options.cwd }),
		detached: process.platform !== "win32",
		windowsHide: true,
		stdio: ["ignore", "ignore", "pipe"],
	});
	let stderr = "";
	child.stderr?.setEncoding("utf8");
	child.stderr?.on("data", (chunk: string) => {
		stderr = (stderr + chunk).slice(-STDERR_LIMIT);
	});
	let exit: { readonly code: number | null } | undefined;
	let spawnError: Error | undefined;
	child.on("error", (error) => {
		spawnError = error;
	});
	child.on("exit", (code) => {
		exit = { code };
	});

	const deadline = Date.now() + (options.readyTimeoutMs ?? DEFAULT_READY_TIMEOUT_MS);
	try {
		while (Date.now() < deadline) {
			if (spawnError !== undefined) {
				throw new InlDaemonError(`could not start \`${label}\`: ${spawnError.message}`, { cause: spawnError });
			}
			const found = await probeInlDaemon(options);
			if (found !== undefined) {
				child.stderr?.destroy();
				child.unref();
				return {
					...found,
					started: true,
					launcher: launcher.kind,
					...(child.pid === undefined ? {} : { pid: child.pid }),
				};
			}
			if (exit !== undefined) {
				const answered = await probeInlDaemon(options);
				if (answered !== undefined) return { ...answered, started: false };
				throw new InlDaemonError(
					exit.code === 0
						? `\`${label}\` exited without a server being available: ${stderr.trim() || "(no output)"}`
						: `\`${label}\` exited with code ${exit.code ?? "unknown"} before it was ready: ${stderr.trim() || "(no output)"}`,
				);
			}
			await new Promise((resolve) => setTimeout(resolve, POLL_INTERVAL_MS));
		}
		throw new InlDaemonError(
			`\`${label}\` was not ready within ${Math.round((options.readyTimeoutMs ?? DEFAULT_READY_TIMEOUT_MS) / 1000)}s: ${stderr.trim() || "(no output)"}`,
		);
	} catch (error) {
		if (exit === undefined) child.kill("SIGTERM");
		throw error;
	}
}

export interface StopDaemonOptions extends ProbeOptions {
	readonly timeoutMs?: number;
}

export async function stopInlDaemon(options: StopDaemonOptions = {}): Promise<InlDaemon | undefined> {
	const running = await probeInlDaemon(options);
	if (running === undefined) return undefined;
	if (running.pid === undefined) {
		throw new InlDaemonError("the running daemon did not report its pid, so it cannot be stopped from here");
	}
	process.kill(running.pid, "SIGTERM");
	const deadline = Date.now() + (options.timeoutMs ?? STOP_TIMEOUT_MS);
	while (Date.now() < deadline) {
		if ((await probeInlDaemon(options)) === undefined) return running;
		await new Promise((resolve) => setTimeout(resolve, POLL_INTERVAL_MS));
	}
	throw new InlDaemonError(
		`the daemon (pid ${running.pid}) did not stop within ${(options.timeoutMs ?? STOP_TIMEOUT_MS) / 1000}s`,
	);
}
