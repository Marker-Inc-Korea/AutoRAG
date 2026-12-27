import { spawn } from "node:child_process";
import { buildControlledEnv, setEnvEntry } from "../process/controlled-env.ts";
import { portableSpawnCommand } from "../process/portable-spawn.ts";
import { TREE_KILL_GRACE_MS, terminateProcessTree } from "../process/terminate-tree.ts";
import type {
	CrawlerCliOptions,
	CrawlerFailure,
	CrawlerProfile,
	CrawlerSearchOptions,
	CrawlerSearchResult,
	CrawlerSyncResult,
} from "./crawler-types.ts";

const DEFAULT_SEARCH_TIMEOUT_MS = 60_000;
const DEFAULT_MAX_BUFFER_BYTES = 1_048_576;

type ProcessResult = {
	readonly ok: boolean;
	readonly reason?: CrawlerFailure["reason"];
	readonly stdout: string;
	readonly stderr: string;
	readonly code: number | null;
};

type BufferState = {
	readonly text: string;
	readonly bytes: number;
	readonly capped: boolean;
};

export class CrawlerCliClient {
	private readonly profile: CrawlerProfile;
	private readonly options: CrawlerCliOptions;

	constructor(profile: CrawlerProfile, options: CrawlerCliOptions = {}) {
		this.profile = profile;
		this.options = options;
	}

	async sync(signal?: AbortSignal): Promise<CrawlerSyncResult> {
		const result = await this.run(
			this.profile.syncArgs(this.options),
			signal,
			this.options.indexTimeoutMs ?? this.options.timeoutMs,
		);
		if (!result.ok) return toFailure(result);
		const count = this.profile.parseSyncCount(result.stdout);
		if (count === undefined) return toFailure(result, "invalid-output");
		return { ok: true, count, stdout: result.stdout, stderr: result.stderr, code: result.code ?? 0 };
	}

	async search(query: string, options: CrawlerSearchOptions = {}): Promise<CrawlerSearchResult> {
		const topK = options.topK ?? 20;
		const result = await this.run(
			this.profile.searchArgs(this.options, query, topK),
			options.signal,
			this.options.timeoutMs ?? DEFAULT_SEARCH_TIMEOUT_MS,
		);
		if (!result.ok) return toFailure(result);
		const hits = this.profile.parseHits(result.stdout);
		if (hits === undefined) return toFailure(result, "invalid-output");
		return { ok: true, hits, stdout: result.stdout, stderr: result.stderr, code: result.code ?? 0 };
	}

	private async run(
		args: readonly string[],
		signal: AbortSignal | undefined,
		timeoutMs: number | undefined,
	): Promise<ProcessResult> {
		const env = buildControlledEnv({
			configuredEnv: this.options.env,
			allowedPrefixes: ["CRAWLKIT_", ...this.profile.allowedEnvPrefixes],
		});
		setEnvEntry(env, "CRAWLKIT_NO_UPDATE_CHECK", "1");
		return spawnCrawler(
			this.options.binaryPath ?? this.profile.binaryName,
			args,
			env,
			signal,
			this.options,
			timeoutMs,
			this.options.workspacePath,
		);
	}
}

function spawnCrawler(
	command: string,
	args: readonly string[],
	env: NodeJS.ProcessEnv,
	signal: AbortSignal | undefined,
	options: CrawlerCliOptions,
	timeoutMs: number | undefined,
	cwd?: string,
): Promise<ProcessResult> {
	return new Promise((resolve) => {
		const portable = portableSpawnCommand(command, args, process.platform, env);
		const child = spawn(portable.command, [...portable.args], {
			env,
			...(cwd === undefined ? {} : { cwd }),
			...(portable.windowsVerbatimArguments ? { windowsVerbatimArguments: true } : {}),
			detached: process.platform !== "win32",
			windowsHide: true,
			stdio: ["ignore", "pipe", "pipe"],
		});
		let stdout: BufferState = { text: "", bytes: 0, capped: false };
		let stderr: BufferState = { text: "", bytes: 0, capped: false };
		let settled = false;
		let finalReason: CrawlerFailure["reason"] | undefined;
		let pipeGuard: ReturnType<typeof setTimeout> | undefined;
		const maxBuffer = options.maxBufferBytes ?? DEFAULT_MAX_BUFFER_BYTES;
		const finish = (code: number | null): void => {
			if (settled) return;
			settled = true;
			if (timeout !== undefined) clearTimeout(timeout);
			clearTimeout(pipeGuard);
			signal?.removeEventListener("abort", abortHandler);
			resolve({
				ok: code === 0 && finalReason === undefined,
				...(finalReason !== undefined
					? { reason: finalReason }
					: code === 0
						? {}
						: { reason: "nonzero-exit" as const }),
				stdout: stdout.text,
				stderr: stderr.text,
				code,
			});
		};
		const timeout =
			timeoutMs !== undefined && timeoutMs > 0
				? setTimeout(() => {
						finalReason = "timeout";
						terminateProcessTree(child, "SIGKILL");
					}, timeoutMs)
				: undefined;
		const abortHandler = (): void => {
			finalReason ??= "aborted";
			terminateProcessTree(child, "SIGKILL");
		};
		if (signal?.aborted) abortHandler();
		signal?.addEventListener("abort", abortHandler, { once: true });
		child.stdout.setEncoding("utf8");
		child.stderr.setEncoding("utf8");
		child.stdout.on("data", (chunk: string) => {
			stdout = appendBounded(stdout, chunk, maxBuffer);
			if (stdout.capped) {
				finalReason ??= "stdout-too-large";
				terminateProcessTree(child, "SIGKILL");
			}
		});
		child.stderr.on("data", (chunk: string) => {
			stderr = appendBounded(stderr, chunk, maxBuffer);
			if (stderr.capped) {
				finalReason ??= "stderr-too-large";
				terminateProcessTree(child, "SIGKILL");
			}
		});
		child.on("error", (error: NodeJS.ErrnoException) => {
			if (settled) return;
			settled = true;
			if (timeout !== undefined) clearTimeout(timeout);
			clearTimeout(pipeGuard);
			signal?.removeEventListener("abort", abortHandler);
			resolve({
				ok: false,
				reason: error.code === "ENOENT" ? "binary-missing" : "spawn-error",
				stdout: stdout.text,
				stderr: "",
				code: null,
			});
		});
		child.on("exit", () => {
			if (settled) return;
			terminateProcessTree(child, "SIGKILL");
			pipeGuard = setTimeout(() => finish(child.exitCode), TREE_KILL_GRACE_MS);
		});
		child.on("close", (code) => finish(code));
	});
}

function appendBounded(state: BufferState, chunk: string, maxBytes: number): BufferState {
	const nextBytes = state.bytes + Buffer.byteLength(chunk);
	if (nextBytes <= maxBytes) return { text: state.text + chunk, bytes: nextBytes, capped: false };
	const remaining = Math.max(maxBytes - state.bytes, 0);
	return { text: state.text + chunk.slice(0, remaining), bytes: maxBytes, capped: true };
}

function toFailure(result: ProcessResult, reason?: CrawlerFailure["reason"]): CrawlerFailure {
	return {
		ok: false,
		reason: reason ?? result.reason ?? "nonzero-exit",
		stdout: result.stdout,
		stderr: boundDiagnosticText(result),
		code: result.code,
	};
}

function boundDiagnosticText(result: ProcessResult): string {
	if (result.stderr.length > 0) return result.stderr.trim().slice(0, 4000);
	if (result.stdout.length > 0) return result.stdout.trim().slice(0, 4000);
	return "";
}
