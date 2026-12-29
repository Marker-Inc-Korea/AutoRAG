import { execFile } from "node:child_process";
import { portableSpawnCommand } from "../process/portable-spawn.ts";
import type { HtMemDevice, HtMemInspectResult, HtMemSearchResponse } from "./types.ts";

const DEFAULT_TIMEOUT_MS = 30_000;
const MAX_BUFFER_BYTES = 16 * 1024 * 1024;

export interface RunHtMemCommandOptions {
	readonly binaryPath: string;
	readonly args: readonly string[];
	readonly timeoutMs?: number;
	readonly signal?: AbortSignal;
}

export class HtMemExecutionError extends Error {
	readonly exitCode: number | null;
	readonly stderr: string;

	constructor(message: string, exitCode: number | null, stderr: string) {
		super(message);
		this.name = "HtMemExecutionError";
		this.exitCode = exitCode;
		this.stderr = stderr;
	}
}

function parseLastJsonLine<T>(stdout: string, commandLabel: string): T {
	const lines = stdout
		.split(/\r?\n/)
		.map((line) => line.trim())
		.filter((line) => line.length > 0);
	for (let i = lines.length - 1; i >= 0; i -= 1) {
		const line = lines[i]!;
		if (!line.startsWith("{") && !line.startsWith("[")) continue;
		try {
			return JSON.parse(line) as T;
		} catch {}
	}
	throw new HtMemExecutionError(
		`ht-mem ${commandLabel} returned no parseable JSON line (stdout: ${stdout.slice(0, 400)})`,
		0,
		"",
	);
}

export function execHtMemCli(options: RunHtMemCommandOptions): Promise<string> {
	return new Promise((resolvePromise, rejectPromise) => {
		const portable = portableSpawnCommand(options.binaryPath, options.args);
		execFile(
			portable.command,
			[...portable.args],
			{
				timeout: options.timeoutMs ?? DEFAULT_TIMEOUT_MS,
				maxBuffer: MAX_BUFFER_BYTES,
				signal: options.signal,
				encoding: "utf8",
				windowsHide: true,
				...(portable.windowsVerbatimArguments ? { windowsVerbatimArguments: true } : {}),
			},
			(error, stdout, stderr) => {
				if (error) {
					const exitCode = typeof error.code === "number" ? error.code : null;
					const errDetail = stderr.trim() || error.message;
					rejectPromise(
						new HtMemExecutionError(
							`ht-mem exited with ${exitCode ?? error.code ?? "error"}: ${errDetail}`,
							exitCode,
							stderr,
						),
					);
					return;
				}
				resolvePromise(stdout);
			},
		);
	});
}

export interface InspectHtMemBundleOptions {
	readonly binaryPath: string;
	readonly bundlePath: string;
	readonly timeoutMs?: number;
	readonly signal?: AbortSignal;
}

export async function inspectHtMemBundle(options: InspectHtMemBundleOptions): Promise<HtMemInspectResult> {
	const stdout = await execHtMemCli({
		binaryPath: options.binaryPath,
		args: ["inspect", "--index", options.bundlePath],
		timeoutMs: options.timeoutMs,
		signal: options.signal,
	});
	return parseLastJsonLine<HtMemInspectResult>(stdout, "inspect");
}

export interface SearchHtMemBundleOptions {
	readonly binaryPath: string;
	readonly bundlePath: string;
	readonly query: string;
	readonly topK?: number;
	readonly device?: HtMemDevice;
	readonly beams?: string;
	readonly timeoutMs?: number;
	readonly signal?: AbortSignal;
}

export async function searchHtMemBundle(options: SearchHtMemBundleOptions): Promise<HtMemSearchResponse> {
	const args: string[] = [
		"search-bundle",
		"--bundle",
		options.bundlePath,
		"--query",
		options.query,
		"--top-k",
		String(options.topK ?? 10),
		"--device",
		options.device ?? "auto",
		"--warmup",
		"0",
		"--repeats",
		"1",
	];
	if (options.beams !== undefined && options.beams.trim().length > 0) {
		args.push("--beams", options.beams.trim());
	}
	const stdout = await execHtMemCli({
		binaryPath: options.binaryPath,
		args,
		timeoutMs: options.timeoutMs,
		signal: options.signal,
	});
	const parsed = parseLastJsonLine<HtMemSearchResponse>(stdout, "search-bundle");
	if (!Array.isArray(parsed.hits)) {
		throw new HtMemExecutionError("ht-mem search-bundle response missing hits array", 0, "");
	}
	return parsed;
}
