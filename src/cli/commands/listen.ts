import { type ChildProcess, spawn } from "node:child_process";
import { once } from "node:events";
import { lstatSync, readlinkSync, realpathSync } from "node:fs";
import { appendFile, mkdtemp, open, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve, sep } from "node:path";
import { AutoRAGAgent, type AutoRAGWatchRefreshHandle } from "../../agent/agent.ts";
import { resolveAudioParserOptions } from "../../agent/audio-parse-runtime.ts";
import { ffmpegBinaries } from "../../minsync/media-support.ts";
import { DEFAULT_AUDIO_TRANSCRIPTION_MODEL } from "../../parser/audio-transcribe.ts";
import { buildFileSegmenterArgs, buildMicSegmenterArgs, transcribeLiveSegments } from "../../parser/live-transcribe.ts";
import { buildAgentOptions, type CliConfig, ConfigError, resolveConfig } from "../config.ts";
import { renderError } from "../output.ts";
import { abortOnSignal } from "../signal-abort.ts";
import type { CommandContext } from "./types.ts";

const DEFAULT_SEGMENT_SEC = 15;
const MIN_SEGMENT_SEC = 5;
const MAX_SEGMENT_SEC = 60;
const CHILD_EXIT_TIMEOUT_MS = 5000;
const INDEX_DEBOUNCE_MS = 1500;

export type ListenAgentFactory = (config: CliConfig) => Pick<AutoRAGAgent, "startWatchRefresh">;

function requirePathFlag(ctx: CommandContext, name: string): string {
	const value = ctx.flags[name];
	if (typeof value !== "string" || value.trim().length === 0) {
		throw new ConfigError(`listen requires --${name} <path>.`);
	}
	return value;
}

function optionalValueFlag(ctx: CommandContext, name: string): string | undefined {
	const value = ctx.flags[name];
	if (value === undefined) return undefined;
	if (typeof value !== "string" || value.trim().length === 0) {
		throw new ConfigError(`--${name} requires a non-empty value.`);
	}
	return value.trim();
}

function segmentSecFromFlag(ctx: CommandContext): number {
	const value = ctx.flags["segment-sec"];
	if (value === undefined) return DEFAULT_SEGMENT_SEC;
	const parsed = typeof value === "string" ? Number(value.trim()) : Number.NaN;
	if (!Number.isInteger(parsed) || parsed < MIN_SEGMENT_SEC || parsed > MAX_SEGMENT_SEC) {
		throw new ConfigError(
			`--segment-sec must be an integer between ${MIN_SEGMENT_SEC} and ${MAX_SEGMENT_SEC} (got ${String(value)}).`,
		);
	}
	return parsed;
}

function realpathExistingAncestor(path: string): string {
	let current = path;
	for (;;) {
		try {
			return join(realpathSync(current), path.slice(current.length));
		} catch {
			const parent = dirname(current);
			if (parent === current) return path;
			current = parent;
		}
	}
}

function resolveOutSymlink(path: string): string {
	let current = path;
	for (let depth = 0; depth < 40; depth += 1) {
		try {
			if (!lstatSync(current).isSymbolicLink()) return current;
			current = resolve(dirname(current), readlinkSync(current));
		} catch {
			return current;
		}
	}
	return current;
}

export function assertOutUnderSearchPath(outPath: string, searchPaths: readonly string[], cwd: string): void {
	const normalizedOut = realpathExistingAncestor(resolveOutSymlink(resolve(cwd, outPath)));
	const covered = searchPaths.some((root) => {
		const normalizedRoot = realpathExistingAncestor(resolve(cwd, root));
		return normalizedOut.startsWith(normalizedRoot.endsWith(sep) ? normalizedRoot : `${normalizedRoot}${sep}`);
	});
	if (!covered) {
		throw new ConfigError(`--out must live under a configured search path (got ${outPath}).`);
	}
}

async function waitForChildExit(child: ChildProcess): Promise<void> {
	if (child.exitCode !== null || child.signalCode !== null) return;
	let timer: NodeJS.Timeout | undefined;
	await Promise.race([
		once(child, "close").catch(() => undefined),
		new Promise<void>((resolvePromise) => {
			timer = setTimeout(resolvePromise, CHILD_EXIT_TIMEOUT_MS);
		}),
	]);
	clearTimeout(timer);
}

async function prepareOutFile(outPath: string, header: string): Promise<void> {
	const handle = await open(outPath, "a+");
	try {
		const { size } = await handle.stat();
		if (size === 0) {
			await handle.appendFile(header);
			return;
		}
		const lastByte = Buffer.alloc(1);
		await handle.read(lastByte, 0, 1, size - 1);
		if (lastByte[0] !== 0x0a) await handle.appendFile("\n");
	} finally {
		await handle.close();
	}
}

export async function runListen(ctx: CommandContext): Promise<number> {
	return runListenWithAgentFactory(ctx, (config) => new AutoRAGAgent(buildAgentOptions(config)));
}

export async function runListenWithAgentFactory(ctx: CommandContext, createAgent: ListenAgentFactory): Promise<number> {
	const stop = abortOnSignal();
	let segmentDir: string | undefined;
	let child: ChildProcess | undefined;
	let watchHandle: AutoRAGWatchRefreshHandle | undefined;
	try {
		const outFlag = requirePathFlag(ctx, "out");
		const fileFlag = optionalValueFlag(ctx, "file");
		const micDevice = optionalValueFlag(ctx, "mic-device");
		const segmentSec = segmentSecFromFlag(ctx);
		if (fileFlag !== undefined && micDevice !== undefined) {
			throw new ConfigError("--file and --mic-device cannot be combined; choose file input or microphone input.");
		}
		const microphone = fileFlag === undefined;

		const config = resolveConfig({ flags: ctx.flags, cwd: ctx.cwd });
		const audio = resolveAudioParserOptions({ audioParse: config.audioParse });
		if (audio === undefined) {
			throw new ConfigError("listen requires audioParse to be configured and enabled in the AutoRAG config.");
		}
		const model = audio.model ?? DEFAULT_AUDIO_TRANSCRIPTION_MODEL;
		const outPath = resolve(ctx.cwd, outFlag);
		const filePath = fileFlag !== undefined ? resolve(ctx.cwd, fileFlag) : undefined;
		assertOutUnderSearchPath(outPath, config.searchPaths, ctx.cwd);

		const indexing = ctx.flags["no-index"] !== true;
		if (indexing) {
			const agent = createAgent(config);
			watchHandle = agent.startWatchRefresh({ debounceMs: INDEX_DEBOUNCE_MS });
			watchHandle.trigger();
		}

		const sourceName = microphone ? (micDevice ?? "microphone") : basename(filePath!);
		const inputLabel = microphone ? `microphone (${micDevice ?? "default"})` : `file ${filePath!}`;
		await prepareOutFile(outPath, `# ${sourceName}\n\nLive transcript (Model: ${model}).\n\n`);
		segmentDir = await mkdtemp(join(tmpdir(), "autorag-listen-"));

		let segmenterArgs: string[];
		if (filePath !== undefined) {
			segmenterArgs = buildFileSegmenterArgs({ path: filePath }, { segmentSec, outDir: segmentDir });
		} else {
			try {
				segmenterArgs = buildMicSegmenterArgs(
					{ platform: process.platform, ...(micDevice !== undefined ? { device: micDevice } : {}) },
					{ segmentSec, outDir: segmentDir },
				);
			} catch (error) {
				throw new ConfigError(error instanceof Error ? error.message : String(error));
			}
		}

		const { ffmpeg } = ffmpegBinaries(audio.env);
		const segmenter = spawn(ffmpeg, segmenterArgs, {
			stdio: ["ignore", "ignore", "pipe"],
		});
		child = segmenter;
		stop.signal.addEventListener("abort", () => segmenter.kill("SIGTERM"), { once: true });
		const stderrChunks: Buffer[] = [];
		segmenter.stderr?.on("data", (chunk: Buffer) => stderrChunks.push(chunk));
		let producerDone = false;
		let ffmpegError: Error | undefined;
		segmenter.on("error", (error) => {
			producerDone = true;
			ffmpegError ??= error;
		});
		segmenter.on("close", (code, signal) => {
			producerDone = true;
			if (code !== 0 && stop.received === undefined) {
				const stderr = Buffer.concat(stderrChunks).toString("utf8").slice(0, 2000);
				ffmpegError ??= new Error(
					code === null
						? `ffmpeg terminated by signal ${signal}: ${stderr}`
						: `ffmpeg exited with code ${code}: ${stderr}`,
				);
			}
		});

		ctx.stdout(
			ctx.json
				? JSON.stringify({
						ok: true,
						mode: "listen",
						out: outPath,
						segmentSec,
						model,
						input: microphone ? "microphone" : "file",
						index: indexing,
					})
				: `AutoRAG listen started (model=${model}, segmentSec=${segmentSec}, input=${inputLabel}, index=${indexing ? "on" : "off"}); audio is sent to the configured transcription provider. Ctrl-C to stop.`,
		);

		const summary = await transcribeLiveSegments({
			dir: segmentDir,
			segmentSec,
			transcriber: audio.transcriber,
			...(audio.language !== undefined ? { language: audio.language } : {}),
			onLine: async (line) => {
				await appendFile(outPath, `${line}\n`);
			},
			onError: (error, index) => {
				ctx.stderr(`listen segment ${index} failed: ${error instanceof Error ? error.message : String(error)}`);
			},
			producerDone: () => producerDone,
			signal: stop.signal,
		});
		if (ffmpegError !== undefined && stop.received === undefined) throw ffmpegError;

		ctx.stdout(
			ctx.json
				? JSON.stringify({ ok: true, mode: "listen", stopped: true, ...summary })
				: `AutoRAG listen stopped (transcribed=${summary.transcribed}, skipped=${summary.skipped}, failed=${summary.failed}).`,
		);
		return 0;
	} catch (error) {
		ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
		return error instanceof ConfigError ? 2 : 1;
	} finally {
		stop.dispose();
		watchHandle?.stop();
		if (child !== undefined) {
			child.kill("SIGTERM");
			await waitForChildExit(child);
		}
		if (segmentDir !== undefined) await rm(segmentDir, { recursive: true, force: true }).catch(() => undefined);
	}
}
