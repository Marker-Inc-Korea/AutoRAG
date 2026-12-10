import { type ChildProcess, spawn } from "node:child_process";
import { appendFile, mkdtemp, open, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, join, resolve, sep } from "node:path";
import { resolveAudioParserOptions } from "../../agent/audio-parse-runtime.ts";
import { ffmpegBinaries } from "../../minsync/media-support.ts";
import { DEFAULT_AUDIO_TRANSCRIPTION_MODEL } from "../../parser/audio-transcribe.ts";
import { buildFileSegmenterArgs, buildMicSegmenterArgs, transcribeLiveSegments } from "../../parser/live-transcribe.ts";
import { ConfigError, resolveConfig } from "../config.ts";
import { renderError } from "../output.ts";
import type { CommandContext } from "./types.ts";

const DEFAULT_SEGMENT_SEC = 15;
const MIN_SEGMENT_SEC = 5;
const MAX_SEGMENT_SEC = 60;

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

function assertOutUnderSearchPath(outPath: string, searchPaths: readonly string[]): void {
	const covered = searchPaths.some((root) => {
		const resolvedRoot = resolve(root);
		return outPath.startsWith(resolvedRoot.endsWith(sep) ? resolvedRoot : `${resolvedRoot}${sep}`);
	});
	if (!covered) {
		throw new ConfigError(`--out must live under a configured search path (got ${outPath}).`);
	}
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
	const controller = new AbortController();
	let segmentDir: string | undefined;
	let child: ChildProcess | undefined;
	let stopped = false;
	const stop = (): void => {
		stopped = true;
		child?.kill("SIGTERM");
		controller.abort();
	};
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
		assertOutUnderSearchPath(outPath, config.searchPaths);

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
		const stderrChunks: Buffer[] = [];
		segmenter.stderr?.on("data", (chunk: Buffer) => stderrChunks.push(chunk));
		let producerDone = false;
		let ffmpegError: Error | undefined;
		segmenter.on("error", (error) => {
			producerDone = true;
			ffmpegError = error;
		});
		segmenter.on("close", (code) => {
			producerDone = true;
			if (code !== 0 && !stopped) {
				const stderr = Buffer.concat(stderrChunks).toString("utf8");
				ffmpegError = new Error(`ffmpeg exited with code ${code}: ${stderr.slice(0, 2000)}`);
			}
		});
		process.once("SIGINT", stop);
		process.once("SIGTERM", stop);

		ctx.stdout(
			ctx.json
				? JSON.stringify({
						ok: true,
						mode: "listen",
						out: outPath,
						segmentSec,
						model,
						input: microphone ? "microphone" : "file",
					})
				: `AutoRAG listen started (model=${model}, segmentSec=${segmentSec}, input=${inputLabel}); audio is sent to the configured transcription provider. Ctrl-C to stop.`,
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
			signal: controller.signal,
		});
		if (ffmpegError !== undefined && !stopped) throw ffmpegError;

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
		process.off("SIGINT", stop);
		process.off("SIGTERM", stop);
		child?.kill("SIGTERM");
		if (segmentDir !== undefined) await rm(segmentDir, { recursive: true, force: true });
	}
}
