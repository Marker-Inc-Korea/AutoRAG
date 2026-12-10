import { type ChildProcess, spawn } from "node:child_process";
import { once } from "node:events";
import { lstatSync, readlinkSync, realpathSync } from "node:fs";
import { appendFile, mkdtemp, open, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve, sep } from "node:path";
import { AutoRAGAgent, type AutoRAGRefreshStatus, type AutoRAGWatchRefreshHandle } from "../../agent/agent.ts";
import { type AudioParseAgentOptions, resolveAudioParserOptions } from "../../agent/audio-parse-runtime.ts";
import { ffmpegBinaries } from "../../minsync/media-support.ts";
import {
	audioTranscriptionProviderSpec,
	DEFAULT_AUDIO_TRANSCRIPTION_MODEL,
	formatAudioTimestamp,
} from "../../parser/audio-transcribe.ts";
import {
	buildFileSegmenterArgs,
	buildMicPcmStreamArgs,
	buildMicSegmenterArgs,
	transcribeLiveSegments,
} from "../../parser/live-transcribe.ts";
import {
	DEFAULT_REALTIME_TRANSCRIPTION_MODEL,
	openRealtimeSession,
	type RealtimeSession,
	type RealtimeWsFactory,
	realtimeUrlFromBaseUrl,
} from "../../parser/realtime-transcribe.ts";
import { createTranscriptTranslator, type TranscriptTranslator } from "../../parser/transcript-translate.ts";
import { buildAgentOptions, type CliConfig, ConfigError, resolveConfig } from "../config.ts";
import { renderError } from "../output.ts";
import { abortOnSignal } from "../signal-abort.ts";
import type { CommandContext } from "./types.ts";

const DEFAULT_SEGMENT_SEC = 15;
const MIN_SEGMENT_SEC = 5;
const MAX_SEGMENT_SEC = 60;
const CHILD_EXIT_TIMEOUT_MS = 5000;
const INDEX_DEBOUNCE_MS = 1500;

export type ListenAgentFactory = (
	config: CliConfig,
) => Pick<AutoRAGAgent, "startWatchRefresh" | "refresh" | "getRefreshStatus">;

export type TranscriptTranslatorFactory = (opts: {
	readonly baseUrl: string;
	readonly apiKey: string;
	readonly targetLang: string;
}) => TranscriptTranslator;

export interface TranscriptLineTranslation {
	readonly chunk: string;
	readonly translated: boolean;
	readonly error?: unknown;
}

export async function translateTranscriptLine(opts: {
	readonly line: string;
	readonly text: string;
	readonly translator: TranscriptTranslator;
	readonly targetLang: string;
	readonly signal?: AbortSignal;
}): Promise<TranscriptLineTranslation> {
	try {
		const translation = await opts.translator(opts.text, opts.signal);
		return { chunk: `${opts.line}\n  [${opts.targetLang}] ${translation}\n`, translated: true };
	} catch (error) {
		return { chunk: `${opts.line}\n`, translated: false, error };
	}
}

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

function resolveRealtimeTarget(audioParse: AudioParseAgentOptions | false | undefined): {
	apiKey: string;
	baseUrl: string;
	language?: string;
} {
	if (audioParse === undefined || audioParse === false || audioParse.enabled === false) {
		throw new ConfigError("listen requires audioParse to be configured and enabled in the AutoRAG config.");
	}
	if (audioParse.provider?.trim() !== "alibaba") {
		throw new ConfigError("realtime and --translate require audioParse.provider 'alibaba'.");
	}
	const spec = audioTranscriptionProviderSpec("alibaba")!;
	const keyEnvNames = audioParse.apiKeyEnv
		? [audioParse.apiKeyEnv]
		: [spec.defaultApiKeyEnv, spec.fallbackApiKeyEnv].filter((name): name is string => name !== undefined);
	const apiKey = keyEnvNames.map((name) => process.env[name]).find((value) => value !== undefined && value !== "");
	if (!apiKey) {
		throw new Error(
			`audioParse requires ${audioParse.apiKeyEnv ?? spec.defaultApiKeyEnv} to be set for provider 'alibaba'.`,
		);
	}
	const envBaseUrl = spec.baseUrlEnv !== undefined ? process.env[spec.baseUrlEnv] : undefined;
	const baseUrl = audioParse.baseUrl ?? (envBaseUrl || undefined) ?? spec.defaultBaseUrl;
	return { apiKey, baseUrl, ...(audioParse.language !== undefined ? { language: audioParse.language } : {}) };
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

async function assertDistinctInputOutput(filePath: string, outPath: string): Promise<void> {
	const samePath = filePath === outPath;
	const [inputStat, outStat] = await Promise.all([
		stat(filePath).catch(() => undefined),
		stat(outPath).catch(() => undefined),
	]);
	const sameFile =
		inputStat !== undefined &&
		outStat !== undefined &&
		inputStat.dev === outStat.dev &&
		inputStat.ino === outStat.ino;
	if (samePath || sameFile) {
		throw new ConfigError("--file and --out must be different files; the transcript would overwrite the recording.");
	}
}

export async function runListen(ctx: CommandContext): Promise<number> {
	return runListenWithAgentFactory(ctx, (config) => new AutoRAGAgent(buildAgentOptions(config)));
}

export async function runListenWithAgentFactory(
	ctx: CommandContext,
	createAgent: ListenAgentFactory,
	createTranslator: TranscriptTranslatorFactory = createTranscriptTranslator,
	options: { readonly wsFactory?: RealtimeWsFactory } = {},
): Promise<number> {
	const stop = abortOnSignal();
	let translated = 0;
	let segmentDir: string | undefined;
	let child: ChildProcess | undefined;
	let watchHandle: AutoRAGWatchRefreshHandle | undefined;
	let agent: ReturnType<ListenAgentFactory> | undefined;
	let session: RealtimeSession | undefined;
	let indexState: AutoRAGRefreshStatus["state"] | undefined;

	async function finalizeIndexing(): Promise<void> {
		const current = agent;
		if (current === undefined) return;
		agent = undefined;
		let refreshFailed = false;
		try {
			await current.refresh();
		} catch (error) {
			refreshFailed = true;
			ctx.stderr(`listen final index refresh failed: ${error instanceof Error ? error.message : String(error)}`);
		}
		try {
			const status = await current.getRefreshStatus();
			indexState = status.state;
			if (status.state === "failed" && !refreshFailed) {
				ctx.stderr(`listen index failed: ${status.lastError ?? "no error recorded"}`);
			}
		} catch (error) {
			ctx.stderr(`listen index status failed: ${error instanceof Error ? error.message : String(error)}`);
		}
		watchHandle?.stop();
		watchHandle = undefined;
	}

	try {
		const outFlag = requirePathFlag(ctx, "out");
		const fileFlag = optionalValueFlag(ctx, "file");
		const micDevice = optionalValueFlag(ctx, "mic-device");
		const translateLang = optionalValueFlag(ctx, "translate");
		const realtime = ctx.flags.realtime === true;
		if (realtime && fileFlag !== undefined) {
			throw new ConfigError("--realtime cannot be combined with --file; realtime mode captures the microphone.");
		}
		if (realtime && ctx.flags["segment-sec"] !== undefined) {
			throw new ConfigError("--realtime does not accept --segment-sec; the server detects sentence boundaries.");
		}
		if (fileFlag !== undefined && micDevice !== undefined) {
			throw new ConfigError("--file and --mic-device cannot be combined; choose file input or microphone input.");
		}
		const segmentSec = segmentSecFromFlag(ctx);
		const microphone = fileFlag === undefined;

		const config = resolveConfig({ flags: ctx.flags, cwd: ctx.cwd });
		const realtimeTarget = realtime ? resolveRealtimeTarget(config.audioParse) : undefined;
		const translateTarget = translateLang !== undefined ? resolveRealtimeTarget(config.audioParse) : undefined;
		const audio = realtime ? undefined : resolveAudioParserOptions({ audioParse: config.audioParse });
		if (!realtime && audio === undefined) {
			throw new ConfigError("listen requires audioParse to be configured and enabled in the AutoRAG config.");
		}
		const model = realtime
			? DEFAULT_REALTIME_TRANSCRIPTION_MODEL
			: (audio!.model ?? DEFAULT_AUDIO_TRANSCRIPTION_MODEL);
		const outPath = resolve(ctx.cwd, outFlag);
		const filePath = fileFlag !== undefined ? resolve(ctx.cwd, fileFlag) : undefined;
		assertOutUnderSearchPath(outPath, config.searchPaths, ctx.cwd);
		if (filePath !== undefined) await assertDistinctInputOutput(filePath, outPath);

		const indexing = ctx.flags["no-index"] !== true;
		if (indexing) {
			agent = createAgent(config);
			watchHandle = agent.startWatchRefresh({ debounceMs: INDEX_DEBOUNCE_MS });
			watchHandle.trigger();
		}

		const translation =
			translateLang !== undefined && translateTarget !== undefined
				? {
						translator: createTranslator({
							baseUrl: translateTarget.baseUrl,
							apiKey: translateTarget.apiKey,
							targetLang: translateLang,
						}),
						targetLang: translateLang,
					}
				: undefined;
		const translationNotice =
			translateLang !== undefined
				? ` Translation target: ${translateLang}; transcript text is also sent to the translation provider.`
				: "";
		const appendTranscriptLine = async (line: string, text: string): Promise<void> => {
			if (translation === undefined || stop.signal.aborted) {
				await appendFile(outPath, `${line}\n`);
				return;
			}
			const result = await translateTranscriptLine({
				line,
				text,
				translator: translation.translator,
				targetLang: translation.targetLang,
				signal: stop.signal,
			});
			if (result.translated) {
				translated += 1;
			} else if (!stop.signal.aborted) {
				ctx.stderr(
					`listen translation failed: ${result.error instanceof Error ? result.error.message : String(result.error)}`,
				);
			}
			await appendFile(outPath, result.chunk);
		};

		const sourceName = microphone ? (micDevice ?? "microphone") : basename(outPath);
		const inputLabel = microphone ? `microphone (${micDevice ?? "default"})` : `file ${filePath!}`;
		await prepareOutFile(outPath, `# ${sourceName}\n\nLive transcript (Model: ${model}).\n\n`);

		if (realtimeTarget !== undefined) {
			let streamArgs: string[];
			try {
				streamArgs = buildMicPcmStreamArgs({
					platform: process.platform,
					...(micDevice !== undefined ? { device: micDevice } : {}),
				});
			} catch (error) {
				throw new ConfigError(error instanceof Error ? error.message : String(error));
			}
			session = await openRealtimeSession({
				url: realtimeUrlFromBaseUrl(realtimeTarget.baseUrl, model),
				apiKey: realtimeTarget.apiKey,
				...(realtimeTarget.language !== undefined ? { language: realtimeTarget.language } : {}),
				onSentence: async ({ text, startSec }) => {
					await appendTranscriptLine(`[${formatAudioTimestamp(startSec)}] ${text}`, text);
				},
				...(ctx.json ? {} : { onPartial: (text: string) => process.stdout.write(`\r${text}`) }),
				signal: stop.signal,
				...(options.wsFactory !== undefined ? { wsFactory: options.wsFactory } : {}),
			});
			const { ffmpeg } = ffmpegBinaries();
			const producer = spawn(ffmpeg, streamArgs, { stdio: ["ignore", "pipe", "pipe"] });
			child = producer;
			stop.signal.addEventListener("abort", () => producer.kill("SIGTERM"), { once: true });
			if (stop.signal.aborted) producer.kill("SIGTERM");
			const stderrChunks: Buffer[] = [];
			producer.stderr?.on("data", (chunk: Buffer) => stderrChunks.push(chunk));
			let ffmpegError: Error | undefined;
			producer.on("error", (error) => {
				ffmpegError ??= error;
				session?.close();
			});
			producer.on("close", (code, signal) => {
				if (code !== 0 && stop.received === undefined) {
					const stderr = Buffer.concat(stderrChunks).toString("utf8").slice(0, 2000);
					ffmpegError ??= new Error(
						code === null
							? `ffmpeg terminated by signal ${signal}: ${stderr}`
							: `ffmpeg exited with code ${code}: ${stderr}`,
					);
				}
				session?.close();
			});
			producer.stdout?.on("data", (chunk: Buffer) => {
				session?.feed(new Uint8Array(chunk.buffer, chunk.byteOffset, chunk.byteLength));
			});

			ctx.stdout(
				ctx.json
					? JSON.stringify({
							ok: true,
							mode: "listen",
							realtime: true,
							out: outPath,
							model,
							input: "microphone",
							index: indexing,
							translate: translateLang ?? null,
						})
					: `AutoRAG listen started (realtime, model=${model}, input=${inputLabel}, index=${indexing ? "on" : "off"}); microphone audio is streamed to the realtime transcription provider.${translationNotice} Ctrl-C to stop.`,
			);

			const summary = await session.done;
			if (ffmpegError !== undefined && stop.received === undefined) throw ffmpegError;
			if (!ctx.json) process.stdout.write("\n");
			await finalizeIndexing();
			ctx.stdout(
				ctx.json
					? JSON.stringify({
							ok: true,
							mode: "listen",
							stopped: true,
							...summary,
							translated,
							...(indexState !== undefined ? { indexState } : {}),
						})
					: `AutoRAG listen stopped (transcribed=${summary.transcribed}, skipped=${summary.skipped}${translateLang !== undefined ? `, translated=${translated}` : ""}).`,
			);
			return 0;
		}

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

		const { ffmpeg } = ffmpegBinaries(audio!.env);
		const segmenter = spawn(ffmpeg, segmenterArgs, {
			stdio: ["ignore", "ignore", "pipe"],
		});
		child = segmenter;
		stop.signal.addEventListener("abort", () => segmenter.kill("SIGTERM"), { once: true });
		if (stop.signal.aborted) segmenter.kill("SIGTERM");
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
						translate: translateLang ?? null,
					})
				: `AutoRAG listen started (model=${model}, segmentSec=${segmentSec}, input=${inputLabel}, index=${indexing ? "on" : "off"}); audio is sent to the configured transcription provider.${translationNotice} Ctrl-C to stop.`,
		);

		const summary = await transcribeLiveSegments({
			dir: segmentDir,
			segmentSec,
			transcriber: audio!.transcriber,
			...(audio!.language !== undefined ? { language: audio!.language } : {}),
			onLine: async (line) => {
				await appendTranscriptLine(line, line.replace(/^\[[0-9:]+\] /u, ""));
			},
			onError: (error, index) => {
				ctx.stderr(`listen segment ${index} failed: ${error instanceof Error ? error.message : String(error)}`);
			},
			producerDone: () => producerDone,
			signal: stop.signal,
		});
		if (ffmpegError !== undefined && stop.received === undefined) throw ffmpegError;

		await finalizeIndexing();
		ctx.stdout(
			ctx.json
				? JSON.stringify({
						ok: true,
						mode: "listen",
						stopped: true,
						...summary,
						translated,
						...(indexState !== undefined ? { indexState } : {}),
					})
				: `AutoRAG listen stopped (transcribed=${summary.transcribed}, skipped=${summary.skipped}, failed=${summary.failed}${translateLang !== undefined ? `, translated=${translated}` : ""}).`,
		);
		return 0;
	} catch (error) {
		ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
		return error instanceof ConfigError ? 2 : 1;
	} finally {
		stop.dispose();
		session?.close();
		if (child !== undefined) {
			child.kill("SIGTERM");
			await waitForChildExit(child);
		}
		await finalizeIndexing();
		if (segmentDir !== undefined) await rm(segmentDir, { recursive: true, force: true }).catch(() => undefined);
	}
}
