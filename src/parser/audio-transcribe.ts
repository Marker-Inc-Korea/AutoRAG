import { spawn } from "node:child_process";
import { basename, extname } from "node:path";
import { DEFAULT_DAZZI_TRANSCRIPTION_MODEL_ID, normalizeBaseUrl } from "../cloud/config.ts";
import { type EnsureDaemonOptions, ensureInlDaemon, type InlDaemon } from "../embedding/daemon.ts";
import { ffmpegBinaries } from "../minsync/media-support.ts";
import {
	ALIBABA_API_KEY_ENV,
	ALIBABA_BASE_URL_ENV,
	ALIBABA_DEFAULT_BASE_URL,
	DASHSCOPE_API_KEY_ENV,
} from "../providers/alibaba.ts";
import { ParseError } from "./errors.ts";
import { mediaKindOfPath, STANDALONE_AUDIO_EXTENSIONS, STANDALONE_VIDEO_EXTENSIONS } from "./media-metadata.ts";
import { type ParseInput, type ParseOutput, Parser } from "./types.ts";

export const DEFAULT_AUDIO_TRANSCRIPTION_MODEL = DEFAULT_DAZZI_TRANSCRIPTION_MODEL_ID;
export const LOCAL_AUDIO_TRANSCRIPTION_PROVIDER = "local";
export const DEFAULT_LOCAL_AUDIO_TRANSCRIPTION_MODEL = "openai/whisper-small";
export const LOCAL_WHISPER_BASE_MODEL = "openai/whisper-base";
export const DEFAULT_LOCAL_AUDIO_MAX_CHUNK_SEC = 28;
export const DEFAULT_LOCAL_AUDIO_CONCURRENCY = 1;
export const DEFAULT_LOCAL_AUDIO_IDLE_TIMEOUT_SEC = 300;
export const DEFAULT_AUDIO_MAX_DURATION_SEC = 14_400;
export const DEFAULT_AUDIO_SEGMENT_CONCURRENCY = 3;
export const DEFAULT_AUDIO_HTTP_TIMEOUT_MS = 120_000;
export const DEFAULT_ALIBABA_AUDIO_TRANSCRIPTION_MODEL = "qwen3.8-omni-flash";
export const DEFAULT_ALIBABA_AUDIO_MAX_CHUNK_SEC = 60;

export interface AudioTranscriptionModelSpec {
	readonly provider: string;
	readonly id: string;
	readonly label: string;
}

export interface AudioTranscriptionProviderSpec {
	readonly id: string;
	readonly defaultBaseUrl: string;
	readonly defaultApiKeyEnv?: string;
	readonly fallbackApiKeyEnv?: string;
	readonly baseUrlEnv?: string;
	readonly requiresApiKey?: boolean;
	readonly sendZdr?: boolean;
	readonly protocol?: "audio-transcriptions" | "chat-input-audio";
	readonly defaultMaxChunkSec?: number;
	readonly models: readonly AudioTranscriptionModelSpec[];
}

export const AUDIO_TRANSCRIPTION_PROVIDERS: Readonly<Record<string, AudioTranscriptionProviderSpec>> = {
	local: {
		id: LOCAL_AUDIO_TRANSCRIPTION_PROVIDER,
		defaultBaseUrl: "",
		requiresApiKey: false,
		models: [
			{
				provider: LOCAL_AUDIO_TRANSCRIPTION_PROVIDER,
				id: "openai/whisper-small",
				label: "Whisper Small (244M, Local)",
			},
			{
				provider: LOCAL_AUDIO_TRANSCRIPTION_PROVIDER,
				id: "openai/whisper-base",
				label: "Whisper Base (74M, Local)",
			},
			{
				provider: LOCAL_AUDIO_TRANSCRIPTION_PROVIDER,
				id: "openai/whisper-tiny",
				label: "Whisper Tiny (39M, Local)",
			},
		],
	},
	dazzi: {
		id: "dazzi",
		defaultBaseUrl: "https://api.dazziapp.com/v1",
		models: [
			{ provider: "dazzi", id: "qwen/qwen3-asr-1.7b", label: "Qwen3 ASR 1.7B" },
			{ provider: "dazzi", id: "google/stt-v2-standard", label: "Google STT V2 Standard" },
		],
	},
	openrouter: {
		id: "openrouter",
		defaultBaseUrl: "https://openrouter.ai/api/v1",
		defaultApiKeyEnv: "OPENROUTER_API_KEY",
		sendZdr: true,
		models: [
			{ provider: "openrouter", id: "qwen/qwen3-asr-1.7b", label: "Qwen3 ASR 1.7B" },
			{ provider: "openrouter", id: "qwen/qwen3-asr-0.6b", label: "Qwen3 ASR 0.6B" },
			{ provider: "openrouter", id: "nvidia/nemotron-3.5-transcribe", label: "Nemotron 3.5 Transcribe" },
			{ provider: "openrouter", id: "microsoft/mai-transcribe-2.5", label: "MAI-Transcribe 2.5" },
			{ provider: "openrouter", id: "mistralai/voxtral-small-transcribe-3-0", label: "Voxtral Small Transcribe 3" },
			{ provider: "openrouter", id: "mistralai/voxtral-mini-transcribe-3-0", label: "Voxtral Mini Transcribe 3" },
			{ provider: "openrouter", id: "elevenlabs/scribe-v2", label: "ElevenLabs Scribe v2" },
			{ provider: "openrouter", id: "openai/whisper-large-v3-turbo", label: "Whisper Large v3 Turbo" },
			{ provider: "openrouter", id: "openai/whisper-large-v3", label: "Whisper Large v3" },
			{ provider: "openrouter", id: "deepgram/nova-3", label: "Deepgram Nova-3" },
		],
	},
	openai: {
		id: "openai",
		defaultBaseUrl: "https://api.openai.com/v1",
		defaultApiKeyEnv: "OPENAI_API_KEY",
		models: [
			{ provider: "openai", id: "gpt-4o-mini-transcribe", label: "GPT-4o Mini Transcribe" },
			{ provider: "openai", id: "gpt-4o-transcribe", label: "GPT-4o Transcribe" },
			{ provider: "openai", id: "whisper-1", label: "Whisper 1" },
		],
	},
	groq: {
		id: "groq",
		defaultBaseUrl: "https://api.groq.com/openai/v1",
		defaultApiKeyEnv: "GROQ_API_KEY",
		models: [
			{ provider: "groq", id: "whisper-large-v3-turbo", label: "Whisper Large v3 Turbo" },
			{ provider: "groq", id: "whisper-large-v3", label: "Whisper Large v3" },
		],
	},
	mistral: {
		id: "mistral",
		defaultBaseUrl: "https://api.mistral.ai/v1",
		defaultApiKeyEnv: "MISTRAL_API_KEY",
		models: [
			{ provider: "mistral", id: "voxtral-mini-latest", label: "Voxtral Mini Transcribe" },
			{ provider: "mistral", id: "voxtral-small-latest", label: "Voxtral Small Transcribe" },
		],
	},
	alibaba: {
		id: "alibaba",
		defaultBaseUrl: ALIBABA_DEFAULT_BASE_URL,
		defaultApiKeyEnv: ALIBABA_API_KEY_ENV,
		fallbackApiKeyEnv: DASHSCOPE_API_KEY_ENV,
		baseUrlEnv: ALIBABA_BASE_URL_ENV,
		protocol: "chat-input-audio",
		defaultMaxChunkSec: DEFAULT_ALIBABA_AUDIO_MAX_CHUNK_SEC,
		models: [{ provider: "alibaba", id: DEFAULT_ALIBABA_AUDIO_TRANSCRIPTION_MODEL, label: "Qwen3.8 Omni Flash" }],
	},
};

const AUDIO_TRANSCRIPTION_MODEL_ID_PATTERN =
	/(?:^|[/_-])(?:whisper|asr|transcribe|scribe-v\d|parakeet|chirp|stt|nova-3)(?:$|[/_.-])/iu;

export function isAudioTranscriptionModelId(modelId: string): boolean {
	return AUDIO_TRANSCRIPTION_MODEL_ID_PATTERN.test(modelId.trim());
}

export function audioTranscriptionProviderSpec(providerId: string): AudioTranscriptionProviderSpec | undefined {
	return AUDIO_TRANSCRIPTION_PROVIDERS[providerId];
}

export function audioTranscriptionModelsFor(
	providerId: string,
	discoveredModels: readonly {
		readonly id: string;
		readonly name?: string;
		readonly outputModalities?: readonly string[];
	}[] = [],
): readonly AudioTranscriptionModelSpec[] {
	const curated = AUDIO_TRANSCRIPTION_PROVIDERS[providerId]?.models ?? [];
	const seen = new Set(curated.map((m) => m.id));
	const out: AudioTranscriptionModelSpec[] = [...curated];
	for (const candidate of discoveredModels) {
		if (seen.has(candidate.id)) continue;
		const isTranscriptionOutput = candidate.outputModalities?.includes("transcription") === true;
		if (isTranscriptionOutput || isAudioTranscriptionModelId(candidate.id)) {
			seen.add(candidate.id);
			out.push({ provider: providerId, id: candidate.id, label: candidate.name ?? candidate.id });
		}
	}
	return out;
}

export interface AudioVadOptions {
	readonly enabled?: boolean;
	readonly noiseDb?: number;
	readonly minSilenceSec?: number;
	readonly minSpeechSec?: number;
	readonly padSec?: number;
	readonly maxChunkSec?: number;
}

export const DEFAULT_AUDIO_VAD_OPTIONS = {
	enabled: true,
	noiseDb: -32,
	minSilenceSec: 0.6,
	minSpeechSec: 0.25,
	padSec: 0.15,
	maxChunkSec: 180,
} as const;

export interface SpeechSegment {
	readonly startSec: number;
	readonly endSec: number;
}

export interface AudioTranscriptionSegment extends SpeechSegment {
	readonly text: string;
}

export interface AudioTranscriberInput {
	readonly audio: Uint8Array;
	readonly fileName: string;
	readonly mimeType: string;
	readonly language?: string;
	readonly signal?: AbortSignal;
}

export interface AudioTranscriberOutput {
	readonly text: string;
	readonly durationSec?: number;
}

export type AudioTranscriber = (input: AudioTranscriberInput) => Promise<AudioTranscriberOutput>;

export interface AudioTranscriptionResult {
	readonly markdown: string;
	readonly durationSec: number;
	readonly speechSegments: readonly SpeechSegment[];
	readonly segments: readonly AudioTranscriptionSegment[];
	readonly skippedNoSpeech: boolean;
}

export interface AudioTranscriptionParserOptions {
	readonly transcriber: AudioTranscriber;
	readonly model?: string;
	readonly language?: string;
	readonly includeVideo?: boolean;
	readonly vad?: AudioVadOptions;
	readonly concurrency?: number;
	readonly maxDurationSec?: number;
	readonly env?: NodeJS.ProcessEnv;
}

function roundSec(value: number): number {
	return Math.round(value * 1000) / 1000;
}

function chunkSegment(segment: SpeechSegment, maxChunkSec: number): SpeechSegment[] {
	if (segment.endSec - segment.startSec <= maxChunkSec) return [segment];
	const chunks: SpeechSegment[] = [];
	let cursor = segment.startSec;
	while (cursor < segment.endSec - 0.01) {
		const next = Math.min(segment.endSec, cursor + maxChunkSec);
		chunks.push({ startSec: roundSec(cursor), endSec: roundSec(next) });
		cursor = next;
	}
	return chunks;
}

export function parseSilenceDetectStderr(
	stderr: string,
	totalDurationSec: number,
	options: AudioVadOptions = {},
): SpeechSegment[] {
	if (!Number.isFinite(totalDurationSec) || totalDurationSec <= 0) return [];
	const minSpeechSec = Math.max(0.05, options.minSpeechSec ?? DEFAULT_AUDIO_VAD_OPTIONS.minSpeechSec);
	const padSec = Math.max(0, options.padSec ?? DEFAULT_AUDIO_VAD_OPTIONS.padSec);
	const maxChunkSec = Math.max(5, options.maxChunkSec ?? DEFAULT_AUDIO_VAD_OPTIONS.maxChunkSec);

	const silences: Array<{ start: number; end: number }> = [];
	let openStart: number | undefined;
	for (const line of stderr.split(/\r?\n/u)) {
		const startMatch = /silence_start:\s*([-0-9.]+)/u.exec(line);
		if (startMatch) {
			const val = Number.parseFloat(startMatch[1]!);
			if (Number.isFinite(val)) openStart = Math.max(0, val);
			continue;
		}
		const endMatch = /silence_end:\s*([-0-9.]+)/u.exec(line);
		if (endMatch) {
			const end = Number.parseFloat(endMatch[1]!);
			if (Number.isFinite(end)) {
				const start = openStart ?? 0;
				silences.push({ start: Math.min(start, totalDurationSec), end: Math.min(end, totalDurationSec) });
				openStart = undefined;
			}
		}
	}
	if (openStart !== undefined) {
		silences.push({ start: Math.min(openStart, totalDurationSec), end: totalDurationSec });
	}

	const rawSpeech: SpeechSegment[] = [];
	let cursor = 0;
	for (const s of silences) {
		if (s.start > cursor) {
			rawSpeech.push({ startSec: cursor, endSec: s.start });
		}
		cursor = Math.max(cursor, s.end);
	}
	if (cursor < totalDurationSec) {
		rawSpeech.push({ startSec: cursor, endSec: totalDurationSec });
	}

	const filtered = rawSpeech.filter((seg) => seg.endSec - seg.startSec >= minSpeechSec);
	if (filtered.length === 0) return [];

	const padded: SpeechSegment[] = [];
	for (const seg of filtered) {
		const startSec = roundSec(Math.max(0, seg.startSec - padSec));
		const endSec = roundSec(Math.min(totalDurationSec, seg.endSec + padSec));
		const prev = padded[padded.length - 1];
		if (prev && startSec <= prev.endSec) {
			padded[padded.length - 1] = { startSec: prev.startSec, endSec: Math.max(prev.endSec, endSec) };
		} else {
			padded.push({ startSec, endSec });
		}
	}

	return padded.flatMap((seg) => chunkSegment(seg, maxChunkSec));
}

export function formatAudioTimestamp(seconds: number): string {
	const clamped = Math.max(0, Math.floor(seconds));
	const h = Math.floor(clamped / 3600);
	const m = Math.floor((clamped % 3600) / 60);
	const s = clamped % 60;
	const mm = String(m).padStart(2, "0");
	const ss = String(s).padStart(2, "0");
	return h > 0 ? `${String(h).padStart(2, "0")}:${mm}:${ss}` : `${mm}:${ss}`;
}

export function formatAudioTranscriptMarkdown(input: {
	readonly fileName: string;
	readonly mediaKind: "audio" | "video";
	readonly durationSec: number;
	readonly modelId: string;
	readonly segments: readonly AudioTranscriptionSegment[];
	readonly skippedNoSpeech: boolean;
}): string {
	const label = input.mediaKind === "video" ? "Video" : "Audio";
	const header = `# ${input.fileName}\n\n${label} transcript (Duration: ${formatAudioTimestamp(input.durationSec)}, Model: ${input.modelId}).`;
	if (input.skippedNoSpeech || input.segments.length === 0) {
		return `${header}\n\nNo speech detected by local VAD; skipped transcription.`;
	}
	const body = input.segments
		.map((seg) => `[${formatAudioTimestamp(seg.startSec)} - ${formatAudioTimestamp(seg.endSec)}] ${seg.text}`)
		.join("\n\n");
	return `${header}\n\n${body}`;
}

function runBinaryCapture(
	binary: string,
	args: readonly string[],
	options: { readonly signal?: AbortSignal; readonly timeoutMs?: number } = {},
): Promise<{ readonly stdout: Buffer; readonly stderr: string }> {
	return new Promise((resolvePromise, rejectPromise) => {
		if (options.signal?.aborted) {
			rejectPromise(new Error("Audio processing aborted"));
			return;
		}
		const child = spawn(binary, args, { stdio: ["ignore", "pipe", "pipe"] });
		const outChunks: Buffer[] = [];
		const errChunks: Buffer[] = [];
		let settled = false;
		const timer =
			options.timeoutMs !== undefined
				? setTimeout(() => {
						if (!settled) {
							settled = true;
							child.kill();
							rejectPromise(new Error(`${binary} timed out after ${options.timeoutMs}ms`));
						}
					}, options.timeoutMs)
				: undefined;

		const cleanup = (): void => {
			if (timer !== undefined) clearTimeout(timer);
			options.signal?.removeEventListener("abort", onAbort);
		};
		const onAbort = (): void => {
			if (!settled) {
				settled = true;
				child.kill();
				cleanup();
				rejectPromise(new Error("Audio processing aborted"));
			}
		};
		options.signal?.addEventListener("abort", onAbort, { once: true });

		child.stdout?.on("data", (chunk: Buffer) => outChunks.push(chunk));
		child.stderr?.on("data", (chunk: Buffer) => errChunks.push(chunk));
		child.on("error", (err) => {
			if (settled) return;
			settled = true;
			cleanup();
			rejectPromise(err);
		});
		child.on("close", (code) => {
			if (settled) return;
			settled = true;
			cleanup();
			const stderr = Buffer.concat(errChunks).toString("utf8");
			if (code !== 0) {
				rejectPromise(new Error(`${binary} exited with code ${code}: ${stderr.slice(0, 400)}`));
				return;
			}
			resolvePromise({ stdout: Buffer.concat(outChunks), stderr });
		});
	});
}

export async function probeAudioDurationSec(
	sourcePath: string,
	options: { readonly env?: NodeJS.ProcessEnv; readonly signal?: AbortSignal } = {},
): Promise<number> {
	const { ffprobe } = ffmpegBinaries(options.env);
	const { stdout } = await runBinaryCapture(
		ffprobe,
		["-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", sourcePath],
		{ signal: options.signal, timeoutMs: 30_000 },
	);
	const parsed = Number.parseFloat(stdout.toString("utf8").trim());
	if (!Number.isFinite(parsed) || parsed < 0) {
		throw new Error(`Could not determine audio duration for ${sourcePath}`);
	}
	return parsed;
}

export async function detectSpeechSegmentsWithFfmpeg(
	sourcePath: string,
	totalDurationSec: number,
	options: {
		readonly vad?: AudioVadOptions;
		readonly env?: NodeJS.ProcessEnv;
		readonly signal?: AbortSignal;
	} = {},
): Promise<SpeechSegment[]> {
	const vad = options.vad ?? {};
	const maxChunkSec = Math.max(5, vad.maxChunkSec ?? DEFAULT_AUDIO_VAD_OPTIONS.maxChunkSec);
	if (vad.enabled === false) {
		return chunkSegment({ startSec: 0, endSec: roundSec(totalDurationSec) }, maxChunkSec);
	}
	const noiseDb = vad.noiseDb ?? DEFAULT_AUDIO_VAD_OPTIONS.noiseDb;
	const minSilenceSec = vad.minSilenceSec ?? DEFAULT_AUDIO_VAD_OPTIONS.minSilenceSec;
	const { ffmpeg } = ffmpegBinaries(options.env);
	const filter = `highpass=f=200,lowpass=f=3400,silencedetect=noise=${noiseDb}dB:d=${minSilenceSec}`;
	const { stderr } = await runBinaryCapture(
		ffmpeg,
		["-hide_banner", "-nostats", "-vn", "-i", sourcePath, "-af", filter, "-f", "null", "-"],
		{ signal: options.signal, timeoutMs: 300_000 },
	);
	return parseSilenceDetectStderr(stderr, totalDurationSec, vad);
}

export async function extractAudioSegmentWav(
	sourcePath: string,
	startSec: number,
	endSec: number,
	options: { readonly env?: NodeJS.ProcessEnv; readonly signal?: AbortSignal } = {},
): Promise<Uint8Array> {
	const duration = Math.max(0.05, endSec - startSec);
	const { ffmpeg } = ffmpegBinaries(options.env);
	const { stdout } = await runBinaryCapture(
		ffmpeg,
		[
			"-hide_banner",
			"-loglevel",
			"error",
			"-vn",
			"-ss",
			String(startSec),
			"-t",
			String(duration),
			"-i",
			sourcePath,
			"-ar",
			"16000",
			"-ac",
			"1",
			"-c:a",
			"pcm_s16le",
			"-f",
			"wav",
			"pipe:1",
		],
		{ signal: options.signal, timeoutMs: 120_000 },
	);
	return new Uint8Array(stdout.buffer, stdout.byteOffset, stdout.byteLength);
}

export interface HttpAudioTranscriberOptions {
	readonly baseUrl: string;
	readonly apiKey?: string;
	readonly model?: string;
	readonly sendZdr?: boolean;
	readonly timeoutMs?: number;
	readonly fetchImpl?: typeof fetch;
}

export function createHttpAudioTranscriber(options: HttpAudioTranscriberOptions): AudioTranscriber {
	const baseUrl = normalizeBaseUrl(options.baseUrl);
	const model = options.model ?? DEFAULT_AUDIO_TRANSCRIPTION_MODEL;
	const timeoutMs = options.timeoutMs ?? DEFAULT_AUDIO_HTTP_TIMEOUT_MS;
	const doFetch = options.fetchImpl ?? fetch;

	return async (input: AudioTranscriberInput): Promise<AudioTranscriberOutput> => {
		const form = new FormData();
		const bytes = new Uint8Array(input.audio.byteLength);
		bytes.set(input.audio);
		form.append("file", new Blob([bytes], { type: input.mimeType }), input.fileName);
		form.append("model", model);
		if (options.sendZdr === true) {
			form.append("provider", JSON.stringify({ zdr: true }));
		}
		if (input.language !== undefined && input.language.trim() !== "") {
			form.append("language", input.language.trim());
		}

		const timeoutSignal = AbortSignal.timeout(timeoutMs);
		const signal = input.signal ? AbortSignal.any([input.signal, timeoutSignal]) : timeoutSignal;
		const headers: Record<string, string> = {};
		if (options.apiKey !== undefined && options.apiKey.trim() !== "") {
			headers.Authorization = `Bearer ${options.apiKey}`;
		}
		const response = await doFetch(`${baseUrl}/audio/transcriptions`, {
			method: "POST",
			headers,
			body: form,
			signal,
		});
		if (!response.ok) {
			const detail = await response.text().catch(() => "");
			throw new Error(`Audio transcription failed (HTTP ${response.status}): ${detail.slice(0, 300)}`);
		}
		const payload = (await response.json()) as {
			readonly text?: unknown;
			readonly duration?: unknown;
			readonly usage?: { readonly seconds?: unknown };
		};
		const text = typeof payload.text === "string" ? payload.text.trim() : "";
		const durationSec =
			typeof payload.duration === "number"
				? payload.duration
				: typeof payload.usage?.seconds === "number"
					? payload.usage.seconds
					: undefined;
		return { text, ...(durationSec !== undefined ? { durationSec } : {}) };
	};
}

export interface ChatAudioTranscriberOptions {
	readonly baseUrl: string;
	readonly apiKey?: string;
	readonly model?: string;
	readonly timeoutMs?: number;
	readonly fetchImpl?: typeof fetch;
}

export function createChatAudioTranscriber(options: ChatAudioTranscriberOptions): AudioTranscriber {
	const baseUrl = normalizeBaseUrl(options.baseUrl);
	const model = options.model ?? DEFAULT_ALIBABA_AUDIO_TRANSCRIPTION_MODEL;
	const timeoutMs = options.timeoutMs ?? DEFAULT_AUDIO_HTTP_TIMEOUT_MS;
	const doFetch = options.fetchImpl ?? fetch;

	return async (input: AudioTranscriberInput): Promise<AudioTranscriberOutput> => {
		const base64 = Buffer.from(input.audio).toString("base64");
		const language = input.language?.trim();
		const instruction =
			language !== undefined && language !== ""
				? `Transcribe the audio verbatim in ${language}. Output only the transcribed text, without explanations, labels, or timestamps.`
				: "Transcribe the audio verbatim. Output only the transcribed text, without explanations, labels, or timestamps.";
		const body = {
			model,
			enable_thinking: false,
			messages: [
				{
					role: "user",
					content: [
						{
							type: "input_audio",
							input_audio: { data: `data:${input.mimeType};base64,${base64}`, format: "wav" },
						},
						{ type: "text", text: instruction },
					],
				},
			],
		};

		const timeoutSignal = AbortSignal.timeout(timeoutMs);
		const signal = input.signal ? AbortSignal.any([input.signal, timeoutSignal]) : timeoutSignal;
		const headers: Record<string, string> = { "Content-Type": "application/json" };
		if (options.apiKey !== undefined && options.apiKey.trim() !== "") {
			headers.Authorization = `Bearer ${options.apiKey}`;
		}
		const response = await doFetch(`${baseUrl}/chat/completions`, {
			method: "POST",
			headers,
			body: JSON.stringify(body),
			signal,
		});
		if (!response.ok) {
			const detail = await response.text().catch(() => "");
			throw new Error(`Audio transcription failed (HTTP ${response.status}): ${detail.slice(0, 300)}`);
		}
		const payload = (await response.json()) as {
			readonly choices?: readonly { readonly message?: { readonly content?: unknown } }[];
		};
		const content = payload.choices?.[0]?.message?.content;
		if (typeof content !== "string") {
			throw new Error(
				"Audio transcription failed: malformed transcription response (expected choices[0].message.content to be a string).",
			);
		}
		return { text: content.trim() };
	};
}

export interface LocalInlAudioTranscriberOptions {
	readonly model?: string;
	readonly device?: string;
	readonly dtype?: string;
	readonly env?: NodeJS.ProcessEnv;
	readonly home?: string;
	readonly idleTimeoutSeconds?: number;
	readonly readyTimeoutMs?: number;
	readonly timeoutMs?: number;
	readonly fetchImpl?: typeof fetch;
	readonly ensureDaemon?: (options: EnsureDaemonOptions) => Promise<InlDaemon>;
}

export function createLocalInlAudioTranscriber(options: LocalInlAudioTranscriberOptions = {}): AudioTranscriber {
	const model = options.model ?? DEFAULT_LOCAL_AUDIO_TRANSCRIPTION_MODEL;
	const ensure = options.ensureDaemon ?? ensureInlDaemon;
	let daemonPromise: Promise<InlDaemon> | undefined;

	const getDaemon = (): Promise<InlDaemon> => {
		if (daemonPromise === undefined) {
			daemonPromise = ensure({
				kind: "transcribe",
				model,
				...(options.device !== undefined ? { device: options.device } : {}),
				...(options.dtype !== undefined ? { dtype: options.dtype } : {}),
				...(options.env !== undefined ? { env: options.env } : {}),
				...(options.home !== undefined ? { home: options.home } : {}),
				idleTimeoutSeconds: options.idleTimeoutSeconds ?? DEFAULT_LOCAL_AUDIO_IDLE_TIMEOUT_SEC,
				...(options.readyTimeoutMs !== undefined ? { readyTimeoutMs: options.readyTimeoutMs } : {}),
				...(options.fetchImpl !== undefined ? { fetchImpl: options.fetchImpl } : {}),
			}).catch((error) => {
				daemonPromise = undefined;
				throw error;
			});
		}
		return daemonPromise;
	};

	return async (input: AudioTranscriberInput): Promise<AudioTranscriberOutput> => {
		const daemon = await getDaemon();
		const http = createHttpAudioTranscriber({
			baseUrl: `${normalizeBaseUrl(daemon.baseUrl)}/v1`,
			model,
			...(options.timeoutMs !== undefined ? { timeoutMs: options.timeoutMs } : {}),
			...(options.fetchImpl !== undefined ? { fetchImpl: options.fetchImpl } : {}),
		});
		return http(input);
	};
}

export async function transcribeMediaFile(
	sourcePath: string,
	options: AudioTranscriptionParserOptions & { readonly virtualPath?: string; readonly signal?: AbortSignal },
): Promise<AudioTranscriptionResult> {
	const modelId = options.model ?? DEFAULT_AUDIO_TRANSCRIPTION_MODEL;
	const fileName = basename(options.virtualPath ?? sourcePath);
	const mediaKind = mediaKindOfPath(options.virtualPath ?? sourcePath) ?? "audio";
	const maxDurationSec = options.maxDurationSec ?? DEFAULT_AUDIO_MAX_DURATION_SEC;

	const durationSec = await probeAudioDurationSec(sourcePath, { env: options.env, signal: options.signal });
	if (durationSec > maxDurationSec) {
		throw new Error(`Media duration ${Math.round(durationSec)}s exceeds maxDurationSec (${maxDurationSec}s)`);
	}
	const speechSegments = await detectSpeechSegmentsWithFfmpeg(sourcePath, durationSec, {
		vad: options.vad,
		env: options.env,
		signal: options.signal,
	});
	if (speechSegments.length === 0) {
		return {
			markdown: formatAudioTranscriptMarkdown({
				fileName,
				mediaKind,
				durationSec,
				modelId,
				segments: [],
				skippedNoSpeech: true,
			}),
			durationSec,
			speechSegments: [],
			segments: [],
			skippedNoSpeech: true,
		};
	}

	const concurrency = Math.max(1, Math.floor(options.concurrency ?? DEFAULT_AUDIO_SEGMENT_CONCURRENCY));
	const results = new Array<AudioTranscriptionSegment | undefined>(speechSegments.length);
	let nextIndex = 0;

	const worker = async (): Promise<void> => {
		while (true) {
			const idx = nextIndex;
			nextIndex += 1;
			if (idx >= speechSegments.length) return;
			const seg = speechSegments[idx]!;
			const wav = await extractAudioSegmentWav(sourcePath, seg.startSec, seg.endSec, {
				env: options.env,
				signal: options.signal,
			});
			const out = await options.transcriber({
				audio: wav,
				fileName: `segment-${idx}.wav`,
				mimeType: "audio/wav",
				language: options.language,
				signal: options.signal,
			});
			const trimmed = out.text.trim();
			if (trimmed.length > 0) {
				results[idx] = { startSec: seg.startSec, endSec: seg.endSec, text: trimmed };
			}
		}
	};

	await Promise.all(Array.from({ length: Math.min(concurrency, speechSegments.length) }, () => worker()));
	const segments = results.filter((item): item is AudioTranscriptionSegment => item !== undefined);

	return {
		markdown: formatAudioTranscriptMarkdown({
			fileName,
			mediaKind,
			durationSec,
			modelId,
			segments,
			skippedNoSpeech: false,
		}),
		durationSec,
		speechSegments,
		segments,
		skippedNoSpeech: false,
	};
}

export class AudioTranscriptionParser extends Parser {
	readonly name = "audio-transcription";
	override readonly version: string;
	readonly extensions: readonly string[];
	override readonly readsBytes = false;
	private readonly options: AudioTranscriptionParserOptions;

	constructor(options: AudioTranscriptionParserOptions) {
		super();
		this.options = options;
		const modelId = options.model ?? DEFAULT_AUDIO_TRANSCRIPTION_MODEL;
		const vadFlag = options.vad?.enabled === false ? "novad" : "vad";
		this.version = `1:${modelId}:${vadFlag}`;
		this.extensions =
			options.includeVideo === false
				? [...STANDALONE_AUDIO_EXTENSIONS]
				: [...STANDALONE_AUDIO_EXTENSIONS, ...STANDALONE_VIDEO_EXTENSIONS];
	}

	async parse(input: ParseInput): Promise<ParseOutput> {
		if (!input.sourcePath) {
			throw new ParseError(this.name, input.virtualPath, "AudioTranscriptionParser requires sourcePath");
		}
		const ext = extname(input.virtualPath).toLowerCase().replace(/^\./u, "");
		const mediaKind = mediaKindOfPath(input.virtualPath) ?? "audio";
		const modelId = this.options.model ?? DEFAULT_AUDIO_TRANSCRIPTION_MODEL;
		try {
			const result = await transcribeMediaFile(input.sourcePath, {
				...this.options,
				virtualPath: input.virtualPath,
			});
			return {
				markdown: result.markdown,
				metadata: {
					parser: this.name,
					format: ext,
					mediaKind,
					model: modelId,
					durationSec: result.durationSec,
					speechSegmentCount: result.speechSegments.length,
					skippedNoSpeech: result.skippedNoSpeech,
				},
			};
		} catch (error) {
			throw new ParseError(this.name, input.virtualPath, error);
		}
	}
}
