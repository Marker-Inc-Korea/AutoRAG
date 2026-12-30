import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { resolveAudioParserOptions } from "../../src/agent/audio-parse-runtime.ts";
import { parseMethodFlag } from "../../src/cli/commands/refresh.ts";
import { normalizeAudioParseConfig } from "../../src/cli/config.ts";
import { ffmpegAvailable, ffmpegBinaries } from "../../src/minsync/media-support.ts";
import { syncMinSyncWorkspace } from "../../src/minsync/workspace.ts";
import { syncParsedMirrors } from "../../src/mirror/sync.ts";
import {
	AudioTranscriptionParser,
	audioTranscriptionModelsFor,
	createHttpAudioTranscriber,
	createLocalInlAudioTranscriber,
	DEFAULT_AUDIO_TRANSCRIPTION_MODEL,
	DEFAULT_GOOGLE_STT_MAX_CHUNK_SEC,
	DEFAULT_LOCAL_AUDIO_CONCURRENCY,
	DEFAULT_LOCAL_AUDIO_MAX_CHUNK_SEC,
	DEFAULT_LOCAL_AUDIO_TRANSCRIPTION_MODEL,
	formatAudioTimestamp,
	isAudioTranscriptionModelId,
	LOCAL_AUDIO_TRANSCRIPTION_PROVIDER,
	parseSilenceDetectStderr,
} from "../../src/parser/audio-transcribe.ts";
import { createDefaultParserRegistry } from "../../src/parser/defaults.ts";

const tempDirs: string[] = [];
function makeTempDir(prefix: string): string {
	const dir = mkdtempSync(join(tmpdir(), prefix));
	tempDirs.push(dir);
	return dir;
}

afterEach(() => {
	while (tempDirs.length > 0) {
		rmSync(tempDirs.pop()!, { recursive: true, force: true });
	}
});

describe("audio VAD silence parsing", () => {
	it("returns no speech segments when the entire clip is silent", () => {
		const stderr = [
			"[silencedetect @ 0x1] silence_start: 0",
			"[silencedetect @ 0x1] silence_end: 12.0 | silence_duration: 12.0",
		].join("\n");
		expect(parseSilenceDetectStderr(stderr, 12)).toEqual([]);
	});

	it("extracts padded speech intervals, merges close ones, and drops tiny noise blips", () => {
		const stderr = [
			"[silencedetect @ 0x1] silence_start: 0",
			"[silencedetect @ 0x1] silence_end: 2.0 | silence_duration: 2.0",
			"[silencedetect @ 0x1] silence_start: 5.0",
			"[silencedetect @ 0x1] silence_end: 8.0 | silence_duration: 3.0",
			"[silencedetect @ 0x1] silence_start: 8.1",
			"[silencedetect @ 0x1] silence_end: 10.0 | silence_duration: 1.9",
			"[silencedetect @ 0x1] silence_start: 14.0",
		].join("\n");
		const segments = parseSilenceDetectStderr(stderr, 16, {
			minSpeechSec: 0.25,
			padSec: 0.15,
			maxChunkSec: 180,
		});
		expect(segments).toEqual([
			{ startSec: 1.85, endSec: 5.15 },
			{ startSec: 9.85, endSec: 14.15 },
		]);
	});

	it("splits long continuous speech into chunks bounded by maxChunkSec", () => {
		const segments = parseSilenceDetectStderr("", 400, { maxChunkSec: 180 });
		expect(segments).toEqual([
			{ startSec: 0, endSec: 180 },
			{ startSec: 180, endSec: 360 },
			{ startSec: 360, endSec: 400 },
		]);
	});

	it("formats timestamps as MM:SS and HH:MM:SS", () => {
		expect(formatAudioTimestamp(0)).toBe("00:00");
		expect(formatAudioTimestamp(65.4)).toBe("01:05");
		expect(formatAudioTimestamp(3661)).toBe("01:01:01");
	});
});

describe("HTTP audio transcriber", () => {
	it("posts multipart FormData with google/stt-v2-standard default and ZDR when requested", async () => {
		const fetchMock = vi.fn(
			async () =>
				new Response(JSON.stringify({ text: "hello from qwen", usage: { seconds: 2.5 } }), { status: 200 }),
		);
		const transcriber = createHttpAudioTranscriber({
			baseUrl: "https://openrouter.ai/api/v1",
			apiKey: "or_key",
			sendZdr: true,
			fetchImpl: fetchMock as unknown as typeof fetch,
		});
		const out = await transcriber({
			audio: new Uint8Array([82, 73, 70, 70]),
			fileName: "clip.wav",
			mimeType: "audio/wav",
		});
		expect(out).toEqual({ text: "hello from qwen", durationSec: 2.5 });
		expect(fetchMock).toHaveBeenCalledTimes(1);
		const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
		expect(url).toBe("https://openrouter.ai/api/v1/audio/transcriptions");
		const form = init.body as FormData;
		expect(form.get("model")).toBe(DEFAULT_AUDIO_TRANSCRIPTION_MODEL);
		expect(JSON.parse(String(form.get("provider")))).toEqual({ zdr: true });
		expect(form.get("language")).toBeNull();
	});

	it("throws when the upstream returns a non-2xx response", async () => {
		const fetchMock = vi.fn(async () => new Response("bad audio", { status: 400 }));
		const transcriber = createHttpAudioTranscriber({
			baseUrl: "https://api.dazziapp.com/v1",
			apiKey: "dz_key",
			fetchImpl: fetchMock as unknown as typeof fetch,
		});
		await expect(
			transcriber({ audio: new Uint8Array([1, 2]), fileName: "clip.wav", mimeType: "audio/wav" }),
		).rejects.toThrow(/400/);
	});
});

describe("audioParse config normalization", () => {
	it("defaults model to default, VAD on, and includeVideo on", () => {
		expect(normalizeAudioParseConfig(false)).toBe(false);
		expect(normalizeAudioParseConfig({})).toEqual({
			enabled: true,
			model: "default",
			includeVideo: true,
			vad: { enabled: true },
		});
		expect(normalizeAudioParseConfig({ provider: "groq", model: "whisper-large-v3-turbo" })).toMatchObject({
			provider: "groq",
			model: "whisper-large-v3-turbo",
		});
		expect(() => normalizeAudioParseConfig("yes")).toThrow(/audioParse/);
	});

	it("caps VAD maxChunkSec to 55s for dazzi default and google/stt-v2-standard to stay under Google's 60s synchronous limit", () => {
		const defaultDazzi = resolveAudioParserOptions({
			audioParse: { provider: "dazzi", apiKeyEnv: "DAZZI_KEY" },
			env: { DAZZI_KEY: "dz_test" },
		});
		expect(defaultDazzi?.model).toBe("default");
		expect(defaultDazzi?.vad?.maxChunkSec).toBe(DEFAULT_GOOGLE_STT_MAX_CHUNK_SEC);

		const explicitGoogle = resolveAudioParserOptions({
			audioParse: { provider: "dazzi", model: "google/stt-v2-standard", apiKeyEnv: "DAZZI_KEY" },
			env: { DAZZI_KEY: "dz_test" },
		});
		expect(explicitGoogle?.model).toBe("google/stt-v2-standard");
		expect(explicitGoogle?.vad?.maxChunkSec).toBe(DEFAULT_GOOGLE_STT_MAX_CHUNK_SEC);

		const oversizedGoogle = resolveAudioParserOptions({
			audioParse: { provider: "dazzi", apiKeyEnv: "DAZZI_KEY", vad: { maxChunkSec: 180 } },
			env: { DAZZI_KEY: "dz_test" },
		});
		expect(oversizedGoogle?.vad?.maxChunkSec).toBe(DEFAULT_GOOGLE_STT_MAX_CHUNK_SEC);

		const shortGoogle = resolveAudioParserOptions({
			audioParse: { provider: "dazzi", apiKeyEnv: "DAZZI_KEY", vad: { maxChunkSec: 30 } },
			env: { DAZZI_KEY: "dz_test" },
		});
		expect(shortGoogle?.vad?.maxChunkSec).toBe(30);
	});

	it("recognizes multi-provider audio models via curated specs and shared discovery rules", () => {
		expect(audioTranscriptionModelsFor("dazzi").map((m) => m.id)).toEqual([
			"default",
			"google/stt-v2-standard",
			"qwen/qwen3-asr-1.7b",
		]);
		expect(audioTranscriptionModelsFor("openrouter").map((m) => m.id)).toContain("nvidia/nemotron-3.5-transcribe");
		expect(audioTranscriptionModelsFor("openai").map((m) => m.id)).toContain("gpt-4o-mini-transcribe");
		expect(audioTranscriptionModelsFor("groq").map((m) => m.id)).toContain("whisper-large-v3-turbo");
		expect(audioTranscriptionModelsFor("mistral").map((m) => m.id)).toContain("voxtral-mini-latest");

		const discovered = audioTranscriptionModelsFor("openrouter", [
			{ id: "qwen/qwen3-asr-1.7b", name: "Duplicate" },
			{ id: "vendor/custom-speech-1", name: "Custom Speech", outputModalities: ["transcription"] },
			{ id: "vendor/new-asr-2b", name: "New ASR 2B" },
			{ id: "anthropic/claude-sonnet-5.5", name: "Claude Sonnet" },
		]);
		expect(discovered.map((m) => m.id)).toContain("vendor/custom-speech-1");
		expect(discovered.map((m) => m.id)).toContain("vendor/new-asr-2b");
		expect(discovered.map((m) => m.id)).not.toContain("anthropic/claude-sonnet-5.5");
		expect(isAudioTranscriptionModelId("openai/whisper-large-v3-turbo")).toBe(true);
		expect(isAudioTranscriptionModelId("qwen/qwen4-35b-a3b")).toBe(false);
	});

	it("resolves OpenAI, Groq, Mistral, OpenRouter, and custom providers with model-versioned parser revision", () => {
		const groq = resolveAudioParserOptions({
			audioParse: { provider: "groq" },
			env: { GROQ_API_KEY: "gsk_test" },
		});
		expect(groq?.model).toBe("whisper-large-v3-turbo");

		const custom = resolveAudioParserOptions({
			audioParse: {
				provider: "my-stt",
				model: "my-asr-v1",
				baseUrl: "https://stt.example.com/v1",
				apiKeyEnv: "MY_STT_KEY",
			},
			env: { MY_STT_KEY: "secret" },
		});
		expect(custom?.model).toBe("my-asr-v1");

		const p1 = new AudioTranscriptionParser({ transcriber: vi.fn(), model: "qwen/qwen3-asr-1.7b" });
		const p2 = new AudioTranscriptionParser({ transcriber: vi.fn(), model: "nvidia/nemotron-3.5-transcribe" });
		expect(p1.version).not.toBe(p2.version);
	});

	it("keeps audio transcription in Stage 2 (excluded from 'all', accepted by '--method audio')", () => {
		expect(parseMethodFlag("all")).not.toContain("audio");
		expect(parseMethodFlag("audio")).toEqual(["audio"]);
		expect(parseMethodFlag("audio,minsync")).toEqual(["audio", "minsync"]);
	});

	it("normalizes and resolves local inl STT without requiring any API key", async () => {
		expect(normalizeAudioParseConfig({ provider: "local" })).toEqual({
			enabled: true,
			provider: LOCAL_AUDIO_TRANSCRIPTION_PROVIDER,
			model: DEFAULT_LOCAL_AUDIO_TRANSCRIPTION_MODEL,
			includeVideo: true,
			vad: { enabled: true },
		});
		expect(normalizeAudioParseConfig({ provider: "inl", device: "ort", dtype: "int8" })).toEqual({
			enabled: true,
			provider: LOCAL_AUDIO_TRANSCRIPTION_PROVIDER,
			model: DEFAULT_LOCAL_AUDIO_TRANSCRIPTION_MODEL,
			device: "ort",
			dtype: "int8",
			includeVideo: true,
			vad: { enabled: true },
		});
		expect(audioTranscriptionModelsFor("local").map((m) => m.id)).toEqual([
			"openai/whisper-small",
			"openai/whisper-base",
			"openai/whisper-tiny",
		]);
		expect(normalizeAudioParseConfig({ provider: "local", model: "openai/whisper-base" })).toEqual({
			enabled: true,
			provider: LOCAL_AUDIO_TRANSCRIPTION_PROVIDER,
			model: "openai/whisper-base",
			includeVideo: true,
			vad: { enabled: true },
		});

		const resolved = resolveAudioParserOptions({
			audioParse: { provider: "local", device: "metal" },
			env: {},
		});
		expect(resolved?.model).toBe(DEFAULT_LOCAL_AUDIO_TRANSCRIPTION_MODEL);
		expect(resolved?.concurrency).toBe(DEFAULT_LOCAL_AUDIO_CONCURRENCY);
		expect(resolved?.vad?.maxChunkSec).toBe(DEFAULT_LOCAL_AUDIO_MAX_CHUNK_SEC);

		const ensureDaemon = vi.fn(async () => ({
			baseUrl: "http://127.0.0.1:41234",
			kind: "transcribe" as const,
			model: DEFAULT_LOCAL_AUDIO_TRANSCRIPTION_MODEL,
			dimension: 0,
			instance: "openai-whisper-small-transcribe-abc",
			started: true,
		}));
		const fetchMock = vi.fn(
			async () => new Response(JSON.stringify({ text: "로컬 전사 성공", duration: 1.8 }), { status: 200 }),
		);
		const localTranscriber = createLocalInlAudioTranscriber({
			model: DEFAULT_LOCAL_AUDIO_TRANSCRIPTION_MODEL,
			device: "metal",
			ensureDaemon,
			fetchImpl: fetchMock as unknown as typeof fetch,
		});
		const out1 = await localTranscriber({
			audio: new Uint8Array([82, 73, 70, 70]),
			fileName: "seg-0.wav",
			mimeType: "audio/wav",
			language: "ko",
		});
		const out2 = await localTranscriber({
			audio: new Uint8Array([82, 73, 70, 70]),
			fileName: "seg-1.wav",
			mimeType: "audio/wav",
		});
		expect(out1).toEqual({ text: "로컬 전사 성공", durationSec: 1.8 });
		expect(out2).toEqual({ text: "로컬 전사 성공", durationSec: 1.8 });
		expect(ensureDaemon).toHaveBeenCalledTimes(1);
		expect(ensureDaemon).toHaveBeenCalledWith(
			expect.objectContaining({
				kind: "transcribe",
				model: DEFAULT_LOCAL_AUDIO_TRANSCRIPTION_MODEL,
				device: "metal",
			}),
		);
		const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
		expect(url).toBe("http://127.0.0.1:41234/v1/audio/transcriptions");
		expect(init.headers).toEqual({});
	});
});

describe.skipIf(!ffmpegAvailable())("AudioTranscriptionParser + mirror + MinSync integration (real ffmpeg)", () => {
	it("skips pure-silence audio with 0 STT calls and transcribes speech-band segments into MinSync", async () => {
		const root = makeTempDir("autorag-audio-idx-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const { ffmpeg } = ffmpegBinaries();

		const silentPath = join(docs, "silent.wav");
		execFileSync(ffmpeg, ["-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "2", silentPath], {
			stdio: "ignore",
		});

		const speechPath = join(docs, "talk.wav");
		execFileSync(
			ffmpeg,
			[
				"-y",
				"-f",
				"lavfi",
				"-i",
				"anullsrc=r=16000:cl=mono:d=1.2",
				"-f",
				"lavfi",
				"-i",
				"sine=frequency=500:sample_rate=16000:duration=1.5",
				"-f",
				"lavfi",
				"-i",
				"anullsrc=r=16000:cl=mono:d=1.2",
				"-filter_complex",
				"[0:a][1:a][2:a]concat=n=3:v=0:a=1",
				speechPath,
			],
			{ stdio: "ignore" },
		);

		const calls: Array<{ fileName: string; wavMagic: string }> = [];
		const transcriber = vi.fn(async ({ audio, fileName }) => {
			calls.push({ fileName, wavMagic: Buffer.from(audio.subarray(0, 4)).toString("ascii") });
			return { text: "Quarterly revenue grew twenty percent.", durationSec: 1.5 };
		});

		const registry = createDefaultParserRegistry({
			media: true,
			audio: { transcriber, model: DEFAULT_AUDIO_TRANSCRIPTION_MODEL },
		});
		expect(registry.getForVirtualPath("/docs/talk.wav")).toBeInstanceOf(AudioTranscriptionParser);

		const sync1 = await syncParsedMirrors({ root, searchPaths: [docs], registry });
		expect(sync1.written).toBe(2);
		expect(transcriber).toHaveBeenCalledTimes(1);
		expect(calls[0]?.wavMagic).toBe("RIFF");

		const staged = syncMinSyncWorkspace(root);
		const talkEntry = staged.entries.find((e) => e.virtualPath === "/docs/talk.wav");
		expect(talkEntry).toBeDefined();
		const talkMd = readFileSync(talkEntry!.minSyncPath, "utf8");
		expect(talkMd).toContain("Quarterly revenue grew twenty percent.");
		expect(talkMd).toMatch(/\[\d{2}:\d{2}\s*-\s*\d{2}:\d{2}\]/);

		const sync2 = await syncParsedMirrors({ root, searchPaths: [docs], registry });
		expect(sync2.written).toBe(0);
		expect(transcriber).toHaveBeenCalledTimes(1);
	});
});
