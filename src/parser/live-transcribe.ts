import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { type AudioTranscriber, type AudioTranscriberOutput, formatAudioTimestamp } from "./audio-transcribe.ts";

function segmentOutputArgs(opts: { readonly segmentSec: number; readonly outDir: string }): string[] {
	return [
		"-ar",
		"16000",
		"-ac",
		"1",
		"-c:a",
		"pcm_s16le",
		"-f",
		"segment",
		"-segment_time",
		String(opts.segmentSec),
		"-reset_timestamps",
		"1",
		join(opts.outDir, "seg-%05d.wav"),
	];
}

export function buildFileSegmenterArgs(
	input: { readonly path: string },
	opts: { readonly segmentSec: number; readonly outDir: string },
): string[] {
	return ["-hide_banner", "-loglevel", "error", "-vn", "-i", input.path, ...segmentOutputArgs(opts)];
}

export interface MicInput {
	readonly platform: NodeJS.Platform;
	readonly device?: string;
}

export function micInputArgs(input: MicInput): string[] {
	const device = input.device?.trim();
	const hasDevice = device !== undefined && device.length > 0;
	if (input.platform === "darwin") {
		return ["-f", "avfoundation", "-i", `:${hasDevice ? device : "default"}`];
	}
	if (input.platform === "linux") {
		return ["-f", "pulse", "-i", hasDevice ? device : "default"];
	}
	if (input.platform === "win32") {
		if (!hasDevice) {
			throw new Error("Microphone capture on Windows requires --mic-device <name>.");
		}
		return ["-f", "dshow", "-i", `audio=${device}`];
	}
	throw new Error(`Microphone capture is not supported on platform ${input.platform}.`);
}

export function buildMicSegmenterArgs(
	input: MicInput,
	opts: { readonly segmentSec: number; readonly outDir: string },
): string[] {
	return ["-hide_banner", "-loglevel", "error", ...micInputArgs(input), ...segmentOutputArgs(opts)];
}

export function buildMicPcmStreamArgs(input: MicInput): string[] {
	return [
		"-hide_banner",
		"-loglevel",
		"error",
		...micInputArgs(input),
		"-ar",
		"16000",
		"-ac",
		"1",
		"-c:a",
		"pcm_s16le",
		"-f",
		"s16le",
		"pipe:1",
	];
}

export function liveSegmentFileName(index: number): string {
	return `seg-${String(index).padStart(5, "0")}.wav`;
}

export interface LiveTranscribeOptions {
	readonly dir: string;
	readonly segmentSec: number;
	readonly transcriber: AudioTranscriber;
	readonly language?: string;
	readonly onLine: (line: string) => void | Promise<void>;
	readonly onError?: (error: unknown, index: number) => void;
	readonly producerDone: () => boolean;
	readonly signal?: AbortSignal;
	readonly pollMs?: number;
}

export interface LiveTranscribeSummary {
	readonly transcribed: number;
	readonly skipped: number;
	readonly failed: number;
}

function pollDelay(ms: number, signal?: AbortSignal): Promise<void> {
	return new Promise((resolvePromise) => {
		const finish = (): void => {
			clearTimeout(timer);
			signal?.removeEventListener("abort", finish);
			resolvePromise();
		};
		const timer = setTimeout(finish, ms);
		signal?.addEventListener("abort", finish, { once: true });
	});
}

export async function transcribeLiveSegments(opts: LiveTranscribeOptions): Promise<LiveTranscribeSummary> {
	const pollMs = opts.pollMs ?? 500;
	const aborted = (): boolean => opts.signal?.aborted === true;
	let index = 0;
	let transcribed = 0;
	let skipped = 0;
	let failed = 0;

	while (!aborted()) {
		const segmentPath = join(opts.dir, liveSegmentFileName(index));
		const nextSegmentPath = join(opts.dir, liveSegmentFileName(index + 1));
		const segmentExists = existsSync(segmentPath);
		const producerDone = opts.producerDone();
		if (!segmentExists && producerDone) break;
		const complete = segmentExists && (existsSync(nextSegmentPath) || producerDone);
		if (!complete) {
			await pollDelay(pollMs, opts.signal);
			continue;
		}

		const bytes = await readFile(segmentPath);
		let output: AudioTranscriberOutput | undefined;
		try {
			output = await opts.transcriber({
				audio: new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength),
				fileName: liveSegmentFileName(index),
				mimeType: "audio/wav",
				...(opts.language !== undefined ? { language: opts.language } : {}),
				...(opts.signal !== undefined ? { signal: opts.signal } : {}),
			});
		} catch (error) {
			if (aborted()) break;
			failed += 1;
			opts.onError?.(error, index);
		}
		if (output !== undefined) {
			const text = output.text.trim();
			if (text.length === 0) {
				skipped += 1;
			} else {
				await opts.onLine(`[${formatAudioTimestamp(index * opts.segmentSec)}] ${text}`);
				transcribed += 1;
			}
		}
		index += 1;
	}

	return { transcribed, skipped, failed };
}
