import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import type { AudioTranscriber, AudioTranscriberInput } from "../../src/parser/audio-transcribe.ts";
import {
	buildFileSegmenterArgs,
	buildMicPcmStreamArgs,
	buildMicSegmenterArgs,
	liveSegmentFileName,
	transcribeLiveSegments,
} from "../../src/parser/live-transcribe.ts";

const tempDirs: string[] = [];
function makeTempDir(): string {
	const dir = mkdtempSync(join(tmpdir(), "live-transcribe-test-"));
	tempDirs.push(dir);
	return dir;
}

afterEach(() => {
	while (tempDirs.length > 0) {
		rmSync(tempDirs.pop()!, { recursive: true, force: true });
	}
});

function writeSegment(dir: string, index: number, content: string): void {
	writeFileSync(join(dir, liveSegmentFileName(index)), content);
}

async function waitFor(condition: () => boolean, timeoutMs = 3000): Promise<void> {
	const start = Date.now();
	while (!condition()) {
		if (Date.now() - start > timeoutMs) throw new Error("waitFor condition not met");
		await new Promise((resolvePromise) => setTimeout(resolvePromise, 5));
	}
}

describe("buildFileSegmenterArgs", () => {
	it("builds ffmpeg segment args for 16k mono pcm_s16le wav output", () => {
		const args = buildFileSegmenterArgs({ path: "/recordings/meeting.m4a" }, { segmentSec: 15, outDir: "/tmp/segs" });
		expect(args).toEqual([
			"-hide_banner",
			"-loglevel",
			"error",
			"-vn",
			"-i",
			"/recordings/meeting.m4a",
			"-ar",
			"16000",
			"-ac",
			"1",
			"-c:a",
			"pcm_s16le",
			"-f",
			"segment",
			"-segment_time",
			"15",
			"-reset_timestamps",
			"1",
			join("/tmp/segs", "seg-%05d.wav"),
		]);
	});
});

describe("buildMicSegmenterArgs", () => {
	const opts = { segmentSec: 15, outDir: "/tmp/segs" };
	const tail = [
		"-ar",
		"16000",
		"-ac",
		"1",
		"-c:a",
		"pcm_s16le",
		"-f",
		"segment",
		"-segment_time",
		"15",
		"-reset_timestamps",
		"1",
		join("/tmp/segs", "seg-%05d.wav"),
	];

	it("uses avfoundation default device on darwin", () => {
		expect(buildMicSegmenterArgs({ platform: "darwin" }, opts)).toEqual([
			"-hide_banner",
			"-loglevel",
			"error",
			"-f",
			"avfoundation",
			"-i",
			":default",
			...tail,
		]);
	});

	it("uses the named avfoundation device on darwin", () => {
		expect(buildMicSegmenterArgs({ platform: "darwin", device: "MacBook Air 마이크" }, opts)).toEqual([
			"-hide_banner",
			"-loglevel",
			"error",
			"-f",
			"avfoundation",
			"-i",
			":MacBook Air 마이크",
			...tail,
		]);
	});

	it("uses pulse default device on linux", () => {
		expect(buildMicSegmenterArgs({ platform: "linux" }, opts)).toEqual([
			"-hide_banner",
			"-loglevel",
			"error",
			"-f",
			"pulse",
			"-i",
			"default",
			...tail,
		]);
	});

	it("uses the named pulse device on linux", () => {
		expect(buildMicSegmenterArgs({ platform: "linux", device: "alsa_input.pci" }, opts)).toEqual([
			"-hide_banner",
			"-loglevel",
			"error",
			"-f",
			"pulse",
			"-i",
			"alsa_input.pci",
			...tail,
		]);
	});

	it("requires a device for dshow on win32", () => {
		expect(buildMicSegmenterArgs({ platform: "win32", device: "Microphone (Realtek)" }, opts)).toEqual([
			"-hide_banner",
			"-loglevel",
			"error",
			"-f",
			"dshow",
			"-i",
			"audio=Microphone (Realtek)",
			...tail,
		]);
		expect(() => buildMicSegmenterArgs({ platform: "win32" }, opts)).toThrow(/--mic-device/);
	});

	it("throws on an unsupported platform", () => {
		expect(() => buildMicSegmenterArgs({ platform: "freebsd" as NodeJS.Platform }, opts)).toThrow(/freebsd/);
	});

	it("shares the segment output tail with file mode", () => {
		const micArgs = buildMicSegmenterArgs({ platform: "darwin" }, opts);
		const fileArgs = buildFileSegmenterArgs({ path: "/recordings/meeting.m4a" }, opts);
		expect(micArgs.slice(-tail.length)).toEqual(fileArgs.slice(-tail.length));
	});
});

describe("buildMicPcmStreamArgs", () => {
	it("streams 16k mono s16le PCM to stdout without segmentation", () => {
		expect(buildMicPcmStreamArgs({ platform: "darwin" })).toEqual([
			"-hide_banner",
			"-loglevel",
			"error",
			"-f",
			"avfoundation",
			"-i",
			":default",
			"-ar",
			"16000",
			"-ac",
			"1",
			"-c:a",
			"pcm_s16le",
			"-f",
			"s16le",
			"pipe:1",
		]);
	});

	it("shares the microphone input args with the segmenter builder", () => {
		const input = { platform: "linux" as NodeJS.Platform, device: "alsa_input.pci" };
		const streamArgs = buildMicPcmStreamArgs(input);
		const segmentArgs = buildMicSegmenterArgs(input, { segmentSec: 15, outDir: "/tmp/segs" });
		expect(streamArgs.slice(3, 7)).toEqual(segmentArgs.slice(3, 7));
	});

	it("requires a device on win32 and rejects unsupported platforms", () => {
		expect(() => buildMicPcmStreamArgs({ platform: "win32" })).toThrow(/--mic-device/);
		expect(() => buildMicPcmStreamArgs({ platform: "freebsd" as NodeJS.Platform })).toThrow(/freebsd/);
	});
});

describe("transcribeLiveSegments", () => {
	it("processes segments in index order with segment-start timestamps and no repeats", async () => {
		const dir = makeTempDir();
		writeSegment(dir, 0, "zero");
		writeSegment(dir, 1, "one");
		writeSegment(dir, 2, "two");
		const calls: AudioTranscriberInput[] = [];
		const transcriber: AudioTranscriber = async (input) => {
			calls.push(input);
			return { text: `text-${calls.length - 1}` };
		};
		const lines: string[] = [];
		const summary = await transcribeLiveSegments({
			dir,
			segmentSec: 15,
			transcriber,
			onLine: (line) => {
				lines.push(line);
			},
			producerDone: () => true,
			pollMs: 10,
		});
		expect(summary).toEqual({ transcribed: 3, skipped: 0, failed: 0 });
		expect(lines).toEqual(["[00:00] text-0", "[00:15] text-1", "[00:30] text-2"]);
		expect(calls.map((call) => call.fileName)).toEqual(["seg-00000.wav", "seg-00001.wav", "seg-00002.wav"]);
		expect(calls.map((call) => new TextDecoder().decode(call.audio))).toEqual(["zero", "one", "two"]);
		expect(calls.map((call) => call.mimeType)).toEqual(["audio/wav", "audio/wav", "audio/wav"]);
	});

	it("waits for the next segment before consuming the current one, then drains after producerDone", async () => {
		const dir = makeTempDir();
		writeSegment(dir, 0, "a");
		let done = false;
		const seen: string[] = [];
		const lines: string[] = [];
		const transcriber: AudioTranscriber = async (input) => {
			seen.push(input.fileName);
			return { text: input.fileName };
		};
		const running = transcribeLiveSegments({
			dir,
			segmentSec: 15,
			transcriber,
			onLine: (line) => {
				lines.push(line);
			},
			producerDone: () => done,
			pollMs: 10,
		});
		await new Promise((resolvePromise) => setTimeout(resolvePromise, 40));
		expect(seen).toEqual([]);
		writeSegment(dir, 1, "b");
		await waitFor(() => seen.length === 1);
		expect(seen).toEqual(["seg-00000.wav"]);
		done = true;
		const summary = await running;
		expect(seen).toEqual(["seg-00000.wav", "seg-00001.wav"]);
		expect(lines).toEqual(["[00:00] seg-00000.wav", "[00:15] seg-00001.wav"]);
		expect(summary).toEqual({ transcribed: 2, skipped: 0, failed: 0 });
	});

	it("skips segments whose trimmed transcript is empty", async () => {
		const dir = makeTempDir();
		writeSegment(dir, 0, "a");
		writeSegment(dir, 1, "b");
		const transcriber: AudioTranscriber = async (input) => ({
			text: input.fileName === "seg-00000.wav" ? "   " : "hello",
		});
		const lines: string[] = [];
		const summary = await transcribeLiveSegments({
			dir,
			segmentSec: 15,
			transcriber,
			onLine: (line) => {
				lines.push(line);
			},
			producerDone: () => true,
			pollMs: 10,
		});
		expect(summary).toEqual({ transcribed: 1, skipped: 1, failed: 0 });
		expect(lines).toEqual(["[00:15] hello"]);
	});

	it("reports a failed segment via onError and keeps going without reprocessing it", async () => {
		const dir = makeTempDir();
		writeSegment(dir, 0, "a");
		writeSegment(dir, 1, "b");
		writeSegment(dir, 2, "c");
		const seen: string[] = [];
		const transcriber: AudioTranscriber = async (input) => {
			seen.push(input.fileName);
			if (input.fileName === "seg-00001.wav") throw new Error("boom");
			return { text: input.fileName };
		};
		const lines: string[] = [];
		const errors: Array<{ index: number; message: string }> = [];
		const summary = await transcribeLiveSegments({
			dir,
			segmentSec: 15,
			transcriber,
			onLine: (line) => {
				lines.push(line);
			},
			onError: (error, index) => {
				errors.push({ index, message: (error as Error).message });
			},
			producerDone: () => true,
			pollMs: 10,
		});
		expect(summary).toEqual({ transcribed: 2, skipped: 0, failed: 1 });
		expect(lines).toEqual(["[00:00] seg-00000.wav", "[00:30] seg-00002.wav"]);
		expect(errors).toEqual([{ index: 1, message: "boom" }]);
		expect(seen).toEqual(["seg-00000.wav", "seg-00001.wav", "seg-00002.wav"]);
	});

	it("stops on abort and passes the signal into the in-flight transcriber call", async () => {
		const dir = makeTempDir();
		writeSegment(dir, 0, "a");
		writeSegment(dir, 1, "b");
		const controller = new AbortController();
		const seen: string[] = [];
		const signals: Array<AbortSignal | undefined> = [];
		const transcriber: AudioTranscriber = async (input) => {
			seen.push(input.fileName);
			signals.push(input.signal);
			controller.abort();
			return { text: "first" };
		};
		const lines: string[] = [];
		const summary = await transcribeLiveSegments({
			dir,
			segmentSec: 15,
			transcriber,
			onLine: (line) => {
				lines.push(line);
			},
			producerDone: () => false,
			signal: controller.signal,
			pollMs: 10,
		});
		expect(seen).toEqual(["seg-00000.wav"]);
		expect(signals).toEqual([controller.signal]);
		expect(lines).toEqual(["[00:00] first"]);
		expect(summary).toEqual({ transcribed: 1, skipped: 0, failed: 0 });
	});

	it("stops polling on abort while waiting for the next segment", async () => {
		const dir = makeTempDir();
		writeSegment(dir, 0, "a");
		const controller = new AbortController();
		const seen: string[] = [];
		const transcriber: AudioTranscriber = async (input) => {
			seen.push(input.fileName);
			return { text: input.fileName };
		};
		const running = transcribeLiveSegments({
			dir,
			segmentSec: 15,
			transcriber,
			onLine: () => {},
			producerDone: () => false,
			signal: controller.signal,
			pollMs: 10,
		});
		setTimeout(() => controller.abort(), 20);
		const summary = await running;
		expect(summary).toEqual({ transcribed: 0, skipped: 0, failed: 0 });
		expect(seen).toEqual([]);
	});

	it("propagates onLine errors out of the loop instead of counting them as failed segments", async () => {
		const dir = makeTempDir();
		writeSegment(dir, 0, "a");
		writeSegment(dir, 1, "b");
		const seen: string[] = [];
		const transcriber: AudioTranscriber = async (input) => {
			seen.push(input.fileName);
			return { text: input.fileName };
		};
		await expect(
			transcribeLiveSegments({
				dir,
				segmentSec: 15,
				transcriber,
				onLine: () => {
					throw new Error("ENOSPC: no space left on device");
				},
				producerDone: () => true,
				pollMs: 10,
			}),
		).rejects.toThrow("ENOSPC");
		expect(seen).toEqual(["seg-00000.wav"]);
	});

	it("propagates segment read errors out of the loop", async () => {
		const dir = makeTempDir();
		mkdirSync(join(dir, liveSegmentFileName(0)));
		const seen: string[] = [];
		const transcriber: AudioTranscriber = async (input) => {
			seen.push(input.fileName);
			return { text: "unused" };
		};
		await expect(
			transcribeLiveSegments({
				dir,
				segmentSec: 15,
				transcriber,
				onLine: () => {},
				producerDone: () => true,
				pollMs: 10,
			}),
		).rejects.toThrow(/EISDIR/);
		expect(seen).toEqual([]);
	});

	it("returns zero counters when the producer is done with no segments", async () => {
		const dir = makeTempDir();
		const summary = await transcribeLiveSegments({
			dir,
			segmentSec: 15,
			transcriber: async () => ({ text: "unused" }),
			onLine: () => {},
			producerDone: () => true,
			pollMs: 10,
		});
		expect(summary).toEqual({ transcribed: 0, skipped: 0, failed: 0 });
	});
});
