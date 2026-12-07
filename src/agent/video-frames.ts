import { execFile } from "node:child_process";
import { extname } from "node:path";
import { ffmpegBinaries } from "../minsync/media-support.ts";
import { mediaKindOfPath } from "../parser/media-metadata.ts";

export const MAX_VIDEO_SECONDS = 60;
export const MAX_VIDEO_FRAMES = 16;
export const DEFAULT_VIDEO_SECONDS = 30;
export const DEFAULT_VIDEO_FRAMES = 8;
export const VIDEO_FRAME_EDGE = 768;
const MIN_FRAME_GAP_SECONDS = 0.5;
const FFMPEG_TIMEOUT_MS = 60_000;
const FRAME_CONCURRENCY = 4;

export function isVideoPath(path: string): boolean {
	return extname(path) !== "" && mediaKindOfPath(path) === "video";
}

export function isAudioPath(path: string): boolean {
	return extname(path) !== "" && mediaKindOfPath(path) === "audio";
}

export function parseTimeSpec(value: unknown): number | undefined {
	if (typeof value === "number") return Number.isFinite(value) && value >= 0 ? value : undefined;
	if (typeof value !== "string") return undefined;
	const text = value.trim();
	if (text === "") return undefined;
	const parts = text.split(":");
	if (parts.length > 3 || parts.some((part) => !/^\d+(?:\.\d+)?$/u.test(part))) return undefined;
	const numbers = parts.map(Number);
	const seconds = numbers[numbers.length - 1] ?? 0;
	const minutes = numbers.length >= 2 ? (numbers[numbers.length - 2] ?? 0) : 0;
	const hours = numbers.length === 3 ? (numbers[0] ?? 0) : 0;
	if (parts.length > 1 && seconds >= 60) return undefined;
	if (parts.length === 3 && minutes >= 60) return undefined;
	return hours * 3600 + minutes * 60 + seconds;
}

export const FINE_FRAME_GAP_SECONDS = 1;

export function formatVideoTime(seconds: number, fine = false): string {
	const tenths = Math.max(0, Math.round(seconds * 10));
	const whole = Math.floor(tenths / 10);
	const hours = Math.floor(whole / 3600);
	const minutes = Math.floor((whole % 3600) / 60);
	const pad = (value: number): string => String(value).padStart(2, "0");
	const head = hours > 0 ? `${hours}:${pad(minutes)}:${pad(whole % 60)}` : `${minutes}:${pad(whole % 60)}`;
	return fine ? `${head}.${tenths % 10}` : head;
}

export interface FramePlanInput {
	readonly start?: number;
	readonly duration?: number;
	readonly frames?: number;
	readonly total: number;
}

export interface FramePlan {
	readonly start: number;
	readonly end: number;
	readonly times: readonly number[];
}

const roundMs = (value: number): number => Math.round(value * 1000) / 1000;

export function planFrameTimes(input: FramePlanInput): FramePlan | undefined {
	const start = Math.max(0, input.start ?? 0);
	if (!(start < input.total)) return undefined;
	const length = Math.min(Math.max(input.duration ?? DEFAULT_VIDEO_SECONDS, 0), MAX_VIDEO_SECONDS);
	const end = roundMs(Math.min(start + length, input.total));
	const window = end - start;
	const wanted = Math.min(Math.max(Math.floor(input.frames ?? DEFAULT_VIDEO_FRAMES), 1), MAX_VIDEO_FRAMES);
	const count = Math.max(1, Math.min(wanted, Math.ceil(window / MIN_FRAME_GAP_SECONDS)));
	const times = Array.from({ length: count }, (_, index) => roundMs(start + ((index + 0.5) * window) / count));
	return { start, end, times };
}

function run(command: string, args: readonly string[], signal?: AbortSignal): Promise<Buffer> {
	return new Promise((resolve, reject) => {
		execFile(
			command,
			[...args],
			{ encoding: "buffer", maxBuffer: 64 * 1024 * 1024, timeout: FFMPEG_TIMEOUT_MS, signal },
			(error, stdout) => {
				if (error !== null) reject(error);
				else resolve(stdout);
			},
		);
	});
}

export async function probeVideoDuration(path: string, signal?: AbortSignal): Promise<number> {
	const { ffprobe } = ffmpegBinaries();
	const out = await run(
		ffprobe,
		[
			"-v",
			"error",
			"-select_streams",
			"v:0",
			"-show_entries",
			"format=duration",
			"-of",
			"default=noprint_wrappers=1:nokey=1",
			path,
		],
		signal,
	);
	const seconds = Number(out.toString("utf8").trim());
	if (!Number.isFinite(seconds) || seconds <= 0) throw new Error("the file has no readable video duration");
	return seconds;
}

export interface VideoFrame {
	readonly time: number;
	readonly jpeg: Buffer;
}

const SCALE_DOWN = `scale='if(gt(iw,ih),min(${VIDEO_FRAME_EDGE},iw),-2)':'if(gt(iw,ih),-2,min(${VIDEO_FRAME_EDGE},ih))'`;

async function frameAt(path: string, time: number, signal?: AbortSignal): Promise<VideoFrame> {
	const { ffmpeg } = ffmpegBinaries();
	const jpeg = await run(
		ffmpeg,
		[
			"-v",
			"error",
			"-ss",
			String(time),
			"-i",
			path,
			"-frames:v",
			"1",
			"-vf",
			SCALE_DOWN,
			"-q:v",
			"4",
			"-f",
			"image2pipe",
			"-c:v",
			"mjpeg",
			"pipe:1",
		],
		signal,
	);
	if (jpeg.length === 0) throw new Error(`no frame at ${time}s`);
	return { time, jpeg };
}

export async function extractVideoFrames(
	path: string,
	times: readonly number[],
	signal?: AbortSignal,
): Promise<VideoFrame[]> {
	const frames: VideoFrame[] = new Array(times.length);
	let next = 0;
	const worker = async (): Promise<void> => {
		while (next < times.length) {
			const index = next++;
			frames[index] = await frameAt(path, times[index] as number, signal);
		}
	};
	await Promise.all(Array.from({ length: Math.min(FRAME_CONCURRENCY, times.length) }, worker));
	return frames;
}
