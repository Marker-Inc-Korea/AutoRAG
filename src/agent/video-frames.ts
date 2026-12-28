import { execFile } from "node:child_process";
import { extname } from "node:path";
import { ffmpegBinaries } from "../minsync/media-support.ts";
import { mediaKindOfPath } from "../parser/media-metadata.ts";

export const MAX_VIDEO_SECONDS = 60;
export const MAX_SCENE_VIDEO_SECONDS = 600;
export const MAX_VIDEO_FRAMES = 16;
export const DEFAULT_VIDEO_SECONDS = 30;
export const DEFAULT_VIDEO_FRAMES = 8;
export const DEFAULT_SCENE_THRESHOLD = 0.15;
export const VIDEO_FRAME_EDGE = 768;
export const VIDEO_FRAME_EDGE_HIGH = 1280;
const MIN_FRAME_GAP_SECONDS = 0.5;
const FFMPEG_TIMEOUT_MS = 60_000;
const FRAME_CONCURRENCY = 4;

export type VideoFrameMode = "uniform" | "scene";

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
			{ encoding: "buffer", maxBuffer: 64 * 1024 * 1024, timeout: FFMPEG_TIMEOUT_MS, signal, windowsHide: true },
			(error, stdout) => {
				if (error !== null) reject(error);
				else resolve(stdout);
			},
		);
	});
}

function runStderr(command: string, args: readonly string[], signal?: AbortSignal): Promise<string> {
	return new Promise((resolve, reject) => {
		execFile(
			command,
			[...args],
			{ encoding: "utf8", maxBuffer: 16 * 1024 * 1024, timeout: FFMPEG_TIMEOUT_MS, signal, windowsHide: true },
			(error, _stdout, stderr) => {
				if (error !== null) reject(error);
				else resolve(stderr);
			},
		);
	});
}

export function parseScenePtsTimes(stderr: string): number[] {
	const times: number[] = [];
	const pattern = /pts_time:\s*([0-9]+(?:\.[0-9]+)?)/gu;
	for (const match of stderr.matchAll(pattern)) {
		const value = Number(match[1]);
		if (Number.isFinite(value) && value >= 0) times.push(value);
	}
	return times;
}

export function selectSceneTimes(
	candidates: readonly number[],
	start: number,
	end: number,
	maxFrames: number,
): number[] {
	const deduped: number[] = [];
	const sorted = [...candidates]
		.filter((time) => Number.isFinite(time) && time >= start && time <= end)
		.sort((a, b) => a - b);
	for (const time of sorted) {
		const prev = deduped[deduped.length - 1];
		if (prev === undefined || time - prev >= MIN_FRAME_GAP_SECONDS) {
			deduped.push(roundMs(time));
		}
	}
	const anchor = roundMs(Math.min(end, start + Math.min(0.5, (end - start) * 0.1)));
	if (
		deduped.length === 0 ||
		(deduped[0]! - start > Math.max(2, (end - start) / Math.max(2, maxFrames)) && deduped.length < maxFrames)
	) {
		if (deduped.length === 0 || Math.abs(deduped[0]! - anchor) >= MIN_FRAME_GAP_SECONDS) {
			deduped.unshift(anchor);
		}
	}
	if (deduped.length <= maxFrames) return deduped;
	if (maxFrames <= 1) return [deduped[0]!];
	const picked: number[] = [];
	for (let index = 0; index < maxFrames; index++) {
		const pos = Math.round((index * (deduped.length - 1)) / (maxFrames - 1));
		picked.push(deduped[pos]!);
	}
	return picked;
}

export async function detectSceneFrameTimes(
	path: string,
	input: FramePlanInput & { readonly threshold?: number },
	signal?: AbortSignal,
): Promise<FramePlan | undefined> {
	const start = Math.max(0, input.start ?? 0);
	if (!(start < input.total)) return undefined;
	const defaultDuration = Math.min(input.total - start, MAX_SCENE_VIDEO_SECONDS);
	const length = Math.min(Math.max(input.duration ?? defaultDuration, 0), MAX_SCENE_VIDEO_SECONDS);
	const end = roundMs(Math.min(start + length, input.total));
	const window = end - start;
	const wanted = Math.min(Math.max(Math.floor(input.frames ?? DEFAULT_VIDEO_FRAMES), 1), MAX_VIDEO_FRAMES);
	const threshold = input.threshold ?? DEFAULT_SCENE_THRESHOLD;
	const fallback = (): FramePlan => {
		const count = Math.max(1, Math.min(wanted, Math.ceil(window / MIN_FRAME_GAP_SECONDS)));
		const times = Array.from({ length: count }, (_, index) => roundMs(start + ((index + 0.5) * window) / count));
		return { start, end, times };
	};
	if (window < 1) return fallback();
	try {
		const { ffmpeg } = ffmpegBinaries();
		const stderr = await runStderr(
			ffmpeg,
			[
				"-v",
				"info",
				"-ss",
				String(start),
				"-t",
				String(window),
				"-i",
				path,
				"-vf",
				`select='gt(scene,${threshold})',showinfo`,
				"-an",
				"-f",
				"null",
				"-",
			],
			signal,
		);
		const rawOffsets = parseScenePtsTimes(stderr);
		const absoluteTimes = rawOffsets.map((offset) => roundMs(start + offset));
		const selected = selectSceneTimes(absoluteTimes, start, end, wanted);
		if (selected.length >= 2) return { start, end, times: selected };
	} catch {}
	return fallback();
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

function scaleFilter(edge: number): string {
	return `scale='if(gt(iw,ih),min(${edge},iw),-2)':'if(gt(iw,ih),-2,min(${edge},ih))'`;
}

async function frameAt(path: string, time: number, edge: number, signal?: AbortSignal): Promise<VideoFrame> {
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
			scaleFilter(edge),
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
	options?: { readonly highRes?: boolean },
): Promise<VideoFrame[]> {
	const edge = options?.highRes === true ? VIDEO_FRAME_EDGE_HIGH : VIDEO_FRAME_EDGE;
	const frames: VideoFrame[] = new Array(times.length);
	let next = 0;
	const worker = async (): Promise<void> => {
		while (next < times.length) {
			const index = next++;
			frames[index] = await frameAt(path, times[index] as number, edge, signal);
		}
	};
	await Promise.all(Array.from({ length: Math.min(FRAME_CONCURRENCY, times.length) }, worker));
	return frames;
}
