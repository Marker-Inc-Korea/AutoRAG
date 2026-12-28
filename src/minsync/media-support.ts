import { spawnSync } from "node:child_process";
import { dirname, join } from "node:path";
import { isMultimodalEmbedder } from "./embedder-config.ts";
import type { MinSyncEmbedderConfig } from "./types.ts";

let cached: boolean | undefined;

export function ffmpegBinaries(env: NodeJS.ProcessEnv = process.env): {
	readonly ffmpeg: string;
	readonly ffprobe: string;
} {
	const ffmpeg = env.INL_FFMPEG ?? "ffmpeg";
	const ffprobe = env.INL_FFMPEG === undefined ? "ffprobe" : join(dirname(env.INL_FFMPEG), "ffprobe");
	return { ffmpeg, ffprobe };
}

export function ffmpegAvailable(env: NodeJS.ProcessEnv = process.env): boolean {
	if (env === process.env && cached !== undefined) return cached;
	const { ffmpeg, ffprobe } = ffmpegBinaries(env);
	const runs = (binary: string): boolean => {
		try {
			return spawnSync(binary, ["-version"], { stdio: "ignore", timeout: 10_000, windowsHide: true }).status === 0;
		} catch {
			return false;
		}
	};
	const available = runs(ffmpeg) && runs(ffprobe);
	if (env === process.env) cached = available;
	return available;
}

export function resetFfmpegAvailabilityCache(): void {
	cached = undefined;
}

export function mediaIndexingEnabled(
	embedder: MinSyncEmbedderConfig | undefined,
	ffmpeg: () => boolean = ffmpegAvailable,
): boolean {
	return isMultimodalEmbedder(embedder) && ffmpeg();
}
