import { spawnSync } from "node:child_process";
import { dirname, join } from "node:path";
import { isMultimodalEmbedder } from "./embedder-config.ts";
import type { MinSyncEmbedderConfig } from "./types.ts";

let cached: boolean | undefined;

/** The `ffmpeg` and `ffprobe` commands to run: `INL_FFMPEG` names `ffmpeg` and `ffprobe` sits beside it; else both come from `PATH`. */
export function ffmpegBinaries(env: NodeJS.ProcessEnv = process.env): {
	readonly ffmpeg: string;
	readonly ffprobe: string;
} {
	const ffmpeg = env.INL_FFMPEG ?? "ffmpeg";
	const ffprobe = env.INL_FFMPEG === undefined ? "ffprobe" : join(dirname(env.INL_FFMPEG), "ffprobe");
	return { ffmpeg, ffprobe };
}

/**
 * Whether `ffmpeg` and `ffprobe` run: MinSync cuts audio and video into windows with them and the
 * embedder decodes with them. `INL_FFMPEG` names the `ffmpeg` binary (its `ffprobe` is the sibling), as
 * it does for im-not-llm; otherwise both are looked up on `PATH`. Checked once per process.
 */
export function ffmpegAvailable(env: NodeJS.ProcessEnv = process.env): boolean {
	if (env === process.env && cached !== undefined) return cached;
	const { ffmpeg, ffprobe } = ffmpegBinaries(env);
	const runs = (binary: string): boolean => {
		try {
			return spawnSync(binary, ["-version"], { stdio: "ignore", timeout: 10_000 }).status === 0;
		} catch {
			return false;
		}
	};
	const available = runs(ffmpeg) && runs(ffprobe);
	if (env === process.env) cached = available;
	return available;
}

/** Forget the cached answer (tests). */
export function resetFfmpegAvailabilityCache(): void {
	cached = undefined;
}

/**
 * Whether standalone audio and video files are indexed: only with a multimodal embedder
 * (`native-multimodal:google/embeddinggemma-2`, which the machine is judged able to run) and with
 * `ffmpeg` to cut the windows. Images follow other rules; audio and video are never indexed for text embedders.
 */
export function mediaIndexingEnabled(
	embedder: MinSyncEmbedderConfig | undefined,
	ffmpeg: () => boolean = ffmpegAvailable,
): boolean {
	return isMultimodalEmbedder(embedder) && ffmpeg();
}
