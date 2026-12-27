import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
	detectSceneFrameTimes,
	extractVideoFrames,
	parseScenePtsTimes,
	selectSceneTimes,
} from "../../src/agent/video-frames.ts";
import { ffmpegAvailable } from "../../src/minsync/media-support.ts";

describe("video scene keyframe selection", () => {
	it("parses pts_time entries from ffmpeg showinfo stderr", () => {
		const sample = [
			"[Parsed_showinfo_1 @ 0x1] n:   0 pts:  30000 pts_time:3.000   fmt:yuv420p",
			"[Parsed_showinfo_1 @ 0x1] n:   1 pts:  60500 pts_time:6.05    fmt:yuv420p",
			"[Parsed_showinfo_1 @ 0x1] n:   2 pts:  91250 pts_time:9.125   fmt:yuv420p",
		].join("\n");
		expect(parseScenePtsTimes(sample)).toEqual([3, 6.05, 9.125]);
	});

	it("deduplicates close transitions, anchors start, and caps to maxFrames", () => {
		const picked = selectSceneTimes([3.0, 3.1, 6.0, 9.0, 12.0, 15.0, 18.0], 0, 20, 4);
		expect(picked).toHaveLength(4);
		expect(picked[0]).toBeLessThanOrEqual(3);
		expect(picked[picked.length - 1]).toBe(18);
	});
});

const haveFfmpeg = ffmpegAvailable();

describe.skipIf(!haveFfmpeg)("detectSceneFrameTimes and highRes extraction", () => {
	let dir = "";
	let clipPath = "";

	beforeAll(() => {
		dir = mkdtempSync(join(tmpdir(), "autorag-scene-video-"));
		clipPath = join(dir, "slides.mp4");
		const colours = ["black", "white", "blue", "yellow"];
		const inputs = colours.flatMap((c) => ["-f", "lavfi", "-i", `color=c=${c}:s=320x240:r=10:d=3`]);
		const result = spawnSync(
			"ffmpeg",
			[
				"-y",
				"-v",
				"error",
				...inputs,
				"-filter_complex",
				"[0:v][1:v][2:v][3:v]concat=n=4:v=1:a=0[v]",
				"-map",
				"[v]",
				"-c:v",
				"libx264",
				"-pix_fmt",
				"yuv420p",
				clipPath,
			],
			{ encoding: "utf8" },
		);
		if (result.status !== 0) throw new Error(result.stderr || "ffmpeg failed");
	});

	afterAll(() => {
		if (dir) rmSync(dir, { recursive: true, force: true });
	});

	it("detects actual scene cuts and extracts frames in highRes mode", async () => {
		const plan = await detectSceneFrameTimes(clipPath, { start: 0, duration: 12, frames: 8, total: 12 });
		expect(plan).toBeDefined();
		expect(plan!.times.length).toBeGreaterThanOrEqual(3);
		expect(plan!.times.some((t) => Math.abs(t - 3) < 0.6)).toBe(true);
		expect(plan!.times.some((t) => Math.abs(t - 6) < 0.6)).toBe(true);
		expect(plan!.times.some((t) => Math.abs(t - 9) < 0.6)).toBe(true);

		const frames = await extractVideoFrames(clipPath, plan!.times.slice(0, 2), undefined, { highRes: true });
		expect(frames).toHaveLength(2);
		expect(frames[0]!.jpeg.byteLength).toBeGreaterThan(100);
	});
});
