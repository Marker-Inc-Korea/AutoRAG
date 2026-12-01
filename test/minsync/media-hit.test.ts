import { describe, expect, it } from "vitest";
import { describeMediaHit, formatMediaTimestamp, parseMediaWindowHeading } from "../../src/minsync/media-hit.ts";

describe("audio and video window hits", () => {
	it("reads the time window out of MinSync's heading path", () => {
		expect(parseMediaWindowHeading("talks/kickoff.mp3#t=25,55")).toEqual({ startSec: 25, endSec: 55 });
		expect(parseMediaWindowHeading("a b/clip #1.mp4#t=0.5,12.345")).toEqual({ startSec: 0.5, endSec: 12.345 });
		for (const bad of [undefined, "", "kickoff.mp3", "kickoff.mp3#t=5", "kickoff.mp3#t=x,9", "kickoff.mp3#t=9,3"]) {
			expect(parseMediaWindowHeading(bad)).toBeUndefined();
		}
	});

	it("formats seconds as m:ss or h:mm:ss", () => {
		expect(formatMediaTimestamp(0)).toBe("0:00");
		expect(formatMediaTimestamp(5.4)).toBe("0:05");
		expect(formatMediaTimestamp(65)).toBe("1:05");
		expect(formatMediaTimestamp(3725)).toBe("1:02:05");
	});

	it("describes a hit by file and time range, and points at the file", () => {
		expect(describeMediaHit("audio", "kickoff.mp3", { startSec: 25, endSec: 55 })).toBe(
			"Audio file: kickoff.mp3, 0:25–0:55 (direct multimodal audio embedding match — open the file at this time range)",
		);
		expect(describeMediaHit("video", "demo.mp4", { startSec: 3600, endSec: 3630 })).toContain(
			"Video file: demo.mp4, 1:00:00–1:00:30",
		);
		expect(describeMediaHit("video", "demo.mp4")).toBe(
			"Video file: demo.mp4 (direct multimodal video embedding match — open the file)",
		);
	});
});
