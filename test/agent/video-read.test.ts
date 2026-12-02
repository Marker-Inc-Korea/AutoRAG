import { spawnSync } from "node:child_process";
import { randomUUID } from "node:crypto";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fauxAssistantMessage, fauxToolCall } from "@earendil-works/pi-ai";
import { registerFauxProvider } from "@earendil-works/pi-ai/compat";
import type { ExtensionAPI, ToolDefinition } from "@earendil-works/pi-coding-agent";
import { MockBackend } from "jev-use";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { EvidenceLedger } from "../../src/agent/evidence-ledger.ts";
import { createParsedMirrorToolsExtension } from "../../src/agent/parsed-mirror-tools.ts";
import {
	DECOMPOSE_QUESTION_ID,
	FOLLOW_UP_QUESTION_ID,
	QUERY_ROUTE_QUESTION_ID,
} from "../../src/agent/query-routing.ts";
import { buildSystemPrompt } from "../../src/agent/system-prompt.ts";
import {
	extractVideoFrames,
	isVideoPath,
	MAX_VIDEO_FRAMES,
	MAX_VIDEO_SECONDS,
	parseTimeSpec,
	planFrameTimes,
	probeVideoDuration,
} from "../../src/agent/video-frames.ts";
import { ffmpegAvailable } from "../../src/minsync/media-support.ts";
import { citationsRelevant } from "../helpers/citations-relevant.ts";

describe("parseTimeSpec", () => {
	it("reads seconds, m:ss and h:mm:ss, with fractions", () => {
		expect(parseTimeSpec(90)).toBe(90);
		expect(parseTimeSpec("90")).toBe(90);
		expect(parseTimeSpec("1:30")).toBe(90);
		expect(parseTimeSpec("01:02:03")).toBe(3723);
		expect(parseTimeSpec("0:41.5")).toBe(41.5);
		expect(parseTimeSpec(" 12.25 ")).toBe(12.25);
	});

	it("rejects negatives and text", () => {
		expect(parseTimeSpec(-1)).toBeUndefined();
		expect(parseTimeSpec("abc")).toBeUndefined();
		expect(parseTimeSpec("1:75")).toBeUndefined();
		expect(parseTimeSpec("")).toBeUndefined();
		expect(parseTimeSpec(Number.NaN)).toBeUndefined();
	});
});

describe("isVideoPath", () => {
	it("recognizes the video containers MinSync indexes, not audio or images", () => {
		for (const name of ["a.mp4", "a.MKV", "a.mov", "a.webm", "a.m4v"]) expect(isVideoPath(name)).toBe(true);
		for (const name of ["a.mp3", "a.png", "a.pdf", "a.mp4.md", "mp4"]) expect(isVideoPath(name)).toBe(false);
	});
});

describe("planFrameTimes", () => {
	it("spreads the frames over the window, each at the middle of its slice", () => {
		const plan = planFrameTimes({ start: 10, duration: 8, frames: 4, total: 100 });
		expect(plan).toEqual({ start: 10, end: 18, times: [11, 13, 15, 17] });
	});

	it("clamps the window to the length of the video", () => {
		const plan = planFrameTimes({ start: 28, duration: 10, frames: 2, total: 30 });
		expect(plan).toEqual({ start: 28, end: 30, times: [28.5, 29.5] });
	});

	it("defaults to the first 30 s with 8 frames and caps what a model may ask for", () => {
		const dflt = planFrameTimes({ total: 600 });
		expect(dflt?.start).toBe(0);
		expect(dflt?.end).toBe(30);
		expect(dflt?.times).toHaveLength(8);
		const capped = planFrameTimes({ start: 0, duration: 9999, frames: 9999, total: 6000 });
		expect(capped?.end).toBe(MAX_VIDEO_SECONDS);
		expect(capped?.times).toHaveLength(MAX_VIDEO_FRAMES);
	});

	it("takes one frame for a very short window and none past the end", () => {
		expect(planFrameTimes({ start: 5, duration: 0.2, frames: 8, total: 60 })?.times).toHaveLength(1);
		expect(planFrameTimes({ start: 60, duration: 5, total: 60 })).toBeUndefined();
		expect(planFrameTimes({ start: 99, duration: 5, total: 60 })).toBeUndefined();
	});
});

const haveFfmpeg = ffmpegAvailable();

/** A 12 s clip that is red, green, blue, yellow for 3 s each, so a frame's colour says which second it came from. */
function makeColourClip(path: string): void {
	const colours = ["red", "green", "blue", "yellow"];
	const inputs = colours.flatMap((c) => ["-f", "lavfi", "-i", `color=c=${c}:s=160x120:r=10:d=3`]);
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
			"-pix_fmt",
			"yuv420p",
			path,
		],
		{ encoding: "utf8" },
	);
	if (result.status !== 0) throw new Error(`could not build the fixture clip: ${result.stderr}`);
}

/** The average colour of a JPEG as [r, g, b]. */
function averageColour(jpeg: Buffer): readonly [number, number, number] {
	const result = spawnSync(
		"ffmpeg",
		["-v", "error", "-i", "pipe:0", "-vf", "scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
		{ input: jpeg },
	);
	const out = result.stdout;
	return [out[0] ?? 0, out[1] ?? 0, out[2] ?? 0];
}

function nameOf(rgb: readonly [number, number, number]): string {
	const [r, g, b] = rgb;
	if (r > 150 && g > 150 && b < 100) return "yellow";
	if (r > 150 && g < 100 && b < 100) return "red";
	if (g > 100 && r < 100 && b < 100) return "green";
	if (b > 150 && r < 100 && g < 100) return "blue";
	return `other(${r},${g},${b})`;
}

describe.skipIf(!haveFfmpeg)("video frames (real ffmpeg)", () => {
	let root: string;
	let clip: string;

	beforeAll(() => {
		root = mkdtempSync(join(tmpdir(), "autorag-video-read-"));
		clip = join(root, "colours.mp4");
		makeColourClip(clip);
	});
	afterAll(() => rmSync(root, { recursive: true, force: true }));

	it("measures the length of the video", async () => {
		expect(await probeVideoDuration(clip)).toBeCloseTo(12, 0);
	});

	it("takes the frames from the asked window and no other", async () => {
		const frames = await extractVideoFrames(clip, [4, 5]);
		expect(frames.map((f) => nameOf(averageColour(f.jpeg)))).toEqual(["green", "green"]);
		const late = await extractVideoFrames(clip, [1, 7.5, 10.5]);
		expect(late.map((f) => nameOf(averageColour(f.jpeg)))).toEqual(["red", "blue", "yellow"]);
		expect(late.map((f) => f.time)).toEqual([1, 7.5, 10.5]);
	});

	it("rejects a file that is not a video", async () => {
		const bad = join(root, "bad.mp4");
		writeFileSync(bad, "not a video at all");
		await expect(probeVideoDuration(bad)).rejects.toThrow();
	});
});

function registerTools(factory: ReturnType<typeof createParsedMirrorToolsExtension>): Map<string, ToolDefinition> {
	const registered = new Map<string, ToolDefinition>();
	factory({
		registerTool: (def: ToolDefinition) => {
			registered.set(def.name, def);
		},
	} as unknown as ExtensionAPI);
	return registered;
}

describe.skipIf(!haveFfmpeg)("read tool on a video", () => {
	let root: string;
	let corpus: string;
	let workspace: string;
	let clip: string;

	beforeAll(() => {
		root = mkdtempSync(join(tmpdir(), "autorag-video-tool-"));
		corpus = join(root, "corpus");
		workspace = join(root, "workspace");
		mkdirSync(corpus, { recursive: true });
		mkdirSync(workspace, { recursive: true });
		clip = join(corpus, "colours.mp4");
		makeColourClip(clip);
	});
	afterAll(() => rmSync(root, { recursive: true, force: true }));

	const visionModel = { input: ["text", "image"] };

	async function readVideo(params: Record<string, unknown>, model: unknown = visionModel, ledger?: EvidenceLedger) {
		const tools = registerTools(
			createParsedMirrorToolsExtension({ workspaceRoot: workspace, searchPaths: [corpus], ledger }),
		);
		return tools.get("read")!.execute("v1", { path: clip, ...params } as never, undefined, undefined, {
			cwd: workspace,
			model,
		} as never);
	}

	const imagesOf = (content: readonly { type: string }[]) =>
		content.filter((c): c is { type: "image"; data: string; mimeType: string } => c.type === "image");
	const textOf = (content: readonly { type: string }[]) =>
		content
			.filter((c): c is { type: "text"; text: string } => c.type === "text")
			.map((c) => c.text)
			.join("\n");

	it("offers start, duration and frames", () => {
		const tools = registerTools(
			createParsedMirrorToolsExtension({ workspaceRoot: workspace, searchPaths: [corpus] }),
		);
		const properties = Object.keys((tools.get("read")!.parameters as { properties: object }).properties);
		expect(properties).toEqual(expect.arrayContaining(["path", "start", "duration", "frames"]));
		expect(tools.get("read")!.description).toMatch(/video/iu);
	});

	it("returns the frames of the asked time range as images, each labelled with its time", async () => {
		const result = await readVideo({ start: "0:06", duration: 6, frames: 3 });
		const images = imagesOf(result.content);
		expect(images).toHaveLength(3);
		expect(images.every((i) => i.mimeType === "image/jpeg" && i.data.length > 100)).toBe(true);
		// 6–12 s is blue then yellow: frames at 7, 9, 11.
		expect(images.map((i) => nameOf(averageColour(Buffer.from(i.data, "base64"))))).toEqual([
			"blue",
			"yellow",
			"yellow",
		]);
		const text = textOf(result.content);
		expect(text).toContain("colours.mp4");
		expect(text).toContain("0:06–0:12");
		expect(text).toContain("0:07");
		expect(text).toContain("0:11");
		expect(text).toContain("of 0:12");
	});

	it("starts at the beginning for 30 s by default", async () => {
		const result = await readVideo({});
		expect(imagesOf(result.content).length).toBeGreaterThan(1);
		expect(textOf(result.content)).toContain("0:00–0:12");
	});

	it("cites the viewed range: the evidence ledger holds the file and the seconds", async () => {
		const ledger = new EvidenceLedger();
		const result = await readVideo({ start: 3, duration: 3, frames: 2 }, visionModel, ledger);
		expect(textOf(result.content)).toMatch(/\[e1 \|/u);
		const entry = ledger.takeUnsaved()[0];
		expect(entry?.source).toBe(clip);
		expect(entry?.mediaKind).toBe("video");
		expect(entry?.startSec).toBe(3);
		expect(entry?.endSec).toBe(6);
	});

	it("says how long the video is when the start is past its end", async () => {
		const result = await readVideo({ start: 60, duration: 5 });
		expect(imagesOf(result.content)).toHaveLength(0);
		expect(textOf(result.content)).toMatch(/0:12/u);
		expect(textOf(result.content)).toMatch(/past the end|only/iu);
	});

	it("shows tenths of a second when the range is short, so neighbouring frames can be told apart", async () => {
		const result = await readVideo({ start: 3, duration: 1, frames: 2 });
		const text = textOf(result.content);
		expect(text).toContain("0:03.0–0:04.0");
		const labels = [...text.matchAll(/^Frame of .+ at (\S+):$/gmu)].map((m) => m[1]);
		expect(labels).toEqual(["0:03.3", "0:03.8"]);
	});

	it("states how far apart the frames are and that a short event between them can be missed", async () => {
		const text = textOf((await readVideo({ start: 0, duration: 12, frames: 2 })).content);
		expect(text).toMatch(/6 s apart/u);
		expect(text).toMatch(/can be missed|may be missed/iu);
		expect(text).toMatch(/absent|not there|nothing/iu);
		const fine = textOf((await readVideo({ start: 3, duration: 1, frames: 2 })).content);
		expect(fine).toMatch(/0\.5 s apart/u);
	});

	it("names the file in every frame label, so frames of several videos read in one turn are not mixed up", async () => {
		const result = await readVideo({ start: 0, duration: 12, frames: 4 });
		const labels = result.content
			.filter((part): part is { type: "text"; text: string } => part.type === "text")
			.map((part) => part.text)
			.filter((text) => text.startsWith("Frame "));
		expect(labels).toHaveLength(4);
		for (const label of labels) expect(label).toMatch(/^Frame of colours\.mp4 at \d+:\d{2}:$/u);
	});

	it("keeps whole seconds for a long range", async () => {
		expect(textOf((await readVideo({ start: 0, duration: 12, frames: 2 })).content)).toMatch(
			/^Frame of .+ at 0:03:$/mu,
		);
	});

	it("treats an empty or null start, duration and frames as not given", async () => {
		const result = await readVideo({ start: "", duration: null, frames: null });
		expect(imagesOf(result.content).length).toBeGreaterThan(1);
		expect(textOf(result.content)).toContain("0:00–0:12");
	});

	it("explains a bad start instead of guessing", async () => {
		const result = await readVideo({ start: "soon" });
		expect(imagesOf(result.content)).toHaveLength(0);
		expect(textOf(result.content)).toMatch(/start/iu);
	});

	it("does not decode frames for a model that cannot see images", async () => {
		const result = await readVideo({ start: 0, duration: 6 }, { input: ["text"] });
		expect(imagesOf(result.content)).toHaveLength(0);
		expect(textOf(result.content)).toMatch(/does not (?:support|accept) images/iu);
	});

	it("reports a file that only has a video name instead of dumping its bytes", async () => {
		const fake = join(corpus, "fake.mp4");
		writeFileSync(fake, "plain text pretending to be video");
		const tools = registerTools(
			createParsedMirrorToolsExtension({ workspaceRoot: workspace, searchPaths: [corpus] }),
		);
		const result = await tools.get("read")!.execute("v2", { path: fake } as never, undefined, undefined, {
			cwd: workspace,
			model: visionModel,
		} as never);
		expect(imagesOf(result.content)).toHaveLength(0);
		expect(textOf(result.content)).toMatch(/could not|cannot|unable/iu);
		expect(textOf(result.content)).not.toContain("pretending");
	});
});

describe("system prompt guidance for videos", () => {
	it("tells the agent a video search hit is opened with read start/duration, and that read shows frames without sound", () => {
		const prompt = buildSystemPrompt({
			toolNames: ["read", "bash", "grep", "search_all_documents", "fsearch_search"],
		});
		expect(prompt).toContain("Video file:");
		expect(prompt).toMatch(/`read`[^.]*`start`[^.]*`duration`/u);
		expect(prompt).toMatch(/still frames/iu);
		expect(prompt).toMatch(/not (?:in|on) the frames|between (?:the )?frames/iu);
		expect(prompt).toMatch(/no sound|without sound|not the sound|sound is not/iu);
	});
});

describe.skipIf(!haveFfmpeg)("AutoRAGAgent session reading a video range", () => {
	it("hands the frames of the asked range to the model as images in the tool result", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-video-agent-"));
		const corpus = join(root, "corpus");
		const workspace = join(root, "workspace");
		mkdirSync(corpus, { recursive: true });
		mkdirSync(workspace, { recursive: true });
		const clip = join(corpus, "colours.mp4");
		makeColourClip(clip);

		const seen: { images: number; colours: string[]; text: string } = { images: 0, colours: [], text: "" };
		const reg = registerFauxProvider({
			api: `faux-video-read-${randomUUID()}`,
			models: [{ id: "video-model", input: ["text", "image"] }],
		});
		reg.setResponses([
			fauxAssistantMessage(
				[fauxToolCall("read", { i: "Look at the blue part", path: clip, start: "0:06", duration: 3, frames: 2 })],
				{ stopReason: "toolUse" },
			),
			(context) => {
				const result = [...context.messages].reverse().find((m) => m.role === "toolResult");
				const parts = result !== undefined && Array.isArray(result.content) ? result.content : [];
				for (const part of parts) {
					if (part.type === "image") {
						seen.images++;
						seen.colours.push(nameOf(averageColour(Buffer.from(part.data, "base64"))));
					} else if (part.type === "text") seen.text += `${part.text}\n`;
				}
				return fauxAssistantMessage(`The clip is blue from 0:06 to 0:09 [e1].`);
			},
		]);
		const jev = citationsRelevant(
			new MockBackend({
				[QUERY_ROUTE_QUESTION_ID]: {
					answer: "extra",
					distribution: { local: 0.1, organize: 0.1, extra: 0.8 },
					confidence: 0.8,
				},
				[DECOMPOSE_QUESTION_ID]: { answer: 0.1 },
				[FOLLOW_UP_QUESTION_ID]: { answer: 0.1 },
			}),
		);
		const agent = new AutoRAGAgent({
			model: reg.getModel(),
			apiKey: "test-key",
			searchPaths: [corpus],
			workspacePath: workspace,
			memoryPath: join(root, "memory.json"),
			minSync: { autoInstall: false },
			jikji: false,
			jev: { backend: jev },
		});
		try {
			const response = await agent.searchDocuments("What colour is colours.mp4 between 0:06 and 0:09?");
			expect(seen.images).toBe(2);
			expect(seen.colours).toEqual(["blue", "blue"]);
			expect(seen.text).toContain("0:06–0:09");
			expect(response.answer).toContain("blue");
		} finally {
			agent.stopAutoRefresh();
			reg.unregister();
			rmSync(root, { recursive: true, force: true });
		}
	});
});
