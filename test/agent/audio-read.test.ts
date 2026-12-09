import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI, ToolDefinition } from "@earendil-works/pi-coding-agent";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { EvidenceLedger } from "../../src/agent/evidence-ledger.ts";
import { createParsedMirrorToolsExtension } from "../../src/agent/parsed-mirror-tools.ts";
import { buildSystemPrompt } from "../../src/agent/system-prompt.ts";
import { ffmpegAvailable, ffmpegBinaries } from "../../src/minsync/media-support.ts";

function registerTools(factory: ReturnType<typeof createParsedMirrorToolsExtension>): Map<string, ToolDefinition> {
	const registered = new Map<string, ToolDefinition>();
	factory({
		registerTool: (def: ToolDefinition) => {
			registered.set(def.name, def);
		},
	} as unknown as ExtensionAPI);
	return registered;
}

const textOf = (content: readonly { type: string }[]) =>
	content
		.filter((c): c is { type: "text"; text: string } => c.type === "text")
		.map((c) => c.text)
		.join("\n");

describe("read tool on an audio file", () => {
	let root: string;
	let corpus: string;
	let workspace: string;
	let memo: string;
	const fake = () => join(corpus, "broken.mp3");

	beforeAll(() => {
		root = mkdtempSync(join(tmpdir(), "autorag-audio-tool-"));
		corpus = join(root, "corpus");
		workspace = join(root, "workspace");
		mkdirSync(corpus, { recursive: true });
		mkdirSync(workspace, { recursive: true });
		memo = join(corpus, "memo.m4a");
		if (ffmpegAvailable()) {
			const made = spawnSync(
				ffmpegBinaries().ffmpeg,
				["-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=70", "-c:a", "aac", memo],
				{ encoding: "utf8" },
			);
			if (made.status !== 0) throw new Error(`could not make the test memo: ${made.stderr}`);
		} else {
			writeFileSync(memo, "ftypM4A not really audio");
		}
		writeFileSync(fake(), Buffer.from([0xff, 0xfb, 0x90, 0x00, 0x00, 0xe0, 0x80, 0x41, 0x99, 0x01, 0x02, 0x03]));
	});
	afterAll(() => rmSync(root, { recursive: true, force: true }));

	async function readAudio(path: string, params: Record<string, unknown> = {}, ledger?: EvidenceLedger) {
		const tools = registerTools(
			createParsedMirrorToolsExtension({ workspaceRoot: workspace, searchPaths: [corpus], ledger }),
		);
		return tools.get("read")!.execute("a1", { path, ...params } as never, undefined, undefined, {
			cwd: workspace,
			model: { input: ["text", "image"] },
		} as never);
	}

	it("says the audio cannot be played instead of returning its bytes", async () => {
		const result = await readAudio(memo, { start: "0:25", duration: 21, frames: 4 });
		const text = textOf(result.content);
		expect(result.content.every((part) => part.type === "text")).toBe(true);
		expect(text).toContain("memo.m4a");
		expect(text).toMatch(/cannot (hear|play)|not (play|hear)/iu);
		expect(text).not.toMatch(/ftyp|mdat|Lavc/u);
		expect(text).not.toMatch(/[\u0000-\u0008�]/u);
	});

	it.skipIf(!ffmpegAvailable())("tells how long the recording is, so a range can be judged", async () => {
		const text = textOf((await readAudio(memo)).content);
		expect(text).toContain("1:10");
	});

	it("points at the search hit's time range as the evidence and says the words were not verified", async () => {
		const text = textOf((await readAudio(memo)).content);
		expect(text).toMatch(/search hit|time range/iu);
		expect(text).toMatch(/not (been )?(heard|verified|checked)|unverified|cannot confirm/iu);
	});

	it("does not return the bytes of a damaged file either", async () => {
		const result = await readAudio(fake());
		expect(result.content.every((part) => part.type === "text")).toBe(true);
		expect(textOf(result.content)).toContain("broken.mp3");
		expect(textOf(result.content)).not.toMatch(/[\u0000-\u0008�]/u);
	});

	it("registers a citation for the file, with the range that was asked for", async () => {
		const ledger = new EvidenceLedger();
		const text = textOf((await readAudio(memo, { start: "0:25", duration: 21 }, ledger)).content);
		const unsaved = ledger.takeUnsaved();
		expect(unsaved).toHaveLength(1);
		expect(unsaved[0]).toMatchObject({ method: "read", source: memo, mediaKind: "audio" });
		expect(text).toMatch(new RegExp(`\\[${unsaved[0]!.id} \\|`, "u"));
		if (ffmpegAvailable()) expect(unsaved[0]).toMatchObject({ startSec: 25, endSec: 46 });
	});

	it("is described in the tool description and the system prompt", () => {
		const tools = registerTools(
			createParsedMirrorToolsExtension({ workspaceRoot: workspace, searchPaths: [corpus] }),
		);
		expect(tools.get("read")!.description).toMatch(/audio/iu);
		const prompt = buildSystemPrompt({
			toolNames: ["read", "bash", "grep", "search_all_documents", "lightfind_search"],
		});
		expect(prompt).toMatch(/audio/iu);
		expect(prompt).toMatch(/cannot (hear|play)|not (play|hear)/iu);
	});
});
