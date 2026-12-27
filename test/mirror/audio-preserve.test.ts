import { mkdirSync, mkdtempSync, readFileSync, rmSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { withAutoIncludedMedia } from "../../src/agent/parser-auto-options.ts";
import { loadMirrorIndex, syncParsedMirrors } from "../../src/mirror/index.ts";
import {
	MediaMetadataParser,
	type ParseInput,
	type ParseOutput,
	Parser,
	ParserRegistry,
	PlainTextParser,
} from "../../src/parser/index.ts";

class FakeAudioTranscriptionParser extends Parser {
	readonly name = "audio-transcription";
	override readonly version = "1:qwen/qwen3-asr-1.7b:vad";
	readonly extensions = [".mp3"] as const;
	override readonly readsBytes = false;
	calls = 0;

	async parse(input: ParseInput): Promise<ParseOutput> {
		this.calls += 1;
		return {
			markdown: `# memo.mp3\n\nAudio transcript (Duration: 00:12, Model: qwen/qwen3-asr-1.7b).\n\n[00:00 - 00:12] Hello from ${input.virtualPath}.`,
		};
	}
}

let root: string;
let source: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-audio-preserve-"));
	source = join(root, "docs");
	mkdirSync(source, { recursive: true });
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

describe("audio-transcription mirror preservation", () => {
	it("preserves audio transcripts across subsequent non-audio refreshes and keeps fingerprint stable", async () => {
		const txtPath = join(source, "note.txt");
		const mp3Path = join(source, "memo.mp3");
		writeFileSync(txtPath, "Unchanged note body.\n");
		writeFileSync(mp3Path, Buffer.from("ID3-fake-audio-payload"));

		const audioParser = new FakeAudioTranscriptionParser();
		const audioRegistry = new ParserRegistry([new PlainTextParser(), audioParser]);
		const first = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: audioRegistry,
			parserOptions: {
				media: true,
				audio: { model: "qwen/qwen3-asr-1.7b", transcriber: async () => ({ text: "" }) },
			},
		});
		expect(first.written).toBe(2);
		expect(audioParser.calls).toBe(1);

		const indexAfterAudio = loadMirrorIndex(root);
		const mp3Entry = Object.values(indexAfterAudio.entries).find((e) => e.virtualPath.endsWith("/memo.mp3"));
		expect(mp3Entry?.parserName).toBe("audio-transcription");
		expect(readFileSync(mp3Entry!.outputPath, "utf8")).toContain("Audio transcript");

		const metadataRegistry = new ParserRegistry([new PlainTextParser(), new MediaMetadataParser()]);
		const second = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: metadataRegistry,
			parserOptions: { media: true },
		});
		expect(second.written).toBe(0);

		const indexAfterFollowup = loadMirrorIndex(root);
		const preservedEntry = Object.values(indexAfterFollowup.entries).find((e) => e.virtualPath.endsWith("/memo.mp3"));
		expect(preservedEntry?.parserName).toBe("audio-transcription");
		expect(readFileSync(preservedEntry!.outputPath, "utf8")).toContain("Audio transcript");

		writeFileSync(mp3Path, Buffer.from("ID3-updated-audio-payload-longer"));
		const nextTime = new Date(Date.now() + 5000);
		utimesSync(mp3Path, nextTime, nextTime);
		const third = await syncParsedMirrors({
			root,
			searchPaths: [source],
			registry: metadataRegistry,
			parserOptions: { media: true },
		});
		expect(third.written).toBe(1);
		const updatedEntry = Object.values(loadMirrorIndex(root).entries).find((e) =>
			e.virtualPath.endsWith("/memo.mp3"),
		);
		expect(updatedEntry?.parserName).toBe("media-metadata");
	});

	it("auto-includes media when audioParseConfigured is true", () => {
		expect(withAutoIncludedMedia({ embedder: undefined, audioParseConfigured: true, ffmpeg: () => false })).toEqual({
			media: true,
		});
	});
});
