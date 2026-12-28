import { existsSync, linkSync, mkdirSync, mkdtempSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { buildMinSyncPathMap, linkOrCopyFileAtomically, syncMinSyncWorkspace } from "../../src/minsync/workspace.ts";
import { syncParsedMirrors } from "../../src/mirror/sync.ts";
import { createDefaultParserRegistry } from "../../src/parser/defaults.ts";
import {
	isStandaloneMediaPath,
	MediaMetadataParser,
	mediaKindOfPath,
	STANDALONE_AUDIO_EXTENSIONS,
	STANDALONE_VIDEO_EXTENSIONS,
} from "../../src/parser/media-metadata.ts";

const tempDirs: string[] = [];
function makeTempDir(prefix: string): string {
	const dir = mkdtempSync(join(tmpdir(), prefix));
	tempDirs.push(dir);
	return dir;
}

afterEach(() => {
	while (tempDirs.length > 0) {
		rmSync(tempDirs.pop()!, { recursive: true, force: true });
	}
});

describe("standalone audio and video files", () => {
	it("names the audio and video extensions and tells them apart", () => {
		expect([...STANDALONE_AUDIO_EXTENSIONS]).toEqual([".mp3", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".aac"]);
		expect([...STANDALONE_VIDEO_EXTENSIONS]).toEqual([".mp4", ".m4v", ".mov", ".mkv", ".webm"]);
		expect(mediaKindOfPath("/a/Song.MP3")).toBe("audio");
		expect(mediaKindOfPath("/a/clip.MOV")).toBe("video");
		expect(mediaKindOfPath("/a/photo.png")).toBeUndefined();
		expect(mediaKindOfPath("/a/notes.txt")).toBeUndefined();
		expect(isStandaloneMediaPath("/a/talk.m4a")).toBe(true);
		expect(isStandaloneMediaPath("/a/talk.pdf")).toBe(false);
	});

	it("MediaMetadataParser makes a small stub from the name and size, without reading the file", async () => {
		const parser = new MediaMetadataParser();
		expect(parser.name).toBe("media-metadata");
		expect(parser.readsBytes).toBe(false);
		const audio = await parser.parse({
			virtualPath: "/talks/kickoff.mp3",
			bytes: new Uint8Array(0),
			sizeBytes: 5_234_688,
		});
		expect(audio.markdown).toBe("# kickoff.mp3\n\nAudio file (Format: MP3, Size: 5234688 bytes).");
		expect(audio.metadata).toMatchObject({ parser: "media-metadata", format: "mp3", mediaKind: "audio" });
		const video = await parser.parse({ virtualPath: "/v/demo.mkv", bytes: new Uint8Array(0), sizeBytes: 9 });
		expect(video.markdown).toBe("# demo.mkv\n\nVideo file (Format: MKV, Size: 9 bytes).");
	});

	it("the default registry claims audio and video only when media is on, whatever OCR does", () => {
		expect(createDefaultParserRegistry().getForVirtualPath("/a/b.mp3")).toBeUndefined();
		expect(createDefaultParserRegistry({ images: true }).getForVirtualPath("/a/b.mp4")).toBeUndefined();
		for (const options of [{ media: true }, { media: true, ocr: { enabled: true } }]) {
			const registry = createDefaultParserRegistry(options);
			expect(registry.getForVirtualPath("/a/b.mp3")?.name).toBe("media-metadata");
			expect(registry.getForVirtualPath("/a/b.WEBM")?.name).toBe("media-metadata");
			expect(registry.getForVirtualPath("/a/b.txt")?.name).not.toBe("media-metadata");
		}
	});

	it("a media file is mirrored as a stub even when it is larger than the document parse limit", async () => {
		const root = makeTempDir("autorag-media-idx-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		writeFileSync(join(docs, "memo.mp3"), Buffer.alloc(4096, 1));
		writeFileSync(join(docs, "demo.mp4"), Buffer.alloc(8192, 2));
		writeFileSync(join(docs, "long-notes.txt"), "x".repeat(4096));
		const result = await syncParsedMirrors({
			root,
			searchPaths: [docs],
			parserOptions: { media: true },
			// Documents over 1 KiB are not parsed; media is held to its own, larger limit.
			maxSourceBytes: 1024,
			maxMediaBytes: 6000,
		});
		const diagnostics = result.diagnostics.map((d) => `${d.source}:${d.code}`).sort();
		// memo.mp3 (4 KiB) is within the media limit; demo.mp4 (8 KiB) is over it; the text file is over the document limit.
		expect(diagnostics).toEqual(["/docs/demo.mp4:parser-skipped", "/docs/long-notes.txt:parser-skipped"]);
		expect(result.written).toBe(1);
	});

	it("stages the raw media file beside the mirror and leaves the stub out, only when staging media is on", async () => {
		const root = makeTempDir("autorag-media-stage-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		writeFileSync(join(docs, "memo.mp3"), Buffer.alloc(2048, 3));
		writeFileSync(join(docs, "demo.mp4"), Buffer.alloc(4096, 4));
		writeFileSync(join(docs, "notes.txt"), "meeting notes");
		await syncParsedMirrors({ root, searchPaths: [docs], parserOptions: { media: true } });

		const staged = syncMinSyncWorkspace(root, { stageRawMedia: true });
		expect(staged.entries.map((e) => `${e.virtualPath}:${e.mirrorKind}`).sort()).toEqual([
			"/docs/demo.mp4:media",
			"/docs/memo.mp3:media",
			"/docs/notes.txt:text",
		]);
		const media = staged.entries.find((e) => e.virtualPath === "/docs/memo.mp3")!;
		expect(media.minSyncPath.endsWith(join("files", "docs", "memo.mp3"))).toBe(true);
		expect(statSync(media.minSyncPath).size).toBe(2048);
		// On one filesystem the staged file is a hard link: a video is not copied a second time.
		expect(statSync(media.minSyncPath).ino).toBe(statSync(join(docs, "memo.mp3")).ino);

		const map = buildMinSyncPathMap(root, staged.workspacePath);
		expect(map.get("files/docs/memo.mp3")?.sourcePath).toBe(join(docs, "memo.mp3"));
		expect(map.get("files/docs/memo.mp3")?.mirrorKind).toBe("media");

		// Staging again with nothing changed leaves the staged file alone; a changed source is staged again.
		const before = statSync(media.minSyncPath).ctimeMs;
		syncMinSyncWorkspace(root, { stageRawMedia: true });
		expect(statSync(media.minSyncPath).ctimeMs).toBe(before);
		writeFileSync(join(docs, "memo.mp3"), Buffer.alloc(3000, 5));
		await syncParsedMirrors({ root, searchPaths: [docs], parserOptions: { media: true } });
		const restaged = syncMinSyncWorkspace(root, { stageRawMedia: true });
		const again = restaged.entries.find((e) => e.virtualPath === "/docs/memo.mp3")!;
		expect(statSync(again.minSyncPath).size).toBe(3000);

		// A source that is deleted leaves the staged tree.
		rmSync(join(docs, "demo.mp4"));
		await syncParsedMirrors({ root, searchPaths: [docs], parserOptions: { media: true } });
		const pruned = syncMinSyncWorkspace(root, { stageRawMedia: true });
		expect(pruned.entries.some((e) => e.virtualPath === "/docs/demo.mp4")).toBe(false);
		expect(existsSync(join(pruned.workspacePath, "files/docs/demo.mp4"))).toBe(false);
	});

	it("without media staging a media stub is just a small text document, as an image's is", async () => {
		const root = makeTempDir("autorag-media-nostage-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		writeFileSync(join(docs, "memo.mp3"), Buffer.alloc(512, 3));
		await syncParsedMirrors({ root, searchPaths: [docs], parserOptions: { media: true } });
		const staged = syncMinSyncWorkspace(root);
		expect(staged.entries.map((e) => `${e.virtualPath}:${e.mirrorKind}`)).toEqual(["/docs/memo.mp3:text"]);
	});

	it("falls back to a copy when a hard link cannot be made", () => {
		const dir = makeTempDir("autorag-media-link-");
		const source = join(dir, "source.mp3");
		const target = join(dir, "target.mp3");
		writeFileSync(source, Buffer.alloc(100, 7));
		linkOrCopyFileAtomically(source, target, () => {
			throw Object.assign(new Error("cross-device link"), { code: "EXDEV" });
		});
		expect(statSync(target).size).toBe(100);
		expect(statSync(target).ino).not.toBe(statSync(source).ino);
		// An existing file is replaced, and the real link is used when it works.
		writeFileSync(target, "stale");
		linkOrCopyFileAtomically(source, target, linkSync);
		expect(statSync(target).ino).toBe(statSync(source).ino);
	});

	it("hardlinks parsed text mirrors into the MinSync workspace when on the same filesystem", async () => {
		const root = makeTempDir("autorag-text-hardlink-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		writeFileSync(join(docs, "note.txt"), "hello world\n");
		await syncParsedMirrors({ root, searchPaths: [docs] });
		const staged = syncMinSyncWorkspace(root);
		const entry = staged.entries.find((item) => item.virtualPath === "/docs/note.txt")!;
		expect(statSync(entry.minSyncPath).ino).toBe(statSync(entry.parsedOutputPath).ino);
	});
});
