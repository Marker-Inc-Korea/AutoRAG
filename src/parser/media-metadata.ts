import { basename, extname } from "node:path";
import { type ParseInput, type ParseOutput, Parser } from "./types.ts";

/** Standalone audio formats indexed as time windows by a multimodal embedder. */
export const STANDALONE_AUDIO_EXTENSIONS = [".mp3", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".aac"] as const;

/** Standalone video formats indexed as time windows by a multimodal embedder. */
export const STANDALONE_VIDEO_EXTENSIONS = [".mp4", ".m4v", ".mov", ".mkv", ".webm"] as const;

export type MediaKind = "audio" | "video";

/**
 * Largest standalone audio or video file that is indexed. The file's bytes are never loaded into a parse
 * worker (MinSync reads the staged original), so the limit is about disk reads and embedding time.
 */
export const DEFAULT_MAX_MEDIA_BYTES = 2 * 1024 * 1024 * 1024;

/** The kind of media `virtualPath` names, by extension; `undefined` for anything else. */
export function mediaKindOfPath(virtualPath: string): MediaKind | undefined {
	const ext = extname(virtualPath).toLowerCase();
	if ((STANDALONE_AUDIO_EXTENSIONS as readonly string[]).includes(ext)) return "audio";
	if ((STANDALONE_VIDEO_EXTENSIONS as readonly string[]).includes(ext)) return "video";
	return undefined;
}

/** True when `virtualPath` names a standalone audio or video file. */
export function isStandaloneMediaPath(virtualPath: string): boolean {
	return mediaKindOfPath(virtualPath) !== undefined;
}

/**
 * Parser for standalone audio and video files, used when a multimodal embedder is configured
 * (`native-multimodal:google/embeddinggemma-2`). It reads nothing: a recording is far too large to
 * load into the parse worker, and its content is embedded by MinSync from the staged original, as
 * overlapping time windows. The stub only lets the file enter the parsed-mirror index; when the
 * original is staged for MinSync the stub is left out, as an image's is.
 */
export class MediaMetadataParser extends Parser {
	readonly name = "media-metadata";
	readonly version = "1";
	readonly extensions: readonly string[] = [...STANDALONE_AUDIO_EXTENSIONS, ...STANDALONE_VIDEO_EXTENSIONS];
	override readonly readsBytes = false;

	async parse(input: ParseInput): Promise<ParseOutput> {
		const name = basename(input.virtualPath);
		const ext = extname(input.virtualPath).toLowerCase().replace(/^\./u, "");
		const kind = mediaKindOfPath(input.virtualPath) ?? "audio";
		const size = input.sizeBytes ?? input.bytes.byteLength;
		const label = kind === "audio" ? "Audio" : "Video";
		return {
			markdown: `# ${name}\n\n${label} file (Format: ${ext.toUpperCase()}, Size: ${size} bytes).`,
			metadata: { parser: this.name, format: ext, mediaKind: kind },
		};
	}
}
