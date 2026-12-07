import { basename, extname } from "node:path";
import { type ParseInput, type ParseOutput, Parser } from "./types.ts";

export const STANDALONE_AUDIO_EXTENSIONS = [".mp3", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".aac"] as const;

export const STANDALONE_VIDEO_EXTENSIONS = [".mp4", ".m4v", ".mov", ".mkv", ".webm"] as const;

export type MediaKind = "audio" | "video";

export const DEFAULT_MAX_MEDIA_BYTES = 2 * 1024 * 1024 * 1024;

export function mediaKindOfPath(virtualPath: string): MediaKind | undefined {
	const ext = extname(virtualPath).toLowerCase();
	if ((STANDALONE_AUDIO_EXTENSIONS as readonly string[]).includes(ext)) return "audio";
	if ((STANDALONE_VIDEO_EXTENSIONS as readonly string[]).includes(ext)) return "video";
	return undefined;
}

export function isStandaloneMediaPath(virtualPath: string): boolean {
	return mediaKindOfPath(virtualPath) !== undefined;
}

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
