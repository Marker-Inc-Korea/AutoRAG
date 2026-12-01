import { isMultimodalEmbedder } from "../minsync/embedder-config.ts";
import { ffmpegAvailable, mediaIndexingEnabled } from "../minsync/media-support.ts";
import type { MinSyncEmbedderConfig } from "../minsync/types.ts";
import type { DefaultParserRegistryOptions } from "../parser/defaults.ts";

/**
 * The parser options the configuration implies, on top of what the caller set (which always wins):
 *
 * - `images`: standalone images, with a multimodal embedder or opt-in visual parsing, unless OCR is on
 *   (then kordoc owns them).
 * - `media`: standalone audio and video, only with the multimodal embedder and `ffmpeg`. They are never
 *   indexed for a text embedder, and are indexed whether or not OCR is on.
 *
 * Returns `parserOptions` itself when nothing is added.
 */
export function withAutoIncludedMedia(input: {
	readonly parserOptions?: DefaultParserRegistryOptions;
	readonly embedder?: MinSyncEmbedderConfig;
	readonly visualParseConfigured?: boolean;
	readonly ffmpeg?: () => boolean;
}): DefaultParserRegistryOptions | undefined {
	const { parserOptions, embedder } = input;
	const autoIncludeImages =
		parserOptions?.images === undefined &&
		parserOptions?.ocr?.enabled !== true &&
		(isMultimodalEmbedder(embedder) || input.visualParseConfigured === true);
	const autoIncludeMedia =
		parserOptions?.media === undefined && mediaIndexingEnabled(embedder, input.ffmpeg ?? ffmpegAvailable);
	if (!autoIncludeImages && !autoIncludeMedia) return parserOptions;
	return {
		...parserOptions,
		...(autoIncludeImages ? { images: true } : {}),
		...(autoIncludeMedia ? { media: true } : {}),
	};
}
