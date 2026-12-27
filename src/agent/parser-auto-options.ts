import { isMultimodalEmbedder } from "../minsync/embedder-config.ts";
import { ffmpegAvailable, mediaIndexingEnabled } from "../minsync/media-support.ts";
import type { MinSyncEmbedderConfig } from "../minsync/types.ts";
import type { DefaultParserRegistryOptions } from "../parser/defaults.ts";

export function withAutoIncludedMedia(input: {
	readonly parserOptions?: DefaultParserRegistryOptions;
	readonly embedder?: MinSyncEmbedderConfig;
	readonly visualParseConfigured?: boolean;
	readonly audioParseConfigured?: boolean;
	readonly ffmpeg?: () => boolean;
}): DefaultParserRegistryOptions | undefined {
	const { parserOptions, embedder } = input;
	const autoIncludeImages =
		parserOptions?.images === undefined &&
		parserOptions?.ocr?.enabled !== true &&
		(isMultimodalEmbedder(embedder) || input.visualParseConfigured === true);
	const autoIncludeMedia =
		parserOptions?.media === undefined &&
		(mediaIndexingEnabled(embedder, input.ffmpeg ?? ffmpegAvailable) || input.audioParseConfigured === true);
	if (!autoIncludeImages && !autoIncludeMedia) return parserOptions;
	return {
		...parserOptions,
		...(autoIncludeImages ? { images: true } : {}),
		...(autoIncludeMedia ? { media: true } : {}),
	};
}
