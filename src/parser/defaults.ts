import { join } from "node:path";
import { DEFAULT_LANGUAGES, type LanguageTag } from "../language.ts";
import { AudioTranscriptionParser, type AudioTranscriptionParserOptions } from "./audio-transcribe.ts";
import { CsvParser } from "./csv.ts";
import { EmlParser } from "./eml.ts";
import { HtmlParser } from "./html.ts";
import { IcsParser } from "./ics.ts";
import { ImageMetadataParser } from "./image-metadata.ts";
import { KordocParser, type KordocParserOptions } from "./kordoc.ts";
import { MediaMetadataParser } from "./media-metadata.ts";
import { BUILTIN_OCR_LANGUAGES, createTesseractOcrProvider, type OcrOptions } from "./ocr-engines.ts";
import { PptxParser } from "./office.ts";
import { PlainTextParser } from "./plain-text.ts";
import { ParserRegistry } from "./registry.ts";
import { SpreadsheetParser } from "./spreadsheet.ts";
import { SqliteParser } from "./sqlite.ts";
import { IpynbParser, StructuredTextParser } from "./structured-text.ts";

export interface DefaultParserRegistryOptions {
	readonly ocr?: OcrOptions;
	readonly kordoc?: KordocParserOptions;
	readonly images?: boolean;
	readonly media?: boolean;
	readonly audio?: AudioTranscriptionParserOptions;
	readonly languages?: readonly LanguageTag[];
	readonly fileTimeoutMs?: number;
	readonly maxHeapMb?: number;
}

export function tesseractCachePathFor(workspacePath: string): string {
	return join(workspacePath, ".autorag", "models", "tessdata");
}

export function resolveParserOptions(
	parserOptions: DefaultParserRegistryOptions | undefined,
	languages: readonly LanguageTag[],
	workspacePath?: string,
): DefaultParserRegistryOptions {
	const resolved = { ...parserOptions, languages: parserOptions?.languages ?? languages };
	if (workspacePath === undefined || parserOptions?.ocr === undefined || parserOptions.ocr.cachePath !== undefined) {
		return resolved;
	}
	return { ...resolved, ocr: { ...parserOptions.ocr, cachePath: tesseractCachePathFor(workspacePath) } };
}

export function createDefaultParserRegistry(options: DefaultParserRegistryOptions = {}): ParserRegistry {
	const languages = options.languages ?? DEFAULT_LANGUAGES;
	const ocrEnabled = options.ocr?.enabled === true;
	const builtinCovers = languages.every((language) => BUILTIN_OCR_LANGUAGES.has(language));
	const kordocOptions: KordocParserOptions = {
		...options.kordoc,
		images: ocrEnabled,
		...(options.kordoc?.ocr === undefined
			? {
					ocr: !ocrEnabled
						? false
						: builtinCovers
							? true
							: createTesseractOcrProvider({
									languages,
									timeoutMs: options.ocr?.timeoutMs,
									cachePath: options.ocr?.cachePath,
								}),
				}
			: {}),
	};

	const audioParser = options.audio !== undefined ? new AudioTranscriptionParser(options.audio) : undefined;
	const audioCoversAllMedia = audioParser !== undefined && options.audio?.includeVideo !== false;
	const parsers = [
		new PlainTextParser(),
		new IcsParser(),
		new StructuredTextParser(),
		new IpynbParser(),
		new KordocParser(kordocOptions),
		new SpreadsheetParser(),
		new CsvParser(),
		new SqliteParser(),
		new PptxParser(),
		new EmlParser(),
		new HtmlParser(),
		...(!ocrEnabled && options.images === true ? [new ImageMetadataParser()] : []),
		...(audioParser !== undefined ? [audioParser] : []),
		...(options.media === true && !audioCoversAllMedia ? [new MediaMetadataParser()] : []),
	];
	return new ParserRegistry(parsers);
}
