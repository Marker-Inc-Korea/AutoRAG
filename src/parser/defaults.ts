import { join } from "node:path";
import { DEFAULT_LANGUAGES, type LanguageTag } from "../language.ts";
import { AudioTranscriptionParser, type AudioTranscriptionParserOptions } from "./audio-transcribe.ts";
import { CsvParser } from "./csv.ts";
import { EmlParser } from "./eml.ts";
import { ImageMetadataParser } from "./image-metadata.ts";
import { KordocParser, type KordocParserOptions } from "./kordoc.ts";
import { MediaMetadataParser } from "./media-metadata.ts";
import { BUILTIN_OCR_LANGUAGES, createTesseractOcrProvider, type OcrOptions } from "./ocr-engines.ts";
import { PptxParser } from "./office.ts";
import { PlainTextParser } from "./plain-text.ts";
import { ParserRegistry } from "./registry.ts";
import { SpreadsheetParser } from "./spreadsheet.ts";

export interface DefaultParserRegistryOptions {
	readonly ocr?: OcrOptions;
	readonly kordoc?: KordocParserOptions;
	/**
	 * Opt-in standalone image indexing (`.png`, `.jpg`, `.jpeg`, `.webp`) without eager Stage-1 OCR.
	 * When true (and `ocr.enabled` is not true), {@link ImageMetadataParser} claims standalone images so
	 * they enter the parsed mirror for multimodal pixel embedding and/or Stage-2 VLM/OCR enrichment.
	 */
	readonly images?: boolean;
	/**
	 * Opt-in standalone audio and video indexing (`.mp3 .m4a .wav .flac .ogg .opus .aac`, `.mp4 .m4v .mov .mkv .webm`).
	 * When true, {@link MediaMetadataParser} claims them so they enter the parsed mirror; with a multimodal
	 * embedder MinSync then embeds time windows of the staged originals. Independent of `ocr`.
	 */
	readonly media?: boolean;
	/** Opt-in audio/video transcription indexing with local VAD preprocessing. */
	readonly audio?: AudioTranscriptionParserOptions;
	/** Global document languages; selects the OCR engine when OCR is enabled. */
	readonly languages?: readonly LanguageTag[];
	/**
	 * Hard per-file parse deadline in milliseconds (default 120000). kordoc, spreadsheet, csv, pptx and eml parse in a worker
	 * thread during a refresh; a parse still running at the deadline has its worker terminated and the file
	 * is skipped as `parser-failed`. A synchronous spin cannot be interrupted any other way.
	 */
	readonly fileTimeoutMs?: number;
	/** V8 old-generation heap limit in MB for the parse worker. An out-of-memory parse becomes a `parser-failed` skip. */
	readonly maxHeapMb?: number;
}

/** Workspace-relative directory for Tesseract traineddata, so models never land in the process working directory. */
export function tesseractCachePathFor(workspacePath: string): string {
	return join(workspacePath, ".autorag", "models", "tessdata");
}

/**
 * Merges the globally configured document languages into registry options.
 * An explicit `parserOptions.languages` wins over the global setting. When a
 * workspace is known, Tesseract's model cache is pinned under it unless the
 * caller set `ocr.cachePath`.
 */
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

/**
 * `ocr.enabled` is the single opt-in. Off: image files are not parsed and
 * scanned pages are left unrecognized; kordoc gets an explicit `ocr: false`,
 * because omitting it lets kordoc auto-OCR whenever its built-in model is
 * already cached. On: kordoc owns both, and the configured languages pick the
 * engine. kordoc's built-in PP-OCRv5 model is used only when every language is
 * one it reads reliably; otherwise Tesseract is injected as kordoc's OCR
 * provider. An explicit `kordoc.ocr` always wins.
 */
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
		new KordocParser(kordocOptions),
		new SpreadsheetParser(),
		new CsvParser(),
		new PptxParser(),
		new EmlParser(),
		...(!ocrEnabled && options.images === true ? [new ImageMetadataParser()] : []),
		...(audioParser !== undefined ? [audioParser] : []),
		...(options.media === true && !audioCoversAllMedia ? [new MediaMetadataParser()] : []),
	];
	return new ParserRegistry(parsers);
}
