import { describe, expect, it } from "vitest";
import { deriveResultsFromAnswer } from "../../src/agent/answer-citations.ts";
import { CitationNumbers } from "../../src/agent/citation-numbers.ts";
import { EvidenceLedger } from "../../src/agent/evidence-ledger.ts";
import { withAutoIncludedMedia } from "../../src/agent/parser-auto-options.ts";
import { isProselessDirectHit } from "../../src/minsync/media-hit.ts";
import { mediaIndexingEnabled } from "../../src/minsync/media-support.ts";
import type { RetrievalResult } from "../../src/retrieval/types.ts";

const MULTIMODAL = { id: "native-multimodal:google/embeddinggemma-2" };
const yes = (): boolean => true;
const no = (): boolean => false;

describe("which files an embedder gets to index", () => {
	it("audio and video are indexed only with the multimodal embedder, running on this machine, and ffmpeg", () => {
		expect(mediaIndexingEnabled(MULTIMODAL, yes)).toBe(true);
		expect(mediaIndexingEnabled(MULTIMODAL, no)).toBe(false);
		expect(mediaIndexingEnabled({ id: "native:Qwen/Qwen3-Embedding-0.6B" }, yes)).toBe(false);
		expect(mediaIndexingEnabled({ id: "native:google/embeddinggemma-2" }, yes)).toBe(false);
		expect(mediaIndexingEnabled(undefined, yes)).toBe(false);
		// An id with a server behind it is a remote embedder, not the local multimodal engine.
		expect(mediaIndexingEnabled({ ...MULTIMODAL, baseUrl: "https://example.test/v1" }, yes)).toBe(false);
	});

	it("turns media on by itself under that embedder, and images as they always were", () => {
		expect(withAutoIncludedMedia({ embedder: MULTIMODAL, ffmpeg: yes })).toEqual({ images: true, media: true });
		// No ffmpeg: images still follow the embedder; audio and video wait for it.
		expect(withAutoIncludedMedia({ embedder: MULTIMODAL, ffmpeg: no })).toEqual({ images: true });
		// A text embedder indexes neither.
		expect(
			withAutoIncludedMedia({ embedder: { id: "native:Qwen/Qwen3-Embedding-0.6B" }, ffmpeg: yes }),
		).toBeUndefined();
		expect(withAutoIncludedMedia({ embedder: undefined, ffmpeg: yes })).toBeUndefined();
	});

	it("keeps what the caller set, and media does not depend on OCR", () => {
		expect(withAutoIncludedMedia({ parserOptions: { media: false }, embedder: MULTIMODAL, ffmpeg: yes })).toEqual({
			media: false,
			images: true,
		});
		expect(withAutoIncludedMedia({ parserOptions: { images: false }, embedder: MULTIMODAL, ffmpeg: yes })).toEqual({
			images: false,
			media: true,
		});
		expect(
			withAutoIncludedMedia({ parserOptions: { ocr: { enabled: true } }, embedder: MULTIMODAL, ffmpeg: yes }),
		).toEqual({ ocr: { enabled: true }, media: true });
		// Visual parsing alone still brings standalone images, as before, and never audio or video.
		expect(withAutoIncludedMedia({ embedder: undefined, visualParseConfigured: true, ffmpeg: yes })).toEqual({
			images: true,
		});
	});
});

describe("hits that carry no prose", () => {
	const result = (metadata: Record<string, unknown>): RetrievalResult => ({
		id: "x",
		content: "c",
		source: "/a",
		score: 1,
		metadata,
	});

	it("are direct image hits without a visual mirror, and every audio or video window", () => {
		expect(isProselessDirectHit(result({ mirrorKind: "image" }))).toBe(true);
		expect(isProselessDirectHit(result({ mirrorKind: "image", hasVisualComplement: true }))).toBe(false);
		expect(isProselessDirectHit(result({ mirrorKind: "media", mediaKind: "audio" }))).toBe(true);
		expect(isProselessDirectHit(result({ mirrorKind: "media", mediaKind: "video" }))).toBe(true);
		expect(isProselessDirectHit(result({ mirrorKind: "visual" }))).toBe(false);
		expect(isProselessDirectHit(result({}))).toBe(false);
	});
});

describe("evidence ledger and answer citations carry media time windows", () => {
	it("preserves startSec, endSec and mediaKind from retrieval result to cited evidence", () => {
		const ledger = new EvidenceLedger();
		const id = ledger.registerResult("search_minsync", {
			id: "minsync:/talks/kickoff.mp3:win1",
			source: "/talks/kickoff.mp3",
			content:
				"Audio file: kickoff.mp3, 0:25–0:55 (direct multimodal audio embedding match — open the file at this time range)",
			score: 0.85,
			metadata: { mirrorKind: "media", mediaKind: "audio", startSec: 25, endSec: 55, method: "minsync" },
		});
		const { details } = deriveResultsFromAnswer(`The budget is discussed in kickoff.mp3 [${id}].`, ledger, {
			allowLocalFiles: false,
			numbers: new CitationNumbers(),
		});
		expect(details.results).toHaveLength(1);
		expect(details.results[0]!.evidence[0]).toMatchObject({ mediaKind: "audio", startSec: 25, endSec: 55 });
	});
});
