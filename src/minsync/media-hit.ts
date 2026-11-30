import type { RetrievalResult } from "../retrieval/types.ts";

/** A span of an audio or video file, in seconds. */
export interface MediaWindowSpan {
	readonly startSec: number;
	readonly endSec: number;
}

/**
 * The time window MinSync stored for an audio or video row: its `heading_path` is
 * `path#t=START,END` (seconds, the W3C media fragment form). `undefined` for anything else,
 * including an older MinSync that does not name windows.
 */
export function parseMediaWindowHeading(heading: string | undefined): MediaWindowSpan | undefined {
	if (heading === undefined) return undefined;
	const match = /#t=(\d+(?:\.\d+)?),(\d+(?:\.\d+)?)$/u.exec(heading);
	if (match === null) return undefined;
	const startSec = Number(match[1]);
	const endSec = Number(match[2]);
	return endSec > startSec ? { startSec, endSec } : undefined;
}

/** `m:ss`, or `h:mm:ss` from an hour on. */
export function formatMediaTimestamp(seconds: number): string {
	const whole = Math.max(0, Math.floor(seconds));
	const hours = Math.floor(whole / 3600);
	const minutes = Math.floor((whole % 3600) / 60);
	const secs = whole % 60;
	const pad = (value: number): string => String(value).padStart(2, "0");
	return hours > 0 ? `${hours}:${pad(minutes)}:${pad(secs)}` : `${minutes}:${pad(secs)}`;
}

/** What a media hit says in place of prose: the file, where in it, and how it matched. */
export function describeMediaHit(kind: "audio" | "video", fileName: string, span?: MediaWindowSpan): string {
	const label = kind === "audio" ? "Audio" : "Video";
	if (span === undefined)
		return `${label} file: ${fileName} (direct multimodal ${kind} embedding match — open the file)`;
	return `${label} file: ${fileName}, ${formatMediaTimestamp(span.startSec)}–${formatMediaTimestamp(span.endSec)} (direct multimodal ${kind} embedding match — open the file at this time range)`;
}

/**
 * A hit with no prose for a text-only reranker to score: a direct image match with no visual mirror
 * to describe it, or any audio or video window.
 */
export function isProselessDirectHit(result: RetrievalResult): boolean {
	const metadata = result.metadata;
	if (metadata?.mirrorKind === "media") return true;
	return metadata?.mirrorKind === "image" && metadata.hasVisualComplement !== true;
}

/**
 * Rerank what has prose and keep every hit that text search cannot judge. A direct image match without a
 * visual mirror, and every audio or video window, were found by the dense channel alone: their text is a
 * pointer to the file, so a text reranker would score the pointer and cut the hit. They are never cut: they
 * follow the reranked list in retrieval order, and the cut applies to the text candidates only. With no text
 * candidate at all the reranker is not called.
 */
export async function keepDirectHitsAfterRerank(
	candidates: readonly RetrievalResult[],
	rerank: (textCandidates: RetrievalResult[]) => Promise<RetrievalResult[]>,
): Promise<RetrievalResult[]> {
	const direct: RetrievalResult[] = [];
	const text: RetrievalResult[] = [];
	for (const candidate of candidates) (isProselessDirectHit(candidate) ? direct : text).push(candidate);
	if (text.length === 0) return direct;
	const reranked = await rerank(text);
	return direct.length === 0 ? reranked : [...reranked, ...direct];
}
