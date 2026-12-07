import type { RetrievalResult } from "../retrieval/types.ts";

export interface MediaWindowSpan {
	readonly startSec: number;
	readonly endSec: number;
}

export function parseMediaWindowHeading(heading: string | undefined): MediaWindowSpan | undefined {
	if (heading === undefined) return undefined;
	const match = /#t=(\d+(?:\.\d+)?),(\d+(?:\.\d+)?)$/u.exec(heading);
	if (match === null) return undefined;
	const startSec = Number(match[1]);
	const endSec = Number(match[2]);
	return endSec > startSec ? { startSec, endSec } : undefined;
}

export function formatMediaTimestamp(seconds: number): string {
	const whole = Math.max(0, Math.floor(seconds));
	const hours = Math.floor(whole / 3600);
	const minutes = Math.floor((whole % 3600) / 60);
	const secs = whole % 60;
	const pad = (value: number): string => String(value).padStart(2, "0");
	return hours > 0 ? `${hours}:${pad(minutes)}:${pad(secs)}` : `${minutes}:${pad(secs)}`;
}

export function describeMediaHit(kind: "audio" | "video", fileName: string, span?: MediaWindowSpan): string {
	const label = kind === "audio" ? "Audio" : "Video";
	if (span === undefined)
		return `${label} file: ${fileName} (direct multimodal ${kind} embedding match — open the file)`;
	return `${label} file: ${fileName}, ${formatMediaTimestamp(span.startSec)}–${formatMediaTimestamp(span.endSec)} (direct multimodal ${kind} embedding match — open the file at this time range)`;
}

export function isProselessDirectHit(result: RetrievalResult): boolean {
	const metadata = result.metadata;
	if (metadata?.mirrorKind === "media") return true;
	return metadata?.mirrorKind === "image" && metadata.hasVisualComplement !== true;
}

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
