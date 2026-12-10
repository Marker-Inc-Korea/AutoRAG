import type { RetrievalResult } from "../../retrieval/types.ts";
import type { Excerpt } from "../types.ts";
import { METADATA_VIEW_ID } from "./excerpts.ts";

export interface ChunkHit {
	readonly chunkId: string;
	readonly rank: number;
	readonly score: number;
	readonly content: string;
}

export function chunkHit(result: RetrievalResult, rank: number): ChunkHit {
	return { chunkId: result.id, rank, score: result.score, content: result.content };
}

function normalize(text: string): string {
	return text
		.replace(/^#+\s*/gm, "")
		.replace(/\s+/g, " ")
		.trim();
}

export function hitMatchesExcerpt(hit: ChunkHit, excerpt: Excerpt, probeChars: number): boolean {
	if (excerpt.location.viewId === METADATA_VIEW_ID) return false;
	const chunk = normalize(hit.content);
	const text = normalize(excerpt.text);
	if (chunk.length === 0 || text.length === 0) return false;
	return text.includes(chunk.slice(0, probeChars)) || chunk.includes(text.slice(0, probeChars));
}

export function excerptsForHits(
	hits: readonly ChunkHit[],
	excerpts: readonly Excerpt[],
	probeChars: number,
): Excerpt[] {
	return excerpts.filter((excerpt) => hits.some((hit) => hitMatchesExcerpt(hit, excerpt, probeChars)));
}
