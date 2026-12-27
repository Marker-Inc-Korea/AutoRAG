export interface ReleasableEmbedder {
	close(): Promise<void>;
}

const registeredEmbedders = new Set<ReleasableEmbedder>();

export function registerEmbedder(embedder: ReleasableEmbedder): void {
	registeredEmbedders.add(embedder);
}

export async function releaseEmbedders(): Promise<void> {
	const embedders = [...registeredEmbedders];
	registeredEmbedders.clear();
	await Promise.allSettled(embedders.map((embedder) => embedder.close()));
}
