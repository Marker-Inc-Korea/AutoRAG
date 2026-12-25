import type { ExtensionAPI, ExtensionFactory } from "@earendil-works/pi-coding-agent";

export interface LatePrefetchBlock {
	readonly sourceLabel: string;
	readonly text: string;
}

export class ProgressivePrefetchQueue {
	private pending: LatePrefetchBlock[] = [];

	enqueue(sourceLabel: string, text: string): void {
		const trimmed = text.trim();
		if (trimmed.length === 0) return;
		this.pending.push({ sourceLabel, text: trimmed });
	}

	hasPending(): boolean {
		return this.pending.length > 0;
	}

	drain(): LatePrefetchBlock[] {
		if (this.pending.length === 0) return [];
		const items = this.pending;
		this.pending = [];
		return items;
	}
}

export function formatLatePrefetchBlocks(blocks: readonly LatePrefetchBlock[]): string {
	const sections = blocks.map(
		(block) => `[Additional retrieval evidence arrived from ${block.sourceLabel}]\n${block.text}`,
	);
	return `\n\n---\n${sections.join("\n\n")}`;
}

export function createProgressivePrefetchExtension(
	getQueue: () => ProgressivePrefetchQueue | undefined,
): ExtensionFactory {
	return (pi: ExtensionAPI) => {
		pi.on("tool_result", async (event) => {
			const queue = getQueue();
			if (queue === undefined || !queue.hasPending()) return;
			const blocks = queue.drain();
			if (blocks.length === 0) return;
			return {
				content: [...event.content, { type: "text" as const, text: formatLatePrefetchBlocks(blocks) }],
			};
		});
	};
}
