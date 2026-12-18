import type {
	RetrievalMethod,
	RetrievalMethodDescriptor,
	RetrievalOptions,
	RetrievalResult,
} from "../retrieval/types.ts";
import { resolveHtMemBinary } from "./binary.ts";
import { searchHtMemBundle } from "./client.ts";
import { checkHtMemVectorDbPrereq, resolveHtMemBundlePath, validateHtMemBundle } from "./manager.ts";
import type { HtMemDevice } from "./types.ts";

export interface HtMemRetrievalMethodOptions {
	readonly workspacePath: string;
	readonly embedderId?: string;
	readonly bundlePath?: string;
	readonly binaryPath?: string;
	readonly device?: HtMemDevice;
	readonly beams?: string;
	readonly timeoutMs?: number;
	readonly resolveContent?: (docId: string) => string | undefined;
	readonly env?: NodeJS.ProcessEnv;
}

export class HtMemRetrievalMethod implements RetrievalMethod {
	private readonly options: HtMemRetrievalMethodOptions;

	constructor(options: HtMemRetrievalMethodOptions) {
		this.options = options;
	}

	describe(): RetrievalMethodDescriptor {
		return {
			name: "htmem",
			type: "vector",
			description: "HT-MEM query-adapted hierarchical tree retrieval over frozen MinSync vector keys",
			status: "active",
			capabilities: ["vector", "query-adaptation", "zero-reembed"],
		};
	}

	async retrieve(query: string, options: RetrievalOptions): Promise<RetrievalResult[]> {
		const prereq = checkHtMemVectorDbPrereq({
			workspacePath: this.options.workspacePath,
			embedderId: this.options.embedderId,
		});
		if (!prereq.ok) {
			throw new Error(prereq.reason ?? "HT-MEM requires an initialized MinSync vector index");
		}
		const bundlePath = resolveHtMemBundlePath(this.options.workspacePath, this.options.bundlePath);
		const validation = validateHtMemBundle(bundlePath);
		if (!validation.ok) {
			throw new Error(validation.reason ?? `Invalid HT-MEM bundle at ${bundlePath}`);
		}
		const binaryPath = resolveHtMemBinary({
			workspacePath: this.options.workspacePath,
			binaryPath: this.options.binaryPath,
			env: this.options.env,
		});
		const response = await searchHtMemBundle({
			binaryPath,
			bundlePath,
			query,
			topK: options.topK ?? 10,
			device: this.options.device ?? "auto",
			beams: this.options.beams,
			timeoutMs: this.options.timeoutMs,
			signal: options.signal,
		});
		return response.hits.map((hit, index) => ({
			id: hit.doc_id,
			source: hit.doc_id,
			content: this.options.resolveContent?.(hit.doc_id) ?? hit.doc_id,
			score: hit.score,
			metadata: {
				method: "htmem",
				rank: index + 1,
				activePct: response.active_pct,
				latencyMs: response.latency_ms,
				device: response.device,
				...(hit.doc_index !== undefined ? { docIndex: hit.doc_index } : {}),
			},
		}));
	}
}
