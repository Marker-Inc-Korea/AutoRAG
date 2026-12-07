import {
	isMultimodalEmbedder,
	isNativeEmbedderId,
	isSparseOnlyEmbedder,
	stripNativeEmbedderPrefix,
} from "../minsync/embedder-config.ts";
import { resolveMinSyncRetrieverPlan } from "../minsync/hardware.ts";
import type { MinSyncEmbedderConfig } from "../minsync/types.ts";
import { DEFAULT_DAEMON_MODEL } from "./daemon.ts";
import type { ManagedEmbedder } from "./embedder.ts";
import { createManagedEmbedder } from "./managed.ts";
import { resolveEmbeddingPrefixes } from "./prefixes.ts";
import { remoteEmbedderFromMinSync } from "./settings.ts";

export type { DaemonKind, DaemonLauncher, InlDaemon } from "./daemon.ts";
export {
	DEFAULT_DAEMON_MODEL,
	ensureInlDaemon,
	InlDaemonError,
	probeInlDaemon,
	stopInlDaemon,
} from "./daemon.ts";
export type {
	Embedder,
	EmbedderEndpoint,
	EmbedderHealth,
	EmbeddingBackend,
	EmbeddingIdentity,
	EmbedOptions,
	EmbedRole,
	ManagedEmbedder,
} from "./embedder.ts";
export { createHttpEmbedder, type EmbeddingProtocol } from "./http-embedder.ts";
export { loadNativeEmbedder, NATIVE_ADDON_PACKAGE, NativeAddonMissingError } from "./in-process.ts";
export { createManagedEmbedder, type ManagedEmbedderOptions, type RemoteEmbedderSettings } from "./managed.ts";
export { type EmbeddingPrefixes, QWEN3_QUERY_PREFIX, resolveEmbeddingPrefixes } from "./prefixes.ts";
export { remoteEmbedderFromMinSync } from "./settings.ts";

export interface EmbedderFromConfigOptions {
	readonly embedder?: MinSyncEmbedderConfig;
	readonly env?: NodeJS.ProcessEnv;
	readonly home?: string;
	readonly autoStart?: boolean;
	readonly resolveMinSyncBinary?: () => Promise<string>;
}

function localModel(embedder: MinSyncEmbedderConfig | undefined): string {
	const id = embedder?.id;
	return isNativeEmbedderId(id) ? stripNativeEmbedderPrefix(id!) : DEFAULT_DAEMON_MODEL;
}

export function createEmbedderFromConfig(options: EmbedderFromConfigOptions): ManagedEmbedder {
	const resolvedEmbedder = resolveMinSyncRetrieverPlan({
		...(options.embedder === undefined ? {} : { embedder: options.embedder }),
	}).embedder;
	if (isSparseOnlyEmbedder(resolvedEmbedder)) {
		const reason = 'dense embedding is off: minSync.embedder.id is "none" (lexical-only index)';
		return {
			identity: () => Promise.reject(new Error(reason)),
			embed: () => Promise.reject(new Error(reason)),
			health: async () => ({ backend: "none", alive: false, detail: reason }),
			describeEndpoint: async () => undefined,
			close: async () => undefined,
		};
	}
	const remote = remoteEmbedderFromMinSync(resolvedEmbedder);
	const embedder = createManagedEmbedder({
		...(remote === undefined ? {} : { remote }),
		kind: isMultimodalEmbedder(resolvedEmbedder) ? "multimodal" : "dense",
		model: localModel(resolvedEmbedder),
		prefixes: resolveEmbeddingPrefixes(resolvedEmbedder),
		...(options.home === undefined ? {} : { home: options.home }),
		...(options.env === undefined ? {} : { env: options.env }),
		...(remote === undefined ? { autoStart: options.autoStart ?? true } : {}),
		...(options.resolveMinSyncBinary === undefined ? {} : { resolveMinSyncBinary: options.resolveMinSyncBinary }),
	});
	created.add(embedder);
	return embedder;
}

const created = new Set<ManagedEmbedder>();

export async function releaseEmbedders(): Promise<void> {
	const embedders = [...created];
	created.clear();
	await Promise.allSettled(embedders.map((embedder) => embedder.close()));
}
