import {
	type DaemonLauncher,
	DEFAULT_DAEMON_MODEL,
	ensureInlDaemon,
	type InlDaemon,
	probeInlDaemon,
	resolveDefaultDaemonIdleTimeoutSeconds,
} from "./daemon.ts";
import type { Embedder, EmbedderHealth, EmbeddingIdentity, EmbedOptions, ManagedEmbedder } from "./embedder.ts";
import { createHttpEmbedder, type EmbeddingProtocol } from "./http-embedder.ts";
import type { InProcessEmbedder } from "./in-process.ts";
import type { EmbeddingPrefixes } from "./prefixes.ts";

export interface RemoteEmbedderSettings {
	readonly baseUrl: string;
	readonly model: string;
	readonly protocol: EmbeddingProtocol;
	readonly dimension?: number;
	readonly apiKeyEnv?: string;
	readonly batchSize?: number;
	readonly timeoutMs?: number;
	readonly provider?: string;
}

export interface ManagedEmbedderOptions {
	readonly remote?: RemoteEmbedderSettings;
	readonly prefixes?: EmbeddingPrefixes;
	readonly home?: string;
	readonly env?: NodeJS.ProcessEnv;
	readonly kind?: "dense" | "multimodal";
	readonly model?: string;
	readonly autoStart?: boolean;
	readonly idleTimeoutSeconds?: number;
	readonly modelIdleTimeoutSeconds?: number;
	readonly launcher?: { readonly path: string; readonly kind?: DaemonLauncher };
	readonly resolveMinSyncBinary?: () => Promise<string>;
	readonly inProcess?: () => Promise<InProcessEmbedder>;
	readonly fetchImpl?: typeof fetch;
}

const PROVIDER = "minsync";
const REMOTE_HEALTH_TIMEOUT_MS = 2_000;

function message(error: unknown): string {
	return error instanceof Error ? error.message : String(error);
}

async function probeRemote(remote: RemoteEmbedderSettings, fetchImpl: typeof fetch): Promise<EmbedderHealth> {
	const root = remote.baseUrl.replace(/\/+$/, "").replace(/\/v1$/, "");
	try {
		const response = await fetchImpl(`${root}/health`, { signal: AbortSignal.timeout(REMOTE_HEALTH_TIMEOUT_MS) });
		if (response.status >= 500) return { backend: "remote", alive: false, detail: `HTTP ${response.status}` };
		return { backend: "remote", alive: true, detail: root };
	} catch (error) {
		return { backend: "remote", alive: false, detail: message(error) };
	}
}

export function createManagedEmbedder(options: ManagedEmbedderOptions): ManagedEmbedder {
	const fetchImpl = options.fetchImpl ?? fetch;
	const wantedKind = options.kind ?? "dense";
	const wantedModel = options.model ?? DEFAULT_DAEMON_MODEL;
	const prefixes = options.prefixes;
	const prefixed = (texts: readonly string[], embedOptions: EmbedOptions | undefined): readonly string[] => {
		const prefix = embedOptions?.role === "query" ? prefixes?.query : prefixes?.passage;
		return prefix === undefined || prefix === "" ? texts : texts.map((text) => `${prefix}${text}`);
	};
	const prefixFields = prefixes === undefined ? {} : { queryPrefix: prefixes.query, passagePrefix: prefixes.passage };

	if (options.remote !== undefined) {
		const remoteSettings = options.remote;
		const remote = createHttpEmbedder({
			...remoteSettings,
			provider: remoteSettings.provider ?? remoteSettings.protocol,
			...(options.env === undefined ? {} : { env: options.env }),
			fetchImpl,
		});
		return {
			identity: () => remote.identity(),
			embed: (texts, embedOptions) => remote.embed(prefixed(texts, embedOptions)),
			health: () => probeRemote(remoteSettings, fetchImpl),
			describeEndpoint: async () => ({
				baseUrl: remoteSettings.baseUrl,
				protocol: remoteSettings.protocol,
				model: remoteSettings.model,
				dimension: remoteSettings.dimension,
				...(remoteSettings.apiKeyEnv === undefined ? {} : { apiKeyEnv: remoteSettings.apiKeyEnv }),
				...prefixFields,
				backend: "remote" as const,
			}),
			close: async () => undefined,
		};
	}

	let daemon: { readonly info: InlDaemon; readonly embedder: Embedder } | undefined;
	let inProcess: Promise<InProcessEmbedder> | undefined;
	let startingDaemon: Promise<InlDaemon> | undefined;

	const adopt = (info: InlDaemon): Embedder => {
		const embedder = createHttpEmbedder({
			protocol: "openai",
			baseUrl: info.baseUrl,
			model: info.model,
			dimension: info.dimension,
			provider: PROVIDER,
			fetchImpl,
		});
		daemon = { info, embedder };
		return embedder;
	};

	const probe = async (): Promise<InlDaemon | undefined> =>
		probeInlDaemon({
			kind: wantedKind,
			model: wantedModel,
			...(options.home === undefined ? {} : { home: options.home }),
			fetchImpl,
		});

	const startDaemon = (): Promise<InlDaemon> => {
		const modelIdleTimeoutSeconds =
			options.modelIdleTimeoutSeconds ??
			(options.idleTimeoutSeconds === undefined ? resolveDefaultDaemonIdleTimeoutSeconds() : undefined);
		startingDaemon ??= ensureInlDaemon({
			kind: wantedKind,
			model: wantedModel,
			...(options.home === undefined ? {} : { home: options.home }),
			...(options.env === undefined ? {} : { env: options.env }),
			...(options.idleTimeoutSeconds === undefined ? {} : { idleTimeoutSeconds: options.idleTimeoutSeconds }),
			...(modelIdleTimeoutSeconds === undefined ? {} : { modelIdleTimeoutSeconds }),
			...(options.launcher === undefined ? {} : { launcher: options.launcher }),
			...(options.resolveMinSyncBinary === undefined ? {} : { resolveMinSyncBinary: options.resolveMinSyncBinary }),
			fetchImpl,
		}).finally(() => {
			startingDaemon = undefined;
		});
		return startingDaemon;
	};

	const loadInProcess = (): Promise<InProcessEmbedder> => {
		const loader = options.inProcess;
		if (loader === undefined) {
			return Promise.reject(
				new Error(
					"no embedding daemon is running (`inl serve`). Start `inl serve` (install via `cargo install inl-server --locked`) or `minsync serve`, or configure a remote minSync.embedder endpoint.",
				),
			);
		}
		inProcess ??= loader();
		inProcess.catch(() => {
			inProcess = undefined;
		});
		return inProcess;
	};

	const normalized = async (source: Embedder): Promise<EmbeddingIdentity> => {
		const identity = await source.identity();
		return { provider: PROVIDER, model: identity.model, dimension: identity.dimension };
	};

	async function active(): Promise<{ readonly source: Embedder; readonly viaDaemon: boolean }> {
		const found = await probe();
		if (found !== undefined)
			return { source: daemon?.info.baseUrl === found.baseUrl ? daemon.embedder : adopt(found), viaDaemon: true };
		daemon = undefined;
		if (options.autoStart === true && options.inProcess === undefined) {
			const started = await startDaemon();
			return { source: adopt(started), viaDaemon: true };
		}
		try {
			return { source: await loadInProcess(), viaDaemon: false };
		} catch (error) {
			if (options.inProcess !== undefined) {
				throw new Error(
					`no embedding daemon is running and no in-process embedder is installed: ${message(error)}. Start \`inl serve\` (see docs/indexing/embedding-backends.md) or set minSync.embedder to a remote endpoint.`,
					{ cause: error },
				);
			}
			throw error;
		}
	}

	return {
		async identity() {
			return normalized((await active()).source);
		},
		async embed(texts, embedOptions) {
			if (texts.length === 0) return [];
			const inputs = prefixed(texts, embedOptions);
			const { source, viaDaemon } = await active();
			try {
				return await source.embed(inputs);
			} catch (error) {
				if (!viaDaemon) throw error;
				daemon = undefined;
				const next = await active();
				if (next.viaDaemon && options.autoStart !== true) throw error;
				return next.source.embed(inputs);
			}
		},
		async health() {
			const found = await probe();
			if (found !== undefined) return { backend: "daemon", alive: true, detail: found.baseUrl };
			if (options.inProcess !== undefined) {
				try {
					await loadInProcess();
					return { backend: "in-process", alive: true };
				} catch (error) {
					return { backend: "none", alive: false, detail: message(error) };
				}
			}
			return {
				backend: "none",
				alive: false,
				detail:
					"no embedding daemon is running (`inl serve` or `minsync serve`). Install `inl` (`cargo install inl-server --locked`) or `minsync`, or set minSync.embedder to a remote endpoint.",
			};
		},
		async describeEndpoint() {
			const found = await probe();
			if (found === undefined) {
				daemon = undefined;
				return undefined;
			}
			adopt(found);
			return {
				baseUrl: found.baseUrl,
				protocol: "openai" as const,
				model: found.model,
				dimension: found.dimension,
				...prefixFields,
				backend: "daemon" as const,
			};
		},
		async close() {
			const loaded = inProcess;
			inProcess = undefined;
			if (loaded !== undefined) await (await loaded.catch(() => undefined))?.close();
		},
	};
}
