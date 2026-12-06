import type { ModelRuntime } from "@earendil-works/pi-coding-agent";
import { PROVIDER_ID } from "./config.ts";
import { readDazziLoginToken } from "./credential.ts";

export const DAZZI_CATALOG_MIN_INTERVAL_MS = 10_000;

export const DAZZI_CATALOG_TIMEOUT_MS = 4_000;

export interface DazziCatalogRefreshOptions {
	readonly force?: boolean;
	readonly minIntervalMs?: number;
	readonly timeoutMs?: number;
	readonly now?: () => number;
}

type CatalogRuntime = Pick<ModelRuntime, "refresh">;

interface RefreshState {
	lastAttemptAt: number | undefined;
	inFlight: Promise<void> | undefined;
}

const states = new WeakMap<object, RefreshState>();

function stateOf(runtime: CatalogRuntime): RefreshState {
	let state = states.get(runtime);
	if (state === undefined) {
		state = { lastAttemptAt: undefined, inFlight: undefined };
		states.set(runtime, state);
	}
	return state;
}

export async function refreshDazziCatalog(
	runtime: CatalogRuntime,
	agentDir: string,
	options: DazziCatalogRefreshOptions = {},
): Promise<void> {
	if (readDazziLoginToken(agentDir) === undefined) return;

	const state = stateOf(runtime);
	if (state.inFlight !== undefined) return state.inFlight;

	const now = options.now ?? Date.now;
	const minIntervalMs = options.minIntervalMs ?? DAZZI_CATALOG_MIN_INTERVAL_MS;
	if (options.force !== true && state.lastAttemptAt !== undefined && now() - state.lastAttemptAt < minIntervalMs) {
		return;
	}
	state.lastAttemptAt = now();

	const timeoutMs = options.timeoutMs ?? DAZZI_CATALOG_TIMEOUT_MS;
	const request = (async (): Promise<void> => {
		try {
			await runtime.refresh({
				allowNetwork: true,
				providers: [PROVIDER_ID],
				force: true,
				signal: AbortSignal.timeout(timeoutMs),
			});
		} catch {}
	})();
	state.inFlight = request;
	void request.finally(() => {
		if (state.inFlight === request) state.inFlight = undefined;
	});
	return request;
}
