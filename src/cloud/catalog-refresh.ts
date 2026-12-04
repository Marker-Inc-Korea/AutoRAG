/**
 * Keeps the hosted plan's model list the server's, the way Pi keeps its own providers' lists.
 *
 * The runtimes AutoRAG opens for model resolution and `autorag models` are offline
 * (`allowModelNetwork: false`) and read the catalog snapshot the last `/login` or `/model` refresh
 * persisted. A model the server adds later is then unknown to a signed-in user until they sign in
 * again. This asks the server for the list instead, bounded and throttled, and leaves the snapshot
 * in place whenever it cannot be reached.
 */

import type { ModelRuntime } from "@earendil-works/pi-coding-agent";
import { PROVIDER_ID } from "./config.ts";
import { readDazziLoginToken } from "./credential.ts";

/** Requests closer together than this on one runtime are skipped. */
export const DAZZI_CATALOG_MIN_INTERVAL_MS = 10_000;

/** The longest a caller waits for the server before it carries on with the snapshot. */
export const DAZZI_CATALOG_TIMEOUT_MS = 4_000;

export interface DazziCatalogRefreshOptions {
	/** Ask even inside the throttle window. */
	readonly force?: boolean;
	/** Minimum gap between two requests on one runtime. @default 10000 */
	readonly minIntervalMs?: number;
	/** Wait limit per request. @default 4000 */
	readonly timeoutMs?: number;
	/** Clock, injectable for tests. */
	readonly now?: () => number;
}

/** The one call this module makes on Pi's runtime. */
type CatalogRuntime = Pick<ModelRuntime, "refresh">;

interface RefreshState {
	lastAttemptAt: number | undefined;
	inFlight: Promise<void> | undefined;
}

/**
 * Per runtime, not per directory: a runtime holds its catalog in memory, so a refresh of one
 * runtime must not make another skip its own.
 */
const states = new WeakMap<object, RefreshState>();

function stateOf(runtime: CatalogRuntime): RefreshState {
	let state = states.get(runtime);
	if (state === undefined) {
		state = { lastAttemptAt: undefined, inFlight: undefined };
		states.set(runtime, state);
	}
	return state;
}

/**
 * Fetch the signed-in account's model catalog into `runtime` and persist it.
 *
 * Nothing is asked when signed out, when stored credentials are switched off, or inside the throttle
 * window. When the server cannot be reached, answers late, or rejects the key, the runtime keeps the
 * snapshot it already holds. Never throws and never waits longer than the timeout.
 */
export async function refreshDazziCatalog(
	runtime: CatalogRuntime,
	agentDir: string,
	options: DazziCatalogRefreshOptions = {},
): Promise<void> {
	// Signed out makes no network call.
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
		} catch {
			// A failed refresh keeps the persisted snapshot; callers list that.
		}
	})();
	state.inFlight = request;
	// `request` never rejects, so this always runs and the next caller starts clean.
	void request.finally(() => {
		if (state.inFlight === request) state.inFlight = undefined;
	});
	return request;
}
