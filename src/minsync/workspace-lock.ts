import { addAbortListener } from "node:events";
import { existsSync, realpathSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { abortReason } from "../process/abort-reason.ts";
import type { MinSyncQueryMode } from "./client.ts";
import {
	configuredEmbedderId,
	configuredSparseId,
	DEFAULT_MINSYNC_EMBEDDER_ID,
	DEFAULT_MINSYNC_SPARSE_ID,
} from "./embedder-config.ts";
import { evaluateMinSyncHardwareTier, probeMinSyncHardware } from "./hardware.ts";

const workspaceSyncTails = new Map<string, Promise<void>>();
const runningWorkspaceQueries = new Map<string, Set<Promise<unknown>>>();
const startingSyncs = new Set<string>();
const workspaceSyncInFlight = new Map<string, number>();
const workspaceFirstSyncInFlight = new Map<string, number>();
const workspaceBuiltSyncInFlight = new Map<string, number>();

const MAX_CONCURRENT_QUERIES = 4;
const MAX_WORKSPACE_QUERIES = 2;
const MAX_MODEL_QUERIES = 2;
const READINESS_RECHECK_MS = 100;
type LocalQueryModel = "dense" | "sparse" | "exclusive";

interface PendingQuery {
	readonly workspace: string;
	readonly duringFirstSync: boolean;
	readonly mode: MinSyncQueryMode;
	readonly recheckSyncRefusal: boolean;
	refuse(): void;
	start(localModel: LocalQueryModel | undefined): void;
}

const waitingQueries = new Set<PendingQuery>();
const activeLocalModels = new Set<LocalQueryModel>();
let activeQueries = 0;
let activeModelQueries = 0;
let dispatchScheduled = false;
let readinessTimer: ReturnType<typeof setTimeout> | undefined;

function workspaceKey(workspacePath: string): string {
	const suffix: string[] = [];
	let path = workspacePath;
	for (;;) {
		try {
			return join(realpathSync.native(path), ...suffix.reverse());
		} catch (error) {
			const parent = dirname(path);
			if ((error as NodeJS.ErrnoException).code !== "ENOENT" || parent === path) return resolve(workspacePath);
			suffix.push(basename(path));
			path = parent;
		}
	}
}

function queueSync<T>(workspacePath: string, run: () => Promise<T>): Promise<T> {
	const previous = workspaceSyncTails.get(workspacePath) ?? Promise.resolve();
	const result = previous.then(run);
	const tail = result.then(
		() => undefined,
		() => undefined,
	);
	workspaceSyncTails.set(workspacePath, tail);
	void tail.then(() => {
		if (workspaceSyncTails.get(workspacePath) === tail) workspaceSyncTails.delete(workspacePath);
	});
	return result;
}

function localQueryModel(workspace: string, mode: MinSyncQueryMode): LocalQueryModel | undefined {
	if (mode === "bm25") return undefined;
	if (mode === "hybrid" || workspaceSyncInFlight.has(workspace)) return "exclusive";
	try {
		const dense = mode === "vector";
		const id = dense ? configuredEmbedderId(workspace) : configuredSparseId(workspace);
		if (id?.startsWith("tei:") || (dense && id?.startsWith("openai:"))) return undefined;
		if (
			id === (dense ? DEFAULT_MINSYNC_EMBEDDER_ID : DEFAULT_MINSYNC_SPARSE_ID) &&
			evaluateMinSyncHardwareTier(probeMinSyncHardware({})).tier === "full"
		) {
			return dense ? "dense" : "sparse";
		}
	} catch {
		return "exclusive";
	}
	return "exclusive";
}

function canRunModel(model: LocalQueryModel | undefined): boolean {
	if (model === undefined) return true;
	if (model === "exclusive") return activeLocalModels.size === 0;
	return !activeLocalModels.has("exclusive") && !activeLocalModels.has(model);
}

function dispatchQueries(): void {
	clearTimeout(readinessTimer);
	readinessTimer = undefined;
	if (dispatchScheduled || waitingQueries.size === 0) return;
	dispatchScheduled = true;
	queueMicrotask(() => {
		dispatchScheduled = false;
		let waitingForIndex = false;
		let waitingForExclusiveModel = false;
		for (const query of waitingQueries) {
			if (activeQueries >= MAX_CONCURRENT_QUERIES) break;
			if (startingSyncs.has(query.workspace)) continue;
			const workspaceHasCapacity = (runningWorkspaceQueries.get(query.workspace)?.size ?? 0) < MAX_WORKSPACE_QUERIES;
			const state = readState(query.workspace, query.duringFirstSync);
			if (state !== "readable") {
				if (query.recheckSyncRefusal) {
					waitingQueries.delete(query);
					query.refuse();
				} else if (state === "waiting-for-index" && workspaceHasCapacity) {
					waitingForIndex = true;
				}
				continue;
			}
			if (!workspaceHasCapacity || (query.mode !== "bm25" && activeModelQueries >= MAX_MODEL_QUERIES)) continue;
			const localModel = localQueryModel(query.workspace, query.mode);
			if (waitingForExclusiveModel && localModel !== undefined) continue;
			if (!canRunModel(localModel)) {
				waitingForExclusiveModel = localModel === "exclusive";
				continue;
			}
			waitingQueries.delete(query);
			query.start(localModel);
		}
		if (waitingForIndex && activeQueries < MAX_CONCURRENT_QUERIES && !dispatchScheduled) {
			readinessTimer = setTimeout(dispatchQueries, READINESS_RECHECK_MS).unref();
		}
	});
}

function bump(counts: Map<string, number>, workspacePath: string, by: 1 | -1): void {
	const next = (counts.get(workspacePath) ?? 0) + by;
	if (next <= 0) counts.delete(workspacePath);
	else counts.set(workspacePath, next);
}

const workspaceSessionSyncs = new Map<string, number>();
const workspaceForeignStarts = new Map<string, number>();
const workspaceOpenSession = new Map<string, FirstBuildSession>();
const sessionMarks = new WeakMap<FirstBuildSession, number>();

export interface FirstBuildSession {
	readonly workspacePath: string;
	isOpen(): boolean;
	end(): void;
}

export function beginFirstBuild(workspacePath: string): FirstBuildSession | undefined {
	workspacePath = workspaceKey(workspacePath);
	if (workspaceOpenSession.has(workspacePath) || (workspaceSyncInFlight.get(workspacePath) ?? 0) > 0) return undefined;
	if (!startsAsCleanFirstSync(workspacePath)) return undefined;
	let open = true;
	const session: FirstBuildSession = {
		workspacePath,
		isOpen: () => open,
		end: () => {
			if (!open) return;
			open = false;
			if (workspaceOpenSession.get(workspacePath) === session) workspaceOpenSession.delete(workspacePath);
		},
	};
	workspaceOpenSession.set(workspacePath, session);
	sessionMarks.set(session, workspaceForeignStarts.get(workspacePath) ?? 0);
	return session;
}

function startsAsCleanFirstSync(workspacePath: string): boolean {
	const state = join(workspacePath, ".minsync");
	return !["cursor.json", "txn.json", "progress.jsonl"].some((name) => existsSync(join(state, name)));
}

function indexIsReadable(workspacePath: string, firstSyncReadable: boolean): boolean {
	const state = join(workspacePath, ".minsync");
	if (existsSync(join(state, "cursor.json"))) return true;
	return firstSyncReadable && existsSync(join(state, "txn.json"));
}

function hasCursor(workspacePath: string): boolean {
	return existsSync(join(workspacePath, ".minsync", "cursor.json"));
}

function refusal(workspacePath: string): Error {
	return new Error(`another sync is in progress (${workspacePath})`);
}

export function runWorkspaceSync<T>(
	workspacePath: string,
	run: () => Promise<T>,
	options: { readonly session?: FirstBuildSession } = {},
): Promise<T> {
	workspacePath = workspaceKey(workspacePath);
	const session = options.session;
	let owned = session !== undefined && workspaceKey(session.workspacePath) === workspacePath && session.isOpen();
	let built = !owned && hasCursor(workspacePath);
	bump(workspaceSyncInFlight, workspacePath, 1);
	if (owned) bump(workspaceSessionSyncs, workspacePath, 1);
	if (built) bump(workspaceBuiltSyncInFlight, workspacePath, 1);
	return queueSync(workspacePath, async () => {
		startingSyncs.add(workspacePath);
		let clean = false;
		try {
			await Promise.allSettled(runningWorkspaceQueries.get(workspacePath) ?? []);
			if (owned && session !== undefined) {
				const foreign = (workspaceForeignStarts.get(workspacePath) ?? 0) !== (sessionMarks.get(session) ?? 0);
				if (foreign || !session.isOpen()) {
					session.end();
					owned = false;
					bump(workspaceSessionSyncs, workspacePath, -1);
				}
			}
			if (!owned) workspaceForeignStarts.set(workspacePath, (workspaceForeignStarts.get(workspacePath) ?? 0) + 1);
			clean = !owned && startsAsCleanFirstSync(workspacePath);
			const builtNow = !owned && !clean && hasCursor(workspacePath);
			if (built !== builtNow) bump(workspaceBuiltSyncInFlight, workspacePath, builtNow ? 1 : -1);
			built = builtNow;
			if (clean) bump(workspaceFirstSyncInFlight, workspacePath, 1);
		} finally {
			startingSyncs.delete(workspacePath);
			dispatchQueries();
		}
		try {
			return await run();
		} finally {
			if (clean) bump(workspaceFirstSyncInFlight, workspacePath, -1);
		}
	}).finally(() => {
		if (built) bump(workspaceBuiltSyncInFlight, workspacePath, -1);
		bump(workspaceSyncInFlight, workspacePath, -1);
		if (owned) bump(workspaceSessionSyncs, workspacePath, -1);
		dispatchQueries();
	});
}

function readState(workspacePath: string, duringFirstSync: boolean): "readable" | "waiting-for-index" | "sync-blocked" {
	const all = workspaceSyncInFlight.get(workspacePath) ?? 0;
	if (all === 0) return "readable";
	const own =
		(workspaceFirstSyncInFlight.get(workspacePath) ?? 0) +
		(workspaceSessionSyncs.get(workspacePath) ?? 0) +
		(workspaceBuiltSyncInFlight.get(workspacePath) ?? 0);
	if (all !== own) return "sync-blocked";
	return indexIsReadable(workspacePath, duringFirstSync) ? "readable" : "waiting-for-index";
}

export interface WorkspaceQueryOptions {
	readonly duringFirstSync?: boolean;
	readonly signal?: AbortSignal;
	readonly mode?: MinSyncQueryMode;
}

export async function runWorkspaceQuery<T>(
	workspacePath: string,
	run: () => Promise<T>,
	options: WorkspaceQueryOptions = {},
): Promise<T> {
	const workspace = workspaceKey(workspacePath);
	const { duringFirstSync = true, signal, mode = "bm25" } = options;
	const usesModel = mode !== "bm25";
	if (readState(workspace, duringFirstSync) !== "readable") throw refusal(workspacePath);
	if (signal?.aborted) throw abortReason(signal);
	return new Promise((resolve, reject) => {
		const query: PendingQuery = {
			workspace,
			duringFirstSync,
			mode,
			recheckSyncRefusal: workspaceSyncInFlight.has(workspace),
			refuse() {
				abortListener?.[Symbol.dispose]();
				reject(refusal(workspacePath));
			},
			start(localModel) {
				abortListener?.[Symbol.dispose]();
				if (signal?.aborted) {
					reject(abortReason(signal));
					return;
				}
				const running = runningWorkspaceQueries.get(workspace) ?? new Set<Promise<unknown>>();
				runningWorkspaceQueries.set(workspace, running);
				activeQueries += 1;
				if (usesModel) activeModelQueries += 1;
				if (localModel !== undefined) activeLocalModels.add(localModel);
				const result = (async () => run())().finally(() => {
					running.delete(result);
					if (running.size === 0) runningWorkspaceQueries.delete(workspace);
					activeQueries -= 1;
					if (usesModel) activeModelQueries -= 1;
					if (localModel !== undefined) activeLocalModels.delete(localModel);
					dispatchQueries();
				});
				running.add(result);
				void result.then(resolve, reject);
			},
		};
		const abortListener =
			signal === undefined
				? undefined
				: addAbortListener(signal, () => {
						waitingQueries.delete(query);
						reject(abortReason(signal));
						dispatchQueries();
					});
		waitingQueries.add(query);
		dispatchQueries();
	});
}
