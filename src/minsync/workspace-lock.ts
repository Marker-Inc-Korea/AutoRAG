import { existsSync } from "node:fs";
import { join } from "node:path";

const workspaceOperationTails = new Map<string, Promise<unknown>>();
const workspaceQueryTails = new Map<string, Promise<unknown>>();
const workspaceSyncInFlight = new Map<string, number>();
const workspaceFirstSyncInFlight = new Map<string, number>();
const workspaceBuiltSyncInFlight = new Map<string, number>();

function chain<T>(tails: Map<string, Promise<unknown>>, workspacePath: string, run: () => Promise<T>): Promise<T> {
	const previous = tails.get(workspacePath) ?? Promise.resolve();
	const result = previous.then(run, run);
	tails.set(
		workspacePath,
		result.then(
			() => undefined,
			() => undefined,
		),
	);
	return result;
}

function withWorkspaceLock<T>(workspacePath: string, run: () => Promise<T>): Promise<T> {
	return chain(workspaceOperationTails, workspacePath, run);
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
	const session = options.session;
	let owned = session !== undefined && session.workspacePath === workspacePath && session.isOpen();
	let built = !owned && hasCursor(workspacePath);
	bump(workspaceSyncInFlight, workspacePath, 1);
	if (owned) bump(workspaceSessionSyncs, workspacePath, 1);
	if (built) bump(workspaceBuiltSyncInFlight, workspacePath, 1);
	return withWorkspaceLock(workspacePath, async () => {
		await (workspaceQueryTails.get(workspacePath) ?? Promise.resolve());
		if (owned && session !== undefined) {
			const foreign = (workspaceForeignStarts.get(workspacePath) ?? 0) !== (sessionMarks.get(session) ?? 0);
			if (foreign || !session.isOpen()) {
				session.end();
				owned = false;
				bump(workspaceSessionSyncs, workspacePath, -1);
			}
		}
		if (!owned) workspaceForeignStarts.set(workspacePath, (workspaceForeignStarts.get(workspacePath) ?? 0) + 1);
		const clean = !owned && startsAsCleanFirstSync(workspacePath);
		const builtNow = !owned && !clean && hasCursor(workspacePath);
		if (built !== builtNow) bump(workspaceBuiltSyncInFlight, workspacePath, builtNow ? 1 : -1);
		built = builtNow;
		if (clean) bump(workspaceFirstSyncInFlight, workspacePath, 1);
		try {
			return await run();
		} finally {
			if (clean) bump(workspaceFirstSyncInFlight, workspacePath, -1);
		}
	}).finally(() => {
		if (built) bump(workspaceBuiltSyncInFlight, workspacePath, -1);
		bump(workspaceSyncInFlight, workspacePath, -1);
		if (owned) bump(workspaceSessionSyncs, workspacePath, -1);
	});
}

function onlyReadableSyncsInFlight(workspacePath: string): boolean {
	const all = workspaceSyncInFlight.get(workspacePath) ?? 0;
	const own =
		(workspaceFirstSyncInFlight.get(workspacePath) ?? 0) +
		(workspaceSessionSyncs.get(workspacePath) ?? 0) +
		(workspaceBuiltSyncInFlight.get(workspacePath) ?? 0);
	return all > 0 && all === own;
}

export interface WorkspaceQueryOptions {
	readonly duringFirstSync?: boolean;
}

export async function runWorkspaceQuery<T>(
	workspacePath: string,
	run: () => Promise<T>,
	options: WorkspaceQueryOptions = {},
): Promise<T> {
	const allowedBesideSync = (): boolean =>
		onlyReadableSyncsInFlight(workspacePath) && indexIsReadable(workspacePath, options.duringFirstSync !== false);
	if ((workspaceSyncInFlight.get(workspacePath) ?? 0) > 0) {
		if (!allowedBesideSync()) throw refusal(workspacePath);
		return chain(workspaceQueryTails, workspacePath, () => {
			if ((workspaceSyncInFlight.get(workspacePath) ?? 0) > 0 && !allowedBesideSync())
				return Promise.reject(refusal(workspacePath));
			return run();
		});
	}
	return withWorkspaceLock(workspacePath, async () => {
		await (workspaceQueryTails.get(workspacePath) ?? Promise.resolve());
		return run();
	});
}
