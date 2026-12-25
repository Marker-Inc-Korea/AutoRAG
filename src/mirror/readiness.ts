import { type Dirent, existsSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { MinSyncRequiredError } from "../minsync/errors.ts";
import { RetrievalScopeError } from "../retrieval/scope.ts";
import { isParsedRefreshComplete } from "./paths.ts";

export type LocalIndexReadiness = "empty" | "partial" | "ready";

const UNINDEXED_ERROR_PATTERN =
	/never synced|not been indexed|another sync is in progress|no indexed documents|no cursor|workspace has not been synced/iu;

function hasAnyMirrorFile(dir: string, maxDirsToVisit = 64): boolean {
	if (!existsSync(dir)) return false;
	const stack = [dir];
	let visited = 0;
	while (stack.length > 0 && visited < maxDirsToVisit) {
		const current = stack.pop()!;
		visited += 1;
		let entries: Dirent[];
		try {
			entries = readdirSync(current, { withFileTypes: true });
		} catch {
			continue;
		}
		for (const entry of entries) {
			if (entry.isFile() && entry.name.endsWith(".md")) return true;
			if (entry.isDirectory()) stack.push(join(current, entry.name));
		}
	}
	return false;
}

export function inspectLocalIndexReadiness(workspaceRoot: string, minSyncWorkspacePath: string): LocalIndexReadiness {
	const stateDir = join(minSyncWorkspacePath, ".minsync");
	const hasCursor = existsSync(join(stateDir, "cursor.json"));
	const hasTxn = existsSync(join(stateDir, "txn.json"));
	const refreshComplete = isParsedRefreshComplete(workspaceRoot);
	if (refreshComplete && hasCursor) return "ready";
	if (!hasCursor && !hasTxn && !hasAnyMirrorFile(join(minSyncWorkspacePath, "files"))) return "empty";
	return "partial";
}

export function isMinSyncUnindexedError(error: unknown): boolean {
	if (error instanceof MinSyncRequiredError || error instanceof RetrievalScopeError) return false;
	const message = error instanceof Error ? error.message : String(error);
	return UNINDEXED_ERROR_PATTERN.test(message);
}
