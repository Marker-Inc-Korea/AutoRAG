import { existsSync } from "node:fs";
import { basename, extname, join } from "node:path";
import { resolveMinSyncBinary } from "../../../minsync/binary.ts";
import type { MinSyncQueryMode } from "../../../minsync/client.ts";
import { MinSyncClient } from "../../../minsync/client.ts";
import { isBm25OnlyConfig } from "../../../minsync/embedder-config.ts";
import { MinSyncRequiredError } from "../../../minsync/errors.ts";
import { resolveMinSyncRetrieverPlan } from "../../../minsync/hardware.ts";
import type { MinSyncVectorMethodOptions } from "../../../minsync/method.ts";
import { runWorkspaceQuery, runWorkspaceSync } from "../../../minsync/workspace-lock.ts";
import type { RetrievalResult } from "../../../retrieval/types.ts";
import { boundDiagnosticText } from "../../connector.ts";
import { matchesDatasourceScope } from "../../scope.ts";
import type { DatasourceDiagnostic, DatasourceDiagnosticCode } from "../../types.ts";
import {
	OBSIDIAN_DATASOURCE_ID,
	obsidianMinSyncWorkspace,
	obsidianNoteSource,
	obsidianStagingStatePath,
} from "./paths.ts";
import { listVaultNotes, loadStagingState, stageNotes, VaultUnavailableError } from "./staging.ts";

export type ObsidianMinSyncOptions = Pick<
	MinSyncVectorMethodOptions,
	"binaryPath" | "autoInstall" | "installer" | "embedder" | "sparse" | "bm25" | "maxChunkSize"
>;

export interface ObsidianVaultIndexOptions {
	readonly instanceId: string;
	readonly vaultPath: string | undefined;
	readonly workspaceRoot: string | undefined;
	readonly minSync?: ObsidianMinSyncOptions;
}

export type ObsidianSearchMode = "sparse" | "semantic";

export interface ObsidianSearchOptions {
	readonly topK?: number;
	readonly scope?: string;
	readonly signal?: AbortSignal;
}

export type VaultSyncOutcome =
	| { readonly ok: true; readonly notes: number; readonly diagnostics: readonly DatasourceDiagnostic[] }
	| { readonly ok: false; readonly code: DatasourceDiagnosticCode; readonly message: string };

const DEFAULT_TOP_K = 20;
const MIN_SCOPED_FETCH = 50;
const MAX_SCOPED_FETCH = 1000;
const QUERY_MODES: Readonly<Record<ObsidianSearchMode, MinSyncQueryMode>> = { sparse: "sparse", semantic: "vector" };

export class ObsidianVaultIndex {
	private readonly instanceId: string;
	private readonly vaultPath: string | undefined;
	private readonly workspaceRoot: string | undefined;
	private readonly minSync: ObsidianMinSyncOptions;

	constructor(options: ObsidianVaultIndexOptions) {
		this.instanceId = options.instanceId;
		this.vaultPath = options.vaultPath;
		this.workspaceRoot = options.workspaceRoot;
		this.minSync = options.minSync ?? {};
	}

	sync(signal?: AbortSignal): Promise<VaultSyncOutcome> {
		const { vaultPath, workspaceRoot } = this;
		if (vaultPath === undefined) {
			return Promise.resolve(
				failure("datasource-unavailable", "no vaultPath is configured for this Obsidian datasource"),
			);
		}
		if (workspaceRoot === undefined) {
			return Promise.resolve(
				failure("datasource-unavailable", "no workspace is configured to hold the vault index"),
			);
		}
		const workspace = obsidianMinSyncWorkspace(workspaceRoot, this.instanceId);
		return runWorkspaceSync(workspace, () => this.syncLocked(vaultPath, workspaceRoot, workspace, signal));
	}

	private async syncLocked(
		vaultPath: string,
		workspaceRoot: string,
		workspace: string,
		signal: AbortSignal | undefined,
	): Promise<VaultSyncOutcome> {
		try {
			signal?.throwIfAborted();
			const listing = await listVaultNotes(vaultPath);
			if (listing.notes.size === 0) {
				return failure("datasource-empty", "the Obsidian vault has no markdown notes; the previous index was kept");
			}
			const binaryPath = await resolveMinSyncBinary({
				root: workspaceRoot,
				binaryPath: this.minSync.binaryPath,
				autoInstall: this.minSync.autoInstall,
				installer: this.minSync.installer,
			});
			const staged = stageNotes(
				join(workspace, "files"),
				obsidianStagingStatePath(workspaceRoot, this.instanceId),
				listing,
			);
			const client = new MinSyncClient({
				binaryPath,
				workspacePath: workspace,
				embedder: this.minSync.embedder,
				sparse: this.minSync.sparse,
				bm25: this.minSync.bm25,
				maxChunkSize: this.minSync.maxChunkSize,
			});
			const result = await client.sync(false, signal);
			if (!result.ok) {
				const detail = result.diagnostic?.message ?? result.reason ?? "MinSync sync failed";
				const code =
					result.diagnostic?.code === "embedder-unavailable"
						? "datasource-unavailable"
						: "datasource-index-failed";
				return failure(code, `${result.reason ?? "sync-failed"}: ${detail}`);
			}
			const diagnostics: DatasourceDiagnostic[] = [];
			const warn = (message: string): void => {
				diagnostics.push({
					code: "datasource-index-partial",
					severity: "warning",
					message: boundDiagnosticText(message),
					instanceId: this.instanceId,
					source: OBSIDIAN_DATASOURCE_ID,
				});
			};
			if (listing.unreadableFolders.length > 0) {
				warn(
					`${listing.unreadableFolders.length} vault folder(s) could not be read; their notes keep their previous index`,
				);
			}
			if (listing.collisions.length > 0) {
				warn(`${listing.collisions.length} note(s) share a normalized path with another note and were not indexed`);
			}
			if (staged.failed.length > 0) warn(`${staged.failed.length} note(s) could not be copied for indexing`);
			if ((result.filesFailed?.length ?? 0) > 0) {
				warn(`MinSync skipped ${result.filesFailed?.length} note(s); the next refresh retries them`);
			}
			return { ok: true, notes: staged.staged, diagnostics };
		} catch (error) {
			if (signal?.aborted) throw error;
			if (error instanceof VaultUnavailableError || error instanceof MinSyncRequiredError) {
				return failure("datasource-unavailable", error.message);
			}
			return failure("datasource-index-failed", error instanceof Error ? error.message : String(error));
		}
	}

	async query(
		mode: ObsidianSearchMode,
		text: string,
		options: ObsidianSearchOptions = {},
	): Promise<RetrievalResult[]> {
		const query = text.trim();
		if (query.length === 0) return [];
		const workspaceRoot = this.workspaceRoot;
		if (workspaceRoot === undefined) throw new Error("no workspace is configured to hold the vault index");
		const workspace = obsidianMinSyncWorkspace(workspaceRoot, this.instanceId);
		const resolved = resolveMinSyncRetrieverPlan({
			...(this.minSync.embedder === undefined ? {} : { embedder: this.minSync.embedder }),
			...(this.minSync.sparse === undefined ? {} : { sparse: this.minSync.sparse }),
			...(this.minSync.bm25 === undefined ? {} : { bm25: this.minSync.bm25 }),
		});
		const effectiveMode: MinSyncQueryMode =
			mode === "sparse" && isBm25OnlyConfig(resolved.embedder, resolved.sparse) ? "bm25" : QUERY_MODES[mode];
		return runWorkspaceQuery(
			workspace,
			() => this.queryLocked(mode, effectiveMode, query, options, workspaceRoot, workspace),
			{ duringFirstSync: false, signal: options.signal, mode: effectiveMode },
		);
	}

	private async queryLocked(
		mode: ObsidianSearchMode,
		effectiveMode: MinSyncQueryMode,
		query: string,
		options: ObsidianSearchOptions,
		workspaceRoot: string,
		workspace: string,
	): Promise<RetrievalResult[]> {
		if (!existsSync(join(workspace, ".minsync", "cursor.json"))) {
			throw new Error(
				`The Obsidian vault "${this.instanceId}" is not indexed yet: run \`autorag refresh --method datasources\` first.`,
			);
		}
		const binaryPath = await resolveMinSyncBinary({
			root: workspaceRoot,
			binaryPath: this.minSync.binaryPath,
			autoInstall: this.minSync.autoInstall,
			installer: this.minSync.installer,
			install: false,
		});
		const client = new MinSyncClient({
			binaryPath,
			workspacePath: workspace,
			embedder: this.minSync.embedder,
			sparse: this.minSync.sparse,
			maxChunkSize: this.minSync.maxChunkSize,
		});
		const staged = loadStagingState(obsidianStagingStatePath(workspaceRoot, this.instanceId));
		const topK = options.topK ?? DEFAULT_TOP_K;
		const scope = options.scope?.normalize("NFC");
		let fetch = scope === undefined ? topK : Math.max(topK * 5, MIN_SCOPED_FETCH);
		for (;;) {
			const hits = await client.query(query, fetch, effectiveMode, options.signal);
			const results: RetrievalResult[] = [];
			for (const hit of hits) {
				const normalizedPath = hit.path.replaceAll("\\", "/");
				const relativePath = normalizedPath.startsWith("files/")
					? normalizedPath.slice("files/".length).normalize("NFC")
					: undefined;
				const note = relativePath === undefined ? undefined : staged.entries[relativePath];
				if (relativePath === undefined || note === undefined) continue;
				const source = obsidianNoteSource(this.instanceId, relativePath);
				if (!matchesDatasourceScope(source, scope)) continue;
				results.push({
					id: `obsidian:${this.instanceId}:${relativePath}:${hit.docId ?? results.length}`,
					content: hit.text,
					source,
					score: hit.score,
					metadata: {
						method: `obsidian-${mode}`,
						datasourceId: OBSIDIAN_DATASOURCE_ID,
						instanceId: this.instanceId,
						mode,
						file: relativePath,
						title: basename(relativePath, extname(relativePath)),
						path: note.sourcePath,
						sourceMtimeMs: Number(BigInt(note.mtimeNs) / 1_000_000n),
					},
				});
				if (results.length >= topK) break;
			}
			if (results.length >= topK || scope === undefined || hits.length < fetch || fetch >= MAX_SCOPED_FETCH) {
				return results;
			}
			fetch = Math.min(fetch * 2, MAX_SCOPED_FETCH);
		}
	}
}

function failure(code: DatasourceDiagnosticCode, message: string): VaultSyncOutcome {
	return { ok: false, code, message: boundDiagnosticText(message) };
}
