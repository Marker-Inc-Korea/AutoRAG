import { mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { acquireFileLock, type FileLockHandle } from "../../../filesystem/file-lock.ts";
import { bm25Scores } from "../../../retrieval/bm25.ts";
import { inTimeWindow, windowFromOptions } from "../../../retrieval/time-window.ts";
import type { RetrievalMethod, RetrievalOptions } from "../../../retrieval/types.ts";
import { datasourceChunkStorePath, type StoredChunk } from "../../chunk-store.ts";
import { ConnectorDatasourceSkill, type ConnectorSkillOptions } from "../../connector-skill.ts";
import { datasourceSourcePath, matchesDatasourceScope } from "../../scope.ts";
import type { DatasourceIndexOptions, DatasourceIndexResult } from "../../types.ts";
import { isDriveId } from "./auth.ts";
import { DriveClient } from "./client.ts";
import { driveCatalogText, GoogleDriveConnector } from "./connector.ts";

import { driveFileCollection, GOOGLE_DOC } from "./formats.ts";

interface GoogleDriveOptions extends Omit<ConnectorSkillOptions, "connector"> {
	readonly folderId: string;
	readonly client?: DriveClient;
}

export class GoogleDriveSkill extends ConnectorDatasourceSkill {
	private readonly lockPath?: string;
	private indexing?: Promise<DatasourceIndexResult>;

	constructor(options: GoogleDriveOptions) {
		const folder = isDriveId(options.folderId) ? options.folderId : "unconfigured";
		const name = options.skillName ?? "google-drive";
		super(
			{
				skillName: name,
				skillType: "google-drive",
				description: "Google Drive files in a folder and its subfolders",
				contentType: "document",
				defaultTags: ["google-drive", "docs"],
				capabilities: ["lexical", "incremental", "scoped"],
				manifestDescription:
					"Search Drive documents, spreadsheets, presentations and PDFs across the connected folder tree. Other file types can be found by name. To choose documents by title, call with view=['catalog'], then pass a returned document scope to search its content. Increase topK for a broader search.",
				chunkPath: (chunk) =>
					`${driveFileCollection(chunk.metadata.mimeType)}/${chunk.docId}/versions/${chunk.metadata.driveVersion}/chunks/${chunk.chunkId}`,
			},
			{
				...options,
				instanceId: folder,
				pollingIntervalMs: options.pollingIntervalMs ?? 0,
				strictPersistence: true,
				connector: new GoogleDriveConnector(options.client ?? new DriveClient(options.folderId), () =>
					this.store.chunks(),
				),
			},
		);
		if (options.workspaceRoot)
			this.lockPath = `${datasourceChunkStorePath(options.workspaceRoot, name, folder)}.lock`;
	}

	async searchFilters() {
		return [
			{
				name: "view",
				description:
					"Choose catalog to list matching titles and file metadata, or content to search indexed Markdown.",
				values: [{ id: "catalog" }, { id: "content" }],
			},
		];
	}

	override retrievalMethods(): readonly RetrievalMethod[] {
		return super.retrievalMethods().map((method) => ({
			describe: () => method.describe(),
			retrieve: (query, options) =>
				options.filters?.view?.includes("catalog")
					? Promise.resolve(this.catalog(query, options))
					: method.retrieve(query, options),
		}));
	}

	private catalog(query: string, options: RetrievalOptions) {
		const root = datasourceSourcePath(this.definition.skillName, this.instanceId);
		const window = windowFromOptions(options);
		const documents = new Map<string, StoredChunk>();
		for (const chunk of this.store.chunks()) {
			if (documents.has(chunk.docId)) continue;
			if (window && chunk.publishedAt !== undefined && !inTimeWindow(chunk.publishedAt, window)) continue;
			documents.set(chunk.docId, chunk);
		}
		const files = [...documents.values()];
		const scores = bm25Scores(
			query,
			files.map((file) => file.title ?? ""),
		);
		return files
			.map((file, index) => {
				const mime = String(file.metadata.mimeType ?? GOOGLE_DOC);
				const scope = `${root}/${driveFileCollection(mime)}/${file.docId}`;
				const source = `${scope}/versions/${file.metadata.driveVersion}/catalog`;
				return {
					id: source.slice(1).replaceAll("/", ":"),
					source,
					score: scores[index] ?? 0,
					content: driveCatalogText(file.title ?? "", file.docId, String(file.metadata.modifiedTime), scope, mime),
					metadata: {
						...file.metadata,
						method: `${this.definition.skillName}-catalog`,
						datasourceId: this.definition.skillName,
						title: file.title,
						publishedAt: file.publishedAt,
					},
				};
			})
			.filter((row) => matchesDatasourceScope(row.source, options.scope))
			.sort(
				(a, b) =>
					b.score - a.score ||
					(b.metadata.publishedAt ?? 0) - (a.metadata.publishedAt ?? 0) ||
					a.source.localeCompare(b.source),
			)
			.slice(0, Math.max(0, options.topK ?? 20));
	}

	override index(options?: DatasourceIndexOptions): Promise<DatasourceIndexResult> {
		this.indexing ??= this.refresh(options).finally(() => {
			this.indexing = undefined;
		});
		return this.indexing;
	}

	private async refresh(options?: DatasourceIndexOptions) {
		let lock: FileLockHandle | undefined;
		try {
			if (this.lockPath) {
				mkdirSync(dirname(this.lockPath), { recursive: true });
				lock = acquireFileLock(this.lockPath, {
					timeoutMs: 0,
					staleMs: 60_000,
					timeoutError: () => new Error("This Drive folder is already refreshing."),
				});
				this.store.load();
			}
			return await super.index(options);
		} catch (error) {
			return this.fail("datasource-index-failed", error instanceof Error ? error.message : String(error));
		} finally {
			lock?.release();
		}
	}
}
