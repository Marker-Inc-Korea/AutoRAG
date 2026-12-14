import type { StoredChunk } from "../../chunk-store.ts";
import type { ConnectorDocument, ConnectorFetchResult, DatasourceConnector } from "../../connector.ts";
import { type DriveClient, DriveDocumentUnavailable, type DriveFile, driveFailure } from "./client.ts";

import { createDriveParser, driveFileCollection, driveFormat, GOOGLE_DOC } from "./formats.ts";

export function driveCatalogText(
	title: string,
	id: string,
	modifiedTime: string,
	scope: string,
	mimeType = GOOGLE_DOC,
) {
	return JSON.stringify({ title, id, mimeType, modifiedTime, scope });
}

export function driveDocumentText(file: DriveFile, markdown: string): string {
	return markdown.trim() || file.name;
}

export class GoogleDriveConnector implements DatasourceConnector {
	private readonly client: DriveClient;
	private readonly indexed: () => readonly StoredChunk[];
	constructor(client: DriveClient, indexed: () => readonly StoredChunk[]) {
		this.client = client;
		this.indexed = indexed;
	}
	async fetch(signal?: AbortSignal): Promise<ConnectorFetchResult> {
		const parser = createDriveParser();
		try {
			const { files, warnings } = await this.client.list(signal);
			const indexed = new Map(this.indexed().map((chunk) => [chunk.docId, chunk.metadata.driveVersion]));
			const documents: ConnectorDocument[] = [];
			const omitted: string[] = [];
			for (const file of files) {
				const version = indexed.get(file.id);
				indexed.delete(file.id);
				if (!file.canDownload) {
					if (version !== undefined) omitted.push(file.id);
					warnings.push(`Skipped Drive file ${file.id}: download access is restricted.`);
					continue;
				}
				if (version === file.version) continue;
				let markdown: string;
				try {
					markdown = await this.client.markdown(file, signal, parser);
				} catch (error) {
					if (!(error instanceof DriveDocumentUnavailable)) throw error;
					warnings.push(`Skipped content of Drive file ${file.id}: ${error.message}`);
					if (error.reason !== "invalid-data") {
						if (error.reason === "permission" && version !== undefined) omitted.push(file.id);
						continue;
					}
					markdown = "";
				}
				documents.push({
					docId: file.id,
					hierarchy: [driveFileCollection(file.mimeType), file.id],
					title: file.name,
					content: driveDocumentText(file, markdown),
					publishedAt: Date.parse(file.modifiedTime),
					metadata: {
						driveFileId: file.id,
						mimeType: file.mimeType,
						driveContent: driveFormat(file.mimeType, file.name) && markdown.trim() ? "body" : "name",
						driveVersion: file.version,
						modifiedTime: file.modifiedTime,
					},
				});
			}
			return {
				ok: true,
				documents,
				deletedDocIds: [...indexed.keys(), ...omitted],
				warnings,
				changed: documents.length > 0 || indexed.size > 0 || omitted.length > 0,
			};
		} catch (error) {
			if (error instanceof DriveDocumentUnavailable && error.reason === "permission") {
				const deletedDocIds = [...new Set(this.indexed().map((chunk) => chunk.docId))];
				return {
					ok: true,
					documents: [],
					deletedDocIds,
					changed: deletedDocIds.length > 0,
					warnings: [error.message],
				};
			}
			return driveFailure(error);
		} finally {
			await parser.close();
		}
	}
}
