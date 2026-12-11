import { redactSecrets, secretRedactionEnabled } from "../../../privacy/index.ts";
import { normalizeEvidenceText } from "../../../retrieval/evidence-id.ts";
import type { DatasourceSkillDescriptor } from "../../types.ts";
import { DriveClient, type DriveFile, driveFailure } from "./client.ts";
import { driveCatalogText, driveDocumentText } from "./connector.ts";

export interface DriveEvidenceStatus {
	readonly status: "current" | "document-changed" | "quote-present" | "quote-changed" | "unavailable";
	readonly fileId: string;
	readonly citedVersion: string;
	readonly currentVersion?: string;
	readonly currentExcerpt?: string;
	readonly detail?: string;
}

const DRIVE_SOURCE =
	/^\/([^/]+)\/([\w-]+)\/(google-docs|drive-files)\/([\w-]+)\/versions\/(\d+)\/(catalog|chunks\/[^/]+)$/u;

function comparableQuote(value: string): string {
	return normalizeEvidenceText(value).replace(/\n{2,}/gu, "\n\n");
}

export function canReuseDriveEvidence(result: DriveEvidenceStatus | undefined): boolean {
	return result === undefined || result.status === "current" || result.status === "quote-present";
}

export function isDriveEvidence(source: string): boolean {
	return DRIVE_SOURCE.test(source);
}

export function createDriveEvidenceChecker(
	descriptors: readonly DatasourceSkillDescriptor[],
	makeClient = (folder: string) => new DriveClient(folder),
	signal?: AbortSignal,
) {
	const clients = new Map<string, DriveClient>();
	for (const descriptor of descriptors) {
		if (descriptor.type === "google-drive" && descriptor.instanceId) {
			clients.set(`${descriptor.name}/${descriptor.instanceId}`, makeClient(descriptor.instanceId));
		}
	}
	const metadata = new Map<string, Promise<DriveFile>>();
	const bodies = new Map<string, Promise<string>>();
	return async (source: string, quote?: string): Promise<DriveEvidenceStatus | undefined> => {
		const match = DRIVE_SOURCE.exec(source);
		if (!match) return undefined;
		const [, name, folder, collection, fileId, citedVersion, kind] = match;
		if (!fileId || !citedVersion) return undefined;
		const ref = { fileId, citedVersion };
		const connection = `${name}/${folder}`;
		const client = clients.get(connection);
		if (!client) return { ...ref, status: "unavailable", detail: "The cited Drive folder is not connected." };
		const key = `${connection}/${fileId}`;
		try {
			signal?.throwIfAborted();
			const pending = metadata.get(key) ?? client.metadata(fileId, signal);
			metadata.set(key, pending);
			const file = await pending;
			const currentVersion = file.version;
			if (currentVersion === citedVersion) return { ...ref, currentVersion, status: "current" };
			if (!quote?.trim()) return { ...ref, currentVersion, status: "document-changed" };
			if (kind === "catalog") {
				const info = driveCatalogText(
					file.name,
					file.id,
					file.modifiedTime,
					`/${connection}/${collection}/${fileId}`,
					file.mimeType,
				);
				const preview = secretRedactionEnabled() ? redactSecrets(info) : info;
				return {
					...ref,
					currentVersion,
					status: comparableQuote(preview).includes(comparableQuote(quote)) ? "quote-present" : "quote-changed",
					currentExcerpt: preview,
				};
			}
			const body =
				bodies.get(key) ??
				client.markdown(file, signal).then((text) => {
					const current = driveDocumentText(file, text);
					return comparableQuote(secretRedactionEnabled() ? redactSecrets(current) : current);
				});
			bodies.set(key, body);
			const text = await body;
			if (text.includes(comparableQuote(quote))) return { ...ref, currentVersion, status: "quote-present" };
			return { ...ref, currentVersion, status: "quote-changed", currentExcerpt: text.slice(0, 400) };
		} catch (error) {
			signal?.throwIfAborted();
			return { ...ref, status: "unavailable", detail: driveFailure(error).message };
		}
	};
}
