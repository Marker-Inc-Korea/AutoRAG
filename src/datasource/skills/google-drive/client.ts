import { GoogleOAuthError } from "../../../messaging/gmail/oauth.ts";
import { scrubSecrets } from "../../../messaging/support.ts";
import { ParseError, ParseIsolationError } from "../../../parser/errors.ts";
import type { IsolatedParseRunner } from "../../../parser/isolated.ts";
import type { ConnectorFailureReason } from "../../connector.ts";
import { asArray, asRecord, statusToReason } from "../../http.ts";
import { driveAccessToken, isDriveId } from "./auth.ts";

import { DRIVE_FOLDER, driveFormat, parseDriveBytes } from "./formats.ts";

const API = "https://www.googleapis.com/drive/v3/files";
const MAX_CONTENT_BYTES = 50 * 1024 * 1024;
const FIELDS = "id,name,mimeType,modifiedTime,version,parents,trashed,capabilities(canDownload)";
export interface DriveFile {
	readonly id: string;
	readonly name: string;
	readonly version: string;
	readonly modifiedTime: string;
	readonly canDownload: boolean;
	readonly mimeType: string;
	readonly parents: readonly string[];
}

export class DriveError extends Error {
	readonly reason: ConnectorFailureReason;
	constructor(reason: ConnectorFailureReason, message: string) {
		super(message);
		this.reason = reason;
	}
}

export class DriveDocumentUnavailable extends DriveError {}

export function driveFailure(error: unknown) {
	return {
		ok: false as const,
		reason:
			error instanceof DriveError
				? error.reason
				: error instanceof GoogleOAuthError && error.needsLogin
					? ("auth" as const)
					: ("unavailable" as const),
		message: error instanceof Error ? error.message : String(error),
	};
}

export class DriveClient {
	readonly folderId: string;
	private readonly token: (force?: boolean) => Promise<string>;
	private readonly request: typeof fetch;
	constructor(folderId: string, token = driveAccessToken(folderId), request = globalThis.fetch) {
		this.folderId = folderId;
		this.token = token;
		this.request = request;
	}

	private async get(path: string, params: URLSearchParams, signal?: AbortSignal): Promise<Response> {
		const url = new URL(API + path);
		url.search = params.toString();
		const send = async (force: boolean) => {
			signal?.throwIfAborted();
			const token = await this.token(force);
			const timeout = AbortSignal.timeout(30_000);
			const response = await this.request(url, {
				headers: { Authorization: `Bearer ${token}` },
				signal: signal ? AbortSignal.any([timeout, signal]) : timeout,
				redirect: "error",
			});
			return { response, token };
		};
		let result = await send(false);
		if (result.response.status === 401) {
			await result.response.body?.cancel();
			result = await send(true);
		}
		const { response, token } = result;
		if (response.ok) return response;
		const payload = asRecord(await response.json().catch(() => undefined));
		const info = asRecord(payload?.error);
		const reasons = [...asArray(info?.errors), ...asArray(info?.details)].map((row) => asRecord(row)?.reason);
		const limited = reasons.some(
			(reason) =>
				reason === "rateLimitExceeded" ||
				reason === "userRateLimitExceeded" ||
				reason === "dailyLimitExceeded" ||
				(typeof reason === "string" && /quota|rate_limit|resource_exhausted/i.test(reason)),
		);
		const detail = typeof info?.message === "string" ? `: ${scrubSecrets(info.message, [token]).slice(0, 300)}` : "";
		const message = `Drive API HTTP ${response.status} for ${url.pathname}${detail}`;
		if (
			response.status === 403 &&
			reasons.some(
				(reason) =>
					reason === "accessNotConfigured" ||
					reason === "insufficientPermissions" ||
					reason === "SERVICE_DISABLED" ||
					reason === "ACCESS_TOKEN_SCOPE_INSUFFICIENT",
			)
		) {
			throw new DriveError("auth", message);
		}
		if (response.status === 403 && reasons.includes("exportSizeLimitExceeded"))
			throw new DriveDocumentUnavailable("invalid-data", message);
		if (!limited && (response.status === 403 || response.status === 404 || response.status === 410)) {
			throw new DriveDocumentUnavailable("permission", message);
		}
		throw new DriveError(limited ? "rate-limited" : statusToReason(response.status), message);
	}

	private async row(id: string, fields: string, signal?: AbortSignal) {
		const response = await this.get(`/${id}`, new URLSearchParams({ fields, supportsAllDrives: "true" }), signal);
		const row = asRecord(await response.json());
		if (!row || !isDriveId(row.id) || (id !== "root" && row.id !== id)) {
			throw new DriveError("invalid-data", "Drive returned an unexpected resource ID.");
		}
		return row;
	}

	private file(row: Record<string, unknown>): DriveFile {
		if (
			!isDriveId(row.id) ||
			typeof row.name !== "string" ||
			typeof row.mimeType !== "string" ||
			typeof row.version !== "string" ||
			!/^\d+$/.test(row.version) ||
			typeof row.modifiedTime !== "string" ||
			!Number.isFinite(Date.parse(row.modifiedTime))
		) {
			throw new DriveError("invalid-data", "Drive returned incomplete file metadata.");
		}
		if (row.trashed !== false || row.mimeType === DRIVE_FOLDER) {
			throw new DriveDocumentUnavailable("permission", "The file is no longer available in the connected folder.");
		}
		return {
			id: row.id,
			name: row.name,
			version: row.version,
			modifiedTime: row.modifiedTime,
			mimeType: row.mimeType,
			parents: asArray(row.parents).filter(isDriveId),
			canDownload: asRecord(row.capabilities)?.canDownload !== false,
		};
	}

	async checkFolder(signal?: AbortSignal) {
		if (this.folderId !== "root" && !isDriveId(this.folderId))
			throw new DriveError("not-configured", "A valid Google Drive folder ID is required.");
		const row = await this.row(this.folderId, "id,mimeType,trashed,driveId", signal);
		if (row.trashed === true)
			throw new DriveDocumentUnavailable("permission", "The connected folder is in the trash.");
		if (!isDriveId(row.id) || row.mimeType !== DRIVE_FOLDER || row.trashed !== false)
			throw new DriveError("not-configured", "Select an accessible Google Drive folder.");
		return { id: row.id, driveId: typeof row.driveId === "string" ? row.driveId : undefined };
	}

	private async children(parent: string, driveId: string | undefined, signal?: AbortSignal) {
		const params = new URLSearchParams({
			q: `'${parent}' in parents and trashed = false`,
			fields: `nextPageToken,incompleteSearch,files(${FIELDS})`,
			pageSize: "1000",
			spaces: "drive",
			supportsAllDrives: "true",
			includeItemsFromAllDrives: "true",
			...(driveId ? { corpora: "drive", driveId } : { corpora: "user" }),
		});
		const entries: Record<string, unknown>[] = [];
		const pages = new Set<string>();
		for (;;) {
			const page = asRecord(await (await this.get("", params, signal)).json());
			if (!page || !Array.isArray(page.files) || page.incompleteSearch === true)
				throw new DriveError("invalid-data", "Drive returned an incomplete folder listing.");
			for (const item of page.files) {
				const row = asRecord(item);
				if (!row || !isDriveId(row.id) || !Array.isArray(row.parents) || typeof row.trashed !== "boolean")
					throw new DriveError("invalid-data", "Invalid Drive list entry.");
				if (row.trashed === false && asArray(row.parents).includes(parent)) entries.push(row);
			}
			if (page.nextPageToken === undefined) return entries;
			const next = page.nextPageToken;
			if (typeof next !== "string" || !next || pages.has(next))
				throw new DriveError("invalid-data", "Invalid Drive page token.");
			pages.add(next);
			params.set("pageToken", next);
		}
	}

	async list(signal?: AbortSignal) {
		const root = await this.checkFolder(signal);
		const folders = new Set([root.id]);
		const files = new Map<string, DriveFile>();
		const warnings: string[] = [];
		for (const parent of folders) {
			let entries: Record<string, unknown>[];
			try {
				entries = await this.children(parent, root.driveId, signal);
			} catch (error) {
				if (parent === root.id || !(error instanceof DriveDocumentUnavailable)) throw error;
				warnings.push(`Skipped Drive folder ${parent}: ${error.message}`);
				continue;
			}
			for (const row of entries) {
				if (row.mimeType === DRIVE_FOLDER) {
					if (isDriveId(row.id)) folders.add(row.id);
				} else {
					const file = this.file(row);
					files.set(file.id, file);
				}
			}
		}
		return { files: [...files.values()], warnings };
	}

	async metadata(id: string, signal?: AbortSignal): Promise<DriveFile> {
		if (!isDriveId(id)) throw new DriveError("invalid-data", "Invalid Drive file ID.");
		const file = this.file(await this.row(id, FIELDS, signal));
		if (!file.canDownload)
			throw new DriveDocumentUnavailable("permission", "Download access to this file is restricted.");
		const parents = new Set(file.parents);
		for (const parent of parents) {
			if (parent === this.folderId) return file;
			const ancestor = await this.row(parent, "id,parents,trashed,mimeType", signal);
			if (ancestor.trashed === false && ancestor.mimeType === DRIVE_FOLDER) {
				for (const next of asArray(ancestor.parents)) if (isDriveId(next)) parents.add(next);
			}
		}
		throw new DriveDocumentUnavailable("permission", "The file is outside the connected folder.");
	}

	async markdown(file: DriveFile, signal?: AbortSignal, parser?: IsolatedParseRunner): Promise<string> {
		const format = driveFormat(file.mimeType, file.name);
		if (!format) return file.name;
		const response = format.exportMime
			? await this.get(`/${file.id}/export`, new URLSearchParams({ mimeType: format.exportMime }), signal)
			: await this.get(`/${file.id}`, new URLSearchParams({ alt: "media", supportsAllDrives: "true" }), signal);
		let received = 0;
		const limited = new TransformStream<Uint8Array, Uint8Array>({
			transform(chunk, controller) {
				received += chunk.byteLength;
				if (received > MAX_CONTENT_BYTES)
					throw new DriveDocumentUnavailable("invalid-data", "Drive file exceeds 50 MiB.");
				controller.enqueue(chunk);
			},
		});
		const bytes = new Uint8Array(await new Response(response.body?.pipeThrough(limited)).arrayBuffer());
		const latest = await this.metadata(file.id, signal);
		if (latest.version !== file.version || latest.mimeType !== file.mimeType)
			throw new DriveDocumentUnavailable("api-error", "The document changed during download. Retry the refresh.");
		try {
			return await parseDriveBytes(format, file.id, bytes, signal, parser);
		} catch (error) {
			signal?.throwIfAborted();
			throw new DriveDocumentUnavailable(
				error instanceof ParseError && error.cause instanceof ParseIsolationError ? "api-error" : "invalid-data",
				`Could not parse Drive file: ${error instanceof Error ? error.message : String(error)}`,
			);
		}
	}
}
