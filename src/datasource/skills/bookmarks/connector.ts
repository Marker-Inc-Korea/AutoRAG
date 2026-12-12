import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import {
	boundDiagnosticText,
	type ConnectorDocument,
	type ConnectorFetchResult,
	type DatasourceConnector,
} from "../../connector.ts";
import { asRecord, asString } from "../../http.ts";
import { type BookmarkBrowser, discoverBookmarkFiles } from "./paths.ts";

export interface BookmarksConnectorOptions {
	readonly profilePath?: string;
	readonly profileLabel?: string;
	readonly browsers?: readonly BookmarkBrowser[];
	readonly profiles?: readonly string[];
	readonly folders?: readonly string[];
	readonly maxDocuments?: number;
	readonly platform?: NodeJS.Platform;
	readonly env?: NodeJS.ProcessEnv;
	readonly defaultDeny?: boolean;
	readonly allowedTags?: readonly string[];
	readonly allowedScopes?: readonly string[];
}

const DEFAULT_MAX_DOCUMENTS = 5_000;
const WEBKIT_TO_UNIX_EPOCH_US = 11_644_473_600_000_000n;
const MAX_SAFE_EPOCH_MS = BigInt(Number.MAX_SAFE_INTEGER);

export function parseChromiumTimestampMs(raw: unknown): number | undefined {
	let value: bigint | undefined;
	if (typeof raw === "string") {
		const trimmed = raw.trim();
		if (/^\d+$/u.test(trimmed)) value = BigInt(trimmed);
	} else if (typeof raw === "number" && Number.isInteger(raw) && raw >= 0) {
		value = BigInt(raw);
	}
	if (value === undefined || value <= WEBKIT_TO_UNIX_EPOCH_US) return undefined;
	const epochMs = (value - WEBKIT_TO_UNIX_EPOCH_US) / 1000n;
	if (epochMs <= 0n || epochMs > MAX_SAFE_EPOCH_MS) return undefined;
	return Number(epochMs);
}

function normalizeFolderFilter(raw: string): readonly string[] {
	return raw
		.replace(/\\/g, "/")
		.split("/")
		.map((segment) => segment.trim().toLowerCase())
		.filter((segment) => segment.length > 0);
}

function matchesFolderFilter(folderSegments: readonly string[], filters: readonly (readonly string[])[]): boolean {
	if (filters.length === 0) return true;
	const lower = folderSegments.map((segment) => segment.toLowerCase());
	for (const pattern of filters) {
		if (pattern.length === 0) continue;
		if (pattern.length <= lower.length && pattern.every((segment, index) => lower[index] === segment)) {
			return true;
		}
		if (lower.length > 1) {
			const withoutRoot = lower.slice(1);
			if (
				pattern.length <= withoutRoot.length &&
				pattern.every((segment, index) => withoutRoot[index] === segment)
			) {
				return true;
			}
		}
	}
	return false;
}

function safeHostname(url: string): string | undefined {
	try {
		const host = new URL(url).hostname.trim();
		return host.length > 0 ? host : undefined;
	} catch {
		return undefined;
	}
}

function fallbackHash(browser: string, profile: string, folderSegments: readonly string[], url: string): string {
	return createHash("sha256")
		.update(`${browser}\0${profile}\0${folderSegments.join("/")}\0${url}`)
		.digest("hex")
		.slice(0, 12);
}

function uniqueDocId(rawId: string, seenDocIds: Set<string>): string {
	let candidate = rawId;
	let suffix = 2;
	while (seenDocIds.has(candidate)) {
		candidate = `${rawId}-${suffix}`;
		suffix += 1;
	}
	seenDocIds.add(candidate);
	return candidate;
}

export class BookmarksConnector implements DatasourceConnector {
	private readonly options: BookmarksConnectorOptions;

	constructor(options: BookmarksConnectorOptions = {}) {
		this.options = options;
	}

	async fetch(signal?: AbortSignal): Promise<ConnectorFetchResult> {
		if (signal?.aborted) {
			return { ok: false, reason: "unavailable", message: "bookmark fetch aborted" };
		}
		const discovery = discoverBookmarkFiles({
			...(this.options.profilePath !== undefined ? { profilePath: this.options.profilePath } : {}),
			...(this.options.profileLabel !== undefined ? { profileLabel: this.options.profileLabel } : {}),
			...(this.options.browsers !== undefined ? { browsers: this.options.browsers } : {}),
			...(this.options.profiles !== undefined ? { profiles: this.options.profiles } : {}),
			...(this.options.platform !== undefined ? { platform: this.options.platform } : {}),
			...(this.options.env !== undefined ? { env: this.options.env } : {}),
		});
		if (discovery.explicitError === "permission") {
			return {
				ok: false,
				reason: "permission",
				message: "configured bookmarks profile path is not accessible (permission denied)",
			};
		}
		if (discovery.explicitError === "missing") {
			return {
				ok: false,
				reason: "unavailable",
				message: "configured bookmarks profile path not found",
			};
		}
		if (discovery.files.length === 0) {
			return {
				ok: false,
				reason: "unavailable",
				message: "no Chromium Bookmarks files found",
			};
		}

		const maxDocuments = this.options.maxDocuments ?? DEFAULT_MAX_DOCUMENTS;
		const folderFilters = (this.options.folders ?? []).map(normalizeFolderFilter).filter((entry) => entry.length > 0);
		const documents: ConnectorDocument[] = [];
		const warnings: string[] = [];
		const seenDocIds = new Set<string>();
		let failedFiles = 0;
		let parseErrors = 0;
		let permissionErrors = 0;

		for (const [index, file] of discovery.files.entries()) {
			if (signal?.aborted) {
				return { ok: false, reason: "unavailable", message: "bookmark fetch aborted" };
			}
			if (documents.length >= maxDocuments) break;

			let rawText: string;
			try {
				rawText = readFileSync(file.filePath, "utf8");
			} catch (error) {
				failedFiles += 1;
				const code = (error as NodeJS.ErrnoException | undefined)?.code;
				if (code === "EACCES" || code === "EPERM") {
					permissionErrors += 1;
					warnings.push(`bookmarks source ${index + 1} (${file.browser}/${file.profile}): permission denied`);
				} else if (code === "ENOENT") {
					warnings.push(`bookmarks source ${index + 1} (${file.browser}/${file.profile}): file not found`);
				} else if (typeof code === "string" && /^[A-Z0-9_]+$/u.test(code)) {
					warnings.push(`bookmarks source ${index + 1} (${file.browser}/${file.profile}): read failed (${code})`);
				} else {
					warnings.push(`bookmarks source ${index + 1} (${file.browser}/${file.profile}): read failed`);
				}
				continue;
			}

			let parsed: unknown;
			try {
				parsed = JSON.parse(rawText);
			} catch {
				failedFiles += 1;
				parseErrors += 1;
				warnings.push(`bookmarks source ${index + 1} (${file.browser}/${file.profile}) invalid JSON`);
				continue;
			}

			const rootRecord = asRecord(parsed);
			const roots = asRecord(rootRecord?.roots);
			if (roots === undefined) {
				failedFiles += 1;
				parseErrors += 1;
				warnings.push(`bookmarks source ${index + 1} (${file.browser}/${file.profile}) invalid JSON`);
				continue;
			}

			const visitNode = (nodeRaw: unknown, folderSegments: readonly string[], rootKey: string): void => {
				if (documents.length >= maxDocuments) return;
				const node = asRecord(nodeRaw);
				if (node === undefined) return;
				const nodeType = asString(node.type)?.toLowerCase();
				if (nodeType === "folder" || Array.isArray(node.children)) {
					const folderName = asString(node.name) ?? "folder";
					const nextFolders = [...folderSegments, folderName];
					const children = Array.isArray(node.children) ? node.children : [];
					for (const child of children) {
						if (documents.length >= maxDocuments) break;
						visitNode(child, nextFolders, rootKey);
					}
					return;
				}
				const url = asString(node.url);
				if (nodeType !== "url" || url === undefined) return;
				if (!matchesFolderFilter(folderSegments, folderFilters)) return;

				const title = asString(node.name) ?? url;
				const host = safeHostname(url);
				const guid = asString(node.guid);
				const nodeId = asString(node.id);
				const publishedAt = parseChromiumTimestampMs(node.date_added);
				const lastUsedAt = parseChromiumTimestampMs(node.date_last_used);
				const baseId = guid ?? nodeId ?? fallbackHash(file.browser, file.profile, folderSegments, url);
				const docId = uniqueDocId(`${file.browser}-${file.profile}-${baseId}`, seenDocIds);
				const folderPath = folderSegments.join("/");
				const lines = [
					title,
					`URL: ${url}`,
					`Folder: ${folderSegments.join(" / ")}`,
					`Browser: ${file.browser} (${file.profile})`,
					...(publishedAt !== undefined ? [`Added: ${new Date(publishedAt).toISOString()}`] : []),
				];
				documents.push({
					docId,
					hierarchy: [file.browser, file.profile, ...folderSegments],
					title,
					content: lines.join("\n"),
					...(publishedAt !== undefined ? { publishedAt } : {}),
					metadata: {
						url,
						browser: file.browser,
						profile: file.profile,
						folderPath,
						folders: folderSegments,
						rootKey,
						...(host !== undefined ? { host } : {}),
						...(guid !== undefined ? { guid } : {}),
						...(publishedAt !== undefined ? { addedAt: new Date(publishedAt).toISOString() } : {}),
						...(lastUsedAt !== undefined ? { lastUsedAt } : {}),
					},
				});
			};

			for (const [rootKey, rootValue] of Object.entries(roots)) {
				if (documents.length >= maxDocuments) break;
				const rootNode = asRecord(rootValue);
				if (rootNode === undefined) continue;
				const rootName = asString(rootNode.name) ?? rootKey;
				const children = Array.isArray(rootNode.children) ? rootNode.children : [];
				for (const child of children) {
					if (documents.length >= maxDocuments) break;
					visitNode(child, [rootName], rootKey);
				}
			}
		}

		if (failedFiles === discovery.files.length) {
			const reason =
				permissionErrors === failedFiles
					? "permission"
					: parseErrors === failedFiles
						? "invalid-data"
						: "unavailable";
			return {
				ok: false,
				reason,
				message: boundDiagnosticText(warnings.join("; ")),
			};
		}

		return {
			ok: true,
			documents,
			...(warnings.length > 0 ? { warnings } : {}),
		};
	}
}
