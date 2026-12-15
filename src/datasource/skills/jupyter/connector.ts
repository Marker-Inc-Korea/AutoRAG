import { type NotebookCell, parseNotebookJson, renderNotebookCell } from "../../../parser/notebook.ts";
import type {
	ConnectorDocument,
	ConnectorFailureReason,
	ConnectorFetchResult,
	DatasourceConnector,
} from "../../connector.ts";
import { asArray, asRecord, asString, parseEpochMs, resolveToken, statusToReason } from "../../http.ts";

export interface JupyterConnectorOptions {
	readonly baseUrl?: string;
	readonly root?: string;
	readonly token?: string;
	readonly tokenEnv?: string;
	readonly timeoutMs?: number;
	readonly fetchImpl?: typeof fetch;
	readonly maxNotebooks?: number;
	readonly maxDepth?: number;
}

const DEFAULT_TOKEN_ENV = "JUPYTER_TOKEN";
const DEFAULT_TIMEOUT_MS = 15_000;
const DEFAULT_MAX_NOTEBOOKS = 500;
const DEFAULT_MAX_DEPTH = 8;
const BODY_EXCERPT_CHARS = 200;

type ContentsResult =
	| { readonly ok: true; readonly model: Record<string, unknown> }
	| {
			readonly ok: false;
			readonly status?: number;
			readonly reason: ConnectorFailureReason;
			readonly message: string;
	  };

interface ContentsClient {
	get(path: string, kind: "directory" | "notebook"): Promise<ContentsResult>;
}

export class JupyterConnector implements DatasourceConnector {
	private readonly options: JupyterConnectorOptions;

	constructor(options: JupyterConnectorOptions = {}) {
		this.options = options;
	}

	async fetch(signal?: AbortSignal): Promise<ConnectorFetchResult> {
		const baseUrl = parseBaseUrl(this.options.baseUrl);
		if (baseUrl === undefined) {
			return {
				ok: false,
				reason: "not-configured",
				message: `connector.baseUrl must be an http(s) URL, got ${JSON.stringify(this.options.baseUrl ?? null)}`,
			};
		}
		const root = normalizeServerPath(this.options.root ?? "");
		if (root === undefined) {
			return {
				ok: false,
				reason: "not-configured",
				message: `connector.root must be a server-relative folder without "." or ".." segments, got ${JSON.stringify(this.options.root)}`,
			};
		}
		const client = createContentsClient(baseUrl, this.options, signal);
		const rootListing = await client.get(root, "directory");
		if (!rootListing.ok) {
			const reason = rootListing.status === 404 ? "not-configured" : rootListing.reason;
			return { ok: false, reason, message: rootListing.message };
		}
		if (rootListing.model.type !== "directory") {
			return {
				ok: false,
				reason: "not-configured",
				message: `connector.root "${root}" is a ${String(rootListing.model.type)}, not a directory`,
			};
		}

		const maxNotebooks = this.options.maxNotebooks ?? DEFAULT_MAX_NOTEBOOKS;
		const maxDepth = this.options.maxDepth ?? DEFAULT_MAX_DEPTH;
		const warnings: string[] = [];
		const notebookPaths: string[] = [];
		const pending: { readonly model: Record<string, unknown>; readonly depth: number }[] = [
			{ model: rootListing.model, depth: 0 },
		];
		while (pending.length > 0 && notebookPaths.length < maxNotebooks) {
			const { model, depth } = pending.shift() as { model: Record<string, unknown>; depth: number };
			for (const entry of sortedEntries(model)) {
				const path = asString(entry.path);
				if (path === undefined || !isWithinRoot(path, root)) {
					warnings.push(`skipped entry outside root "${root}": ${JSON.stringify(entry.path)}`);
					continue;
				}
				if (entry.type === "notebook") {
					if (notebookPaths.length < maxNotebooks) notebookPaths.push(path);
					continue;
				}
				if (entry.type !== "directory") continue;
				if (depth + 1 > maxDepth) {
					warnings.push(`skipped ${path}: deeper than maxDepth ${maxDepth}`);
					continue;
				}
				const listing = await client.get(path, "directory");
				if (!listing.ok) {
					if (listing.reason === "auth") return { ok: false, reason: "auth", message: listing.message };
					warnings.push(listing.message);
					continue;
				}
				pending.push({ model: listing.model, depth: depth + 1 });
			}
		}

		const documents: ConnectorDocument[] = [];
		for (const path of notebookPaths) {
			const notebook = await client.get(path, "notebook");
			if (!notebook.ok) {
				if (notebook.reason === "auth") return { ok: false, reason: "auth", message: notebook.message };
				warnings.push(notebook.message);
				continue;
			}
			let cells: NotebookCell[];
			try {
				cells = parseNotebookJson(notebook.model.content);
			} catch (cause) {
				warnings.push(`${path}: ${cause instanceof Error ? cause.message : String(cause)}`);
				continue;
			}
			documents.push(...cellDocuments(path, cells, parseEpochMs(notebook.model.last_modified)));
		}
		return { ok: true, documents, ...(warnings.length > 0 ? { warnings } : {}) };
	}
}

function cellDocuments(
	path: string,
	cells: readonly NotebookCell[],
	publishedAt: number | undefined,
): ConnectorDocument[] {
	const segments = path.split("/");
	return cells.flatMap((cell) => {
		const content = renderNotebookCell(cell);
		if (content.length === 0) return [];
		return [
			{
				docId: `${path}#cell-${cell.index}`,
				hierarchy: ["contents", ...segments, "cells", String(cell.index)],
				title: `${path} cell ${cell.index} (${cell.cellType})`,
				content,
				...(publishedAt !== undefined ? { publishedAt } : {}),
				metadata: { path, cellIndex: cell.index, cellType: cell.cellType },
			},
		];
	});
}

function createContentsClient(baseUrl: URL, options: JupyterConnectorOptions, signal?: AbortSignal): ContentsClient {
	const fetchImpl = options.fetchImpl ?? globalThis.fetch;
	const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
	const tokenEnv = options.tokenEnv ?? DEFAULT_TOKEN_ENV;
	const token = resolveToken(options.token, tokenEnv);
	const headers: Record<string, string> = {
		Accept: "application/json",
		...(token !== undefined ? { Authorization: `token ${token}` } : {}),
	};
	return {
		async get(path, kind) {
			const url = contentsUrl(baseUrl, path, kind);
			const label = `GET ${url.pathname}${url.search}`;
			const timeout = AbortSignal.timeout(timeoutMs);
			let response: Response;
			try {
				response = await fetchImpl(url.toString(), {
					method: "GET",
					headers,
					redirect: "error",
					signal: signal === undefined ? timeout : AbortSignal.any([timeout, signal]),
				});
			} catch (cause) {
				return { ok: false, reason: "unavailable", message: `${label} failed: ${errorText(cause)}` };
			}
			const text = await response.text().catch((cause: unknown) => `<unreadable body: ${errorText(cause)}>`);
			if (!response.ok) {
				const tokenMissing = token === undefined && response.status === 403;
				return {
					ok: false,
					status: response.status,
					reason: tokenMissing ? "auth" : statusToReason(response.status),
					message: `${label} -> HTTP ${response.status}: ${excerpt(text)}${tokenMissing ? ` (no token sent: ${tokenEnv} is unset)` : ""}`,
				};
			}
			let model: Record<string, unknown> | undefined;
			try {
				model = asRecord(JSON.parse(text));
			} catch (cause) {
				return {
					ok: false,
					reason: "invalid-data",
					message: `${label} returned invalid JSON: ${errorText(cause)}`,
				};
			}
			if (model === undefined) {
				return { ok: false, reason: "invalid-data", message: `${label} did not return a contents model` };
			}
			return { ok: true, model };
		},
	};
}

function contentsUrl(baseUrl: URL, path: string, kind: "directory" | "notebook"): URL {
	const encoded = path.length === 0 ? "" : `/${path.split("/").map(encodeURIComponent).join("/")}`;
	const url = new URL(`${baseUrl.pathname.replace(/\/+$/u, "")}/api/contents${encoded}`, baseUrl);
	url.searchParams.set("type", kind);
	url.searchParams.set("content", "1");
	return url;
}

function parseBaseUrl(value: string | undefined): URL | undefined {
	if (value === undefined || value.trim().length === 0) return undefined;
	let url: URL;
	try {
		url = new URL(value.trim());
	} catch {
		return undefined;
	}
	if (url.protocol !== "http:" && url.protocol !== "https:") return undefined;
	if (url.username.length > 0 || url.password.length > 0) return undefined;
	url.search = "";
	url.hash = "";
	return url;
}

function normalizeServerPath(value: string): string | undefined {
	const segments = value.split("/").filter((segment) => segment.length > 0);
	if (segments.some((segment) => segment === "." || segment === "..")) return undefined;
	return segments.join("/");
}

function isWithinRoot(path: string, root: string): boolean {
	const normalized = normalizeServerPath(path);
	if (normalized === undefined || normalized !== path || normalized.length === 0) return false;
	return root.length === 0 || normalized.startsWith(`${root}/`);
}

function sortedEntries(model: Record<string, unknown>): Record<string, unknown>[] {
	return asArray(model.content)
		.map(asRecord)
		.filter((entry): entry is Record<string, unknown> => entry !== undefined)
		.sort((a, b) => String(a.path).localeCompare(String(b.path)));
}

function excerpt(text: string): string {
	const compact = text.replace(/\s+/gu, " ").trim();
	return compact.length > BODY_EXCERPT_CHARS ? `${compact.slice(0, BODY_EXCERPT_CHARS)}...` : compact;
}

function errorText(cause: unknown): string {
	if (!(cause instanceof Error)) return String(cause);
	const inner = cause.cause instanceof Error ? ` (${cause.cause.message})` : "";
	return `${cause.message}${inner}`;
}
