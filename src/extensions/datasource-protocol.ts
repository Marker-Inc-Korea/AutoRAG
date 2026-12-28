import type {
	ConnectorDocument,
	ConnectorFailureReason,
	ConnectorFetchResult,
	DatasourceConnector,
} from "../datasource/connector.ts";
import type {
	DatasourceGrepHit,
	DatasourceGrepOptions,
	DatasourcePreview,
	DatasourcePreviewOptions,
	SearchFilterSpec,
} from "../datasource/types.ts";
import type { RetrievalOptions, RetrievalResult } from "../retrieval/types.ts";
import { verifyDirectoryIntegrity } from "./integrity.ts";
import { runExtensionSubprocess } from "./sandbox.ts";
import { createExtensionSecretManager, type ExtensionSecretManager } from "./secrets.ts";
import { EXTENSION_PROTOCOL_VERSION, type ExtensionManifest, type InstalledExtensionRecord } from "./types.ts";

const INTERACTIVE_OP_TIMEOUT_MS = 30_000;
const VALID_FAILURE_REASONS = new Set<ConnectorFailureReason>([
	"not-configured",
	"auth",
	"permission",
	"rate-limited",
	"unavailable",
	"api-error",
	"invalid-data",
	"empty",
]);

export type DatasourceProtocolOp = "fetch" | "healthcheck" | "preview" | "grep" | "searchFilters" | "search";

export interface DatasourceProtocolRequest {
	readonly protocolVersion: number;
	readonly op: DatasourceProtocolOp;
	readonly extensionId: string;
	readonly config: Readonly<Record<string, unknown>>;
	readonly params?: Readonly<Record<string, unknown>>;
}

export interface ExtensionHealthcheckResult {
	readonly ok: boolean;
	readonly reason?: ConnectorFailureReason;
	readonly message: string;
	readonly details?: Readonly<Record<string, unknown>>;
}

export interface DatasourceProtocolInvokeOptions {
	readonly record: InstalledExtensionRecord;
	readonly manifest: ExtensionManifest;
	readonly op: DatasourceProtocolOp;
	readonly params?: Readonly<Record<string, unknown>>;
	readonly signal?: AbortSignal;
	readonly secrets?: ExtensionSecretManager;
	readonly env?: NodeJS.ProcessEnv;
	readonly timeoutMs?: number;
	readonly requireOsSandbox?: boolean;
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseLastJsonObject(stdout: string): Record<string, unknown> | null {
	const trimmed = stdout.trim();
	if (trimmed.length === 0) return null;
	try {
		const parsed: unknown = JSON.parse(trimmed);
		if (isRecord(parsed)) return parsed;
	} catch {}
	const lines = trimmed
		.split(/\r?\n/u)
		.map((l) => l.trim())
		.filter((l) => l.length > 0);
	for (let i = lines.length - 1; i >= 0; i -= 1) {
		try {
			const parsed: unknown = JSON.parse(lines[i]!);
			if (isRecord(parsed)) return parsed;
		} catch {}
	}
	return null;
}

function normalizeFailureReason(
	value: unknown,
	fallback: ConnectorFailureReason = "api-error",
): ConnectorFailureReason {
	if (typeof value === "string" && VALID_FAILURE_REASONS.has(value as ConnectorFailureReason)) {
		return value as ConnectorFailureReason;
	}
	return fallback;
}

function parseDocuments(raw: unknown): ConnectorDocument[] | null {
	if (!Array.isArray(raw)) return null;
	const docs: ConnectorDocument[] = [];
	for (const entry of raw) {
		if (!isRecord(entry)) return null;
		if (typeof entry.docId !== "string" || entry.docId.length === 0 || typeof entry.content !== "string") {
			return null;
		}
		const hierarchy = Array.isArray(entry.hierarchy)
			? entry.hierarchy.filter((s): s is string => typeof s === "string" && s.length > 0)
			: undefined;
		docs.push({
			docId: entry.docId,
			content: entry.content,
			...(hierarchy !== undefined && hierarchy.length > 0 ? { hierarchy } : {}),
			...(typeof entry.title === "string" ? { title: entry.title } : {}),
			...(typeof entry.publishedAt === "number" && Number.isFinite(entry.publishedAt)
				? { publishedAt: entry.publishedAt }
				: {}),
			...(entry.noSplit === true ? { noSplit: true } : {}),
			...(isRecord(entry.metadata) ? { metadata: entry.metadata } : {}),
		});
	}
	return docs;
}

export async function invokeDatasourceProtocol(
	options: DatasourceProtocolInvokeOptions,
): Promise<
	| { readonly ok: true; readonly payload: Record<string, unknown> }
	| { readonly ok: false; readonly reason: ConnectorFailureReason; readonly message: string }
> {
	const spec = options.manifest.datasource;
	if (spec === undefined) {
		return {
			ok: false,
			reason: "not-configured",
			message: `Extension "${options.manifest.id}" has no datasource spec`,
		};
	}

	if (options.record.source.type !== "local" && options.record.integrity.length > 0) {
		if (!verifyDirectoryIntegrity(options.record.installPath, options.record.integrity)) {
			return {
				ok: false,
				reason: "permission",
				message: `Extension "${options.manifest.id}" failed integrity verification; refusing to execute modified files.`,
			};
		}
	}

	const secretManager = options.secrets ?? createExtensionSecretManager();
	const { env: secretEnv } = await secretManager.resolveEnv(
		options.manifest.id,
		options.manifest.permissions.secrets,
		options.env,
	);

	const request: DatasourceProtocolRequest = {
		protocolVersion: EXTENSION_PROTOCOL_VERSION,
		op: options.op,
		extensionId: options.manifest.id,
		config: options.record.config,
		...(options.params !== undefined ? { params: options.params } : {}),
	};

	const timeoutMs = options.op === "fetch" ? options.timeoutMs : (options.timeoutMs ?? INTERACTIVE_OP_TIMEOUT_MS);

	const run = await runExtensionSubprocess({
		extensionDir: options.record.installPath,
		command: spec.command,
		permissions: options.record.approvedPermissions,
		stdin: `${JSON.stringify(request)}\n`,
		extraEnv: {
			AUTORAG_EXT_ID: options.manifest.id,
			AUTORAG_EXT_VERSION: options.manifest.version,
			AUTORAG_EXT_OP: options.op,
			AUTORAG_EXT_PROTOCOL_VERSION: String(EXTENSION_PROTOCOL_VERSION),
		},
		secretEnv,
		baseEnv: options.env,
		...(timeoutMs !== undefined ? { timeoutMs } : {}),
		...(options.signal !== undefined ? { signal: options.signal } : {}),
		...(options.requireOsSandbox !== undefined ? { requireOsSandbox: options.requireOsSandbox } : {}),
	});

	if (run.spawnError !== undefined) {
		return { ok: false, reason: "unavailable", message: run.spawnError };
	}
	if (run.timedOut) {
		return {
			ok: false,
			reason: "unavailable",
			message: `Extension "${options.manifest.id}" op "${options.op}" timed out`,
		};
	}
	const payload = parseLastJsonObject(run.stdout);
	if (payload === null) {
		const detail = run.stderr.trim() || run.stdout.trim() || `exit code ${run.exitCode ?? "unknown"}`;
		return {
			ok: false,
			reason: run.exitCode === 0 ? "invalid-data" : "unavailable",
			message: `Extension "${options.manifest.id}" returned invalid JSON (${detail})`,
		};
	}
	if (run.exitCode !== 0 && payload.ok !== false) {
		const detail =
			run.stderr.trim() || (typeof payload.message === "string" ? payload.message : `exit ${run.exitCode}`);
		return { ok: false, reason: "api-error", message: detail };
	}
	return { ok: true, payload };
}

export class StdioJsonDatasourceConnector implements DatasourceConnector {
	private readonly record: InstalledExtensionRecord;
	private readonly manifest: ExtensionManifest;
	private readonly secrets?: ExtensionSecretManager;
	private readonly env?: NodeJS.ProcessEnv;
	private readonly requireOsSandbox?: boolean;

	constructor(options: {
		readonly record: InstalledExtensionRecord;
		readonly manifest: ExtensionManifest;
		readonly secrets?: ExtensionSecretManager;
		readonly env?: NodeJS.ProcessEnv;
		readonly requireOsSandbox?: boolean;
	}) {
		this.record = options.record;
		this.manifest = options.manifest;
		this.secrets = options.secrets;
		this.env = options.env;
		this.requireOsSandbox = options.requireOsSandbox;
	}

	async fetch(signal?: AbortSignal): Promise<ConnectorFetchResult> {
		const res = await invokeDatasourceProtocol({
			record: this.record,
			manifest: this.manifest,
			op: "fetch",
			signal,
			secrets: this.secrets,
			env: this.env,
			requireOsSandbox: this.requireOsSandbox,
		});
		if (!res.ok) return { ok: false, reason: res.reason, message: res.message };
		const { payload } = res;
		if (payload.ok === false) {
			return {
				ok: false,
				reason: normalizeFailureReason(payload.reason),
				...(typeof payload.message === "string" ? { message: payload.message } : {}),
			};
		}
		const documents = parseDocuments(payload.documents);
		if (documents === null) {
			return {
				ok: false,
				reason: "invalid-data",
				message: `Extension "${this.manifest.id}" fetch payload missing valid "documents" array`,
			};
		}
		const deletedDocIds = Array.isArray(payload.deletedDocIds)
			? payload.deletedDocIds.filter((id): id is string => typeof id === "string")
			: undefined;
		const warnings = Array.isArray(payload.warnings)
			? payload.warnings.filter((w): w is string => typeof w === "string")
			: undefined;
		return {
			ok: true,
			documents,
			...(typeof payload.changed === "boolean" ? { changed: payload.changed } : {}),
			...(deletedDocIds !== undefined ? { deletedDocIds } : {}),
			...(warnings !== undefined ? { warnings } : {}),
		};
	}

	async healthcheck(signal?: AbortSignal): Promise<ExtensionHealthcheckResult> {
		const capabilities = this.manifest.datasource?.capabilities ?? ["fetch"];
		if (!capabilities.includes("healthcheck")) {
			return {
				ok: true,
				message: "Extension does not declare a custom healthcheck; manifest and permissions are valid.",
			};
		}
		const res = await invokeDatasourceProtocol({
			record: this.record,
			manifest: this.manifest,
			op: "healthcheck",
			signal,
			secrets: this.secrets,
			env: this.env,
			requireOsSandbox: this.requireOsSandbox,
		});
		if (!res.ok) {
			return { ok: false, reason: res.reason, message: res.message };
		}
		const { payload } = res;
		if (payload.ok === false) {
			return {
				ok: false,
				reason: normalizeFailureReason(payload.reason),
				message: typeof payload.message === "string" ? payload.message : "Healthcheck failed",
				...(isRecord(payload.details) ? { details: payload.details } : {}),
			};
		}
		return {
			ok: true,
			message: typeof payload.message === "string" ? payload.message : "OK",
			...(isRecord(payload.details) ? { details: payload.details } : {}),
		};
	}

	async preview(source: string, options?: DatasourcePreviewOptions): Promise<DatasourcePreview | null> {
		const res = await invokeDatasourceProtocol({
			record: this.record,
			manifest: this.manifest,
			op: "preview",
			params: {
				source,
				...(options?.before !== undefined ? { before: options.before } : {}),
				...(options?.after !== undefined ? { after: options.after } : {}),
			},
			signal: options?.signal,
			secrets: this.secrets,
			env: this.env,
			requireOsSandbox: this.requireOsSandbox,
		});
		if (!res.ok || res.payload.ok === false) return null;
		const preview = isRecord(res.payload.preview) ? res.payload.preview : null;
		if (preview === null) return null;
		if (preview.kind === "file" && typeof preview.path === "string") {
			return { kind: "file", path: preview.path };
		}
		if (
			preview.kind === "web" &&
			typeof preview.title === "string" &&
			typeof preview.url === "string" &&
			typeof preview.domain === "string" &&
			typeof preview.excerpt === "string"
		) {
			return {
				kind: "web",
				title: preview.title,
				url: preview.url,
				domain: preview.domain,
				excerpt: preview.excerpt,
				...(typeof preview.author === "string" ? { author: preview.author } : {}),
				...(typeof preview.timestamp === "string" ? { timestamp: preview.timestamp } : {}),
			};
		}
		if (preview.kind === "mail" && typeof preview.subject === "string") {
			return {
				kind: "mail",
				subject: preview.subject,
				from: Array.isArray(preview.from) ? preview.from.filter((x): x is string => typeof x === "string") : [],
				to: Array.isArray(preview.to) ? preview.to.filter((x): x is string => typeof x === "string") : [],
				cc: Array.isArray(preview.cc) ? preview.cc.filter((x): x is string => typeof x === "string") : [],
				date: typeof preview.date === "string" ? preview.date : null,
				text: typeof preview.text === "string" ? preview.text : null,
				html: typeof preview.html === "string" ? preview.html : null,
				attachments: [],
			};
		}
		if (
			preview.kind === "chat" &&
			typeof preview.platform === "string" &&
			typeof preview.platformLabel === "string" &&
			typeof preview.title === "string" &&
			Array.isArray(preview.messages)
		) {
			return preview as unknown as DatasourcePreview;
		}
		return null;
	}

	async grep(pattern: string, options?: DatasourceGrepOptions): Promise<readonly DatasourceGrepHit[] | null> {
		const res = await invokeDatasourceProtocol({
			record: this.record,
			manifest: this.manifest,
			op: "grep",
			params: {
				pattern,
				...(options?.literal !== undefined ? { literal: options.literal } : {}),
				...(options?.ignoreCase !== undefined ? { ignoreCase: options.ignoreCase } : {}),
				...(options?.context !== undefined ? { context: options.context } : {}),
				...(options?.limit !== undefined ? { limit: options.limit } : {}),
				...(options?.maxPerSource !== undefined ? { maxPerSource: options.maxPerSource } : {}),
				...(options?.scope !== undefined ? { scope: options.scope } : {}),
			},
			signal: options?.signal,
			secrets: this.secrets,
			env: this.env,
			requireOsSandbox: this.requireOsSandbox,
		});
		if (!res.ok || res.payload.ok === false || !Array.isArray(res.payload.hits)) return null;
		const hits: DatasourceGrepHit[] = [];
		for (const item of res.payload.hits) {
			if (!isRecord(item) || typeof item.source !== "string" || typeof item.content !== "string") continue;
			hits.push({
				source: item.source,
				content: item.content,
				...(typeof item.lineNumber === "number" ? { lineNumber: item.lineNumber } : {}),
				...(typeof item.lineEnd === "number" ? { lineEnd: item.lineEnd } : {}),
				...(typeof item.label === "string" ? { label: item.label } : {}),
				...(isRecord(item.metadata) ? { metadata: item.metadata } : {}),
			});
		}
		return hits;
	}

	async searchFilters(): Promise<readonly SearchFilterSpec[]> {
		const res = await invokeDatasourceProtocol({
			record: this.record,
			manifest: this.manifest,
			op: "searchFilters",
			secrets: this.secrets,
			env: this.env,
			requireOsSandbox: this.requireOsSandbox,
		});
		if (!res.ok || res.payload.ok === false || !Array.isArray(res.payload.filters)) return [];
		const filters: SearchFilterSpec[] = [];
		for (const item of res.payload.filters) {
			if (
				!isRecord(item) ||
				typeof item.name !== "string" ||
				typeof item.description !== "string" ||
				!Array.isArray(item.values)
			) {
				continue;
			}
			const values = item.values
				.filter((v): v is Record<string, unknown> => isRecord(v) && typeof v.id === "string")
				.map((v) => ({
					id: v.id as string,
					...(typeof v.detail === "string" ? { detail: v.detail } : {}),
				}));
			filters.push({ name: item.name, description: item.description, values });
		}
		return filters;
	}

	async search(query: string, options: RetrievalOptions = {}): Promise<RetrievalResult[]> {
		const res = await invokeDatasourceProtocol({
			record: this.record,
			manifest: this.manifest,
			op: "search",
			params: {
				query,
				...(options.topK !== undefined ? { topK: options.topK } : {}),
				...(options.scope !== undefined ? { scope: options.scope } : {}),
				...(options.since !== undefined ? { since: options.since } : {}),
				...(options.until !== undefined ? { until: options.until } : {}),
				...(options.filters !== undefined ? { filters: options.filters } : {}),
			},
			signal: options.signal,
			secrets: this.secrets,
			env: this.env,
			requireOsSandbox: this.requireOsSandbox,
		});
		if (!res.ok || res.payload.ok === false || !Array.isArray(res.payload.results)) return [];
		const out: RetrievalResult[] = [];
		for (const item of res.payload.results) {
			if (!isRecord(item) || typeof item.content !== "string") continue;
			const id = typeof item.id === "string" && item.id.length > 0 ? item.id : `${this.manifest.id}:${out.length}`;
			const source =
				typeof item.source === "string" && item.source.length > 0
					? item.source
					: `/${this.manifest.id}/default/chunks/${id}`;
			const score = typeof item.score === "number" && Number.isFinite(item.score) ? item.score : 1;
			out.push({
				id,
				content: item.content,
				source,
				score,
				metadata: {
					...(isRecord(item.metadata) ? item.metadata : {}),
					...(typeof item.title === "string" ? { title: item.title } : {}),
					datasourceId: this.manifest.id,
					method: `${this.manifest.id}-remote`,
				},
			});
		}
		return out;
	}
}
