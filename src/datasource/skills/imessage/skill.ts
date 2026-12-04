/**
 * macOS iMessage / SMS / RCS datasource skill.
 *
 * Reads `~/Library/Messages/chat.db` strictly read-only via Node's built-in `node:sqlite`,
 * decodes `attributedBody` (`typedstream`) payloads, optionally resolves contact names from
 * macOS Contacts (`AddressBook`), and maintains a workspace-local SQLite FTS5 + vector index
 * backed by AutoRAG's shared embedder. Requires no external CLI and never mutates `chat.db`.
 */

import { join } from "node:path";
import type { Embedder } from "../../../embedding/embedder.ts";
import type { RetrievalMethod } from "../../../retrieval/types.ts";
import { boundDiagnosticText, sanitizeIdSegment } from "../../connector.ts";
import { datasourceSourcePath, matchesDatasourceScope } from "../../scope.ts";
import { datasourceSearchToolName } from "../../tool-naming.ts";
import type {
	DatasourceDiagnostic,
	DatasourceDiagnosticCode,
	DatasourceGrepHit,
	DatasourceGrepOptions,
	DatasourceIndexOptions,
	DatasourceIndexResult,
	DatasourceSkill,
	DatasourceSkillDescriptor,
	DatasourceSkillManifest,
	PollingMetadata,
	SearchFilterSpec,
	SourceDescription,
} from "../../types.ts";
import { IMessageIndexStore } from "./index-store.ts";
import { imessageFirstMethod } from "./methods.ts";
import { readIMessageDatabase } from "./reader.ts";
import type { IMessageOptions } from "./types.ts";

export const IMESSAGE_DATASOURCE_ID = "imessage";
export const IMESSAGE_SKILL_TYPE = "imessage";
const DEFAULT_INSTANCE_ID = "default";
const DEFAULT_POLLING_INTERVAL_MS = 15 * 60 * 1000;
const DEFAULT_IMESSAGE_TAGS = ["imessage", "chat", "personal", "pii"] as const;

export interface IMessageSkillOptions extends IMessageOptions {
	readonly datasourceId?: string;
	readonly instanceId?: string;
	readonly instances?: readonly string[];
	readonly pollingIntervalMs?: number;
	readonly tags?: readonly string[];
	readonly lastIndexedAt?: number;
	readonly workspaceRoot?: string;
	readonly channelIds?: readonly string[];
	readonly channelNames?: readonly string[];
	/** Shared embedder for semantic + hybrid retrieval. Absent or `semantic: false` runs BM25-only. */
	readonly embedder?: Embedder;
	/** Explicit SQLite index path override (for tests); defaults under `.autorag/datasources/<name>/<instance>/imessage.sqlite`. */
	readonly indexDbPath?: string;
}

export function imessageIndexDbPath(workspaceRoot: string, registrationName: string, instanceId: string): string {
	return join(
		workspaceRoot,
		".autorag",
		"datasources",
		sanitizeIdSegment(registrationName),
		sanitizeIdSegment(instanceId),
		"imessage.sqlite",
	);
}

function resolveSemanticSettings(options: IMessageSkillOptions): {
	readonly enabled: boolean;
	readonly batchSize?: number;
	readonly maxEmbedPerSync?: number;
} {
	const setting = options.semantic;
	if (setting === false) return { enabled: false };
	if (typeof setting === "object" && setting !== null) {
		if (setting.enabled === false) return { enabled: false };
		return {
			enabled: true,
			...(setting.batchSize !== undefined ? { batchSize: setting.batchSize } : {}),
			...(setting.maxEmbedPerSync !== undefined ? { maxEmbedPerSync: setting.maxEmbedPerSync } : {}),
		};
	}
	return { enabled: true };
}

export class IMessageSkill implements DatasourceSkill {
	private readonly options: IMessageSkillOptions;
	private readonly instanceId: string;
	private readonly instances: readonly string[];
	private readonly pollingIntervalMs: number;
	private readonly tags: readonly string[];
	private readonly store: IMessageIndexStore | undefined;
	private lastIndexedAt: number | undefined;
	private lastPolledAt: number | undefined;
	private lastError: string | undefined;

	constructor(options: IMessageSkillOptions = {}) {
		this.options = options;
		this.instanceId = options.instanceId ?? DEFAULT_INSTANCE_ID;
		this.instances =
			options.instances !== undefined && options.instances.length > 0 ? options.instances : [this.instanceId];
		this.pollingIntervalMs = options.pollingIntervalMs ?? DEFAULT_POLLING_INTERVAL_MS;
		this.tags = options.tags ?? DEFAULT_IMESSAGE_TAGS;
		this.lastIndexedAt = options.lastIndexedAt;

		const registrationName = options.datasourceId ?? IMESSAGE_DATASOURCE_ID;
		const indexDbPath =
			options.indexDbPath ??
			(options.workspaceRoot === undefined
				? undefined
				: imessageIndexDbPath(options.workspaceRoot, registrationName, this.instanceId));
		if (indexDbPath !== undefined) {
			const semantic = resolveSemanticSettings(options);
			this.store = new IMessageIndexStore({
				indexDbPath,
				...(semantic.enabled && options.embedder !== undefined ? { embedder: options.embedder } : {}),
				...(semantic.batchSize !== undefined ? { batchSize: semantic.batchSize } : {}),
				...(semantic.maxEmbedPerSync !== undefined ? { maxEmbedPerSync: semantic.maxEmbedPerSync } : {}),
			});
		}
	}

	describe(): DatasourceSkillDescriptor {
		const semanticActive = this.store?.semanticEnabled === true;
		return {
			name: IMESSAGE_DATASOURCE_ID,
			id: IMESSAGE_DATASOURCE_ID,
			type: IMESSAGE_SKILL_TYPE,
			description: "macOS Messages (iMessage, SMS, RCS) datasource indexed read-only from chat.db",
			capabilities: [
				"chat",
				"polling",
				"incremental",
				"lexical",
				"bm25",
				"scoped",
				...(semanticActive ? ["semantic", "hybrid"] : []),
			],
			tags: this.tags,
			status: "active",
			datasourceId: IMESSAGE_DATASOURCE_ID,
			instanceId: this.instanceId,
			instances: this.instances,
		};
	}

	polling(): PollingMetadata {
		return {
			mode: this.pollingIntervalMs > 0 ? "poll" : "none",
			...(this.pollingIntervalMs > 0 ? { intervalMs: this.pollingIntervalMs } : {}),
			lastIndexedAt: this.lastIndexedAt,
			...(this.lastPolledAt !== undefined ? { lastPolledAt: this.lastPolledAt } : {}),
			...(this.lastError !== undefined ? { lastError: this.lastError } : {}),
		};
	}

	/** Release SQLite handles. Safe to call repeatedly. */
	close(): void {
		this.store?.close();
	}

	async index(options?: DatasourceIndexOptions): Promise<DatasourceIndexResult> {
		this.lastPolledAt = Date.now();
		if (this.store === undefined) {
			return this.fail("datasource-unavailable", "iMessage datasource requires a workspaceRoot for its local index");
		}
		try {
			options?.signal?.throwIfAborted();
			const readResult = readIMessageDatabase({
				databasePath: this.options.databasePath,
				contactsDbPath: this.options.contactsDbPath,
				channelIds: this.options.channelIds,
				channelNames: this.options.channelNames,
				includeServices: this.options.includeServices,
			});
			if (!readResult.ok) {
				const code: DatasourceDiagnosticCode =
					readResult.kind === "permission-denied"
						? "datasource-permission-denied"
						: readResult.kind === "missing"
							? "datasource-unavailable"
							: "datasource-index-failed";
				return this.fail(code, readResult.message);
			}

			const outcome = await this.store.sync(readResult.records, options?.signal);
			const indexedAt = Date.now();
			this.lastIndexedAt = indexedAt;
			this.lastError = undefined;

			const diagnostics: DatasourceDiagnostic[] = [];
			const base = { instanceId: this.instanceId, source: IMESSAGE_DATASOURCE_ID } as const;
			if (outcome.messageCount === 0) {
				diagnostics.push({
					code: "datasource-empty",
					severity: "info",
					message: "Messages database contains no indexable messages matching the current filter",
					...base,
				});
			}
			if (outcome.semantic !== undefined) {
				if (!outcome.semantic.ok) {
					diagnostics.push({
						code: "datasource-index-failed",
						severity: "warning",
						message: boundDiagnosticText(
							`semantic-unavailable: ${outcome.semantic.message ?? "embedding failed"}`,
						),
						...base,
					});
				} else {
					if (outcome.semantic.skipped > 0) {
						diagnostics.push({
							code: "datasource-index-partial",
							severity: "warning",
							message: `semantic index skipped ${outcome.semantic.skipped} message(s) the embedder rejected; they stay searchable by BM25 and are retried when edited`,
							...base,
						});
					}
					if (outcome.semantic.remaining > 0) {
						diagnostics.push({
							code: "datasource-index-partial",
							severity: "info",
							message: `semantic index catching up: ${outcome.semantic.embedded} embedded this refresh, ${outcome.semantic.remaining} remaining; hybrid search uses BM25 for the rest until a later refresh`,
							...base,
						});
					}
				}
			}

			return {
				ok: true,
				instanceId: this.instanceId,
				skill: IMESSAGE_DATASOURCE_ID,
				chunkCount: outcome.messageCount,
				indexedAt,
				diagnostics,
			};
		} catch (error) {
			if (options?.signal?.aborted) throw error;
			const message = error instanceof Error ? error.message : String(error);
			return this.fail("datasource-index-failed", message);
		}
	}

	retrievalMethods(): readonly RetrievalMethod[] {
		if (this.store === undefined) return [];
		return [
			imessageFirstMethod({
				store: this.store,
				datasourceId: IMESSAGE_DATASOURCE_ID,
				skillType: IMESSAGE_SKILL_TYPE,
				instanceId: this.instanceId,
				tags: this.tags,
			}),
		];
	}

	async searchFilters(): Promise<readonly SearchFilterSpec[]> {
		const services = this.store?.distinctServices() ?? [];
		if (services.length === 0) return [];
		return [
			{
				name: "services",
				description: "Narrow search to specific Apple Messages services (e.g. iMessage, SMS, RCS).",
				values: services.map((id) => ({ id })),
			},
		];
	}

	/** Exact substring/regex grep over indexed iMessage/SMS messages without invoking embeddings or BM25. */
	async grep(pattern: string, options?: DatasourceGrepOptions): Promise<readonly DatasourceGrepHit[]> {
		if (pattern.length === 0 || this.store === undefined) return [];
		options?.signal?.throwIfAborted();
		const raw = this.store.grepExact(pattern, {
			literal: options?.literal,
			ignoreCase: options?.ignoreCase,
			context: options?.context,
			limit: options?.limit,
			maxPerMessage: options?.maxPerSource,
		});
		const out: DatasourceGrepHit[] = [];
		for (const hit of raw) {
			const source = datasourceSourcePath(IMESSAGE_DATASOURCE_ID, this.instanceId, hit.chunkId);
			if (!matchesDatasourceScope(source, options?.scope)) continue;
			const chatLabel = hit.metadata.chatName ?? hit.metadata.chatId ?? "unknown";
			const hierarchy = `chats/${chatLabel}`;
			const label = [hierarchy, hit.metadata.senderName]
				.filter((value): value is string => typeof value === "string" && value.length > 0)
				.join(" | ");
			out.push({
				source,
				content: hit.content,
				lineNumber: hit.lineNumber,
				lineEnd: hit.lineEnd,
				...(label.length > 0 ? { label } : {}),
				metadata: {
					...hit.metadata,
					datasourceId: IMESSAGE_DATASOURCE_ID,
					instanceId: this.instanceId,
					hierarchy,
					...(hit.publishedAt !== undefined ? { publishedAt: hit.publishedAt } : {}),
				},
			});
		}
		return out;
	}

	describeSources(): readonly SourceDescription[] {
		return this.instances.map((instanceId) => ({
			source: datasourceSourcePath(IMESSAGE_DATASOURCE_ID, instanceId),
			datasourceId: IMESSAGE_DATASOURCE_ID,
			skill: IMESSAGE_DATASOURCE_ID,
			instanceId,
			contentType: "chat",
			metadata: {
				datasourceId: IMESSAGE_DATASOURCE_ID,
				instanceId,
				tags: this.tags,
			},
		}));
	}

	skillManifest(): DatasourceSkillManifest {
		const instanceSources = this.instances
			.map((instanceId) => `- \`${datasourceSourcePath(IMESSAGE_DATASOURCE_ID, instanceId)}\``)
			.join("\n");
		const cadence =
			this.pollingIntervalMs > 0
				? `roughly every ${Math.round(this.pollingIntervalMs / 60000)} minute(s) when auto-refresh runs`
				: "on manual refresh only";
		return {
			name: `datasource-${IMESSAGE_DATASOURCE_ID}`,
			description:
				"Search indexed macOS Messages history (iMessage, SMS, RCS messages, contacts, group chats, and attachment names). Use for questions about text messages, iMessage chats, or who texted what.",
			content: [
				`# iMessage datasource (${IMESSAGE_SKILL_TYPE})`,
				"",
				"This skill searches macOS Messages (iMessage, SMS, RCS) indexed read-only from `~/Library/Messages/chat.db` with BM25 and semantic retrieval. AutoRAG never modifies `chat.db` and requires no external CLI.",
				"",
				"## When to use",
				"Use this skill when the question is about iMessage, SMS, or RCS conversations, group texts, dates/appointments mentioned in text messages, or files shared through Apple Messages.",
				"",
				"## Indexing",
				`Indexing is workspace-managed and refreshed ${cadence}. macOS requires Full Disk Access for the host process to read \`~/Library/Messages/chat.db\`. You do not trigger indexing; just search.`,
				"",
				"## How to search",
				`Call the dedicated \`${datasourceSearchToolName(IMESSAGE_DATASOURCE_ID)}\` tool with a natural-language \`query\`, optional \`topK\`, optional \`since\`/\`until\` ISO-8601 time window, and optional \`services\` filter (\`iMessage\`, \`SMS\`, \`RCS\`). For exact strings, codes, or regex matches, call \`grep\` with \`path="/${IMESSAGE_DATASOURCE_ID}"\`. Configured datasource instances:`,
				instanceSources.length > 0 ? instanceSources : "- (no configured instances)",
				"",
				"Never pass datasource virtual paths (`/imessage/...`) to `bash` or `cat`; they are not OS paths.",
				"",
				"## Output rules",
				"Datasource source identifiers such as `/imessage/<instance>/chunks/<id>` are internal and opaque. Never put them, raw phone numbers, or local database paths in the visible answer unless the user asked for them.",
			].join("\n"),
		};
	}

	private fail(code: DatasourceDiagnosticCode, message: string): DatasourceIndexResult {
		const bounded = message.slice(0, 4000);
		this.lastError = bounded;
		const diagnostic: DatasourceDiagnostic = {
			code,
			severity: code === "datasource-unavailable" ? "warning" : "error",
			message: bounded,
			instanceId: this.instanceId,
			source: IMESSAGE_DATASOURCE_ID,
		};
		return {
			ok: false,
			instanceId: this.instanceId,
			skill: IMESSAGE_DATASOURCE_ID,
			indexedAt: Date.now(),
			diagnostics: [diagnostic],
			error: code,
			code,
			message: bounded,
		};
	}
}
