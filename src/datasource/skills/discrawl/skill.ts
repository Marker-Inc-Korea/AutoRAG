import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import type { RetrievalMethod } from "../../../retrieval/types.ts";
import { previewCrawlerArchive } from "../../preview.ts";
import { datasourceSourcePath, matchesDatasourceScope } from "../../scope.ts";
import { CRAWLER_DESCRIPTORS } from "../../sidecar/descriptors.ts";
import { SidecarRetrievalMethod } from "../../sidecar/methods.ts";
import { datasourceSearchToolName } from "../../tool-naming.ts";
import type {
	DatasourceDiagnostic,
	DatasourceDiagnosticCode,
	DatasourceGrepHit,
	DatasourceGrepOptions,
	DatasourceIndexOptions,
	DatasourceIndexResult,
	DatasourcePreview,
	DatasourcePreviewOptions,
	DatasourceSkill,
	DatasourceSkillDescriptor,
	DatasourceSkillManifest,
	PollingMetadata,
	SourceDescription,
} from "../../types.ts";
import type { DiscordAttachmentSyncer, DiscordAttachmentSyncResult } from "./attachments.ts";
import {
	DiscrawlFtsMethod,
	DiscrawlHybridMethod,
	type DiscrawlSearchClient,
	DiscrawlSemanticMethod,
} from "./methods.ts";
import { DiscrawlRankedMethod, type DiscrawlRankedMethodOptions } from "./ranked-method.ts";
import { DiscrawlSidecar, type DiscrawlSidecarOptions, type DiscrawlStatusClient } from "./sidecar.ts";
import { loadDiscordThreadParents } from "./threads.ts";
import type {
	DiscrawlDoctorResult,
	DiscrawlEmbedResult,
	DiscrawlFailure,
	DiscrawlSearchMode,
	DiscrawlSyncResult,
} from "./types.ts";
import { DEFAULT_DISCRAWL_EMBEDDING_MODEL, DEFAULT_DISCRAWL_MODE, ENGLISH_ONLY_EMBEDDING_MODELS } from "./types.ts";

export interface DiscrawlSkillClient extends DiscrawlSearchClient, DiscrawlStatusClient {
	doctor(signal?: AbortSignal): Promise<DiscrawlDoctorResult>;
	sync(signal?: AbortSignal): Promise<DiscrawlSyncResult>;
	embed(limit?: number, rebuild?: boolean, signal?: AbortSignal): Promise<DiscrawlEmbedResult>;
	prepareEmbeddings?(): Promise<boolean>;
}

export interface DiscrawlSkillOptions {
	readonly client: DiscrawlSkillClient;
	readonly datasourceId?: string;
	readonly instanceId?: string;
	readonly instances?: readonly string[];
	readonly pollingIntervalMs?: number;
	readonly tags?: readonly string[];
	readonly lastIndexedAt?: number;
	readonly embeddingModel?: string;
	readonly defaultMode?: DiscrawlSearchMode;
	readonly embedLimit?: number;
	readonly channelIds?: readonly string[];
	readonly channelNames?: readonly string[];
	readonly sidecar?: DiscrawlSidecarOptions;
	readonly archiveDbPath?: string;
	readonly attachments?: DiscordAttachmentSyncer;
}

const DISCORD_DATASOURCE_ID = "discord";
const DISCORD_SKILL_TYPE = "discord-archive";
const DEFAULT_INSTANCE_ID = "default";
const DEFAULT_POLLING_INTERVAL_MS = 15 * 60 * 1000;
const DEFAULT_DISCORD_TAGS = ["discord", "chat", "pii"] as const;

export class DiscrawlSkill implements DatasourceSkill {
	private readonly client: DiscrawlSkillClient;
	private readonly instanceId: string;
	private readonly instances: readonly string[];
	private readonly pollingIntervalMs: number;
	private readonly tags: readonly string[];
	private readonly embeddingModel: string;
	private readonly defaultMode: DiscrawlSearchMode;
	private readonly embedLimit: number | undefined;
	private readonly sidecar: DiscrawlSidecar | undefined;
	private readonly archiveDbPath: string | undefined;
	private readonly retrievalScope: Pick<DiscrawlRankedMethodOptions, "workspaceId" | "channelIds" | "channelNames">;
	private readonly attachments: DiscordAttachmentSyncer | undefined;
	private lastIndexedAt: number | undefined;

	constructor(options: DiscrawlSkillOptions) {
		this.client = options.client;
		this.instanceId = options.instanceId ?? DEFAULT_INSTANCE_ID;
		this.instances =
			options.instances !== undefined && options.instances.length > 0 ? options.instances : [this.instanceId];
		this.pollingIntervalMs = options.pollingIntervalMs ?? DEFAULT_POLLING_INTERVAL_MS;
		this.tags = options.tags ?? DEFAULT_DISCORD_TAGS;
		this.embeddingModel = options.embeddingModel ?? DEFAULT_DISCRAWL_EMBEDDING_MODEL;
		this.defaultMode = options.defaultMode ?? DEFAULT_DISCRAWL_MODE;
		this.embedLimit = options.embedLimit;
		this.archiveDbPath = options.archiveDbPath;
		this.attachments = options.attachments;
		this.lastIndexedAt = options.lastIndexedAt;
		this.retrievalScope = {
			workspaceId: options.sidecar?.workspaceId,
			channelIds: options.channelIds ?? options.sidecar?.channelIds,
			channelNames: options.channelNames ?? options.sidecar?.channelNames,
		};
		this.sidecar =
			options.sidecar === undefined
				? undefined
				: new DiscrawlSidecar(
						{
							...options.sidecar,
							descriptor: CRAWLER_DESCRIPTORS.discord,
							channelIds: options.channelIds ?? options.sidecar.channelIds,
							channelNames: options.channelNames ?? options.sidecar.channelNames,
						},
						this.client,
					);
	}

	describe(): DatasourceSkillDescriptor {
		return {
			name: DISCORD_DATASOURCE_ID,
			id: DISCORD_DATASOURCE_ID,
			type: DISCORD_SKILL_TYPE,
			description: "Discord datasource via the external discrawl CLI",
			capabilities: [
				"chat",
				"external-cli",
				"polling",
				"fts5",
				"semantic",
				"hybrid",
				"incremental",
				...(this.sidecar === undefined ? [] : ["bm25"]),
			],
			tags: this.tags,
			status: "active",
			requiresExternalCli: true,
			datasourceId: DISCORD_DATASOURCE_ID,
			instanceId: this.instanceId,
			instances: this.instances,
		};
	}

	polling(): PollingMetadata {
		return {
			mode: this.pollingIntervalMs > 0 ? "poll" : "none",
			...(this.pollingIntervalMs > 0 ? { intervalMs: this.pollingIntervalMs } : {}),
			lastIndexedAt: this.lastIndexedAt,
		};
	}

	async index(options?: DatasourceIndexOptions): Promise<DatasourceIndexResult> {
		const diagnostics: DatasourceDiagnostic[] = [];

		let rebuildEmbeddings = false;
		if (this.client.prepareEmbeddings !== undefined) {
			try {
				rebuildEmbeddings = await this.client.prepareEmbeddings();
			} catch {
				diagnostics.push({
					code: "datasource-index-failed",
					severity: "warning",
					message: "discrawl embedding configuration failed; semantic retrieval will fall back to FTS only",
					instanceId: this.instanceId,
					source: DISCORD_DATASOURCE_ID,
				});
			}
		}

		let doctor: DiscrawlDoctorResult;
		try {
			doctor = await this.client.doctor(options?.signal);
		} catch {
			return this.fail("datasource-unavailable", "discrawl doctor failed unexpectedly", diagnostics);
		}
		if (!doctor.ok) return this.fail(failureCode(doctor, "datasource-unavailable"), describe(doctor), diagnostics);
		const modelWarning = this.englishOnlyModelDiagnostic(doctor.data.embeddingModel ?? this.embeddingModel);
		if (modelWarning !== undefined) diagnostics.push(modelWarning);
		if (!doctor.data.databaseOk && !isDatabaseNotFound(doctor.data.metadata)) {
			return this.fail("datasource-unavailable", "discrawl archive database is not ready", diagnostics);
		}

		let sync: DiscrawlSyncResult;
		try {
			sync = await this.client.sync(options?.signal);
		} catch {
			return this.fail("datasource-index-failed", "discrawl sync failed unexpectedly", diagnostics);
		}
		if (!sync.ok) return this.fail(failureCode(sync, "datasource-index-failed"), describe(sync), diagnostics);
		if (this.attachments !== undefined) {
			diagnostics.push(await this.downloadAttachments(this.attachments, options?.signal));
		}

		if (doctor.data.embeddingsOk) {
			const embed = await this.runEmbed(rebuildEmbeddings, options?.signal);
			if (embed !== undefined) diagnostics.push(embed);
		} else {
			diagnostics.push({
				code: "datasource-index-failed",
				severity: "warning",
				message: "embeddings are not configured; semantic and hybrid retrieval will fall back to FTS only",
				instanceId: this.instanceId,
				source: DISCORD_DATASOURCE_ID,
			});
		}

		this.lastIndexedAt = Date.now();
		if (sync.data.messages === 0) {
			diagnostics.push({
				code: "datasource-empty",
				severity: "info",
				message: "discrawl sync found no new messages",
				instanceId: this.instanceId,
				source: DISCORD_DATASOURCE_ID,
			});
		}
		return {
			ok: true,
			instanceId: this.instanceId,
			skill: DISCORD_DATASOURCE_ID,
			chunkCount: sync.data.messages,
			indexedAt: this.lastIndexedAt,
			diagnostics,
		};
	}

	retrievalMethods(): readonly RetrievalMethod[] {
		const options = { client: this.client, instanceId: this.instanceId, tags: this.tags };
		const hybrid = new DiscrawlHybridMethod(options);
		const fts = new DiscrawlFtsMethod(options);
		const semantic = new DiscrawlSemanticMethod(options);
		const sidecar = this.sidecar;
		if (sidecar === undefined) {
			if (this.defaultMode === "fts") return [fts];
			if (this.defaultMode === "semantic") return [semantic];
			return [hybrid];
		}
		return [
			new DiscrawlRankedMethod({
				mode: this.defaultMode,
				lexical: new SidecarRetrievalMethod({
					sidecar: (signal) => sidecar.get(signal),
					descriptor: CRAWLER_DESCRIPTORS.discord,
					mode: "bm25",
					datasourceId: DISCORD_DATASOURCE_ID,
					skillType: DISCORD_SKILL_TYPE,
					instanceId: this.instanceId,
					tags: this.tags,
					contentType: "chat",
				}),
				nativeFts: fts,
				semantic,
				resolveThreadParents: async (signal) => {
					const resolved = await sidecar.get(signal);
					return resolved.readCrawler((db) => loadDiscordThreadParents(db, "crawler.")) ?? new Map();
				},
				...this.retrievalScope,
			}),
		];
	}

	close(): void {
		this.sidecar?.close();
	}

	async preview(source: string, options?: DatasourcePreviewOptions): Promise<DatasourcePreview | null> {
		let dbPath = this.archiveDbPath;
		if (dbPath === undefined && this.sidecar !== undefined) {
			const resolved = await this.sidecar.get(options?.signal).catch(() => undefined);
			dbPath = resolved?.crawlerDbPath;
		}
		if (dbPath === undefined && this.client.status !== undefined) {
			const status = await this.client.status(options?.signal).catch(() => undefined);
			if (status?.ok && status.data.databasePath) dbPath = status.data.databasePath;
		}
		if (dbPath === undefined || !existsSync(dbPath)) {
			const fallbacks = [
				join(homedir(), "Library", "Application Support", "discrawl", "discrawl.db"),
				join(homedir(), ".config", "discrawl", "discrawl.db"),
				join(homedir(), ".discrawl", "discrawl.db"),
			];
			dbPath = fallbacks.find((candidate) => existsSync(candidate));
		}
		if (dbPath === undefined) return null;
		return previewCrawlerArchive(dbPath, CRAWLER_DESCRIPTORS.discord, source, {
			...options,
			platform: DISCORD_DATASOURCE_ID,
			fallbackSubtitle: `${DISCORD_DATASOURCE_ID} · ${this.instanceId}`,
		});
	}

	async grep(pattern: string, options?: DatasourceGrepOptions): Promise<readonly DatasourceGrepHit[]> {
		if (this.sidecar === undefined || pattern.length === 0) return [];
		options?.signal?.throwIfAborted();
		const resolvedSidecar = await this.sidecar.get(options?.signal).catch(() => undefined);
		if (resolvedSidecar === undefined) return [];
		options?.signal?.throwIfAborted();
		const descriptor = CRAWLER_DESCRIPTORS.discord;
		const raw = resolvedSidecar.grepExact(pattern, {
			literal: options?.literal,
			ignoreCase: options?.ignoreCase,
			context: options?.context,
			limit: options?.limit,
			maxPerMessage: options?.maxPerSource,
		});
		const out: DatasourceGrepHit[] = [];
		for (const hit of raw) {
			const chunkId = descriptor.chunkId(hit.key, hit.metadata);
			const source = datasourceSourcePath(DISCORD_DATASOURCE_ID, this.instanceId, chunkId);
			if (!matchesDatasourceScope(source, options?.scope)) continue;
			const hierarchy = descriptor.hierarchy(hit.metadata).join("/");
			const author = hit.metadata.authorName;
			const label = [hierarchy, author]
				.filter((v): v is string => typeof v === "string" && v.length > 0)
				.join(" | ");
			out.push({
				source,
				content: hit.content,
				lineNumber: hit.lineNumber,
				lineEnd: hit.lineEnd,
				...(label.length > 0 ? { label } : {}),
				metadata: {
					...hit.metadata,
					datasourceId: DISCORD_DATASOURCE_ID,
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
			source: datasourceSourcePath(DISCORD_DATASOURCE_ID, instanceId),
			datasourceId: DISCORD_DATASOURCE_ID,
			skill: DISCORD_DATASOURCE_ID,
			instanceId,
			contentType: "chat",
			metadata: { datasourceId: DISCORD_DATASOURCE_ID, instanceId, tags: this.tags },
		}));
	}

	skillManifest(): DatasourceSkillManifest {
		const instanceScopes = this.instances
			.map((instanceId) => `- \`${datasourceSourcePath(DISCORD_DATASOURCE_ID, instanceId)}\``)
			.join("\n");
		const cadence =
			this.pollingIntervalMs > 0
				? `roughly every ${Math.round(this.pollingIntervalMs / 60000)} minute(s) when auto-refresh runs`
				: "on manual refresh only";
		return {
			name: `datasource-${DISCORD_DATASOURCE_ID}`,
			description:
				"Search archived Discord messages across guilds, channels, threads, and DMs. Use for questions about Discord conversations, decisions made in channels, or who said what.",
			content: [
				`# Discord datasource (${DISCORD_SKILL_TYPE})`,
				"",
				"This skill searches a Discord archive maintained by the external `discrawl` CLI. AutoRAG never calls the Discord API directly and never reads the Discord Desktop cache itself.",
				"",
				"## When to use",
				"Use this skill when the question is about Discord conversations, channel discussions, or content shared inside a guild or DM.",
				"",
				"## Indexing",
				`Indexing is server-managed and refreshed ${cadence}. Sync is incremental (cursor-based) and embeddings are queued per changed message. You do not trigger indexing; just search.`,
				"",
				"## How to search",
				`Call the dedicated \`${datasourceSearchToolName(DISCORD_DATASOURCE_ID)}\` tool with a natural-language \`query\`. Optionally pass \`topK\` and a narrowing \`scope\`. Available authorized scopes:`,
				instanceScopes.length > 0 ? instanceScopes : "- (no authorized instances)",
				"",
				"`scope` can only narrow within already-authorized scopes; it can never widen access.",
				"",
				"## Native CLI",
				"The external `discrawl` CLI owns the archive, index, and credentials. When the dedicated tool cannot express what you need, call discrawl directly through `bash`:",
				'- `discrawl --json search --mode hybrid "<query>" --limit 20` — hybrid search (`fts` and `semantic` modes also available; `--json` is a global flag placed before the subcommand)',
				'- `discrawl --json search --mode fts "<query>" --guild <guildId> --limit 20` — narrow to one guild',
				"Never pass datasource virtual paths (`/discord/...`) to bash; they are not OS paths.",
				"",
				"## Time-based questions (today, latest, recent)",
				"Search needs matching query terms. For a question such as “what came in today” or “the latest messages”, list messages by time with `discrawl messages` (it needs at least one filter):",
				"- `discrawl --json messages --since <RFC3339> --limit 200` — messages at or after a timestamp; for “today” use local midnight with its UTC offset (e.g. `2026-10-09T00:00:00+09:00`)",
				"- `discrawl --json messages --hours 24 --limit 200` (or `--days N`) — a rolling window",
				"- `discrawl --json messages --since 1970-01-01T00:00:00Z --last 20` — the newest 20 archived messages, including archives older than a year",
				"- add `--channel <id-or-name>`, `--guild <id>`, or `--dm` (local desktop DM cache) to narrow",
				"An empty window prints `null`. Run the same command without `--json` to see the newest archived timestamp, and tell the user when the archive simply has nothing that recent: it only holds what discrawl has synced or imported (wiretap captures only what Discord Desktop has cached).",
				"",
				"## Retrieval quality",
				...(this.sidecar === undefined
					? []
					: [
							`With the sidecar enabled, the configured \`defaultMode\` selects one retrieval method: \`discord-${this.defaultMode}\`. Lexical search ranks BM25 matches first and adds distinct native FTS candidates afterward. Hybrid search fuses that lexical ranking with native semantic results once, so repeated native lexical matches cannot overturn BM25 order by receiving extra votes. No additional embedding index is built.`,
							"BM25 ranks the base `message_fts` index and any tokenizer-specific language indexes discrawl built (`message_fts_ko`, `message_fts_ja`, `message_fts_zh`, `message_fts_ar`), fusing their rankings, so inflected Korean, Japanese, Chinese, or Arabic messages are ranked lexically. Native FTS supplies supplemental candidates from the same language indexes for recall. Partial backend failures are recorded in result metadata; an unavailable semantic backend leaves the lexical ranking intact.",
							"Set `connector.sidecar` to `false` to restore the separate native `discord-hybrid`, `discord-fts`, and `discord-semantic` methods, or use the native CLI directly to select another mode.",
						]),
				"Hybrid retrieval is the default. The underlying FTS index merges words across line breaks into a single token, so lexical-only search can miss terms that appear immediately after a newline; semantic recall covers that gap. Prefer natural-language queries over single exact keywords.",
				"",
				"## Output rules",
				`Source identifiers such as \`/${DISCORD_DATASOURCE_ID}/<instance>/chunks/<message-id>\` are stable Discord message ids and are traceable. Result metadata carries guild, channel, author, and timestamp; you may cite them when they help the user locate the message. Privacy is the operator's responsibility: run AutoRAG with a local LLM if results must not leave this machine.`,
			].join("\n"),
		};
	}

	private async downloadAttachments(
		attachments: DiscordAttachmentSyncer,
		signal?: AbortSignal,
	): Promise<DatasourceDiagnostic> {
		const base = { instanceId: this.instanceId, source: DISCORD_DATASOURCE_ID };
		let result: DiscordAttachmentSyncResult;
		try {
			result = await attachments.sync({ download: true, ...(signal === undefined ? {} : { signal }) });
		} catch (error) {
			const reason = error instanceof Error ? error.message : String(error);
			return {
				...base,
				code: "datasource-index-partial",
				severity: "warning",
				message: `attachment download failed: ${reason}`,
			};
		}
		if (!result.ok) {
			return {
				...base,
				code: "datasource-index-partial",
				severity: result.reason === "busy" ? "info" : "warning",
				message: `attachment download skipped: ${result.message}`,
			};
		}
		const { run, summary } = result;
		return {
			...base,
			code: "datasource-index-partial",
			severity: run.failed > 0 ? "warning" : "info",
			message:
				`attachments: fetched=${run.fetched} failed=${run.failed} skipped=${run.skipped} bytes=${run.bytes}; ` +
				`folder holds ${summary.downloaded}/${summary.total} intact, ${summary.expired} expired before download`,
		};
	}

	private async runEmbed(rebuild = false, signal?: AbortSignal): Promise<DatasourceDiagnostic | undefined> {
		let embed: DiscrawlEmbedResult;
		try {
			embed = await this.client.embed(this.embedLimit, rebuild, signal);
		} catch {
			return {
				code: "datasource-index-failed",
				severity: "warning",
				message: "discrawl embed failed unexpectedly; semantic retrieval may be stale",
				instanceId: this.instanceId,
				source: DISCORD_DATASOURCE_ID,
			};
		}
		if (!embed.ok) {
			return {
				code: "datasource-index-failed",
				severity: "warning",
				message: `discrawl embed failed (${embed.reason}); semantic retrieval may be stale`,
				instanceId: this.instanceId,
				source: DISCORD_DATASOURCE_ID,
			};
		}
		if (embed.data.failed > 0) {
			return {
				code: "datasource-index-failed",
				severity: "warning",
				message: `discrawl embed completed with ${embed.data.failed} failed message(s)`,
				instanceId: this.instanceId,
				source: DISCORD_DATASOURCE_ID,
			};
		}
		return undefined;
	}

	private englishOnlyModelDiagnostic(embeddingModel: string): DatasourceDiagnostic | undefined {
		if (!ENGLISH_ONLY_EMBEDDING_MODELS.has(embeddingModel.toLowerCase())) return undefined;
		return {
			code: "datasource-index-failed",
			severity: "warning",
			message: `embedding model "${embeddingModel}" is English-only; semantic search will be unreliable for non-English messages (prefer "${DEFAULT_DISCRAWL_EMBEDDING_MODEL}")`,
			instanceId: this.instanceId,
			source: DISCORD_DATASOURCE_ID,
		};
	}

	private fail(
		code: DatasourceDiagnosticCode,
		message: string,
		existing: readonly DatasourceDiagnostic[] = [],
	): DatasourceIndexResult {
		const diagnostic: DatasourceDiagnostic = {
			code,
			severity: code === "datasource-unavailable" || code === "datasource-empty" ? "warning" : "error",
			message,
			instanceId: this.instanceId,
			source: DISCORD_DATASOURCE_ID,
		};
		return {
			ok: false,
			instanceId: this.instanceId,
			skill: DISCORD_DATASOURCE_ID,
			indexedAt: Date.now(),
			diagnostics: [...existing, diagnostic],
			error: message,
			code,
			message,
		};
	}
}

function isDatabaseNotFound(metadata: Readonly<Record<string, unknown>> | undefined): boolean {
	const value = metadata?.database;
	return typeof value === "string" && value.trim().toLowerCase() === "not found";
}

function failureCode(failure: DiscrawlFailure, fallback: DatasourceDiagnosticCode): DatasourceDiagnosticCode {
	switch (failure.reason) {
		case "binary-missing":
		case "spawn-error":
		case "timeout":
		case "aborted":
			return "datasource-unavailable";
		case "user-token-rejected":
			return "datasource-permission-denied";
		default:
			return fallback;
	}
}

function describe(failure: DiscrawlFailure): string {
	const detail = failure.stderr.length > 0 ? `: ${failure.stderr}` : "";
	return `${failure.reason}${detail}`;
}
