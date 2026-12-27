import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { FallbackRetrievalMethod } from "../../../retrieval/fallback.ts";
import { describeRetrievalError } from "../../../retrieval/skip.ts";
import type { RetrievalMethod } from "../../../retrieval/types.ts";
import { connectorSyncTimeoutHint } from "../../connector-timeouts.ts";
import { previewCrawlerArchive } from "../../preview.ts";
import { datasourceSourcePath, matchesDatasourceScope } from "../../scope.ts";
import { CRAWLER_DESCRIPTORS } from "../../sidecar/descriptors.ts";
import { CrawlerSidecar, type CrawlerSidecarOptions, type SidecarSyncResult } from "../../sidecar/index.ts";
import { sidecarFirstMethod } from "../../sidecar/methods.ts";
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
import { LazykatokBm25Method, LazykatokHybridMethod, type LazykatokSearchClient } from "./methods.ts";
import type {
	LazykatokDoctorResult,
	LazykatokGrepOptions,
	LazykatokGrepResult,
	LazykatokIndexResult,
	LazykatokSyncResult,
} from "./types.ts";
export interface LazykatokSkillClient extends LazykatokSearchClient {
	doctor(signal?: AbortSignal): Promise<LazykatokDoctorResult>;
	sync(signal?: AbortSignal): Promise<LazykatokSyncResult>;
	index(signal?: AbortSignal): Promise<LazykatokIndexResult>;
	grep?(pattern: string, options?: LazykatokGrepOptions): Promise<LazykatokGrepResult>;
}

export interface LazykatokSkillOptions {
	readonly client: LazykatokSkillClient;
	readonly instanceId?: string;
	readonly instances?: readonly string[];
	readonly pollingIntervalMs?: number;
	readonly tags?: readonly string[];
	readonly lastIndexedAt?: number;
	readonly channelIds?: readonly string[];
	readonly channelNames?: readonly string[];
	readonly sidecar?: CrawlerSidecarOptions;
	readonly archiveDbPath?: string;
}

const KAKAO_DATASOURCE_ID = "kakao";
const KAKAO_SKILL_TYPE = "kakaotalk";
const DEFAULT_INSTANCE_ID = "default";
const DEFAULT_POLLING_INTERVAL_MS = 15 * 60 * 1000;
const DEFAULT_KAKAO_TAGS = ["kakaotalk", "personal", "pii"] as const;

export class LazykatokSkill implements DatasourceSkill {
	private readonly client: LazykatokSkillClient;
	private readonly instanceId: string;
	private readonly instances: readonly string[];
	private readonly pollingIntervalMs: number;
	private readonly tags: readonly string[];
	private readonly sidecar: CrawlerSidecar | undefined;
	private readonly archiveDbPath: string | undefined;
	private lastIndexedAt: number | undefined;

	constructor(options: LazykatokSkillOptions) {
		this.client = options.client;
		this.instanceId = options.instanceId ?? DEFAULT_INSTANCE_ID;
		this.instances =
			options.instances !== undefined && options.instances.length > 0 ? options.instances : [this.instanceId];
		this.pollingIntervalMs = options.pollingIntervalMs ?? DEFAULT_POLLING_INTERVAL_MS;
		this.tags = options.tags ?? DEFAULT_KAKAO_TAGS;
		this.lastIndexedAt = options.lastIndexedAt;
		this.archiveDbPath = options.archiveDbPath;
		this.sidecar =
			options.sidecar === undefined
				? undefined
				: new CrawlerSidecar({
						...options.sidecar,
						channelIds: options.channelIds ?? options.sidecar.channelIds ?? [],
						channelNames: options.channelNames ?? options.sidecar.channelNames ?? [],
					});
	}

	describe(): DatasourceSkillDescriptor {
		return {
			name: KAKAO_DATASOURCE_ID,
			id: KAKAO_DATASOURCE_ID,
			type: KAKAO_SKILL_TYPE,
			description: "KakaoTalk datasource via the external lazykatok CLI",
			capabilities: ["chat", "external-cli", "polling", "bm25", "semantic"],
			tags: this.tags,
			status: "active",
			requiresExternalCli: true,
			datasourceId: KAKAO_DATASOURCE_ID,
			instanceId: this.instanceId,
			instances: this.instances,
		};
	}

	polling(): PollingMetadata {
		return {
			mode: "poll",
			intervalMs: this.pollingIntervalMs,
			lastIndexedAt: this.lastIndexedAt,
		};
	}

	async index(options?: DatasourceIndexOptions): Promise<DatasourceIndexResult> {
		try {
			const doctor = await this.client.doctor(options?.signal);
			if (!doctor.ok) return this.fail("datasource-unavailable", doctor);
			const sync = await this.client.sync(options?.signal);
			if (!sync.ok) return this.fail("datasource-index-failed", sync);
			if (this.sidecar !== undefined) {
				this.lastIndexedAt = Date.now();
				return {
					ok: true,
					instanceId: this.instanceId,
					skill: KAKAO_DATASOURCE_ID,
					chunkCount: syncChunkCount(sync),
					indexedAt: this.lastIndexedAt,
					diagnostics: await this.syncSidecar(),
				};
			}
			const indexResult = await this.client.index(options?.signal);
			if (!indexResult.ok) return this.fail("datasource-index-failed", indexResult);
			this.lastIndexedAt = Date.now();
			const chunkCount =
				"data" in indexResult &&
				typeof indexResult.data === "object" &&
				indexResult.data !== null &&
				"chunkCount" in indexResult.data &&
				typeof indexResult.data.chunkCount === "number"
					? indexResult.data.chunkCount
					: 0;
			return {
				ok: true,
				instanceId: this.instanceId,
				skill: KAKAO_DATASOURCE_ID,
				chunkCount,
				indexedAt: this.lastIndexedAt,
				diagnostics: [],
			};
		} catch (error) {
			return this.fail("datasource-unavailable", {
				ok: false,
				reason: "spawn-error",
				stdout: "",
				stderr: describeRetrievalError(error),
				code: null,
			});
		}
	}

	close(): void {
		this.sidecar?.close();
	}

	async preview(source: string, options?: DatasourcePreviewOptions): Promise<DatasourcePreview | null> {
		const candidates = [
			this.sidecar?.crawlerDbPath,
			this.archiveDbPath,
			join(homedir(), "Library", "Application Support", "katok", "archive.sqlite3"),
			join(homedir(), ".katok", "archive.sqlite3"),
		].filter((candidate): candidate is string => typeof candidate === "string" && candidate.length > 0);
		const dbPath = candidates.find((candidate) => existsSync(candidate));
		if (dbPath === undefined) return null;
		return previewCrawlerArchive(dbPath, CRAWLER_DESCRIPTORS.kakao, source, {
			...options,
			platform: KAKAO_DATASOURCE_ID,
			fallbackSubtitle: `${KAKAO_DATASOURCE_ID} · ${this.instanceId}`,
		});
	}

	async grep(pattern: string, options?: DatasourceGrepOptions): Promise<readonly DatasourceGrepHit[]> {
		if (pattern.length === 0) return [];
		options?.signal?.throwIfAborted();
		const { sidecar } = this;
		if (sidecar !== undefined) {
			const descriptor = sidecar.descriptor;
			const raw = sidecar.grepExact(pattern, {
				literal: options?.literal,
				ignoreCase: options?.ignoreCase,
				context: options?.context,
				limit: options?.limit,
				maxPerMessage: options?.maxPerSource,
			});
			const out: DatasourceGrepHit[] = [];
			for (const hit of raw) {
				const chunkId = descriptor.chunkId(hit.key, hit.metadata);
				const source = datasourceSourcePath(KAKAO_DATASOURCE_ID, this.instanceId, chunkId);
				if (!matchesDatasourceScope(source, options?.scope)) continue;
				const hierarchy = descriptor.hierarchy(hit.metadata).join("/");
				const sender = hit.metadata.senderNickname;
				const label = [hierarchy, sender]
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
						datasourceId: KAKAO_DATASOURCE_ID,
						instanceId: this.instanceId,
						hierarchy,
						...(hit.publishedAt !== undefined ? { publishedAt: hit.publishedAt } : {}),
					},
				});
			}
			return out;
		}
		if (this.client.grep === undefined) return [];
		const cliResult = await this.client.grep(pattern, {
			literal: options?.literal,
			ignoreCase: options?.ignoreCase,
			context: options?.context,
			limit: options?.limit,
			maxPerChunk: options?.maxPerSource,
			signal: options?.signal,
		});
		if (!cliResult.ok) return [];
		const out: DatasourceGrepHit[] = [];
		for (const hit of cliResult.data) {
			const source = datasourceSourcePath(KAKAO_DATASOURCE_ID, this.instanceId, hit.chunkId);
			if (!matchesDatasourceScope(source, options?.scope)) continue;
			const label = [hit.chatName, hit.senderNickname].filter((v) => v.length > 0).join(" | ");
			out.push({
				source,
				content: hit.snippet,
				lineNumber: hit.lineNumber,
				lineEnd: hit.lineEnd,
				...(label.length > 0 ? { label } : {}),
				metadata: {
					datasourceId: KAKAO_DATASOURCE_ID,
					instanceId: this.instanceId,
					chunkId: hit.chunkId,
					chatId: hit.chatId,
					chatName: hit.chatName,
					senderNickname: hit.senderNickname,
					startedAt: hit.startedAt,
					endedAt: hit.endedAt,
					parentChunkIds: hit.parentChunkIds,
				},
			});
		}
		return out;
	}

	retrievalMethods(): readonly RetrievalMethod[] {
		const methodOptions = { client: this.client, instanceId: this.instanceId, tags: this.tags };
		const cliBm25 = new LazykatokBm25Method(methodOptions);
		const { sidecar } = this;
		if (sidecar === undefined)
			return [new FallbackRetrievalMethod(new LazykatokHybridMethod(methodOptions), [cliBm25])];
		return [
			sidecarFirstMethod(
				{
					sidecar,
					descriptor: sidecar.descriptor,
					datasourceId: KAKAO_DATASOURCE_ID,
					skillType: KAKAO_SKILL_TYPE,
					instanceId: this.instanceId,
					tags: this.tags,
					contentType: "chat",
				},
				cliBm25,
			),
		];
	}

	private async syncSidecar(): Promise<DatasourceDiagnostic[]> {
		if (this.sidecar === undefined || !this.sidecar.semanticEnabled) return [];
		const base = { instanceId: this.instanceId, source: KAKAO_DATASOURCE_ID } as const;
		let result: SidecarSyncResult;
		try {
			result = await this.sidecar.sync();
		} catch (error) {
			result = { ok: false, message: error instanceof Error ? error.message : String(error) };
		}
		if (!result.ok) {
			return [
				{
					code: "datasource-index-failed",
					severity: "warning",
					message: `semantic-unavailable: ${result.message}`.slice(0, 300),
					...base,
				},
			];
		}
		const diagnostics: DatasourceDiagnostic[] = [];
		if (result.skipped > 0) {
			diagnostics.push({
				code: "datasource-index-partial",
				severity: "warning",
				message: `semantic index skipped ${result.skipped} message(s) the embedder rejected; they stay searchable by BM25 and are retried when edited`,
				...base,
			});
		}
		if (result.remaining > 0) {
			diagnostics.push({
				code: "datasource-index-partial",
				severity: "info",
				message: `semantic index catching up: ${result.embedded} embedded this refresh, ${result.remaining} remaining; hybrid search uses BM25 for the rest until a later refresh`,
				...base,
			});
		}
		return diagnostics;
	}

	describeSources(): readonly SourceDescription[] {
		return this.instances.map((instanceId) => ({
			source: datasourceSourcePath(KAKAO_DATASOURCE_ID, instanceId),
			datasourceId: KAKAO_DATASOURCE_ID,
			skill: KAKAO_DATASOURCE_ID,
			instanceId,
			contentType: "chat",
			metadata: {
				datasourceId: KAKAO_DATASOURCE_ID,
				instanceId,
				tags: this.tags,
			},
		}));
	}

	skillManifest(): DatasourceSkillManifest {
		const instanceSources = this.instances
			.map((instanceId) => `- \`${datasourceSourcePath(KAKAO_DATASOURCE_ID, instanceId)}\``)
			.join("\n");
		const cadence =
			this.pollingIntervalMs > 0
				? `roughly every ${Math.round(this.pollingIntervalMs / 60000)} minute(s) when auto-refresh runs`
				: "on manual refresh only";
		return {
			name: `datasource-${KAKAO_DATASOURCE_ID}`,
			description:
				"Search indexed KakaoTalk chat history (messages, senders, room context). Use for questions about KakaoTalk conversations, decisions made in chats, or who said what.",
			content: [
				`# KakaoTalk datasource (${KAKAO_SKILL_TYPE})`,
				"",
				"This skill searches KakaoTalk chats that are indexed through the external `lazykatok` CLI. AutoRAG never reads KakaoTalk databases directly.",
				"",
				"## When to use",
				"Use this skill when the question is about KakaoTalk conversations, chat participants, or content shared inside chats.",
				"",
				"## Indexing",
				`Indexing is server-managed and refreshed ${cadence}. You do not trigger indexing; just search.`,
				"",
				"## How to search",
				`Call the dedicated \`${datasourceSearchToolName(KAKAO_DATASOURCE_ID)}\` tool with a natural-language \`query\` and \`topK\`. This datasource does not support per-source scope narrowing. Configured datasource instances:`,
				instanceSources.length > 0 ? instanceSources : "- (no configured instances)",
				"",
				"Chat/channel filtering is owned by lazykatok.",
				"",
				"## Native CLI",
				"The external `lazykatok` CLI owns the archive, index, and credentials. When the dedicated tool cannot express what you need, call lazykatok directly through `bash`:",
				'- `lazykatok grep "<pattern>" -F -i --json --limit 20` — exact literal/regex grep over synced chunks (no FTS or embeddings)',
				'- `lazykatok search bm25 "<query>" --json --limit 20` — lexical search (`semantic` mode also available)',
				"- `lazykatok chunk get <chunkId> --json` — fetch one chunk by id (chunk ids appear in result metadata)",
				"- `lazykatok chunk context <chunkId> --json` — surrounding messages of a chunk",
				"Never pass datasource virtual paths (`/kakao/...`) to bash; they are not OS paths.",
				"",
				"## Output rules",
				"Datasource source identifiers such as `/kakao/<instance>/chunks/<id>` are internal and opaque. Never put them, real file paths, account IDs, or phone numbers in the visible answer.",
			].join("\n"),
		};
	}

	private fail(
		code: DatasourceDiagnosticCode,
		result: { ok: false; reason: string; stdout?: string; stderr: string; code: number | null },
	): DatasourceIndexResult {
		const base =
			result.stderr.length > 0 ? `${result.reason}: ${result.stderr.trim().slice(0, 4000)}` : result.reason;
		const message =
			code === "datasource-index-failed" && result.reason === "timeout"
				? `${base} — ${connectorSyncTimeoutHint()}`
				: base;
		const diagnostic: DatasourceDiagnostic = {
			code,
			severity: code === "datasource-unavailable" ? "warning" : "error",
			message,
			instanceId: this.instanceId,
			source: KAKAO_DATASOURCE_ID,
		};
		return {
			ok: false,
			instanceId: this.instanceId,
			skill: KAKAO_DATASOURCE_ID,
			indexedAt: Date.now(),
			diagnostics: [diagnostic],
			error: result.reason,
			code,
			message,
		};
	}
}

function syncChunkCount(sync: LazykatokSyncResult): number {
	if (!("data" in sync) || typeof sync.data !== "object" || sync.data === null) return 0;
	const meta =
		"metadata" in sync.data && typeof sync.data.metadata === "object" && sync.data.metadata !== null
			? (sync.data.metadata as Record<string, unknown>)
			: undefined;
	if (typeof meta?.chunks === "number") return meta.chunks;
	if ("messageCount" in sync.data && typeof sync.data.messageCount === "number") return sync.data.messageCount;
	return 0;
}
