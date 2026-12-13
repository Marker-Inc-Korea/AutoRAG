import { readFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, isAbsolute, join, resolve, sep } from "node:path";
import { parse as parseToml } from "smol-toml";
import { parseTimestampMs } from "../../../retrieval/time-window.ts";
import { CrawlerCliClient } from "../../crawler-client.ts";
import {
	CrawlerDatasourceSkill,
	type CrawlerDatasourceSkillOptions,
	type CrawlerSkillClient,
} from "../../crawler-skill.ts";
import type {
	CrawlerCliOptions,
	CrawlerHit,
	CrawlerProfile,
	CrawlerSearchOptions,
	CrawlerSearchResult,
} from "../../crawler-types.ts";
import { grepNotcrawlArchive, readNotcrawlPageTimestamps } from "../../grep.ts";
import type { DatasourceGrepHit, DatasourceGrepOptions } from "../../types.ts";

export interface NotcrawlOptions extends CrawlerCliOptions {}

const NOTCRAWL_PROFILE: CrawlerProfile = {
	binaryName: "notcrawl",
	allowedEnvPrefixes: ["NOTCRAWL_"],
	syncArgs: (options) => [...globalArgs(options), "sync"],
	searchArgs: (options, query, topK) => [...globalArgs(options), "search", query, "--limit", String(topK)],
	parseSyncCount: parseCount,
	parseHits,
};

const NOTION_DEFINITION = {
	datasourceId: "notion",
	skillType: "notion-archive",
	description: "Notion archive datasource via notcrawl",
	defaultTags: ["notion", "documents"],
	contentType: "document",
	manifestDescription:
		"Search archived Notion pages, databases, titles, properties, and block text. Use for questions about Notion docs and wikis.",
	backendName: "notcrawl",
	nativeCliSearchExample: 'notcrawl search "<query>" --limit 20',
} as const;

export class NotcrawlClient extends CrawlerCliClient {
	private readonly dbPath: string;

	constructor(options: NotcrawlOptions = {}) {
		super(NOTCRAWL_PROFILE, options);
		this.dbPath = resolveNotcrawlDbPath(options);
	}

	override async search(query: string, options: CrawlerSearchOptions = {}): Promise<CrawlerSearchResult> {
		const result = await super.search(query, options);
		if (!result.ok || result.hits.length === 0) return result;
		return {
			...result,
			hits: enrichNotcrawlHitsWithArchiveDates(result.hits, this.dbPath),
		};
	}
}

export interface NotionSkillOptions extends Omit<CrawlerDatasourceSkillOptions, "client"> {
	readonly client?: CrawlerSkillClient;
	readonly connectorOptions?: NotcrawlOptions;
}

export class NotionSkill extends CrawlerDatasourceSkill {
	private readonly notcrawlDbPath: string;
	private readonly notionDatasourceId: string;
	private readonly notionInstanceId: string;

	constructor(options: NotionSkillOptions = {}) {
		const { client, connectorOptions, ...skillOptions } = options;
		const notcrawlDbPath = resolveNotcrawlDbPath(connectorOptions);
		const resolvedClient =
			client === undefined
				? new NotcrawlClient(connectorOptions)
				: client instanceof NotcrawlClient
					? client
					: wrapClientWithArchiveDates(client, notcrawlDbPath);
		super(NOTION_DEFINITION, {
			...skillOptions,
			client: resolvedClient,
		});
		this.notcrawlDbPath = notcrawlDbPath;
		this.notionDatasourceId = skillOptions.datasourceId ?? NOTION_DEFINITION.datasourceId;
		this.notionInstanceId = skillOptions.instanceId ?? "default";
	}

	override async grep(pattern: string, options?: DatasourceGrepOptions): Promise<readonly DatasourceGrepHit[]> {
		if (pattern.length === 0) return [];
		options?.signal?.throwIfAborted();
		return grepNotcrawlArchive({
			dbPath: this.notcrawlDbPath,
			datasourceId: this.notionDatasourceId,
			instanceId: this.notionInstanceId,
			pattern,
			grepOptions: options,
		});
	}
}

function globalArgs(options: CrawlerCliOptions): readonly string[] {
	return options.configPath !== undefined ? ["--config", options.configPath] : [];
}

function parseCount(stdout: string): number | undefined {
	const trimmed = stdout.trim();
	if (!trimmed.startsWith("{") && !trimmed.startsWith("[")) {
		const textMatch = /\bpages=(\d+)/.exec(trimmed);
		return textMatch ? Number(textMatch[1]) : 0;
	}
	const parsed = parseJson(stdout);
	if (parsed === undefined) return undefined;
	if (Array.isArray(parsed)) return parsed.length;
	if (!isRecord(parsed)) return undefined;
	for (const key of ["pages", "page_count", "pageCount", "synced", "count"]) {
		const value = parsed[key];
		if (typeof value === "number" && Number.isFinite(value)) return value;
	}
	return 0;
}

function parseHits(stdout: string): readonly CrawlerHit[] | undefined {
	const trimmed = stdout.trim();
	if (trimmed.length > 0 && !trimmed.startsWith("{") && !trimmed.startsWith("[")) {
		return parseTabSeparatedHits(trimmed);
	}
	const parsed = parseJson(stdout);
	const rows = Array.isArray(parsed)
		? parsed
		: isRecord(parsed) && Array.isArray(parsed.results)
			? parsed.results
			: undefined;
	if (rows === undefined) return undefined;
	const hits: CrawlerHit[] = [];
	for (const [index, row] of rows.entries()) {
		if (!isRecord(row)) return undefined;
		const id = stringValue(row, ["page_id", "id"]);
		const content = stringValue(row, ["snippet", "text", "content"]);
		if (id === undefined || content === undefined) return undefined;
		const title = stringValue(row, ["title", "page_title"]);
		const parentTitle = stringValue(row, ["parent_title", "database_title"]);
		const url = stringValue(row, ["url"]);
		const created = parseTimestampField(row, ["created_time", "created_at"]);
		const lastEdited = parseTimestampField(row, ["last_edited_time", "updated_at"]);
		const publishedAt = created.ms ?? lastEdited.ms;
		hits.push({
			id,
			content,
			score: 1 / (index + 1),
			...(title !== undefined ? { title } : {}),
			hierarchy: ["pages", ...(parentTitle !== undefined ? [parentTitle] : []), title ?? id],
			...(publishedAt !== undefined ? { publishedAt } : {}),
			metadata: {
				...(title !== undefined ? { title } : {}),
				...(parentTitle !== undefined ? { parentTitle } : {}),
				...(url !== undefined ? { url } : {}),
				...(created.label !== undefined ? { createdTime: created.label } : {}),
				...(lastEdited.label !== undefined ? { lastEditedTime: lastEdited.label } : {}),
			},
		});
	}
	return hits;
}

function parseTabSeparatedHits(stdout: string): readonly CrawlerHit[] | undefined {
	const hits: CrawlerHit[] = [];
	for (const [index, line] of stdout.split("\n").entries()) {
		if (line.trim().length === 0) continue;
		const [kind, id, title, ...textParts] = line.split("\t");
		if (kind === undefined || id === undefined || id.length === 0) return undefined;
		const content = textParts.join("\t");
		const cleanTitle = (title ?? "").replace(/\\t/g, "\t").replace(/\\n/g, "\n");
		hits.push({
			id,
			content: content.replace(/\\t/g, "\t").replace(/\\n/g, "\n"),
			score: 1 / (index + 1),
			...(cleanTitle.length > 0 ? { title: cleanTitle } : {}),
			hierarchy: [kind, ...(cleanTitle.length > 0 ? [cleanTitle] : []), id],
			metadata: {
				kind,
				...(cleanTitle.length > 0 ? { title: cleanTitle } : {}),
			},
		});
	}
	return hits;
}

function parseJson(stdout: string): unknown {
	const trimmed = stdout.trim();
	if (trimmed.length === 0) return [];
	try {
		return JSON.parse(trimmed);
	} catch {
		return undefined;
	}
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function stringValue(record: Record<string, unknown>, keys: readonly string[]): string | undefined {
	for (const key of keys) {
		const value = record[key];
		if (typeof value === "string" && value.length > 0) return value;
	}
	return undefined;
}

function expandHome(path: string): string {
	if (path === "~") return homedir();
	const prefixed = path.startsWith("~/") || (sep === "\\" && path.startsWith("~\\"));
	return prefixed ? join(homedir(), path.slice(2)) : path;
}

function archivePathFromConfig(configPath?: string): string | undefined {
	if (configPath === undefined || configPath.length === 0) return undefined;
	const file = expandHome(configPath);
	try {
		const dbPath = parseToml(readFileSync(file, "utf8")).db_path;
		if (typeof dbPath !== "string" || dbPath.length === 0) return undefined;
		const expanded = expandHome(dbPath);
		return isAbsolute(expanded) ? expanded : resolve(dirname(file), expanded);
	} catch {
		return undefined;
	}
}

function resolveNotcrawlDbPath(options?: NotcrawlOptions): string {
	const configured = options?.databasePath;
	if (configured !== undefined && configured.length > 0) {
		return expandHome(configured);
	}
	return archivePathFromConfig(options?.configPath) ?? join(homedir(), ".notcrawl", "notcrawl.db");
}

function parsePositiveTimestampMs(value: unknown): number | undefined {
	const parsed = parseTimestampMs(value);
	return parsed !== undefined && parsed > 0 ? parsed : undefined;
}

function parseTimestampField(
	record: Record<string, unknown>,
	keys: readonly string[],
): { readonly ms?: number; readonly label?: string } {
	for (const key of keys) {
		const raw = record[key];
		if (raw === undefined || raw === null) continue;
		if (typeof raw === "string") {
			if (raw.length === 0) continue;
			const ms = parsePositiveTimestampMs(raw);
			return { ...(ms !== undefined ? { ms } : {}), label: raw };
		}
		if (typeof raw === "number") {
			const ms = parsePositiveTimestampMs(raw);
			if (ms !== undefined) return { ms, label: new Date(ms).toISOString() };
		}
	}
	return {};
}

function wrapClientWithArchiveDates(client: CrawlerSkillClient, dbPath: string): CrawlerSkillClient {
	return {
		sync: (signal) => client.sync(signal),
		search: async (query, options) => {
			const result = await client.search(query, options);
			if (!result.ok || result.hits.length === 0) return result;
			return {
				...result,
				hits: enrichNotcrawlHitsWithArchiveDates(result.hits, dbPath),
			};
		},
	};
}

function enrichNotcrawlHitsWithArchiveDates(hits: readonly CrawlerHit[], dbPath: string): readonly CrawlerHit[] {
	const idsToLookup: string[] = [];
	for (const hit of hits) {
		const hasCreated = hit.metadata !== undefined && stringValue(hit.metadata, ["createdTime"]) !== undefined;
		const hasEdited = hit.metadata !== undefined && stringValue(hit.metadata, ["lastEditedTime"]) !== undefined;
		if (!hasCreated || !hasEdited || hit.publishedAt === undefined) {
			idsToLookup.push(hit.id);
		}
	}
	if (idsToLookup.length === 0) return hits;

	const timestamps = readNotcrawlPageTimestamps(dbPath, idsToLookup);
	if (timestamps.size === 0) return hits;

	return hits.map((hit) => {
		const archive = timestamps.get(hit.id);
		if (archive === undefined) return hit;

		const existingCreated = hit.metadata !== undefined ? stringValue(hit.metadata, ["createdTime"]) : undefined;
		const existingEdited = hit.metadata !== undefined ? stringValue(hit.metadata, ["lastEditedTime"]) : undefined;
		const createdMs = parsePositiveTimestampMs(existingCreated) ?? archive.createdTime;
		const editedMs = parsePositiveTimestampMs(existingEdited) ?? archive.lastEditedTime;
		const publishedAt = createdMs ?? editedMs ?? hit.publishedAt;
		const createdTime =
			existingCreated ??
			(archive.createdTime !== undefined ? new Date(archive.createdTime).toISOString() : undefined);
		const lastEditedTime =
			existingEdited ??
			(archive.lastEditedTime !== undefined ? new Date(archive.lastEditedTime).toISOString() : undefined);

		return {
			...hit,
			...(publishedAt !== undefined ? { publishedAt } : {}),
			metadata: {
				...(hit.metadata ?? {}),
				...(createdTime !== undefined ? { createdTime } : {}),
				...(lastEditedTime !== undefined ? { lastEditedTime } : {}),
			},
		};
	});
}
