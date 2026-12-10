import { homedir } from "node:os";
import { join } from "node:path";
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
import { grepNotcrawlArchive } from "../../grep.ts";
import type { DatasourceGrepHit, DatasourceGrepOptions } from "../../types.ts";
import { notionHitDates, readNotcrawlPageTimes, withNotcrawlPageTimes } from "./page-times.ts";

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

export function defaultNotcrawlDatabasePath(): string {
	return join(homedir(), ".notcrawl", "notcrawl.db");
}

export class NotcrawlClient extends CrawlerCliClient {
	private readonly notcrawlDbPath: string;

	constructor(options: NotcrawlOptions = {}) {
		super(NOTCRAWL_PROFILE, options);
		this.notcrawlDbPath = options.databasePath ?? defaultNotcrawlDatabasePath();
	}

	override async search(query: string, options: CrawlerSearchOptions = {}): Promise<CrawlerSearchResult> {
		const result = await super.search(query, options);
		if (!result.ok || result.hits.length === 0) return result;
		const times = readNotcrawlPageTimes(
			this.notcrawlDbPath,
			result.hits.map((hit) => hit.id),
		);
		if (times.size === 0) return result;
		return { ...result, hits: result.hits.map((hit) => withNotcrawlPageTimes(hit, times.get(hit.id))) };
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
		super(NOTION_DEFINITION, {
			...skillOptions,
			client: client ?? new NotcrawlClient(connectorOptions),
		});
		this.notcrawlDbPath = connectorOptions?.databasePath ?? defaultNotcrawlDatabasePath();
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
		const dates = notionHitDates(
			timeValue(row, ["created_time", "created_at"]),
			timeValue(row, ["last_edited_time", "updated_at"]),
		);
		hits.push({
			id,
			content,
			score: 1 / (index + 1),
			...(title !== undefined ? { title } : {}),
			hierarchy: ["pages", ...(parentTitle !== undefined ? [parentTitle] : []), title ?? id],
			...(dates.publishedAt === undefined ? {} : { publishedAt: dates.publishedAt }),
			metadata: {
				...(title !== undefined ? { title } : {}),
				...(parentTitle !== undefined ? { parentTitle } : {}),
				...(url !== undefined ? { url } : {}),
				...dates.metadata,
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

function timeValue(record: Record<string, unknown>, keys: readonly string[]): number | undefined {
	for (const key of keys) {
		const parsed = parseTimestampMs(record[key]);
		if (parsed !== undefined && parsed > 0) return parsed;
	}
	return undefined;
}
