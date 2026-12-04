import { CrawlerCliClient } from "../../crawler-client.ts";
import {
	CrawlerDatasourceSkill,
	type CrawlerDatasourceSkillOptions,
	type CrawlerSkillClient,
} from "../../crawler-skill.ts";
import type { CrawlerCliOptions, CrawlerHit, CrawlerProfile } from "../../crawler-types.ts";

export interface TeamscrawlOptions extends CrawlerCliOptions {
	readonly leveldbPath?: string;
	readonly profile?: string;
	readonly account?: string;
}

const TEAMSCRAWL_PROFILE: CrawlerProfile = {
	binaryName: "teamscrawl",
	allowedEnvPrefixes: ["TEAMSCRAWL_"],
	syncArgs: (options) => [...globalArgs(options as TeamscrawlOptions), "sync"],
	searchArgs: (options, query, topK) => [
		...globalArgs(options as TeamscrawlOptions),
		"search",
		"--limit",
		String(topK),
		query,
	],
	parseSyncCount: parseCount,
	parseHits,
};

const TEAMS_DEFINITION = {
	datasourceId: "teams",
	skillType: "teams-archive",
	description: "Microsoft Teams archive datasource via teamscrawl",
	defaultTags: ["teams", "chat", "pii"],
	contentType: "chat",
	manifestDescription:
		"Search archived Microsoft Teams messages across chats, channels, senders, and threads. Use for questions about Teams conversations, decisions, or who said what.",
	backendName: "teamscrawl",
	nativeCliSearchExample: 'teamscrawl --json search --limit 20 "<query>"',
} as const;

export class TeamscrawlClient extends CrawlerCliClient {
	constructor(options: TeamscrawlOptions = {}) {
		super(TEAMSCRAWL_PROFILE, options);
	}
}

export interface TeamscrawlSkillOptions extends Omit<CrawlerDatasourceSkillOptions, "client"> {
	readonly client?: CrawlerSkillClient;
	readonly connectorOptions?: TeamscrawlOptions;
}

export class TeamscrawlSkill extends CrawlerDatasourceSkill {
	constructor(options: TeamscrawlSkillOptions = {}) {
		const { client, connectorOptions, ...skillOptions } = options;
		super(TEAMS_DEFINITION, {
			...skillOptions,
			client: client ?? new TeamscrawlClient(connectorOptions),
		});
	}
}

function globalArgs(options: TeamscrawlOptions): readonly string[] {
	const leveldb = options.leveldbPath ?? options.sourcePath;
	return [
		"--json",
		...(options.databasePath !== undefined ? ["--db", options.databasePath] : []),
		...(leveldb !== undefined ? ["--leveldb", leveldb] : []),
		...(options.profile !== undefined ? ["--profile", options.profile] : []),
		...(options.account !== undefined ? ["--account", options.account] : []),
	];
}

function parseCount(stdout: string): number | undefined {
	const parsed = parseJson(stdout);
	if (parsed === undefined) return undefined;
	if (Array.isArray(parsed)) return parsed.length;
	if (!isRecord(parsed)) return undefined;
	for (const key of ["messages", "imported", "message_count", "messageCount", "count"]) {
		const value = parsed[key];
		if (typeof value === "number" && Number.isFinite(value)) return value;
	}
	return 0;
}

function parseHits(stdout: string): readonly CrawlerHit[] | undefined {
	const parsed = parseJson(stdout);
	if (parsed === null) return [];
	const rows = Array.isArray(parsed)
		? parsed
		: isRecord(parsed) && Array.isArray(parsed.messages)
			? parsed.messages
			: undefined;
	if (rows === undefined) return undefined;
	const hits: CrawlerHit[] = [];
	for (const [index, row] of rows.entries()) {
		if (!isRecord(row)) return undefined;
		const id = stringValue(row, ["event_id", "message_id", "id"]);
		if (id === undefined) return undefined;
		const content = stringValue(row, ["snippet", "text", "content"]);
		if (content === undefined) continue;
		const chatId = stringValue(row, ["chat_jid", "conversation_id", "chat_id"]);
		const chatName = stringValue(row, ["chat_name"]);
		const senderName = stringValue(row, ["sender_name"]);
		const accountKey = stringValue(row, ["account_key"]);
		const timestamp = stringValue(row, ["timestamp"]);
		hits.push({
			id,
			content,
			score: 1 / (index + 1),
			...(chatName !== undefined ? { title: chatName } : {}),
			...(chatName !== undefined || chatId !== undefined
				? { hierarchy: ["chats", chatName ?? chatId ?? "unknown"] }
				: {}),
			...(timestamp !== undefined && Number.isFinite(Date.parse(timestamp))
				? { publishedAt: Date.parse(timestamp) }
				: {}),
			metadata: {
				...(chatId !== undefined ? { chatId } : {}),
				...(chatName !== undefined ? { chatName } : {}),
				...(senderName !== undefined ? { senderName } : {}),
				...(accountKey !== undefined ? { accountKey } : {}),
				...(timestamp !== undefined ? { timestamp } : {}),
			},
		});
	}
	return hits;
}

function parseJson(stdout: string): unknown {
	try {
		return JSON.parse(stdout);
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
