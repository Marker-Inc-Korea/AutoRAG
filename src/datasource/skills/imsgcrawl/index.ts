import { CrawlerCliClient } from "../../crawler-client.ts";
import {
	CrawlerDatasourceSkill,
	type CrawlerDatasourceSkillOptions,
	type CrawlerSkillClient,
} from "../../crawler-skill.ts";
import type { CrawlerCliOptions, CrawlerHit, CrawlerProfile } from "../../crawler-types.ts";

/** Seconds between Unix epoch (1970-01-01) and Apple Core Data epoch (2001-01-01). */
const APPLE_EPOCH_OFFSET_SECONDS = 978_307_200;

export interface ImsgcrawlOptions extends CrawlerCliOptions {
	/** Alias for `databasePath`, matching imsgcrawl's `--archive` flag. */
	readonly archivePath?: string;
}

const IMSGCRAWL_PROFILE: CrawlerProfile = {
	binaryName: "imsgcrawl",
	allowedEnvPrefixes: ["IMSGCRAWL_"],
	syncArgs: (options) => [...syncGlobalArgs(options as ImsgcrawlOptions), "sync"],
	searchArgs: (options, query, topK) => [
		...searchGlobalArgs(options as ImsgcrawlOptions),
		"search",
		"--limit",
		String(topK),
		"--",
		query,
	],
	parseSyncCount: parseCount,
	parseHits,
};

const IMESSAGE_DEFINITION = {
	datasourceId: "imessage",
	skillType: "imessage-archive",
	description: "Apple Messages (iMessage, SMS, RCS) archive datasource via imsgcrawl",
	defaultTags: ["imessage", "chat", "personal", "pii"],
	contentType: "chat",
	manifestDescription:
		"Search archived Apple Messages (iMessage, SMS, RCS) conversations, chats, and senders. Use for questions about text messages, iMessage conversations, or who said what.",
	backendName: "imsgcrawl",
	nativeCliSearchExample: 'imsgcrawl --json search --limit 20 -- "<query>"',
} as const;

export class ImsgcrawlClient extends CrawlerCliClient {
	constructor(options: ImsgcrawlOptions = {}) {
		super(IMSGCRAWL_PROFILE, options);
	}
}

export interface ImsgcrawlSkillOptions extends Omit<CrawlerDatasourceSkillOptions, "client"> {
	readonly client?: CrawlerSkillClient;
	readonly connectorOptions?: ImsgcrawlOptions;
}

export class ImsgcrawlSkill extends CrawlerDatasourceSkill {
	constructor(options: ImsgcrawlSkillOptions = {}) {
		const { client, connectorOptions, ...skillOptions } = options;
		super(IMESSAGE_DEFINITION, {
			...skillOptions,
			client: client ?? new ImsgcrawlClient(connectorOptions),
		});
	}
}

function archiveArg(options: ImsgcrawlOptions): readonly string[] {
	const archive = options.databasePath ?? options.archivePath;
	return archive !== undefined ? ["--archive", archive] : [];
}

function syncGlobalArgs(options: ImsgcrawlOptions): readonly string[] {
	return ["--json", ...(options.sourcePath !== undefined ? ["--db", options.sourcePath] : []), ...archiveArg(options)];
}

function searchGlobalArgs(options: ImsgcrawlOptions): readonly string[] {
	return ["--json", ...archiveArg(options)];
}

function parseCount(stdout: string): number | undefined {
	const parsed = parseJson(stdout);
	if (parsed === undefined) return undefined;
	if (Array.isArray(parsed)) return parsed.length;
	if (!isRecord(parsed)) return undefined;
	for (const key of ["messages", "chat_messages", "imported", "message_count", "messageCount", "count"]) {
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
		: isRecord(parsed) && Array.isArray(parsed.items)
			? parsed.items
			: isRecord(parsed) && Array.isArray(parsed.messages)
				? parsed.messages
				: undefined;
	if (rows === undefined) return undefined;
	const hits: CrawlerHit[] = [];
	for (const [index, row] of rows.entries()) {
		if (!isRecord(row)) return undefined;
		// message_id first: matches `cast(m.source_rowid as text)` in CRAWLER_DESCRIPTORS.imessage so CLI and
		// sidecar results deduplicate into one chunk.
		const id = stringValue(row, ["message_id", "guid", "id"]);
		if (id === undefined) return undefined;
		// Prefer full unbracketed text over truncated snippet; skip empty rows.
		const content = stringValue(row, ["text", "snippet", "content"]);
		if (content === undefined) continue;
		const chatId = stringValue(row, ["chat_id"]);
		const chatName = stringValue(row, ["chat_title", "chat_name"]);
		const senderName = stringValue(row, ["sender_label", "sender_handle", "sender_name"]);
		const service = stringValue(row, ["service"]);
		const publishedAt = appleDateToEpochMs(row.date) ?? parseTimestampMs(row.timestamp);
		const timestamp =
			publishedAt !== undefined ? new Date(publishedAt).toISOString() : stringValue(row, ["timestamp"]);
		hits.push({
			id,
			content,
			score: 1 / (index + 1),
			...(chatName !== undefined ? { title: chatName } : {}),
			...(chatName !== undefined || chatId !== undefined
				? { hierarchy: ["chats", chatName ?? chatId ?? "unknown"] }
				: {}),
			...(publishedAt !== undefined ? { publishedAt } : {}),
			metadata: {
				...(chatId !== undefined ? { chatId } : {}),
				...(chatName !== undefined ? { chatName } : {}),
				...(senderName !== undefined ? { senderName } : {}),
				...(service !== undefined ? { service } : {}),
				...(timestamp !== undefined ? { timestamp } : {}),
			},
		});
	}
	return hits;
}

/**
 * Converts an Apple Core Data timestamp (seconds, microseconds, or nanoseconds since 2001-01-01T00:00:00Z)
 * to Unix epoch milliseconds. Returns undefined for missing or zero values.
 */
function appleDateToEpochMs(raw: unknown): number | undefined {
	if (typeof raw !== "number" || !Number.isFinite(raw) || raw === 0) return undefined;
	const abs = Math.abs(raw);
	const appleSeconds = abs >= 1e14 ? raw / 1e9 : abs >= 1e11 ? raw / 1e6 : raw;
	return Math.round((appleSeconds + APPLE_EPOCH_OFFSET_SECONDS) * 1000);
}

function parseTimestampMs(raw: unknown): number | undefined {
	if (typeof raw !== "string" || raw.length === 0) return undefined;
	const parsed = Date.parse(raw);
	return Number.isFinite(parsed) ? parsed : undefined;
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
