import type { DatabaseSync } from "node:sqlite";
import { sqliteTableColumns } from "../preview.ts";
import {
	enrichDiscordThreadMetadata,
	expandDiscordAllowedChannelIds,
	loadDiscordThreadParents,
} from "../skills/discrawl/threads.ts";
import type { DatasourcePreview, DatasourcePreviewMessage } from "../types.ts";

export interface CrawlerPreviewCustomReadInput {
	readonly chunkId: string;
	readonly source: string;
	readonly platform: string;
	readonly platformLabel: string;
	readonly before: number;
	readonly after: number;
	readonly fallbackSubtitle?: string;
}

export interface CrawlerPreviewSpec {
	readonly platformLabel?: string;
	readonly parseKey?: (chunkId: string) => string;
	readonly textExpression?: (db: DatabaseSync) => string;
	readonly senderExpression?: (db: DatabaseSync) => string;
	readonly fromMeExpression?: (db: DatabaseSync) => string;
	readonly systemExpression?: (db: DatabaseSync) => string;
	readonly subtitleExpression?: string;
	readonly formatTitle?: (channelName: string) => string;
	readonly formatSubtitle?: (rawSubtitle: string, anchor: Readonly<Record<string, unknown>>) => string | undefined;
	readonly createTextFormatter?: (db: DatabaseSync) => (text: string) => string;
	readonly customRead?: (db: DatabaseSync, input: CrawlerPreviewCustomReadInput) => DatasourcePreview | null;
}

export interface ResolvedChannelFilter {
	readonly channelIds: readonly string[];
	readonly enrichMetadata?: (metadata: Readonly<Record<string, string>>) => Readonly<Record<string, string>>;
}

export interface CrawlerDescriptor {
	readonly id: string;
	readonly archivePathInConfig?: boolean;
	readonly keyExpression: string;
	readonly chunkId: (key: string, metadata: Readonly<Record<string, string>>) => string;
	readonly fromClause: string;
	readonly liveWhere: string;
	readonly scopeExpression?: string;
	readonly textExpression: string;
	readonly titleExpression?: string;
	readonly epochSecondsExpression?: string;
	readonly fts: {
		readonly table: string;
		readonly joinOn: string;
		readonly extraTables?: readonly { readonly table: string; readonly joinOn: string }[];
	};
	readonly metadata: readonly { readonly sql: string; readonly key: string }[];
	readonly channelIdExpression: string;
	readonly channelNameExpression: string;
	readonly resolveChannelFilter?: (
		db: DatabaseSync,
		channelIds: readonly string[],
		channelNames: readonly string[],
	) => ResolvedChannelFilter;
	readonly hierarchy: (metadata: Readonly<Record<string, unknown>>) => readonly string[];
	readonly preview?: CrawlerPreviewSpec;
}

const str = (value: unknown): string | undefined => (typeof value === "string" && value.length > 0 ? value : undefined);

function parseSlackPreviewKey(chunkId: string): string {
	if (chunkId.includes("|")) return chunkId;
	const decimal = /^(.+)-(\d+)-(\d+)$/u.exec(chunkId);
	if (decimal?.[1] && decimal[2] && decimal[3]) return `${decimal[1]}|${decimal[2]}.${decimal[3]}`;
	const integer = /^(.+)-(\d+)$/u.exec(chunkId);
	if (integer?.[1] && integer[2]) return `${integer[1]}|${integer[2]}`;
	return chunkId;
}

function loadSlackMap(db: DatabaseSync, sql: string): Map<string, string> {
	const map = new Map<string, string>();
	try {
		const rows = db.prepare(sql).all() as readonly { readonly id?: unknown; readonly name?: unknown }[];
		for (const row of rows) {
			if (typeof row.id === "string" && typeof row.name === "string" && row.name.trim() !== "") {
				map.set(row.id, row.name.trim());
			}
		}
	} catch {}
	return map;
}

function createSlackMrkdwnFormatter(db: DatabaseSync): (text: string) => string {
	const users = loadSlackMap(db, "SELECT id, coalesce(nullif(real_name, ''), nullif(name, '')) as name FROM users");
	const channels = loadSlackMap(db, "SELECT id, name FROM channels");
	return (text: string): string =>
		text
			.replace(
				/<@([A-Z0-9]+)(?:\|([^>]+))?>/gu,
				(_match, id: string, label?: string) => `@${label?.trim() || users.get(id) || id}`,
			)
			.replace(
				/<#([A-Z0-9]+)(?:\|([^>]+))?>/gu,
				(_match, id: string, label?: string) => `#${label?.trim() || channels.get(id) || id}`,
			)
			.replace(/<!subteam\^[^|>]+(?:\|([^>]+))?>/gu, (_match, label?: string) => label?.trim() || "@team")
			.replace(/<!(here|channel|everyone)(?:\|[^>]+)?>/gu, (_match, tag: string) => `@${tag}`)
			.replace(
				/<(mailto:([^|>]+)|https?:\/\/[^|>]+)(?:\|([^>]+))?>/giu,
				(_match, target: string, mailtoAddr?: string, label?: string) => {
					if (mailtoAddr) return label?.trim() || mailtoAddr;
					const cleanLabel = label?.trim();
					if (!cleanLabel || cleanLabel === target || cleanLabel.endsWith("...") || cleanLabel.endsWith("…"))
						return target;
					return cleanLabel;
				},
			)
			.replace(/&(amp|lt|gt);/gu, (_match, entity: string) =>
				entity === "amp" ? "&" : entity === "lt" ? "<" : ">",
			);
}

function detectKakaoOwnerSenderId(db: DatabaseSync, accountHash: string | null): string | null {
	const cols = sqliteTableColumns(db, "messages");
	if (!cols.has("sender_id") || !cols.has("chat_id")) return null;
	const hasAccount = accountHash !== null && accountHash !== "" && cols.has("account_hash");
	const hasChatType = cols.has("chat_type");

	const queryTop = (directOnly: boolean): readonly { readonly sender_id?: unknown; readonly rooms?: unknown }[] => {
		const filters = ["sender_id IS NOT NULL", "sender_id <> ''"];
		const params: (string | number)[] = [];
		if (hasAccount) {
			filters.push("account_hash = ?");
			params.push(accountHash);
		}
		if (directOnly && hasChatType) filters.push("chat_type = 'direct'");
		return db
			.prepare(
				`SELECT sender_id, count(DISTINCT chat_id) as rooms FROM messages WHERE ${filters.join(" AND ")} GROUP BY sender_id ORDER BY rooms DESC, count(*) DESC LIMIT 2`,
			)
			.all(...params) as readonly { readonly sender_id?: unknown; readonly rooms?: unknown }[];
	};

	if (hasChatType) {
		const directRows = queryTop(true);
		const firstRooms = Number(directRows[0]?.rooms ?? 0);
		const secondRooms = Number(directRows[1]?.rooms ?? 0);
		if (typeof directRows[0]?.sender_id === "string" && firstRooms >= 2 && firstRooms > secondRooms) {
			return directRows[0].sender_id;
		}
	}
	const allRows = queryTop(false);
	const firstRooms = Number(allRows[0]?.rooms ?? 0);
	const secondRooms = Number(allRows[1]?.rooms ?? 0);
	if (
		typeof allRows[0]?.sender_id === "string" &&
		firstRooms >= 3 &&
		(allRows[1] === undefined || firstRooms >= secondRooms * 2)
	) {
		return allRows[0].sender_id;
	}
	return null;
}

function readKakaoPreview(db: DatabaseSync, input: CrawlerPreviewCustomReadInput): DatasourcePreview | null {
	const liveFilter =
		"length(trim(coalesce(text, ''))) > 0 and not (json_valid(text) and (json_extract(text, '$.feedType') is not null or json_extract(text, '$.csIP') is not null))";
	const chunkCols = sqliteTableColumns(db, "chunks");
	const msgCols = sqliteTableColumns(db, "messages");
	const hasChunkAccount = chunkCols.has("account_hash");
	const hasMsgSenderId = msgCols.has("sender_id");
	const chunk = db
		.prepare(
			`SELECT ${hasChunkAccount ? "account_hash, " : ""}chat_id, chat_name, started_at, ended_at FROM chunks WHERE chunk_id = ? LIMIT 1`,
		)
		.get(input.chunkId) as
		| {
				readonly account_hash?: unknown;
				readonly chat_id?: unknown;
				readonly chat_name?: unknown;
				readonly started_at?: unknown;
				readonly ended_at?: unknown;
		  }
		| undefined;
	if (
		chunk === undefined ||
		typeof chunk.chat_id !== "string" ||
		typeof chunk.started_at !== "string" ||
		typeof chunk.ended_at !== "string"
	) {
		return null;
	}
	const ownerSenderId = hasMsgSenderId
		? detectKakaoOwnerSenderId(db, typeof chunk.account_hash === "string" ? chunk.account_hash : null)
		: null;

	type KakaoRow = {
		readonly message_id?: unknown;
		readonly sender_id?: unknown;
		readonly sender_nickname?: unknown;
		readonly timestamp?: unknown;
		readonly text?: unknown;
	};
	const selectCols = hasMsgSenderId
		? "message_id, sender_id, sender_nickname, timestamp, text"
		: "message_id, '' as sender_id, sender_nickname, timestamp, text";
	const before = (
		db
			.prepare(
				`SELECT ${selectCols} FROM messages WHERE chat_id = ? AND timestamp < ? AND ${liveFilter} ORDER BY timestamp DESC, message_id DESC LIMIT ?`,
			)
			.all(chunk.chat_id, chunk.started_at, input.before) as readonly KakaoRow[]
	)
		.slice()
		.reverse();
	const center = db
		.prepare(
			`SELECT ${selectCols} FROM messages WHERE chat_id = ? AND timestamp >= ? AND timestamp <= ? AND ${liveFilter} ORDER BY timestamp ASC, message_id ASC LIMIT 40`,
		)
		.all(chunk.chat_id, chunk.started_at, chunk.ended_at) as readonly KakaoRow[];
	const after = db
		.prepare(
			`SELECT ${selectCols} FROM messages WHERE chat_id = ? AND timestamp > ? AND ${liveFilter} ORDER BY timestamp ASC, message_id ASC LIMIT ?`,
		)
		.all(chunk.chat_id, chunk.ended_at, input.after) as readonly KakaoRow[];

	const seen = new Set<string>();
	const messages: DatasourcePreviewMessage[] = [];
	for (const row of [...before, ...center, ...after]) {
		const text = typeof row.text === "string" ? row.text.trim() : "";
		if (text === "") continue;
		const id = String(row.message_id ?? `${row.timestamp ?? ""}-${messages.length}`);
		if (seen.has(id)) continue;
		seen.add(id);
		const sender =
			typeof row.sender_nickname === "string" && row.sender_nickname.trim() !== ""
				? row.sender_nickname.trim()
				: "Unknown";
		const senderId = typeof row.sender_id === "string" ? row.sender_id : "";
		const lowered = sender.toLowerCase();
		const isSelf = (ownerSenderId !== null && senderId === ownerSenderId) || lowered === "나" || lowered === "me";
		const timestamp =
			typeof row.timestamp === "string" && row.timestamp.trim() !== "" ? row.timestamp.trim() : undefined;
		const highlighted = timestamp !== undefined && timestamp >= chunk.started_at && timestamp <= chunk.ended_at;
		messages.push({
			id: `kakao-${id}`,
			sender,
			role: isSelf ? "self" : "other",
			text,
			...(timestamp !== undefined ? { timestamp } : {}),
			...(highlighted ? { highlighted: true } : {}),
		});
	}
	if (messages.length === 0) return null;
	const chatName =
		typeof chunk.chat_name === "string" && chunk.chat_name.trim() !== ""
			? chunk.chat_name.trim()
			: input.platformLabel;
	return {
		kind: "chat",
		platform: input.platform,
		platformLabel: input.platformLabel,
		title: chatName,
		...(input.fallbackSubtitle !== undefined && input.fallbackSubtitle !== ""
			? { subtitle: input.fallbackSubtitle }
			: {}),
		messages,
	};
}

const slack: CrawlerDescriptor = {
	id: "slack",
	archivePathInConfig: true,
	keyExpression: "m.channel_id || '|' || m.ts",
	chunkId: (_key, metadata) => `${metadata.channelId ?? ""}-${(metadata.timestamp ?? "").replaceAll(".", "-")}`,
	fromClause:
		"messages m left join channels c on c.id = m.channel_id and c.workspace_id = m.workspace_id " +
		"left join users u on u.id = m.user_id",
	liveWhere: "(m.deleted_ts is null or m.deleted_ts = '')",
	scopeExpression: "m.workspace_id",
	textExpression: "coalesce(nullif(m.normalized_text, ''), m.text)",
	titleExpression: "c.name",
	epochSecondsExpression: "cast(m.ts as real)",
	fts: { table: "message_fts", joinOn: "message_fts.message_key = m.channel_id || '|' || m.ts" },
	metadata: [
		{ sql: "m.channel_id", key: "channelId" },
		{ sql: "c.name", key: "channelName" },
		{ sql: "m.workspace_id", key: "workspaceId" },
		{ sql: "m.user_id", key: "userId" },
		{ sql: "coalesce(nullif(u.real_name, ''), u.name)", key: "senderName" },
		{ sql: "m.ts", key: "timestamp" },
	],
	channelIdExpression: "m.channel_id",
	channelNameExpression: "c.name",
	hierarchy: (metadata) => [
		"workspaces",
		str(metadata.workspaceId) ?? "unknown",
		"channels",
		str(metadata.channelName) ?? str(metadata.channelId) ?? "unknown",
	],
	preview: {
		platformLabel: "Slack",
		parseKey: parseSlackPreviewKey,
		textExpression: (db) =>
			sqliteTableColumns(db, "messages").has("normalized_text")
				? "coalesce(nullif(trim(m.text), ''), m.normalized_text, '')"
				: "coalesce(m.text, '')",
		senderExpression: (db) =>
			sqliteTableColumns(db, "messages").has("raw_json")
				? "coalesce(nullif(u.real_name, ''), nullif(u.name, ''), nullif(json_extract(m.raw_json, '$.bot_profile.name'), ''), nullif(json_extract(m.raw_json, '$.username'), ''), nullif(m.user_id, ''), 'Slack')"
				: "coalesce(nullif(u.real_name, ''), nullif(u.name, ''), nullif(m.user_id, ''), 'Slack')",
		systemExpression: (db) =>
			sqliteTableColumns(db, "messages").has("subtype")
				? "case when lower(coalesce(m.subtype, '')) in ('channel_join', 'channel_leave', 'channel_purpose', 'channel_topic') then 1 else 0 end"
				: "0",
		formatTitle: (name) => (name !== "" ? `#${name}` : "Slack"),
		createTextFormatter: createSlackMrkdwnFormatter,
	},
};

export const discordDescriptor: CrawlerDescriptor = {
	id: "discord",
	keyExpression: "m.id",
	chunkId: (key) => key,
	fromClause: "messages m left join channels c on c.id = m.channel_id left join guilds g on g.id = m.guild_id",
	liveWhere: "m.deleted_at is null and trim(coalesce(m.normalized_content, '')) <> ''",
	scopeExpression: "m.guild_id",
	textExpression: "case when trim(coalesce(m.content, '')) <> '' then m.content else m.normalized_content end",
	titleExpression: "c.name",
	epochSecondsExpression: "cast(strftime('%s', m.created_at) as real)",
	fts: {
		table: "message_fts",
		joinOn: "message_fts.message_id = m.id",
		extraTables: [
			{ table: "message_fts_ko", joinOn: "message_fts_ko.message_id = m.id" },
			{ table: "message_fts_ja", joinOn: "message_fts_ja.message_id = m.id" },
			{ table: "message_fts_zh", joinOn: "message_fts_zh.message_id = m.id" },
			{ table: "message_fts_ar", joinOn: "message_fts_ar.message_id = m.id" },
		],
	},
	metadata: [
		{ sql: "m.id", key: "messageId" },
		{ sql: "m.channel_id", key: "channelId" },
		{ sql: "c.name", key: "channelName" },
		{ sql: "m.guild_id", key: "guildId" },
		{ sql: "g.name", key: "guildName" },
		{ sql: "m.author_id", key: "authorId" },
		{
			sql:
				"coalesce(json_extract(m.raw_json, '$.member.nick'), " +
				"json_extract(m.raw_json, '$.author.global_name'), json_extract(m.raw_json, '$.author.username'), '')",
			key: "authorName",
		},
		{ sql: "m.created_at", key: "timestamp" },
	],
	channelIdExpression: "m.channel_id",
	channelNameExpression: "c.name",
	resolveChannelFilter: (db, channelIds, channelNames) => {
		const threadParents = loadDiscordThreadParents(db, "crawler.");
		return {
			channelIds:
				channelIds.length === 0 && channelNames.length === 0
					? []
					: [...expandDiscordAllowedChannelIds(threadParents, channelIds, channelNames)],
			enrichMetadata: (metadata) => enrichDiscordThreadMetadata(metadata, threadParents),
		};
	},
	hierarchy: (metadata) => [
		"guilds",
		str(metadata.guildName) ?? str(metadata.guildId) ?? "unknown",
		"channels",
		str(metadata.channelName) ?? str(metadata.channelId) ?? "unknown",
	],
	preview: {
		platformLabel: "Discord",
		subtitleExpression: "coalesce(g.name, '')",
		formatTitle: (name) => (name !== "" ? `#${name}` : "Discord"),
		formatSubtitle: (raw) => (raw === "" || /^Discord Desktop Guild \S+$/u.test(raw) ? undefined : raw),
	},
};

function chatCrawler(id: string): CrawlerDescriptor {
	return {
		id,
		keyExpression: "m.event_id",
		chunkId: (key) => key,
		fromClause: "messages m",
		liveWhere: "(m.deleted_at is null or m.deleted_at = 0)",
		textExpression: "coalesce(m.text, '')",
		titleExpression: "m.chat_name",
		epochSecondsExpression: "m.ts",
		fts: { table: "messages_fts", joinOn: "messages_fts.rowid = m.rowid" },
		metadata: [
			{ sql: "m.chat_jid", key: "chatId" },
			{ sql: "m.chat_name", key: "chatName" },
			{ sql: "m.sender_name", key: "senderName" },
			{ sql: "m.ts", key: "timestamp" },
		],
		channelIdExpression: "m.chat_jid",
		channelNameExpression: "m.chat_name",
		hierarchy: (metadata) => ["chats", str(metadata.chatName) ?? str(metadata.chatId) ?? "unknown"],
		preview: {
			fromMeExpression: (db) => (sqliteTableColumns(db, "messages").has("from_me") ? "coalesce(m.from_me, 0)" : "0"),
		},
	};
}

const kakao: CrawlerDescriptor = {
	id: "kakao",
	keyExpression: "m.chunk_id",
	chunkId: (key) => key,
	fromClause: "chunks m",
	liveWhere:
		"length(trim(coalesce(m.text, ''))) > 0 and not (json_valid(m.text) and (json_extract(m.text, '$.feedType') is not null or json_extract(m.text, '$.csIP') is not null))",
	textExpression: "coalesce(m.text, '')",
	titleExpression: "m.chat_name",
	epochSecondsExpression: "unixepoch(m.started_at)",
	fts: { table: "chunks_fts", joinOn: "chunks_fts.rowid = m.rowid" },
	metadata: [
		{ sql: "m.chat_id", key: "chatId" },
		{ sql: "m.chat_name", key: "chatName" },
		{ sql: "m.sender_nickname", key: "senderNickname" },
		{ sql: "m.started_at", key: "startedAt" },
		{ sql: "m.ended_at", key: "endedAt" },
	],
	channelIdExpression: "m.chat_id",
	channelNameExpression: "m.chat_name",
	hierarchy: (metadata) => ["chats", str(metadata.chatName) ?? str(metadata.chatId) ?? "unknown"],
	preview: {
		platformLabel: "KakaoTalk",
		customRead: readKakaoPreview,
	},
};

const teams: CrawlerDescriptor = {
	...chatCrawler("teams"),
	liveWhere:
		"(m.deleted_at is null or m.deleted_at = 0) and coalesce(m.content_type, '') not like 'ThreadActivity/%' and coalesce(m.content_type, '') not like 'Event/%'",
	scopeExpression: "m.account_key",
	metadata: [
		{ sql: "m.chat_jid", key: "chatId" },
		{ sql: "m.chat_name", key: "chatName" },
		{ sql: "m.sender_name", key: "senderName" },
		{ sql: "m.account_key", key: "accountKey" },
		{ sql: "m.ts", key: "timestamp" },
	],
};

const imessage: CrawlerDescriptor = {
	id: "imessage",
	keyExpression: "cast(m.source_rowid as text)",
	chunkId: (key) => key,
	fromClause:
		"messages m " +
		"left join (select message_rowid, min(chat_rowid) as chat_rowid from chat_messages where deleted_at is null group by message_rowid) cm on cm.message_rowid = m.source_rowid " +
		"left join chats c on c.source_rowid = cm.chat_rowid and c.deleted_at is null " +
		"left join handles h on h.source_rowid = m.handle_rowid and h.deleted_at is null",
	liveWhere: "m.deleted_at is null and m.date_retracted = 0 and trim(coalesce(m.text, '')) <> ''",
	textExpression: "m.text",
	titleExpression:
		"coalesce(nullif(trim(c.display_name), ''), nullif(trim(c.room_name), ''), nullif(trim(c.chat_identifier), ''), c.guid, '')",
	epochSecondsExpression:
		"case when m.date is null or m.date = 0 then null " +
		"when abs(m.date) >= 100000000000000 then (cast(m.date as real) / 1000000000.0) + 978307200.0 " +
		"when abs(m.date) >= 100000000000 then (cast(m.date as real) / 1000000.0) + 978307200.0 " +
		"else cast(m.date as real) + 978307200.0 end",
	fts: {
		table: "messages_fts",
		joinOn: "messages_fts.source_rowid = m.source_rowid",
	},
	metadata: [
		{ sql: "case when cm.chat_rowid is not null then cast(cm.chat_rowid as text) else '' end", key: "chatId" },
		{
			sql: "coalesce(nullif(trim(c.display_name), ''), nullif(trim(c.room_name), ''), nullif(trim(c.chat_identifier), ''), c.guid, '')",
			key: "chatName",
		},
		{
			sql: "case when m.is_from_me != 0 then 'me' else coalesce(nullif(trim(h.handle), ''), nullif(trim(c.display_name), ''), '') end",
			key: "senderName",
		},
		{ sql: "coalesce(m.service, '')", key: "service" },
		{
			sql:
				"case when m.date is null or m.date = 0 then '' " +
				"when abs(m.date) >= 100000000000000 then strftime('%Y-%m-%dT%H:%M:%SZ', (m.date / 1000000000) + 978307200, 'unixepoch') " +
				"when abs(m.date) >= 100000000000 then strftime('%Y-%m-%dT%H:%M:%SZ', (m.date / 1000000) + 978307200, 'unixepoch') " +
				"else strftime('%Y-%m-%dT%H:%M:%SZ', m.date + 978307200, 'unixepoch') end",
			key: "timestamp",
		},
	],
	channelIdExpression: "cast(cm.chat_rowid as text)",
	channelNameExpression:
		"coalesce(nullif(trim(c.display_name), ''), nullif(trim(c.room_name), ''), nullif(trim(c.chat_identifier), ''), c.guid, '')",
	hierarchy: (metadata) => ["chats", str(metadata.chatName) ?? str(metadata.chatId) ?? "unknown"],
	preview: {
		platformLabel: "iMessage",
		fromMeExpression: () => "coalesce(m.is_from_me, 0)",
	},
};

export const CRAWLER_DESCRIPTORS = {
	slack,
	telegram: chatCrawler("telegram"),
	whatsapp: chatCrawler("whatsapp"),
	teams,
	imessage,
	discord: discordDescriptor,
	kakao,
} as const satisfies Readonly<Record<string, CrawlerDescriptor>>;
export type SidecarCrawlerId = keyof typeof CRAWLER_DESCRIPTORS;
