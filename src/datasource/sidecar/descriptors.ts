/**
 * Declarative description of a crawler's read-only SQLite schema. The sidecar
 * engine (index.ts) is crawler-agnostic: everything that differs between
 * slacrawl, telecrawl, wacrawl and discrawl is expressed here as SQL fragments.
 *
 * Every SQL fragment is a trusted constant authored in this file. User input
 * (the search query, workspace id) is only ever bound as a parameter.
 *
 * The crawler database is opened read-only and ATTACHed; the sidecar owns a
 * separate database file, so a crawler that rebuilds, migrates, purges or
 * vacuums its own file can never lose or corrupt sidecar state.
 */

export interface CrawlerDescriptor {
	readonly id: string;
	/**
	 * True when the crawler's own TOML config (`connector.configPath`) can relocate its archive via
	 * `db_path`. The sidecar then follows that setting instead of assuming the default archive.
	 */
	readonly archivePathInConfig?: boolean;
	/** `message_key` stored in the sidecar for each row; unique per message within one crawler DB. */
	readonly keyExpression: string;
	/**
	 * Public chunk id for a stored key. MUST equal the id the crawler's CLI client derives for the
	 * same message (see each skill's `parseHits`), so the retrieval merger deduplicates a message
	 * found by both the CLI-backed and the sidecar methods.
	 */
	readonly chunkId: (key: string, metadata: Readonly<Record<string, string>>) => string;
	/** FROM + JOINs exposing alias `m` (message-like row) and any lookup aliases used below. */
	readonly fromClause: string;
	/** Row visibility predicate: excludes soft-deleted rows. May reference a `:scope` parameter when `scopeColumn` is set. */
	readonly liveWhere: string;
	/** Column that the optional workspace/account scope filters on; omitted when the crawler has one account per DB. */
	readonly scopeExpression?: string;
	/** SQL returning the embeddable/displayed body of the row. */
	readonly textExpression: string;
	/** Optional extra text prepended to the embedding input (title, channel). */
	readonly titleExpression?: string;
	/** Seconds-since-epoch expression used for `publishedAt`; omitted when unknown. */
	readonly epochSecondsExpression?: string;
	/**
	 * FTS5 relation joined to the message row. `joinOn` ties the FTS row to alias `m`;
	 * `table` is the FTS table (also the argument to bm25()).
	 */
	readonly fts: {
		readonly table: string;
		readonly joinOn: string;
		/**
		 * Optional tokenizer-specific FTS tables the crawler maintains alongside the base index
		 * (discrawl's `message_fts_<lang>`). Each table that exists in the attached archive is
		 * searched and reciprocal-rank fused with the base table, so rows only the language
		 * tokenizer can match still reach the lexical candidate list. Absent tables are ignored.
		 */
		readonly extraTables?: readonly { readonly table: string; readonly joinOn: string }[];
	};
	/** Extra result columns mapped into hit metadata: a SQL expression and the metadata key it fills. */
	readonly metadata: readonly { readonly sql: string; readonly key: string }[];
	/**
	 * SQL for the chat/channel id and name the allowlist (`channels.ids/names`) matches. Pushed into the
	 * row predicate, so excluded chats are never searched, embedded, or kept in the sidecar.
	 */
	readonly channelIdExpression: string;
	readonly channelNameExpression: string;
	/** Path-opaque label for the hierarchy: ["workspaces", ws, "channels", name] etc. */
	readonly hierarchy: (metadata: Readonly<Record<string, unknown>>) => readonly string[];
}

const str = (value: unknown): string | undefined => (typeof value === "string" && value.length > 0 ? value : undefined);

const slack: CrawlerDescriptor = {
	id: "slack",
	archivePathInConfig: true,
	keyExpression: "m.channel_id || '|' || m.ts",
	// slacrawl search emits no message id; the CLI client derives `<channel>-<ts with dots as dashes>`.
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
};

/** discrawl's FTS row refers to the stable Discord message id, independent of SQLite rowid. */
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
		// discrawl's `search.lexical.languages` adds tokenizer-specific indexes; each is fused with
		// the base index only when present, so a row the base tokenizer splits differently (for
		// example an inflected Korean message) is still ranked lexically.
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
	hierarchy: (metadata) => [
		"guilds",
		str(metadata.guildName) ?? str(metadata.guildId) ?? "unknown",
		"channels",
		str(metadata.channelName) ?? str(metadata.channelId) ?? "unknown",
	],
};

/** telecrawl and wacrawl share one message schema (`messages` + external-content `messages_fts` keyed by rowid). */
function chatCrawler(id: string): CrawlerDescriptor {
	return {
		id,
		keyExpression: "m.event_id",
		// event_id is the archive's unique message id (msg_id is only unique per chat); the CLI clients use it too.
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
