import { existsSync } from "node:fs";
import { basename } from "node:path";
import { DatabaseSync, type SQLInputValue } from "node:sqlite";
import type { CrawlerDescriptor } from "./sidecar/descriptors.ts";
import { WOMBAT_AGENT_SPECS } from "./skills/wombat/agents.ts";
import type {
	DatasourcePreview,
	DatasourcePreviewAttachment,
	DatasourcePreviewMessage,
	DatasourcePreviewMessageRole,
	DatasourcePreviewOptions,
} from "./types.ts";

const DEFAULT_BEFORE = 12;
const DEFAULT_AFTER = 12;
const DEFAULT_WOMBAT_BEFORE = 6;
const DEFAULT_WOMBAT_AFTER = 6;
const MAX_WOMBAT_TURNS = 30;
const MAX_MESSAGE_CHARS = 16_000;
const MAX_CENTER_ROWS = 40;

const PLATFORM_LABELS: Readonly<Record<string, string>> = {
	wombat: "AI Session",
	past_chats: "Past Chat",
	kakao: "KakaoTalk",
	slack: "Slack",
	discord: "Discord",
	telegram: "Telegram",
	imessage: "iMessage",
	whatsapp: "WhatsApp",
	teams: "Teams",
	lark: "Lark",
};

const AGENT_LABELS: ReadonlyMap<string, string> = (() => {
	const map = new Map<string, string>();
	for (const spec of WOMBAT_AGENT_SPECS) {
		map.set(spec.id.toLowerCase(), spec.label);
		for (const alias of spec.aliases) map.set(alias.toLowerCase(), spec.label);
	}
	return map;
})();

function toImmutableFileUri(dbPath: string): string {
	const normalized = dbPath.replaceAll("\\", "/");
	const prefixed = normalized.startsWith("/") ? normalized : `/${normalized}`;
	const encoded = prefixed.replaceAll("%", "%25").replaceAll("?", "%3F").replaceAll("#", "%23");
	return `file://${encoded}?mode=ro&immutable=1`;
}

export function openReadOnlySqlite(dbPath: string): DatabaseSync | null {
	if (!existsSync(dbPath)) return null;
	try {
		const db = new DatabaseSync(dbPath, { readOnly: true });
		db.exec("PRAGMA busy_timeout = 1000");
		db.prepare("SELECT 1").get();
		return db;
	} catch {
		if (!existsSync(`${dbPath}-wal`)) {
			try {
				const db = new DatabaseSync(toImmutableFileUri(dbPath));
				db.prepare("SELECT 1").get();
				return db;
			} catch {
				return null;
			}
		}
		try {
			const db = new DatabaseSync(dbPath);
			db.exec("PRAGMA query_only = ON");
			db.exec("PRAGMA busy_timeout = 1000");
			db.prepare("SELECT 1").get();
			return db;
		} catch {
			return null;
		}
	}
}

export function withReadOnlySqlite<T>(dbPath: string, read: (db: DatabaseSync) => T | null): T | null {
	const db = openReadOnlySqlite(dbPath);
	if (db === null) return null;
	try {
		return read(db);
	} catch {
		return null;
	} finally {
		try {
			db.close();
		} catch {}
	}
}

export function sqliteTableColumns(db: DatabaseSync, table: string): ReadonlySet<string> {
	try {
		const rows = db.prepare(`PRAGMA table_info(${table})`).all() as readonly { readonly name?: unknown }[];
		return new Set(rows.map((row) => String(row.name ?? "")));
	} catch {
		return new Set();
	}
}

export function formatPlatformLabel(platform: string, explicit?: string): string {
	if (explicit !== undefined && explicit.trim() !== "") return explicit.trim();
	const key = platform.trim().toLowerCase();
	const known = PLATFORM_LABELS[key];
	if (known !== undefined) return known;
	if (key === "") return "Chat";
	return key
		.split(/[-_\s]+/u)
		.filter(Boolean)
		.map((part) => part.slice(0, 1).toUpperCase() + part.slice(1))
		.join(" ");
}

function formatAgentLabel(agent: string): string {
	const key = agent.trim().toLowerCase();
	const known = AGENT_LABELS.get(key);
	if (known !== undefined) return known;
	return formatPlatformLabel(agent, key === "" ? "Assistant" : undefined);
}

function truncateText(raw: string): string {
	const trimmed = raw.trim();
	if (trimmed.length <= MAX_MESSAGE_CHARS) return trimmed;
	return `${trimmed.slice(0, MAX_MESSAGE_CHARS - 1)}…`;
}

function decodeSegment(segment: string): string {
	try {
		return decodeURIComponent(segment);
	} catch {
		return segment;
	}
}

export function extractPreviewChunkId(source: string): string | null {
	const normalized = source.trim().replaceAll("\\", "/");
	const chunkMatch = /\/chunks\/([^/]+)$/u.exec(normalized);
	if (chunkMatch?.[1] !== undefined) return decodeSegment(chunkMatch[1]);
	const messageMatch = /\/messages\/([^/]+)$/u.exec(normalized);
	if (messageMatch?.[1] !== undefined) return decodeSegment(messageMatch[1]);
	return null;
}

function epochToIso(value: unknown): string | undefined {
	if (typeof value === "bigint") {
		const num = Number(value);
		if (!Number.isFinite(num) || num <= 0) return undefined;
		const ms = num > 1e12 ? num : num * 1000;
		const date = new Date(ms);
		return Number.isNaN(date.getTime()) ? undefined : date.toISOString();
	}
	if (typeof value === "number") {
		if (!Number.isFinite(value) || value <= 0) return undefined;
		const ms = value > 1e12 ? value : value * 1000;
		const date = new Date(ms);
		return Number.isNaN(date.getTime()) ? undefined : date.toISOString();
	}
	if (typeof value === "string") {
		const trimmed = value.trim();
		if (trimmed === "") return undefined;
		if (/^\d{4}-\d{2}-\d{2}/u.test(trimmed)) return trimmed;
		const num = Number(trimmed);
		if (!Number.isFinite(num) || num <= 0) return trimmed;
		const ms = num > 1e12 ? num : num * 1000;
		const date = new Date(ms);
		return Number.isNaN(date.getTime()) ? undefined : date.toISOString();
	}
	return undefined;
}

function isSelfNickname(name: string): boolean {
	const lowered = name.trim().toLowerCase();
	return lowered === "나" || lowered === "me" || lowered === "you" || lowered === "self";
}

function findSenderMetadataSql(descriptor: CrawlerDescriptor): string {
	for (const candidateKey of ["senderName", "authorName", "senderNickname"]) {
		const entry = descriptor.metadata.find((column) => column.key === candidateKey);
		if (entry !== undefined) return entry.sql;
	}
	return "'Unknown'";
}

function findTimestampMetadataSql(descriptor: CrawlerDescriptor): string {
	const entry = descriptor.metadata.find((column) => column.key === "timestamp" || column.key === "startedAt");
	return entry !== undefined ? entry.sql : "null";
}

export function previewCrawlerArchive(
	dbPath: string,
	descriptor: CrawlerDescriptor,
	source: string,
	options?: DatasourcePreviewOptions & {
		readonly platform?: string;
		readonly platformLabel?: string;
		readonly fallbackSubtitle?: string;
	},
): DatasourcePreview | null {
	const chunkId = extractPreviewChunkId(source);
	if (chunkId === null) return null;
	const beforeLimit = options?.before ?? DEFAULT_BEFORE;
	const afterLimit = options?.after ?? DEFAULT_AFTER;
	const platform = options?.platform ?? descriptor.id;
	const platformLabel = formatPlatformLabel(platform, options?.platformLabel ?? descriptor.preview?.platformLabel);

	return withReadOnlySqlite(dbPath, (db): DatasourcePreview | null => {
		if (descriptor.preview?.customRead !== undefined) {
			return descriptor.preview.customRead(db, {
				chunkId,
				source,
				platform,
				platformLabel,
				before: beforeLimit,
				after: afterLimit,
				...(options?.fallbackSubtitle !== undefined ? { fallbackSubtitle: options.fallbackSubtitle } : {}),
			});
		}

		const lookupKey = descriptor.preview?.parseKey?.(chunkId) ?? chunkId;
		const epochExpr = descriptor.epochSecondsExpression;
		if (epochExpr === undefined) return null;

		const subtitleExpr = descriptor.preview?.subtitleExpression ?? "''";
		const anchorStmt = db.prepare(
			`SELECT ${descriptor.keyExpression} as k, ${descriptor.channelIdExpression} as ch_id, ` +
				`coalesce(${descriptor.channelNameExpression}, '') as ch_name, ` +
				`coalesce(${subtitleExpr}, '') as sub, ` +
				`${epochExpr} as epoch ` +
				`FROM ${descriptor.fromClause} WHERE ${descriptor.keyExpression} = ? LIMIT 1`,
		);
		const anchor = anchorStmt.get(lookupKey) as
			| {
					readonly k?: unknown;
					readonly ch_id?: unknown;
					readonly ch_name?: unknown;
					readonly sub?: unknown;
					readonly epoch?: unknown;
			  }
			| undefined;
		if (anchor === undefined || anchor.ch_id === null || anchor.ch_id === undefined) return null;
		const anchorEpoch = typeof anchor.epoch === "number" ? anchor.epoch : Number(anchor.epoch);
		if (!Number.isFinite(anchorEpoch)) return null;

		const textExpr = descriptor.preview?.textExpression?.(db) ?? descriptor.textExpression;
		const senderExpr = descriptor.preview?.senderExpression?.(db) ?? findSenderMetadataSql(descriptor);
		const fromMeExpr = descriptor.preview?.fromMeExpression?.(db) ?? "0";
		const systemExpr = descriptor.preview?.systemExpression?.(db) ?? "0";
		const tsExpr = findTimestampMetadataSql(descriptor);

		const selectClause =
			`SELECT ${descriptor.keyExpression} as k, ` +
			`coalesce(${senderExpr}, '') as sender, ` +
			`coalesce(${fromMeExpr}, 0) as from_me, ` +
			`coalesce(${systemExpr}, 0) as is_sys, ` +
			`${tsExpr} as ts_raw, ${epochExpr} as epoch, ` +
			`coalesce(${textExpr}, '') as body ` +
			`FROM ${descriptor.fromClause} ` +
			`WHERE ${descriptor.channelIdExpression} = ? AND (${descriptor.liveWhere}) AND trim(coalesce(${textExpr}, '')) <> ''`;

		type ContextRow = {
			readonly k?: unknown;
			readonly sender?: unknown;
			readonly from_me?: unknown;
			readonly is_sys?: unknown;
			readonly ts_raw?: unknown;
			readonly epoch?: unknown;
			readonly body?: unknown;
		};

		const channelParam = anchor.ch_id as SQLInputValue;
		const before = (
			db
				.prepare(`${selectClause} AND (${epochExpr}) < ? ORDER BY (${epochExpr}) DESC LIMIT ?`)
				.all(channelParam, anchorEpoch, beforeLimit) as readonly ContextRow[]
		)
			.slice()
			.reverse();
		const center = db
			.prepare(`${selectClause} AND (${epochExpr}) = ? LIMIT ?`)
			.all(channelParam, anchorEpoch, MAX_CENTER_ROWS) as readonly ContextRow[];
		const after = db
			.prepare(`${selectClause} AND (${epochExpr}) > ? ORDER BY (${epochExpr}) ASC LIMIT ?`)
			.all(channelParam, anchorEpoch, afterLimit) as readonly ContextRow[];

		const formatter = descriptor.preview?.createTextFormatter?.(db);
		const seen = new Set<string>();
		const messages: DatasourcePreviewMessage[] = [];
		const anchorKey = String(anchor.k ?? lookupKey);
		const rawChannelName = typeof anchor.ch_name === "string" ? anchor.ch_name.trim() : "";

		for (const row of [...before, ...center, ...after]) {
			const rowKey = String(row.k ?? `${row.epoch ?? ""}-${messages.length}`);
			if (seen.has(rowKey)) continue;
			seen.add(rowKey);
			const rawText = typeof row.body === "string" ? truncateText(row.body) : "";
			const text = formatter !== undefined ? formatter(rawText).trim() : rawText;
			if (text === "") continue;
			const isSystem = Number(row.is_sys ?? 0) !== 0;
			const fromMe = !isSystem && Number(row.from_me ?? 0) !== 0;
			const rawSender = typeof row.sender === "string" ? row.sender.trim() : "";
			const sender = fromMe ? rawSender || "Me" : rawSender || rawChannelName || platformLabel;
			const role: DatasourcePreviewMessageRole = isSystem
				? "system"
				: fromMe || isSelfNickname(sender)
					? "self"
					: "other";
			const timestamp = epochToIso(row.ts_raw) ?? epochToIso(row.epoch);
			const highlighted = rowKey === anchorKey;
			messages.push({
				id: `${platform}-${rowKey}`,
				sender,
				role,
				text,
				...(timestamp !== undefined ? { timestamp } : {}),
				...(highlighted ? { highlighted: true } : {}),
			});
		}

		if (messages.length === 0) return null;
		const title =
			descriptor.preview?.formatTitle?.(rawChannelName) ?? (rawChannelName !== "" ? rawChannelName : platformLabel);
		const rawSub = typeof anchor.sub === "string" ? anchor.sub.trim() : "";
		const subtitle =
			descriptor.preview?.formatSubtitle !== undefined
				? descriptor.preview.formatSubtitle(rawSub, anchor)
				: rawSub !== ""
					? rawSub
					: options?.fallbackSubtitle;

		return {
			kind: "chat",
			platform,
			platformLabel,
			title,
			...(subtitle !== undefined && subtitle.trim() !== "" ? { subtitle: subtitle.trim() } : {}),
			messages,
		};
	});
}

export function previewWombatArchive(
	catalogDbPath: string,
	source: string,
	options?: DatasourcePreviewOptions & {
		readonly platform?: string;
		readonly platformLabel?: string;
	},
): DatasourcePreview | null {
	const normalized = source.trim().replaceAll("\\", "/");
	const chunkSegment = extractPreviewChunkId(normalized);
	const grepFromChunk = chunkSegment !== null ? /^grep:(.+):L\d+$/u.exec(chunkSegment) : null;
	const grepDirect = /^grep:(.+):L\d+$/u.exec(normalized);
	const sessionMatch = /\/sessions\/(.+)$/u.exec(normalized);

	const directSessionKey =
		grepFromChunk?.[1] !== undefined
			? grepFromChunk[1]
			: grepDirect?.[1] !== undefined
				? grepDirect[1]
				: sessionMatch?.[1] !== undefined
					? decodeSegment(sessionMatch[1])
					: null;
	const chunkId = directSessionKey === null ? chunkSegment : null;

	if (chunkId === null && directSessionKey === null) return null;

	const platform = options?.platform ?? "wombat";
	const platformLabel = formatPlatformLabel(platform, options?.platformLabel);
	const beforeTurns = options?.before ?? DEFAULT_WOMBAT_BEFORE;
	const afterTurns = options?.after ?? DEFAULT_WOMBAT_AFTER;

	return withReadOnlySqlite(catalogDbPath, (db): DatasourcePreview | null => {
		let catalogKey = directSessionKey;
		let startTurn = 1;
		let endTurn = 20;

		if (chunkId !== null) {
			const chunk = db
				.prepare("SELECT catalog_key, start_turn, end_turn FROM chunks WHERE chunk_id = ? LIMIT 1")
				.get(chunkId) as
				| {
						readonly catalog_key?: unknown;
						readonly start_turn?: unknown;
						readonly end_turn?: unknown;
				  }
				| undefined;
			if (chunk === undefined || typeof chunk.catalog_key !== "string") return null;
			catalogKey = chunk.catalog_key;
			startTurn = typeof chunk.start_turn === "number" ? chunk.start_turn : 1;
			endTurn = typeof chunk.end_turn === "number" ? chunk.end_turn : startTurn;
		}
		if (catalogKey === null) return null;

		const session = db
			.prepare("SELECT agent, title, cwd FROM sessions WHERE catalog_key = ? LIMIT 1")
			.get(catalogKey) as
			| {
					readonly agent?: unknown;
					readonly title?: unknown;
					readonly cwd?: unknown;
			  }
			| undefined;
		const agentLabel =
			typeof session?.agent === "string" && session.agent.trim() !== ""
				? formatAgentLabel(session.agent)
				: "Assistant";
		const minTurn = Math.max(0, startTurn - beforeTurns);
		const maxTurn = endTurn + afterTurns;
		const turns = db
			.prepare(
				"SELECT turn_index, role, timestamp, text FROM turns WHERE catalog_key = ? AND turn_index >= ? AND turn_index <= ? ORDER BY turn_index ASC LIMIT ?",
			)
			.all(catalogKey, minTurn, maxTurn, MAX_WOMBAT_TURNS) as readonly {
			readonly turn_index?: unknown;
			readonly role?: unknown;
			readonly timestamp?: unknown;
			readonly text?: unknown;
		}[];

		const messages: DatasourcePreviewMessage[] = [];
		for (const turn of turns) {
			const text = typeof turn.text === "string" ? truncateText(turn.text) : "";
			if (text === "") continue;
			const rawRole = typeof turn.role === "string" ? turn.role.trim().toLowerCase() : "";
			const turnIndex = typeof turn.turn_index === "number" ? turn.turn_index : messages.length + 1;
			const role: DatasourcePreviewMessageRole =
				rawRole === "user" || rawRole === "human"
					? "self"
					: rawRole === "system" || rawRole === "tool"
						? "system"
						: "assistant";
			const sender = role === "self" ? "User" : role === "assistant" ? agentLabel : rawRole || "System";
			const timestamp =
				typeof turn.timestamp === "string" && turn.timestamp.trim() !== "" ? turn.timestamp.trim() : undefined;
			const highlighted = chunkId !== null && turnIndex >= startTurn && turnIndex <= endTurn;
			messages.push({
				id: `turn-${turnIndex}`,
				sender,
				role,
				text,
				turnIndex,
				...(timestamp !== undefined ? { timestamp } : {}),
				...(highlighted ? { highlighted: true } : {}),
			});
		}

		if (messages.length === 0) return null;
		const title =
			typeof session?.title === "string" && session.title.trim() !== "" ? session.title.trim() : catalogKey;
		const cwdName =
			typeof session?.cwd === "string" && session.cwd.trim() !== "" ? basename(session.cwd.trim()) : undefined;
		const subtitleParts = [agentLabel, cwdName].filter((part): part is string => part !== undefined && part !== "");
		return {
			kind: "chat",
			platform,
			platformLabel,
			title,
			...(subtitleParts.length > 0 ? { subtitle: subtitleParts.join(" · ") } : {}),
			messages,
		};
	});
}

function parseMailAddressList(raw: unknown): readonly string[] {
	if (typeof raw !== "string") return [];
	const trimmed = raw.trim();
	if (trimmed === "" || trimmed === "[]") return [];
	if (trimmed.startsWith("[")) {
		try {
			const parsed: unknown = JSON.parse(trimmed);
			if (Array.isArray(parsed)) {
				return parsed
					.filter((item): item is string => typeof item === "string" && item.trim() !== "")
					.map((item) => item.trim());
			}
		} catch {
			return [trimmed];
		}
	}
	return trimmed
		.split(",")
		.map((part) => part.trim())
		.filter((part) => part !== "");
}

export function previewMailcrawlArchive(archiveDbPath: string, source: string): DatasourcePreview | null {
	const chunkId = extractPreviewChunkId(source);
	if (chunkId === null) return null;

	return withReadOnlySqlite(archiveDbPath, (db): DatasourcePreview | null => {
		const chunk = db.prepare("SELECT message_id FROM chunks WHERE chunk_id = ? LIMIT 1").get(chunkId) as
			| { readonly message_id?: unknown }
			| undefined;
		const messageId = typeof chunk?.message_id === "string" && chunk.message_id !== "" ? chunk.message_id : chunkId;

		const row = db
			.prepare(
				"SELECT message_id, subject, from_address, to_addresses, cc_addresses, date, latest_text, quoted_text FROM messages WHERE message_id = ? LIMIT 1",
			)
			.get(messageId) as
			| {
					readonly message_id?: unknown;
					readonly subject?: unknown;
					readonly from_address?: unknown;
					readonly to_addresses?: unknown;
					readonly cc_addresses?: unknown;
					readonly date?: unknown;
					readonly latest_text?: unknown;
					readonly quoted_text?: unknown;
			  }
			| undefined;
		if (row === undefined) return null;

		let attachments: DatasourcePreviewAttachment[] = [];
		try {
			const attachmentRows = db
				.prepare("SELECT name, mime_type, size FROM attachments WHERE message_id = ?")
				.all(messageId) as readonly {
				readonly name?: unknown;
				readonly mime_type?: unknown;
				readonly size?: unknown;
			}[];
			attachments = attachmentRows
				.filter((att) => typeof att.name === "string" && att.name.trim() !== "")
				.map((att) => ({
					name: String(att.name).trim(),
					type:
						typeof att.mime_type === "string" && att.mime_type.trim() !== ""
							? att.mime_type.trim()
							: "application/octet-stream",
					size: typeof att.size === "number" && Number.isFinite(att.size) ? att.size : 0,
				}));
		} catch {
			attachments = [];
		}

		const bodyParts: string[] = [];
		const latest = typeof row.latest_text === "string" ? row.latest_text.trim() : "";
		const quoted = typeof row.quoted_text === "string" ? row.quoted_text.trim() : "";
		if (latest !== "") bodyParts.push(latest);
		if (quoted !== "" && quoted !== latest) bodyParts.push(quoted);

		return {
			kind: "mail",
			subject: typeof row.subject === "string" ? row.subject.trim() : "",
			from: parseMailAddressList(row.from_address),
			to: parseMailAddressList(row.to_addresses),
			cc: parseMailAddressList(row.cc_addresses),
			date: typeof row.date === "string" && row.date.trim() !== "" ? row.date.trim() : null,
			text: bodyParts.length > 0 ? bodyParts.join("\n\n---\n\n") : null,
			html: null,
			attachments,
		};
	});
}
