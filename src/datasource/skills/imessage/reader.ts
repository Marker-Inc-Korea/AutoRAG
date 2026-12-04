/**
 * Strictly read-only reader for macOS Messages `~/Library/Messages/chat.db`.
 *
 * Adapts to schema differences across macOS releases (Monterey → Ventura → Sonoma → Sequoia → Tahoe)
 * by probing `PRAGMA table_info`, decodes `attributedBody` `typedstream` payloads when `text` is NULL,
 * filters tapback reactions / unsent retractions / group system rows, and closes `chat.db` immediately
 * after reading so Messages.app is never blocked.
 */

import { accessSync, constants, statSync } from "node:fs";
import { homedir } from "node:os";
import { basename, join, sep } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { sanitizeIdSegment } from "../../connector.ts";
import { loadMacContacts } from "./contacts.ts";
import { appleDateToEpochMs, cleanDecodedText, decodeAttributedBody } from "./typedstream.ts";
import type { IMessageRecord } from "./types.ts";

export interface ReadIMessageOptions {
	readonly databasePath?: string;
	readonly contactsDbPath?: string | false;
	readonly channelIds?: readonly string[];
	readonly channelNames?: readonly string[];
	readonly includeServices?: readonly string[];
	readonly home?: string;
}

export type ReadIMessageResult =
	| { readonly ok: true; readonly records: readonly IMessageRecord[] }
	| { readonly ok: false; readonly kind: "missing" | "permission-denied" | "error"; readonly message: string };

const FDA_HINT =
	"Grant Full Disk Access to the terminal or app running AutoRAG in System Settings → Privacy & Security → Full Disk Access, or point connector.databasePath to a readable chat.db copy.";

export function defaultIMessageDbPath(home: string = homedir()): string {
	return join(home, "Library", "Messages", "chat.db");
}

export function defaultIMessageAttachmentsPath(home: string = homedir()): string {
	return join(home, "Library", "Messages", "Attachments");
}

export function resolveIMessageDbPath(databasePath: string | undefined, home: string = homedir()): string {
	if (databasePath === undefined || databasePath.length === 0) return defaultIMessageDbPath(home);
	if (databasePath === "~") return home;
	return databasePath.startsWith("~/") || (sep === "\\" && databasePath.startsWith("~\\"))
		? join(home, databasePath.slice(2))
		: databasePath;
}

function tableColumns(db: DatabaseSync, table: string): Set<string> {
	try {
		const rows = db.prepare(`pragma table_info(${table})`).all() as Array<{ readonly name?: unknown }>;
		return new Set(rows.map((row) => String(row.name ?? "")).filter((name) => name.length > 0));
	} catch {
		return new Set();
	}
}

function tableExists(db: DatabaseSync, table: string): boolean {
	const row = db.prepare("select 1 as ok from sqlite_master where type = 'table' and name = ?").get(table) as
		| { readonly ok?: number }
		| undefined;
	return row?.ok === 1;
}

function isPermissionError(error: unknown): boolean {
	const code = (error as NodeJS.ErrnoException | undefined)?.code;
	if (code === "EPERM" || code === "EACCES") return true;
	const msg = error instanceof Error ? error.message : String(error);
	return /operation not permitted|permission denied|EPERM|EACCES/iu.test(msg);
}

function openReadOnlyChatDb(dbPath: string): DatabaseSync {
	// Prefer plain path with `{ readOnly: true }` (works on both Node 24+ and Bun without URI quirks).
	// On Bun, opening a cleanly closed WAL-mode DB with `readOnly: true` can fail with SQLITE_CANTOPEN (14)
	// when no `-shm` file exists yet; in that case, since we already verified `R_OK`, fall back to
	// opening with `pragma query_only = on` so SQLite rejects any write statement.
	let roDb: DatabaseSync | undefined;
	try {
		roDb = new DatabaseSync(dbPath, { readOnly: true });
		roDb.exec("pragma query_only = on");
		// Force SQLite to open the underlying file/WAL header right away so WAL-only SQLITE_CANTOPEN triggers fallback.
		roDb.prepare("select 1 from sqlite_master limit 1").all();
		return roDb;
	} catch (firstError) {
		roDb?.close();
		if (isPermissionError(firstError)) throw firstError;
		const db = new DatabaseSync(dbPath);
		db.exec("pragma query_only = on");
		return db;
	}
}

export function readIMessageDatabase(options: ReadIMessageOptions = {}): ReadIMessageResult {
	const home = options.home ?? homedir();
	const dbPath = resolveIMessageDbPath(options.databasePath, home);

	try {
		const stat = statSync(dbPath);
		if (!stat.isFile()) {
			return { ok: false, kind: "missing", message: `iMessage database path is not a file: ${dbPath}` };
		}
		accessSync(dbPath, constants.R_OK);
	} catch (error) {
		const code = (error as NodeJS.ErrnoException | undefined)?.code;
		const detail = error instanceof Error ? error.message : String(error);
		if (code === "ENOENT") {
			return { ok: false, kind: "missing", message: detail };
		}
		if (isPermissionError(error)) {
			return { ok: false, kind: "permission-denied", message: `${detail} — ${FDA_HINT}` };
		}
		return { ok: false, kind: "error", message: detail };
	}

	let db: DatabaseSync;
	try {
		db = openReadOnlyChatDb(dbPath);
	} catch (error) {
		const detail = error instanceof Error ? error.message : String(error);
		if (isPermissionError(error)) {
			return { ok: false, kind: "permission-denied", message: `${detail} — ${FDA_HINT}` };
		}
		return { ok: false, kind: "error", message: detail };
	}

	try {
		db.exec("pragma query_only = on");
		const msgCols = tableColumns(db, "message");
		if (msgCols.size === 0) {
			return { ok: false, kind: "error", message: `Invalid Messages database (missing message table): ${dbPath}` };
		}

		const hasAttrBody = msgCols.has("attributedBody");
		const hasDateRetracted = msgCols.has("date_retracted");
		const hasItemType = msgCols.has("item_type");
		const hasAssocType = msgCols.has("associated_message_type");
		const hasAttachments = tableExists(db, "attachment") && tableExists(db, "message_attachment_join");

		const attachmentsByMessage = new Map<number, string[]>();
		if (hasAttachments) {
			const attRows = db
				.prepare(
					`select j.message_id as mid, a.transfer_name as transfer_name, a.filename as filename
					from message_attachment_join j
					join attachment a on a.ROWID = j.attachment_id`,
				)
				.all() as Array<{ readonly mid: number; readonly transfer_name?: unknown; readonly filename?: unknown }>;
			for (const row of attRows) {
				const rawName =
					typeof row.transfer_name === "string" && row.transfer_name.trim().length > 0
						? row.transfer_name.trim()
						: typeof row.filename === "string" && row.filename.trim().length > 0
							? basename(row.filename.trim())
							: undefined;
				if (rawName === undefined) continue;
				const list = attachmentsByMessage.get(row.mid);
				if (list !== undefined) list.push(rawName);
				else attachmentsByMessage.set(row.mid, [rawName]);
			}
		}

		const filters: string[] = [];
		if (hasItemType) filters.push("(m.item_type is null or m.item_type = 0)");
		if (hasAssocType) filters.push("(m.associated_message_type is null or m.associated_message_type = 0)");
		if (hasDateRetracted) filters.push("(m.date_retracted is null or m.date_retracted = 0)");
		const whereSql = filters.length > 0 ? `where ${filters.join(" and ")}` : "";

		const query = `
			select
				m.ROWID as rowid,
				m.guid as guid,
				m.text as text,
				${hasAttrBody ? "m.attributedBody" : "null"} as attributed_body,
				cast(m.date as text) as msg_date,
				m.is_from_me as is_from_me,
				coalesce(nullif(m.service, ''), c.service_name, h.service, 'iMessage') as service,
				h.id as handle_id,
				c.guid as chat_guid,
				c.chat_identifier as chat_identifier,
				c.display_name as display_name
			from message m
			left join handle h on h.ROWID = m.handle_id
			left join chat_message_join cmj on cmj.message_id = m.ROWID
			left join chat c on c.ROWID = cmj.chat_id
			${whereSql}
			order by m.ROWID asc
		`;

		const contacts = loadMacContacts(options.contactsDbPath, home);
		const channelIds = new Set((options.channelIds ?? []).map((id) => id.trim()).filter(Boolean));
		const channelNames = new Set((options.channelNames ?? []).map((name) => name.trim()).filter(Boolean));
		const hasChannelAllowlist = channelIds.size > 0 || channelNames.size > 0;
		const serviceAllowlist = new Set(
			(options.includeServices ?? []).map((s) => s.trim().toLowerCase()).filter(Boolean),
		);

		const rows = db.prepare(query).iterate() as Iterable<Record<string, unknown>>;
		const seenKeys = new Set<string>();
		const records: IMessageRecord[] = [];

		for (const row of rows) {
			const rowid = Number(row.rowid);
			const key = typeof row.guid === "string" && row.guid.length > 0 ? row.guid : `msg-${rowid}`;
			// A message joined to more than one chat row keeps its first-seen chat so keys remain unique.
			if (seenKeys.has(key)) continue;

			const service = typeof row.service === "string" && row.service.length > 0 ? row.service : "iMessage";
			if (serviceAllowlist.size > 0 && !serviceAllowlist.has(service.toLowerCase())) continue;

			const directText = cleanDecodedText(typeof row.text === "string" ? row.text : undefined);
			const decodedText =
				directText ??
				(row.attributed_body instanceof Uint8Array ? decodeAttributedBody(row.attributed_body) : undefined);
			const attachmentNames = attachmentsByMessage.get(rowid) ?? [];
			const content =
				decodedText ?? (attachmentNames.length > 0 ? `[Attachment: ${attachmentNames.join(", ")}]` : undefined);
			if (content === undefined) continue;

			const handleId = typeof row.handle_id === "string" && row.handle_id.length > 0 ? row.handle_id : "";
			const chatGuid = typeof row.chat_guid === "string" ? row.chat_guid : "";
			const chatIdentifier =
				typeof row.chat_identifier === "string" && row.chat_identifier.length > 0
					? row.chat_identifier
					: handleId || "unknown";
			const displayName =
				typeof row.display_name === "string" && row.display_name.trim().length > 0
					? row.display_name.trim()
					: undefined;
			const resolvedChatContact = displayName === undefined ? contacts.resolve(chatIdentifier) : undefined;
			const chatName = displayName ?? resolvedChatContact ?? chatIdentifier;

			if (hasChannelAllowlist) {
				const matchesId =
					channelIds.has(chatGuid) ||
					channelIds.has(chatIdentifier) ||
					(handleId.length > 0 && channelIds.has(handleId));
				const matchesName =
					(displayName !== undefined && channelNames.has(displayName)) ||
					(resolvedChatContact !== undefined && channelNames.has(resolvedChatContact)) ||
					channelNames.has(chatName);
				if (!matchesId && !matchesName) continue;
			}

			const isFromMe = Number(row.is_from_me) === 1;
			const senderId = isFromMe ? "me" : handleId || chatIdentifier;
			const senderName = isFromMe ? "Me" : (contacts.resolve(handleId) ?? (handleId || chatName));
			const publishedAt = appleDateToEpochMs(
				typeof row.msg_date === "number" || typeof row.msg_date === "bigint" || typeof row.msg_date === "string"
					? row.msg_date
					: undefined,
			);
			const timestamp = publishedAt !== undefined ? new Date(publishedAt).toISOString() : undefined;

			seenKeys.add(key);
			records.push({
				key,
				chunkId: sanitizeIdSegment(key),
				rowid,
				content,
				chatGuid,
				chatId: chatIdentifier,
				chatName,
				senderId,
				senderName,
				isFromMe,
				service,
				publishedAt,
				timestamp,
				attachmentNames,
			});
		}

		return { ok: true, records };
	} catch (error) {
		const detail = error instanceof Error ? error.message : String(error);
		if (isPermissionError(error)) {
			return { ok: false, kind: "permission-denied", message: `${detail} — ${FDA_HINT}` };
		}
		return { ok: false, kind: "error", message: detail };
	} finally {
		db.close();
	}
}
