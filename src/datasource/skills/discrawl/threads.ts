import { DatabaseSync, type SQLInputValue } from "node:sqlite";
import { pathToFileURL } from "node:url";

export interface DiscordThreadParent {
	readonly parentId: string;
	readonly parentName?: string;
}

const STARTER_BATCH_SIZE = 500;

type Row = Record<string, unknown>;

function nonEmptyString(value: unknown): string | undefined {
	return typeof value === "string" && value.length > 0 ? value : undefined;
}

function tableColumns(db: DatabaseSync, schemaPrefix: string, table: string): ReadonlySet<string> {
	const rows = db.prepare(`pragma ${schemaPrefix}table_info(${table})`).all() as Row[];
	const columns = new Set<string>();
	for (const row of rows) {
		const name = nonEmptyString(row.name);
		if (name !== undefined) columns.add(name);
	}
	return columns;
}

export function loadDiscordThreadParents(
	db: DatabaseSync,
	schemaPrefix = "",
): ReadonlyMap<string, DiscordThreadParent> {
	const channelColumns = tableColumns(db, schemaPrefix, "channels");
	if (!channelColumns.has("id") || !channelColumns.has("kind")) return new Map();

	const hasParentId = channelColumns.has("parent_id");
	const hasThreadParentId = channelColumns.has("thread_parent_id");
	const selectCols = [
		"id",
		"kind",
		channelColumns.has("name") ? "name" : "'' as name",
		hasParentId ? "parent_id" : "null as parent_id",
		hasThreadParentId ? "thread_parent_id" : "null as thread_parent_id",
	].join(", ");

	const channelRows = db.prepare(`select ${selectCols} from ${schemaPrefix}channels`).all() as Row[];
	const nameById = new Map<string, string>();
	const threadIds: string[] = [];
	const parentIdByThread = new Map<string, string>();

	for (const row of channelRows) {
		const id = nonEmptyString(row.id);
		if (id === undefined) continue;
		const name = nonEmptyString(row.name);
		if (name !== undefined) nameById.set(id, name);
		const kind = nonEmptyString(row.kind) ?? "";
		const explicitThreadParent = nonEmptyString(row.thread_parent_id);
		if (!kind.startsWith("thread") && explicitThreadParent === undefined) continue;
		threadIds.push(id);
		const explicit = explicitThreadParent ?? nonEmptyString(row.parent_id);
		if (explicit !== undefined && explicit !== id) parentIdByThread.set(id, explicit);
	}

	if (threadIds.length === 0) return new Map();

	let missing = threadIds.filter((id) => !parentIdByThread.has(id));
	if (missing.length > 0) {
		const messageColumns = tableColumns(db, schemaPrefix, "messages");
		if (messageColumns.has("id") && messageColumns.has("channel_id")) {
			for (let offset = 0; offset < missing.length; offset += STARTER_BATCH_SIZE) {
				const batch = missing.slice(offset, offset + STARTER_BATCH_SIZE);
				const placeholders = batch.map(() => "?").join(", ");
				const starters = db
					.prepare(`select id, channel_id from ${schemaPrefix}messages where id in (${placeholders})`)
					.all(...(batch as SQLInputValue[])) as Row[];
				for (const row of starters) {
					const threadId = nonEmptyString(row.id);
					const channelId = nonEmptyString(row.channel_id);
					if (threadId !== undefined && channelId !== undefined && channelId !== threadId) {
						parentIdByThread.set(threadId, channelId);
					}
				}
			}
			missing = missing.filter((id) => !parentIdByThread.has(id));
		}

		if (missing.length > 0 && messageColumns.has("message_type") && messageColumns.has("raw_json")) {
			const wanted = new Set(missing);
			const notices = db
				.prepare(
					`select channel_id, json_extract(raw_json, '$.message_reference.channel_id') as ref_channel_id
					from ${schemaPrefix}messages where message_type = 18`,
				)
				.all() as Row[];
			for (const row of notices) {
				const threadId = nonEmptyString(row.ref_channel_id);
				const channelId = nonEmptyString(row.channel_id);
				if (threadId !== undefined && channelId !== undefined && wanted.has(threadId) && channelId !== threadId) {
					parentIdByThread.set(threadId, channelId);
				}
			}
		}
	}

	const result = new Map<string, DiscordThreadParent>();
	for (const [threadId, parentId] of parentIdByThread) {
		const parentName = nameById.get(parentId);
		result.set(threadId, parentName === undefined ? { parentId } : { parentId, parentName });
	}
	return result;
}

export function loadDiscordThreadParentsFromFile(dbPath: string): ReadonlyMap<string, DiscordThreadParent> {
	let db: DatabaseSync | undefined;
	try {
		db = new DatabaseSync(`${pathToFileURL(dbPath).href}?mode=ro`);
		return loadDiscordThreadParents(db);
	} catch {
		return new Map();
	} finally {
		try {
			db?.close();
		} catch {}
	}
}

export function expandDiscordAllowedChannelIds(
	threadParents: ReadonlyMap<string, DiscordThreadParent>,
	channelIds: readonly string[],
	channelNames: readonly string[],
): ReadonlySet<string> {
	const allowedIds = new Set(channelIds);
	const allowedNames = new Set(channelNames);
	if (allowedIds.size === 0 && allowedNames.size === 0) return allowedIds;
	for (const [threadId, parent] of threadParents) {
		if (allowedIds.has(parent.parentId) || (parent.parentName !== undefined && allowedNames.has(parent.parentName))) {
			allowedIds.add(threadId);
		}
	}
	return allowedIds;
}

export function enrichDiscordThreadMetadata(
	metadata: Readonly<Record<string, string>>,
	threadParents: ReadonlyMap<string, DiscordThreadParent>,
): Readonly<Record<string, string>> {
	const channelId = metadata.channelId;
	if (channelId === undefined) return metadata;
	const parent = threadParents.get(channelId);
	if (parent === undefined) return metadata;
	return {
		...metadata,
		parentChannelId: parent.parentId,
		...(parent.parentName === undefined ? {} : { parentChannelName: parent.parentName }),
	};
}
