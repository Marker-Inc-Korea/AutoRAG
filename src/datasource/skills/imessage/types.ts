import type { Embedder } from "../../../embedding/embedder.ts";

export interface IMessageSemanticConfig {
	readonly enabled?: boolean;
	readonly batchSize?: number;
	readonly maxEmbedPerSync?: number;
}

/** Connector options accepted under `datasources.<name>.connector` for `imessage`. */
export interface IMessageOptions {
	/** Override `~/Library/Messages/chat.db` (supports leading `~/`). */
	readonly databasePath?: string;
	/** Override `~/Library/Messages/Attachments` (supports leading `~/`). */
	readonly attachmentsPath?: string;
	/**
	 * Override macOS AddressBook SQLite path for contact name resolution, or `false` to disable
	 * contact lookups. Defaults to `~/Library/Application Support/AddressBook/`.
	 */
	readonly contactsDbPath?: string | false;
	/** Optional service allowlist (e.g. `["iMessage", "SMS", "RCS"]`). Absent means all services. */
	readonly includeServices?: readonly string[];
	/** Enable or tune semantic vector indexing with AutoRAG's shared embedder. Defaults to enabled. */
	readonly semantic?: boolean | IMessageSemanticConfig;
}

/** Normalized message record read strictly read-only from macOS Messages `chat.db`. */
export interface IMessageRecord {
	/** Stable unique message key (`message.guid` or `msg-<ROWID>`). */
	readonly key: string;
	/** Safe path segment for `/imessage/<instance>/chunks/<chunkId>`. */
	readonly chunkId: string;
	readonly rowid: number;
	readonly content: string;
	readonly chatGuid: string;
	readonly chatId: string;
	readonly chatName: string | undefined;
	readonly senderId: string;
	readonly senderName: string;
	readonly isFromMe: boolean;
	readonly service: string;
	/** Milliseconds since Unix epoch. */
	readonly publishedAt: number | undefined;
	readonly timestamp: string | undefined;
	readonly attachmentNames: readonly string[];
}

export interface IMessageSearchHit {
	readonly key: string;
	readonly chunkId: string;
	readonly content: string;
	readonly score: number;
	readonly title?: string;
	readonly publishedAt?: number;
	readonly metadata: Readonly<Record<string, string>>;
}

export interface IMessageGrepHit extends IMessageSearchHit {
	readonly lineNumber: number;
	readonly lineEnd: number;
	readonly line: string;
}

export interface IMessageIndexStoreOptions {
	readonly indexDbPath: string;
	readonly embedder?: Embedder;
	readonly batchSize?: number;
	readonly maxEmbedPerSync?: number;
}
