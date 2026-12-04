export { type ContactLookup, loadMacContacts } from "./contacts.ts";
export {
	type IMessageGrepOptions,
	IMessageIndexStore,
	type IMessageQueryOptions,
	type IMessageSemanticSyncResult,
	type IMessageSyncOutcome,
} from "./index-store.ts";
export {
	type IMessageMethodOptions,
	IMessageRetrievalMethod,
	type IMessageRetrievalMode,
	imessageFirstMethod,
	imessageMethodName,
} from "./methods.ts";
export {
	defaultIMessageAttachmentsPath,
	defaultIMessageDbPath,
	type ReadIMessageOptions,
	type ReadIMessageResult,
	readIMessageDatabase,
	resolveIMessageDbPath,
} from "./reader.ts";
export {
	IMESSAGE_DATASOURCE_ID,
	IMESSAGE_SKILL_TYPE,
	IMessageSkill,
	type IMessageSkillOptions,
	imessageIndexDbPath,
} from "./skill.ts";
export { appleDateToEpochMs, cleanDecodedText, decodeAttributedBody } from "./typedstream.ts";
export type {
	IMessageGrepHit,
	IMessageIndexStoreOptions,
	IMessageOptions,
	IMessageRecord,
	IMessageSearchHit,
	IMessageSemanticConfig,
} from "./types.ts";
