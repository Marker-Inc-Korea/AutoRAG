import type { AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import { Type } from "typebox";
import { pastChatSessionSource, type SessionMemoryService } from "../memory/session-memory.ts";
import { resultContextSuffix } from "../retrieval/chunk-location.ts";
import type { RetrievalResult } from "../retrieval/types.ts";
import { EvidenceLedger } from "./evidence-ledger.ts";
import { type RecordCutToolOptions, registerAndRender } from "./result-render.ts";
import { parseToolWindow, timeWindowProperties } from "./time-window-tool.ts";

export const SEARCH_PAST_CHATS_TOOL_NAME = "search_past_chats";
export const READ_PAST_CHAT_TOOL_NAME = "read_past_chat";

const DEFAULT_SEARCH_TOP_K = 10;

const searchPastChatsSchema = Type.Object({
	query: Type.String({
		description:
			'Natural-language query, topic, or exact phrase/regex (when mode="grep") to search past conversations.',
	}),
	mode: Type.Optional(
		Type.Union([Type.Literal("hybrid"), Type.Literal("keyword"), Type.Literal("grep")], {
			description:
				'Search mode: "hybrid" (semantic + keyword, default), "keyword" (lexical), or "grep" (exact literal or regex match).',
		}),
	),
	topK: Type.Optional(
		Type.Integer({ description: "Maximum number of past conversation hits to return. Defaults to 10." }),
	),
	literal: Type.Optional(
		Type.Boolean({ description: 'When mode="grep", treat query as a fixed literal string instead of regex.' }),
	),
	ignoreCase: Type.Optional(Type.Boolean({ description: 'When mode="grep", match case-insensitively.' })),
	context: Type.Optional(Type.Integer({ description: 'When mode="grep", number of surrounding lines to include.' })),
	...timeWindowProperties,
});

const readPastChatSchema = Type.Object({
	session: Type.String({
		description: 'Session key or session id from search_past_chats (e.g. "dazzi:<id>" or "<id>").',
	}),
	startTurn: Type.Optional(Type.Integer({ description: "Optional 1-based first turn index to include." })),
	endTurn: Type.Optional(Type.Integer({ description: "Optional 1-based last turn index to include." })),
});

export interface SearchPastChatsDetails {
	readonly method: "past_chats";
	readonly mode: "hybrid" | "keyword" | "grep";
	readonly resultCount: number;
	readonly sessions: readonly string[];
}

export interface ReadPastChatDetails {
	readonly method: "read_past_chat";
	readonly session: string;
	readonly turnCount: number;
	readonly truncated: boolean;
}

export function createSearchPastChatsTool(
	memory: SessionMemoryService,
	ledger: EvidenceLedger = new EvidenceLedger(),
	options: RecordCutToolOptions = {},
): AgentTool<typeof searchPastChatsSchema, SearchPastChatsDetails> {
	return {
		name: SEARCH_PAST_CHATS_TOOL_NAME,
		label: "Search past chats",
		description:
			"Search built-in conversation memory of the user's past chats: earlier questions, answers, decisions, preferences, and findings from previous sessions. " +
			'Use mode="hybrid" (default) for semantic + keyword recall, mode="keyword" for lexical search, or mode="grep" for exact literal/regex matches. ' +
			"Each hit includes a session key and turn range that can be passed to read_past_chat to inspect surrounding turns.",
		parameters: searchPastChatsSchema,
		async execute(_toolCallId, params, signal): Promise<AgentToolResult<SearchPastChatsDetails>> {
			const query = params.query.trim();
			const mode = params.mode ?? "hybrid";
			if (query.length === 0) {
				return {
					content: [{ type: "text", text: "Past-chat search query was empty; nothing searched." }],
					details: { method: "past_chats", mode, resultCount: 0, sessions: [] },
				};
			}
			const window = parseToolWindow(params);
			const topK = params.topK ?? DEFAULT_SEARCH_TOP_K;
			const results: RetrievalResult[] =
				mode === "grep"
					? await memory.grep(query, {
							...(params.literal === undefined ? {} : { literal: params.literal }),
							...(params.ignoreCase === undefined ? {} : { ignoreCase: params.ignoreCase }),
							...(params.context === undefined ? {} : { context: params.context }),
							limit: topK,
							...window,
							...(signal === undefined ? {} : { signal }),
						})
					: await memory.search(query, {
							mode,
							topK,
							...window,
							...(signal === undefined ? {} : { signal }),
						});
			const sessions = [
				...new Set(
					results
						.map((result) => result.metadata?.sessionKey)
						.filter((key): key is string => typeof key === "string" && key.length > 0),
				),
			];
			if (results.length === 0) {
				return {
					content: [{ type: "text", text: "No matching past conversations found." }],
					details: { method: "past_chats", mode, resultCount: 0, sessions: [] },
				};
			}
			const { text } = registerAndRender(
				ledger,
				SEARCH_PAST_CHATS_TOOL_NAME,
				query,
				results,
				(result) => `${result.source} score=${result.score.toFixed(4)}${resultContextSuffix(result.metadata)}`,
				options.recordCut,
			);
			return {
				content: [
					{
						type: "text",
						text: `Past conversation matches (cite evidence by its [eN] id; pass sessionKey to read_past_chat for full turns):\n\n${text}`,
					},
				],
				details: { method: "past_chats", mode, resultCount: results.length, sessions },
			};
		},
	};
}

export function createReadPastChatTool(
	memory: SessionMemoryService,
	ledger: EvidenceLedger = new EvidenceLedger(),
): AgentTool<typeof readPastChatSchema, ReadPastChatDetails> {
	return {
		name: READ_PAST_CHAT_TOOL_NAME,
		label: "Read past chat",
		description:
			"Read distilled user and assistant turns from a specific past conversation found via search_past_chats or search_all_documents. " +
			'Pass the session key or id (e.g. "dazzi:<id>" or "<id>"), optionally narrowed with 1-based startTurn and endTurn.',
		parameters: readPastChatSchema,
		async execute(_toolCallId, params, signal): Promise<AgentToolResult<ReadPastChatDetails>> {
			const selector = params.session.trim();
			const read = await memory.readSession(selector, {
				...(params.startTurn === undefined ? {} : { startTurn: params.startTurn }),
				...(params.endTurn === undefined ? {} : { endTurn: params.endTurn }),
				...(signal === undefined ? {} : { signal }),
			});
			if (!read.ok || read.session === undefined || read.turns === undefined) {
				return {
					content: [{ type: "text", text: read.error ?? `Could not read past chat "${selector}".` }],
					details: { method: "read_past_chat", session: selector, turnCount: 0, truncated: false },
				};
			}
			const session = read.session;
			const header = [
				`# ${session.title || session.catalogKey} (${session.catalogKey})`,
				...(session.startedAt ? [`Started: ${session.startedAt}`] : []),
				...(session.endedAt ? [`Ended: ${session.endedAt}`] : []),
				`Turns shown: ${read.turns.length} of ${session.turnCount}`,
			].join("\n");
			const body =
				read.turns.length === 0
					? "(No turns in requested range.)"
					: read.turns
							.map((turn) => {
								const ts = turn.timestamp ? ` | ${turn.timestamp}` : "";
								return `### Turn ${turn.turnIndex} (${turn.role}${ts})\n${turn.text}`;
							})
							.join("\n\n");
			const note = read.truncated ? "\n\n(Output truncated; pass startTurn/endTurn to read later turns.)" : "";
			const fullText = `${header}\n\n${body}${note}`;
			const record: RetrievalResult = {
				id: `past_chats:session:${session.catalogKey}:${params.startTurn ?? 1}-${params.endTurn ?? session.turnCount}`,
				content: fullText,
				source: pastChatSessionSource(session.catalogKey),
				score: 1,
				metadata: {
					method: READ_PAST_CHAT_TOOL_NAME,
					internalMemory: true,
					sessionKey: session.catalogKey,
					sessionId: session.sessionId,
					title: session.title,
					...(session.startedAt === undefined ? {} : { startedAt: session.startedAt }),
					...(session.endedAt === undefined ? {} : { endedAt: session.endedAt }),
				},
			};
			const citation = ledger.registerResult(READ_PAST_CHAT_TOOL_NAME, record);
			ledger.markShown(citation);
			return {
				content: [{ type: "text", text: `[${citation}] ${fullText}` }],
				details: {
					method: "read_past_chat",
					session: session.catalogKey,
					turnCount: read.turns.length,
					truncated: read.truncated === true,
				},
			};
		},
	};
}
