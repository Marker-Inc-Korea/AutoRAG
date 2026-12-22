import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

export const INTENT_FIELD = "i";

const INTENT_DESCRIPTION =
	"One short plain line in the user's language, written for a non-developer office worker, saying what you are checking or doing right now. Specific to the request; never a generic status, and never mention file paths, shell commands, tool names, or developer jargon.";

const MAX_INTENT_LENGTH = 200;

const UNION_KEYS = ["anyOf", "oneOf"] as const;

function recordOf(value: unknown): Record<string, unknown> | undefined {
	return value !== null && typeof value === "object" && !Array.isArray(value)
		? (value as Record<string, unknown>)
		: undefined;
}

export function normalizeIntent(value: unknown): string | undefined {
	if (typeof value !== "string") return undefined;
	const text = value
		.replace(/\s+/gu, " ")
		.trim()
		.replace(/\s*\.+$/u, "")
		.trim();
	return text === "" || text.length > MAX_INTENT_LENGTH ? undefined : text;
}

export function intentOfMessage(message: { readonly role?: string; readonly content?: unknown }): string | undefined {
	if (message.role !== "assistant" || !Array.isArray(message.content)) return undefined;
	for (let index = message.content.length - 1; index >= 0; index--) {
		const block = recordOf(message.content[index]);
		if (block?.type !== "toolCall") continue;
		const intent = normalizeIntent(recordOf(block.arguments)?.[INTENT_FIELD]);
		if (intent !== undefined) return intent;
	}
	return undefined;
}

export function schemaDefinesIntent(schema: unknown): boolean {
	const record = recordOf(schema);
	if (record === undefined) return false;
	const properties = recordOf(record.properties);
	if (properties !== undefined) return INTENT_FIELD in properties;
	for (const key of UNION_KEYS) {
		const variants = record[key];
		if (Array.isArray(variants)) return variants.some(schemaDefinesIntent);
	}
	return false;
}

export function withIntentField(schema: unknown): unknown {
	const record = recordOf(schema);
	if (record === undefined || record.additionalProperties === false) return schema;
	const properties = recordOf(record.properties);
	if (properties === undefined) {
		for (const key of UNION_KEYS) {
			const variants = record[key];
			if (Array.isArray(variants)) return { ...record, [key]: variants.map(withIntentField) };
		}
		if (record.type !== "object") return schema;
	}
	if (properties !== undefined && INTENT_FIELD in properties) return schema;
	const required = Array.isArray(record.required)
		? record.required.filter((name): name is string => typeof name === "string")
		: [];
	return {
		...record,
		properties: { [INTENT_FIELD]: { type: "string", description: INTENT_DESCRIPTION }, ...(properties ?? {}) },
		required: [...required, INTENT_FIELD],
	};
}

function declareIntent(message: AgentMessage): AgentMessage {
	if (message.role !== "system" || message.toolsAdded === undefined || message.toolsAdded.length === 0) return message;
	return {
		...message,
		toolsAdded: message.toolsAdded.map((tool) => ({
			...tool,
			parameters: withIntentField(tool.parameters) as typeof tool.parameters,
		})),
	};
}

export function registerIntentTracing(pi: ExtensionAPI): void {
	pi.on("context_with_system", (event) => {
		const messages = event.messages.map(declareIntent);
		return messages.some((message, index) => message !== event.messages[index]) ? { messages } : undefined;
	});

	pi.on("tool_call", (event) => {
		const input = recordOf(event.input);
		if (input === undefined || !(INTENT_FIELD in input)) return;
		const tool = pi.getAllTools().find((candidate) => candidate.name === event.toolName);
		if (tool !== undefined && schemaDefinesIntent(tool.parameters)) return;
		delete input[INTENT_FIELD];
	});

	let shown: string | undefined;
	const show = (intent: string | undefined, hasUI: boolean, set: (text: string) => void): void => {
		if (!hasUI || intent === undefined || intent === shown) return;
		shown = intent;
		set(intent);
	};
	pi.on("message_update", (event, ctx) => {
		show(intentOfMessage(event.message), ctx.hasUI, (text) => ctx.ui.setWorkingMessage(text));
	});
	pi.on("tool_execution_start", (event, ctx) => {
		show(normalizeIntent(recordOf(event.args)?.[INTENT_FIELD]), ctx.hasUI, (text) => ctx.ui.setWorkingMessage(text));
	});
	pi.on("agent_end", (_event, ctx) => {
		shown = undefined;
		if (ctx.hasUI) ctx.ui.setWorkingMessage();
	});
}
