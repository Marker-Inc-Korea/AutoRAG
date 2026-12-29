import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { UserMessage } from "@earendil-works/pi-ai";
import { ERROR_TYPE, RERANK_FAILED_TYPE, TURN_CONTEXT_TYPE, UPDATE_TYPE } from "./contract.ts";

const NOTICE_TYPES: ReadonlySet<string> = new Set([ERROR_TYPE, UPDATE_TYPE, RERANK_FAILED_TYPE]);

export function terminalContext(messages: readonly AgentMessage[]): AgentMessage[] {
	return messages.flatMap((message): AgentMessage[] => {
		if (message.role !== "custom") return [message];
		if (NOTICE_TYPES.has(message.customType)) return [];
		if (message.customType !== TURN_CONTEXT_TYPE) return [message];
		return [{ role: "user", content: message.content, timestamp: message.timestamp }];
	});
}

export function userMessageText({ content }: UserMessage): string | undefined {
	if (typeof content === "string") return content;
	const [first] = content;
	return first?.type === "text" ? first.text : undefined;
}

export function steerKey(message: UserMessage): string | undefined {
	const text = userMessageText(message);
	return text === undefined ? undefined : `${message.timestamp}\n${text}`;
}

export class PendingTurn {
	private context: string | undefined;

	set(context: string): void {
		this.context = context;
	}

	take(): string | undefined {
		const context = this.context;
		this.context = undefined;
		return context;
	}
}
