import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { AssistantMessage, Model, SystemMessage } from "@earendil-works/pi-ai";
import { calculateContextTokens, estimateTokens } from "@earendil-works/pi-coding-agent";
import { contextOverflowCeiling, recordRequestEstimate } from "../cloud/context-overflow.ts";
import { estimateTextTokens, tokensBeyondCharGuess, tokensBeyondCharGuessUpperBound } from "./token-count.ts";

const CONTEXT_HEADROOM = 1.2;
const GUARD_MARKER = "[AutoRAG context guard: omitted context to stay within the model context budget.]";
const RETRIEVAL_TOOL_PREFIX = "search_datasource_";
const RETRIEVAL_TOOL_NAMES: Record<string, true> = {
	search_all_documents: true,
	semantic_search_local_docs: true,
	search_single_datasource_documents: true,
	filename_search: true,
	lightfind_search: true,
};

type ContextTokenGuardModel = Model<any> | (() => Model<any> | undefined) | undefined;

interface CandidateBlock {
	readonly text: string;
	readonly rank: number;
}

interface CandidateSection {
	readonly prefix: string;
	readonly suffix: string;
	readonly blocks: readonly CandidateBlock[];
}

export type FixedOverheadEstimator =
	| (() => number)
	| {
			readonly upperBound: () => number;
			readonly exact: () => number;
	  };

export function createContextTokenGuardedTransform(
	model: ContextTokenGuardModel,
	base?: (messages: AgentMessage[]) => Promise<AgentMessage[]>,
	fixedOverheadTokens: FixedOverheadEstimator = () => 0,
): (messages: AgentMessage[]) => Promise<AgentMessage[]> {
	return async (messages) => {
		const transformed = base === undefined ? messages : await base(messages);
		const currentModel = typeof model === "function" ? model() : model;
		if (typeof fixedOverheadTokens === "function") {
			return guardAgentContextMessages(currentModel, transformed, transformed === messages, fixedOverheadTokens());
		}
		return guardAgentContextMessagesWithLazyOverhead(
			currentModel,
			transformed,
			transformed === messages,
			fixedOverheadTokens.upperBound,
			fixedOverheadTokens.exact,
		);
	};
}

export function guardAgentContextMessages(
	model: Model<any> | undefined,
	messages: AgentMessage[],
	useReportedUsage = true,
	fixedOverheadTokens = 0,
): AgentMessage[] {
	return guardAgentContextMessagesWithLazyOverhead(
		model,
		messages,
		useReportedUsage,
		() => fixedOverheadTokens,
		() => fixedOverheadTokens,
	);
}

function guardAgentContextMessagesWithLazyOverhead(
	model: Model<any> | undefined,
	messages: AgentMessage[],
	useReportedUsage: boolean,
	fixedOverheadUpperBound: () => number,
	fixedOverheadExact: () => number,
): AgentMessage[] {
	const result = guardWithinBudget(model, messages, useReportedUsage, fixedOverheadUpperBound, fixedOverheadExact);
	if (model !== undefined && result.messages.length > 0) {
		if (result.fastAccepted) {
			const snapshot = result.messages;
			recordRequestEstimate(model, () => estimateContextMessageTokens(snapshot, false) + fixedOverheadExact());
		} else {
			recordRequestEstimate(model, estimateContextMessageTokens(result.messages, false) + result.exactFixedOverhead);
		}
	}
	return result.messages;
}

function guardWithinBudget(
	model: Model<any> | undefined,
	messages: AgentMessage[],
	useReportedUsage: boolean,
	fixedOverheadUpperBound: () => number,
	fixedOverheadExact: () => number,
): { readonly messages: AgentMessage[]; readonly fastAccepted: boolean; readonly exactFixedOverhead: number } {
	if (
		model === undefined ||
		!Number.isFinite(model.contextWindow) ||
		model.contextWindow <= 0 ||
		messages.length === 0
	) {
		return { messages, fastAccepted: true, exactFixedOverhead: 0 };
	}

	const usableContext = Math.floor(model.contextWindow / CONTEXT_HEADROOM);
	const outputReserve = Math.min(
		Math.floor(usableContext / 4),
		Number.isFinite(model.maxTokens) ? Math.max(0, model.maxTokens) : 0,
	);
	const overflowCeiling = contextOverflowCeiling(model);
	const inputBudget = Math.min(
		Math.max(0, usableContext - outputReserve),
		overflowCeiling ?? Number.POSITIVE_INFINITY,
	);
	const reported = useReportedUsage && findLastAssistantUsage(messages) !== undefined;
	const fastBudget = reported ? inputBudget : Math.max(0, inputBudget - fixedOverheadUpperBound());
	if (estimateContextMessageTokensUpperBound(messages, useReportedUsage) <= fastBudget) {
		return { messages, fastAccepted: true, exactFixedOverhead: 0 };
	}

	const exactFixedOverhead = fixedOverheadExact();
	const budget = Math.max(0, inputBudget - exactFixedOverhead);
	if (estimateContextMessageTokens(messages, useReportedUsage) <= (reported ? inputBudget : budget)) {
		return { messages, fastAccepted: false, exactFixedOverhead };
	}

	const candidates: CandidateSection[] = [];
	const candidateIndexes: number[] = [];
	const base = messages.slice();
	for (const [index, message] of base.entries()) {
		const text = textContent(message);
		if (text === undefined) continue;
		const section = parseCandidateSection(message, text);
		if (section === undefined) continue;
		candidates.push(section);
		candidateIndexes.push(index);
		base[index] = replaceTextContent(message, `${section.prefix}${section.suffix}`);
	}

	let guarded = messages;
	if (candidates.length > 0) {
		const entries = candidates.flatMap((section, sectionIndex) =>
			section.blocks.map((block, blockIndex) => ({ block, sectionIndex, blockIndex })),
		);
		const omissionMarker = (count: number): string => `\n\n${GUARD_MARKER} Retrieval candidates omitted: ${count}.\n`;
		const markerTokens = candidates.length * Math.ceil(omissionMarker(entries.length).length / 4);
		let remaining = Math.max(0, budget - estimateContextMessageTokens(base, false) - markerTokens);
		entries.sort(
			(a, b) => a.block.rank - b.block.rank || a.sectionIndex - b.sectionIndex || a.blockIndex - b.blockIndex,
		);
		const kept = new Set<CandidateBlock>();
		for (const { block } of entries) {
			const tokens = Math.max(1, estimateTextTokens(block.text));
			if (tokens > remaining) break;
			remaining -= tokens;
			kept.add(block);
		}

		if (kept.size < entries.length) {
			const sectionByMessage = new Map(candidateIndexes.map((messageIndex, i) => [messageIndex, candidates[i]]));
			guarded = base.map((message, index) => {
				const section = sectionByMessage.get(index);
				if (section === undefined) return message;
				const keptBlocks = section.blocks.filter((block) => kept.has(block));
				const omitted = section.blocks.length - keptBlocks.length;
				if (omitted === 0) return messages[index] ?? message;
				const marker = omissionMarker(omitted);
				return replaceTextContent(
					message,
					`${section.prefix}${keptBlocks.map((block) => block.text).join("")}${marker}${section.suffix}`,
				);
			});
		}
	}
	if (guarded !== messages && estimateContextMessageTokens(guarded, false) <= budget) {
		return { messages: guarded, fastAccepted: false, exactFixedOverhead };
	}
	return { messages: fitNewestToolResult(guarded, budget), fastAccepted: false, exactFixedOverhead };
}

function estimateContextMessageTokensUpperBound(messages: readonly AgentMessage[], useReportedUsage = false): number {
	if (useReportedUsage) {
		const usage = findLastAssistantUsage(messages);
		if (usage !== undefined) {
			return (
				calculateContextTokens(usage.usage) +
				messages
					.slice(usage.index + 1)
					.reduce((total, message) => total + estimateMessageTokensUpperBound(message), 0)
			);
		}
	}
	return messages.reduce((total, message) => total + estimateMessageTokensUpperBound(message), 0);
}

function estimateMessageTokensUpperBound(message: AgentMessage): number {
	if (message.role === "system") return estimateSystemMessageTokensUpperBound(message);
	const estimate = estimateTokens(message) + tokensBeyondCharGuessUpperBound(messageTextParts(message));
	return message.role === "toolResult" ? estimate + Math.ceil(message.toolName.length / 4) : estimate;
}

function estimateSystemMessageTokensUpperBound(message: SystemMessage): number {
	const parts: string[] = [];
	let chars = 0;
	if (typeof message.content === "string") parts.push(message.content);
	else {
		for (const block of message.content) {
			if (block.type === "text") parts.push(block.text);
			else if (block.type === "image") chars += 4_800;
		}
	}
	parts.push(
		JSON.stringify(message.sections ?? {}),
		JSON.stringify(message.toolsAdded ?? []),
		JSON.stringify(message.toolsRemoved ?? []),
	);
	for (const part of parts) chars += part.length;
	return Math.ceil(chars / 4) + tokensBeyondCharGuessUpperBound(parts);
}

export function estimateContextMessageTokens(messages: readonly AgentMessage[], useReportedUsage = false): number {
	if (useReportedUsage) {
		const usage = findLastAssistantUsage(messages);
		if (usage !== undefined) {
			return (
				calculateContextTokens(usage.usage) +
				messages.slice(usage.index + 1).reduce((total, message) => total + estimateMessageTokens(message), 0)
			);
		}
	}
	return messages.reduce((total, message) => total + estimateMessageTokens(message), 0);
}

function fitNewestToolResult(messages: AgentMessage[], inputBudget: number): AgentMessage[] {
	const lastIndex = messages.length - 1;
	const last = messages[lastIndex];
	if (last?.role !== "toolResult") return messages;
	const others = messages.reduce(
		(total, message, index) => (index === lastIndex ? total : total + estimateMessageTokens(message)),
		0,
	);
	if (others >= inputBudget) return messages;
	const fitted = fitMessageToTokens(last, inputBudget - others);
	return fitted === last ? messages : [...messages.slice(0, lastIndex), fitted];
}

const MAX_FIT_ATTEMPTS = 6;

function fitMessageToTokens(message: AgentMessage, maxTokens: number): AgentMessage {
	const original = textContent(message);
	if (original === undefined) return message;
	const marker = `\n\n${GUARD_MARKER}\n`;
	const overhead = estimateMessageTokens(replaceTextContent(message, ""));
	const density = Math.max(0, estimateMessageTokens(message) - overhead) / Math.max(1, original.length);
	let chars = density > 0 ? Math.floor((maxTokens - overhead) / density) : original.length;
	for (let attempt = 0; attempt < MAX_FIT_ATTEMPTS && chars > 0; attempt++) {
		const candidate = replaceTextContent(message, excerpt(original, chars, marker));
		const tokens = estimateMessageTokens(candidate);
		if (tokens <= maxTokens) return candidate;
		const scaled = Math.floor(((chars * Math.max(0, maxTokens - overhead)) / Math.max(1, tokens - overhead)) * 0.98);
		chars = Math.min(chars - 1, scaled);
	}
	return replaceTextContent(message, marker);
}

function excerpt(text: string, maxChars: number, marker: string): string {
	if (text.length <= maxChars) return text;
	const available = Math.max(0, maxChars - marker.length);
	const head = Math.ceil(available * 0.7);
	const tail = Math.max(0, available - head);
	return `${text.slice(0, head)}${marker}${tail > 0 ? text.slice(-tail) : ""}`;
}

function estimateMessageTokens(message: AgentMessage): number {
	if (message.role === "system") return estimateSystemMessageTokens(message);
	const estimate = estimateTokens(message) + tokensBeyondCharGuess(messageTextParts(message));
	return message.role === "toolResult" ? estimate + Math.ceil(message.toolName.length / 4) : estimate;
}

function estimateSystemMessageTokens(message: SystemMessage): number {
	const parts: string[] = [];
	let chars = 0;
	if (typeof message.content === "string") parts.push(message.content);
	else {
		for (const block of message.content) {
			if (block.type === "text") parts.push(block.text);
			else if (block.type === "image") chars += 4_800;
		}
	}
	parts.push(
		JSON.stringify(message.sections ?? {}),
		JSON.stringify(message.toolsAdded ?? []),
		JSON.stringify(message.toolsRemoved ?? []),
	);
	for (const part of parts) chars += part.length;
	return Math.ceil(chars / 4) + tokensBeyondCharGuess(parts);
}

function messageTextParts(message: AgentMessage): string[] {
	switch (message.role) {
		case "user":
		case "custom":
		case "toolResult":
			return typeof message.content === "string"
				? [message.content]
				: message.content.flatMap((block) => (block.type === "text" ? [block.text] : []));
		case "assistant":
			return message.content.flatMap((block) => {
				if (block.type === "text") return [block.text];
				if (block.type === "thinking") return [block.thinking];
				if (block.type === "toolCall") return [`${block.name}${JSON.stringify(block.arguments)}`];
				return [];
			});
		case "bashExecution":
			return [message.command, message.output];
		case "branchSummary":
		case "compactionSummary":
			return [message.summary];
		default:
			return [];
	}
}

function findLastAssistantUsage(
	messages: readonly AgentMessage[],
): { readonly index: number; readonly usage: AssistantMessage["usage"] } | undefined {
	for (let index = messages.length - 1; index >= 0; index--) {
		const message = messages[index];
		if (message?.role !== "assistant" || message.stopReason === "aborted" || message.stopReason === "error") continue;
		if (calculateContextTokens(message.usage) > 0) return { index, usage: message.usage };
	}
	return undefined;
}

function textContent(message: AgentMessage): string | undefined {
	if (message.role === "system") {
		if (typeof message.content === "string") return message.content;
		return message.content
			.filter((block): block is { type: "text"; text: string } => block.type === "text")
			.map((block) => block.text)
			.join("");
	}
	if (message.role === "user" || message.role === "toolResult") {
		if (typeof message.content === "string") return message.content;
		let text = "";
		for (const block of message.content) {
			if (block.type !== "text") return undefined;
			text += block.text;
		}
		return text;
	}
	if (message.role === "assistant") {
		let text = "";
		for (const block of message.content) if (block.type === "text") text += block.text;
		return text.length > 0 ? text : undefined;
	}
	return undefined;
}

function replaceTextContent(message: AgentMessage, text: string): AgentMessage {
	if (message.role === "system") return { ...message, content: text };
	if (message.role === "user") {
		if (typeof message.content === "string") return { ...message, content: text };
		return { ...message, content: [{ type: "text", text }] };
	}
	if (message.role === "toolResult") return { ...message, content: [{ type: "text", text }] };
	if (message.role === "assistant") {
		const content: typeof message.content = [];
		let replaced = false;
		for (const block of message.content) {
			if (block.type !== "text") {
				content.push(block);
				continue;
			}
			if (replaced) continue;
			replaced = true;
			content.push({ ...block, text });
		}
		return replaced ? { ...message, content } : message;
	}
	return message;
}

function parseCandidateSection(message: AgentMessage, text: string): CandidateSection | undefined {
	if (message.role === "user") {
		const markerMatch =
			/(?:Baseline retrieval (?:evidence \(already gathered for you\)|context):|initial candidates:)/u.exec(text);
		if (markerMatch === null) return undefined;
		const sectionStart = (markerMatch.index ?? 0) + markerMatch[0].length;
		const sectionEnd = findBaselineSectionEnd(text, sectionStart);
		if (!/^\[e?\d+\] /mu.test(text.slice(sectionStart, sectionEnd))) return undefined;
		return splitCandidates(text, sectionStart, sectionEnd, { lists: true });
	}
	if (message.role !== "toolResult") return undefined;
	const isRetrieval =
		RETRIEVAL_TOOL_NAMES[message.toolName] === true || message.toolName.startsWith(RETRIEVAL_TOOL_PREFIX);
	if (!isRetrieval) return undefined;
	const diagnosticsStart = text.indexOf("\n\nDiagnostics:");
	return splitCandidates(text, 0, diagnosticsStart >= 0 ? diagnosticsStart : text.length);
}
function findBaselineSectionEnd(text: string, startIndex: number): number {
	const endMarkers = [
		"\n\nProduce the best",
		"\n\nTreat candidates as unverified evidence",
		"\n\nFormatting and content rules",
	];
	const positions = endMarkers.map((marker) => text.indexOf(marker, startIndex)).filter((index) => index >= 0);
	return positions.length > 0 ? Math.min(...positions) : text.length;
}

const LIST_HEADING_TAIL = /\n[^\n]*initial candidates[^\n]*:\n$/u;

function splitCandidates(
	text: string,
	sectionStart: number,
	sectionEnd: number,
	options: { readonly pattern?: RegExp; readonly lists?: boolean } = {},
): CandidateSection | undefined {
	const region = text.slice(sectionStart, sectionEnd);
	const matches = [...region.matchAll(options.pattern ?? /^\[e?\d+\] [^\n]*(?:\n|$)/gmu)];
	const firstStart = matches[0]?.index;
	if (firstStart === undefined) return undefined;
	const blocks: CandidateBlock[] = [];
	let rank = 0;
	let heading = "";
	for (const [index, match] of matches.entries()) {
		const start = match.index ?? 0;
		const end = index + 1 < matches.length ? (matches[index + 1]?.index ?? region.length) : region.length;
		const raw = region.slice(start, end);
		const tail = options.lists === true ? LIST_HEADING_TAIL.exec(raw) : null;
		blocks.push({ text: heading + (tail === null ? raw : raw.slice(0, tail.index)), rank });
		rank = tail === null ? rank + 1 : 0;
		heading = tail === null ? "" : tail[0];
	}
	return {
		prefix: text.slice(0, sectionStart) + region.slice(0, firstStart),
		suffix: text.slice(sectionEnd),
		blocks,
	};
}
