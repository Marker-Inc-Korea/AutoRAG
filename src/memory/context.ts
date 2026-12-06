import type { Embedder } from "../embedding/embedder.ts";
import type { JudgedEvidenceRecord } from "./judged-evidence.ts";
import type { RetrievalInsight, RetrievalMemory } from "./memory.ts";
import { CURRENT_CONVERSATION_RECORD_LIMIT, renderMemoryContext } from "./renderer.ts";
import { findSimilarQuestions, SIMILAR_QUESTION_LIMIT, type SimilarQuestion } from "./similar-queries.ts";

export interface MemoryContextOptions {
	readonly conversationId: string;
	readonly isVisible?: (record: JudgedEvidenceRecord) => boolean;
	readonly isInsightVisible?: (insight: RetrievalInsight) => boolean;
	readonly embedder?: Embedder;
	readonly vectorStorePath?: string;
}

export interface MemoryContext {
	readonly text: string;
	readonly empty: boolean;
	readonly current: readonly JudgedEvidenceRecord[];
	readonly related: readonly SimilarQuestion[];
	readonly similar: readonly SimilarQuestion[];
	readonly currentCount: number;
	readonly similarCount: number;
	readonly insightCount: number;
	readonly fallbackReason?: string;
}

export async function loadMemoryContext(
	memory: RetrievalMemory,
	query: string,
	options: MemoryContextOptions,
): Promise<MemoryContext> {
	const { isVisible } = options;
	const currentConversation = memory.getConversationEvidence(options.conversationId);
	const pastEvidence = memory.getJudgedEvidence();
	const current = isVisible === undefined ? currentConversation : currentConversation.filter(isVisible);
	const past = isVisible === undefined ? pastEvidence : pastEvidence.filter(isVisible);
	const currentQuestions = new Set(current.map((record) => record.question)).size;
	const similarResult = await findSimilarQuestions(past, query, {
		limit: SIMILAR_QUESTION_LIMIT + currentQuestions,
		...(options.embedder !== undefined ? { embedder: options.embedder } : {}),
		...(options.vectorStorePath !== undefined ? { vectorStorePath: options.vectorStorePath } : {}),
	});
	const related = similarResult.questions.slice(0, SIMILAR_QUESTION_LIMIT);
	const similar = similarResult.questions
		.map((question) => ({
			...question,
			records: question.records.filter((record) => record.conversationId !== options.conversationId),
		}))
		.filter((question) => question.records.length > 0)
		.slice(0, SIMILAR_QUESTION_LIMIT);
	const matchedInsights = memory.getInsights(query);
	const insights =
		options.isInsightVisible === undefined ? matchedInsights : matchedInsights.filter(options.isInsightVisible);
	const text = renderMemoryContext({ current, similar, insights });
	return {
		text,
		empty: current.length === 0 && similar.length === 0 && insights.length === 0,
		current,
		related,
		similar,
		currentCount: Math.min(current.length, CURRENT_CONVERSATION_RECORD_LIMIT),
		similarCount: similar.length,
		insightCount: insights.length,
		...(similarResult.fallbackReason !== undefined ? { fallbackReason: similarResult.fallbackReason } : {}),
	};
}
