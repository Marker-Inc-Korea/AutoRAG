import type { Embedder } from "../embedding/embedder.ts";
import type { JudgedEvidenceRecord } from "./judged-evidence.ts";
import type { RetrievalInsight, RetrievalMemory } from "./memory.ts";
import { CURRENT_CONVERSATION_RECORD_LIMIT, renderMemoryContext } from "./renderer.ts";
import { findSimilarQuestions, SIMILAR_QUESTION_LIMIT, type SimilarQuestion } from "./similar-queries.ts";

export interface MemoryContextOptions {
	readonly conversationId: string;
	readonly canReuseSource?: (source: string, quote?: string) => Promise<boolean>;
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
	let current = isVisible === undefined ? currentConversation : currentConversation.filter(isVisible);
	const past = isVisible === undefined ? pastEvidence : pastEvidence.filter(isVisible);
	const currentQuestions = new Set(current.map((record) => record.question)).size;
	const similarResult = await findSimilarQuestions(past, query, {
		limit: SIMILAR_QUESTION_LIMIT + currentQuestions,
		...(options.embedder !== undefined ? { embedder: options.embedder } : {}),
		...(options.vectorStorePath !== undefined ? { vectorStorePath: options.vectorStorePath } : {}),
	});
	let related = similarResult.questions.slice(0, SIMILAR_QUESTION_LIMIT);
	let similar = similarResult.questions
		.map((question) => ({
			...question,
			records: question.records.filter((record) => record.conversationId !== options.conversationId),
		}))
		.filter((question) => question.records.length > 0)
		.slice(0, SIMILAR_QUESTION_LIMIT);
	const matchedInsights = memory.getInsights(query);
	let insights =
		options.isInsightVisible === undefined ? matchedInsights : matchedInsights.filter(options.isInsightVisible);
	let withheld = false;
	if (options.canReuseSource) {
		const recent = current.slice(-CURRENT_CONVERSATION_RECORD_LIMIT);
		const records = [
			...new Map(
				[...recent, ...related.flatMap((q) => q.records), ...similar.flatMap((q) => q.records)].map((record) => [
					record.id,
					record,
				]),
			).values(),
		];
		const hidden = new Set<string>();
		const canReuse = options.canReuseSource;
		for (let start = 0; start < records.length; start += 4) {
			await Promise.all(
				records.slice(start, start + 4).map(async (record) => {
					if (!(await canReuse(record.source, record.excerpt))) hidden.add(record.id);
				}),
			);
		}
		if (hidden.size > 0) {
			const keep = (record: JudgedEvidenceRecord) => !hidden.has(record.id);
			const filterGroups = (groups: readonly SimilarQuestion[]) =>
				groups
					.map((group) => ({ ...group, records: group.records.filter(keep) }))
					.filter((group) => group.records.length > 0);
			current = recent.filter(keep);
			related = filterGroups(related);
			similar = filterGroups(similar);
			withheld = true;
		}
		const visibleInsights = [];
		for (const insight of insights) {
			const usable = await Promise.all(insight.recommendedSources.map((source) => canReuse(source)));
			if (usable.every(Boolean)) visibleInsights.push(insight);
		}
		insights = visibleInsights;
	}
	const rendered = renderMemoryContext({ current, similar, insights });
	const text = withheld
		? `${rendered}\nSome previous evidence changed or could not be verified. Search again and refresh the datasource if needed.`
		: rendered;
	return {
		text,
		empty: !withheld && current.length === 0 && similar.length === 0 && insights.length === 0,
		current,
		related,
		similar,
		currentCount: Math.min(current.length, CURRENT_CONVERSATION_RECORD_LIMIT),
		similarCount: similar.length,
		insightCount: insights.length,
		...(similarResult.fallbackReason !== undefined ? { fallbackReason: similarResult.fallbackReason } : {}),
	};
}
