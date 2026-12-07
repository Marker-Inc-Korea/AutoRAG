import { servingRows } from "../memory/ltr-export.ts";
import { chunkIdOf, type RankingRunRecord } from "../memory/ranking-log.ts";
import type { RetrievalResult } from "../retrieval/types.ts";
import { loadLtrModel, ltrDirectory, resolveLtrModel } from "./model-store.ts";
import type { XgboostModel } from "./xgboost-model.ts";

export interface LtrScorerConfig {
	readonly enabled: boolean;
	readonly model?: string;
	readonly memoryPath: string;
}

export interface LtrRankOutcome {
	readonly results: RetrievalResult[];
	readonly scored: number;
	readonly error?: string;
}

export type LtrScorer =
	| { readonly status: "disabled" }
	| { readonly status: "no-model"; readonly reason: string }
	| { readonly status: "unusable"; readonly modelId: string; readonly reason: string }
	| {
			readonly status: "active";
			readonly modelId: string;
			rank(snapshot: RankingRunRecord, reranked: readonly RetrievalResult[]): LtrRankOutcome;
	  };

export function createLtrScorer(config: LtrScorerConfig): LtrScorer {
	if (!config.enabled) return { status: "disabled" };
	const directory = ltrDirectory(config.memoryPath);
	const meta = resolveLtrModel(directory, config.model);
	if (meta === undefined) {
		return {
			status: "no-model",
			reason:
				config.model === undefined || config.model === "latest"
					? "no trained model has passed the holdout gate yet; run `autorag ltr train`"
					: `model "${config.model}" does not exist; run \`autorag ltr list\``,
		};
	}
	let model: XgboostModel;
	try {
		model = loadLtrModel(directory, meta.id).model;
	} catch (error) {
		return { status: "unusable", modelId: meta.id, reason: error instanceof Error ? error.message : String(error) };
	}
	return {
		status: "active",
		modelId: meta.id,
		rank(snapshot, reranked) {
			try {
				const scores = new Map<string, number>();
				for (const row of servingRows(snapshot)) scores.set(row.chunkId, model.predict(row.features));
				const scored: { result: RetrievalResult; score: number }[] = [];
				const unscored: RetrievalResult[] = [];
				for (const result of reranked) {
					const score = scores.get(chunkIdOf(result.source, result.content));
					if (score === undefined) unscored.push(result);
					else scored.push({ result, score });
				}
				const ordered = scored
					.map((entry, index) => ({ ...entry, index }))
					.sort((a, b) => b.score - a.score || a.index - b.index)
					.map((entry) => entry.result);
				return { results: [...ordered, ...unscored], scored: scored.length };
			} catch (error) {
				return { results: [...reranked], scored: 0, error: error instanceof Error ? error.message : String(error) };
			}
		},
	};
}
