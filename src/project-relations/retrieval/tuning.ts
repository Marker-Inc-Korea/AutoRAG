export interface RetrievalTuning {
	readonly chunksPerCandidate: number;
	readonly maxFetchDepth: number;
	readonly maxAdditionalQueryTerms: number;
	readonly hitProbeChars: number;
}

export const DEFAULT_RETRIEVAL_TUNING: RetrievalTuning = {
	chunksPerCandidate: 5,
	maxFetchDepth: 100,
	maxAdditionalQueryTerms: 6,
	hitProbeChars: 60,
};

export function resolveTuning(overrides: Partial<RetrievalTuning> = {}): RetrievalTuning {
	const tuning = { ...DEFAULT_RETRIEVAL_TUNING, ...overrides };
	for (const [name, value] of Object.entries(tuning)) {
		if (!Number.isInteger(value) || value < 1) {
			throw new Error(`retrieval tuning ${name} must be a positive integer, got ${value}`);
		}
	}
	return tuning;
}
