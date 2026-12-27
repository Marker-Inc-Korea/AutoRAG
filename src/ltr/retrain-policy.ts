export const MIN_TRAINING_RUNS = 300;

export function shouldRetrain(input: {
	readonly loggedRuns: number;
	readonly lastAttemptRuns: number | undefined;
	readonly minNewRuns: number;
}): boolean {
	if (input.loggedRuns < MIN_TRAINING_RUNS) return false;
	return input.loggedRuns - (input.lastAttemptRuns ?? 0) >= input.minNewRuns;
}
