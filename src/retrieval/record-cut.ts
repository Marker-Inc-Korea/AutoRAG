export const OVERFETCH_ABSOLUTE_CAP = 300;

export const MAX_FUSION_DEPTH = 10;

export const MAX_PER_RECORD = 300;

export const DEFAULT_RESULT_CHARS = 60_000;

export const DEFAULT_MIN_READ_CHARS = 2_000;

export interface CutByRecordOptions<T> {
	readonly perRecord: number;
	readonly reserve: number;
	readonly recordOf: (hit: T) => string | undefined;
}

export function cutByRecord<T>(results: readonly T[], limit: number, options: CutByRecordOptions<T>): T[] {
	if (limit < 1 || results.length <= limit) return [...results];
	const perRecord = Math.max(options.perRecord, 1);
	const reserve = Math.min(Math.max(options.reserve, 0), limit);
	const keys = results.map((result, index) => options.recordOf(result) ?? `\0unkeyed:${index}`);
	const chosen = new Set<number>();
	const perKey = new Map<string, number>();
	const take = (index: number): void => {
		chosen.add(index);
		const key = keys[index]!;
		perKey.set(key, (perKey.get(key) ?? 0) + 1);
	};

	const head = limit - reserve;
	for (const [index, key] of keys.entries()) {
		if (chosen.size >= head) break;
		if ((perKey.get(key) ?? 0) < perRecord) take(index);
	}
	for (const [index, key] of keys.entries()) {
		if (chosen.size >= limit) break;
		if (!perKey.has(key)) take(index);
	}
	for (let index = 0; index < results.length && chosen.size < limit; index++) {
		if (!chosen.has(index)) take(index);
	}
	return [...chosen].sort((a, b) => a - b).map((index) => results[index]!);
}

export interface RecordCutOptions {
	readonly enabled?: boolean;
	readonly depth?: number;
	readonly newRecordShare?: number;
	readonly perRecordFloor?: number;
	readonly perRecordDivisor?: number;
	readonly resultChars?: number;
	readonly minReadChars?: number;
}

export class RecordCut {
	readonly depth: number;
	readonly newRecordShare: number;
	readonly perRecordFloor: number;
	readonly perRecordDivisor: number;
	readonly resultChars: number;
	readonly minReadChars: number;

	constructor(options: RecordCutOptions = {}) {
		this.depth = options.depth ?? 3;
		this.newRecordShare = options.newRecordShare ?? 0.5;
		this.perRecordFloor = options.perRecordFloor ?? 4;
		this.perRecordDivisor = options.perRecordDivisor ?? 6;
		this.resultChars = options.resultChars ?? DEFAULT_RESULT_CHARS;
		this.minReadChars = options.minReadChars ?? DEFAULT_MIN_READ_CHARS;
	}

	fusedLimit(limit: number, cap: number): number {
		return Math.max(limit, Math.min(limit * this.depth, cap));
	}

	perRecord(limit: number): number {
		return Math.max(this.perRecordFloor, Math.floor(limit / this.perRecordDivisor));
	}

	cut<T>(results: readonly T[], limit: number, recordOf: (hit: T) => string | undefined): T[] {
		return cutByRecord(results, limit, {
			perRecord: this.perRecord(limit),
			reserve: Math.floor(limit * this.newRecordShare),
			recordOf,
		});
	}
}

function integerInRange(value: number | undefined, name: string, low: number, high: number): void {
	if (value !== undefined && (!Number.isInteger(value) || value < low || value > high)) {
		throw new RangeError(`${name} must be an integer from ${low} to ${high}`);
	}
}

export function recordCutFromOptions(options: RecordCutOptions | undefined): RecordCut | undefined {
	if (options?.enabled === false) return undefined;
	return validatedRecordCut(options ?? {});
}

function validatedRecordCut(options: RecordCutOptions): RecordCut {
	integerInRange(options.depth, "depth", 1, MAX_FUSION_DEPTH);
	integerInRange(options.perRecordFloor, "perRecordFloor", 1, MAX_PER_RECORD);
	integerInRange(options.perRecordDivisor, "perRecordDivisor", 1, MAX_PER_RECORD);
	if (options.newRecordShare !== undefined && !(options.newRecordShare >= 0 && options.newRecordShare <= 1)) {
		throw new RangeError("newRecordShare must be a number from 0 to 1");
	}
	return new RecordCut(options);
}

export function fairShares(sizes: readonly number[], total: number): number[] {
	const shares = sizes.map(() => 0);
	let remaining = Math.max(0, total);
	const pending = sizes.map((_, index) => index).sort((a, b) => Math.max(0, sizes[a]!) - Math.max(0, sizes[b]!));
	while (pending.length > 0) {
		const equal = Math.floor(remaining / pending.length);
		const index = pending[0]!;
		const need = Math.max(0, sizes[index]!);
		if (need <= equal) {
			shares[index] = need;
			remaining -= need;
			pending.shift();
			continue;
		}
		for (const rest of pending) shares[rest] = equal;
		break;
	}
	return shares;
}

export function planReadBudget(sizes: readonly number[], total: number, minRead: number): (number | undefined)[] {
	let shares = fairShares(sizes, total);
	let count = sizes.length;
	const starved = (): boolean => shares.some((share, index) => share < Math.min(minRead, Math.max(0, sizes[index]!)));
	while (count > 1 && starved()) {
		count--;
		shares = fairShares(sizes.slice(0, count), total);
	}
	return sizes.map((_, index) => (index < count ? shares[index] : undefined));
}
