export const DUPEY_MIN_VERSION = "0.3.3";

const VERSION_LINE = /^dupey\s+(\d+\.\d+\.\d+)(?:[-+][^\s]*)?\s*$/mu;

export function parseDupeyVersion(output: string): string | undefined {
	return VERSION_LINE.exec(output)?.[1];
}

export function isSupportedDupeyVersion(version: string): boolean {
	const have = version.split(".").map((part) => Number.parseInt(part, 10));
	const need = DUPEY_MIN_VERSION.split(".").map((part) => Number.parseInt(part, 10));
	for (let index = 0; index < need.length; index += 1) {
		const left = have[index] ?? 0;
		const right = need[index] ?? 0;
		if (left !== right) return left > right;
	}
	return true;
}
