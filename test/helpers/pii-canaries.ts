import { readFileSync } from "node:fs";

interface PiiCase {
	readonly rule: string;
	readonly input: string;
	readonly expected: string;
}

const MARKER = /\[REDACTED:[a-z-]+\]/gu;

export interface PiiCanary {
	readonly rule: string;
	readonly text: string;
	readonly value: string;
}

export function loadPiiCanaries(): PiiCanary[] {
	const cases = JSON.parse(
		readFileSync(new URL("../fixtures/privacy/pii-cases.json", import.meta.url), "utf-8"),
	) as PiiCase[];
	const canaries: PiiCanary[] = [];
	for (const { rule, input, expected } of cases) {
		if (input === expected) continue;
		const markers = [...expected.matchAll(MARKER)];
		if (markers.length !== 1) continue;
		const marker = markers[0]!;
		const suffixLength = expected.length - marker.index - marker[0].length;
		canaries.push({ rule, text: input, value: input.slice(marker.index, input.length - suffixLength) });
	}
	return canaries;
}
