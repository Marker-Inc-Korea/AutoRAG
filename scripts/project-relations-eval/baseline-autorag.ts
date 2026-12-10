import { z } from "zod";
import type { RunObservation } from "./metrics.ts";

export const BASELINE_SHA = "0d0bc519093297e6e5f453921f47d0a58b20dd50";

const searchResult = z.object({
	answer: z.string(),
	results: z.array(
		z.object({ source: z.string().optional(), title: z.string(), number: z.number(), summary: z.string() }),
	),
});

export function parseBaselineSearch(stdout: string) {
	const objects: unknown[] = [];
	let start = -1;
	let depth = 0;
	let quoted = false;
	let escaped = false;
	for (let index = 0; index < stdout.length; index++) {
		const character = stdout[index];
		if (depth === 0) {
			if (/\s/u.test(character)) continue;
			if (character !== "{") throw new Error("Unexpected stdout outside AutoRAG JSON");
			start = index;
		}
		if (quoted) {
			if (escaped) escaped = false;
			else if (character === "\\") escaped = true;
			else if (character === '"') quoted = false;
			continue;
		}
		if (character === '"') quoted = true;
		else if (character === "{") depth++;
		else if (character === "}" && --depth === 0) {
			objects.push(JSON.parse(stdout.slice(start, index + 1)));
		}
	}
	if (depth !== 0 || quoted) throw new Error("Truncated AutoRAG stdout");
	return searchResult.parse(objects.at(-1));
}

export async function evaluateBaselineAutoRag(
	query: string,
	invoke: (args: readonly string[]) => Promise<string>,
	fixtureOf: (source: string) => string | undefined,
): Promise<RunObservation> {
	const result = parseBaselineSearch(await invoke(["search", query, "--json"]));
	const mapped = result.results.map((item) => (item.source === undefined ? undefined : fixtureOf(item.source)));
	return {
		status: "complete",
		...(mapped.every((id) => id !== undefined)
			? { included: mapped }
			: {
					issues: [
						{
							kind: "evaluation_data_unavailable",
							detail: "AutoRAG returned source identities that could not all be mapped",
						},
					],
				}),
		details: { search: result, mapped },
	};
}
