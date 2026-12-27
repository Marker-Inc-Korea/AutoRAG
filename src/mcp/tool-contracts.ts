type JsonSchema = Readonly<Record<string, unknown>>;

const str = { type: "string" } as const;
const num = { type: "number" } as const;
const bool = { type: "boolean" } as const;
const strings = { type: "array", items: str } as const;
const nums = { type: "array", items: num } as const;
const diagnostics = { type: "array", items: { type: "object" } } as const;

function obj(properties: Record<string, JsonSchema>, optional: readonly string[] = []): JsonSchema {
	return {
		type: "object",
		properties,
		required: Object.keys(properties).filter((key) => !optional.includes(key)),
	};
}

export const TOOL_ERROR_SCHEMA: JsonSchema = obj(
	{ ok: { const: false }, errorCode: str, message: str, hint: str, suggestedPath: str },
	["hint", "suggestedPath"],
);

export interface ToolContract {
	readonly success: JsonSchema;
	readonly notes: string;
}

export const PATH_RULE =
	"Paths: pass a `source` or `path` value from a result unchanged. A relative path is resolved inside each search root and must not start with the root folder's name.";

export const TOOL_CONTRACTS: Readonly<Record<string, ToolContract>> = {
	"autorag.search": {
		success: obj({
			ok: { const: true },
			query: str,
			stale: bool,
			candidateFiles: {
				type: "array",
				items: obj({ source: str, score: num, hits: num, pages: nums, sections: strings, preview: str }, [
					"pages",
					"sections",
				]),
			},
			results: {
				type: "array",
				items: obj(
					{
						number: num,
						source: str,
						method: str,
						score: num,
						metadata: { type: "object" },
						content: str,
						truncated: { const: true },
					},
					["truncated"],
				),
			},
			diagnostics,
		}),
		notes: "`candidateFiles` has one entry per file; `results` has one entry per matching chunk, with `truncated: true` only when its `content` was cut. `source` is an absolute path that autorag.read and autorag.grep accept unchanged as `path`.",
	},
	"autorag.grep": {
		success: obj({
			ok: { const: true },
			pattern: str,
			stale: bool,
			matchCount: num,
			matchedSources: strings,
			truncated: bool,
			output: str,
			diagnostics,
		}),
		notes: '`output` is text grouped by file: the file path, then `(section "...")` lines, then `L<n>: <matching line>` and `L<n>- <context line>`. `truncated` is true when `limit` cut the matches. No match is a success with `matchCount` 0.',
	},
	"autorag.read": {
		success: obj(
			{
				ok: { const: true },
				source: str,
				lineStart: num,
				lineEnd: num,
				totalLines: num,
				hasMore: bool,
				nextOffset: num,
				truncated: bool,
				content: str,
			},
			["nextOffset"],
		),
		notes: "Each `content` line reads `L<n>| <text>`. While `hasMore` is true, call again with `offset: nextOffset` to continue.",
	},
	"autorag.search.files": {
		success: obj({
			ok: { const: true },
			backend: str,
			results: { type: "array", items: obj({ path: str, type: { enum: ["file", "folder"] } }) },
			truncated: bool,
			diagnostics,
		}),
		notes: "Matches file and folder names, never contents. The matches are in `results`; the result itself is not an array.",
	},
	"autorag.datasources.list": {
		success: obj({
			ok: { const: true },
			datasources: {
				type: "array",
				items: obj({
					datasourceId: str,
					name: str,
					type: str,
					description: str,
					tags: strings,
					capabilities: strings,
					status: { enum: ["active", "stub"] },
					sourceScopes: strings,
				}),
			},
		}),
		notes: "`datasourceId` is an opaque identifier: pass it unchanged wherever a datasource id is accepted.",
	},
};

export function contractOutputSchema(name: string): JsonSchema | undefined {
	const contract = TOOL_CONTRACTS[name];
	if (contract === undefined) return undefined;
	return { anyOf: [contract.success, TOOL_ERROR_SCHEMA] };
}

export function renderSchemaType(schema: JsonSchema): string {
	if ("const" in schema) return JSON.stringify(schema.const);
	if (Array.isArray(schema.enum)) return schema.enum.map((value) => JSON.stringify(value)).join(" | ");
	if (Array.isArray(schema.anyOf)) return (schema.anyOf as JsonSchema[]).map(renderSchemaType).join(" | ");
	if (schema.type === "array") {
		const item = renderSchemaType((schema.items ?? {}) as JsonSchema);
		return item.includes(" | ") && !item.startsWith("{") ? `(${item})[]` : `${item}[]`;
	}
	if (schema.type === "object") {
		const properties = (schema.properties ?? {}) as Record<string, JsonSchema>;
		const required = new Set((schema.required ?? []) as string[]);
		const fields = Object.entries(properties).map(
			([key, value]) => `${key}${required.has(key) ? "" : "?"}: ${renderSchemaType(value)}`,
		);
		return fields.length === 0 ? "object" : `{ ${fields.join("; ")} }`;
	}
	return typeof schema.type === "string" ? schema.type : "unknown";
}

export function describeContract(name: string): string | undefined {
	const contract = TOOL_CONTRACTS[name];
	if (contract === undefined) return undefined;
	return `Returns ${renderSchemaType(contract.success)}, or ${renderSchemaType(TOOL_ERROR_SCHEMA)} on failure. ${contract.notes}`;
}
