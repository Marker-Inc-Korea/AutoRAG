import {
	type CodemodeCall,
	type CodemodeError,
	type CodemodeResult,
	CodemodeSandbox,
	CodemodeSourceError,
	type CodemodeTool,
	type ParsedCodemodeSource,
	parseCodemodeSource,
	renderToolSample,
	toCodemodeIdentifier,
} from "@earendil-works/pi-codemode";
import type { McpServer } from "@modelcontextprotocol/server";
import { z } from "zod";
import { contractOutputSchema, describeContract, PATH_RULE } from "./tool-contracts.ts";

export const CODE_TOOL_NAME = "autorag.code";

export const CODE_CALLABLE_TOOLS: ReadonlySet<string> = new Set([
	"autorag.search",
	"autorag.grep",
	"autorag.read",
	"autorag.search.files",
	"autorag.datasources.list",
]);

const objectOutputSchema = { type: "object" };
const CODE_TOOL_TIMEOUT_MS = 60_000;
const CODE_TOOL_MAX_CALLS = 60;
const CODE_TOOL_MAX_OUTPUT_TOKENS = 10_000;
const CHARS_PER_TOKEN = 4;
const CODE_TOOL_MEMORY_LIMIT_BYTES = 256 * 1024 * 1024;
const CODE_TOOL_MAX_WORKERS = 2;

export const CODE_TOOL_EXAMPLES: readonly { readonly title: string; readonly code: string }[] = [
	{
		title: "File names: keep files from the results object, read each by its returned path",
		code: [
			"const found = await tools.autorag_search_files({ query: 'NAME' });",
			"if (!found.ok) return { unresolved: [{ step: 'search_files', errorCode: found.errorCode }] };",
			"const files = found.results.filter((m) => m.type === 'file').slice(0, 5);",
			"const out = [];",
			"for (const m of files) {",
			"  const d = await tools.autorag_read({ path: m.path, limit: 40 });",
			"  out.push(d.ok ? { source: d.source, lineStart: d.lineStart, lineEnd: d.lineEnd, head: d.content.split('\\n').slice(0, 3) } : { path: m.path, errorCode: d.errorCode });",
			"}",
			"return { files: out, matches: found.results.length, truncated: found.truncated };",
		].join("\n"),
	},
	{
		title: "Several searches, deduplicated sources, reads in small batches, evidence lines plus failures",
		code: [
			"const queries = ['PHRASE ONE', 'PHRASE TWO'];",
			"const re = /TERM/i;",
			"const unresolved = [];",
			"const sources = new Set();",
			"const searches = await Promise.allSettled(queries.map((query) => tools.autorag_search({ query, topK: 10 })));",
			"searches.forEach((s, i) => {",
			"  if (s.status === 'rejected') unresolved.push({ query: queries[i], error: String(s.reason) });",
			"  else if (!s.value.ok) unresolved.push({ query: queries[i], errorCode: s.value.errorCode });",
			"  else for (const c of s.value.candidateFiles) sources.add(c.source);",
			"});",
			"const list = [...sources].slice(0, 8);",
			"const evidence = [];",
			"for (let i = 0; i < list.length; i += 4) {",
			"  const batch = list.slice(i, i + 4);",
			"  const reads = await Promise.allSettled(batch.map((path) => tools.autorag_read({ path, limit: 200 })));",
			"  reads.forEach((r, j) => {",
			"    if (r.status === 'rejected') return unresolved.push({ source: batch[j], error: String(r.reason) });",
			"    if (!r.value.ok) return unresolved.push({ source: batch[j], errorCode: r.value.errorCode });",
			"    const lines = r.value.content.split('\\n').filter((l) => re.test(l));",
			"    if (lines.length) evidence.push({ source: r.value.source, lines: lines.slice(0, 5), hasMore: r.value.hasMore });",
			"  });",
			"}",
			"return { evidence, unresolved, sourcesFound: sources.size, sourcesRead: list.length };",
		].join("\n"),
	},
	{
		title: "Page through one file, retry once with a server-checked suggestedPath, keep line numbers",
		code: [
			"const requested = 'PATH';",
			"let page = await tools.autorag_read({ path: requested, limit: 100 });",
			"if (!page.ok && page.suggestedPath) page = await tools.autorag_read({ path: page.suggestedPath, limit: 100 });",
			"if (!page.ok) return { requested, unresolved: page.errorCode, hint: page.hint };",
			"const hits = [];",
			"for (let pages = 1; ; pages++) {",
			"  for (const line of page.content.split('\\n')) {",
			"    const m = /^L(\\d+)\\| (.*)$/.exec(line);",
			"    if (m && /TERM/i.test(m[2])) hits.push({ line: Number(m[1]), text: m[2] });",
			"  }",
			"  if (!page.hasMore || pages >= 5) break;",
			"  try {",
			"    const next = await tools.autorag_read({ path: page.source, offset: page.nextOffset, limit: 100 });",
			"    if (!next.ok) return { requested, source: page.source, hits, unresolved: next.errorCode };",
			"    page = next;",
			"  } catch (e) { return { requested, source: page.source, hits, unresolved: String(e) }; }",
			"}",
			"return { requested, source: page.source, hits, complete: !page.hasMore, readThrough: page.lineEnd };",
		].join("\n"),
	},
];

const CODE_TOOL_PROCEDURE = [
	"How to use it:",
	"- Use a script for several independent lookups or for merging and filtering results. A single lookup can use the direct tools when they are offered.",
	"- When a contract is unclear, check it with `await describeTool('autorag_read')` or one small call, then batch. Do not pre-check calls whose contract is already listed here.",
	"- `search.candidateFiles`, `search_files.results`, and `grep.matchedSources` are arrays inside result objects; `read.content` and `grep.output` are strings. Reuse returned `source`/`path` values; do not guess folder or field names.",
	"- Run independent calls in small batches with Promise.allSettled; run calls that need an earlier result after it. Record failures next to successes instead of dropping them.",
	"- `read.content` lines start `L<n>| `; `grep.output` match lines start `L<n>: ` and context lines `L<n>- `. Check `truncated`, `hasMore`/`nextOffset`, and empty results.",
	"- Return compact evidence: `source`, line numbers, the matching lines, and anything unresolved or truncated. Do not cut required evidence to a fixed length.",
	"- After an `ok: false`, change the cause once (for example use `suggestedPath`), then report it unresolved or use another returned path. Never repeat an identical failing call; never retry limit errors.",
	"- Answer when every item the question asks for has evidence. For lists, if results were capped or truncated, say what was checked instead of claiming the list is complete.",
];

export function buildCodeToolDescription(
	tools: readonly { readonly name: string; readonly parameters: unknown }[],
): string {
	const lines = [
		"Run one JavaScript retrieval script against the AutoRAG corpus and get back only what the script returns. Raw search/read output stays inside the sandbox.",
		"",
		"The code is an async function body (QuickJS sandbox: no Node, fs, network, or timers). Top-level await and return work. Return plain JSON-serializable values.",
		"",
		"These functions exist ONLY inside the script as tools.<name>; they are not separate tools. `await describeTool(name)` shows any of them in full.",
		...tools.map(
			(tool) =>
				`- tools.${tool.name.replace(/\./g, "_")}(${renderInputSchema(tool.parameters)})\n  ${describeContract(tool.name) ?? ""}`,
		),
		"",
		"Contract:",
		`- ${PATH_RULE}`,
		"- A tool-level failure (file not found, path out of scope, backend error) resolves to { ok: false, errorCode, message } instead of throwing, so check `r.ok` before reading other fields. `hint` and `suggestedPath` appear only when the server has a checked retry.",
		`- Invalid arguments, more than ${CODE_TOOL_MAX_CALLS} calls, and unexpected tool crashes reject the nested call; catch them with try/catch. The ${CODE_TOOL_TIMEOUT_MS / 1000} s limit stops the whole script.`,
		"",
		...CODE_TOOL_PROCEDURE,
	];
	const available = new Set(tools.map((tool) => tool.name.replace(/\./g, "_")));
	for (const example of CODE_TOOL_EXAMPLES) {
		const used = [...example.code.matchAll(/tools\.(\w+)\(/g)].map((match) => match[1]!);
		if (used.every((name) => available.has(name))) lines.push("", `Example: ${example.title}`, example.code);
	}
	return lines.join("\n");
}

function renderInputSchema(schema: unknown): string {
	const record = (schema ?? {}) as { properties?: Record<string, Record<string, unknown>>; required?: string[] };
	const required = new Set(record.required ?? []);
	const fields = Object.entries(record.properties ?? {}).map(([key, prop]) => {
		const type = Array.isArray(prop.enum)
			? prop.enum.map((value) => JSON.stringify(value)).join(" | ")
			: prop.type === "array"
				? `${(prop.items as { type?: string } | undefined)?.type ?? "unknown"}[]`
				: String(prop.type ?? "unknown");
		const max =
			typeof prop.maximum === "number" && prop.maximum < Number.MAX_SAFE_INTEGER ? ` (max ${prop.maximum})` : "";
		return `${key}${required.has(key) ? "" : "?"}: ${type}${max}`;
	});
	return fields.length === 0 ? "{}" : `{ ${fields.join(", ")} }`;
}

export const CODE_TOOL_INSTRUCTIONS =
	"Default mode: use `autorag.code` to run one sandboxed script that batches search, grep, read, and filename lookups and returns only filtered evidence; simple single lookups can also use the direct tools. The `tools.*` functions are available only inside `autorag.code` scripts.";

interface CapturedTool {
	readonly name: string;
	readonly description: string;
	readonly parameters: unknown;
	readonly validator: z.ZodType | undefined;
	readonly handler: (args: unknown, extra: unknown) => Promise<McpToolResult>;
}

interface McpToolResult {
	readonly content?: readonly { readonly type: string; readonly text?: string }[];
	readonly structuredContent?: unknown;
	readonly isError?: boolean;
}

export interface CodeToolRecorder {
	readonly captured: Map<string, CapturedTool>;
}

export function captureCallableTools(server: McpServer): CodeToolRecorder {
	const captured = new Map<string, CapturedTool>();
	const original = server.registerTool.bind(server) as (...args: unknown[]) => unknown;
	(server as unknown as { registerTool: (...args: unknown[]) => unknown }).registerTool = (...args: unknown[]) => {
		const [name, config, handler] = args as [
			string,
			{ description?: string; inputSchema?: unknown },
			CapturedTool["handler"],
		];
		if (CODE_CALLABLE_TOOLS.has(name)) {
			captured.set(name, {
				name,
				description: config.description ?? name,
				parameters: toJsonSchema(config.inputSchema),
				validator: toZod(config.inputSchema),
				handler,
			});
		}
		return original(...args);
	};
	return { captured };
}

function toZod(schema: unknown): z.ZodType | undefined {
	if (schema === undefined) return undefined;
	try {
		return schema instanceof z.ZodType ? schema : z.object(schema as z.ZodRawShape);
	} catch {
		return undefined;
	}
}

function toJsonSchema(schema: unknown): unknown {
	const zodSchema = toZod(schema);
	if (zodSchema === undefined) return { type: "object", properties: {} };
	try {
		return z.toJSONSchema(zodSchema, { unrepresentable: "any" });
	} catch {
		return { type: "object" };
	}
}

function requestSignal(extra: unknown): AbortSignal | undefined {
	const record = extra as { mcpReq?: { signal?: unknown }; signal?: unknown } | undefined;
	const signal = record?.mcpReq?.signal ?? record?.signal;
	return signal instanceof AbortSignal ? signal : undefined;
}

let activeWorkers = 0;
const workerWaiters: (() => void)[] = [];

function admitWorkers(): void {
	while (workerWaiters.length > 0 && activeWorkers < CODE_TOOL_MAX_WORKERS) {
		activeWorkers += 1;
		workerWaiters.shift()?.();
	}
}

function releaseWorker(): void {
	activeWorkers -= 1;
	admitWorkers();
}

function reserveWorker(signal: AbortSignal): Promise<boolean> {
	if (signal.aborted) return Promise.resolve(false);
	return new Promise((resolve) => {
		const grant = () => {
			signal.removeEventListener("abort", onAbort);
			resolve(true);
		};
		const onAbort = () => {
			const index = workerWaiters.indexOf(grant);
			if (index >= 0) workerWaiters.splice(index, 1);
			resolve(false);
		};
		workerWaiters.push(grant);
		signal.addEventListener("abort", onAbort, { once: true });
		admitWorkers();
	});
}

function textOf(result: McpToolResult): string {
	return (result.content ?? [])
		.filter((part) => part.type === "text")
		.map((part) => part.text ?? "")
		.join("\n");
}

async function runNestedTool(
	tool: CapturedTool,
	args: unknown,
	extra: unknown,
	signal: AbortSignal,
	countCall: () => number,
): Promise<unknown> {
	if (signal.aborted) throw new Error("Script stopped: time limit reached or request cancelled.");
	if (countCall() > CODE_TOOL_MAX_CALLS) {
		throw new Error(`Script exceeded ${CODE_TOOL_MAX_CALLS} tool calls; batch fewer lookups.`);
	}
	const parsed = tool.validator?.safeParse(args ?? {});
	if (parsed !== undefined && !parsed.success) {
		throw new Error(`Invalid arguments for ${tool.name}: ${z.prettifyError(parsed.error)}`);
	}
	const result = await tool.handler(parsed?.data ?? args ?? {}, extra);
	if (result.structuredContent !== undefined) return result.structuredContent;
	const text = textOf(result);
	if (result.isError === true) throw new Error(text || `Tool "${tool.name}" failed`);
	return text;
}

function valueText(value: unknown): string {
	return typeof value === "string" ? value : (JSON.stringify(value) ?? String(value));
}

function formatError(error: CodemodeError, calls: readonly CodemodeCall[]): string {
	const head =
		error.kind === "script"
			? (error.stack ?? `${error.name ?? "Error"}: ${error.message}`)
			: error.kind === "timeout"
				? `Script timed out: ${error.message}`
				: error.kind === "aborted"
					? `Script aborted: ${error.message}`
					: `Script sandbox failed: ${error.message}`;
	const summary =
		calls.length === 0
			? "No tool calls were made."
			: `Tool calls made before the failure: ${calls.map((call) => `${call.name} (${call.status})`).join(", ")}`;
	return `${head}\n\n${summary}`;
}

function capOutput(text: string, maxChars: number): string {
	if (text.length <= maxChars) return text;
	const headChars = Math.floor(maxChars / 2);
	const tailChars = maxChars - headChars;
	return [
		`Warning: output truncated to ${maxChars} of ${text.length} characters. Return less, or page with offset/limit.`,
		"",
		text.slice(0, headChars),
		`…${text.length - maxChars} characters truncated…`,
		text.slice(text.length - tailChars),
	].join("\n");
}

function renderOutput(result: CodemodeResult, maxChars: number): string {
	const output = [...result.output];
	if (result.ok && result.value !== undefined) output.push({ type: "text", text: valueText(result.value) });
	const texts = output.flatMap((item) => (item.type === "text" && item.console !== true ? [item.text] : []));
	const consoleLines = output.flatMap((item) => (item.type === "text" && item.console === true ? [item.text] : []));
	const images = output.filter((item) => item.type === "image").length;
	const parts = texts.map((text, index) =>
		texts.length > 1 ? `==> text ${index + 1}/${texts.length} <==\n${text}` : text,
	);
	if (consoleLines.length > 0) parts.push(`<console_output>\n${consoleLines.join("\n")}\n</console_output>`);
	if (images > 0) parts.push(`Note: ${CODE_TOOL_NAME} returns text only; ${images} image() item(s) were dropped.`);
	if (!result.ok) parts.push(`Script error:\n${formatError(result.error, result.calls)}`);
	return capOutput(parts.join("\n"), maxChars);
}

function scriptResult(ok: boolean, startedAt: number, body: string) {
	const wallTime = ((performance.now() - startedAt) / 1000).toFixed(1);
	return {
		content: [
			{
				type: "text" as const,
				text: `${ok ? "Script completed" : "Script failed"}\nWall time ${wallTime} seconds\nOutput:\n${body}`,
			},
		],
		...(ok ? {} : { isError: true }),
	};
}

function describeToolGlobal(samples: ReadonlyMap<string, string>): CodemodeTool {
	return {
		name: "describeTool",
		spread: true,
		execute: (args) => {
			const [name] = args as unknown[];
			if (typeof name !== "string") throw new Error("describeTool() expects a tool name");
			for (const [toolName, sample] of samples) {
				if (toolName === name || toCodemodeIdentifier(toolName) === name) return sample;
			}
			return undefined;
		},
	};
}

export function registerCodeTool(server: McpServer, recorder: CodeToolRecorder): void {
	const tools = [...recorder.captured.values()];
	const declarations = tools.map((tool) => ({
		tool,
		inputSchema: tool.parameters as Record<string, unknown>,
		outputSchema: (contractOutputSchema(tool.name) ?? objectOutputSchema) as Record<string, unknown>,
	}));
	const samples = new Map(
		declarations.map(({ tool, inputSchema, outputSchema }) => [
			tool.name,
			renderToolSample({ name: tool.name, description: tool.description, inputSchema, outputSchema }),
		]),
	);
	server.registerTool(
		CODE_TOOL_NAME,
		{
			title: "Run a retrieval script",
			description: buildCodeToolDescription(tools),
			inputSchema: z.object({ code: z.string().describe("Raw JavaScript source of the script body.") }),
			annotations: { readOnlyHint: true, destructiveHint: false, openWorldHint: false },
		},
		async ({ code }: { code: string }, extra: unknown) => {
			const startedAt = performance.now();
			let source: ParsedCodemodeSource;
			try {
				source = parseCodemodeSource(code);
			} catch (error) {
				if (!(error instanceof CodemodeSourceError)) throw error;
				return scriptResult(false, startedAt, `Script error:\n${error.message}\n\nThe script did not start.`);
			}
			const timeoutMs = Math.min(source.options.timeoutMs ?? CODE_TOOL_TIMEOUT_MS, CODE_TOOL_TIMEOUT_MS);
			const maxOutputChars =
				Math.min(source.options.maxOutputTokens ?? CODE_TOOL_MAX_OUTPUT_TOKENS, CODE_TOOL_MAX_OUTPUT_TOKENS) *
				CHARS_PER_TOKEN;
			const parent = requestSignal(extra);
			const deadline = AbortSignal.timeout(timeoutMs);
			if (!(await reserveWorker(parent === undefined ? deadline : AbortSignal.any([parent, deadline])))) {
				const reason =
					parent?.aborted === true ? "Request cancelled" : `No sandbox worker became free within ${timeoutMs} ms`;
				return scriptResult(false, startedAt, `Script error:\n${reason}\n\nThe script did not start.`);
			}
			let calls = 0;
			let reserved = true;
			let sandbox: CodemodeSandbox | undefined;
			let result: CodemodeResult;
			try {
				sandbox = new CodemodeSandbox({
					tools: declarations.map(({ tool, inputSchema, outputSchema }) => ({
						name: tool.name,
						description: samples.get(tool.name),
						inputSchema,
						outputSchema,
						execute: (args, context) => runNestedTool(tool, args, extra, context.signal, () => ++calls),
					})),
					globals: [describeToolGlobal(samples)],
					timeoutMs: Math.max(1, Math.round(timeoutMs - (performance.now() - startedAt))),
					memoryLimitBytes: CODE_TOOL_MEMORY_LIMIT_BYTES,
					acquireWorker: () => {
						if (!reserved) throw new Error("The script already settled");
						reserved = false;
						return releaseWorker;
					},
				});
				result = await sandbox.execute(source.code, parent === undefined ? {} : { signal: parent });
			} finally {
				await sandbox?.close();
				if (reserved) {
					reserved = false;
					releaseWorker();
				}
			}
			return scriptResult(result.ok, startedAt, renderOutput(result, maxOutputChars));
		},
	);
}
