import { basename, isAbsolute, relative, resolve, sep } from "node:path";
import { type ExtensionAPI, renderDiff, type Theme, type ToolRenderers } from "@earendil-works/pi-coding-agent";
import { type Component, stripTerminalSequences, visibleWidth } from "@earendil-works/pi-tui";
import { INTENT_FIELD, normalizeIntent } from "../agent/intent-tracing.ts";
import type { FolderState } from "./contract.ts";
import { clip, formatDuration, GLYPH, oneLine, type Paint, plainLines, wrap } from "./style.ts";

export interface ToolRowDeps {
	readonly cwd: string;
	readonly folders: () => readonly FolderState[];
	readonly sourceTitle: (source: string) => string;
}

export interface ToolRow {
	readonly verb: string;
	readonly target?: string;
	readonly intent?: string;
	readonly summary?: string;
	readonly failed: boolean;
}

type Args = Readonly<Record<string, unknown>>;

interface Outcome {
	readonly args: Args;
	readonly details: Args;
	readonly text: string;
	readonly images: number;
}

interface ToolView {
	readonly verb: string;
	readonly target?: (args: Args, deps: ToolRowDeps) => string | undefined;
	readonly summary: (outcome: Outcome, deps: ToolRowDeps) => string;
}

const DATASOURCE_TOOL = "search_datasource_";
const SHOWN_SOURCES = 3;
const INTENT_MIN_WIDTH = 20;
const BRACKET_HEADER = /^\[[^\n]*\]\n/u;
const BRACKET_FOOTER = /\n\n\[(?:Showing lines|\d+ more lines)[^\n]*\]\s*$/u;

function record(value: unknown): Args | undefined {
	return value !== null && typeof value === "object" && !Array.isArray(value) ? (value as Args) : undefined;
}

function str(value: unknown): string | undefined {
	return typeof value === "string" && value.trim() !== "" ? value : undefined;
}

function strings(value: unknown): string[] {
	return Array.isArray(value) ? value.filter((entry): entry is string => typeof entry === "string") : [];
}

const STOPPED = /(?:^|\n)(?:Operation|Command) aborted\s*$/u;

function plural(count: number, one: string): string {
	return `${count} ${count === 1 ? one : `${one}s`}`;
}

function lineCount(text: string): number {
	const trimmed = text.replace(/\n+$/u, "");
	return trimmed === "" ? 0 : trimmed.split("\n").length;
}

function inside(path: string, folder: string): string | undefined {
	const rest = relative(folder.normalize("NFC"), path.normalize("NFC"));
	return rest === ".." || rest.startsWith(`..${sep}`) || isAbsolute(rest) ? undefined : rest.replaceAll(sep, "/");
}

function folderPaths(deps: ToolRowDeps): string[] {
	return deps
		.folders()
		.map((folder) => folder.path)
		.sort((left, right) => right.length - left.length);
}

function displayPath(path: string, deps: ToolRowDeps): string {
	if (/^[a-z][a-z\d+.-]*:\/\//iu.test(path)) return oneLine(path);
	const absolute = resolve(deps.cwd, path);
	for (const folder of folderPaths(deps)) {
		const rest = inside(absolute, folder);
		if (rest !== undefined) return oneLine(rest === "" ? basename(folder) : rest);
	}
	const local = inside(absolute, deps.cwd);
	return oneLine(local === undefined ? path : local === "" ? "." : local);
}

function escapeRegExp(text: string): string {
	return text.replace(/[.*+?^${}()|[\]\\]/gu, "\\$&");
}

function shortenPaths(text: string, deps: ToolRowDeps): string {
	const shorten = (current: string, folder: string, name: string): string => {
		if (folder === sep || folder === "") return current;
		const spellings = new Set(
			[folder, folder.replaceAll(" ", "\\ ")].flatMap((path) => [path.normalize("NFC"), path.normalize("NFD")]),
		);
		const pattern = [...spellings].map(escapeRegExp).join("|");
		return current.replace(
			new RegExp(`(?<![^\\s"'\`(=:,])(?:${pattern})(/|(?![^\\s"'\`);:,|&<>]))`, "gu"),
			(_match, slash: string) => (slash === "" ? name || "." : name === "" ? "" : `${name}/`),
		);
	};
	const withFolders = folderPaths(deps).reduce((current, path) => shorten(current, path, basename(path)), text);
	return shorten(withFolders, deps.cwd, "");
}

function quoted(...keys: readonly string[]): NonNullable<ToolView["target"]> {
	return (args) => {
		const query = keys.map((key) => str(args[key])).find((value) => value !== undefined);
		return query === undefined ? undefined : `“${oneLine(query)}”`;
	};
}

function pathTarget(args: Args, deps: ToolRowDeps): string | undefined {
	const path = str(args.path) ?? str(args.file_path);
	return path === undefined ? undefined : displayPath(path, deps);
}

function readTarget(args: Args, deps: ToolRowDeps): string | undefined {
	const path = pathTarget(args, deps);
	const offset = typeof args.offset === "number" ? args.offset : undefined;
	const limit = typeof args.limit === "number" ? args.limit : undefined;
	if (path === undefined || (offset === undefined && limit === undefined)) return path;
	const start = offset ?? 1;
	return `${path}:${start}${limit === undefined ? "" : `-${start + limit - 1}`}`;
}

function commandTarget(args: Args, deps: ToolRowDeps): string | undefined {
	const command = str(args.command);
	return command === undefined ? undefined : oneLine(shortenPaths(command, deps));
}

function resultSummary({ details, text }: Outcome, deps: ToolRowDeps): string {
	const count = typeof details.resultCount === "number" ? details.resultCount : undefined;
	if (count === undefined && !/^No (?:matches|results|files)\b/u.test(text)) return linesSummary(text);
	if (count === undefined || count === 0) return "No results";
	const titles = [...new Set(strings(details.sources).map((source) => oneLine(deps.sourceTitle(source))))];
	const shown = shortenPaths(titles.slice(0, SHOWN_SOURCES).join(", "), deps);
	const rest = titles.length > SHOWN_SOURCES ? ` +${titles.length - SHOWN_SOURCES}` : "";
	return `${plural(count, "result")}${shown === "" ? "" : ` ${GLYPH.separator} ${shown}${rest}`}`;
}

function linesSummary(text: string, unit = "line"): string {
	const count = lineCount(text);
	return count === 0 || text.trim() === "(no output)" ? "No output" : plural(count, unit);
}

function readSummary({ text, images }: Outcome): string {
	if (images > 0) return plural(images, "image");
	return linesSummary(text.replace(BRACKET_HEADER, "").replace(BRACKET_FOOTER, ""));
}

function editSummary({ details }: Outcome): string {
	const diff = str(details.diff);
	if (diff === undefined) return "Done";
	const rows = diff.split("\n");
	const count = (sign: string): number => rows.filter((row) => row.startsWith(sign)).length;
	return `+${count("+")} -${count("-")}`;
}

function indexingSummary({ details }: Outcome): string {
	if (details.action === "update") return details.changed === true ? "Updated" : "No change";
	const folders = record(details.scope)?.searchPaths;
	return Array.isArray(folders) ? plural(folders.length, "folder") : "Done";
}

const SEARCH = (verb: string, ...keys: readonly string[]): ToolView => ({
	verb,
	target: quoted(...keys),
	summary: resultSummary,
});

const TASK = (verb: string, target?: ToolView["target"]): ToolView => ({
	verb,
	...(target === undefined ? {} : { target }),
	summary: ({ text }) => linesSummary(text),
});

function filesTarget(paths: unknown, deps: ToolRowDeps): string | undefined {
	const [first, ...rest] = strings(paths);
	if (first === undefined) return undefined;
	return displayPath(first, deps) + (rest.length === 0 ? "" : ` +${rest.length}`);
}

function conversionTarget(args: Args, deps: ToolRowDeps): string | undefined {
	const files = filesTarget(args.inputs, deps);
	const to = str(args.to);
	return files === undefined || to === undefined ? files : `${files} → ${oneLine(to)}`;
}

const VIEWS: ReadonlyMap<string, ToolView> = new Map([
	["search_all_documents", SEARCH("Search all documents", "query")],
	["semantic_search_local_docs", SEARCH("Search documents", "query")],
	["filename_search", SEARCH("Search file names", "query")],
	["grep", SEARCH("Find text", "pattern")],
	[
		"find",
		{
			verb: "Find files",
			target: quoted("pattern"),
			summary: ({ text }) => (text.startsWith("No files") ? "No results" : linesSummary(text, "file")),
		},
	],
	["ls", { verb: "List", target: pathTarget, summary: ({ text }) => linesSummary(text, "item") }],
	["search_past_chats", SEARCH("Search past chats", "query")],
	["web_search", SEARCH("Search the web", "query")],
	[
		"web_fetch",
		{
			verb: "Open",
			target: (args) => (str(args.url) === undefined ? undefined : oneLine(str(args.url) ?? "")),
			summary: ({ text }) => linesSummary(text),
		},
	],
	["read", { verb: "Read", target: readTarget, summary: readSummary }],
	["bash", { verb: "Run", target: commandTarget, summary: ({ text }) => linesSummary(text) }],
	["powershell", { verb: "Run", target: commandTarget, summary: ({ text }) => linesSummary(text) }],
	["edit", { verb: "Edit", target: pathTarget, summary: editSummary }],
	["write", { verb: "Write", target: pathTarget, summary: ({ args }) => linesSummary(str(args.content) ?? "") }],
	["inspect_runtime_state", { verb: "Check AutoRAG", summary: () => "Done" }],
	["inspect_document_versions", TASK("Compare versions", pathTarget)],
	["scan_duplicate_documents", TASK("Find duplicates", pathTarget)],
	["workspace_tree", TASK("List folders", pathTarget)],
	["convert_files", TASK("Convert", conversionTarget)],
	["list_file_conversions", TASK("List file conversions")],
	["generate_image", TASK("Draw", quoted("prompt"))],
	["read_past_chat", TASK("Read past chat")],
	["finder_tags_list", TASK("List tags")],
	["finder_tags_search", TASK("Search tags")],
	["finder_tags_assign", TASK("Tag", (args, deps) => filesTarget(args.paths, deps))],
	["subagent", TASK("Ask a helper", quoted("task"))],
	["manage_automations", TASK("Manage automations")],
	["manage_ltr", TASK("Manage ranking")],
	["manage_wombat", TASK("Manage coding sessions")],
	["load_datasource_skill", TASK("Read instructions", quoted("name"))],
	["manage_indexing", { verb: "Manage indexed folders", summary: indexingSummary }],
]);

function viewOf(name: string, deps: ToolRowDeps): ToolView | undefined {
	const view = VIEWS.get(name);
	if (view !== undefined || !name.startsWith(DATASOURCE_TOOL)) return view;
	return SEARCH(`Search ${oneLine(deps.sourceTitle(`/${name.slice(DATASOURCE_TOOL.length)}`))}`, "query");
}

export function describeCall(name: string, args: unknown, deps: ToolRowDeps): ToolRow | undefined {
	const input = record(args);
	const view = viewOf(name, deps);
	if (input === undefined || view === undefined) return undefined;
	const target = view.target?.(input, deps);
	const intent = normalizeIntent(input[INTENT_FIELD]);
	return {
		verb: view.verb,
		...(target === undefined ? {} : { target }),
		...(intent === undefined ? {} : { intent: oneLine(intent) }),
		failed: false,
	};
}

function outcomeOf(args: Args, result: unknown): Outcome | undefined {
	const content = record(result)?.content;
	if (!Array.isArray(content)) return undefined;
	const blocks = content.flatMap((block: unknown): Args[] => {
		const entry = record(block);
		return entry === undefined ? [] : [entry];
	});
	return {
		args,
		details: record(record(result)?.details) ?? {},
		text: blocks.flatMap((block) => (typeof block.text === "string" ? [block.text] : [])).join("\n"),
		images: blocks.filter((block) => block.type === "image").length,
	};
}

function failureSummary({ text, details }: Outcome, deps: ToolRowDeps): string {
	const exit = /exited with code (\d+)\s*$/u.exec(text)?.[1];
	if (exit !== undefined) return `Exit code ${exit}`;
	if (/\bENOENT\b|no such file or directory/iu.test(text)) return "File not found";
	const message = str(details.error) ?? text;
	const first = message.split("\n").find((line) => line.trim() !== "") ?? "Failed";
	return oneLine(shortenPaths(stripTerminalSequences(first), deps));
}

export function describeResult(
	name: string,
	args: unknown,
	result: unknown,
	failed: boolean,
	deps: ToolRowDeps,
): ToolRow | undefined {
	const call = describeCall(name, args, deps);
	const view = viewOf(name, deps);
	const outcome = outcomeOf(record(args) ?? {}, result);
	if (call === undefined || view === undefined || outcome === undefined) return undefined;
	if (failed && STOPPED.test(outcome.text)) return { ...call, summary: "Stopped" };
	if (outcome.details.skipped === "steer") return { ...call, summary: "Skipped, you changed the request" };
	if (failed || outcome.details.available === false)
		return { ...call, summary: failureSummary(outcome, deps), failed: true };
	return { ...call, summary: view.summary(outcome, deps) };
}

interface RowState {
	failed?: boolean;
}

interface RowContext {
	readonly args: unknown;
	readonly state: RowState;
	readonly isError: boolean;
	readonly isPartial: boolean;
	readonly expanded: boolean;
	readonly durationMs?: number;
}

function memoized(render: (width: number) => string[]): Component {
	let drawn: { readonly width: number; readonly rows: string[] } | undefined;
	return {
		render: (width) => {
			if (drawn?.width !== width) drawn = { width, rows: render(width) };
			return drawn.rows;
		},
		invalidate: () => {
			drawn = undefined;
		},
	};
}

function hanging(lead: string, text: string, width: number): string[] {
	const column = visibleWidth(lead);
	return wrap(text, width - column).map((row, index) => clip((index === 0 ? lead : " ".repeat(column)) + row, width));
}

function toolDuration(ms: number): string {
	return ms < 10_000 ? `${(ms / 1000).toFixed(1)}s` : formatDuration(ms);
}

function drawCall(row: ToolRow, context: RowContext, width: number, paint: Paint): string[] {
	const failed = context.state.failed ?? context.isError;
	const tone = context.isPartial ? "muted" : failed ? "error" : "success";
	const lead = ` ${paint.fg(tone, GLYPH.call)} `;
	const name = paint.fg("text", paint.bold(row.verb) + (row.target === undefined ? "" : ` ${row.target}`));
	if (context.expanded) {
		const time = context.durationMs === undefined ? "" : paint.fg("dim", `  ${toolDuration(context.durationMs)}`);
		return [
			...hanging(lead, name + time, width),
			...(row.intent === undefined ? [] : hanging("   ", paint.fg("muted", row.intent), width)),
		];
	}
	const left = width - visibleWidth(lead + name) - 2;
	const intent = row.intent === undefined || left < INTENT_MIN_WIDTH ? "" : `  ${paint.fg("dim", row.intent)}`;
	return [clip(lead + name + intent, width)];
}

function drawOutput(name: string, outcome: Outcome, width: number, paint: Paint): string[] {
	const diff = name === "edit" ? str(outcome.details.diff) : undefined;
	const text = diff === undefined ? plainLines(outcome.text) : renderDiff(plainLines(diff));
	if (text === "") return [];
	return text
		.split("\n")
		.flatMap((line) => hanging("     ", diff === undefined ? paint.fg("muted", line) : line, width));
}

function drawResult(row: ToolRow, expanded: boolean, width: number, paint: Paint): string[] {
	const mark = row.failed ? `${paint.fg("error", GLYPH.failed)} ` : "";
	const summary = paint.fg(row.failed ? "text" : "muted", row.summary ?? "");
	const lead = `   ${paint.fg("dim", GLYPH.branch)} `;
	return expanded ? hanging(lead, mark + summary, width) : [clip(lead + mark + summary, width)];
}

function unexpectedShape(name: string): Error {
	return new Error(`Unexpected ${name} shape`);
}

export function registerToolRows(pi: ExtensionAPI, deps: ToolRowDeps): void {
	pi.registerToolRenderer((name, next) => {
		if (viewOf(name, deps) === undefined) return next();
		const renderers: ToolRenderers = {
			renderShell: "self",
			renderCall: (args: unknown, theme: Theme, context) => {
				const row = describeCall(name, args, deps);
				if (row !== undefined) return memoized((width) => drawCall(row, context, width, theme));
				const fallback = next()?.renderCall?.(args, theme, context);
				if (fallback === undefined) throw unexpectedShape("arguments");
				return fallback;
			},
			renderResult: (result, options, theme: Theme, context) => {
				const outcome = outcomeOf(record(context.args) ?? {}, result);
				const row = describeResult(name, context.args, result, context.isError, deps);
				if (row === undefined || outcome === undefined) {
					const fallback = next()?.renderResult?.(result, options, theme, context);
					if (fallback === undefined) throw unexpectedShape("result");
					return fallback;
				}
				(context.state as RowState).failed = row.failed;
				return memoized((width) => [
					...(options.isPartial ? [] : drawResult(row, options.expanded, width, theme)),
					...(options.expanded ? drawOutput(name, outcome, width, theme) : []),
				]);
			},
		};
		return renderers;
	});
}
