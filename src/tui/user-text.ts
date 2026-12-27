import { type ExtensionAPI, type ExtensionUIContext, UserMessageComponent } from "@earendil-works/pi-coding-agent";
import { stripTerminalSequences } from "@earendil-works/pi-tui";
import { GLYPH, neutralise, type Paint } from "./style.ts";

const QUESTION_PROMPTS: readonly RegExp[] = [
	/^Query: ([\s\S]*?)(?: Cite at most \d+ sources\.)?(?: Restrict scope to [^\n]*\.)?\n\n(?=While the search ran, the user corrected it:\n|Initial retrieval evidence \(cite with the printed )/u,
	/^Goal: handle this request completely in this single turn \([^)\n]*\): ([\s\S]*?)\n\n- Answer directly from stable general knowledge/u,
	/^Goal: carry out the user's file\/folder organization request on disk: ([\s\S]*?)\n\nScope: this is a local file-action task/u,
];

const CONTINUATIONS: readonly RegExp[] = [
	/^(?:While the search ran, the user corrected it:\n[\s\S]*?\n\n)?Apply the latest correction: search or verify further/u,
	/^\s*---\n\[Additional retrieval evidence arrived from /u,
	/^Your previous turn hit the output token limit before finishing\./u,
];

const CONFIG_PROMPT =
	/^Goal: (?:inspect or update AutoRAG's own configuration|fulfill the user's configuration, connection,)/u;
const CONFIG_REQUEST_START = "## User request\n\n";
const CONFIG_REQUEST_END = "\n\nEnd with a concise report";

const BLOCK_START = /^\s*(?:`{3}|~{3}|\|)/u;

const ZONE_MARK = "\x1b]133;";
const ZONE_END = "\x07";

const compactRows = new WeakMap<readonly string[], readonly string[]>();
let questionsCompact = false;

function configRequest(text: string): string | undefined {
	if (!CONFIG_PROMPT.test(text)) return undefined;
	const start = text.lastIndexOf(CONFIG_REQUEST_START);
	const end = text.lastIndexOf(CONFIG_REQUEST_END);
	const from = start + CONFIG_REQUEST_START.length;
	return start < 0 || end < from ? undefined : text.slice(from, end);
}

export function originalUserText(text: string): string | undefined {
	for (const pattern of QUESTION_PROMPTS) {
		const question = pattern.exec(text)?.[1];
		if (question !== undefined) return question;
	}
	if (CONTINUATIONS.some((pattern) => pattern.test(text))) return "";
	return configRequest(text);
}

function markQuestion(markdown: string, paint: Paint | undefined): string {
	const text = neutralise(originalUserText(markdown) ?? markdown);
	if (text.trim() === "") return "";
	const glyph = paint === undefined ? GLYPH.prompt : `**${paint.fg("accent", GLYPH.prompt)}**`;
	return `${glyph}${BLOCK_START.test(text) ? "\n\n" : " "}${text}`;
}

function zoneMarks(row: string): string {
	return row.startsWith(ZONE_MARK) ? row.slice(0, row.lastIndexOf(ZONE_END) + 1) : "";
}

function isBlank(row: string): boolean {
	return stripTerminalSequences(row).trim() === "";
}

function withoutPadding(rows: readonly string[]): readonly string[] {
	const [first = ""] = rows;
	const last = rows.at(-1) ?? "";
	if (rows.length < 3 || !isBlank(first) || !isBlank(last)) return rows;
	const known = compactRows.get(rows);
	if (known !== undefined) return known;
	const inner = rows.slice(1, -1);
	inner.push(zoneMarks(last) + (inner.pop() ?? ""));
	const compact = [zoneMarks(first) + (inner[0] ?? ""), ...inner.slice(1)];
	compactRows.set(rows, compact);
	return compact;
}

function compactQuestions(): void {
	if (questionsCompact) return;
	questionsCompact = true;
	const { render } = UserMessageComponent.prototype;
	UserMessageComponent.prototype.render = function (width) {
		return withoutPadding(render.call(this, width));
	};
}

export function registerUserText(pi: ExtensionAPI): void {
	let ui: ExtensionUIContext | undefined;
	pi.on("session_start", (_event, ctx) => {
		ui = ctx.hasUI ? ctx.ui : undefined;
		if (ctx.mode === "tui") compactQuestions();
	});
	pi.registerMarkdownTransformer((markdown) => markQuestion(markdown, ui?.theme), { messageTypes: ["user"] });
}

export function renderQuestion(question: string, width: number, paint: Paint): string[] {
	const message = new UserMessageComponent(question, undefined, 1, [(markdown) => markQuestion(markdown, paint)]);
	return withoutPadding(message.render(width)).map((row) =>
		row
			.split(ZONE_MARK)
			.map((part, index) => (index === 0 ? part : part.slice(part.indexOf(ZONE_END) + 1)))
			.join(""),
	);
}
