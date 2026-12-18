// Vendored from oh-my-pi (MIT). See ./index.ts for provenance.

import { parseHtmlFragment, serializeNode } from "./html.ts";
import type {
	ResolvedTurndownOptions,
	RuleFilter,
	TurndownNode,
	TurndownOptions,
	TurndownPlugin,
	TurndownRule,
} from "./types.ts";

const BLOCK_ELEMENTS: Readonly<Record<string, true>> = {
	ADDRESS: true,
	ARTICLE: true,
	ASIDE: true,
	BLOCKQUOTE: true,
	BODY: true,
	CANVAS: true,
	CENTER: true,
	DD: true,
	DETAILS: true,
	DIR: true,
	DIV: true,
	DL: true,
	DT: true,
	FIELDSET: true,
	FIGCAPTION: true,
	FIGURE: true,
	FOOTER: true,
	FORM: true,
	FRAMESET: true,
	H1: true,
	H2: true,
	H3: true,
	H4: true,
	H5: true,
	H6: true,
	HEADER: true,
	HGROUP: true,
	HR: true,
	HTML: true,
	ISINDEX: true,
	LI: true,
	MAIN: true,
	MENU: true,
	NAV: true,
	NOFRAMES: true,
	NOSCRIPT: true,
	OL: true,
	OUTPUT: true,
	P: true,
	PRE: true,
	SECTION: true,
	SUMMARY: true,
	TABLE: true,
	TBODY: true,
	TD: true,
	TFOOT: true,
	TH: true,
	THEAD: true,
	TR: true,
	UL: true,
};
const NONBLANK_EMPTY_ELEMENTS: Readonly<Record<string, true>> = {
	A: true,
	AUDIO: true,
	BR: true,
	HR: true,
	IFRAME: true,
	IMG: true,
	INPUT: true,
	SCRIPT: true,
	SOURCE: true,
	TD: true,
	TH: true,
	VIDEO: true,
};

type RuleEntry = { key: string; rule: TurndownRule };
type Reference = { destination: string };

const TABLE_PARTS: Readonly<Record<string, true>> = { CAPTION: true, TD: true, TH: true };

const DEFAULT_OPTIONS: ResolvedTurndownOptions = {
	headingStyle: "setext",
	hr: "* * *",
	bulletListMarker: "*",
	codeBlockStyle: "indented",
	fence: "```",
	emDelimiter: "_",
	strongDelimiter: "**",
	linkStyle: "inlined",
	linkReferenceStyle: "full",
	preformattedCode: false,
};

function matchesFilter(filter: RuleFilter, node: TurndownNode, options: ResolvedTurndownOptions): boolean {
	if (typeof filter === "function") return filter(node, options);
	const name = node.nodeName.toLowerCase();
	if (typeof filter === "string") return name === filter.toLowerCase();
	return filter.some((tag) => name === tag.toLowerCase());
}

function trailingRunLength(text: string, matches: (character: string) => boolean): number {
	let start = text.length;
	while (start > 0 && matches(text.charAt(start - 1))) start--;
	return text.length - start;
}

const isWhitespace = (character: string): boolean => /\s/.test(character);
const isNewline = (character: string): boolean => character === "\n";
const isTrailingBlank = (character: string): boolean =>
	character === "\t" || character === "\r" || character === "\n" || character === " ";

function trimEndRun(text: string, matches: (character: string) => boolean): string {
	return text.slice(0, text.length - trailingRunLength(text, matches));
}

function contentWithFlankingWhitespace(content: string, delimiter: string): string {
	const leading = content.match(/^\s+/)?.[0] ?? "";
	const bodyEnd = content.length - trailingRunLength(content, isWhitespace);
	const body = content.slice(leading.length, bodyEnd);
	return body ? `${leading}${delimiter}${body}${delimiter}${content.slice(bodyEnd)}` : "";
}

function languageFromCode(node: TurndownNode): string {
	const code = Array.from(node.children).find((child) => child.nodeName === "CODE");
	const className = code?.getAttribute("class") ?? "";
	return /(?:^|\s)language-([^\s]+)/.exec(className)?.[1] ?? "";
}

type ListPositions = Map<TurndownNode, Map<TurndownNode, number>>;

function listPosition(listPositions: ListPositions, parent: TurndownNode, node: TurndownNode): number {
	let positions = listPositions.get(parent);
	if (!positions) {
		positions = new Map(Array.from(parent.children, (child, index) => [child, index]));
		listPositions.set(parent, positions);
	}
	return positions.get(node) ?? -1;
}

function listItemPrefix(node: TurndownNode, options: ResolvedTurndownOptions, listPositions: ListPositions): string {
	const parent = node.parentNode;
	if (parent?.nodeName !== "OL") return `${options.bulletListMarker}   `;
	const start = Number(parent.getAttribute("start") ?? "1");
	return `${(Number.isFinite(start) ? start : 1) + listPosition(listPositions, parent, node)}.  `;
}
function isBlank(node: TurndownNode, blank: Set<TurndownNode>): boolean {
	if (blank.has(node)) return true;
	if (NONBLANK_EMPTY_ELEMENTS[node.nodeName]) return false;
	const children = node.childNodes;
	for (let index = 0; index < children.length; index++) {
		const child = children[index] as TurndownNode;
		if (child.nodeType === 3 ? /\S/.test(child.textContent ?? "") : !isBlank(child, blank)) return false;
	}
	blank.add(node);
	return true;
}

export default class TurndownService {
	readonly options: ResolvedTurndownOptions;
	readonly #rules: RuleEntry[] = [];
	readonly #keepFilters: RuleFilter[] = [];
	readonly #removeFilters: RuleFilter[] = [];
	#references: Reference[] = [];
	#previousSourceWhitespace = false;
	#blankNodes = new Set<TurndownNode>();
	#listPositions: ListPositions = new Map();
	#conversionDepth = 0;
	readonly #openTables: Map<TurndownNode, string>[] = [];
	#tableParts: Map<TurndownNode, string> | undefined;

	constructor(options: TurndownOptions = {}) {
		this.options = { ...DEFAULT_OPTIONS, ...options };
	}

	addRule(key: string, rule: TurndownRule): this {
		const previous = this.#rules.findIndex((entry) => entry.key === key);
		if (previous >= 0) this.#rules.splice(previous, 1);
		this.#rules.unshift({ key, rule });
		return this;
	}

	keep(filter: RuleFilter): this {
		this.#keepFilters.unshift(filter);
		return this;
	}

	remove(filter: RuleFilter): this {
		this.#removeFilters.unshift(filter);
		return this;
	}

	use(plugin: TurndownPlugin | readonly TurndownPlugin[]): this {
		if (typeof plugin === "function") {
			plugin(this);
		} else {
			for (const install of plugin) install(this);
		}
		return this;
	}

	escape(text: string): string {
		return text
			.replace(/\\/g, "\\\\")
			.replace(/([*_[\]])/g, "\\$1")
			.replace(/^([^\S\n\r\u2028\u2029]*)(#{1,6}|[+>])(?=\s)/gm, "$1\\$2")
			.replace(/^([^\S\n\r\u2028\u2029]*)-(?=\s)/gm, "$1\\-")
			.replace(/^([^\S\n\r\u2028\u2029]*\d+)\.(?=\s)/gm, "$1\\.");
	}

	turndown(input: string | TurndownNode): string {
		const root = typeof input === "string" ? parseHtmlFragment(input) : input;
		this.#references = [];
		this.#previousSourceWhitespace = false;
		this.#blankNodes = new Set();
		this.#openTables.length = 0;
		this.#tableParts = undefined;
		let markdown = this.#withListPositions(() =>
			root.nodeType === 9 || root.nodeType === 11 ? this.#convertChildren(root) : this.#convertNode(root),
		);
		markdown = trimEndRun(markdown.replace(/^[\t\r\n]+/, ""), isTrailingBlank).replace(/\n{3,}/g, "\n\n");
		if (this.#references.length > 0) {
			markdown += `\n\n${this.#references.map((reference) => reference.destination).join("\n")}`;
		}
		return markdown;
	}

	convertChildren(node: TurndownNode): string {
		return this.#tableParts?.get(node) ?? this.#withListPositions(() => this.#convertChildren(node));
	}

	#withListPositions(convert: () => string): string {
		if (this.#conversionDepth === 0) this.#listPositions = new Map();
		this.#conversionDepth++;
		try {
			return convert();
		} finally {
			this.#conversionDepth--;
			if (this.#conversionDepth === 0) this.#listPositions = new Map();
		}
	}

	#convertChildren(node: TurndownNode): string {
		let content = "";
		for (const child of Array.from(node.childNodes)) content += this.#convertNode(child);
		return content;
	}

	#convertNode(node: TurndownNode): string {
		if (node.nodeType === 3) {
			const text = node.textContent ?? "";
			if (node.parentNode?.nodeName === "PRE") return text;
			let collapsed = text.replace(/[\t\r\n\f ]+/g, " ");
			if (this.#previousSourceWhitespace && collapsed.startsWith(" ")) collapsed = collapsed.slice(1);
			this.#previousSourceWhitespace = collapsed.endsWith(" ");
			return node.parentNode?.nodeName === "CODE" ? collapsed : this.escape(collapsed);
		}
		if (node.nodeType !== 1) return this.#convertChildren(node);
		if (isBlank(node, this.#blankNodes)) {
			return (
				this.options.blankReplacement?.("", node, this.options) ?? (BLOCK_ELEMENTS[node.nodeName] ? "\n\n" : "")
			);
		}

		const block = Boolean(BLOCK_ELEMENTS[node.nodeName]);
		if (block) this.#previousSourceWhitespace = false;
		if (node.nodeName === "TABLE") this.#openTables.push(new Map());
		const content = this.#convertChildren(node);
		const parts = node.nodeName === "TABLE" ? this.#openTables.pop() : undefined;
		if (TABLE_PARTS[node.nodeName]) this.#openTables.at(-1)?.set(node, content);
		if (block) this.#previousSourceWhitespace = false;
		if (node.nodeName === "CODE") this.#previousSourceWhitespace = false;
		const outerParts = this.#tableParts;
		this.#tableParts = parts;
		try {
			const custom = this.#rules.find((entry) => matchesFilter(entry.rule.filter, node, this.options));
			if (custom) return custom.rule.replacement(content, node, this.options);
		} finally {
			this.#tableParts = outerParts;
		}
		if (this.#keepFilters.some((filter) => matchesFilter(filter, node, this.options))) {
			return this.options.keepReplacement?.(content, node, this.options) ?? serializeNode(node);
		}
		if (this.#removeFilters.some((filter) => matchesFilter(filter, node, this.options))) return "";
		return this.#defaultReplacement(content, node);
	}

	#defaultReplacement(content: string, node: TurndownNode): string {
		const name = node.nodeName;
		if (name === "P") return content.trim() ? `\n\n${content.trim()}\n\n` : "";
		if (/^H[1-6]$/.test(name)) {
			const level = Number(name.charAt(1));
			const body = content.trim();
			if (this.options.headingStyle === "setext" && level < 3) {
				return `\n\n${body}\n${(level === 1 ? "=" : "-").repeat(body.length)}\n\n`;
			}
			return `\n\n${"#".repeat(level)} ${body}\n\n`;
		}
		if (name === "BR") return "  \n";
		if (name === "HR") return `\n\n${this.options.hr}\n\n`;
		if (name === "BLOCKQUOTE") {
			const body = content
				.trim()
				.replace(/\n{3,}/g, "\n\n")
				.replace(/^/gm, "> ");
			return body ? `\n\n${body}\n\n` : "";
		}
		if (name === "UL" || name === "OL") {
			const body = trimEndRun(content.replace(/^\n+/, ""), isNewline);
			return node.parentNode?.nodeName === "LI" ? `\n${body}` : `\n\n${body}\n\n`;
		}
		if (name === "LI") {
			const lines = content.replace(/^\n+/, "");
			const trimmed = trimEndRun(lines, isNewline);
			const body = (trimmed.length < lines.length ? `${trimmed}\n` : lines).replace(/\n/gm, "\n    ");
			return `${listItemPrefix(node, this.options, this.#listPositions)}${body}${node.nextSibling ? "\n" : ""}`;
		}
		if (name === "PRE" && Array.from(node.children).some((child) => child.nodeName === "CODE")) {
			return this.#replacePre(node);
		}
		if (name === "EM" || name === "I") return contentWithFlankingWhitespace(content, this.options.emDelimiter);
		if (name === "STRONG" || name === "B") {
			return contentWithFlankingWhitespace(content, this.options.strongDelimiter);
		}
		if (name === "CODE") return this.#replaceInlineCode(content);
		if (name === "A") return this.#replaceLink(content, node);
		if (name === "IMG") return this.#replaceImage(node);
		if (this.options.defaultReplacement) return this.options.defaultReplacement(content, node, this.options);
		if (BLOCK_ELEMENTS[name]) return content.trim() ? `\n\n${content.trim()}\n\n` : "";
		return content;
	}

	#replacePre(node: TurndownNode): string {
		const text = node.textContent ?? "";
		if (this.options.codeBlockStyle === "indented") {
			return `\n\n${text.replace(/^/gm, "    ")}\n\n`;
		}
		const fenceCharacter = this.options.fence.charAt(0);
		let longestFence = this.options.fence.length;
		let run = 0;
		for (const character of text) {
			run = character === fenceCharacter ? run + 1 : 0;
			longestFence = Math.max(longestFence, run + 1);
		}
		const fence = fenceCharacter.repeat(longestFence);
		const body = text.replace(/\n$/, "");
		return `\n\n${fence}${languageFromCode(node)}\n${body}\n${fence}\n\n`;
	}

	#replaceInlineCode(text: string): string {
		const body = text.trim();
		if (!body) return "";
		let longestRun = 0;
		let run = 0;
		for (const character of body) {
			run = character === "`" ? run + 1 : 0;
			longestRun = Math.max(longestRun, run);
		}
		const delimiter = "`".repeat(longestRun + 1);
		const padding = /^`|`$/.test(body) ? " " : "";
		return `${delimiter}${padding}${body}${padding}${delimiter}`;
	}

	#replaceLink(content: string, node: TurndownNode): string {
		const href = (node.getAttribute("href") ?? "").replace(/\\/g, "\\\\").replace(/([()<>])/g, "\\$1");
		const title = node.getAttribute("title");
		const destination = `${href}${title ? ` "${title.replace(/\\/g, "\\\\").replace(/"/g, '\\"')}"` : ""}`;
		if (this.options.linkStyle !== "referenced") return `[${content}](${destination})`;
		const referenceNumber = this.#references.length + 1;
		let label = String(referenceNumber);
		if (this.options.linkReferenceStyle === "collapsed") label = "";
		if (this.options.linkReferenceStyle === "shortcut") label = content;
		const marker = this.options.linkReferenceStyle === "shortcut" ? `[${content}]` : `[${content}][${label}]`;
		this.#references.push({ destination: `[${label || content}]: ${destination}` });
		return marker;
	}

	#replaceImage(node: TurndownNode): string {
		const source = (node.getAttribute("src") ?? "").replace(/\\/g, "\\\\").replace(/([()<>])/g, "\\$1");
		if (!source) return "";
		const alternative = this.escape(node.getAttribute("alt") ?? "");
		const title = node.getAttribute("title");
		return `![${alternative}](${source}${title ? ` "${title.replace(/\\/g, "\\\\").replace(/"/g, '\\"')}"` : ""})`;
	}
}
