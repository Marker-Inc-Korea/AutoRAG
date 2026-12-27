// Vendored from oh-my-pi (MIT). See ./index.ts for provenance.

import { HTML4_ENTITIES } from "./entities.ts";
import type { TurndownNode } from "./types.ts";

const VOID_ELEMENTS: Readonly<Record<string, true>> = {
	AREA: true,
	BASE: true,
	BR: true,
	COL: true,
	EMBED: true,
	HR: true,
	IMG: true,
	INPUT: true,
	LINK: true,
	META: true,
	PARAM: true,
	SOURCE: true,
	TRACK: true,
	WBR: true,
};

const NAMED_ENTITIES: Readonly<Record<string, string>> = {
	amp: "&",
	apos: "'",
	copy: "©",
	gt: ">",
	hellip: "…",
	laquo: "«",
	lt: "<",
	mdash: "—",
	nbsp: " ",
	ndash: "–",
	quot: '"',
	raquo: "»",
	reg: "®",
};

function decodeEntities(value: string): string {
	return value.replace(/&(#(?:x[\da-f]+|\d+)|[a-z][\da-z]+)(;?)/gi, (entity, name: string, semicolon: string) => {
		if (name.charAt(0) === "#") {
			const hexadecimal = name.charAt(1).toLowerCase() === "x";
			const number = Number.parseInt(name.slice(hexadecimal ? 2 : 1), hexadecimal ? 16 : 10);
			if (!Number.isFinite(number) || number <= 0 || number > 0x10ffff) return entity;
			try {
				return String.fromCodePoint(number);
			} catch {
				return "�";
			}
		}
		const lowerName = name.toLowerCase();
		if (Object.hasOwn(NAMED_ENTITIES, lowerName)) return NAMED_ENTITIES[lowerName] ?? entity;
		const codePoint = semicolon && Object.hasOwn(HTML4_ENTITIES, name) ? HTML4_ENTITIES[name] : undefined;
		return codePoint === undefined ? entity : String.fromCodePoint(codePoint);
	});
}

function escapeAttribute(value: string): string {
	return value.replace(/&/g, "&amp;").replace(/"/g, "&quot;");
}

abstract class HtmlNode implements TurndownNode {
	parentNode: HtmlNode | null = null;
	readonly childNodes: HtmlNode[] = [];
	#index = -1;
	abstract readonly nodeType: number;
	abstract readonly nodeName: string;

	get children(): HtmlNode[] {
		return this.childNodes.filter((child) => child.nodeType === 1);
	}

	get firstChild(): HtmlNode | null {
		return this.childNodes[0] ?? null;
	}

	get lastChild(): HtmlNode | null {
		return this.childNodes[this.childNodes.length - 1] ?? null;
	}

	get previousSibling(): HtmlNode | null {
		const index = this.#siblingIndex();
		return index > 0 ? (this.parentNode?.childNodes[index - 1] ?? null) : null;
	}

	get nextSibling(): HtmlNode | null {
		const index = this.#siblingIndex();
		return index >= 0 ? (this.parentNode?.childNodes[index + 1] ?? null) : null;
	}

	#siblingIndex(): number {
		const siblings = this.parentNode?.childNodes;
		if (!siblings) return -1;
		return siblings[this.#index] === this ? this.#index : siblings.indexOf(this);
	}

	get textContent(): string {
		return this.childNodes.map((child) => child.textContent).join("");
	}

	abstract get outerHTML(): string;

	getAttribute(_name: string): string | null {
		return null;
	}

	hasAttribute(_name: string): boolean {
		return false;
	}

	append(child: HtmlNode): void {
		child.parentNode = this;
		child.#index = this.childNodes.length;
		this.childNodes.push(child);
	}
}

class HtmlText extends HtmlNode {
	readonly nodeType = 3;
	readonly nodeName = "#text";
	readonly value: string;

	constructor(value: string) {
		super();
		this.value = value;
	}

	override get textContent(): string {
		return this.value;
	}

	get outerHTML(): string {
		return this.value.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
	}
}

class HtmlElement extends HtmlNode {
	readonly nodeType = 1;
	readonly nodeName: string;
	readonly #attributes: Map<string, string>;

	constructor(name: string, attributes: Map<string, string>) {
		super();
		this.nodeName = name.toUpperCase();
		this.#attributes = attributes;
	}

	override getAttribute(name: string): string | null {
		return this.#attributes.get(name.toLowerCase()) ?? null;
	}

	override hasAttribute(name: string): boolean {
		return this.#attributes.has(name.toLowerCase());
	}

	get outerHTML(): string {
		const tag = this.nodeName.toLowerCase();
		const attributes = [...this.#attributes]
			.map(([name, value]) => (value === "" ? name : `${name}="${escapeAttribute(value)}"`))
			.join(" ");
		const opening = `<${tag}${attributes ? ` ${attributes}` : ""}>`;
		if (VOID_ELEMENTS[this.nodeName]) return opening;
		return `${opening}${this.childNodes.map((child) => child.outerHTML).join("")}</${tag}>`;
	}
}

class HtmlFragment extends HtmlNode {
	readonly nodeType = 11;
	readonly nodeName = "#document-fragment";

	get outerHTML(): string {
		return this.childNodes.map((child) => child.outerHTML).join("");
	}
}

function parseAttributes(source: string): Map<string, string> {
	const attributes = new Map<string, string>();
	const pattern = /([^\s=/>]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
	for (const match of source.matchAll(pattern)) {
		const name = match[1]?.toLowerCase();
		if (!name) continue;
		attributes.set(name, decodeEntities(match[2] ?? match[3] ?? match[4] ?? ""));
	}
	return attributes;
}

const RAW_TEXT_ELEMENTS = ["script", "style"] as const;

interface RawText {
	readonly raw: string;
}

function rawTextElement(token: string): string | undefined {
	if (/\/\s*>$/.test(token)) return undefined;
	return RAW_TEXT_ELEMENTS.find(
		(name) => token.slice(1, name.length + 1).toLowerCase() === name && /[\s/>]/.test(token.charAt(name.length + 1)),
	);
}

function rawTextEnd(html: string, from: number, name: string): number {
	for (let index = html.indexOf("</", from); index >= 0; index = html.indexOf("</", index + 2)) {
		const after = index + 2 + name.length;
		if (html.slice(index + 2, after).toLowerCase() === name && /[\s/>]/.test(html.charAt(after))) return index;
	}
	return html.length;
}

function tagEndsFrom(html: string, from: number): Map<number, number> {
	const ends = new Map<number, number>();
	let outside = -1;
	let inDouble = -1;
	let inSingle = -1;
	for (let index = html.length - 1; index >= from; index--) {
		const character = html.charAt(index);
		if (character === "<") ends.set(index, outside);
		const nextOutside =
			character === ">" ? index : character === '"' ? inDouble : character === "'" ? inSingle : outside;
		if (character === '"') inDouble = outside;
		if (character === "'") inSingle = outside;
		outside = nextOutside;
	}
	return ends;
}

function* htmlTokens(html: string): Generator<string | RawText> {
	let cursor = 0;
	let tagEnds: Map<number, number> | undefined;
	while (cursor < html.length) {
		if (html.charAt(cursor) !== "<") {
			const nextTag = html.indexOf("<", cursor);
			const end = nextTag < 0 ? html.length : nextTag;
			yield html.slice(cursor, end);
			cursor = end;
			continue;
		}
		if (html.startsWith("<?", cursor)) {
			const end = html.indexOf(">", cursor + 2);
			cursor = end < 0 ? html.length : end + 1;
			continue;
		}
		if (!/[/!a-z]/i.test(html.charAt(cursor + 1))) {
			yield "<";
			cursor++;
			continue;
		}
		if (html.startsWith("<!--", cursor)) {
			const commentEnd = html.indexOf("-->", cursor + 4);
			const end = commentEnd < 0 ? html.length : commentEnd + 3;
			yield html.slice(cursor, end);
			cursor = end;
			continue;
		}
		let tagEnd = tagEnds?.get(cursor) ?? cursor + 1;
		if (tagEnds === undefined) {
			let quote: string | undefined;
			for (; tagEnd < html.length; tagEnd++) {
				const character = html.charAt(tagEnd);
				if (quote) {
					if (character === quote) quote = undefined;
				} else if (character === '"' || character === "'") {
					quote = character;
				} else if (character === ">") {
					break;
				}
			}
			if (tagEnd >= html.length) tagEnds = tagEndsFrom(html, cursor + 1);
		}
		if (tagEnd < 0 || tagEnd >= html.length) {
			yield "<";
			cursor++;
			continue;
		}
		const token = html.slice(cursor, tagEnd + 1);
		yield token;
		cursor = tagEnd + 1;
		const rawText = rawTextElement(token);
		if (rawText !== undefined) {
			const end = rawTextEnd(html, cursor, rawText);
			if (end > cursor) yield { raw: html.slice(cursor, end) };
			cursor = end;
		}
	}
}

const CLOSES_P = [
	"ADDRESS",
	"ARTICLE",
	"ASIDE",
	"BLOCKQUOTE",
	"CENTER",
	"DETAILS",
	"DIALOG",
	"DIR",
	"DIV",
	"DL",
	"FIELDSET",
	"FIGCAPTION",
	"FIGURE",
	"FOOTER",
	"FORM",
	"H1",
	"H2",
	"H3",
	"H4",
	"H5",
	"H6",
	"HEADER",
	"HGROUP",
	"HR",
	"LISTING",
	"MAIN",
	"MENU",
	"NAV",
	"OL",
	"P",
	"PLAINTEXT",
	"PRE",
	"SEARCH",
	"SECTION",
	"SUMMARY",
	"TABLE",
	"UL",
	"XMP",
] as const;
const TABLE_PARTS = ["TD", "TH", "TR", "THEAD", "TBODY", "TFOOT"] as const;
const TABLE_STRUCTURE: Readonly<Record<string, true>> = {
	TABLE: true,
	THEAD: true,
	TBODY: true,
	TFOOT: true,
	TR: true,
};

const IMPLIED_END_TAGS: Readonly<Record<string, readonly string[]>> = {
	...Object.fromEntries(CLOSES_P.map((name) => [name, ["P"]])),
	LI: ["LI", "P"],
	DT: ["DT", "DD", "P"],
	DD: ["DT", "DD", "P"],
	OPTION: ["OPTION"],
	TD: ["TD", "TH", "CAPTION"],
	TH: ["TD", "TH", "CAPTION"],
	TR: ["TD", "TH", "TR", "CAPTION"],
	THEAD: [...TABLE_PARTS, "CAPTION"],
	TBODY: [...TABLE_PARTS, "CAPTION"],
	TFOOT: [...TABLE_PARTS, "CAPTION"],
	CAPTION: ["CAPTION"],
	COLGROUP: ["CAPTION"],
	COL: ["CAPTION"],
};

const IMPLIED_END_SCOPE: Readonly<Record<string, true>> = {
	BUTTON: true,
	CAPTION: true,
	DATALIST: true,
	DL: true,
	MENU: true,
	OBJECT: true,
	OL: true,
	SELECT: true,
	TABLE: true,
	TBODY: true,
	TD: true,
	TEMPLATE: true,
	TFOOT: true,
	TH: true,
	THEAD: true,
	UL: true,
};

const IMPLIED_END_REACH = 64;

function closeImpliedElements(stack: HtmlNode[], name: string): void {
	const closes = IMPLIED_END_TAGS[name];
	if (closes === undefined) return;
	let end = stack.length;
	for (let index = stack.length - 1; index > 0 && stack.length - index <= IMPLIED_END_REACH; index--) {
		const open = stack[index]?.nodeName ?? "";
		if (closes.includes(open)) {
			end = index;
			if (open === name) break;
		} else if (IMPLIED_END_SCOPE[open]) {
			break;
		}
	}
	stack.length = end;
}

const MAX_OPEN_ELEMENTS = 512;

export function parseHtmlFragment(html: string): TurndownNode {
	const root = new HtmlFragment();
	const stack: HtmlNode[] = [root];
	for (const token of htmlTokens(html)) {
		const parent = stack[stack.length - 1] ?? root;
		if (typeof token !== "string") {
			parent.append(new HtmlText(token.raw));
			continue;
		}
		if (token.startsWith("<!--") || token.startsWith("<!")) continue;
		if (!token.startsWith("<")) {
			parent.append(new HtmlText(decodeEntities(token)));
			continue;
		}
		const closing = /^<\/\s*([a-z][\w:-]*)[^>]*>$/i.exec(token);
		if (closing) {
			const name = closing[1]?.toUpperCase();
			for (let index = stack.length - 1; index > 0; index--) {
				if (stack[index]?.nodeName !== name) continue;
				stack.length = index;
				break;
			}
			continue;
		}
		const opening = /^<\s*([a-z][\w:-]*)/i.exec(token);
		if (!opening?.[1]) {
			parent.append(new HtmlText("<"));
			continue;
		}
		let attributesEnd = token.length - 1;
		while (attributesEnd > opening[0].length && /\s/.test(token.charAt(attributesEnd - 1))) attributesEnd--;
		if (attributesEnd > opening[0].length && token.charAt(attributesEnd - 1) === "/") attributesEnd--;
		const element = new HtmlElement(opening[1], parseAttributes(token.slice(opening[0].length, attributesEnd)));
		closeImpliedElements(stack, element.nodeName);
		const opens = !VOID_ELEMENTS[element.nodeName] && !/\/\s*>$/.test(token);
		if (opens && stack.length > MAX_OPEN_ELEMENTS) {
			stack.length = MAX_OPEN_ELEMENTS / 2;
			while (stack.length > 1 && TABLE_STRUCTURE[stack[stack.length - 1]?.nodeName ?? ""]) stack.length--;
		}
		(stack[stack.length - 1] ?? root).append(element);
		if (opens) stack.push(element);
	}
	return root;
}

export function serializeNode(node: TurndownNode): string {
	if (typeof node.outerHTML === "string") return node.outerHTML;
	if (node.nodeType === 3) return node.textContent ?? "";
	return Array.from(node.childNodes).map(serializeNode).join("");
}
