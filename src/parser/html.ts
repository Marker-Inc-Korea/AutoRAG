import { analyse } from "chardet";
import { htmlToBasicMarkdown } from "../web/fetch/html-renderer.ts";
import { metaCharset } from "../web/fetch/page-loader.ts";
import { ParseError } from "./errors.ts";
import { decodeText, normalizeMarkdown } from "./text.ts";
import { type ParseInput, type ParseOutput, Parser } from "./types.ts";

export class HtmlParser extends Parser {
	readonly name = "html";
	readonly extensions = [".html", ".htm", ".xhtml"] as const;
	readonly version = "1";

	async parse(input: ParseInput): Promise<ParseOutput> {
		try {
			const html = decodeHtml(input.bytes);
			const source = input.virtualPath.toLowerCase().endsWith(".xhtml") ? cdataAsText(html) : html;
			const markdown = htmlToBasicMarkdown(source, { escape: false, dataUris: false })
				.replace(/(?<![ \t])[ \t]+$/gm, "")
				.replace(/\n{3,}/g, "\n\n");
			return { markdown: normalizeMarkdown(markdown), metadata: { parser: this.name } };
		} catch (cause) {
			throw new ParseError(this.name, input.virtualPath, cause);
		}
	}
}

function decodeHtml(bytes: Uint8Array): string {
	const bom = byteOrderMark(bytes);
	if (bom !== undefined) return new TextDecoder(bom).decode(bytes);
	const declared = declaredDecoder(bytes);
	if (declared?.encoding.startsWith("iso-2022") && hasIso2022Designation(bytes)) return declared.decode(bytes);
	try {
		return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
	} catch {}
	const lenient = new TextDecoder("utf-8").decode(bytes);
	let bad = 0;
	let good = 0;
	for (const character of lenient) {
		if (character === "\uFFFD") bad++;
		else if (character > "\u007F") good++;
	}
	if (good > 0 && bad * 100 <= good) return lenient;
	if (declared !== undefined) return declared.decode(bytes);
	if (good > bad) return lenient;
	return sniffedDecoder(bytes)?.decode(bytes) ?? decodeText(bytes);
}

const SNIFF_BYTES = 1 << 20;
const MULTI_BYTE_ENCODINGS = new Set(["Shift_JIS", "EUC-JP", "GB18030", "Big5"]);
const SINGLE_BYTE_ENCODING = /^(?:windows-125\d|ISO-8859-\d+|KOI8-R)$/;

function sniffedDecoder(bytes: Uint8Array): TextDecoder | undefined {
	const head = bytes.subarray(0, SNIFF_BYTES);
	const [whole] = analyse(head);
	if (whole && MULTI_BYTE_ENCODINGS.has(whole.name))
		return whole.confidence >= 50 ? decoderFor(whole.name) : undefined;
	if (!whole || !SINGLE_BYTE_ENCODING.test(whole.name) || isKsX1001(head)) return undefined;
	const [text] = analyse(textOutsideTags(head));
	return text && SINGLE_BYTE_ENCODING.test(text.name) ? decoderFor(text.name) : undefined;
}

function isKsX1001(bytes: Uint8Array): boolean {
	let pairs = 0;
	for (let i = 0; i < bytes.length; i++) {
		const lead = bytes[i] as number;
		if (lead < 0x80) continue;
		const trail = bytes[i + 1] ?? 0;
		if (lead < 0xa1 || lead > 0xfe || trail < 0xa1 || trail > 0xfe) return false;
		pairs++;
		i++;
	}
	return pairs > 0;
}

function decoderFor(label: string): TextDecoder | undefined {
	try {
		return new TextDecoder(label);
	} catch {
		return undefined;
	}
}

function textOutsideTags(bytes: Uint8Array): Uint8Array {
	const html = Buffer.from(bytes).toString("latin1");
	const lower = html.toLowerCase();
	const parts: string[] = [];
	let index = 0;
	while (index < html.length) {
		const open = html.indexOf("<", index);
		parts.push(html.slice(index, open === -1 ? html.length : open));
		if (open === -1) break;
		const close = html.indexOf(">", open);
		if (close === -1) break;
		const rawText = /^<(script|style)\b/.exec(lower.slice(open, open + 8))?.[1];
		const rawEnd = rawText ? lower.indexOf(`</${rawText}`, close) : -1;
		index = rawText ? (rawEnd === -1 ? html.length : rawEnd) : close + 1;
		parts.push(" ");
	}
	return Buffer.from(parts.join(""), "latin1");
}

const iso2022JpDesignations = new Set(["(B", "(J", "(I", "$@", "$B"]);

function hasIso2022Designation(bytes: Uint8Array): boolean {
	for (let index = bytes.indexOf(0x1b); index !== -1; index = bytes.indexOf(0x1b, index + 1)) {
		if (iso2022JpDesignations.has(String.fromCharCode(bytes[index + 1] ?? 0, bytes[index + 2] ?? 0))) return true;
	}
	return false;
}

function cdataAsText(xhtml: string): string {
	let text = "";
	let copied = 0;
	let index = xhtml.indexOf("<");
	while (index !== -1) {
		const span = xmlSpanAt(xhtml, index);
		if (span === undefined) {
			index = xhtml.indexOf("<", index + 1);
			continue;
		}
		if (span.end === -1) break;
		text += xhtml.slice(copied, index) + escapeText(span.text);
		copied = span.end;
		index = xhtml.indexOf("<", copied);
	}
	return text + xhtml.slice(copied);
}

function xmlSpanAt(xhtml: string, index: number): { end: number; text: string } | undefined {
	if (xhtml.startsWith("<![CDATA[", index)) {
		const close = xhtml.indexOf("]]>", index + 9);
		return close === -1 ? { end: -1, text: "" } : { end: close + 3, text: xhtml.slice(index + 9, close) };
	}
	const markupEnd = commentOrInstructionEnd(xhtml, index);
	if (markupEnd !== undefined) return { end: markupEnd, text: "" };
	if (xhtml.slice(index, index + 9).toUpperCase() === "<!DOCTYPE")
		return { end: doctypeEnd(xhtml, index + 9), text: "" };
	return undefined;
}

function commentOrInstructionEnd(xhtml: string, index: number): number | undefined {
	if (xhtml.startsWith("<!--", index)) return endAfter(xhtml, "-->", index + 4);
	if (xhtml.startsWith("<?", index)) return endAfter(xhtml, "?>", index + 2);
	return undefined;
}

function endAfter(xhtml: string, close: string, from: number): number {
	const at = xhtml.indexOf(close, from);
	return at === -1 ? -1 : at + close.length;
}

function doctypeEnd(xhtml: string, from: number): number {
	let quote: string | undefined;
	let inSubset = false;
	for (let index = from; index < xhtml.length; index++) {
		const character = xhtml[index];
		if (quote !== undefined) {
			if (character === quote) quote = undefined;
			continue;
		}
		const markupEnd = inSubset ? commentOrInstructionEnd(xhtml, index) : undefined;
		if (markupEnd !== undefined) {
			if (markupEnd === -1) return -1;
			index = markupEnd - 1;
		} else if (character === '"' || character === "'") quote = character;
		else if (character === "[") inSubset = true;
		else if (character === "]") inSubset = false;
		else if (character === ">" && !inSubset) return index + 1;
	}
	return -1;
}

function escapeText(text: string): string {
	return text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}

function declaredDecoder(bytes: Uint8Array): TextDecoder | undefined {
	const label = metaCharset(bytes);
	if (label === undefined) return undefined;
	try {
		const decoder = new TextDecoder(label);
		return decoder.encoding.startsWith("utf-") ? undefined : decoder;
	} catch {
		return undefined;
	}
}

function byteOrderMark(bytes: Uint8Array): string | undefined {
	if (bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf) return "utf-8";
	if (bytes[0] === 0xff && bytes[1] === 0xfe) return "utf-16le";
	if (bytes[0] === 0xfe && bytes[1] === 0xff) return "utf-16be";
	return undefined;
}
