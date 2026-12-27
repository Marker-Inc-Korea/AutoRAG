import { isAbsolute } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { answerMarkers } from "../agent/citations.ts";
import { isRegularFile } from "../agent/evidence-ledger.ts";
import type { CitationNumberView } from "./contract.ts";
import type { SourceRef } from "./source-ref.ts";
import { GLYPH, neutralise } from "./style.ts";

export interface CitationDeps {
	readonly numbers: CitationNumberView;
	readonly sourceOf: (id: string) => string | undefined;
	readonly refOf: (source: string) => SourceRef;
	readonly rejectedIn?: (answer: string) => ReadonlySet<string>;
	readonly running: () => boolean;
	readonly hyperlinks: () => boolean;
}

type Range = readonly [start: number, end: number];

const FENCE = /^[ \t>]*(`{3,}|~{3,})(.*)$/u;
const REFERENCE_LINE = /^[ \t]*\[(e\d+)\]:[ \t]*\[file:[^\]\n]*\][ \t]*(?:\n|$)/gmu;
const LINE_BREAK = /[ \t]*<br\s*\/?>[ \t]*/giu;

function spanRanges(text: string, offset: number): Range[] {
	const found: Range[] = [];
	const runs = [...text.matchAll(/`+/gu)];
	for (let open = 0; open < runs.length; open++) {
		const opening = runs[open];
		if (opening === undefined) break;
		const close = runs.findIndex((run, index) => index > open && run[0].length === opening[0].length);
		const closing = runs[close];
		if (closing === undefined) continue;
		found.push([offset + opening.index, offset + closing.index + closing[0].length]);
		open = close;
	}
	return found;
}

function codeRanges(markdown: string): { readonly spans: Range[]; readonly fences: Range[] } {
	const spans: Range[] = [];
	const fences: Range[] = [];
	let paragraphStart = 0;
	let fence: { readonly mark: string; readonly start: number } | undefined;
	let offset = 0;
	const endParagraph = (end: number): void => {
		spans.push(...spanRanges(markdown.slice(paragraphStart, end), paragraphStart));
	};
	for (const line of markdown.split("\n")) {
		const next = offset + line.length + 1;
		const match = FENCE.exec(line);
		const mark = match?.[1] ?? "";
		const info = match?.[2] ?? "";
		if (fence !== undefined) {
			if (mark.startsWith(fence.mark) && info.trim() === "") {
				fences.push([fence.start, next]);
				fence = undefined;
				paragraphStart = next;
			}
		} else if (match !== null && !(mark.startsWith("`") && info.includes("`"))) {
			endParagraph(offset);
			fence = { mark, start: offset };
		} else if (line.trim() === "") {
			endParagraph(offset);
			paragraphStart = next;
		}
		offset = next;
	}
	if (fence === undefined) endParagraph(markdown.length);
	else fences.push([fence.start, markdown.length]);
	return { spans, fences };
}

function codeTest(markdown: string): (index: number) => boolean {
	const { spans, fences } = codeRanges(markdown);
	const ranges = [...spans, ...fences];
	return (index) => ranges.some(([start, end]) => index >= start && index < end);
}

function holdsOnlySources(text: string): boolean {
	let rest = "";
	let cursor = 0;
	for (const marker of answerMarkers(text, isCitableFile)) {
		if (marker.kind === "number") return false;
		rest += text.slice(cursor, marker.start);
		cursor = marker.end;
	}
	return cursor > 0 && /^[\s,]*$/u.test(rest + text.slice(cursor));
}

function unquoteCitations(markdown: string): string {
	let out = "";
	let cursor = 0;
	for (const [start, end] of codeRanges(markdown).spans) {
		const text = markdown.slice(start, end).replace(/^`+|`+$/gu, "");
		if (markdown[end] === "(" || !holdsOnlySources(text)) continue;
		out += markdown.slice(cursor, start) + text.trim();
		cursor = end;
	}
	return out + markdown.slice(cursor);
}

function joinTableBreaks(markdown: string): string {
	if (!/<br/iu.test(markdown)) return markdown;
	const inCode = codeTest(markdown);
	return markdown.replace(LINE_BREAK, (raw, index: number) => {
		const lineStart = markdown.lastIndexOf("\n", index) + 1;
		const lineEnd = markdown.indexOf("\n", index);
		const line = markdown.slice(lineStart, lineEnd === -1 ? undefined : lineEnd);
		return line.includes("|") && !inCode(index + raw.indexOf("<")) ? ` ${GLYPH.separator} ` : raw;
	});
}

function dropRepeatedReferences(markdown: string): string {
	if (!/\]:[ \t]*\[file:/u.test(markdown)) return markdown;
	const inCode = codeTest(markdown);
	return markdown.replace(REFERENCE_LINE, (raw, id: string, index: number) =>
		!inCode(index) && new RegExp(`\\[[^\\]\\n]*\\b${id}\\b`, "u").test(markdown.slice(0, index)) ? "" : raw,
	);
}

function isCitableFile(path: string): boolean {
	return isAbsolute(path) && isRegularFile(path);
}

export function renderCitations(markdown: string, deps: CitationDeps): string {
	const text = dropRepeatedReferences(joinTableBreaks(unquoteCitations(markdown)));
	const inCode = codeTest(text);
	const rejected = deps.rejectedIn?.(markdown);
	const running = deps.running();
	const links = deps.hyperlinks();
	const provisional = new Map<string, number>();
	const sources = new Map<number, string>();
	const numberOf = (source: string | undefined): number | undefined => {
		if (source === undefined) return undefined;
		const key = source.normalize("NFC");
		let number = deps.numbers.peek(source) ?? provisional.get(key);
		if (number === undefined && running) {
			number = deps.numbers.nextNumber + provisional.size;
			provisional.set(key, number);
		}
		if (number !== undefined) sources.set(number, source);
		return number;
	};
	const label = (number: number): string => {
		const source = sources.get(number);
		const url = links && source !== undefined ? deps.refOf(source).url : undefined;
		return url === undefined ? `[${number}]` : `[[${number}](<${url}>)]`;
	};

	let out = "";
	let cursor = 0;
	let last: { readonly number: number; readonly end: number } | undefined;
	for (const marker of answerMarkers(text, isCitableFile)) {
		const literal = inCode(marker.end - 1);
		const cited =
			marker.kind === "number"
				? []
				: marker.kind === "file"
					? [marker.path]
					: marker.ids.map((id) => deps.sourceOf(id));
		const kept = cited.filter((source) => source === undefined || rejected?.has(source.normalize("NFC")) !== true);
		const dropped = cited.length > 0 && kept.length === 0;
		const numbers = [...new Set(kept.map(numberOf).filter((number) => number !== undefined))];
		if (numbers.length === 0) {
			if (literal || (running && !dropped)) continue;
			out += text.slice(cursor, marker.start);
			cursor = marker.end;
			continue;
		}
		const repeated = last !== undefined && text.slice(last.end, marker.start).trim() === "" ? last.number : undefined;
		const fresh = numbers.filter((number) => number !== repeated);
		last = { number: numbers[numbers.length - 1] as number, end: marker.end };
		if (literal) continue;
		out += text.slice(cursor, marker.start);
		cursor = marker.end;
		if (fresh.length === 0) continue;
		const leading = /^[ \t]*/u.exec(text.slice(marker.start, marker.end))?.[0] ?? "";
		out += leading + fresh.map(label).join("") + (text[marker.end] === ":" ? "\\" : "");
	}
	return out + text.slice(cursor);
}

export function registerCitations(pi: ExtensionAPI, deps: CitationDeps): void {
	pi.registerMarkdownTransformer(
		(markdown, { messageType }) => {
			if (messageType === "user") return markdown;
			return neutralise(messageType === "assistant" ? renderCitations(markdown, deps) : markdown);
		},
		{ messageTypes: ["assistant", "assistant-thinking"] },
	);
}
