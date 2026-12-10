import { XMLParser } from "fast-xml-parser";
import { ParseError } from "./errors.ts";
import { joinPages, type PageMarkdownInput } from "./pages.ts";
import { renderSlide } from "./pptx-render.ts";
import { normalizeMarkdown } from "./text.ts";
import { type ParseDiagnostic, type ParseInput, type ParseOutput, Parser } from "./types.ts";
import { assertTextChunkBudget, readZipXmlFiles, readZipXmlText } from "./xml-text.ts";

const xml = new XMLParser({ ignoreAttributes: false, parseTagValue: false, trimValues: true });

const PRESENTATION_PART =
	/^ppt\/(?:presentation\.xml|_rels\/presentation\.xml\.rels|slides\/_rels\/slide\d+\.xml\.rels)$/;
const SLIDE_PART = /^ppt\/slides\/slide\d+\.xml$/;
const SLIDE_AND_NOTES = /^ppt\/(?:slides\/slide\d+|notesSlides\/notesSlide\d+)\.xml$/;
const SLIDE_NOTES_AND_CHARTS = /^ppt\/(?:slides\/slide\d+|notesSlides\/notesSlide\d+|charts\/chart\d+)\.xml$/;
const MAX_STRUCTURE_PARTS = 2_200;
const MAX_SLIDE_XML_BYTES = 20_000_000;

interface Relationship {
	readonly type: string;
	readonly target: string;
}

interface OrderedSlide {
	readonly slide: string;
	readonly notes?: string;
	readonly charts: ReadonlyMap<string, string>;
}

function asArray<T>(value: T | readonly T[] | undefined): readonly T[] {
	return value === undefined ? [] : Array.isArray(value) ? value : [value as T];
}

function attribute(node: unknown, name: string): string | undefined {
	if (typeof node !== "object" || node === null) return undefined;
	const value = (node as Record<string, unknown>)[`@_${name}`];
	return typeof value === "string" ? value : undefined;
}

function resolvePart(dir: string, target: string): string {
	const parts = target.startsWith("/") ? [] : dir.split("/").filter((part) => part.length > 0);
	for (const segment of target.split("/")) {
		if (segment === "" || segment === ".") continue;
		if (segment === "..") parts.pop();
		else parts.push(segment);
	}
	return parts.join("/");
}

function relationships(source: string | undefined, dir: string): ReadonlyMap<string, Relationship> {
	const map = new Map<string, Relationship>();
	if (source === undefined) return map;
	const root = xml.parse(source) as { Relationships?: { Relationship?: unknown } };
	for (const rel of asArray(root.Relationships?.Relationship)) {
		const id = attribute(rel, "Id");
		const target = attribute(rel, "Target");
		if (id === undefined || target === undefined || attribute(rel, "TargetMode") === "External") continue;
		map.set(id, { type: attribute(rel, "Type") ?? "", target: resolvePart(dir, target) });
	}
	return map;
}

async function slideOrder(bytes: Uint8Array): Promise<readonly OrderedSlide[] | undefined> {
	const parts = new Map(
		(await readZipXmlFiles(bytes, PRESENTATION_PART, { maxFiles: MAX_STRUCTURE_PARTS })).map((part) => [
			part.name,
			part.xml,
		]),
	);
	const presentation = parts.get("ppt/presentation.xml");
	if (presentation === undefined) return undefined;
	const rels = relationships(parts.get("ppt/_rels/presentation.xml.rels"), "ppt");
	const root = xml.parse(presentation) as { "p:presentation"?: Record<string, unknown> } & Record<string, unknown>;
	const body = (root["p:presentation"] ?? Object.values(root).find((value) => typeof value === "object")) as
		| Record<string, unknown>
		| undefined;
	const list = (body?.["p:sldIdLst"] ?? body?.sldIdLst) as Record<string, unknown> | undefined;
	const ordered: OrderedSlide[] = [];
	for (const entry of asArray(list?.["p:sldId"] ?? list?.sldId)) {
		const id = attribute(entry, "r:id");
		const slide = id === undefined ? undefined : rels.get(id)?.target;
		if (slide === undefined || !SLIDE_PART.test(slide)) continue;
		const slideRels = relationships(
			parts.get(`ppt/slides/_rels/${slide.slice(slide.lastIndexOf("/") + 1)}.rels`),
			"ppt/slides",
		);
		const notes = [...slideRels.values()].find((rel) => rel.type.endsWith("/notesSlide"))?.target;
		const charts = new Map(
			[...slideRels].filter(([, rel]) => rel.type.endsWith("/chart")).map(([relId, rel]) => [relId, rel.target]),
		);
		ordered.push({ slide, charts, ...(notes === undefined ? {} : { notes }) });
	}
	return ordered.length === 0 ? undefined : ordered;
}

export class PptxParser extends Parser {
	readonly name = "pptx";
	readonly extensions = [".pptx"] as const;
	override readonly version = "3";

	async parse(input: ParseInput): Promise<ParseOutput> {
		try {
			const order = await slideOrder(input.bytes);
			if (order === undefined) {
				const chunks = await readZipXmlText(input.bytes, SLIDE_AND_NOTES);
				const markdown = normalizeMarkdown(chunks.filter((chunk) => chunk.trim().length > 0).join("\n\n"));
				return { markdown, metadata: { parser: this.name } };
			}
			const sources = new Map(
				(
					await readZipXmlFiles(input.bytes, SLIDE_NOTES_AND_CHARTS, {
						maxFiles: MAX_STRUCTURE_PARTS,
						maxBytes: MAX_SLIDE_XML_BYTES,
					})
				).map((part) => [part.name, part.xml]),
			);
			const slides: PageMarkdownInput[] = [];
			const diagnostics: ParseDiagnostic[] = [];
			let textChunks = 0;
			for (const { slide, notes, charts } of order) {
				const source = sources.get(slide);
				if (source === undefined) continue;
				const page = slides.length + 1;
				const blocks: string[] = [];
				const chartParts = new Map([...charts].map(([id, name]) => [id, { name, xml: sources.get(name) }]));
				for (const part of [source, notes === undefined ? undefined : sources.get(notes)]) {
					if (part === undefined) continue;
					const rendered = renderSlide(part, { textChunks, ...(part === source ? { charts: chartParts } : {}) });
					textChunks = rendered.textChunks;
					assertTextChunkBudget(textChunks);
					blocks.push(...rendered.blocks);
					for (const warning of rendered.warnings) {
						diagnostics.push({
							code: "parser-warning",
							severity: "warning",
							message: `slide ${page}: ${warning}`,
						});
					}
				}
				slides.push({ page, markdown: normalizeMarkdown(blocks.join("\n\n")) });
			}
			const joined = joinPages(slides, "layout", slides.length);
			return {
				markdown: joined.markdown,
				metadata: { parser: this.name },
				...(diagnostics.length === 0 ? {} : { diagnostics }),
				...(joined.pages === undefined ? {} : { pages: joined.pages }),
			};
		} catch (cause) {
			throw new ParseError(this.name, input.virtualPath, cause);
		}
	}
}
