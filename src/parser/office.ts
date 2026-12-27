import { XMLParser } from "fast-xml-parser";
import { ParseError } from "./errors.ts";
import { joinPages, type PageMarkdownInput } from "./pages.ts";
import { loadChartNumberFormatter, renderSlide, type SlideInput, unbulletedPlaceholders } from "./pptx-render.ts";
import { normalizeMarkdown } from "./text.ts";
import { type ParseDiagnostic, type ParseInput, type ParseOutput, Parser } from "./types.ts";
import { assertTextChunkBudget, readZipXmlFiles } from "./xml-text.ts";

const xml = new XMLParser({ ignoreAttributes: false, parseTagValue: false, trimValues: true });

const PRESENTATION_PART =
	/^ppt\/(?:presentation\.xml|_rels\/presentation\.xml\.rels|slides\/_rels\/slide\d+\.xml\.rels)$/;
const SLIDE_PART = /^ppt\/slides\/slide\d+\.xml$/;
const SLIDE_RELS = /^ppt\/slides\/_rels\/slide\d+\.xml\.rels$/;
const DOCUMENT_RELS = /^word\/_rels\/document\.xml\.rels$/;
const SLIDE_AND_NOTES = /^ppt\/(?:slides\/slide\d+|notesSlides\/notesSlide\d+)\.xml$/;
const SLIDE_NOTES_AND_LINKED =
	/^ppt\/(?:slides\/slide\d+|notesSlides\/notesSlide\d+|slideLayouts\/slideLayout\d+|charts\/chart\d+|diagrams\/data\d+)\.xml$/;
const LINKED_PART_TYPE = /\/(?:chart|diagramData)$/;
const MAX_STRUCTURE_PARTS = 2_200;
const MAX_SLIDE_XML_BYTES = 20_000_000;

interface Relationship {
	readonly type: string;
	readonly target: string;
}

interface OrderedSlide {
	readonly slide: string;
	readonly notes?: string;
	readonly layout?: string;
	readonly linked: ReadonlyMap<string, string>;
	readonly images: readonly string[];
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

function slideRelsName(slide: string): string {
	return `ppt/slides/_rels/${slide.slice(slide.lastIndexOf("/") + 1)}.rels`;
}

function imageTargets(rels: ReadonlyMap<string, Relationship>): string[] {
	return [...rels.values()].filter((rel) => rel.type.endsWith("/image")).map((rel) => rel.target);
}

export async function embeddedImageParts(
	bytes: Uint8Array,
	extension: string,
	partNames: readonly string[],
): Promise<readonly (readonly string[])[]> {
	if (extension === ".docx") {
		const [rels] = await readZipXmlFiles(bytes, DOCUMENT_RELS);
		return [imageTargets(relationships(rels?.xml, "word"))];
	}
	const order = await slideOrder(bytes);
	if (order !== undefined) {
		const existing = new Set(partNames);
		return order.filter(({ slide }) => existing.has(slide)).map(({ images }) => images);
	}
	const rels = new Map(
		(await readZipXmlFiles(bytes, SLIDE_RELS, { maxFiles: MAX_STRUCTURE_PARTS })).map((part) => [
			part.name,
			part.xml,
		]),
	);
	return partNames
		.filter((name) => SLIDE_PART.test(name))
		.sort((a, b) => a.localeCompare(b, undefined, { numeric: true }))
		.map((slide) => imageTargets(relationships(rels.get(slideRelsName(slide)), "ppt/slides")));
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
		const slideRels = relationships(parts.get(slideRelsName(slide)), "ppt/slides");
		const notes = [...slideRels.values()].find((rel) => rel.type.endsWith("/notesSlide"))?.target;
		const linked = new Map(
			[...slideRels].filter(([, rel]) => LINKED_PART_TYPE.test(rel.type)).map(([relId, rel]) => [relId, rel.target]),
		);
		const layout = [...slideRels.values()].find((rel) => rel.type.endsWith("/slideLayout"))?.target;
		ordered.push({
			slide,
			linked,
			images: imageTargets(slideRels),
			...(notes === undefined ? {} : { notes }),
			...(layout === undefined ? {} : { layout }),
		});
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
			const diagnostics: ParseDiagnostic[] = [];
			let textChunks = 0;
			const render = (source: string, label: string, context: Omit<SlideInput, "textChunks"> = {}): string[] => {
				const rendered = renderSlide(source, { textChunks, ...context });
				textChunks = rendered.textChunks;
				assertTextChunkBudget(textChunks);
				for (const warning of rendered.warnings) {
					diagnostics.push({ code: "parser-warning", severity: "warning", message: `${label}: ${warning}` });
				}
				return rendered.blocks;
			};
			if (order === undefined) {
				const blocks = (await readZipXmlFiles(input.bytes, SLIDE_AND_NOTES)).flatMap((part) =>
					render(part.xml, part.name),
				);
				return {
					markdown: normalizeMarkdown(blocks.join("\n\n")),
					metadata: { parser: this.name },
					...(diagnostics.length === 0 ? {} : { diagnostics }),
				};
			}
			const sources = new Map(
				(
					await readZipXmlFiles(input.bytes, SLIDE_NOTES_AND_LINKED, {
						maxFiles: MAX_STRUCTURE_PARTS,
						maxBytes: MAX_SLIDE_XML_BYTES,
					})
				).map((part) => [part.name, part.xml]),
			);
			const hasLinkedCharts = order.some(({ linked }) =>
				[...linked.values()].some((name) => name.startsWith("ppt/charts/")),
			);
			const formatChartNumber = hasLinkedCharts ? await loadChartNumberFormatter() : undefined;
			const slides: PageMarkdownInput[] = [];
			const unbulletedByLayout = new Map<string, ReadonlySet<string>>();
			for (const { slide, notes, layout, linked } of order) {
				const source = sources.get(slide);
				if (source === undefined) continue;
				const label = `slide ${slides.length + 1}`;
				const parts = new Map([...linked].map(([id, name]) => [id, { name, xml: sources.get(name) }]));
				const layoutSource = layout === undefined ? undefined : sources.get(layout);
				if (layout !== undefined && layoutSource !== undefined && !unbulletedByLayout.has(layout)) {
					unbulletedByLayout.set(layout, unbulletedPlaceholders(layoutSource));
				}
				const unbulleted = layout === undefined ? undefined : unbulletedByLayout.get(layout);
				const blocks = render(source, label, {
					parts,
					...(unbulleted === undefined ? {} : { unbulleted }),
					...(formatChartNumber === undefined ? {} : { formatChartNumber }),
				});
				const noteSource = notes === undefined ? undefined : sources.get(notes);
				if (noteSource !== undefined) blocks.push(...render(noteSource, label));
				slides.push({ page: slides.length + 1, markdown: normalizeMarkdown(blocks.join("\n\n")) });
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
