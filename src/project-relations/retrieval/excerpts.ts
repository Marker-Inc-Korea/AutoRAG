import { basename } from "node:path";
import type { Clue, ClueKind, Excerpt, RelationDiagnostic, Resource, SourceKind, SourceLocation } from "../types.ts";
import { createExcerptId } from "../versions.ts";
import { matchLine } from "./patterns.ts";

export const METADATA_VIEW_ID = "source-metadata:v1";
export const EML_VIEW_ID = "eml:v1";
export const KAKAO_VIEW_ID = "kakao:v1";
export const DOCUMENT_VIEW_ID = "document:v1";

export function contentViewId(sourceKind: SourceKind): string {
	switch (sourceKind) {
		case "eml":
			return EML_VIEW_ID;
		case "kakao_txt":
			return KAKAO_VIEW_ID;
		case "document":
			return DOCUMENT_VIEW_ID;
	}
}

export interface Extraction {
	readonly excerpts: readonly Excerpt[];
	readonly clues: readonly Clue[];
	readonly diagnostics: readonly RelationDiagnostic[];
}

export interface TextBlock {
	readonly startLine: number;
	readonly endLine: number;
	readonly lines: readonly string[];
	readonly text: string;
}

export function viewLines(text: string): string[] {
	return text
		.replace(/^\uFEFF/, "")
		.replace(/\r\n?/g, "\n")
		.split("\n");
}

export function makeExcerpt(resource: Resource, location: SourceLocation, text: string): Excerpt {
	const body = {
		resourceId: resource.resourceId,
		contentVersion: resource.contentVersion,
		location,
		text,
	};
	return { excerptId: createExcerptId(body), ...body };
}

export function lineExcerpt(resource: Resource, viewId: string, block: TextBlock): Excerpt {
	return makeExcerpt(resource, { viewId, startLine: block.startLine, endLine: block.endLine }, block.text);
}

export function paragraphBlocks(lines: readonly string[], firstLine = 1): TextBlock[] {
	const blocks: TextBlock[] = [];
	let start = -1;
	const close = (end: number): void => {
		if (start < 0) return;
		const blockLines = lines.slice(start, end);
		blocks.push({
			startLine: start + firstLine,
			endLine: end - 1 + firstLine,
			lines: blockLines,
			text: blockLines.join("\n"),
		});
		start = -1;
	};
	lines.forEach((line, index) => {
		if (line.trim().length === 0) close(index);
		else if (start < 0) start = index;
	});
	close(lines.length);
	return blocks;
}

export function clue(kind: ClueKind, value: string, excerpt: Excerpt, quote: string, origin: Clue["origin"]): Clue {
	return { kind, value, origin, excerptId: excerpt.excerptId, quote };
}

export function patternClues(excerpt: Excerpt, lines: readonly string[]): Clue[] {
	return lines.flatMap((line) =>
		matchLine(line).map((match) => clue(match.kind, match.value, excerpt, line, "content")),
	);
}

export function metadataLines(resource: Resource): readonly string[] {
	return [`locator: ${resource.locator}`, `fileName: ${basename(resource.locator)}`];
}

export function metadataExtraction(resource: Resource): Extraction {
	const lines = metadataLines(resource);
	const excerpt = makeExcerpt(
		resource,
		{ viewId: METADATA_VIEW_ID, startLine: 1, endLine: lines.length },
		lines.join("\n"),
	);
	const fileName = basename(resource.locator);
	return {
		excerpts: [excerpt],
		clues: [
			clue("path", resource.locator, excerpt, resource.locator, "metadata"),
			clue("file_name", fileName, excerpt, fileName, "metadata"),
			...matchLine(fileName)
				.filter((match) => match.kind === "identifier")
				.map((match) => clue(match.kind, match.value, excerpt, fileName, "metadata")),
		],
		diagnostics: [],
	};
}

export function overlapsSelection(location: SourceLocation, selection: SourceLocation): boolean {
	return (
		location.viewId === selection.viewId &&
		location.startLine <= selection.endLine &&
		selection.startLine <= location.endLine
	);
}

export function clipToSelection(resource: Resource, excerpt: Excerpt, selection: SourceLocation): Excerpt | undefined {
	const { location } = excerpt;
	if (!overlapsSelection(location, selection)) return undefined;
	const startLine = Math.max(location.startLine, selection.startLine);
	const endLine = Math.min(location.endLine, selection.endLine);
	if (startLine === location.startLine && endLine === location.endLine) return excerpt;
	const lines = excerpt.text.split("\n");
	const text = lines.slice(startLine - location.startLine, endLine - location.startLine + 1).join("\n");
	return makeExcerpt(resource, { viewId: location.viewId, startLine, endLine }, text);
}
