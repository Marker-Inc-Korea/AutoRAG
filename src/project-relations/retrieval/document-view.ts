import type { ParserRegistry } from "../../parser/registry.ts";
import type { Clue, Excerpt, Resource } from "../types.ts";
import {
	DOCUMENT_VIEW_ID,
	type Extraction,
	lineExcerpt,
	paragraphBlocks,
	patternClues,
	viewLines,
} from "./excerpts.ts";

export async function extractDocument(
	resource: Resource,
	bytes: Uint8Array,
	parsers: ParserRegistry,
): Promise<Extraction> {
	const parser = parsers.getForVirtualPath(resource.locator);
	if (parser === undefined) {
		return {
			excerpts: [],
			clues: [],
			diagnostics: [
				{
					code: "document-parser-missing",
					severity: "warning",
					message: `no registered parser handles ${resource.locator}`,
					resourceId: resource.resourceId,
				},
			],
		};
	}
	const output = await parser.parse({ virtualPath: resource.locator, sourcePath: resource.locator, bytes });
	const excerpts: Excerpt[] = [];
	const clues: Clue[] = [];
	for (const block of paragraphBlocks(viewLines(output.markdown))) {
		const excerpt = lineExcerpt(resource, DOCUMENT_VIEW_ID, block);
		excerpts.push(excerpt);
		clues.push(...patternClues(excerpt, block.lines));
	}
	return { excerpts, clues, diagnostics: [] };
}
