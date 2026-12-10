import type { ExecutionOptions, PrepareAnchorsInput, RelationsRepository } from "../ports.ts";
import type {
	AnchorReference,
	Clue,
	Excerpt,
	PreparedAnchors,
	RelationDiagnostic,
	SourceKind,
	SourceLocation,
} from "../types.ts";
import { contentViewId } from "./excerpts.ts";
import {
	extractResource,
	fileSourceReader,
	type ProjectRetrievalDeps,
	registerSource,
	requireValidSelection,
	resolveLocator,
} from "./sources.ts";

export interface AnchorSource {
	readonly sourceKind: SourceKind;
	readonly locator: string;
	readonly selection?: SourceLocation;
}

export async function prepareAnchorSources(
	anchors: readonly AnchorSource[],
	repository: RelationsRepository,
	deps: ProjectRetrievalDeps,
	options: ExecutionOptions = {},
): Promise<PreparedAnchors> {
	const reader = deps.reader ?? fileSourceReader;
	const references: AnchorReference[] = [];
	const excerpts: Excerpt[] = [];
	const clues: Clue[] = [];
	const diagnostics: RelationDiagnostic[] = [];
	for (const anchor of anchors) {
		if (anchor.selection !== undefined) requireValidSelection(anchor.sourceKind, anchor.locator, anchor.selection);
	}
	for (const anchor of anchors) {
		options.signal?.throwIfAborted();
		const bytes = await reader.read(anchor.locator);
		const resource = await registerSource(repository, anchor.locator, bytes, anchor.sourceKind);
		const extraction = await extractResource(resource, bytes, deps.parsers, anchor.selection);
		references.push({
			resourceId: resource.resourceId,
			contentVersion: resource.contentVersion,
			viewId: contentViewId(resource.sourceKind),
			...(anchor.selection === undefined ? {} : { selection: anchor.selection }),
		});
		excerpts.push(...extraction.excerpts);
		clues.push(...extraction.clues);
		diagnostics.push(...extraction.diagnostics);
	}
	return { anchors: references, excerpts, clues, diagnostics };
}

export async function prepareAnchors(
	input: PrepareAnchorsInput,
	repository: RelationsRepository,
	deps: ProjectRetrievalDeps,
	options: ExecutionOptions = {},
): Promise<PreparedAnchors> {
	if (input.anchors.length === 0) throw new Error("a project needs at least one anchor source");
	return prepareAnchorSources(
		input.anchors.map((anchor) => ({ ...anchor, locator: resolveLocator(input.workspacePath, anchor.locator) })),
		repository,
		deps,
		options,
	);
}
