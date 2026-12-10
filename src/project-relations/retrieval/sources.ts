import { readFile, realpath } from "node:fs/promises";
import { extname, isAbsolute, resolve } from "node:path";
import { isFilesystemAbsolutePath } from "../../filesystem/source-paths.ts";
import type { ParserRegistry } from "../../parser/registry.ts";
import type {
	RetrievalDiagnostic,
	RetrievalOptions,
	RetrievalResult,
	RetrievalUnsearchedSurface,
} from "../../retrieval/types.ts";
import type { RelationsRepository } from "../ports.ts";
import type { Resource, SourceKind, SourceLocation } from "../types.ts";
import { createContentVersion } from "../versions.ts";
import { extractDocument } from "./document-view.ts";
import { extractEml } from "./eml-view.ts";
import { contentViewId, type Extraction, overlapsSelection, PATH_VIEW_ID, pathExtraction } from "./excerpts.ts";
import { extractKakao, looksLikeKakaoExport } from "./kakao-view.ts";

export interface RetrievalPort {
	retrieve(
		query: string,
		options?: RetrievalOptions,
	): Promise<{
		results: RetrievalResult[];
		diagnostics: RetrievalDiagnostic[];
		unsearched: RetrievalUnsearchedSurface[];
	}>;
}

export interface SourceReader {
	read(locator: string): Promise<Uint8Array>;
}

export const fileSourceReader: SourceReader = {
	read: async (locator) => new Uint8Array(await readFile(locator)),
};

export interface ProjectRetrievalDeps {
	readonly engine: RetrievalPort;
	readonly parsers: ParserRegistry;
	readonly reader?: SourceReader;
	readonly fileSourceOf?: (result: RetrievalResult) => string | undefined;
}

export interface LoadedResource {
	readonly resource: Resource;
	readonly bytes: Uint8Array;
}

export interface ResourceExtraction extends Extraction {
	readonly viewIds: readonly string[];
}

export function resolveLocator(workspacePath: string, locator: string): string {
	return isAbsolute(locator) ? resolve(locator) : resolve(workspacePath, locator);
}

export function detectSourceKind(locator: string, bytes: Uint8Array): SourceKind {
	const extension = extname(locator).toLowerCase();
	if (extension === ".eml") return "eml";
	if (extension === ".txt" && looksLikeKakaoExport(bytes)) return "kakao_txt";
	return "document";
}

export function viewIdsFor(sourceKind: SourceKind): readonly string[] {
	return [contentViewId(sourceKind), PATH_VIEW_ID];
}

export async function registerSource(
	repository: RelationsRepository,
	locator: string,
	bytes: Uint8Array,
	sourceKind: SourceKind,
): Promise<Resource> {
	return repository.registerResource({ sourceKind, locator, contentVersion: createContentVersion(bytes) });
}

export async function extractResource(
	resource: Resource,
	bytes: Uint8Array,
	parsers: ParserRegistry,
	selection?: SourceLocation,
): Promise<ResourceExtraction> {
	const viewId = contentViewId(resource.sourceKind);
	if (selection !== undefined && selection.viewId !== viewId) {
		throw new Error(
			`anchor selection uses view ${selection.viewId}, but ${resource.locator} is read through ${viewId}`,
		);
	}
	const content = await extractContent(resource, bytes, parsers);
	const kept =
		selection === undefined
			? content.excerpts
			: content.excerpts.filter((excerpt) => overlapsSelection(excerpt.location, selection));
	const keptIds = new Set(kept.map((excerpt) => excerpt.excerptId));
	const path = pathExtraction(resource);
	return {
		viewIds: viewIdsFor(resource.sourceKind),
		excerpts: [...path.excerpts, ...kept],
		clues: [...path.clues, ...content.clues.filter((item) => keptIds.has(item.excerptId))],
		diagnostics: content.diagnostics,
	};
}

function extractContent(resource: Resource, bytes: Uint8Array, parsers: ParserRegistry): Promise<Extraction> {
	switch (resource.sourceKind) {
		case "eml":
			return extractEml(resource, bytes);
		case "kakao_txt":
			return Promise.resolve(extractKakao(resource, bytes));
		case "document":
			return extractDocument(resource, bytes, parsers);
	}
}

export function localFileSourceOf(result: RetrievalResult): string | undefined {
	const virtualPath = result.metadata.virtualPath;
	if (typeof virtualPath !== "string") return undefined;
	if (!isFilesystemAbsolutePath(result.source) || result.source === virtualPath) return undefined;
	return result.source;
}

export async function matchKey(path: string): Promise<string> {
	try {
		return await realpath(path);
	} catch (error) {
		const code = (error as NodeJS.ErrnoException).code;
		if (code === "ENOENT" || code === "ENOTDIR") return path;
		throw error;
	}
}

export function errorMessage(error: unknown): string {
	return error instanceof Error ? error.message : String(error);
}

export function isMissingFileError(error: unknown): boolean {
	const code = (error as NodeJS.ErrnoException | undefined)?.code;
	return code === "ENOENT" || code === "ENOTDIR";
}
