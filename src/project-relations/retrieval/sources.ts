import { readFile, realpath } from "node:fs/promises";
import { extname, isAbsolute, resolve } from "node:path";
import type { ParsedMirrorIndex } from "../../mirror/index-store.ts";
import { loadMirrorIndex } from "../../mirror/index-store.ts";
import type { ParserRegistry } from "../../parser/registry.ts";
import type {
	RetrievalDiagnostic,
	RetrievalOptions,
	RetrievalResult,
	RetrievalUnsearchedSurface,
} from "../../retrieval/types.ts";
import type { ExecutionOptions, ObserveResourcesInput, RelationsRepository } from "../ports.ts";
import type {
	Clue,
	Excerpt,
	RelationDiagnostic,
	Resource,
	ResourceObservation,
	SourceKind,
	SourceLocation,
} from "../types.ts";
import { createContentVersion } from "../versions.ts";
import { extractDocument } from "./document-view.ts";
import { extractEml } from "./eml-view.ts";
import { clipToSelection, contentViewId, type Extraction, METADATA_VIEW_ID, metadataExtraction } from "./excerpts.ts";
import { extractKakao, looksLikeKakaoExport } from "./kakao-view.ts";
import type { RetrievalTuning } from "./tuning.ts";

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
	readonly mirrorIndex?: (workspacePath: string) => ParsedMirrorIndex;
	readonly tuning?: Partial<RetrievalTuning>;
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
	if (selection !== undefined) requireValidSelection(resource.sourceKind, resource.locator, selection);
	const content = await extractContent(resource, bytes, parsers);
	const selected = selection === undefined ? content : selectContent(resource, content, selection);
	const metadata = metadataExtraction(resource);
	return {
		viewIds: content.available ? [viewId, METADATA_VIEW_ID] : [METADATA_VIEW_ID],
		excerpts: [...metadata.excerpts, ...selected.excerpts],
		clues: [...metadata.clues, ...selected.clues],
		diagnostics: content.diagnostics,
	};
}

export function requireValidSelection(sourceKind: SourceKind, locator: string, selection: SourceLocation): void {
	const viewId = contentViewId(sourceKind);
	if (selection.viewId !== viewId) {
		throw new Error(`anchor selection uses view ${selection.viewId}, but ${locator} is read through ${viewId}`);
	}
	const { startLine, endLine } = selection;
	if (!Number.isInteger(startLine) || !Number.isInteger(endLine) || startLine < 1 || endLine < startLine) {
		throw new Error(`invalid anchor selection ${startLine}-${endLine} for ${locator}`);
	}
}

function selectContent(
	resource: Resource,
	content: Extraction,
	selection: SourceLocation,
): Pick<Extraction, "excerpts" | "clues"> {
	const excerpts: Excerpt[] = [];
	const clues: Clue[] = [];
	for (const excerpt of content.excerpts) {
		const clipped = clipToSelection(resource, excerpt, selection);
		if (clipped === undefined) continue;
		excerpts.push(clipped);
		for (const item of content.clues) {
			if (item.excerptId !== excerpt.excerptId || !clipped.text.includes(item.quote)) continue;
			clues.push({ ...item, excerptId: clipped.excerptId });
		}
	}
	return { excerpts, clues };
}

interface ContentExtraction extends Extraction {
	readonly available: boolean;
}

async function extractContent(
	resource: Resource,
	bytes: Uint8Array,
	parsers: ParserRegistry,
): Promise<ContentExtraction> {
	switch (resource.sourceKind) {
		case "eml":
			return { ...(await extractEml(resource, bytes)), available: true };
		case "kakao_txt":
			return { ...extractKakao(resource, bytes), available: true };
		case "document": {
			const extraction = await extractDocument(resource, bytes, parsers);
			const available = !extraction.diagnostics.some((item) => item.code === "document-parser-missing");
			return { ...extraction, available };
		}
	}
}

export interface ObservedSource {
	readonly observation: ResourceObservation;
	readonly bytes?: Uint8Array;
}

export async function observeSource(
	resource: Resource,
	deps: ProjectRetrievalDeps,
	options: ExecutionOptions = {},
): Promise<ObservedSource> {
	options.signal?.throwIfAborted();
	const reader = deps.reader ?? fileSourceReader;
	let bytes: Uint8Array;
	try {
		bytes = await reader.read(resource.locator);
	} catch (error) {
		return {
			observation: {
				resourceId: resource.resourceId,
				status: isMissingFileError(error) ? "missing" : "unreadable",
				message: errorMessage(error),
			},
		};
	}
	const contentVersion = createContentVersion(bytes);
	try {
		const extraction = await extractResource({ ...resource, contentVersion }, bytes, deps.parsers);
		return {
			observation: {
				resourceId: resource.resourceId,
				status: "present",
				contentVersion,
				viewIds: extraction.viewIds,
			},
			bytes,
		};
	} catch (error) {
		return {
			observation: {
				resourceId: resource.resourceId,
				status: "unreadable",
				message: `${contentViewId(resource.sourceKind)} could not be rendered for ${resource.locator}: ${errorMessage(error)}`,
			},
		};
	}
}

export async function observeResources(
	input: ObserveResourcesInput,
	deps: ProjectRetrievalDeps,
	options: ExecutionOptions = {},
): Promise<readonly ResourceObservation[]> {
	const observations: ResourceObservation[] = [];
	for (const resource of input.resources) {
		observations.push((await observeSource(resource, deps, options)).observation);
	}
	return observations;
}

export type LocatedHit =
	| { readonly kind: "file"; readonly locator: string }
	| { readonly kind: "not-file" }
	| { readonly kind: "unmapped" };

export class HitLocator {
	private index: ParsedMirrorIndex | undefined;
	private indexFailed = false;
	private readonly reported = new Set<string>();
	private readonly realpaths = new Map<string, Promise<string | undefined>>();
	private readonly workspacePath: string;
	private readonly deps: ProjectRetrievalDeps;
	private readonly diagnostics: RelationDiagnostic[];

	constructor(workspacePath: string, deps: ProjectRetrievalDeps, diagnostics: RelationDiagnostic[]) {
		this.workspacePath = workspacePath;
		this.deps = deps;
		this.diagnostics = diagnostics;
	}

	locate(result: RetrievalResult): LocatedHit {
		const virtualPath = result.metadata.virtualPath;
		if (typeof virtualPath !== "string") return { kind: "not-file" };
		const index = this.loadIndex();
		if (index === undefined) return { kind: "unmapped" };
		const entry = index.entries[virtualPath];
		if (entry === undefined) {
			this.reportOnce(virtualPath, {
				code: "mirror-mapping-missing",
				severity: "warning",
				message: `no persisted mirror mapping for ${virtualPath} (engine source ${result.source}); the hit was not attributed to a resource`,
			});
			return { kind: "unmapped" };
		}
		return { kind: "file", locator: resolveLocator(this.workspacePath, entry.sourcePath) };
	}

	async match(locator: string, resources: readonly Resource[]): Promise<Resource | "ambiguous" | undefined> {
		const exact = resources.find((resource) => resource.locator === locator);
		if (exact !== undefined) return exact;
		const target = await this.realpathOf(locator);
		if (target === undefined) return undefined;
		const aliases: Resource[] = [];
		for (const resource of resources) {
			if ((await this.realpathOf(resource.locator)) === target) aliases.push(resource);
		}
		if (aliases.length === 1) return aliases[0];
		if (aliases.length === 0) return undefined;
		this.reportOnce(`ambiguous:${locator}`, {
			code: "resource-alias-ambiguous",
			severity: "warning",
			message: `${locator} resolves to the same file as ${aliases.map((resource) => `${resource.resourceId} (${resource.locator})`).join(", ")}; no resource was chosen`,
		});
		return "ambiguous";
	}

	private loadIndex(): ParsedMirrorIndex | undefined {
		if (this.index !== undefined || this.indexFailed) return this.index;
		try {
			this.index = (this.deps.mirrorIndex ?? loadMirrorIndex)(this.workspacePath);
		} catch (error) {
			this.indexFailed = true;
			this.diagnostics.push({
				code: "mirror-index-unavailable",
				severity: "error",
				message: `could not read the persisted mirror mapping for ${this.workspacePath}: ${errorMessage(error)}`,
			});
		}
		return this.index;
	}

	private realpathOf(path: string): Promise<string | undefined> {
		let cached = this.realpaths.get(path);
		if (cached === undefined) {
			cached = realpath(path).then(
				(value) => value,
				(error: unknown) => {
					if (isMissingFileError(error)) return undefined;
					this.reportOnce(`realpath:${path}`, {
						code: "resource-alias-unreadable",
						severity: "warning",
						message: errorMessage(error),
					});
					return undefined;
				},
			);
			this.realpaths.set(path, cached);
		}
		return cached;
	}

	private reportOnce(key: string, diagnostic: RelationDiagnostic): void {
		if (this.reported.has(key)) return;
		this.reported.add(key);
		this.diagnostics.push(diagnostic);
	}
}

export function errorMessage(error: unknown): string {
	return error instanceof Error ? error.message : String(error);
}

export function isMissingFileError(error: unknown): boolean {
	const code = (error as NodeJS.ErrnoException | undefined)?.code;
	return code === "ENOENT" || code === "ENOTDIR";
}
