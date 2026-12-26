import { existsSync } from "node:fs";
import { isAbsolute, join, relative, resolve } from "node:path";
import { isSparseOnlyEmbedder } from "../../../minsync/embedder-config.ts";
import { resolveMinSyncRetrieverPlan } from "../../../minsync/hardware.ts";
import type { RetrievalMethod } from "../../../retrieval/types.ts";
import { grepDirectoryWithRipgrep } from "../../grep.ts";
import { matchesDatasourceScope } from "../../scope.ts";
import { datasourceSearchToolName } from "../../tool-naming.ts";
import type {
	DatasourceGrepHit,
	DatasourceGrepOptions,
	DatasourceIndexOptions,
	DatasourceIndexResult,
	DatasourcePreview,
	DatasourceSkill,
	DatasourceSkillDescriptor,
	DatasourceSkillManifest,
	PollingMetadata,
	SourceDescription,
} from "../../types.ts";
import { ObsidianSemanticMethod, ObsidianSparseMethod } from "./methods.ts";
import {
	OBSIDIAN_DATASOURCE_ID,
	OBSIDIAN_SKILL_TYPE,
	obsidianInstanceSource,
	obsidianMinSyncWorkspace,
	obsidianNoteSource,
	obsidianStagingStatePath,
} from "./paths.ts";
import { loadStagingState } from "./staging.ts";
import { type ObsidianMinSyncOptions, ObsidianVaultIndex } from "./vault-index.ts";

export interface ObsidianSkillOptions {
	readonly datasourceId?: string;
	readonly vaultPath?: string;
	readonly instanceId?: string;
	readonly instances?: readonly string[];
	readonly pollingIntervalMs?: number;
	readonly tags?: readonly string[];
	readonly lastIndexedAt?: number;
	readonly workspaceRoot?: string;
	readonly minSync?: ObsidianMinSyncOptions;
	readonly connectorOptions?: { readonly vaultPath?: string };
}

const DEFAULT_INSTANCE_ID = "default";
const DEFAULT_POLLING_INTERVAL_MS = 15 * 60 * 1000;
const DEFAULT_OBSIDIAN_TAGS = ["obsidian", "notes"] as const;

export class ObsidianSkill implements DatasourceSkill {
	private readonly vaultIndex: ObsidianVaultIndex;
	private readonly instanceId: string;
	private readonly instances: readonly string[];
	private readonly pollingIntervalMs: number;
	private readonly tags: readonly string[];
	private readonly sparseOnly: boolean;
	private readonly workspaceRoot: string | undefined;
	private readonly vaultPath: string | undefined;
	private lastIndexedAt: number | undefined;
	private lastError: string | undefined;

	constructor(options: ObsidianSkillOptions = {}) {
		this.instanceId = options.instanceId ?? DEFAULT_INSTANCE_ID;
		this.instances =
			options.instances !== undefined && options.instances.length > 0 ? options.instances : [this.instanceId];
		this.pollingIntervalMs = options.pollingIntervalMs ?? DEFAULT_POLLING_INTERVAL_MS;
		this.tags = options.tags ?? DEFAULT_OBSIDIAN_TAGS;
		const resolvedMinSync = resolveMinSyncRetrieverPlan({
			...(options.minSync?.embedder === undefined ? {} : { embedder: options.minSync.embedder }),
			...(options.minSync?.sparse === undefined ? {} : { sparse: options.minSync.sparse }),
			...(options.minSync?.bm25 === undefined ? {} : { bm25: options.minSync.bm25 }),
		});
		this.sparseOnly = isSparseOnlyEmbedder(resolvedMinSync.embedder);
		this.workspaceRoot = options.workspaceRoot;
		this.vaultPath = options.vaultPath ?? options.connectorOptions?.vaultPath;
		this.lastIndexedAt = options.lastIndexedAt;
		this.vaultIndex = new ObsidianVaultIndex({
			instanceId: this.instanceId,
			vaultPath: this.vaultPath,
			workspaceRoot: options.workspaceRoot,
			...(options.minSync === undefined ? {} : { minSync: options.minSync }),
		});
	}

	describe(): DatasourceSkillDescriptor {
		return {
			name: OBSIDIAN_DATASOURCE_ID,
			id: OBSIDIAN_DATASOURCE_ID,
			type: OBSIDIAN_SKILL_TYPE,
			description: "Obsidian vault datasource, indexed by MinSync",
			capabilities: [
				"notes",
				"polling",
				"lexical",
				...(this.sparseOnly ? [] : ["semantic"]),
				"incremental",
				"scoped",
			],
			tags: this.tags,
			status: "active",
			datasourceId: OBSIDIAN_DATASOURCE_ID,
			instanceId: this.instanceId,
			instances: this.instances,
		};
	}

	polling(): PollingMetadata {
		return {
			mode: this.pollingIntervalMs > 0 ? "poll" : "none",
			...(this.pollingIntervalMs > 0 ? { intervalMs: this.pollingIntervalMs } : {}),
			lastIndexedAt: this.lastIndexedAt,
			...(this.lastError === undefined ? {} : { lastError: this.lastError }),
		};
	}

	async index(options?: DatasourceIndexOptions): Promise<DatasourceIndexResult> {
		const outcome = await this.vaultIndex.sync(options?.signal);
		const indexedAt = Date.now();
		if (!outcome.ok) {
			this.lastError = outcome.message;
			return {
				ok: false,
				instanceId: this.instanceId,
				skill: OBSIDIAN_DATASOURCE_ID,
				indexedAt,
				diagnostics: [
					{
						code: outcome.code,
						severity: outcome.code === "datasource-index-failed" ? "error" : "warning",
						message: outcome.message,
						instanceId: this.instanceId,
						source: OBSIDIAN_DATASOURCE_ID,
					},
				],
				error: outcome.code,
				code: outcome.code,
				message: outcome.message,
			};
		}
		this.lastIndexedAt = indexedAt;
		this.lastError = undefined;
		return {
			ok: true,
			instanceId: this.instanceId,
			skill: OBSIDIAN_DATASOURCE_ID,
			chunkCount: outcome.notes,
			indexedAt,
			diagnostics: outcome.diagnostics,
		};
	}

	retrievalMethods(): readonly RetrievalMethod[] {
		const methodOptions = { index: this.vaultIndex, tags: this.tags };
		return this.sparseOnly
			? [new ObsidianSparseMethod(methodOptions)]
			: [new ObsidianSparseMethod(methodOptions), new ObsidianSemanticMethod(methodOptions)];
	}

	async grep(pattern: string, options?: DatasourceGrepOptions): Promise<readonly DatasourceGrepHit[]> {
		if (pattern.length === 0 || this.workspaceRoot === undefined) return [];
		const filesDir = join(obsidianMinSyncWorkspace(this.workspaceRoot, this.instanceId), "files");
		const matches = await grepDirectoryWithRipgrep({
			rootDir: filesDir,
			pattern,
			literal: options?.literal,
			ignoreCase: options?.ignoreCase,
			context: options?.context,
			limit: options?.limit,
			maxPerFile: options?.maxPerSource,
			skipDirs: [".minsync"],
			signal: options?.signal,
		});
		if (matches.length === 0) return [];
		const staged = loadStagingState(obsidianStagingStatePath(this.workspaceRoot, this.instanceId));
		const hits: DatasourceGrepHit[] = [];
		for (const match of matches) {
			const relNfc = match.relPath.normalize("NFC");
			const source = obsidianNoteSource(this.instanceId, relNfc);
			if (!matchesDatasourceScope(source, options?.scope)) continue;
			const entry = staged.entries[relNfc];
			hits.push({
				source,
				content: match.snippet,
				lineNumber: match.lineNumber,
				lineEnd: match.lineEnd,
				label: relNfc,
				metadata: {
					datasourceId: OBSIDIAN_DATASOURCE_ID,
					instanceId: this.instanceId,
					file: relNfc,
					...(entry?.sourcePath !== undefined ? { path: entry.sourcePath } : {}),
				},
			});
		}
		return hits;
	}

	async preview(source: string): Promise<DatasourcePreview | null> {
		if (this.vaultPath === undefined || this.vaultPath.trim().length === 0) return null;
		const normalized = source.trim().replaceAll("\\", "/");
		const prefix = `${obsidianInstanceSource(this.instanceId)}/`;
		if (!normalized.startsWith(prefix)) return null;
		const encodedRel = normalized.slice(prefix.length);
		if (encodedRel.length === 0) return null;
		const decodedSegments = encodedRel.split("/").map((segment) => {
			try {
				return decodeURIComponent(segment);
			} catch {
				return segment;
			}
		});
		const vaultRoot = resolve(this.vaultPath);
		const candidate = resolve(vaultRoot, ...decodedSegments);
		const rel = relative(vaultRoot, candidate);
		if (rel === "" || rel.startsWith("..") || isAbsolute(rel)) return null;
		return existsSync(candidate) ? { kind: "file", path: candidate } : null;
	}

	describeSources(): readonly SourceDescription[] {
		return this.instances.map((instanceId) => ({
			source: obsidianInstanceSource(instanceId),
			datasourceId: OBSIDIAN_DATASOURCE_ID,
			skill: OBSIDIAN_DATASOURCE_ID,
			instanceId,
			contentType: "note",
			metadata: { datasourceId: OBSIDIAN_DATASOURCE_ID, instanceId, tags: this.tags },
		}));
	}

	skillManifest(): DatasourceSkillManifest {
		const instanceScopes = this.instances
			.map((instanceId) => `- \`${obsidianInstanceSource(instanceId)}\``)
			.join("\n");
		const folderExample = `${obsidianInstanceSource(this.instances[0] ?? this.instanceId)}/<folder>`;
		const cadence =
			this.pollingIntervalMs > 0
				? `roughly every ${Math.round(this.pollingIntervalMs / 60000)} minute(s) when auto-refresh runs`
				: "on manual refresh only";
		return {
			name: `datasource-${OBSIDIAN_DATASOURCE_ID}`,
			description:
				"Search an Obsidian vault (markdown notes) with BM25 and semantic retrieval, optionally limited to a folder. Use for questions about personal notes and knowledge-base content.",
			content: [
				`# Obsidian vault datasource (${OBSIDIAN_SKILL_TYPE})`,
				"",
				"The vault's markdown notes are indexed by MinSync in a workspace of their own, separate from the local-file index. Hidden folders (`.obsidian`, `.trash`), non-markdown attachments, and symlinks are not indexed.",
				"",
				"## When to use",
				"Use this skill when the question is about Obsidian notes, vault folders, or knowledge-base content.",
				"",
				"## Indexing",
				`Indexing is server-managed and refreshed ${cadence}; only new, changed, and deleted notes are re-indexed. You do not trigger indexing; just search.`,
				"",
				"## How to search",
				`Call the dedicated \`${datasourceSearchToolName(OBSIDIAN_DATASOURCE_ID)}\` tool with a natural-language \`query\`. Optionally pass \`topK\` and a \`scope\`. Each note's source is its vault-relative path, so a folder is a scope. Available vault scopes:`,
				instanceScopes.length > 0 ? instanceScopes : "- (no vaults configured)",
				"",
				`Narrow to a folder with \`${folderExample}\`: it matches that folder and everything below it. A glob needs an explicit trailing \`/**\`, for example \`${obsidianInstanceSource(this.instances[0] ?? this.instanceId)}/**/Daily/**\`. \`#\`, \`%\`, \`*\`, and \`\\\` in a note or folder name appear as \`%23\`, \`%25\`, \`%2A\`, and \`%5C\`.`,
				"",
				"## Output rules",
				"Result metadata carries the note's `file` (vault-relative path), `title`, and real `path`; cite them when they help the user find the note. Privacy is the operator's responsibility: run AutoRAG with a local LLM if results must not leave this machine.",
			].join("\n"),
		};
	}
}
