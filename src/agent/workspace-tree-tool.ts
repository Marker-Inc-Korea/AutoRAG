import { type Dirent, readdirSync, realpathSync, statSync } from "node:fs";
import { extname, isAbsolute, join, relative, resolve } from "node:path";
import type { AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import { formatSize } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { isPathExcluded } from "../mirror/sync.ts";

export const WORKSPACE_TREE_TOOL_NAME = "workspace_tree";

const DEFAULT_MAX_DEPTH = 2;
const MAX_ALLOWED_DEPTH = 4;
const DEFAULT_MAX_ENTRIES = 80;
const MAX_ALLOWED_ENTRIES = 200;
const MAX_SCANNED_NODES = 25_000;
const SKIPPED_DIR_NAMES = new Set([".git", ".autorag", "node_modules", ".DS_Store", "__pycache__", ".venv"]);

const workspaceTreeSchema = Type.Object({
	path: Type.Optional(
		Type.String({
			description:
				"Optional absolute folder path inside configured search folders to inspect. Omit to summarize all configured search folders.",
		}),
	),
	maxDepth: Type.Optional(
		Type.Integer({
			minimum: 1,
			maximum: MAX_ALLOWED_DEPTH,
			description: `Maximum subfolder depth to display (default ${DEFAULT_MAX_DEPTH}, max ${MAX_ALLOWED_DEPTH}).`,
		}),
	),
	maxEntries: Type.Optional(
		Type.Integer({
			minimum: 1,
			maximum: MAX_ALLOWED_ENTRIES,
			description: `Maximum directory/file lines to return (default ${DEFAULT_MAX_ENTRIES}, max ${MAX_ALLOWED_ENTRIES}).`,
		}),
	),
});

export interface WorkspaceTreeToolOptions {
	readonly searchPaths: readonly string[];
	readonly excludePaths?: readonly string[];
}

export interface WorkspaceTreeDetails {
	readonly method: typeof WORKSPACE_TREE_TOOL_NAME;
	readonly roots: readonly string[];
	readonly directories: number;
	readonly files: number;
	readonly truncated: boolean;
}

interface DirStats {
	readonly path: string;
	readonly depth: number;
	directFiles: number;
	totalFiles: number;
	totalBytes: number;
	latestMtimeMs: number;
	readonly extCounts: Map<string, number>;
}

function safeRealpath(target: string): string {
	try {
		return realpathSync(target);
	} catch {
		return resolve(target);
	}
}

function isInside(target: string, root: string): boolean {
	const rel = relative(root, target);
	return rel === "" || (!rel.startsWith("..") && !isAbsolute(rel));
}

function formatDate(ms: number): string {
	return new Date(ms).toISOString().slice(0, 10);
}

function formatTopExtensions(extCounts: ReadonlyMap<string, number>): string {
	const top = [...extCounts.entries()]
		.sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
		.slice(0, 5)
		.map(([ext, count]) => `${count} ${ext}`);
	return top.join(", ");
}

function scanRoot(
	rootPath: string,
	maxDepth: number,
	excludeSet: ReadonlySet<string>,
	budget: { scanned: number; truncated: boolean },
): { readonly dirs: DirStats[]; readonly totalFiles: number } {
	const dirs: DirStats[] = [];

	const walk = (dirPath: string, depth: number): DirStats => {
		const stats: DirStats = {
			path: dirPath,
			depth,
			directFiles: 0,
			totalFiles: 0,
			totalBytes: 0,
			latestMtimeMs: 0,
			extCounts: new Map<string, number>(),
		};
		if (depth <= maxDepth) dirs.push(stats);

		let entries: Dirent[];
		try {
			entries = readdirSync(dirPath, { withFileTypes: true });
		} catch {
			return stats;
		}
		entries.sort((a, b) => String(a.name).localeCompare(String(b.name)));

		for (const entry of entries) {
			if (budget.scanned >= MAX_SCANNED_NODES) {
				budget.truncated = true;
				break;
			}
			const name = String(entry.name);
			if (name.startsWith(".") || SKIPPED_DIR_NAMES.has(name)) continue;
			const fullPath = join(dirPath, name);
			if (excludeSet.size > 0 && isPathExcluded(fullPath, excludeSet)) continue;
			budget.scanned += 1;

			if (entry.isDirectory()) {
				const child = walk(fullPath, depth + 1);
				stats.totalFiles += child.totalFiles;
				stats.totalBytes += child.totalBytes;
				if (child.latestMtimeMs > stats.latestMtimeMs) stats.latestMtimeMs = child.latestMtimeMs;
				for (const [ext, count] of child.extCounts) {
					stats.extCounts.set(ext, (stats.extCounts.get(ext) ?? 0) + count);
				}
			} else if (entry.isFile()) {
				stats.directFiles += 1;
				stats.totalFiles += 1;
				const ext = extname(name).toLowerCase() || "(no-ext)";
				stats.extCounts.set(ext, (stats.extCounts.get(ext) ?? 0) + 1);
				try {
					const st = statSync(fullPath);
					stats.totalBytes += st.size;
					if (st.mtimeMs > stats.latestMtimeMs) stats.latestMtimeMs = st.mtimeMs;
				} catch {}
			}
		}
		return stats;
	};

	const rootStats = walk(rootPath, 0);
	return { dirs, totalFiles: rootStats.totalFiles };
}

export function createWorkspaceTreeTool(
	options: WorkspaceTreeToolOptions,
): AgentTool<typeof workspaceTreeSchema, WorkspaceTreeDetails> {
	const resolvedRoots = options.searchPaths.map((root) => resolve(root));
	const realRoots = resolvedRoots.map(safeRealpath);
	const excludeSet = new Set(options.excludePaths ?? []);

	return {
		name: WORKSPACE_TREE_TOOL_NAME,
		label: "Workspace Tree",
		description:
			"Inspect the directory structure of configured search folders on demand: returns folder paths, file counts, top file extensions, total size, and latest modified date up to maxDepth. Use for broad, multi-folder, inventory, or habit/workflow questions to see what folders exist (such as Archive, Drafts, Calendar, Photos, or project subfolders) without reading every file.",
		parameters: workspaceTreeSchema,
		async execute(_toolCallId, params): Promise<AgentToolResult<WorkspaceTreeDetails>> {
			const maxDepth = Math.min(Math.max(Math.floor(params.maxDepth ?? DEFAULT_MAX_DEPTH), 1), MAX_ALLOWED_DEPTH);
			const maxEntries = Math.min(
				Math.max(Math.floor(params.maxEntries ?? DEFAULT_MAX_ENTRIES), 1),
				MAX_ALLOWED_ENTRIES,
			);

			let targets: string[];
			if (params.path !== undefined && params.path.trim().length > 0) {
				const requested = resolve(params.path.trim());
				const requestedReal = safeRealpath(requested);
				const allowed =
					resolvedRoots.some((root) => isInside(requested, root)) ||
					realRoots.some((root) => isInside(requestedReal, root));
				if (!allowed) {
					return {
						content: [
							{
								type: "text",
								text: `Path ${requested} is outside configured search folders (${resolvedRoots.join(", ")}).`,
							},
						],
						details: {
							method: WORKSPACE_TREE_TOOL_NAME,
							roots: resolvedRoots,
							directories: 0,
							files: 0,
							truncated: false,
						},
					};
				}
				targets = [requested];
			} else {
				targets = resolvedRoots;
			}

			const budget = { scanned: 0, truncated: false };
			const lines: string[] = [];
			let totalDirs = 0;
			let totalFiles = 0;

			for (const target of targets) {
				const { dirs, totalFiles: rootFiles } = scanRoot(target, maxDepth, excludeSet, budget);
				totalFiles += rootFiles;
				for (const dir of dirs) {
					if (lines.length >= maxEntries) {
						budget.truncated = true;
						break;
					}
					totalDirs += 1;
					const indent = "  ".repeat(dir.depth);
					const label = dir.depth === 0 ? dir.path : `${relative(target, dir.path)}/`;
					const extSummary = formatTopExtensions(dir.extCounts);
					const metaParts = [
						`${dir.totalFiles} file${dir.totalFiles === 1 ? "" : "s"}`,
						...(extSummary.length > 0 ? [extSummary] : []),
						...(dir.totalBytes > 0 ? [formatSize(dir.totalBytes)] : []),
						...(dir.latestMtimeMs > 0 ? [`latest ${formatDate(dir.latestMtimeMs)}`] : []),
					];
					lines.push(`${indent}${label} (${metaParts.join("; ")})`);
				}
			}

			if (lines.length === 0) {
				return {
					content: [{ type: "text", text: "No readable directories found in configured search folders." }],
					details: {
						method: WORKSPACE_TREE_TOOL_NAME,
						roots: targets,
						directories: 0,
						files: 0,
						truncated: false,
					},
				};
			}

			const truncationNote = budget.truncated
				? "\n\n[Output truncated: pass a narrower `path` or smaller `maxDepth` to inspect a specific subtree.]"
				: "";
			return {
				content: [{ type: "text", text: `${lines.join("\n")}${truncationNote}` }],
				details: {
					method: WORKSPACE_TREE_TOOL_NAME,
					roots: targets,
					directories: totalDirs,
					files: totalFiles,
					truncated: budget.truncated,
				},
			};
		},
	};
}
