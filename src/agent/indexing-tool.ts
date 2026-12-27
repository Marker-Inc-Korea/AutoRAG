import { realpathSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, isAbsolute, join, posix, resolve, win32 } from "node:path";
import type { AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import { Type } from "typebox";
import { isGlobExclusion, matchesGlobExclusion } from "../filesystem/path-exclusions.ts";

export const MANAGE_INDEXING_TOOL_NAME = "manage_indexing";

const manageIndexingSchema = Type.Object({
	action: Type.Union([Type.Literal("status"), Type.Literal("update")], {
		description:
			"status: inspect configured search roots, excluded paths/globs, and optionally check whether specific files or folders are indexed, excluded, or outside scope. update: add/remove indexed root folders or exclude/re-include individual or batch files, folders, and globs.",
	}),
	paths: Type.Optional(
		Type.Array(Type.String(), {
			description:
				"status: optional file or folder paths to check whether each is currently indexed, excluded (with the matching rule), or outside configured search roots.",
		}),
	),
	add_roots: Type.Optional(
		Type.Array(Type.String(), {
			description: "update: existing folder paths to add to searchPaths (indexed root folders).",
		}),
	),
	remove_roots: Type.Optional(
		Type.Array(Type.String(), {
			description:
				"update: folder paths to remove from searchPaths. Non-glob exclusions that only lived under removed roots are pruned too. Cannot remove the last remaining root unless adding another in the same call.",
		}),
	),
	exclude: Type.Optional(
		Type.Array(Type.String(), {
			description:
				"update: single or batch file paths, folder paths, or glob patterns (*, ?, [) to exclude from indexing (added to excludePaths). Globs match full absolute paths, so global rules must use **/ (e.g. '**/*.log', '**/build/**') rather than bare '*.log'; folder-scoped globs use full paths (e.g. '/path/to/docs/*.tmp').",
		}),
	),
	include: Type.Optional(
		Type.Array(Type.String(), {
			description:
				"update: single or batch previously excluded file paths, folder paths, or glob patterns to re-include in indexing (removed from excludePaths). excludePaths does not support !negation: if a file is excluded by a parent folder or glob rule, remove that parent/glob rule first.",
		}),
	),
});

export interface IndexingScope {
	readonly searchPaths: readonly string[];
	readonly excludePaths: readonly string[];
}

export interface IndexingScopePatch {
	readonly addRoots?: readonly string[];
	readonly removeRoots?: readonly string[];
	readonly exclude?: readonly string[];
	readonly include?: readonly string[];
}

export type IndexingPathState = "indexed" | "excluded" | "outside_scope";

export interface IndexingPathCheck {
	readonly path: string;
	readonly state: IndexingPathState;
	readonly matchedRoot?: string;
	readonly matchedExclusion?: string;
}

export interface IndexingScopeUpdateResult {
	readonly scope: IndexingScope;
	readonly changed: boolean;
	readonly addedRoots: readonly string[];
	readonly removedRoots: readonly string[];
	readonly addedExclusions: readonly string[];
	readonly removedExclusions: readonly string[];
	readonly warnings: readonly string[];
}

export interface IndexingToolHost {
	scope(): IndexingScope;
	update(next: IndexingScope): IndexingScope;
	readonly resolveBaseDir?: () => string;
}

export interface ManageIndexingDetails {
	readonly action: "status" | "update";
	readonly scope: IndexingScope;
	readonly changed?: boolean;
	readonly addedRoots?: readonly string[];
	readonly removedRoots?: readonly string[];
	readonly addedExclusions?: readonly string[];
	readonly removedExclusions?: readonly string[];
	readonly warnings?: readonly string[];
	readonly checks?: readonly IndexingPathCheck[];
}

export interface IndexingPathOptions {
	readonly baseDir?: string;
	readonly platform?: NodeJS.Platform;
}

function expandHomePath(raw: string): string {
	const trimmed = raw.trim();
	if (trimmed === "~") return homedir();
	if (trimmed.startsWith("~/") || trimmed.startsWith("~\\")) {
		return join(homedir(), trimmed.slice(2));
	}
	return trimmed;
}

function resolveCandidatePath(raw: string, baseDir: string): string {
	const expanded = expandHomePath(raw);
	return isAbsolute(expanded) ? resolve(expanded) : resolve(baseDir, expanded);
}

function canonicalizeExclusionPath(raw: string, baseDir: string): string {
	const trimmed = raw.trim();
	if (isGlobExclusion(trimmed)) return trimmed;
	const resolved = resolveCandidatePath(trimmed, baseDir);
	try {
		return join(realpathSync(dirname(resolved)), basename(resolved));
	} catch {
		return resolved;
	}
}

function stripTrailingSeparators(path: string): string {
	let end = path.length;
	while (end > 1 && (path[end - 1] === "/" || path[end - 1] === "\\")) {
		end -= 1;
	}
	return end === path.length ? path : path.slice(0, end);
}

function comparablePath(entry: string, platform: NodeJS.Platform): string {
	const normalized = entry.normalize("NFC");
	if (isGlobExclusion(normalized)) {
		return platform === "win32" ? normalized.toLowerCase() : normalized;
	}
	const paths = platform === "win32" ? win32 : posix;
	const unified = platform === "win32" ? normalized.replaceAll("/", "\\") : normalized;
	const resolved = paths.resolve(unified);
	const trimmed = stripTrailingSeparators(resolved);
	return platform === "win32" ? trimmed.toLowerCase() : trimmed;
}

function isSameOrInsidePath(candidate: string, ancestor: string, platform: NodeJS.Platform): boolean {
	const a = comparablePath(ancestor, platform);
	const p = comparablePath(candidate, platform);
	if (p === a) return true;
	const sep = platform === "win32" ? "\\" : "/";
	return p.startsWith(a.endsWith(sep) ? a : `${a}${sep}`);
}

function findMatchingRoot(
	candidate: string,
	searchPaths: readonly string[],
	platform: NodeJS.Platform,
): string | undefined {
	let best: string | undefined;
	let bestLength = -1;
	for (const root of searchPaths) {
		if (!isSameOrInsidePath(candidate, root, platform)) continue;
		const length = comparablePath(root, platform).length;
		if (length > bestLength) {
			best = root;
			bestLength = length;
		}
	}
	return best;
}

function findMatchingExclusion(
	candidate: string,
	excludePaths: readonly string[],
	platform: NodeJS.Platform,
): string | undefined {
	let bestPathRule: string | undefined;
	let bestLength = -1;
	for (const entry of excludePaths) {
		if (isGlobExclusion(entry)) continue;
		if (!isSameOrInsidePath(candidate, entry, platform)) continue;
		const length = comparablePath(entry, platform).length;
		if (length > bestLength) {
			bestPathRule = entry;
			bestLength = length;
		}
	}
	if (bestPathRule !== undefined) return bestPathRule;

	const normalizedCandidate = comparablePath(candidate, platform);
	for (const entry of excludePaths) {
		if (!isGlobExclusion(entry)) continue;
		const normalizedGlob = comparablePath(entry, platform);
		if (matchesGlobExclusion(normalizedCandidate, normalizedGlob)) return entry;
	}
	return undefined;
}

function sameStringList(a: readonly string[], b: readonly string[]): boolean {
	return a.length === b.length && a.every((value, index) => value === b[index]);
}

export function inspectIndexingPaths(
	scope: IndexingScope,
	paths: readonly string[],
	options: IndexingPathOptions = {},
): readonly IndexingPathCheck[] {
	const baseDir = options.baseDir ?? process.cwd();
	const platform = options.platform ?? process.platform;
	const checks: IndexingPathCheck[] = [];
	for (const raw of paths) {
		const trimmed = raw.trim();
		if (trimmed.length === 0) continue;
		const resolved = canonicalizeExclusionPath(trimmed, baseDir);
		const matchedRoot = findMatchingRoot(resolved, scope.searchPaths, platform);
		if (matchedRoot === undefined) {
			checks.push({ path: resolved, state: "outside_scope" });
			continue;
		}
		const matchedExclusion = findMatchingExclusion(resolved, scope.excludePaths, platform);
		if (matchedExclusion !== undefined) {
			checks.push({ path: resolved, state: "excluded", matchedRoot, matchedExclusion });
			continue;
		}
		checks.push({ path: resolved, state: "indexed", matchedRoot });
	}
	return checks;
}

export function applyIndexingScopePatch(
	current: IndexingScope,
	patch: IndexingScopePatch,
	options: IndexingPathOptions = {},
): IndexingScopeUpdateResult {
	const baseDir = options.baseDir ?? process.cwd();
	const platform = options.platform ?? process.platform;
	let searchPaths = [...current.searchPaths];
	let excludePaths = [...current.excludePaths];
	const addedRoots: string[] = [];
	const removedRoots: string[] = [];
	const addedExclusions: string[] = [];
	const removedExclusions: string[] = [];
	const warnings: string[] = [];

	const rootsToRemove = patch.removeRoots ?? [];
	for (const raw of rootsToRemove) {
		const trimmed = raw.trim();
		if (trimmed.length === 0) continue;
		const resolved = resolveCandidatePath(trimmed, baseDir);
		let canonical = resolved;
		try {
			canonical = realpathSync(resolved);
		} catch {
			canonical = resolved;
		}
		const targetKeys = new Set([comparablePath(resolved, platform), comparablePath(canonical, platform)]);
		const index = searchPaths.findIndex((root) => targetKeys.has(comparablePath(root, platform)));
		if (index === -1) {
			warnings.push(`'${resolved}' is not currently in searchPaths.`);
			continue;
		}
		const [removed] = searchPaths.splice(index, 1);
		if (removed !== undefined) removedRoots.push(removed);
	}

	const rootsToAdd = patch.addRoots ?? [];
	for (const raw of rootsToAdd) {
		const trimmed = raw.trim();
		if (trimmed.length === 0) continue;
		const resolved = resolveCandidatePath(trimmed, baseDir);
		let canonical: string;
		try {
			canonical = realpathSync(resolved);
		} catch {
			warnings.push(`'${resolved}' was not added: path does not exist on disk.`);
			continue;
		}
		let isDirectory = false;
		try {
			isDirectory = statSync(canonical).isDirectory();
		} catch {
			isDirectory = false;
		}
		if (!isDirectory) {
			warnings.push(`'${canonical}' was not added: searchPaths entries must be folders, not files.`);
			continue;
		}
		const canonicalKey = comparablePath(canonical, platform);
		if (searchPaths.some((root) => comparablePath(root, platform) === canonicalKey)) {
			warnings.push(`'${canonical}' is already a search root.`);
			continue;
		}
		const coveringRoot = findMatchingRoot(canonical, searchPaths, platform);
		if (coveringRoot !== undefined) {
			warnings.push(`'${canonical}' is already inside search root '${coveringRoot}'.`);
			continue;
		}
		searchPaths = [...searchPaths.filter((root) => !isSameOrInsidePath(root, canonical, platform)), canonical];
		addedRoots.push(canonical);
	}

	if (searchPaths.length === 0) {
		throw new Error("cannot remove the last search root; keep at least one root or pass add_roots in the same call");
	}

	if (removedRoots.length > 0) {
		excludePaths = excludePaths.filter(
			(excluded) =>
				isGlobExclusion(excluded) || searchPaths.some((root) => isSameOrInsidePath(excluded, root, platform)),
		);
	}

	const toInclude = patch.include ?? [];
	for (const raw of toInclude) {
		const trimmed = raw.trim();
		if (trimmed.length === 0) continue;
		const normalized = canonicalizeExclusionPath(trimmed, baseDir);
		const normalizedKey = comparablePath(normalized, platform);
		const rawKey = comparablePath(trimmed, platform);
		const matchIndex = excludePaths.findIndex((entry) => {
			const entryKey = comparablePath(entry, platform);
			return entryKey === normalizedKey || entryKey === rawKey;
		});
		if (matchIndex !== -1) {
			const [removed] = excludePaths.splice(matchIndex, 1);
			if (removed !== undefined) removedExclusions.push(removed);
			continue;
		}
		if (!isGlobExclusion(trimmed)) {
			const coveringExclusion = findMatchingExclusion(normalized, excludePaths, platform);
			if (coveringExclusion !== undefined) {
				warnings.push(
					`'${normalized}' is not listed directly in excludePaths; it is excluded by '${coveringExclusion}'. Include '${coveringExclusion}' to re-enable it.`,
				);
				continue;
			}
			const coveringRoot = findMatchingRoot(normalized, searchPaths, platform);
			if (coveringRoot === undefined) {
				warnings.push(`'${normalized}' is outside configured searchPaths; use add_roots to add its folder.`);
				continue;
			}
		}
		warnings.push(`'${normalized}' is not currently excluded.`);
	}

	const toExclude = patch.exclude ?? [];
	for (const raw of toExclude) {
		const trimmed = raw.trim();
		if (trimmed.length === 0) continue;
		const normalized = canonicalizeExclusionPath(trimmed, baseDir);
		const normalizedKey = comparablePath(normalized, platform);
		if (excludePaths.some((entry) => comparablePath(entry, platform) === normalizedKey)) {
			warnings.push(`'${normalized}' is already excluded.`);
			continue;
		}
		if (isGlobExclusion(normalized) && !normalized.includes("/") && !normalized.includes("\\")) {
			warnings.push(
				`Note: '${normalized}' has no path separator and will not match absolute paths; use '**/${normalized}' to match anywhere.`,
			);
		}
		if (!isGlobExclusion(normalized) && findMatchingRoot(normalized, searchPaths, platform) === undefined) {
			warnings.push(`Note: '${normalized}' is outside configured searchPaths, but was added to excludePaths.`);
		}
		excludePaths.push(normalized);
		addedExclusions.push(normalized);
	}

	const changed =
		!sameStringList(searchPaths, current.searchPaths) || !sameStringList(excludePaths, current.excludePaths);

	return {
		scope: { searchPaths, excludePaths },
		changed,
		addedRoots,
		removedRoots,
		addedExclusions,
		removedExclusions,
		warnings,
	};
}

function formatStatusText(scope: IndexingScope, checks: readonly IndexingPathCheck[] | undefined): string {
	const lines: string[] = [
		`Search roots (${scope.searchPaths.length}):`,
		...(scope.searchPaths.length === 0 ? ["- (none)"] : scope.searchPaths.map((root) => `- ${root}`)),
		`Excluded paths/globs (${scope.excludePaths.length}):`,
		...(scope.excludePaths.length === 0 ? ["- (none)"] : scope.excludePaths.map((entry) => `- ${entry}`)),
	];
	if (checks !== undefined && checks.length > 0) {
		lines.push("Path status:");
		for (const check of checks) {
			if (check.state === "indexed") {
				lines.push(`- ${check.path}: indexed (under ${check.matchedRoot})`);
			} else if (check.state === "excluded") {
				lines.push(`- ${check.path}: excluded (matched ${check.matchedExclusion})`);
			} else {
				lines.push(`- ${check.path}: outside_scope`);
			}
		}
	}
	return lines.join("\n");
}

function formatUpdateText(result: IndexingScopeUpdateResult): string {
	const lines: string[] = [];
	if (result.changed) {
		lines.push(
			"Saved indexing scope changes. Run `autorag refresh` (or wait for the next refresh) to update the index.",
		);
	} else {
		lines.push("No indexing scope changes were applied.");
	}
	if (result.addedRoots.length > 0) lines.push(`Added search roots: ${result.addedRoots.join(", ")}`);
	if (result.removedRoots.length > 0) lines.push(`Removed search roots: ${result.removedRoots.join(", ")}`);
	if (result.addedExclusions.length > 0) lines.push(`Excluded: ${result.addedExclusions.join(", ")}`);
	if (result.removedExclusions.length > 0) lines.push(`Re-included: ${result.removedExclusions.join(", ")}`);
	if (result.warnings.length > 0) {
		lines.push("Warnings:");
		for (const warning of result.warnings) lines.push(`- ${warning}`);
	}
	lines.push(formatStatusText(result.scope, undefined));
	return lines.join("\n");
}

function textResult(value: string, details: ManageIndexingDetails): AgentToolResult<ManageIndexingDetails> {
	return { content: [{ type: "text", text: value }], details };
}

export function createManageIndexingTool(
	host: IndexingToolHost,
): AgentTool<typeof manageIndexingSchema, ManageIndexingDetails> {
	return {
		name: MANAGE_INDEXING_TOOL_NAME,
		label: "Manage Indexing Scope",
		description:
			"Inspect or manage what AutoRAG indexes: view configured search root folders (`searchPaths`) and excluded files/folders/globs (`excludePaths`), check whether specific paths are indexed/excluded/outside_scope, add or remove search roots, and exclude or re-include individual or batch files, folders, and glob patterns. Globs match full absolute paths (use `**/*.ext` or `**/dir/**` for global rules, not bare `*.ext`), `excludePaths` has no `!negation` overrides (to include a child under an excluded parent folder, remove the parent exclusion first), and changes apply to the index on the next `autorag refresh`. Never modify indexing scope without being asked.",
		parameters: manageIndexingSchema,
		async execute(_toolCallId, params): Promise<AgentToolResult<ManageIndexingDetails>> {
			const baseDir = host.resolveBaseDir?.() ?? process.cwd();
			const current = host.scope();
			if (params.action === "status") {
				const checks =
					params.paths !== undefined && params.paths.length > 0
						? inspectIndexingPaths(current, params.paths, { baseDir })
						: undefined;
				return textResult(formatStatusText(current, checks), {
					action: "status",
					scope: current,
					...(checks === undefined ? {} : { checks }),
				});
			}

			const hasAnyInput =
				(params.add_roots?.length ?? 0) > 0 ||
				(params.remove_roots?.length ?? 0) > 0 ||
				(params.exclude?.length ?? 0) > 0 ||
				(params.include?.length ?? 0) > 0;
			if (!hasAnyInput) {
				throw new Error(
					"manage_indexing update requires at least one of add_roots, remove_roots, exclude, or include",
				);
			}

			const outcome = applyIndexingScopePatch(
				current,
				{
					...(params.add_roots === undefined ? {} : { addRoots: params.add_roots }),
					...(params.remove_roots === undefined ? {} : { removeRoots: params.remove_roots }),
					...(params.exclude === undefined ? {} : { exclude: params.exclude }),
					...(params.include === undefined ? {} : { include: params.include }),
				},
				{ baseDir },
			);

			const persistedScope = outcome.changed ? host.update(outcome.scope) : current;
			const finalResult: IndexingScopeUpdateResult = {
				...outcome,
				scope: persistedScope,
			};
			return textResult(formatUpdateText(finalResult), {
				action: "update",
				scope: persistedScope,
				changed: finalResult.changed,
				addedRoots: finalResult.addedRoots,
				removedRoots: finalResult.removedRoots,
				addedExclusions: finalResult.addedExclusions,
				removedExclusions: finalResult.removedExclusions,
				warnings: finalResult.warnings,
			});
		},
	};
}
