import { resolve } from "node:path";
import type { AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import { Type } from "typebox";
import {
	buildVersionHistory,
	compareDocumentVersions,
	type DocumentVersionDiff,
	type VersionHistoryInputMember,
	type VersionHistoryResult,
} from "../dupey/version-diff.ts";
import type { VersionFamilyLookup, WorkspaceVersionFamilyCache } from "../dupey/version-family-index.ts";

export const INSPECT_DOCUMENT_VERSIONS_TOOL_NAME = "inspect_document_versions";

const MAX_RENDERED_DIFF_LINES = 60;

export interface InspectDocumentVersionsDetails {
	readonly path: string;
	readonly compareTo?: string;
	readonly lookup?: VersionFamilyLookup;
	readonly history?: VersionHistoryResult;
	readonly pairDiff?: DocumentVersionDiff;
	readonly scannedOnDemand?: boolean;
}

export interface InspectDocumentVersionsProvider {
	readonly workspaceRoot: string;
	readonly versionFamilyCache: WorkspaceVersionFamilyCache;
	readonly scanParentFolderOnDemand?: (absPath: string) => Promise<VersionFamilyLookup | undefined>;
}

const inspectDocumentVersionsSchema = Type.Object({
	path: Type.String({
		description: "Path to a local document to inspect for other versions, latest candidate, and revision diffs.",
	}),
	compareTo: Type.Optional(
		Type.String({
			description:
				"Optional path to a second file to diff directly against `path` (treats `path` as the previous version and `compareTo` as the newer version).",
		}),
	),
	includeDiff: Type.Optional(
		Type.Boolean({
			description: "Include line-level diff summaries and hunks between consecutive versions. Defaults to true.",
		}),
	),
});

function formatIsoTime(mtimeMs: number): string {
	return mtimeMs > 0 ? new Date(mtimeMs).toISOString() : "unknown";
}

function renderDiffBlock(diff: DocumentVersionDiff, lineBudget: { remaining: number }): string[] {
	const lines: string[] = [];
	if (diff.status === "identical") {
		lines.push("    diff: identical text content");
		return lines;
	}
	if (diff.status === "unsupported" || diff.status === "error") {
		lines.push(`    diff: ${diff.status}${diff.error ? ` (${diff.error})` : ""}`);
		return lines;
	}
	lines.push(`    diff: changed (+${diff.summary.addedCount} / -${diff.summary.removedCount} lines)`);
	if (diff.summary.addedHighlights.length > 0) {
		lines.push(`    added highlights: ${diff.summary.addedHighlights.join(" | ")}`);
	}
	if (diff.summary.removedHighlights.length > 0) {
		lines.push(`    removed highlights: ${diff.summary.removedHighlights.join(" | ")}`);
	}
	for (const hunk of diff.hunks) {
		if (lineBudget.remaining <= 0) {
			lines.push("    … additional diff hunks omitted to stay compact.");
			break;
		}
		lines.push(`    @@ -${hunk.previousStart},${hunk.previousCount} +${hunk.currentStart},${hunk.currentCount} @@`);
		for (const line of hunk.lines) {
			if (lineBudget.remaining <= 0) break;
			const prefix = line.kind === "added" ? "+" : line.kind === "removed" ? "-" : " ";
			lines.push(`    ${prefix}${line.text}`);
			lineBudget.remaining -= 1;
		}
	}
	return lines;
}

export function createInspectDocumentVersionsTool(
	provider: InspectDocumentVersionsProvider,
): AgentTool<typeof inspectDocumentVersionsSchema, InspectDocumentVersionsDetails> {
	return {
		name: INSPECT_DOCUMENT_VERSIONS_TOOL_NAME,
		label: "Inspect Document Versions",
		description:
			"Inspect a file's dupey version family (latest candidate, older/duplicate copies, timestamps) and compute line-level diffs between consecutive versions or two specified files. Uses the cached workspace index first and automatically runs a fast parent-folder-only JIT scan on cache miss. Read-only.",
		parameters: inspectDocumentVersionsSchema,
		async execute(_toolCallId, params): Promise<AgentToolResult<InspectDocumentVersionsDetails>> {
			const absPath = resolve(provider.workspaceRoot, params.path);
			const includeDiff = params.includeDiff !== false;

			if (params.compareTo !== undefined && params.compareTo.trim().length > 0) {
				const absCompareTo = resolve(provider.workspaceRoot, params.compareTo);
				const pairDiff = await compareDocumentVersions(absPath, absCompareTo);
				const budget = { remaining: MAX_RENDERED_DIFF_LINES };
				const lines = [`Version diff: ${absPath} -> ${absCompareTo}`, ...renderDiffBlock(pairDiff, budget)];
				return {
					content: [{ type: "text", text: lines.join("\n") }],
					details: { path: absPath, compareTo: absCompareTo, pairDiff },
				};
			}

			let lookup = provider.versionFamilyCache.lookup(absPath);
			let scannedOnDemand = false;
			if (lookup === undefined && provider.scanParentFolderOnDemand !== undefined) {
				try {
					const onDemand = await provider.scanParentFolderOnDemand(absPath);
					if (onDemand !== undefined) {
						lookup = onDemand;
						scannedOnDemand = true;
					}
				} catch {}
			}
			if (lookup === undefined) {
				return {
					content: [
						{
							type: "text",
							text: `No version family found for ${absPath} in the workspace cache or its parent folder. Pass \`compareTo\` to diff directly against another specific file, or pass a specific subfolder to \`scan_duplicate_documents\` via \`path\`.`,
						},
					],
					details: { path: absPath },
				};
			}

			const sourceLabel = scannedOnDemand
				? ", scanned parent folder on demand"
				: lookup.scannedAt
					? `, cached ${lookup.scannedAt}`
					: "";
			const lines: string[] = [
				`Version family for ${absPath} (${lookup.familySize} live files${sourceLabel}):`,
				lookup.isLatest
					? `  status: THIS FILE IS THE LATEST CANDIDATE (${lookup.head})`
					: lookup.editedAfterHead
						? `  status: cached latest is ${lookup.head}, but ${absPath} has a newer modification timestamp — verify both`
						: `  status: OLDER/DUPLICATE (${lookup.relation}) — newer latest candidate is ${lookup.head}`,
			];

			if (!includeDiff) {
				for (const other of lookup.others) {
					lines.push(`  - [${other.relation}] ${other.path}`);
				}
				return {
					content: [{ type: "text", text: lines.join("\n") }],
					details: { path: absPath, lookup, ...(scannedOnDemand ? { scannedOnDemand: true } : {}) },
				};
			}

			const members: VersionHistoryInputMember[] = [
				{ path: lookup.path, relation: lookup.relation },
				...lookup.others.map((other) => ({ path: other.path, relation: other.relation })),
			];
			const history = await buildVersionHistory(members);
			const budget = { remaining: MAX_RENDERED_DIFF_LINES };
			lines.push("", "Timeline (newest -> oldest):");
			for (const entry of history.versions) {
				const marker = entry.isLatest ? "LATEST" : entry.relation;
				lines.push(`  - [${marker}] ${entry.path} (mtime: ${formatIsoTime(entry.mtimeMs)})`);
				if (entry.diff !== null) {
					lines.push(...renderDiffBlock(entry.diff, budget));
				}
			}

			return {
				content: [{ type: "text", text: lines.join("\n") }],
				details: { path: absPath, lookup, history, ...(scannedOnDemand ? { scannedOnDemand: true } : {}) },
			};
		},
	};
}
