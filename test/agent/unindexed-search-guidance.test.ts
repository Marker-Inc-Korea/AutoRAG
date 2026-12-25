import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LIGHTFIND_SEARCH_TOOL_NAME } from "../../src/agent/lightfind-search-tool.ts";
import { createSearchAllDocumentsTool, type SearchAllDocumentsProvider } from "../../src/agent/search-all-tool.ts";
import { createSearchMinSyncDocumentsTool, LocalIndexNotReadyError } from "../../src/agent/search-minsync-tool.ts";
import type { MinSyncVectorMethod } from "../../src/minsync/method.ts";
import { minSyncDocumentPath, minSyncWorkspaceRoot } from "../../src/minsync/paths.ts";
import { writeParsedRefreshReadiness } from "../../src/mirror/paths.ts";
import { inspectLocalIndexReadiness } from "../../src/mirror/readiness.ts";

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
	const dir = mkdtempSync(join(tmpdir(), prefix));
	tempDirs.push(dir);
	return dir;
}

afterEach(() => {
	while (tempDirs.length > 0) {
		const dir = tempDirs.pop()!;
		rmSync(dir, { recursive: true, force: true });
	}
});

function textOf(result: { content: readonly { type: string; text?: string }[] }): string {
	return result.content
		.filter((item): item is { type: "text"; text: string } => item.type === "text" && typeof item.text === "string")
		.map((item) => item.text)
		.join("\n");
}

describe("inspectLocalIndexReadiness", () => {
	it("reports empty when no mirrors and no minsync cursor/txn exist", () => {
		const ws = makeTempDir("autorag-readiness-empty-");
		expect(inspectLocalIndexReadiness(ws, minSyncWorkspaceRoot(ws))).toBe("empty");
	});

	it("reports partial when mirrors exist without full refresh readiness or minsync cursor", () => {
		const ws = makeTempDir("autorag-readiness-partial-");
		const msRoot = minSyncWorkspaceRoot(ws);
		const mirror = minSyncDocumentPath(msRoot, "/docs/a.pdf");
		mkdirSync(join(mirror, ".."), { recursive: true });
		writeFileSync(mirror, "parsed content\n", "utf8");
		expect(inspectLocalIndexReadiness(ws, msRoot)).toBe("partial");
	});

	it("reports ready once parsed refresh readiness and minsync cursor.json both exist", () => {
		const ws = makeTempDir("autorag-readiness-ready-");
		const msRoot = minSyncWorkspaceRoot(ws);
		const mirror = minSyncDocumentPath(msRoot, "/docs/a.pdf");
		mkdirSync(join(mirror, ".."), { recursive: true });
		writeFileSync(mirror, "parsed content\n", "utf8");
		mkdirSync(join(msRoot, ".minsync"), { recursive: true });
		writeFileSync(join(msRoot, ".minsync", "cursor.json"), "{}", "utf8");
		writeParsedRefreshReadiness(ws);
		expect(inspectLocalIndexReadiness(ws, msRoot)).toBe("ready");
	});
});

describe("semantic_search_local_docs unindexed failure guidance", () => {
	it("fails with LocalIndexNotReadyError guiding to grep and filename_search when local index is empty", async () => {
		const retrieve = vi.fn();
		const tool = createSearchMinSyncDocumentsTool(
			() => ({ retrieve }) as unknown as MinSyncVectorMethod,
			(scope) => scope,
			undefined,
			{ localIndexReadiness: () => "empty" },
		);

		const err = await tool.execute("c1", { query: "refund policy" }).catch((caught: unknown) => caught);
		expect(err).toBeInstanceOf(LocalIndexNotReadyError);
		expect((err as LocalIndexNotReadyError).code).toBe("local-index-not-ready");
		expect((err as Error).message).toContain("grep");
		expect((err as Error).message).toContain(LIGHTFIND_SEARCH_TOOL_NAME);
		expect(retrieve).not.toHaveBeenCalled();
	});

	it("converts minsync not-synced / sync-in-progress failures into LocalIndexNotReadyError", async () => {
		const tool = createSearchMinSyncDocumentsTool(
			() =>
				({
					retrieve: async () => {
						throw new Error("minsync query failed: workspace has never synced");
					},
				}) as unknown as MinSyncVectorMethod,
		);

		const err = await tool.execute("c2", { query: "budget" }).catch((caught: unknown) => caught);
		expect(err).toBeInstanceOf(LocalIndexNotReadyError);
		expect((err as Error).message).toContain("grep");
		expect((err as Error).message).toContain(LIGHTFIND_SEARCH_TOOL_NAME);
	});

	it("appends partial-coverage guidance when local index is still building", async () => {
		const tool = createSearchMinSyncDocumentsTool(
			() =>
				({
					retrieve: async () => [
						{
							id: "1",
							source: "/docs/a.pdf",
							content: "partial hit",
							score: 0.9,
							metadata: { method: "minsync" },
						},
					],
				}) as unknown as MinSyncVectorMethod,
			(scope) => scope,
			undefined,
			{ localIndexReadiness: () => "partial" },
		);

		const out = await tool.execute("c3", { query: "partial" });
		const text = textOf(out);
		expect(text).toContain("partial hit");
		expect(text).toContain("grep");
		expect(text).toContain(LIGHTFIND_SEARCH_TOOL_NAME);
	});
});

describe("search_all_documents unindexed failure guidance", () => {
	it("surfaces local-index-not-ready failure and guides to grep and filename_search when empty with zero hits", async () => {
		const provider: SearchAllDocumentsProvider = {
			searchAllDocuments: async () => ({
				results: [],
				diagnostics: [
					{ code: "retrieval-method-failed", severity: "warning", source: "minsync", message: "never synced" },
				],
			}),
		};
		const tool = createSearchAllDocumentsTool(provider, undefined, {
			localIndexReadiness: () => "empty",
		});

		const out = await tool.execute("s1", { query: "contract penalty" });
		const text = textOf(out);
		expect(out.details.localIndexStatus).toBe("empty");
		expect(out.details.diagnostics.some((d) => d.code === "local-index-not-ready")).toBe(true);
		expect(text).toContain("grep");
		expect(text).toContain(LIGHTFIND_SEARCH_TOOL_NAME);
	});

	it("preserves datasource hits while warning that local index is empty and suggesting grep + filename_search", async () => {
		const provider: SearchAllDocumentsProvider = {
			searchAllDocuments: async () => ({
				results: [
					{
						id: "m1",
						source: "/mailcrawl/default/1",
						content: "mail hit",
						score: 0.85,
						metadata: { method: "mail" },
					},
				],
				diagnostics: [],
			}),
		};
		const tool = createSearchAllDocumentsTool(provider, undefined, {
			localIndexReadiness: () => "empty",
		});

		const out = await tool.execute("s2", { query: "invoice" });
		const text = textOf(out);
		expect(out.details.resultCount).toBe(1);
		expect(out.details.localIndexStatus).toBe("empty");
		expect(text).toContain("mail hit");
		expect(text).toContain("grep");
		expect(text).toContain(LIGHTFIND_SEARCH_TOOL_NAME);
	});
});
