import { mkdirSync, mkdtempSync, rmSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Api, Model } from "@earendil-works/pi-ai";
import type { ExtensionAPI, ToolDefinition } from "@earendil-works/pi-coding-agent";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { EvidenceLedger } from "../../src/agent/evidence-ledger.ts";
import { createLightFindSearchTool } from "../../src/agent/lightfind-search-tool.ts";
import { createParsedMirrorToolsExtension } from "../../src/agent/parsed-mirror-tools.ts";
import { createSearchMinSyncDocumentsTool } from "../../src/agent/search-minsync-tool.ts";
import { buildSystemPrompt } from "../../src/agent/system-prompt.ts";
import {
	createInspectDocumentVersionsTool,
	INSPECT_DOCUMENT_VERSIONS_TOOL_NAME,
} from "../../src/agent/version-history-tool.ts";
import { saveWorkspaceVersionFamilies, WorkspaceVersionFamilyCache } from "../../src/dupey/index.ts";

function fakeModel(): Model<Api> {
	return {
		id: "test-model",
		name: "test-model",
		api: "anthropic-messages",
		provider: "anthropic",
		baseUrl: "https://example.invalid",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 128_000,
		maxTokens: 4_096,
	};
}

describe("Agent dupey version awareness", () => {
	let root: string;
	let docs: string;
	let draftPath: string;
	let finalPath: string;
	let cache: WorkspaceVersionFamilyCache;

	beforeEach(() => {
		root = mkdtempSync(join(tmpdir(), "agent-dupey-aware-"));
		docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		draftPath = join(docs, "Contract_v1_draft.txt");
		finalPath = join(docs, "Contract_v2_final.txt");
		writeFileSync(draftPath, "Vendor Contract\nPenalty cap: $50,000\nPayment terms: Net 60\n");
		writeFileSync(finalPath, "Vendor Contract\nPenalty cap: $120,000\nPayment terms: Net 30\n");
		const t1 = new Date("2026-11-01T00:00:00Z");
		const t2 = new Date("2026-12-01T00:00:00Z");
		utimesSync(draftPath, t1, t1);
		utimesSync(finalPath, t2, t2);
		saveWorkspaceVersionFamilies(root, {
			version: 2,
			scannedAt: "2026-12-17T00:00:00.000Z",
			locations: [docs],
			families: [{ head: finalPath, members: [{ path: draftPath, relation: "near" }] }],
		});
		cache = new WorkspaceVersionFamilyCache(root);
	});

	afterEach(() => {
		rmSync(root, { recursive: true, force: true });
	});

	it("inspect_document_versions reports latest candidate and line-level diffs across revisions", async () => {
		const tool = createInspectDocumentVersionsTool({ workspaceRoot: root, versionFamilyCache: cache });
		const res = await tool.execute("c1", { path: draftPath }, undefined, undefined);
		const text = res.content[0]?.type === "text" ? res.content[0].text : "";
		expect(text).toContain("OLDER/DUPLICATE (near)");
		expect(text).toContain(finalPath);
		expect(text).toContain("-Penalty cap: $50,000");
		expect(text).toContain("+Penalty cap: $120,000");
		expect(text).toContain("+Payment terms: Net 30");
	});

	it("inspect_document_versions supports direct compareTo diffing without cache", async () => {
		const otherA = join(docs, "NoteA.txt");
		const otherB = join(docs, "NoteB.txt");
		writeFileSync(otherA, "Alpha\nFee: 3%\n");
		writeFileSync(otherB, "Alpha\nFee: 5%\n");
		const tool = createInspectDocumentVersionsTool({ workspaceRoot: root, versionFamilyCache: cache });
		const res = await tool.execute("c2", { path: otherA, compareTo: otherB }, undefined, undefined);
		const text = res.content[0]?.type === "text" ? res.content[0].text : "";
		expect(text).toContain("changed (+1 / -1 lines)");
		expect(text).toContain("-Fee: 3%");
		expect(text).toContain("+Fee: 5%");
	});

	it("annotates read, semantic_search_local_docs, lightfind_search, and prefetched baseline with latest version", async () => {
		const registered = new Map<string, ToolDefinition>();
		const ext = createParsedMirrorToolsExtension({
			workspaceRoot: root,
			searchPaths: [docs],
			ledger: new EvidenceLedger(),
			versionBadge: (p) => cache.formatBadge(p),
		});
		ext({ registerTool: (def: ToolDefinition) => registered.set(def.name, def) } as unknown as ExtensionAPI);
		const readTool = registered.get("read")!;
		const readRes = await readTool.execute("r1", { path: draftPath }, undefined, undefined, { cwd: root } as never);
		const readText = readRes.content[0]?.type === "text" ? readRes.content[0].text : "";
		expect(readText).toContain("older version (near) — newer latest candidate:");
		expect(readText).toContain(finalPath);

		const minSyncTool = createSearchMinSyncDocumentsTool(
			() =>
				({
					retrieve: async () => [
						{ id: "1", source: draftPath, content: "Penalty cap: $50,000", score: 0.9, metadata: {} },
					],
				}) as never,
			(s) => s,
			new EvidenceLedger(),
			{ versionBadge: (p) => cache.formatBadge(p) },
		);
		const msRes = await minSyncTool.execute("m1", { query: "penalty cap" }, undefined, undefined);
		const msText = msRes.content[0]?.type === "text" ? msRes.content[0].text : "";
		expect(msText).toContain("newer latest candidate:");
		expect(msText).toContain(finalPath);

		const lfTool = createLightFindSearchTool(
			{
				searchLightfind: async () => ({
					ok: true,
					backend: "lightfind",
					results: [
						{ path: draftPath, name: "Contract_v1_draft.txt", type: "file", size: 50, dateModified: undefined },
					],
				}),
			},
			{ versionBadge: (p) => cache.formatBadge(p) },
		);
		const lfRes = await lfTool.execute("l1", { query: "Contract" }, undefined, undefined);
		const lfText = lfRes.content[0]?.type === "text" ? lfRes.content[0].text : "";
		expect(lfText).toContain("newer latest candidate:");
		expect(lfText).toContain(finalPath);

		const agent = new AutoRAGAgent({
			model: fakeModel(),
			searchPaths: [docs],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { autoInstall: false },
			lightfind: false,
		});
		const internals = agent as unknown as {
			minSyncMethod: unknown;
			prefetchInitialRetrievalContext: (
				query: string,
				searchQueries: readonly string[],
				options: Record<string, unknown>,
			) => Promise<string>;
		};
		internals.minSyncMethod = {
			isReady: () => true,
			isBinaryMissing: () => false,
			retrieve: async () => [
				{ id: "1", source: draftPath, content: "Penalty cap: $50,000", score: 0.9, metadata: {} },
			],
		};
		const baseline = await internals.prefetchInitialRetrievalContext("penalty cap", ["penalty cap"], {});
		expect(baseline).toContain("older version (near) — newer latest candidate:");
		expect(baseline).toContain(finalPath);

		const prompt = buildSystemPrompt({
			toolNames: ["read", "grep", INSPECT_DOCUMENT_VERSIONS_TOOL_NAME],
		});
		expect(prompt).toContain("inspect_document_versions");
		expect(prompt).toContain("newer latest candidate");
		expect(prompt).toContain("heuristic hints");
	});
});
