import { mkdirSync, mkdtempSync, rmSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Model } from "@earendil-works/pi-ai";
import { afterEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { createScanDuplicateDocumentsTool, SCAN_DUPLICATE_DOCUMENTS_TOOL_NAME } from "../../src/agent/dupey-tool.ts";
import {
	createInspectDocumentVersionsTool,
	INSPECT_DOCUMENT_VERSIONS_TOOL_NAME,
} from "../../src/agent/version-history-tool.ts";
import {
	saveWorkspaceVersionFamilies,
	VERSION_FAMILY_CACHE_VERSION,
	WorkspaceVersionFamilyCache,
} from "../../src/dupey/version-family-index.ts";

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

function fakeModel(): Model<"openai-completions"> {
	return {
		id: "test-model",
		name: "test-model",
		api: "openai-completions",
		provider: "openai",
		baseUrl: "http://127.0.0.1:0/v1",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 128_000,
		maxTokens: 4_096,
	};
}

function textOf(result: { content: readonly { type: string; text?: string }[] }): string {
	return result.content
		.filter((item): item is { type: "text"; text: string } => item.type === "text" && typeof item.text === "string")
		.map((item) => item.text)
		.join("\n");
}

function getAgentTool(
	agent: AutoRAGAgent,
	name: string,
): {
	execute(
		id: string,
		params: Record<string, unknown>,
	): Promise<{
		content: readonly { type: string; text?: string }[];
		details?: Record<string, unknown>;
	}>;
} {
	const internals = agent as unknown as {
		innerAgent: {
			state: {
				tools: Array<{
					name: string;
					execute(
						id: string,
						params: Record<string, unknown>,
					): Promise<{
						content: readonly { type: string; text?: string }[];
						details?: Record<string, unknown>;
					}>;
				}>;
			};
		};
	};
	const found = internals.innerAgent.state.tools.find((t) => t.name === name);
	if (found === undefined) throw new Error(`Tool ${name} was not registered`);
	return found;
}

describe("scan_duplicate_documents scoped JIT and global scan block", () => {
	it("exposes optional path parameter and forwards it to provider", async () => {
		const seen: Array<{ readonly path?: string } | undefined> = [];
		const tool = createScanDuplicateDocumentsTool({
			async scanDuplicateDocuments(options) {
				seen.push(options);
				return { scans: [], familyCount: 0, exactDuplicateCount: 0, source: "scoped-jit" };
			},
		});
		expect(Object.keys(tool.parameters.properties ?? {})).toContain("path");
		await tool.execute("c1", { path: "/docs/contracts" });
		expect(seen).toEqual([{ path: "/docs/contracts" }]);
	});

	it("blocks agent-triggered global dupey scan when path is omitted and no workspace cache exists", async () => {
		const root = makeTempDir("autorag-dupey-block-global-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		writeFileSync(join(docs, "a.txt"), "hello world duplicate text\n");
		writeFileSync(join(docs, "b.txt"), "hello world duplicate text\n");

		const agent = new AutoRAGAgent({
			model: fakeModel(),
			searchPaths: [docs],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { autoInstall: false },
			lightfind: false,
			dupey: { executable: "/nonexistent/dupey-must-not-run" },
		});

		const tool = getAgentTool(agent, SCAN_DUPLICATE_DOCUMENTS_TOOL_NAME);
		const res = await tool.execute("g1", {});
		expect(res.details?.globalScanBlocked).toBe(true);
		expect(res.details?.familyCount).toBe(0);
		expect(textOf(res)).toContain("path");
	});

	it("returns cached workspace families without running dupey when path is omitted and cache exists", async () => {
		const root = makeTempDir("autorag-dupey-cache-hit-");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		const latest = join(docs, "contract_v2.txt");
		const older = join(docs, "contract_v1.txt");
		writeFileSync(older, "v1\n");
		writeFileSync(latest, "v2\n");

		saveWorkspaceVersionFamilies(root, {
			version: VERSION_FAMILY_CACHE_VERSION,
			scannedAt: "2026-12-23T00:00:00.000Z",
			locations: [docs],
			families: [{ head: latest, members: [{ path: older, relation: "near" }] }],
		});

		const agent = new AutoRAGAgent({
			model: fakeModel(),
			searchPaths: [docs],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { autoInstall: false },
			lightfind: false,
			dupey: { executable: "/nonexistent/dupey-must-not-run" },
		});

		const tool = getAgentTool(agent, SCAN_DUPLICATE_DOCUMENTS_TOOL_NAME);
		const res = await tool.execute("cache1", {});
		expect(res.details?.source).toBe("cache");
		expect(res.details?.familyCount).toBe(1);
		expect(textOf(res)).toContain(latest);
		expect(textOf(res)).toContain(older);
	});

	it("runs scoped JIT dupey on a specific subfolder and blocks paths outside searchPaths", async () => {
		const root = makeTempDir("autorag-dupey-scoped-");
		const docs = join(root, "docs");
		const contracts = join(docs, "contracts");
		const outside = makeTempDir("autorag-dupey-outside-");
		mkdirSync(contracts, { recursive: true });
		const body =
			"Master Services Agreement.\nSection 1: Payment terms are net 30.\nSection 2: Governing law is Seoul.\n";
		const f1 = join(contracts, "msa_copy1.txt");
		const f2 = join(contracts, "msa_copy2.txt");
		writeFileSync(f1, body);
		writeFileSync(f2, body);

		const scannedDirs: string[] = [];
		const agent = new AutoRAGAgent({
			model: fakeModel(),
			searchPaths: [docs],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { autoInstall: false },
			lightfind: false,
			dupey: {
				run: async (args) => {
					if (args[0] === "--version") return "dupey 0.4.0\n";
					const dir = args[1]!;
					scannedDirs.push(dir);
					return JSON.stringify({
						dir,
						files: [
							{ path: f1, content_hash: "hash-same" },
							{ path: f2, content_hash: "hash-same" },
						],
						errors: [],
						families: [
							{
								id: 0,
								relation: "exact",
								files: [f1, f2],
								members: [
									{ path: f1, relation: "exact", exact_hash: "hash-same" },
									{ path: f2, relation: "exact", exact_hash: "hash-same" },
								],
								edges: [],
								pick: { ranked: [{ path: f1, rank: 1, score: 1, reasons: [] }] },
							},
						],
					});
				},
			},
		});

		const tool = getAgentTool(agent, SCAN_DUPLICATE_DOCUMENTS_TOOL_NAME);
		const outsideRes = await tool.execute("out1", { path: outside });
		expect(outsideRes.details?.globalScanBlocked).toBe(true);
		expect(outsideRes.details?.familyCount).toBe(0);
		expect(scannedDirs).toHaveLength(0);

		const scopedRes = await tool.execute("sc1", { path: contracts });
		expect(scannedDirs).toEqual([contracts]);
		expect(scopedRes.details?.source).toBe("scoped-jit");
		expect(scopedRes.details?.familyCount).toBe(1);
		expect(textOf(scopedRes)).toContain("msa_copy1.txt");
		expect(textOf(scopedRes)).toContain("msa_copy2.txt");
	});

	it("blocks scoped dupey when target directory exceeds the 500-file on-demand safety cap", async () => {
		const root = makeTempDir("autorag-dupey-large-");
		const docs = join(root, "docs");
		const huge = join(docs, "huge");
		mkdirSync(huge, { recursive: true });
		for (let i = 0; i <= 500; i += 1) {
			writeFileSync(join(huge, `f-${i}.txt`), "x");
		}
		let dupeyInvoked = false;
		const agent = new AutoRAGAgent({
			model: fakeModel(),
			searchPaths: [docs],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { autoInstall: false },
			lightfind: false,
			dupey: {
				run: async () => {
					dupeyInvoked = true;
					throw new Error("must not run");
				},
			},
		});
		const tool = getAgentTool(agent, SCAN_DUPLICATE_DOCUMENTS_TOOL_NAME);
		const res = await tool.execute("huge1", { path: huge });
		expect(dupeyInvoked).toBe(false);
		expect(res.details?.globalScanBlocked).toBe(true);
		expect(textOf(res)).toContain("500");
	});
});

describe("inspect_document_versions parent-folder JIT scan", () => {
	it("scans only the parent folder on cache miss and computes latest candidate + line diff", async () => {
		const root = makeTempDir("autorag-ver-jit-");
		const docs = join(root, "docs");
		const folder = join(docs, "legal");
		mkdirSync(folder, { recursive: true });
		const v1 = join(folder, "agreement_v1.txt");
		const v2 = join(folder, "agreement_v2.txt");
		const shared = Array.from(
			{ length: 12 },
			(_, idx) => `Clause ${idx + 1}: Standard obligation text for testing version similarity.`,
		).join("\n");
		writeFileSync(v1, `${shared}\nFee: 3%\n`, "utf8");
		writeFileSync(v2, `${shared}\nFee: 5%\n`, "utf8");
		const t1 = new Date("2026-12-20T00:00:00Z");
		const t2 = new Date("2026-12-22T00:00:00Z");
		utimesSync(v1, t1, t1);
		utimesSync(v2, t2, t2);

		const scannedDirs: string[] = [];
		const agent = new AutoRAGAgent({
			model: fakeModel(),
			searchPaths: [docs],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { autoInstall: false },
			lightfind: false,
			dupey: {
				run: async (args) => {
					if (args[0] === "--version") return "dupey 0.4.0\n";
					const dir = args[1]!;
					scannedDirs.push(dir);
					return JSON.stringify({
						dir,
						files: [{ path: v1 }, { path: v2 }],
						errors: [],
						families: [
							{
								id: 0,
								relation: "near",
								files: [v1, v2],
								members: [
									{ path: v1, relation: "near", near_score: 0.94 },
									{ path: v2, relation: "near", near_score: 0.94 },
								],
								edges: [],
								pick: { ranked: [{ path: v2, rank: 1, score: 1, reasons: [] }] },
							},
						],
					});
				},
			},
		});

		const tool = getAgentTool(agent, INSPECT_DOCUMENT_VERSIONS_TOOL_NAME);
		const res = await tool.execute("v1", { path: v1 });
		const text = textOf(res);
		expect(scannedDirs).toEqual([folder]);
		expect(res.details?.scannedOnDemand).toBe(true);
		expect(text).toContain("agreement_v2.txt");
		expect(text).toContain("-Fee: 3%");
		expect(text).toContain("+Fee: 5%");
	});

	it("returns a clean message without recommending a global scan when parent JIT finds no family", async () => {
		const root = makeTempDir("autorag-ver-jit-none-");
		const solo = join(root, "solo.txt");
		writeFileSync(solo, "unique standalone note\n");
		const tool = createInspectDocumentVersionsTool({
			workspaceRoot: root,
			versionFamilyCache: new WorkspaceVersionFamilyCache(root),
			scanParentFolderOnDemand: async () => undefined,
		});
		const res = await tool.execute("v-none", { path: solo });
		expect(textOf(res)).toContain("compareTo");
	});
});
