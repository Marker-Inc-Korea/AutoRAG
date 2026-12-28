import { mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI, ToolDefinition } from "@earendil-works/pi-coding-agent";
import { afterEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { citedChunks } from "../../src/agent/answer-citations.ts";
import { runUnmirroredRawGrep } from "../../src/agent/dual-surface-grep.ts";
import { EvidenceLedger } from "../../src/agent/evidence-ledger.ts";
import { createParsedMirrorToolsExtension } from "../../src/agent/parsed-mirror-tools.ts";
import { createPermissionGate, PermissionController } from "../../src/agent/permission-gate.ts";
import { buildSeatbeltProfile, createReadOnlySandbox } from "../../src/agent/readonly-sandbox.ts";
import { normalizePrivacyConfig } from "../../src/cli/config.ts";
import {
	ALLOW_EXCLUDED_TOOL_ACCESS_ENV,
	resolveAllowExcludedToolAccess,
} from "../../src/filesystem/path-exclusions.ts";
import { planSourceRoots, sourceIdentifier } from "../../src/filesystem/source-paths.ts";
import { minSyncDocumentPath, minSyncWorkspaceRoot } from "../../src/minsync/paths.ts";
import { writeParsedRefreshReadiness } from "../../src/mirror/paths.ts";

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
	const dir = mkdtempSync(join(tmpdir(), prefix));
	tempDirs.push(dir);
	return dir;
}

function registerMirrorTools(
	options: Parameters<typeof createParsedMirrorToolsExtension>[0],
): Map<string, ToolDefinition<any, any>> {
	const tools = new Map<string, ToolDefinition<any, any>>();
	const factory = createParsedMirrorToolsExtension(options);
	const fakePi = {
		registerTool(tool: ToolDefinition<any, any>) {
			tools.set(tool.name, tool);
		},
	} as unknown as ExtensionAPI;
	factory(fakePi);
	return tools;
}

function textOf(result: { content: Array<{ type: string; text?: string }> }): string {
	return result.content
		.filter((item): item is { type: "text"; text: string } => item.type === "text" && typeof item.text === "string")
		.map((item) => item.text)
		.join("\n");
}

afterEach(() => {
	delete process.env[ALLOW_EXCLUDED_TOOL_ACCESS_ENV];
	while (tempDirs.length > 0) {
		rmSync(tempDirs.pop()!, { recursive: true, force: true });
	}
});

describe("privacy.allowExcludedToolAccess config and env resolution", () => {
	it("normalizes boolean allowExcludedToolAccess and rejects non-booleans", () => {
		expect(normalizePrivacyConfig({ allowExcludedToolAccess: true })).toEqual({ allowExcludedToolAccess: true });
		expect(normalizePrivacyConfig({ allowExcludedToolAccess: false })).toEqual({ allowExcludedToolAccess: false });
		expect(() => normalizePrivacyConfig({ allowExcludedToolAccess: "yes" })).toThrow(
			"privacy.allowExcludedToolAccess must be true or false",
		);
	});

	it("defaults to false and lets AUTORAG_ALLOW_EXCLUDED_TOOL_ACCESS override config", () => {
		expect(resolveAllowExcludedToolAccess(undefined, {})).toBe(false);
		expect(resolveAllowExcludedToolAccess(true, {})).toBe(true);
		expect(resolveAllowExcludedToolAccess(false, { [ALLOW_EXCLUDED_TOOL_ACCESS_ENV]: "1" })).toBe(true);
		expect(resolveAllowExcludedToolAccess(true, { [ALLOW_EXCLUDED_TOOL_ACCESS_ENV]: "0" })).toBe(false);
	});
});

describe("read and grep exclusion enforcement", () => {
	it("blocks read on excluded dir, glob, symlink, and stale mirror unless allowExcludedToolAccess is true", async () => {
		const root = makeTempDir("autorag-excl-read-");
		const ws = makeTempDir("autorag-excl-read-ws-");
		const secretDir = join(root, "confidential");
		mkdirSync(secretDir, { recursive: true });
		const publicFile = join(root, "public.txt");
		const secretFile = join(secretDir, "keys.txt");
		const envFile = join(root, "prod.env");
		const symlinkToSecret = join(root, "alias-to-secret.txt");
		writeFileSync(publicFile, "PUBLIC_TOKEN_VALUE\n");
		writeFileSync(secretFile, "CONFIDENTIAL_SECRET_999\n");
		writeFileSync(envFile, "API_SECRET_ENV=12345\n");
		symlinkSync(secretFile, symlinkToSecret);

		const [sourceRoot] = planSourceRoots([root]);
		const staleMirror = minSyncDocumentPath(minSyncWorkspaceRoot(ws), sourceIdentifier(sourceRoot!, secretFile));
		mkdirSync(join(staleMirror, ".."), { recursive: true });
		writeFileSync(staleMirror, "STALE_MIRROR_SECRET_999\n");

		let allowExcluded = false;
		const ledger = new EvidenceLedger();
		const tools = registerMirrorTools({
			workspaceRoot: ws,
			searchPaths: [root],
			excludePaths: [secretDir, "**/*.env"],
			allowExcludedToolAccess: () => allowExcluded,
			ledger,
		});
		const readTool = tools.get("read")!;

		const pubRes = await readTool.execute("r1", { path: publicFile }, undefined, undefined, { cwd: root } as never);
		expect(textOf(pubRes)).toContain("PUBLIC_TOKEN_VALUE");

		const secRes = await readTool.execute("r2", { path: secretFile }, undefined, undefined, { cwd: root } as never);
		expect(textOf(secRes)).toContain("Access denied");
		expect(textOf(secRes)).not.toContain("CONFIDENTIAL_SECRET_999");

		const globRes = await readTool.execute("r3", { path: envFile }, undefined, undefined, { cwd: root } as never);
		expect(textOf(globRes)).toContain("Access denied");
		expect(textOf(globRes)).not.toContain("API_SECRET_ENV");

		const symRes = await readTool.execute("r4", { path: symlinkToSecret }, undefined, undefined, {
			cwd: root,
		} as never);
		expect(textOf(symRes)).toContain("Access denied");
		expect(textOf(symRes)).not.toContain("CONFIDENTIAL_SECRET_999");

		const mirrorRes = await readTool.execute("r5", { path: staleMirror }, undefined, undefined, {
			cwd: root,
		} as never);
		expect(textOf(mirrorRes)).toContain("Access denied");
		expect(textOf(mirrorRes)).not.toContain("STALE_MIRROR_SECRET_999");
		expect(ledger.takeUnsaved()).toHaveLength(0);

		allowExcluded = true;
		const allowedRes = await readTool.execute("r6", { path: secretFile }, undefined, undefined, {
			cwd: root,
		} as never);
		expect(textOf(allowedRes)).toContain("CONFIDENTIAL_SECRET_999");
		const allowedGlob = await readTool.execute("r7", { path: envFile }, undefined, undefined, { cwd: root } as never);
		expect(textOf(allowedGlob)).toContain("API_SECRET_ENV=12345");
	});

	it("filters excluded files in dual-surface grep, mirror grep, and raw directory fallback", async () => {
		const root = makeTempDir("autorag-excl-grep-");
		const ws = makeTempDir("autorag-excl-grep-ws-");
		const secretDir = join(root, "confidential");
		mkdirSync(secretDir, { recursive: true });
		const secretFile = join(secretDir, "secret.txt");
		writeFileSync(join(root, "public.txt"), "NEEDLE_MATCH public\n");
		writeFileSync(secretFile, "NEEDLE_MATCH hidden_dir\n");
		writeFileSync(join(root, "local.env"), "NEEDLE_MATCH hidden_glob\n");

		const [sourceRoot] = planSourceRoots([root]);
		const staleMirror = minSyncDocumentPath(minSyncWorkspaceRoot(ws), sourceIdentifier(sourceRoot!, secretFile));
		mkdirSync(join(staleMirror, ".."), { recursive: true });
		writeFileSync(staleMirror, "NEEDLE_MATCH stale_mirror\n");

		const jsRawBlocked = await runUnmirroredRawGrep({
			sourceRoots: [root],
			mirroredPathsForRoot: () => ({ relativePosixPaths: [], absolutePaths: new Set() }),
			isUnderCloudRoot: async () => false,
			excludePaths: [secretDir, "**/*.env"],
			pattern: "NEEDLE_MATCH",
			contextValue: 0,
			effectiveLimit: 50,
			maxPerFile: 20,
		});
		expect(jsRawBlocked.rows.map((row) => row.text)).toEqual(["NEEDLE_MATCH public"]);

		let allowExcluded = false;
		const tools = registerMirrorTools({
			workspaceRoot: ws,
			searchPaths: [root],
			excludePaths: [secretDir, "**/*.env"],
			allowExcludedToolAccess: () => allowExcluded,
		});
		const grepTool = tools.get("grep")!;

		const corpusBlocked = await grepTool.execute("g1", { pattern: "NEEDLE_MATCH" }, undefined, undefined, {
			cwd: root,
		} as never);
		expect(textOf(corpusBlocked)).toContain("public.txt");
		expect(textOf(corpusBlocked)).not.toContain("hidden_dir");
		expect(textOf(corpusBlocked)).not.toContain("hidden_glob");
		expect(textOf(corpusBlocked)).not.toContain("stale_mirror");

		const directDirBlocked = await grepTool.execute(
			"g2",
			{ pattern: "NEEDLE_MATCH", path: secretDir },
			undefined,
			undefined,
			{ cwd: root } as never,
		);
		expect(textOf(directDirBlocked)).toContain("Access denied");

		writeParsedRefreshReadiness(ws);
		const fallbackDirBlocked = await grepTool.execute(
			"g3",
			{ pattern: "NEEDLE_MATCH", path: root },
			undefined,
			undefined,
			{ cwd: root } as never,
		);
		expect(textOf(fallbackDirBlocked)).not.toContain("hidden_dir");
		expect(textOf(fallbackDirBlocked)).not.toContain("hidden_glob");
		expect(textOf(fallbackDirBlocked)).not.toContain("stale_mirror");

		allowExcluded = true;
		const directDirAllowed = await grepTool.execute(
			"g4",
			{ pattern: "NEEDLE_MATCH", path: secretDir },
			undefined,
			undefined,
			{ cwd: root } as never,
		);
		expect(textOf(directDirAllowed)).toContain("stale_mirror");
		const directEnvAllowed = await grepTool.execute(
			"g5",
			{ pattern: "NEEDLE_MATCH", path: join(root, "local.env") },
			undefined,
			undefined,
			{ cwd: root } as never,
		);
		expect(textOf(directEnvAllowed)).toContain("hidden_glob");
	});
});

describe("readonly sandbox and permission gate deniedReadPaths", () => {
	it.skipIf(process.platform === "win32")(
		"includes literal deniedReadPaths in Seatbelt profile and ignores globs",
		() => {
			const profile = buildSeatbeltProfile(["/tmp/scratch"], [], ["/Users/test/secret", "**/*.env"]);
			expect(profile).toContain('(deny file-read* (subpath "/Users/test/secret"))');
			expect(profile).not.toContain("**/*.env");
		},
	);

	it.skipIf(process.platform !== "darwin")(
		"blocks reading excluded paths inside macOS Seatbelt sandbox while keeping parent ls working",
		async () => {
			const root = realpathSync(makeTempDir("autorag-sb-excl-"));
			const secretDir = join(root, "confidential");
			mkdirSync(secretDir, { recursive: true });
			const publicFile = join(root, "public.txt");
			const secretFile = join(secretDir, "key.txt");
			writeFileSync(publicFile, "PUBLIC_OK\n");
			writeFileSync(secretFile, "KERNEL_BLOCKED_SECRET\n");

			const sandbox = createReadOnlySandbox({ deniedReadPaths: [secretDir] });
			try {
				expect(sandbox.backend).toBe("seatbelt");
				const run = async (cmd: string) => {
					let out = "";
					const res = await sandbox.operations.exec(cmd, root, {
						onData: (chunk) => {
							out += chunk.toString("utf8");
						},
					});
					return { exitCode: res.exitCode, output: out };
				};

				const parentLs = await run(`ls "${root}"`);
				expect(parentLs.exitCode).toBe(0);
				expect(parentLs.output).toContain("confidential");
				expect(parentLs.output).toContain("public.txt");

				const pubCat = await run(`cat "${publicFile}"`);
				expect(pubCat.exitCode).toBe(0);
				expect(pubCat.output).toContain("PUBLIC_OK");

				const secCat = await run(`cat "${secretFile}"`);
				expect(secCat.exitCode).not.toBe(0);
				expect(secCat.output).not.toContain("KERNEL_BLOCKED_SECRET");
			} finally {
				sandbox.dispose();
			}
		},
	);

	it("recreates the sandbox when getExcludedReadPaths changes", async () => {
		const seenDenied: Array<readonly string[] | undefined> = [];
		let disposed = 0;
		let currentExcluded = ["/tmp/secret-a"];
		const controller = new PermissionController("readonly");
		const tools = new Map<string, ToolDefinition<any, any>>();
		const gate = createPermissionGate({
			controller,
			getExcludedReadPaths: () => currentExcluded,
			createSandbox: (opts) => {
				seenDenied.push(opts?.deniedReadPaths);
				return {
					backend: "seatbelt",
					scratchDir: "/tmp/mock-scratch",
					operations: {
						exec: async () => ({ exitCode: 0 }),
					},
					powerShellOperations: {
						exec: async () => ({ exitCode: 0 }),
					},
					dispose: () => {
						disposed += 1;
					},
				};
			},
		});
		gate({
			registerTool: (tool: ToolDefinition<any, any>) => tools.set(tool.name, tool),
			on: () => {},
			registerCommand: () => {},
		} as unknown as ExtensionAPI);

		const bashCtx = {
			cwd: tmpdir(),
			sessionManager: { getSessionId: () => "test-session", getSessionFile: () => undefined },
		} as never;
		const bashTool = tools.get("bash")!;
		await bashTool.execute("b1", { command: "echo 1" }, undefined, undefined, bashCtx);
		expect(seenDenied).toEqual([["/tmp/secret-a"]]);
		expect(disposed).toBe(0);

		currentExcluded = [];
		await bashTool.execute("b2", { command: "echo 2" }, undefined, undefined, bashCtx);
		expect(seenDenied).toEqual([["/tmp/secret-a"], undefined]);
		expect(disposed).toBe(1);
	});
});

describe("AutoRAGAgent Finder discovery vs content citation policy", () => {
	it("keeps user-excluded folders discoverable in workspace_tree and lightfind while enforcing citation toggle", async () => {
		const root = makeTempDir("autorag-agent-policy-");
		const ws = makeTempDir("autorag-agent-policy-ws-");
		const secretDir = join(root, "confidential");
		const reservedDir = join(root, "reserved-internal");
		mkdirSync(secretDir, { recursive: true });
		mkdirSync(reservedDir, { recursive: true });
		const secretFile = join(secretDir, "budget-2026.txt");
		writeFileSync(secretFile, "SECRET_BUDGET\n");
		writeFileSync(join(reservedDir, "internal.txt"), "INTERNAL\n");

		const strictAgent = new AutoRAGAgent({
			searchPaths: [root],
			workspacePath: ws,
			excludePaths: [secretDir],
			indexing: { reservedExclusions: [reservedDir] },
			lightfind: { binaryPath: "/nonexistent/lightfind" },
			dupey: false,
			filee: false,
			webSearch: false,
			imageGeneration: false,
		});

		const agentTools = (
			strictAgent as unknown as {
				tools: ReadonlyArray<{
					name: string;
					execute: (
						id: string,
						params: Record<string, unknown>,
					) => Promise<{ content: Array<{ type: string; text?: string }> }>;
				}>;
			}
		).tools;
		const treeTool = agentTools.find((tool) => tool.name === "workspace_tree")!;
		const treeRes = await treeTool.execute("t1", { maxDepth: 2 });
		const treeText = textOf(treeRes);
		expect(treeText).toContain("confidential/");
		expect(treeText).not.toContain("reserved-internal/");

		const lfRes = await strictAgent.searchLightfind({ query: "budget-2026" });
		expect(lfRes.ok).toBe(true);
		if (lfRes.ok) {
			expect(lfRes.results.some((item) => item.path.endsWith("budget-2026.txt"))).toBe(true);
		}
		const lfReserved = await strictAgent.searchLightfind({ query: "internal.txt" });
		expect(lfReserved.ok).toBe(true);
		if (lfReserved.ok) {
			expect(lfReserved.results.some((item) => item.path.endsWith("internal.txt"))).toBe(false);
		}

		const strictCited = citedChunks(`See [file:${secretFile}].`, new EvidenceLedger(), {
			allowLocalFiles: true,
			isAllowedLocalFile: (path) =>
				(
					strictAgent as unknown as { isAllowedLocalCitationFile(target: string): boolean }
				).isAllowedLocalCitationFile(path),
		});
		expect(strictCited).toHaveLength(0);

		const openAgent = new AutoRAGAgent({
			searchPaths: [root],
			workspacePath: ws,
			excludePaths: [secretDir],
			allowExcludedToolAccess: true,
			lightfind: { binaryPath: "/nonexistent/lightfind" },
			dupey: false,
			filee: false,
			webSearch: false,
			imageGeneration: false,
		});
		const openCited = citedChunks(`See [file:${secretFile}].`, new EvidenceLedger(), {
			allowLocalFiles: true,
			isAllowedLocalFile: (path) =>
				(
					openAgent as unknown as { isAllowedLocalCitationFile(target: string): boolean }
				).isAllowedLocalCitationFile(path),
		});
		expect(openCited).toHaveLength(1);
		expect(openCited[0]?.source).toBe(secretFile);
	});

	it("filters stale already-indexed excluded files out of MinSync retrieval immediately unless allowExcludedToolAccess is true", async () => {
		const root = makeTempDir("autorag-retrieval-excl-");
		const ws = makeTempDir("autorag-retrieval-excl-ws-");
		const publicFile = join(root, "public.txt");
		const excludedFile = join(root, "DAZZI 피드백.hwp");
		writeFileSync(publicFile, "public content\n");
		writeFileSync(excludedFile, "excluded content\n");
		const [sourceRoot] = planSourceRoots([root]);
		const mirrorFile = minSyncDocumentPath(minSyncWorkspaceRoot(ws), sourceIdentifier(sourceRoot!, publicFile));
		mkdirSync(join(mirrorFile, ".."), { recursive: true });
		writeFileSync(mirrorFile, "public content\n");
		writeParsedRefreshReadiness(ws);

		const stubHits = [
			{ id: "c1", source: publicFile, content: "public snippet", score: 0.9, metadata: { method: "minsync" } },
			{ id: "c2", source: excludedFile, content: "excluded snippet", score: 0.95, metadata: { method: "minsync" } },
		];

		const strictAgent = new AutoRAGAgent({
			searchPaths: [root],
			workspacePath: ws,
			excludePaths: [excludedFile],
			lightfind: false,
			dupey: false,
			filee: false,
			webSearch: false,
			imageGeneration: false,
		});
		const strictMinSync = (
			strictAgent as unknown as {
				minSyncMethod: { isReady: () => boolean; retrieve: (...args: unknown[]) => Promise<typeof stubHits> };
			}
		).minSyncMethod;
		strictMinSync.isReady = () => true;
		strictMinSync.retrieve = async () => stubHits;

		const strictAll = await strictAgent.retrieveWithDiagnostics("피드백", { forRerank: true });
		expect(strictAll.results.map((r) => r.source)).toEqual([publicFile]);

		const strictPrefetch = await (
			strictAgent as unknown as {
				prefetchMinSyncCandidates(q: string, opts: Record<string, unknown>): Promise<typeof stubHits>;
			}
		).prefetchMinSyncCandidates("피드백", { topK: 10 });
		expect(strictPrefetch.map((r) => r.source)).toEqual([publicFile]);

		const strictSearchTool = (
			strictAgent as unknown as {
				tools: ReadonlyArray<{
					name: string;
					execute: (
						id: string,
						params: Record<string, unknown>,
					) => Promise<{ content: Array<{ type: string; text?: string }> }>;
				}>;
			}
		).tools.find((tool) => tool.name === "semantic_search_local_docs")!;
		const strictToolRes = await strictSearchTool.execute("s1", { query: "피드백" });
		expect(textOf(strictToolRes)).toContain("public.txt");
		expect(textOf(strictToolRes)).not.toContain("DAZZI 피드백.hwp");

		const openAgent = new AutoRAGAgent({
			searchPaths: [root],
			workspacePath: ws,
			excludePaths: [excludedFile],
			allowExcludedToolAccess: true,
			lightfind: false,
			dupey: false,
			filee: false,
			webSearch: false,
			imageGeneration: false,
		});
		const openMinSync = (
			openAgent as unknown as {
				minSyncMethod: { isReady: () => boolean; retrieve: (...args: unknown[]) => Promise<typeof stubHits> };
			}
		).minSyncMethod;
		openMinSync.isReady = () => true;
		openMinSync.retrieve = async () => stubHits;

		const openAll = await openAgent.retrieveWithDiagnostics("피드백", { forRerank: true });
		expect(new Set(openAll.results.map((r) => r.source))).toEqual(new Set([excludedFile, publicFile]));
	});

	it("includes exclusion-respect system prompt rule only when exclusion enforcement is active", () => {
		const root = makeTempDir("autorag-prompt-excl-");
		const ws = makeTempDir("autorag-prompt-excl-ws-");
		const secretDir = join(root, "confidential");
		mkdirSync(secretDir, { recursive: true });

		const strictAgent = new AutoRAGAgent({
			searchPaths: [root],
			workspacePath: ws,
			excludePaths: [secretDir],
			lightfind: false,
			dupey: false,
			filee: false,
			webSearch: false,
			imageGeneration: false,
		});
		expect(strictAgent.getSystemPrompt()).toContain("Respect excluded paths");
		expect(strictAgent.getSystemPrompt()).toContain("NEVER try to bypass");
		expect(strictAgent.getSystemPrompt()).toContain("manage_indexing");
		expect(strictAgent.getSystemPrompt()).toContain("privacy.allowExcludedToolAccess");

		const dazziAgent = new AutoRAGAgent({
			searchPaths: [root],
			workspacePath: ws,
			excludePaths: [secretDir],
			hostContext: { surface: "dazzi", appName: "Dazzi" },
			lightfind: false,
			dupey: false,
			filee: false,
			webSearch: false,
			imageGeneration: false,
		});
		expect(dazziAgent.getSystemPrompt()).toContain("Settings → Indexing");
		expect(dazziAgent.getSystemPrompt()).toContain("Settings → Privacy");
		expect(dazziAgent.getSystemPrompt()).toContain("Finder list");

		const openAgent = new AutoRAGAgent({
			searchPaths: [root],
			workspacePath: ws,
			excludePaths: [secretDir],
			allowExcludedToolAccess: true,
			lightfind: false,
			dupey: false,
			filee: false,
			webSearch: false,
			imageGeneration: false,
		});
		expect(openAgent.getSystemPrompt()).not.toContain("Respect excluded paths");
	});
});
