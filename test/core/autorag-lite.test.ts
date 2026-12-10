import {
	existsSync,
	mkdirSync,
	mkdtempSync,
	readFileSync,
	realpathSync,
	rmSync,
	symlinkSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { AutoRAGResultsDetails } from "../../src/agent/results.ts";
import { createAutoRAGLite } from "../../src/core.ts";
import * as publicApi from "../../src/index.ts";
import { SlipboxStore, slipboxPath } from "../../src/slipbox/store.ts";

type LiteFactoryProbe = (options: unknown) => unknown;

type LiteProbe = {
	readonly config: unknown;
	readonly refresh: unknown;
	readonly getRefreshStatus: unknown;
	readonly getRetrievalEngine: unknown;
	readonly retrieve: unknown;
	readonly listDatasources: unknown;
	readonly searchSelected: unknown;
	readonly searchLightfind: unknown;
	readonly recordStructuredResultsSession: unknown;
};

function isLiteFactory(value: unknown): value is LiteFactoryProbe {
	return typeof value === "function";
}

function hasLiteSurface(value: unknown): value is LiteProbe {
	if (typeof value !== "object" || value === null) return false;
	return [
		"config",
		"refresh",
		"getRefreshStatus",
		"getRetrievalEngine",
		"retrieve",
		"listDatasources",
		"searchSelected",
		"searchLightfind",
		"recordStructuredResultsSession",
	].every((key) => key in value);
}

let root: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-lite-core-"));
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

describe("public AutoRAG-lite core facade", () => {
	it("exports a model-free lifecycle, retrieval, and persistence surface", () => {
		const factory = Reflect.get(publicApi, "createAutoRAGLite");
		expect(isLiteFactory(factory)).toBe(true);
		if (!isLiteFactory(factory)) return;

		const configPath = join(root, "config.json");
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [root],
				workspacePath: root,
				memoryPath: join(root, "memory.json"),
				minSync: { autoInstall: false },
				lightfind: false,
			}),
		);

		const lite = factory({ flags: { config: configPath }, cwd: root });
		expect(hasLiteSurface(lite)).toBe(true);
	});

	it("preserves flag over environment over file config precedence", () => {
		const fileSearch = join(root, "file-search");
		const envSearch = join(root, "env-search");
		const flagSearch = join(root, "flag-search");
		const fileWorkspace = join(root, "file-workspace");
		const envWorkspace = join(root, "env-workspace");
		const flagWorkspace = join(root, "flag-workspace");
		for (const path of [fileSearch, envSearch, flagSearch, fileWorkspace, envWorkspace, flagWorkspace]) {
			mkdirSync(path, { recursive: true });
		}
		const configPath = join(root, "config.json");
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [fileSearch],
				workspacePath: fileWorkspace,
				minSync: { autoInstall: false },
				lightfind: false,
			}),
		);

		const fromEnvironment = createAutoRAGLite({
			flags: { config: configPath },
			env: {
				AUTORAG_SEARCH_PATHS: envSearch,
				AUTORAG_WORKSPACE: envWorkspace,
				HOME: root,
			},
			cwd: root,
		});
		expect(fromEnvironment.config.searchPaths).toEqual([envSearch]);
		expect(fromEnvironment.config.workspacePath).toBe(envWorkspace);

		const fromFlags = createAutoRAGLite({
			flags: { config: configPath, "search-paths": flagSearch, workspace: flagWorkspace },
			env: {
				AUTORAG_SEARCH_PATHS: envSearch,
				AUTORAG_WORKSPACE: envWorkspace,
				HOME: root,
			},
			cwd: root,
		});
		expect(fromFlags.config.searchPaths).toEqual([flagSearch]);
		expect(fromFlags.config.workspacePath).toBe(flagWorkspace);
	});

	it("pins symlinked source roots and delegates deterministic retrieval", async () => {
		const docs = join(root, "docs");
		const alias = join(root, "docs-alias");
		mkdirSync(docs, { recursive: true });
		writeFileSync(join(docs, "note.txt"), "pinned source\n");
		symlinkSync(docs, alias);
		const configPath = join(root, "config.json");
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [alias],
				workspacePath: root,
				memoryPath: join(root, "memory.json"),
				minSync: { autoInstall: false },
				lightfind: false,
			}),
		);
		const lite = createAutoRAGLite({ flags: { config: configPath }, cwd: root });
		const engine = lite.getRetrievalEngine();
		engine.register({
			describe: () => ({
				name: "fixture",
				type: "posix",
				description: "fixture",
				status: "active",
				capabilities: [],
			}),
			retrieve: async () => [{ id: "fixture:1", content: "pinned source", source: docs, score: 1, metadata: {} }],
		});
		const retrieved = await lite.retrieve("pinned");
		expect(retrieved.results[0]?.source).toBe(docs);
	});

	it("lists configured datasources and searches a selected empty surface without models", async () => {
		const configPath = join(root, "config.json");
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [root],
				workspacePath: root,
				memoryPath: join(root, "memory.json"),
				minSync: { autoInstall: false },
				lightfind: false,
			}),
		);
		const lite = createAutoRAGLite({ flags: { config: configPath }, cwd: root });

		expect(lite.listDatasources()).toEqual([]);

		const selected = await lite.searchSelected("anything", { local: false });
		expect(selected.results).toEqual([]);
		expect(selected.diagnostics).toEqual([]);
		expect(selected.unsearched).toEqual([]);

		const lightfind = await lite.searchLightfind({ query: "anything" });
		expect(lightfind).toEqual({
			ok: false,
			reason: "unsupported-platform",
			message: "LightFind is not enabled on this host.",
		});
	});

	it("attaches slipbox lines unless the lite is read-only, where no database is opened", async () => {
		const docs = join(realpathSync(root), "docs");
		mkdirSync(docs);
		const [first, second] = ["a.md", "b.md"].map((name) => join(docs, name)) as [string, string];
		for (const path of [first, second]) writeFileSync(path, "text");
		const memoryPath = join(root, "memory.json");
		const configPath = join(root, "config.json");
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [docs],
				workspacePath: root,
				memoryPath,
				minSync: { autoInstall: false },
				lightfind: false,
				slipbox: true,
			}),
		);
		const search = async (readOnly: boolean) => {
			const lite = createAutoRAGLite({ flags: { config: configPath }, env: { HOME: root }, cwd: root, readOnly });
			expect(lite.config.slipbox).toBe(true);
			expect(lite.slipboxStore() === undefined).toBe(readOnly);
			lite.getRetrievalEngine().register({
				describe: () => ({
					name: "stub",
					type: "posix",
					description: "stub",
					status: "active",
					capabilities: [],
				}),
				retrieve: async () => [{ id: "a", source: first, content: "text", score: 1, metadata: {} }],
			});
			const { results } = await lite.searchSelected("text", { methods: ["stub"] });
			expect(results).toHaveLength(1);
			return results[0]?.metadata.slipbox;
		};

		expect(await search(true)).toBeUndefined();
		expect(existsSync(slipboxPath(memoryPath))).toBe(false);

		new SlipboxStore({
			path: slipboxPath(memoryPath),
			isDatasourceAddress: () => false,
			isVisible: () => true,
		}).recordRun([first, second], "same contract");
		expect(await search(false)).toHaveLength(1);
		expect(await search(true)).toBeUndefined();
	});

	it("persists an opaque report without reading its source", () => {
		const configPath = join(root, "config.json");
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [root],
				workspacePath: root,
				memoryPath: join(root, "memory.json"),
				minSync: { autoInstall: false },
				lightfind: false,
			}),
		);
		const lite = createAutoRAGLite({ flags: { config: configPath }, cwd: root });
		const details: AutoRAGResultsDetails = {
			answer: "[1] opaque result",
			results: [
				{
					number: 1,
					title: "Opaque result",
					summary: "Submitted as data",
					evidence: [{ excerpt: "opaque evidence" }],
					confidence: 0.75,
				},
			],
			mapping: [
				{
					number: 1,
					source: "file:///do-not-read",
					method: "fixture",
					content: "opaque source content",
					evidenceRefs: [],
				},
			],
			warnings: [],
		};
		const response = lite.recordReport("opaque query", details);
		const memory = lite.getMemorySchema();
		expect(response.results[0]?.source).toBe("file:///do-not-read");
		expect(memory.curatedResults[0]?.sessionId).toBe(response.sessionId);
		expect(memory.evidenceChunks[0]?.source).toBe("file:///do-not-read");
	});

	it("resolves trusted config without persisting credentials", () => {
		const factory = Reflect.get(publicApi, "createAutoRAGLite");
		expect(isLiteFactory(factory)).toBe(true);
		if (!isLiteFactory(factory)) return;

		const configPath = join(root, "config.json");
		const original = JSON.stringify({
			searchPaths: [root],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			model: { provider: "fixture", id: "model", baseUrl: "https://model.invalid", apiKeyEnv: "FIXTURE_SECRET" },
			minSync: { autoInstall: false },
			lightfind: false,
		});
		writeFileSync(configPath, original);

		const lite = factory({
			flags: { config: configPath },
			env: { FIXTURE_SECRET: "do-not-persist", HOME: root },
			cwd: root,
		});
		expect(hasLiteSurface(lite)).toBe(true);
		expect(readFileSync(configPath, "utf8")).toBe(original);
	});
});

describe("public config exports", () => {
	it("exports config resolution and atomic write entry points", () => {
		expect(typeof Reflect.get(publicApi, "resolveConfig")).toBe("function");
		expect(typeof Reflect.get(publicApi, "resolveConfigReadOnly")).toBe("function");
		expect(typeof Reflect.get(publicApi, "buildAgentOptions")).toBe("function");
		expect(typeof Reflect.get(publicApi, "writeConfigObject")).toBe("function");
	});
});
