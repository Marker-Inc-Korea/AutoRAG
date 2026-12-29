import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { runHtMem } from "../../src/cli/commands/htmem.ts";
import {
	buildAgentOptions,
	ConfigError,
	normalizeHtMemConfig,
	readRawConfigObject,
	resolveConfig,
	writeConfigObject,
} from "../../src/cli/config.ts";
import { main, parseArgs } from "../../src/cli/index.ts";
import {
	checkHtMemVectorDbPrereq,
	createHtMemBackedVectorMethod,
	exportHtMemTrainingData,
	findHtMemBinary,
	getHtMemStatus,
	HTMEM_BINARY_ENV,
	HTMEM_DOC_METADATA_FILE,
	HtMemExecutionError,
	HtMemRetrievalMethod,
	inspectHtMemBundle,
	inspectMinSyncLanceDb,
	normalizeHtMemBackboneId,
	searchHtMemBundle,
	trainHtMemBundle,
	validateHtMemBundle,
} from "../../src/htmem/index.ts";
import { RankingLogStore, rankingLogPath } from "../../src/memory/ranking-log.ts";
import type { RetrievalMethod, RetrievalOptions, RetrievalResult } from "../../src/retrieval/types.ts";
import { writeNodeExecutable } from "../helpers/node-executable.ts";
import { recordedRun } from "../ltr/helpers.ts";

let root: string;
let workspacePath: string;
let memoryPath: string;
let configPath: string;

function createMockBundle(dir: string): void {
	mkdirSync(dir, { recursive: true });
	writeFileSync(
		join(dir, "manifest.json"),
		JSON.stringify({
			schema_version: 1,
			backbone: "BAAI/bge-small-en-v1.5",
			head_type: "polytree",
			n_docs: 711,
			dim: 384,
		}),
		"utf8",
	);
	writeFileSync(join(dir, "index.htmm"), "HTMM", "utf8");
	writeFileSync(join(dir, "doc_ids.json"), JSON.stringify(["financebench/AMD_2022_10K.pdf"]), "utf8");
}

function createMockHtMemBinary(directory: string): string {
	return writeNodeExecutable(
		directory,
		"ht-mem",
		`const [command, ...args] = process.argv.slice(2);
if (command === "inspect") {
  console.log(JSON.stringify({
    manifest: { schema_version: 1, backbone: "BAAI/bge-small-en-v1.5", head_type: "polytree", dim: 384 },
    stats: { n_docs: 711, n_branches_actual: 8, n_leaves_total: 34 },
  }));
} else if (command === "search-bundle") {
  if (args.includes("FAIL_NOW")) {
    console.error("simulated bundle failure");
    process.exit(3);
  }
  console.log("loading bundle...");
  console.log(JSON.stringify({
    query: "AMD revenue",
    device: "cpu",
    latency_ms: 4.95,
    active_pct: 42.4,
    hits: [{ doc_id: "financebench/AMD_2022_10K.pdf", doc_index: 0, score: 0.9123 }],
  }));
} else {
  console.error("unknown command");
  process.exit(2);
}
`,
	);
}

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-htmem-test-"));
	workspacePath = join(root, "ws");
	memoryPath = join(root, "memory.json");
	configPath = join(root, "config.json");
	mkdirSync(workspacePath, { recursive: true });
	writeConfigObject(configPath, {
		workspacePath,
		memoryPath,
		searchPaths: [root],
	});
});

afterEach(() => rmSync(root, { recursive: true, force: true }));

describe("htmem prerequisites and config validation", () => {
	it("requires an initialized MinSync dense vector directory", () => {
		const missing = checkHtMemVectorDbPrereq({ workspacePath });
		expect(missing.ok).toBe(false);

		mkdirSync(join(workspacePath, ".autorag", "minsync"), { recursive: true });
		const sparseOnly = checkHtMemVectorDbPrereq({ workspacePath, embedderId: "none" });
		expect(sparseOnly.ok).toBe(false);

		const ready = checkHtMemVectorDbPrereq({ workspacePath, embedderId: "BAAI/bge-small-en-v1.5" });
		expect(ready.ok).toBe(true);
	});

	it("validates bundle directory files and manifest schema", () => {
		const bundleDir = join(root, "empty.htmem");
		mkdirSync(bundleDir, { recursive: true });
		const invalid = validateHtMemBundle(bundleDir);
		expect(invalid.ok).toBe(false);
		expect(invalid.missingFiles).toEqual(["manifest.json", "index.htmm", "doc_ids.json"]);

		createMockBundle(bundleDir);
		const valid = validateHtMemBundle(bundleDir);
		expect(valid.ok).toBe(true);
		expect(valid.manifest?.schema_version).toBe(1);
	});

	it("normalizes valid htmem config and rejects invalid values", () => {
		const parsed = normalizeHtMemConfig(
			{ enabled: true, bundlePath: "./active.htmem", device: "metal", topK: 20, beams: "8,28", pureDocMix: true },
			"htmem",
		);
		expect(parsed).toEqual({
			enabled: true,
			bundlePath: "./active.htmem",
			device: "metal",
			topK: 20,
			beams: "8,28",
			pureDocMix: true,
		});
		expect(() => normalizeHtMemConfig({ device: "tpu" }, "htmem")).toThrow(ConfigError);
		expect(() => normalizeHtMemConfig({ beams: "8,abc" }, "htmem")).toThrow(ConfigError);
		expect(() => normalizeHtMemConfig({ topK: 0 }, "htmem")).toThrow(ConfigError);
		expect(() => normalizeHtMemConfig({ unknownField: 1 }, "htmem")).toThrow(ConfigError);
	});
});

describe("htmem external CLI client and retrieval method", () => {
	it("resolves binary, inspects bundle, searches hits, and surfaces errors verbatim", async () => {
		mkdirSync(join(workspacePath, ".autorag", "minsync"), { recursive: true });
		const bundleDir = join(root, "victoria.htmem");
		createMockBundle(bundleDir);
		const mockBin = createMockHtMemBinary(root);

		expect(findHtMemBinary({ workspacePath, env: { [HTMEM_BINARY_ENV]: mockBin } })).toBe(mockBin);

		const inspected = await inspectHtMemBundle({ binaryPath: mockBin, bundlePath: bundleDir });
		expect(inspected.manifest.schema_version).toBe(1);
		expect(inspected.stats.n_docs).toBe(711);

		const response = await searchHtMemBundle({
			binaryPath: mockBin,
			bundlePath: bundleDir,
			query: "AMD revenue",
			topK: 5,
			device: "cpu",
			beams: "4,10",
		});
		expect(response.hits).toHaveLength(1);
		expect(response.hits[0]?.doc_id).toBe("financebench/AMD_2022_10K.pdf");

		await expect(
			searchHtMemBundle({ binaryPath: mockBin, bundlePath: bundleDir, query: "FAIL_NOW" }),
		).rejects.toThrow(HtMemExecutionError);

		const method = new HtMemRetrievalMethod({
			workspacePath,
			bundlePath: bundleDir,
			binaryPath: mockBin,
			resolveContent: (id) => `content:${id}`,
		});
		expect(method.describe().name).toBe("htmem");
		expect(method.describe().type).toBe("vector");

		const results = await method.retrieve("AMD revenue", { topK: 5 });
		expect(results).toHaveLength(1);
		expect(results[0]?.id).toBe("financebench/AMD_2022_10K.pdf");
		expect(results[0]?.content).toBe("content:financebench/AMD_2022_10K.pdf");
		expect(results[0]?.score).toBeCloseTo(0.9123, 4);
	});
});

describe("htmem training data export and CLI command", () => {
	it("exports positive runs with zero train/valid query leakage", () => {
		const store = new RankingLogStore(rankingLogPath(memoryPath));
		store.append(recordedRun("r1", 1000, { question: "What was AMD revenue?" }).finish(true));
		store.append(recordedRun("r2", 2000, { question: "What was Boeing capex?" }).finish(true));
		store.append(recordedRun("r3", 3000, { question: "Uncited query" }).finish(false));
		store.append(recordedRun("r4", 4000, { question: "What was AMD revenue?" }).finish(true));
		store.append(recordedRun("r5", 5000, { question: "What was Uber EBITDA?" }).finish(true));
		store.close();

		const outDir = join(root, "export");
		const exported = exportHtMemTrainingData({
			memoryPath,
			workspacePath,
			outputDir: outDir,
			validFraction: 0.5,
			minLabel: 2,
			pureDocMix: true,
		});

		expect(existsSync(exported.trainPath)).toBe(true);
		expect(existsSync(exported.validPath)).toBe(true);
		expect(exported.manifest.totalRuns).toBe(5);
		expect(exported.manifest.skippedNoPositives).toBe(1);
		expect(exported.manifest.validCount).toBe(2);
		expect(exported.manifest.skippedLeakage).toBe(1);
		expect(exported.manifest.trainCount).toBe(1);
		expect(exported.manifest.pureDocMix).toBe(true);

		const trainLines = readFileSync(exported.trainPath, "utf8").trim().split("\n");
		const validLines = readFileSync(exported.validPath, "utf8").trim().split("\n");
		expect(trainLines).toHaveLength(1);
		expect(validLines).toHaveLength(2);
	});

	it("runs autorag htmem CLI subcommands with vector DB gating", async () => {
		const bundleDir = join(root, "active.htmem");
		createMockBundle(bundleDir);
		const mockBin = createMockHtMemBinary(root);

		const runCli = async (positionals: string[], flags: Record<string, string | boolean> = {}) => {
			let out = "";
			let err = "";
			const code = await runHtMem({
				positionals,
				flags: { config: configPath, json: true, ...flags },
				cwd: root,
				json: true,
				debug: false,
				stdout: (line) => {
					out += line;
				},
				stderr: (line) => {
					err += line;
				},
			});
			return { code, out, err };
		};

		const blockedEnable = await runCli(["enable"]);
		expect(blockedEnable.code).toBe(1);

		mkdirSync(join(workspacePath, ".autorag", "minsync"), { recursive: true });

		const useRes = await runCli(["use", bundleDir], { binary: mockBin });
		expect(useRes.code).toBe(0);

		const enableRes = await runCli(["enable"]);
		expect(enableRes.code).toBe(0);
		expect(readRawConfigObject(configPath).htmem).toMatchObject({
			enabled: true,
			bundlePath: bundleDir,
			binaryPath: mockBin,
		});

		const statusRes = await runCli(["status"]);
		expect(statusRes.code).toBe(0);
		const statusJson = JSON.parse(statusRes.out);
		expect(statusJson.readyToServe).toBe(true);
		expect(statusJson.inspected.stats.n_docs).toBe(711);

		const searchRes = await runCli(["search", "AMD", "revenue"], { "top-k": "5", device: "cpu" });
		expect(searchRes.code).toBe(0);
		const searchJson = JSON.parse(searchRes.out);
		expect(searchJson.hits[0].doc_id).toBe("financebench/AMD_2022_10K.pdf");

		const statusDirect = getHtMemStatus({
			workspacePath,
			memoryPath,
			config: { enabled: true, bundlePath: bundleDir, binaryPath: mockBin },
		});
		expect(statusDirect.readyToServe).toBe(true);

		const disableRes = await runCli(["disable"]);
		expect(disableRes.code).toBe(0);
		expect(readRawConfigObject(configPath).htmem).toMatchObject({ enabled: false });
	});

	it("inspects MinSync LanceDB metadata and resolves doc_metadata.json in HtMemRetrievalMethod", async () => {
		const missing = inspectMinSyncLanceDb(workspacePath);
		expect(missing.ok).toBe(false);

		const minSyncDir = join(workspacePath, ".autorag", "minsync", ".minsync");
		mkdirSync(join(minSyncDir, "store", "documents.lance"), { recursive: true });
		writeFileSync(
			join(minSyncDir, "autorag-embedding-identity.json"),
			JSON.stringify({
				model: "Qwen/Qwen3-Embedding-0.6B",
				dimension: 1024,
				queryPrefix: "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
			}),
			"utf8",
		);

		const found = inspectMinSyncLanceDb(workspacePath);
		expect(found.ok).toBe(true);
		expect(found.modelId).toBe("Qwen/Qwen3-Embedding-0.6B");
		expect(found.dimension).toBe(1024);

		const bundleDir = join(root, "meta.htmem");
		createMockBundle(bundleDir);
		writeFileSync(
			join(bundleDir, HTMEM_DOC_METADATA_FILE),
			JSON.stringify({
				"financebench/AMD_2022_10K.pdf": {
					source: "/docs/AMD_2022_10K.pdf",
					raw_path: "files/docs/AMD_2022_10K.pdf.md",
					excerpt: "AMD FY2022 revenue reached $23.6B.",
				},
			}),
			"utf8",
		);
		const mockBin = createMockHtMemBinary(root);

		const method = new HtMemRetrievalMethod({
			workspacePath,
			bundlePath: bundleDir,
			binaryPath: mockBin,
			device: "cpu",
		});
		const results = await method.retrieve("AMD revenue", { topK: 3 });
		expect(results[0]?.source).toBe("/docs/AMD_2022_10K.pdf");
		expect(results[0]?.content).toBe("AMD FY2022 revenue reached $23.6B.");
		expect(results[0]?.metadata?.chunkId).toBe("financebench/AMD_2022_10K.pdf");
	});

	it("exports memory.json judgedEvidence alongside ranking.db and falls back cleanly in backed vector method", async () => {
		writeFileSync(
			memoryPath,
			JSON.stringify({
				judgedEvidence: [
					{
						question: "NIPA grant budget?",
						source: "/docs/nipa_budget.md",
						excerpt: "Total NIPA grant budget is 300M KRW.",
						createdAt: 1000,
					},
				],
			}),
			"utf8",
		);
		const outDir = join(root, "mem-export");
		const exported = exportHtMemTrainingData({
			memoryPath,
			workspacePath,
			outputDir: outDir,
			validFraction: 0,
		});
		expect(exported.manifest.trainCount).toBe(1);
		const row = JSON.parse(readFileSync(exported.trainPath, "utf8").trim());
		expect(row.query).toBe("NIPA grant budget?");
		expect(row.positive_evidence[0].source).toBe("/docs/nipa_budget.md");

		const fallbackCalls: string[] = [];
		const fallback: RetrievalMethod = {
			describe: () => ({
				name: "minsync",
				type: "vector",
				description: "fallback",
				status: "active",
				capabilities: [],
			}),
			retrieve: async (q: string, opts: RetrievalOptions): Promise<RetrievalResult[]> => {
				fallbackCalls.push(`${q}:${opts.scope ?? ""}`);
				return [{ id: "fb1", source: "/fb.md", content: "fb", score: 0.5, metadata: {} }];
			},
		};
		const htmemOk: RetrievalMethod = {
			describe: () => ({ name: "htmem", type: "vector", description: "htmem", status: "active", capabilities: [] }),
			retrieve: async (): Promise<RetrievalResult[]> => [
				{ id: "hm1", source: "/hm.md", content: "hm", score: 0.9, metadata: {} },
			],
		};
		const backed = createHtMemBackedVectorMethod(fallback, htmemOk);
		const unscoped = await backed.retrieve("budget", { topK: 5 });
		expect(unscoped[0]?.id).toBe("hm1");
		expect(fallbackCalls).toHaveLength(0);

		const scoped = await backed.retrieve("budget", { topK: 5, scope: "/docs/**" });
		expect(scoped[0]?.id).toBe("fb1");
		expect(fallbackCalls).toEqual(["budget:/docs/**"]);

		const htmemFail: RetrievalMethod = {
			describe: () => ({ name: "htmem", type: "vector", description: "htmem", status: "active", capabilities: [] }),
			retrieve: async () => {
				throw new Error("boom");
			},
		};
		const backedFail = createHtMemBackedVectorMethod(fallback, htmemFail);
		const recovered = await backedFail.retrieve("budget", { topK: 5 });
		expect(recovered[0]?.id).toBe("fb1");

		writeConfigObject(configPath, {
			searchPaths: [root],
			workspacePath,
			memoryPath,
			htmem: { enabled: true, pythonPath: "/usr/bin/python3" },
		});
		const cfg = resolveConfig({ flags: { config: configPath }, cwd: root, readOnly: true });
		const agentOpts = buildAgentOptions(cfg);
		expect(agentOpts.htmem).toEqual({ enabled: true, pythonPath: "/usr/bin/python3" });
	});
});

function createMockPythonTrainer(dir: string, capturedArgsPath: string): string {
	const jsPath = join(dir, "mock-python.mjs");
	writeFileSync(
		jsPath,
		`import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
const argv = process.argv.slice(2);
writeFileSync(${JSON.stringify(capturedArgsPath)}, argv.join("\\n") + "\\n", "utf8");
const outIdx = argv.indexOf("--out-bundle");
const outDir = argv[outIdx + 1];
mkdirSync(outDir, { recursive: true });
writeFileSync(join(outDir, "manifest.json"), JSON.stringify({ schema_version: 1, backbone: "BAAI/bge-small-en-v1.5", head_type: "query_lora", n_docs: 4, dim: 384 }));
writeFileSync(join(outDir, "index.htmm"), "HTMM");
writeFileSync(join(outDir, "doc_ids.json"), JSON.stringify(["doc1"]));
console.log(JSON.stringify({ backbone: "BAAI/bge-small-en-v1.5", architecture: "query_lora", n_docs: 4, dim: 384, has_sparse: false, n_queries_matched: 0, selected_mode: "cold", trainer: "query_lora", negative_strategy: "query_hard", elapsed_s: 0.1 }));
`,
		"utf8",
	);
	if (process.platform === "win32") {
		const cmdPath = join(dir, "mock-python.cmd");
		writeFileSync(cmdPath, `@echo off\r\n"${process.execPath}" "${jsPath}" %*\r\n`, "utf8");
		return cmdPath;
	}
	const shPath = join(dir, "mock-python.sh");
	writeFileSync(shPath, `#!/bin/sh\nexec "${process.execPath}" "${jsPath}" "$@"\n`, "utf8");
	chmodSync(shPath, 0o755);
	return shPath;
}

describe("htmem CLI argument parsing and end-to-end dispatch", () => {
	it("parses all htmem train boolean and value flags without unknown-flag errors", () => {
		const parsed = parseArgs([
			"htmem",
			"train",
			"--bundle",
			"/tmp/custom.htmem",
			"--python",
			"/usr/bin/python3",
			"--device",
			"metal",
			"--epochs",
			"6",
			"--min-queries",
			"10",
			"--trainer",
			"query_lora",
			"--negative-strategy",
			"mix_4qhard_4kmeans",
			"--backbone",
			"BAAI/bge-small-en-v1.5",
			"--beams",
			"4,12",
			"--cold-only",
			"--enable",
			"--json",
		]);
		expect(parsed).toEqual({
			positionals: ["htmem", "train"],
			flags: {
				bundle: "/tmp/custom.htmem",
				python: "/usr/bin/python3",
				device: "metal",
				epochs: "6",
				"min-queries": "10",
				trainer: "query_lora",
				"negative-strategy": "mix_4qhard_4kmeans",
				backbone: "BAAI/bge-small-en-v1.5",
				beams: "4,12",
				"cold-only": true,
				enable: true,
				json: true,
			},
		});

		const equalsParsed = parseArgs([
			"htmem",
			"train",
			"--python=/opt/venv/bin/python",
			"--epochs=4",
			"--min-queries=8",
			"--trainer=polytree",
			"--negative-strategy=doc_kmeans",
			"--backbone=google/embeddinggemma-2",
		]);
		expect(equalsParsed).toEqual({
			positionals: ["htmem", "train"],
			flags: {
				python: "/opt/venv/bin/python",
				epochs: "4",
				"min-queries": "8",
				trainer: "polytree",
				"negative-strategy": "doc_kmeans",
				backbone: "google/embeddinggemma-2",
			},
		});

		for (const flag of ["--python", "--epochs", "--min-queries", "--trainer", "--negative-strategy", "--backbone"]) {
			expect(parseArgs(["htmem", "train", flag])).toEqual({ error: `Flag ${flag} requires a value` });
		}
	});

	it("dispatches autorag htmem train flags through main(), forwards trainer args, and persists config on --enable", async () => {
		const minSyncDir = join(workspacePath, ".autorag", "minsync", ".minsync");
		mkdirSync(join(minSyncDir, "store", "documents.lance"), { recursive: true });
		writeFileSync(
			join(minSyncDir, "autorag-embedding-identity.json"),
			JSON.stringify({ model: "BAAI/bge-small-en-v1.5", dimension: 384 }),
			"utf8",
		);

		const customBundle = join(root, "trained.htmem");
		const capturedArgsPath = join(root, "trainer-args.txt");
		const mockPython = createMockPythonTrainer(root, capturedArgsPath);

		const runMain = async (argv: string[]) => {
			let out = "";
			let err = "";
			const stdoutSpy = vi.spyOn(process.stdout, "write").mockImplementation((chunk) => {
				out += String(chunk);
				return true;
			});
			const stderrSpy = vi.spyOn(process.stderr, "write").mockImplementation((chunk) => {
				err += String(chunk);
				return true;
			});
			try {
				const code = await main(argv);
				return { code, out, err };
			} finally {
				stdoutSpy.mockRestore();
				stderrSpy.mockRestore();
			}
		};

		const trainRes = await runMain([
			"htmem",
			"train",
			"--config",
			configPath,
			"--bundle",
			customBundle,
			"--python",
			mockPython,
			"--device",
			"cpu",
			"--epochs",
			"5",
			"--min-queries",
			"7",
			"--trainer",
			"query_lora",
			"--negative-strategy",
			"query_hard",
			"--backbone",
			"BAAI/bge-small-en-v1.5",
			"--beams",
			"6,14",
			"--cold-only",
			"--enable",
			"--json",
		]);
		expect(trainRes.code).toBe(0);
		expect(trainRes.err).toBe("");

		const payload = JSON.parse(trainRes.out);
		expect(payload.ok).toBe(true);
		expect(payload.bundlePath).toBe(customBundle);
		expect(payload.selectedMode).toBe("cold");

		const forwarded = readFileSync(capturedArgsPath, "utf8").trim().split("\n");
		expect(forwarded).toEqual(
			expect.arrayContaining([
				"-m",
				"ht_mem.train_lancedb",
				"--out-bundle",
				customBundle,
				"--device",
				"cpu",
				"--epochs",
				"5",
				"--min-queries",
				"7",
				"--trainer",
				"query_lora",
				"--negative-strategy",
				"query_hard",
				"--backbone",
				"BAAI/bge-small-en-v1.5",
				"--beams",
				"6,14",
				"--cold-only",
			]),
		);

		expect(readRawConfigObject(configPath).htmem).toMatchObject({
			enabled: true,
			bundlePath: customBundle,
			pythonPath: mockPython,
		});

		const badEpochs = await runMain(["htmem", "train", "--config", configPath, "--epochs", "0", "--json"]);
		expect(badEpochs.code).toBe(2);
		expect(badEpochs.err).not.toContain("Unknown flag");

		const badMinQueries = await runMain(["htmem", "train", "--config", configPath, "--min-queries", "0", "--json"]);
		expect(badMinQueries.code).toBe(2);
		expect(badMinQueries.err).not.toContain("Unknown flag");

		const badTrainer = await runMain(["htmem", "train", "--config", configPath, "--trainer", "bogus", "--json"]);
		expect(badTrainer.code).toBe(2);
		expect(badTrainer.err).not.toContain("Unknown flag");

		const badStrategy = await runMain([
			"htmem",
			"train",
			"--config",
			configPath,
			"--negative-strategy",
			"bogus",
			"--json",
		]);
		expect(badStrategy.code).toBe(2);
		expect(badStrategy.err).not.toContain("Unknown flag");
	});

	it("normalizes native MinSync backbone prefixes and defaults train device to auto", async () => {
		expect(normalizeHtMemBackboneId("native:google/embeddinggemma-2")).toBe("google/embeddinggemma-2");
		expect(normalizeHtMemBackboneId("native-multimodal:google/embeddinggemma-2")).toBe("google/embeddinggemma-2");
		expect(normalizeHtMemBackboneId("BAAI/bge-small-en-v1.5")).toBe("BAAI/bge-small-en-v1.5");

		const minSyncDir = join(workspacePath, ".autorag", "minsync", ".minsync");
		mkdirSync(join(minSyncDir, "store", "documents.lance"), { recursive: true });
		writeFileSync(
			join(minSyncDir, "autorag-embedding-identity.json"),
			JSON.stringify({ model: "native:google/embeddinggemma-2", dimension: 768 }),
			"utf8",
		);
		const info = inspectMinSyncLanceDb(workspacePath);
		expect(info.ok).toBe(true);
		expect(info.modelId).toBe("google/embeddinggemma-2");

		const customBundle = join(root, "eg2-auto.htmem");
		const capturedArgsPath = join(root, "eg2-args.txt");
		const mockPython = createMockPythonTrainer(root, capturedArgsPath);
		const res = await trainHtMemBundle({
			workspacePath,
			bundlePath: customBundle,
			pythonPath: mockPython,
			backbone: "native-multimodal:google/embeddinggemma-2",
			saturationValThreshold: 0.95,
			coldOnly: true,
		});
		expect(res.ok).toBe(true);
		const forwarded = readFileSync(capturedArgsPath, "utf8").trim().split("\n");
		const devIdx = forwarded.indexOf("--device");
		expect(forwarded[devIdx + 1]).toBe("auto");
		const bbIdx = forwarded.indexOf("--backbone");
		expect(forwarded[bbIdx + 1]).toBe("google/embeddinggemma-2");
		const satIdx = forwarded.indexOf("--saturation-val-threshold");
		expect(forwarded[satIdx + 1]).toBe("0.95");
	});
});
