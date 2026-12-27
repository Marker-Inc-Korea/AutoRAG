import { spawnSync } from "node:child_process";
import { chmodSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

const CLI = fileURLToPath(new URL("../../src/cli/index.ts", import.meta.url));

let root: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-htmem-cli-e2e-"));
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

function createExecutableStub(dir: string, name: string, scriptBody: string): string {
	const jsPath = join(dir, `${name}.mjs`);
	writeFileSync(jsPath, scriptBody, "utf8");
	if (process.platform === "win32") {
		const cmdPath = join(dir, `${name}.cmd`);
		writeFileSync(cmdPath, `@echo off\r\n"${process.execPath}" "${jsPath}" %*\r\n`, "utf8");
		return cmdPath;
	}
	const shPath = join(dir, `${name}.sh`);
	writeFileSync(shPath, `#!/bin/sh\nexec "${process.execPath}" "${jsPath}" "$@"\n`, "utf8");
	chmodSync(shPath, 0o755);
	return shPath;
}

function runAutoragCli(args: readonly string[], envOverrides: Record<string, string>) {
	return spawnSync("bun", ["run", CLI, ...args], {
		cwd: root,
		env: {
			...process.env,
			...envOverrides,
		},
		encoding: "utf8",
		timeout: 30_000,
	});
}

describe("live-e2e: autorag htmem CLI flags", () => {
	it("runs autorag htmem train with all flags in a real child process and persists config on --enable", () => {
		const homeDir = join(root, ".autorag-home");
		const configPath = join(homeDir, "config.json");
		const workspacePath = join(root, "ws");
		const docsDir = join(root, "docs");
		const bundlePath = join(root, "trained.htmem");
		const capturedArgsPath = join(root, "captured-args.json");

		mkdirSync(homeDir, { recursive: true });
		mkdirSync(docsDir, { recursive: true });
		mkdirSync(join(workspacePath, ".autorag", "minsync", ".minsync", "store", "documents.lance"), {
			recursive: true,
		});
		writeFileSync(
			join(workspacePath, ".autorag", "minsync", ".minsync", "autorag-embedding-identity.json"),
			JSON.stringify({ model: "google/embeddinggemma-2", dimension: 768 }),
			"utf8",
		);
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [docsDir],
				workspacePath,
				memoryPath: join(homeDir, "memory.json"),
			}),
			"utf8",
		);

		const trainerStub = createExecutableStub(
			root,
			"fake-python",
			`import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
const argv = process.argv.slice(2);
writeFileSync(${JSON.stringify(capturedArgsPath)}, JSON.stringify(argv), "utf8");
const outIdx = argv.indexOf("--out-bundle");
const outDir = argv[outIdx + 1];
mkdirSync(outDir, { recursive: true });
writeFileSync(join(outDir, "manifest.json"), JSON.stringify({ schema_version: 1, backbone: "google/embeddinggemma-2", head_type: "query_lora", n_docs: 2, dim: 768 }));
writeFileSync(join(outDir, "index.htmm"), "HTMM");
writeFileSync(join(outDir, "doc_ids.json"), JSON.stringify(["doc-a"]));
console.log(JSON.stringify({ backbone: "google/embeddinggemma-2", architecture: "query_lora", n_docs: 2, dim: 768, has_sparse: true, n_queries_matched: 0, selected_mode: "cold", trainer: "query_lora", negative_strategy: "mix_4qhard_4kmeans", elapsed_s: 0.05 }));
`,
		);

		const htMemStub = createExecutableStub(
			root,
			"fake-htmem",
			`const cmd = process.argv[2];
if (cmd === "inspect") {
  console.log(JSON.stringify({ manifest: { schema_version: 1, backbone: "google/embeddinggemma-2", head_type: "query_lora", dim: 768 }, stats: { n_docs: 2, n_branches_actual: 1, n_leaves_total: 1 } }));
  process.exit(0);
}
if (cmd === "search-bundle") {
  console.log(JSON.stringify({ query: "refund", device: "cpu", latency_ms: 1.1, active_pct: 50, hits: [{ doc_id: "doc-a", doc_index: 0, score: 0.92 }] }));
  process.exit(0);
}
process.exit(2);
`,
		);

		const isolatedEnv = {
			AUTORAG_HOME: homeDir,
			AUTORAG_CONFIG: configPath,
			HT_MEM_BIN: htMemStub,
		};

		const train = runAutoragCli(
			[
				"htmem",
				"train",
				"--bundle",
				bundlePath,
				"--python",
				trainerStub,
				"--device",
				"cpu",
				"--epochs",
				"4",
				"--min-queries",
				"6",
				"--trainer",
				"query_lora",
				"--negative-strategy",
				"mix_4qhard_4kmeans",
				"--backbone",
				"google/embeddinggemma-2",
				"--beams",
				"4,10",
				"--cold-only",
				"--enable",
				"--json",
			],
			isolatedEnv,
		);
		expect(train.status, train.stderr).toBe(0);
		const trainJson = JSON.parse(train.stdout);
		expect(trainJson.ok).toBe(true);
		expect(trainJson.bundlePath).toBe(bundlePath);

		const capturedArgs = JSON.parse(readFileSync(capturedArgsPath, "utf8")) as string[];
		expect(capturedArgs).toEqual(
			expect.arrayContaining([
				"-m",
				"ht_mem.train_lancedb",
				"--out-bundle",
				bundlePath,
				"--device",
				"cpu",
				"--epochs",
				"4",
				"--min-queries",
				"6",
				"--trainer",
				"query_lora",
				"--negative-strategy",
				"mix_4qhard_4kmeans",
				"--backbone",
				"google/embeddinggemma-2",
				"--beams",
				"4,10",
				"--cold-only",
			]),
		);

		const persisted = JSON.parse(readFileSync(configPath, "utf8")) as { htmem?: Record<string, unknown> };
		expect(persisted.htmem).toMatchObject({
			enabled: true,
			bundlePath,
			pythonPath: trainerStub,
		});

		const status = runAutoragCli(["htmem", "status", "--json"], isolatedEnv);
		expect(status.status, status.stderr).toBe(0);
		const statusJson = JSON.parse(status.stdout);
		expect(statusJson.enabled).toBe(true);
		expect(statusJson.bundle.ok).toBe(true);
		expect(statusJson.readyToServe).toBe(true);

		const badEpochs = runAutoragCli(["htmem", "train", "--epochs", "0", "--json"], isolatedEnv);
		expect(badEpochs.status).toBe(2);
		expect(badEpochs.stderr).not.toContain("Unknown flag");

		const badTrainer = runAutoragCli(["htmem", "train", "--trainer", "invalid", "--json"], isolatedEnv);
		expect(badTrainer.status).toBe(2);
		expect(badTrainer.stderr).not.toContain("Unknown flag");
	});
});
