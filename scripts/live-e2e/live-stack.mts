import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, realpathSync, rmSync, utimesSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { AutoRAGAgent, type AutoRAGRefreshProgress } from "../../src/agent/agent.ts";
import { QWEN3_QUERY_PREFIX } from "../../src/embedding/prefixes.ts";
import {
	assertKoreanLexicalHit,
	assertLiteRetrieveHealthy,
	assertLiteRetrieveReportsSkippedSurface,
	assertLiteRetrieveWindowExcludes,
	buildLiveStackOptions,
	REPO_ROOT,
} from "./workflow.mjs";

const args = process.argv.slice(2);
const value = (name: string): string => {
	const index = args.indexOf(name);
	const result = index >= 0 ? args[index + 1] : undefined;
	if (!result) throw new Error(`missing ${name}`);
	return resolve(result);
};
const root = value("--root");
const workspace = value("--workspace");
const mode = args.includes("--mode") ? args[args.indexOf("--mode") + 1] : "warm";
if (mode !== "cold" && mode !== "warm") throw new Error("invalid mode");

const source = realpathSync(join(root, "corpus", "sample.txt"));
const cursorPath = join(workspace, ".minsync", "cursor.json");
const cursorExistedBefore = existsSync(cursorPath);
const agent = new AutoRAGAgent(buildLiveStackOptions(root, workspace));
const minsyncProgress: AutoRAGRefreshProgress[] = [];
const persistedMinsyncProgress: { synced?: number; total?: number }[] = [];
const refresh = await agent.refresh(mode === "cold", {
	methods: ["parsed", "minsync"],
	onProgress: (event) => {
		if (event.phase !== "minsync") return;
		minsyncProgress.push({ ...event });
		const marker = JSON.parse(readFileSync(join(workspace, ".autorag", "refresh-progress.json"), "utf8"));
		persistedMinsyncProgress.push({ ...marker.minsync });
	},
});
if (refresh.minsync?.ok !== true) throw new Error(`minsync-${refresh.minsync?.reason ?? "unready"}`);
if (minsyncProgress.length < 2 || !minsyncProgress.some((event) => event.processed > 0)) {
	throw new Error("minsync-progress-not-observed");
}
if (
	persistedMinsyncProgress.length !== minsyncProgress.length ||
	persistedMinsyncProgress.some(
		(event, index) =>
			event.synced !== minsyncProgress[index].processed || event.total !== minsyncProgress[index].total,
	)
) {
	throw new Error("minsync-progress-persistence-mismatch");
}
if (!existsSync(cursorPath)) throw new Error("minsync-cursor-missing");
{
	const minsyncExecutable = process.platform === "win32" ? "minsync.exe" : "minsync";
	const cachedMinsync = join(workspace, ".autorag", "bin", minsyncExecutable);
	const koreanQuery = spawnSync(
		existsSync(cachedMinsync) ? cachedMinsync : minsyncExecutable,
		["query", "--mode", "sparse", "--format", "json", "-k", "5", "인증서"],
		{ cwd: workspace, encoding: "utf8", timeout: 60_000 },
	);
	if (koreanQuery.status !== 0) throw new Error(`korean-lexical-query-exit-${koreanQuery.status}`);
	assertKoreanLexicalHit(koreanQuery.stdout, "korean-policy.txt");
}
const hits = await agent.retrieve("semantic question about the sample corpus", { topK: 5 });
const hit = hits.find((result) => result.source === resolve(source));
if (!hit) throw new Error("semantic-hit-source-mismatch");
if (!existsSync(hit.source)) throw new Error("source-missing");
const content = readFileSync(hit.source, "utf8");
if (content.length === 0) throw new Error("source-empty");

const QUERY = "semantic question about the sample corpus";

function writeConfig(path: string, embedderOverride: Record<string, unknown> = {}): string {
	const base = buildLiveStackOptions(root, workspace);
	const minSync = base.minSync === false || base.minSync === undefined ? {} : base.minSync;
	const config = {
		...base,
		minSync: { ...minSync, embedder: { ...minSync.embedder, ...embedderOverride } },
	};
	writeFileSync(path, `${JSON.stringify(config, null, 2)}\n`);
	return path;
}

async function startOpenAiStub(dimension: number) {
	const child = spawn("node", [join(REPO_ROOT, "scripts", "live-e2e", "openai-stub.mjs"), String(dimension)], {
		stdio: ["ignore", "pipe", "inherit"],
	});
	let output = "";
	const port = await new Promise<number>((resolvePort, reject) => {
		child.stdout.setEncoding("utf8");
		child.stdout.on("data", (chunk: string) => {
			output += chunk;
			const line = output.split("\n").find((candidate) => candidate.startsWith("{") && candidate.includes("port"));
			if (line !== undefined) resolvePort((JSON.parse(line) as { port: number }).port);
		});
		child.once("error", reject);
		child.once("exit", (code) => reject(new Error(`openai-stub-exited-${code}`)));
	});
	return {
		baseUrl: `http://127.0.0.1:${port}`,
		stop: () =>
			new Promise<number>((resolveStop) => {
				child.removeAllListeners("exit");
				child.stdout.on("data", () => {
					const done = output.split("\n").find((candidate) => candidate.includes("requests"));
					if (done !== undefined) resolveStop((JSON.parse(done) as { requests: number }).requests);
				});
				child.once("exit", () => {
					const done = output.split("\n").find((candidate) => candidate.includes("requests"));
					resolveStop(done === undefined ? 0 : (JSON.parse(done) as { requests: number }).requests);
				});
				child.kill("SIGTERM");
			}),
	};
}

function runLiteRetrieve(configPath: string, extraArgs: readonly string[] = [], env: NodeJS.ProcessEnv = process.env) {
	const run = spawnSync(
		"bun",
		["src/cli/index.ts", "lite", "retrieve", QUERY, "--config", configPath, ...extraArgs],
		{ cwd: REPO_ROOT, env, encoding: "utf8", timeout: 5 * 60 * 1000 },
	);
	return { exitCode: run.status ?? 1, stdout: run.stdout ?? "", stderr: run.stderr ?? "" };
}

const healthyConfig = writeConfig(join(workspace, "lite-retrieve.json"));
const healthyRun = runLiteRetrieve(healthyConfig, ["--json"]);
if (healthyRun.exitCode !== 0) throw new Error(`lite-retrieve-exit-${healthyRun.exitCode}`);
const healthyEnvelope = JSON.parse(healthyRun.stdout);
assertLiteRetrieveHealthy(healthyEnvelope, resolve(source));

let embedderDown:
	| {
			exitCode: number;
			ok: boolean;
			unsearched: unknown;
			diagnostics: unknown;
			skippedSurface: string;
			skippedMethods: readonly string[];
			reasonVerbatim: string;
			humanWarningWithoutDebug: readonly string[];
	  }
	| undefined;

const remoteWorkspace = join(workspace, "remote-embedder");
const remoteCorpus = join(remoteWorkspace, "corpus");
mkdirSync(remoteCorpus, { recursive: true });
rmSync(join(remoteCorpus, "sample.txt"), { force: true });
writeFileSync(join(remoteCorpus, "sample.txt"), readFileSync(source));
const stub = await startOpenAiStub(1024);
process.env.AUTORAG_LIVE_E2E_REMOTE_KEY = "live-e2e-placeholder";
const remoteEmbedder = {
	id: "openai:stub-embedding",
	baseUrl: stub.baseUrl,
	apiKeyEnv: "AUTORAG_LIVE_E2E_REMOTE_KEY",
	dimension: 1024,
	timeoutMs: 5_000,
};
const remoteOptions = {
	...buildLiveStackOptions(root, remoteWorkspace),
	searchPaths: [remoteCorpus],
	minSync: { workspacePath: remoteWorkspace, autoInstall: true, embedder: remoteEmbedder },
};
const remoteConfig = join(remoteWorkspace, "config.json");
const remoteEnv: NodeJS.ProcessEnv = { ...process.env };
for (const name of ["AUTORAG_WORKSPACE", "AUTORAG_SEARCH_PATHS", "AUTORAG_MEMORY_PATH", "AUTORAG_CONFIG"]) delete remoteEnv[name];
writeFileSync(remoteConfig, `${JSON.stringify(remoteOptions, null, 2)}\n`);
const remoteAgent = new AutoRAGAgent(remoteOptions);
const remoteRefresh = await remoteAgent.refresh(true, { methods: ["parsed", "minsync"] });
if (remoteRefresh.minsync?.ok !== true) throw new Error(`remote-embedder-sync-${remoteRefresh.minsync?.reason ?? "unready"}`);
const remoteHealthy = runLiteRetrieve(remoteConfig, ["--json"], remoteEnv);
if (remoteHealthy.exitCode !== 0) throw new Error(`remote-retrieve-exit-${remoteHealthy.exitCode}`);
assertLiteRetrieveHealthy(JSON.parse(remoteHealthy.stdout), realpathSync(join(remoteCorpus, "sample.txt")));
const stubRequests = await stub.stop();
if (stubRequests === 0) throw new Error("remote-embedder-never-called");

const degradedRun = runLiteRetrieve(remoteConfig, ["--json"], remoteEnv);
if (degradedRun.exitCode !== 0) throw new Error(`lite-retrieve-degraded-exit-${degradedRun.exitCode}`);
const degradedEnvelope = JSON.parse(degradedRun.stdout);
const skipped = assertLiteRetrieveReportsSkippedSurface(degradedEnvelope, "minsync");

const degradedHuman = runLiteRetrieve(remoteConfig, [], remoteEnv);
if (!degradedHuman.stdout.includes("warning: not searched: minsync")) {
	throw new Error("lite-retrieve-human-skip-missing");
}
embedderDown = {
	exitCode: degradedRun.exitCode,
	ok: degradedEnvelope.ok,
	unsearched: degradedEnvelope.unsearched,
	diagnostics: degradedEnvelope.diagnostics,
	skippedSurface: skipped.surface,
	skippedMethods: skipped.methods,
	reasonVerbatim: skipped.reason,
	humanWarningWithoutDebug: degradedHuman.stdout
		.split("\n")
		.filter((line: string) => line.startsWith("warning: not searched:")),
};

const datedWorkspace = join(workspace, "dated-window");
const datedCorpus = join(datedWorkspace, "corpus");
rmSync(datedWorkspace, { recursive: true, force: true });
mkdirSync(datedCorpus, { recursive: true });
const datedFiles = [
	["refund-july.txt", "Refund exceptions require director approval before payout. Refund exceptions need director approval.", "2026-07-10T12:00:00Z"],
	["refund-august.txt", "Finance acknowledged that refund exceptions require director approval in the August review.", "2026-08-10T12:00:00Z"],
	["refund-september.txt", "The September revision keeps director approval for refund exceptions.", "2026-09-10T12:00:00Z"],
] as const;
for (const [name, text, modified] of datedFiles) {
	const path = join(datedCorpus, name);
	writeFileSync(path, `${text}\n`);
	utimesSync(path, new Date(modified), new Date(modified));
}
const datedOptions = {
	...buildLiveStackOptions(root, datedWorkspace),
	searchPaths: [datedCorpus],
	minSync: { ...buildLiveStackOptions(root, datedWorkspace).minSync, workspacePath: datedWorkspace },
};
const datedConfig = join(datedWorkspace, "config.json");
writeFileSync(datedConfig, `${JSON.stringify(datedOptions, null, 2)}\n`);
const datedEnv: NodeJS.ProcessEnv = { ...process.env };
for (const name of ["AUTORAG_WORKSPACE", "AUTORAG_SEARCH_PATHS", "AUTORAG_MEMORY_PATH", "AUTORAG_CONFIG"]) delete datedEnv[name];
const datedRefresh = await new AutoRAGAgent(datedOptions).refresh(true, { methods: ["parsed", "minsync"] });
if (datedRefresh.minsync?.ok !== true) throw new Error(`dated-window-sync-${datedRefresh.minsync?.reason ?? "unready"}`);
const datedQuery = ["lite", "retrieve", "refund exceptions director approval", "--config", datedConfig, "--top-k", "10", "--json"];
const runDated = (extra: readonly string[]) => {
	const run = spawnSync("bun", ["src/cli/index.ts", ...datedQuery, ...extra], {
		cwd: REPO_ROOT,
		env: datedEnv,
		encoding: "utf8",
		timeout: 5 * 60 * 1000,
	});
	if (run.status !== 0) throw new Error(`dated-window-retrieve-exit-${run.status}`);
	return JSON.parse(run.stdout ?? "{}");
};
const datedUnwindowed = runDated([]);
const datedWindowed = runDated(["--since", "2026-08-01", "--until", "2026-09-01"]);
const datedExcluded = realpathSync(join(datedCorpus, "refund-july.txt"));
const datedKept = realpathSync(join(datedCorpus, "refund-august.txt"));
assertLiteRetrieveWindowExcludes(datedUnwindowed, datedWindowed, datedExcluded, datedKept);
const datedEmpty = runDated(["--since", "2025-01-01", "--until", "2026-01-01"]);
if (datedEmpty.results.length !== 0 || datedEmpty.window?.matched !== 0 || datedEmpty.window?.examined < 1) {
	throw new Error("dated-window-empty-range-not-explicit");
}

const status = await agent.getRefreshStatus();
const result = {
	mode,
	refresh: {
		parsed: { scanned: refresh.scanned, written: refresh.written, skipped: refresh.skipped },
		minsync: refresh.minsync,
		minsyncProgress,
		persistedMinsyncProgress,
	},
	cursorPath: resolve(cursorPath),
	cursorExists: true,
	koreanLexical: { status: "PASS", query: "인증서", fixture: "korean-policy.txt" },
	hit: { source: hit.source, sourceAbsolute: true, sourceExists: true, sourceReadable: true, score: hit.score },
	status: { state: status.state, stale: status.stale, components: status.components },
	timeWindow: {
		status: "PASS",
		unwindowedFirst: "refund-july.txt",
		excludedByWindow: "refund-july.txt",
		windowedResults: datedWindowed.results.map((item: { source: string }) => item.source),
		window: datedWindowed.window,
		emptyRange: datedEmpty.window,
	},
	liteRetrieve: {
		healthy: {
			exitCode: healthyRun.exitCode,
			ok: healthyEnvelope.ok,
			stale: healthyEnvelope.stale,
			resultCount: healthyEnvelope.results.length,
			unsearched: healthyEnvelope.unsearched,
			sourceMatched: resolve(source),
		},
		...(embedderDown !== undefined ? { embedderDown } : {}),
	},
	embedding: {
		endpoint: process.env.AUTORAG_EMBED_ENDPOINT,
		model: "Qwen/Qwen3-Embedding-0.6B",
		dimension: 1024,
		queryPrefix: QWEN3_QUERY_PREFIX,
		passagePrefix: "",
		loopbackOnly: true,
	},
	openaiKeyPresent: Boolean(process.env.OPENAI_API_KEY || process.env.AUTORAG_OPENAI_API_KEY),
	incremental: mode === "warm" && cursorExistedBefore && refresh.written === 0,
	fullSync: !cursorExistedBefore,
};
writeFileSync(join(workspace, "live-stack-result.json"), `${JSON.stringify(result, null, 2)}\n`);
