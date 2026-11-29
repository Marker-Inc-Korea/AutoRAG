import { chmodSync, existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { main } from "../../src/cli/index.ts";
import { MinSyncClient } from "../../src/minsync/client.ts";
import { loadMirrorIndex } from "../../src/mirror/index.ts";
import { RetrievalEngine } from "../../src/retrieval/engine.ts";
import { fakeMinSyncStageSimulatorPath, writeFakeMinSyncExecutable } from "../helpers/fake-minsync.ts";

function writeConfig(root: string, configPath: string, model = false): void {
	const docs = join(root, "docs");
	mkdirSync(docs, { recursive: true });
	writeFileSync(join(docs, "note.md"), "Lifecycle fixture\n");
	writeFileSync(
		configPath,
		JSON.stringify({
			searchPaths: [docs],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			...(model ? { model: { provider: "invalid-provider", id: "invalid-model" } } : {}),
			minSync: { autoInstall: false },
			jikji: false,
			everything: false,
			fsearch: false,
		}),
	);
}

describe("autorag lite lifecycle dispatch", () => {
	beforeAll(() => {
		// Successful refreshes need a MinSync that writes the workspace config and cursor.
		const bin = mkdtempSync(join(tmpdir(), "autorag-lite-minsync-"));
		writeFakeMinSyncExecutable(bin);
		const previousPath = process.env.PATH;
		process.env.PATH = `${bin}${delimiter}${previousPath ?? ""}`;
		return () => {
			if (previousPath === undefined) delete process.env.PATH;
			else process.env.PATH = previousPath;
			rmSync(bin, { recursive: true, force: true });
		};
	});

	afterEach(() => {
		vi.restoreAllMocks();
	});

	it("routes init and status without model resolution", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-lite-lifecycle-"));
		const configPath = join(root, "config.json");
		const docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		writeFileSync(join(docs, "note.md"), "Lifecycle fixture\n");
		const out = vi.spyOn(process.stdout, "write").mockReturnValue(true);
		try {
			expect(await main(["lite", "init", "--config", configPath, "--search-paths", docs])).toBe(0);
			writeConfig(root, configPath, true);
			expect(await main(["lite", "status", "--config", configPath, "--json"])).toBe(0);
			expect(String(out.mock.calls.at(-1)?.[0] ?? "")).toContain('"state"');
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("returns exit 2 for lite config resolution failures", async () => {
		const err = vi.spyOn(process.stderr, "write").mockReturnValue(true);
		const code = await main([
			"lite",
			"retrieve",
			"query",
			"--config",
			"/definitely/missing/autorag-config.json",
			"--json",
		]);
		expect(code).toBe(2);
		expect(String(err.mock.calls.at(-1)?.[0] ?? "")).toContain("Config file not found");
	});

	it("exits 1 in both output modes when the MinSync preflight fails", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-lite-refresh-failure-"));
		const configPath = join(root, "config.json");
		const reason = "check-failed: preflight unhealthy";
		vi.spyOn(MinSyncClient.prototype, "sync").mockResolvedValue({
			ok: false,
			synced: 0,
			reason,
			workspacePath: root,
		});
		const out = vi.spyOn(process.stdout, "write").mockReturnValue(true);
		try {
			writeConfig(root, configPath);
			const args = ["lite", "refresh", "--method", "minsync", "--config", configPath];
			const jsonCode = await main([...args, "--json"]);
			expect(JSON.parse(String(out.mock.calls.at(-1)?.[0]))).toMatchObject({
				ok: false,
				minsync: { ok: false, synced: 0, reason },
			});
			expect(jsonCode).toBe(1);

			const humanCode = await main(args);
			expect(String(out.mock.calls.at(-1)?.[0])).toContain(reason);
			expect(humanCode).toBe(1);
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("rejects fractional top-k values instead of truncating them", async () => {
		const err = vi.spyOn(process.stderr, "write").mockReturnValue(true);
		const code = await main(["lite", "retrieve", "query", "--top-k", "1.5", "--json"]);
		expect(code).toBe(2);
		expect(String(err.mock.calls.at(-1)?.[0] ?? "")).toContain("positive integer");
	});

	it("rejects an invalid --since/--until with the parse error verbatim before touching config", async () => {
		const err = vi.spyOn(process.stderr, "write").mockReturnValue(true);
		expect(await main(["lite", "retrieve", "query", "--since", "last month", "--json"])).toBe(2);
		expect(JSON.parse(String(err.mock.calls.at(-1)?.[0] ?? "")).error).toContain(
			'Invalid since "last month": expected an ISO-8601',
		);
		expect(await main(["lite", "retrieve", "query", "--since", "2026-10-01", "--until", "2026-09-01"])).toBe(2);
		expect(String(err.mock.calls.at(-1)?.[0] ?? "")).toMatch(/since .* must be before until/);
	});

	it("forwards --since/--until as epoch ms and reports the window, including an empty range", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-lite-window-"));
		const configPath = join(root, "config.json");
		writeConfig(root, configPath);
		const out = vi.spyOn(process.stdout, "write").mockReturnValue(true);
		try {
			expect(await main(["lite", "refresh", "--config", configPath, "--json"])).toBe(0);
			const retrieve = vi.spyOn(RetrievalEngine.prototype, "retrieve").mockResolvedValue({
				results: [],
				diagnostics: [],
				unsearched: [],
				window: {
					since: Date.UTC(2026, 8, 1),
					until: Date.UTC(2026, 9, 1),
					examined: 12,
					matched: 0,
					untimed: 0,
					ceilingHit: true,
					fetchDepth: 50,
				},
			});

			expect(
				await main([
					"lite",
					"retrieve",
					"query",
					"--config",
					configPath,
					"--since",
					"2026-09-01T00:00:00Z",
					"--until",
					"2026-10-01T00:00:00Z",
					"--json",
				]),
			).toBe(0);

			expect(retrieve.mock.calls.at(-1)?.[1]).toMatchObject({
				since: Date.UTC(2026, 8, 1),
				until: Date.UTC(2026, 9, 1),
			});
			const envelope = JSON.parse(String(out.mock.calls.at(-1)?.[0] ?? ""));
			expect(envelope.results).toEqual([]);
			expect(envelope.window).toEqual({
				since: "2026-09-01T00:00:00.000Z",
				until: "2026-10-01T00:00:00.000Z",
				examined: 12,
				matched: 0,
				untimed: 0,
				ceilingHit: true,
				fetchDepth: 50,
			});

			// Human output says why the list is empty, not just "no results".
			expect(await main(["lite", "retrieve", "query", "--config", configPath, "--since", "2026-09-01"])).toBe(0);
			expect(String(out.mock.calls.at(-1)?.[0] ?? "")).toContain("Nothing in this time range");
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("omits window from the envelope when the query had none", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-lite-nowindow-"));
		const configPath = join(root, "config.json");
		writeConfig(root, configPath);
		const out = vi.spyOn(process.stdout, "write").mockReturnValue(true);
		try {
			expect(await main(["lite", "refresh", "--config", configPath, "--json"])).toBe(0);
			expect(await main(["lite", "retrieve", "query", "--config", configPath, "--json"])).toBe(0);
			expect(JSON.parse(String(out.mock.calls.at(-1)?.[0] ?? ""))).not.toHaveProperty("window");
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("does not treat a datasource-only refresh as a parsed index refresh", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-lite-readiness-"));
		const configPath = join(root, "config.json");
		writeConfig(root, configPath);
		const out = vi.spyOn(process.stdout, "write").mockReturnValue(true);
		try {
			expect(await main(["lite", "refresh", "--method", "datasources", "--config", configPath, "--json"])).toBe(0);
			expect(await main(["lite", "retrieve", "query", "--config", configPath, "--json"])).toBe(2);
			expect(String(out.mock.calls.at(-1)?.[0] ?? "")).toContain('"index-not-ready"');
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("reports staleness without blocking retrieval, and --strict keeps the hard failure", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-lite-stale-"));
		const configPath = join(root, "config.json");
		writeConfig(root, configPath);
		const out = vi.spyOn(process.stdout, "write").mockReturnValue(true);
		try {
			expect(await main(["lite", "refresh", "--config", configPath, "--json"])).toBe(0);
			writeFileSync(join(root, "docs", "note.md"), "Changed after refresh\n");

			// Default: answer from the index and report the staleness it is answering past.
			expect(await main(["lite", "retrieve", "query", "--config", configPath, "--json"])).toBe(0);
			const envelope = JSON.parse(String(out.mock.calls.at(-1)?.[0] ?? ""));
			expect(envelope).toMatchObject({ ok: true, query: "query", stale: true });
			expect(envelope.diagnostics).toContainEqual({
				code: "stale-index",
				severity: "warning",
				message: expect.any(String),
				source: "/docs/note.md",
				reason: "mtime-and-size-changed",
				action: "refresh",
			});

			// --strict keeps the previous fail-closed contract for callers that need it.
			expect(await main(["lite", "retrieve", "query", "--config", configPath, "--strict", "--json"])).toBe(2);
			const strict = JSON.parse(String(out.mock.calls.at(-1)?.[0] ?? ""));
			expect(strict.ok).toBe(false);
			expect(strict.diagnostics[0]).toMatchObject({
				code: "index-not-ready",
				source: "/docs/note.md",
				reason: "mtime-and-size-changed",
				action: "refresh",
			});
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("reports retrieval surfaces that were not searched in --json without --debug", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-lite-unsearched-"));
		const configPath = join(root, "config.json");
		writeConfig(root, configPath);
		const out = vi.spyOn(process.stdout, "write").mockReturnValue(true);
		try {
			expect(await main(["lite", "refresh", "--config", configPath, "--json"])).toBe(0);

			// A healthy run states the contract explicitly: nothing was skipped.
			expect(await main(["lite", "retrieve", "query", "--config", configPath, "--json"])).toBe(0);
			expect(JSON.parse(String(out.mock.calls.at(-1)?.[0] ?? "")).unsearched).toEqual([]);

			// Local MinSync skipped (index sync holds the lock) while a datasource still answers.
			vi.spyOn(RetrievalEngine.prototype, "retrieve").mockResolvedValue({
				results: [
					{
						id: "discord:1",
						content: "datasource hit",
						source: "/discord/guild/chunks/1",
						score: 1,
						metadata: { method: "discord-hybrid" },
					},
				],
				diagnostics: [
					{
						code: "retrieval-method-failed",
						severity: "warning",
						message: 'Retrieval method "minsync" failed and was skipped: Error: another sync is in progress',
						source: "minsync",
						reason: "Error: another sync is in progress (/Users/me/corpus/.autorag/minsync)",
					},
				],
				unsearched: [
					{
						surface: "minsync",
						methods: ["hybrid", "minsync"],
						reason: "Error: another sync is in progress (/Users/me/corpus/.autorag/minsync)",
					},
				],
			});

			expect(await main(["lite", "retrieve", "query", "--config", configPath, "--json"])).toBe(0);
			const envelope = JSON.parse(String(out.mock.calls.at(-1)?.[0] ?? ""));
			expect(envelope.ok).toBe(true);
			expect(envelope.results).toHaveLength(1);
			// The underlying error reaches the caller verbatim, real paths included.
			expect(envelope.unsearched).toEqual([
				{
					surface: "minsync",
					methods: ["hybrid", "minsync"],
					reason: "Error: another sync is in progress (/Users/me/corpus/.autorag/minsync)",
				},
			]);
			expect(envelope.diagnostics).toContainEqual(
				expect.objectContaining({
					code: "retrieval-method-failed",
					reason: "Error: another sync is in progress (/Users/me/corpus/.autorag/minsync)",
				}),
			);

			// Human output warns about the skip without --debug.
			expect(await main(["lite", "retrieve", "query", "--config", configPath])).toBe(0);
			const human = String(out.mock.calls.at(-1)?.[0] ?? "");
			expect(human).toContain(
				"warning: not searched: minsync (hybrid, minsync): Error: another sync is in progress (/Users/me/corpus/.autorag/minsync)",
			);
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("refreshes first on request and then reports the corpus current", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-lite-refresh-first-"));
		const configPath = join(root, "config.json");
		writeConfig(root, configPath);
		const out = vi.spyOn(process.stdout, "write").mockReturnValue(true);
		try {
			expect(await main(["lite", "refresh", "--config", configPath, "--json"])).toBe(0);
			writeFileSync(join(root, "docs", "note.md"), "Changed after refresh\n");

			expect(await main(["lite", "retrieve", "query", "--config", configPath, "--refresh", "--json"])).toBe(0);
			const envelope = JSON.parse(String(out.mock.calls.at(-1)?.[0] ?? ""));
			expect(envelope).toMatchObject({ ok: true, stale: false });
			expect(envelope.diagnostics).not.toContainEqual(expect.objectContaining({ code: "stale-index" }));
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});

	// The fake `minsync` is a shebang script, which Windows cannot execute.
	it.skipIf(process.platform === "win32")(
		"reports a held MinSync lock during --refresh as minsync-lock-held",
		async () => {
			const root = mkdtempSync(join(tmpdir(), "autorag-lite-refresh-lock-"));
			const configPath = join(root, "config.json");
			const binDir = join(root, "bin");
			mkdirSync(binDir, { recursive: true });
			const binary = join(binDir, "minsync");
			writeFileSync(
				binary,
				`#!/usr/bin/env node
import { mkdirSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
const args = process.argv.slice(2);
if (args[0] === "stage") {
  createRequire(import.meta.url)(${JSON.stringify(fakeMinSyncStageSimulatorPath)}).runStage({
    stateDir: args[args.indexOf("--state-dir") + 1],
  });
} else if (args[0] === "init") {
  mkdirSync(".minsync", { recursive: true });
  writeFileSync(".minsync/config.toml", "[embedder]\\nid = \\"openai\\"\\n");
  process.exit(0);
} else if (args[0] === "check" || args[0] === "sync") {
  console.error("Error: another sync is in progress");
  process.exit(3);
} else {
  process.exit(2);
}
`,
			);
			chmodSync(binary, 0o755);
			writeConfig(root, configPath);
			vi.stubEnv("PATH", `${binDir}${delimiter}${process.env.PATH ?? ""}`);
			const out = vi.spyOn(process.stdout, "write").mockReturnValue(true);
			try {
				await main(["lite", "refresh", "--config", configPath, "--json"]);

				expect(await main(["lite", "retrieve", "query", "--config", configPath, "--refresh", "--json"])).toBe(0);
				const envelope = JSON.parse(String(out.mock.calls.at(-1)?.[0] ?? ""));
				expect(envelope.diagnostics).toContainEqual(
					expect.objectContaining({ code: "minsync-lock-held", severity: "warning" }),
				);
				expect(envelope.diagnostics).not.toContainEqual(expect.objectContaining({ code: "minsync-sync-failed" }));
			} finally {
				vi.unstubAllEnvs();
				rmSync(root, { recursive: true, force: true });
			}
		},
	);

	it("reports a clean corpus as current, including a product artifact in the root", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-lite-clean-"));
		const configPath = join(root, "config.json");
		writeConfig(root, configPath);
		writeFileSync(join(root, "docs", ".jikji_agent_map.md"), "# Jikji Agent Map\n");
		const out = vi.spyOn(process.stdout, "write").mockReturnValue(true);
		try {
			expect(await main(["lite", "refresh", "--config", configPath, "--json"])).toBe(0);
			expect(await main(["lite", "retrieve", "query", "--config", configPath, "--json"])).toBe(0);
			const envelope = JSON.parse(String(out.mock.calls.at(-1)?.[0] ?? ""));
			expect(envelope).toMatchObject({ ok: true, stale: false });
			const index = loadMirrorIndex(root);
			expect(index.entries["/docs/.jikji_agent_map.md"]).toBeUndefined();
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("routes refresh, watch, and index with path-opaque output", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-lite-lifecycle-"));
		const configPath = join(root, "config.json");
		writeConfig(root, configPath);
		const out = vi.spyOn(process.stdout, "write").mockReturnValue(true);
		try {
			expect(await main(["lite", "refresh", "--config", configPath, "--json"])).toBe(0);
			expect(await main(["lite", "watch", "--once", "--config", configPath, "--json"])).toBe(0);
			mkdirSync(join(root, ".autorag", "parsed"), { recursive: true });
			writeFileSync(join(root, ".autorag", "parsed", "index.json"), "{}\n");
			expect(await main(["lite", "index", "reset", "--yes", "--config", configPath, "--json"])).toBe(0);
			expect(existsSync(join(root, ".autorag", "parsed"))).toBe(false);
			expect(out.mock.calls.map((call) => String(call[0] ?? "")).join("\n")).not.toContain("indexPath");
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("routes duplicates and model-free health, and no longer routes a datasource UI", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-lite-lifecycle-"));
		const configPath = join(root, "config.json");
		writeConfig(root, configPath, true);
		const out = vi.spyOn(process.stdout, "write").mockReturnValue(true);
		const err = vi.spyOn(process.stderr, "write").mockReturnValue(true);
		try {
			expect(await main(["lite", "ui", "--config", configPath, "--port", "-1"])).toBe(2);
			// The pre-removal UI command rejected the negative port before binding a socket, so this
			// invocation cannot hang whichever branch answers it.
			expect(String(err.mock.calls.at(-1)?.[0] ?? "")).toContain("Unknown lite subcommand: ui");
			expect(await main(["lite", "duplicates", "--config", join(root, "missing.json"), "--json"])).toBe(2);
			expect(String(err.mock.calls.at(-1)?.[0] ?? "")).toContain("Config file not found");
			expect(await main(["lite", "health", "--config", configPath, "--json"])).toBe(0);
			const health = String(out.mock.calls.at(-1)?.[0] ?? "");
			expect(health).toContain('"state"');
			expect(health).not.toContain("model_resolution");
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});
});
