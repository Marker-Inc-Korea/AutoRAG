import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { AutoRAGRefreshOptions, AutoRAGRefreshResult } from "../../src/agent/agent.ts";
import { runLiteRefresh } from "../../src/cli/commands/lite-refresh.ts";
import { parseMethodFlag } from "../../src/cli/commands/refresh.ts";
import type { CommandContext } from "../../src/cli/commands/types.ts";
import { main, parseArgs } from "../../src/cli/index.ts";
import { AutoRAGLite } from "../../src/core.ts";

describe("lite refresh forwarding", () => {
	it("forwards --method and --full to the model-free runtime", async () => {
		const root = mkdtempSync(join(tmpdir(), "autorag-lite-refresh-test-"));
		writeFileSync(
			join(root, "config.json"),
			JSON.stringify({ searchPaths: [root], workspacePath: root, memoryPath: join(root, "memory.json") }),
		);
		let received: { force: boolean | undefined; options?: AutoRAGRefreshOptions } | undefined;
		vi.spyOn(AutoRAGLite.prototype, "refresh").mockImplementation(
			async (force?: boolean, options?: AutoRAGRefreshOptions): Promise<AutoRAGRefreshResult> => {
				received = { force, options };
				return { indexPath: root, scanned: 0, written: 0, deleted: 0, skipped: 0, diagnostics: [] };
			},
		);
		const output: string[] = [];
		const context: CommandContext = {
			positionals: [],
			flags: { config: join(root, "config.json"), method: "minsync,lightfind,datasources", full: true },
			json: true,
			debug: false,
			cwd: root,
			stdout: (line) => output.push(line),
			stderr: (line) => output.push(line),
		};

		expect(await runLiteRefresh(context)).toBe(0);
		expect(received?.force).toBe(true);
		expect(received?.options?.methods).toEqual(["minsync", "datasources", "lightfind"]);
		// SIGINT/SIGTERM reach the refresh through this signal; `runLiteRefresh` must always hand one over.
		expect(received?.options?.signal).toBeInstanceOf(AbortSignal);
		expect(JSON.parse(output[0] ?? "{}").ok).toBe(true);
		rmSync(root, { recursive: true, force: true });
	});
});

describe("parseArgs", () => {
	it("collects positionals in order", () => {
		const parsed = parseArgs(["search", "hello", "world"]);
		expect("error" in parsed).toBe(false);
		if ("error" in parsed) return;
		expect(parsed.positionals).toEqual(["search", "hello", "world"]);
	});

	it("treats --retry-failed as a boolean flag", () => {
		const parsed = parseArgs(["refresh", "--retry-failed", "--method", "parsed"]);
		if ("error" in parsed) throw new Error(parsed.error);
		expect(parsed.flags["retry-failed"]).toBe(true);
		expect(parsed.flags.method).toBe("parsed");
	});

	it("treats listen --no-index as a boolean flag", () => {
		const parsed = parseArgs(["listen", "--no-index"]);
		if ("error" in parsed) throw new Error(parsed.error);
		expect(parsed.flags["no-index"]).toBe(true);
	});

	it("accepts listen --translate as a value flag", () => {
		const parsed = parseArgs(["listen", "--translate", "English"]);
		if ("error" in parsed) throw new Error(parsed.error);
		expect(parsed.flags.translate).toBe("English");
		const eq = parseArgs(["listen", "--translate=Korean"]);
		if ("error" in eq) throw new Error(eq.error);
		expect(eq.flags.translate).toBe("Korean");
	});

	it("parses boolean and value flags", () => {
		const parsed = parseArgs(["refresh", "--force", "--config", "a.json", "--json"]);
		if ("error" in parsed) throw new Error(parsed.error);
		expect(parsed.flags.force).toBe(true);
		expect(parsed.flags.json).toBe(true);
		expect(parsed.flags.config).toBe("a.json");
	});

	it("parses --key=value form", () => {
		const parsed = parseArgs(["search", "--top-k=5"]);
		if ("error" in parsed) throw new Error(parsed.error);
		expect(parsed.flags["top-k"]).toBe("5");
	});

	it("collects repeated exclusions without splitting paths or changing ordinary flags", () => {
		const parsed = parseArgs([
			"init",
			"--exclude=docs/private, archived",
			"--exclude",
			"build outputs",
			"--workspace",
			"old",
			"--workspace=new",
		]);
		if ("error" in parsed) throw new Error(parsed.error);
		expect(parsed.repeatedFlags).toEqual({ exclude: ["docs/private, archived", "build outputs"] });
		expect(parsed.flags.exclude).toBe("build outputs");
		expect(parsed.flags.workspace).toBe("new");
	});

	it.each([["--exclude"], ["--exclude", "--force"], ["--exclude="], ["--exclude", ""], ["--exclude=   "]])(
		"rejects an exclusion without a non-empty path: %j",
		(...flags) => {
			expect(parseArgs(["init", ...flags])).toHaveProperty("error");
		},
	);

	it("keeps two-word command sub-words as positionals", () => {
		const parsed = parseArgs(["memory", "inspect"]);
		if ("error" in parsed) throw new Error(parsed.error);
		expect(parsed.positionals).toEqual(["memory", "inspect"]);
	});

	it("rejects an unknown flag", () => {
		const parsed = parseArgs(["refresh", "--nope"]);
		expect(parsed).toEqual({ error: "Unknown flag: --nope" });
	});

	it("rejects a value flag without a value", () => {
		const parsed = parseArgs(["search", "--scope"]);
		expect("error" in parsed).toBe(true);
	});

	it("accepts --mode as a value flag for search and tui", () => {
		const search = parseArgs(["search", "tidy folder", "--mode", "organize"]);
		if ("error" in search) throw new Error(search.error);
		expect(search.flags.mode).toBe("organize");

		const tui = parseArgs(["tui", "--mode=local"]);
		if ("error" in tui) throw new Error(tui.error);
		expect(tui.flags.mode).toBe("local");
	});

	it("accepts --method as a value flag", () => {
		const parsed = parseArgs(["refresh", "--method", "bm25,minsync"]);
		if ("error" in parsed) throw new Error(parsed.error);
		expect(parsed.flags.method).toBe("bm25,minsync");
	});

	it("accepts embedder-* value flags", () => {
		const parsed = parseArgs([
			"init",
			"--embedder-id",
			"voyageai/voyage-4-lite",
			"--embedder-dimension",
			"1024",
			"--embedder-api-key-env",
			"OPENROUTER_API_KEY",
		]);
		if ("error" in parsed) throw new Error(parsed.error);
		expect(parsed.flags["embedder-id"]).toBe("voyageai/voyage-4-lite");
		expect(parsed.flags["embedder-dimension"]).toBe("1024");
		expect(parsed.flags["embedder-api-key-env"]).toBe("OPENROUTER_API_KEY");
	});

	it("accepts the lite full-refresh and report-input flags", () => {
		const refresh = parseArgs(["lite", "refresh", "--full", "--method", "minsync,lightfind"]);
		expect("error" in refresh).toBe(false);
		if ("error" in refresh) return;
		expect(refresh.flags.full).toBe(true);
		expect(refresh.flags.method).toBe("minsync,lightfind");

		const report = parseArgs(["lite", "report", "helper query", "--input", "/tmp/report.json"]);
		expect("error" in report).toBe(false);
		if ("error" in report) return;
		expect(report.flags.input).toBe("/tmp/report.json");
	});
});

describe("parseMethodFlag", () => {
	it("accepts lightfind and includes it in all", () => {
		expect(parseMethodFlag("lightfind,parsed")).toEqual(["parsed", "lightfind"]);
		expect(parseMethodFlag("lightfind")).toEqual(["lightfind"]);
		expect(parseMethodFlag("all")).toEqual(["parsed", "minsync", "datasources", "lightfind"]);
		expect(() => parseMethodFlag("lightfnd")).toThrow(/lightfind/);
	});
});

describe("main routing", () => {
	afterEach(() => {
		vi.restoreAllMocks();
	});

	it.each([["init"], ["lite", "init"]])("forwards repeated exclusions through %j", async (...command) => {
		const root = mkdtempSync(join(tmpdir(), "autorag-init-exclude-test-"));
		try {
			vi.spyOn(process.stdout, "write").mockReturnValue(true);
			const configPath = join(root, "config.json");
			const paths = [join(root, "private, notes"), join(root, "build outputs")];
			const code = await main([
				...command,
				"--config",
				configPath,
				"--workspace",
				root,
				"--exclude",
				paths[0],
				`--exclude=${paths[1]}`,
			]);
			expect(code).toBe(0);
			expect(JSON.parse(readFileSync(configPath, "utf8")).excludePaths).toEqual(paths);
		} finally {
			rmSync(root, { recursive: true, force: true });
		}
	});

	it("prints usage and exits 0 for --help", async () => {
		const out = vi.spyOn(process.stdout, "write").mockReturnValue(true);
		const code = await main(["--help"]);
		expect(code).toBe(0);
		expect(out).toHaveBeenCalled();
		expect(String(out.mock.calls[0]?.[0])).toContain("Usage: autorag");
	});

	it("prints usage and exits 0 with no command", async () => {
		vi.spyOn(process.stdout, "write").mockReturnValue(true);
		expect(await main([])).toBe(0);
	});

	it("exits 2 for an unknown command", async () => {
		const err = vi.spyOn(process.stderr, "write").mockReturnValue(true);
		const code = await main(["frobnicate"]);
		expect(code).toBe(2);
		expect(String(err.mock.calls[0]?.[0])).toContain("Unknown command");
	});

	it("exits 2 for an unknown flag", async () => {
		vi.spyOn(process.stderr, "write").mockReturnValue(true);
		expect(await main(["refresh", "--bogus"])).toBe(2);
	});
});

describe("retired datasource UI surface", () => {
	afterEach(() => {
		vi.restoreAllMocks();
	});

	it("retires the datasource UI command surface", async () => {
		const help = captureStdio();
		expect(await main(["--help"])).toBe(0);
		expect(help.stdout()).not.toMatch(/^\s*ui\s/m);
		expect(help.stdout()).not.toContain("--no-open");
		vi.restoreAllMocks();

		const unknown = captureStdio();
		expect(await main(["ui"])).toBe(2);
		expect(unknown.stderr()).toContain("Unknown command: ui");
		vi.restoreAllMocks();

		const liteUnknown = captureStdio();
		expect(await main(["lite", "ui"])).toBe(2);
		expect(liteUnknown.stderr()).toContain("Unknown lite subcommand: ui");
	});
});

describe("parseArgs health flags", () => {
	it("accepts health as a command", () => {
		const parsed = parseArgs(["health"]);
		if ("error" in parsed) throw new Error(parsed.error);
		expect(parsed.positionals).toEqual(["health"]);
	});

	it("accepts duplicates as a command", () => {
		const parsed = parseArgs(["duplicates"]);
		if ("error" in parsed) throw new Error(parsed.error);
		expect(parsed.positionals).toEqual(["duplicates"]);
	});

	it("accepts evidence result selection", () => {
		const parsed = parseArgs(["evidence", "session-1", "--result", "2", "--json"]);
		if ("error" in parsed) throw new Error(parsed.error);
		expect(parsed.positionals).toEqual(["evidence", "session-1"]);
		expect(parsed.flags.result).toBe("2");
	});

	it("accepts --skip-probes as a boolean flag", () => {
		const parsed = parseArgs(["health", "--skip-probes"]);
		if ("error" in parsed) throw new Error(parsed.error);
		expect(parsed.flags["skip-probes"]).toBe(true);
	});

	it("accepts --timeout-ms as a value flag", () => {
		const parsed = parseArgs(["health", "--timeout-ms", "5000"]);
		if ("error" in parsed) throw new Error(parsed.error);
		expect(parsed.flags["timeout-ms"]).toBe("5000");
	});

	it("accepts --timeout-ms=value form", () => {
		const parsed = parseArgs(["health", "--timeout-ms=8000"]);
		if ("error" in parsed) throw new Error(parsed.error);
		expect(parsed.flags["timeout-ms"]).toBe("8000");
	});

	it("rejects --doctor (no alias added)", () => {
		const parsed = parseArgs(["doctor"]);
		// doctor is not a command; it's an unknown positional but parseArgs
		// does not reject unknown commands (only unknown flags). The main
		// router rejects it. Verify doctor is not in COMMANDS by checking
		// that main returns 2 for it.
		expect("error" in parsed).toBe(false);
	});
});

describe("main health routing", () => {
	afterEach(() => {
		vi.restoreAllMocks();
	});

	it("rejects doctor as an unknown command (no alias)", async () => {
		const err = vi.spyOn(process.stderr, "write").mockReturnValue(true);
		const code = await main(["doctor"]);
		expect(code).toBe(2);
		expect(String(err.mock.calls[0]?.[0])).toContain("Unknown command");
	});

	it("includes health in the usage text", async () => {
		const out = vi.spyOn(process.stdout, "write").mockReturnValue(true);
		await main(["--help"]);
		const usage = String(out.mock.calls[0]?.[0]);
		expect(usage).toContain("health");
		expect(usage).toContain("--skip-probes");
		expect(usage).toContain("--timeout-ms");
		expect(usage).toContain("duplicates");
		expect(usage).toContain("evidence <session>");
	});

	it("advertises and dispatches the lite headless namespace", async () => {
		const out = vi.spyOn(process.stdout, "write").mockReturnValue(true);
		const err = vi.spyOn(process.stderr, "write").mockReturnValue(true);
		const code = await main(["lite", "retrieve", "helper function", "--help"]);
		const usage = String(out.mock.calls[0]?.[0] ?? "");
		expect(code).toBe(0);
		expect(usage).toContain("lite retrieve");
		expect(usage).toContain("lite report");
		expect(usage).toContain("lite init");
		expect(usage).toContain("lite health");
		expect(String(err.mock.calls[0]?.[0] ?? "")).not.toContain("Unknown command");
	});
});

/** The version the published package reports is the one in package.json. */
const packageVersion = (
	JSON.parse(readFileSync(new URL("../../package.json", import.meta.url), "utf8")) as { version: string }
).version;

/** Every command except `lite`, which owns its own usage renderer. */
const COMMANDS_WITH_OWN_HELP = [
	"init",
	"setup",
	"refresh",
	"status",
	"search",
	"evidence",
	"memory",
	"index",
	"watch",
	"listen",
	"health",
	"duplicates",
	"tui",
	"models",
] as const;

/** Tokens each command's own help must name so it cannot be the global list. */
const COMMAND_HELP_TOKENS: Record<(typeof COMMANDS_WITH_OWN_HELP)[number], readonly string[]> = {
	init: ["--search-paths", "--workspace", "--memory-path", "--force"],
	setup: ["--search-paths", "--workspace", "--format json"],
	refresh: ["--method", "--force"],
	status: ["Usage: autorag status"],
	search: ["--top-k", "--scope", "--fast-thinking", "--final-thinking"],
	evidence: ["--result"],
	memory: ["inspect"],
	index: ["reset", "rebuild", "--method", "--yes"],
	watch: ["--once", "--immediate", "--debounce-ms"],
	listen: ["--out", "--file", "--mic-device", "--segment-sec", "--realtime", "--translate", "--no-index"],
	health: ["--skip-probes", "--timeout-ms"],
	duplicates: ["DIR"],
	tui: ["Usage: autorag tui", "--telegram", "/telegram-connect"],
	models: ["list", "--provider", "--available"],
};

const GLOBAL_USAGE_HEADER = "Usage: autorag <command> [args] [flags]";

function captureStdio(): { stdout: () => string; stderr: () => string } {
	const out = vi.spyOn(process.stdout, "write").mockReturnValue(true);
	const err = vi.spyOn(process.stderr, "write").mockReturnValue(true);
	return {
		stdout: () => out.mock.calls.map((call) => String(call[0] ?? "")).join(""),
		stderr: () => err.mock.calls.map((call) => String(call[0] ?? "")).join(""),
	};
}

describe("version surface", () => {
	afterEach(() => {
		vi.restoreAllMocks();
	});

	it.each(["--version", "-V", "version"])("prints the package version for `%s`", async (flag) => {
		const io = captureStdio();
		const code = await main([flag]);
		expect(code).toBe(0);
		expect(io.stdout().trim()).toBe(packageVersion);
		expect(io.stderr()).toBe("");
	});
});

describe("per-command help", () => {
	afterEach(() => {
		vi.restoreAllMocks();
	});

	it.each(COMMANDS_WITH_OWN_HELP)("prints `%s` usage instead of the global list", async (command) => {
		const io = captureStdio();
		const code = await main([command, "--help"]);
		expect(code).toBe(0);
		expect(io.stdout()).toContain(`Usage: autorag ${command}`);
		expect(io.stdout()).not.toContain(GLOBAL_USAGE_HEADER);
		expect(io.stderr()).not.toContain("Unknown");
	});

	it.each(COMMANDS_WITH_OWN_HELP)("names the %s flags it actually accepts", async (command) => {
		const io = captureStdio();
		expect(await main([command, "--help"])).toBe(0);
		for (const token of COMMAND_HELP_TOKENS[command]) {
			expect(io.stdout()).toContain(token);
		}
	});

	it.each(COMMANDS_WITH_OWN_HELP)("only advertises flags the parser accepts for %s", async (command) => {
		const io = captureStdio();
		expect(await main([command, "--help"])).toBe(0);
		const advertised = [...new Set(io.stdout().match(/--[a-z][a-z0-9-]*/g) ?? [])];
		expect(advertised.length).toBeGreaterThan(0);
		for (const flag of advertised) {
			const parsed = parseArgs([command, flag, "value"]);
			const reason = "error" in parsed ? parsed.error : "";
			expect(reason, `${command} --help advertises ${flag}`).not.toContain("Unknown flag");
		}
	});

	it("keeps the global list for `--help` and for no command", async () => {
		const global = captureStdio();
		expect(await main(["--help"])).toBe(0);
		expect(global.stdout()).toContain(GLOBAL_USAGE_HEADER);
		vi.restoreAllMocks();

		const bare = captureStdio();
		expect(await main([])).toBe(0);
		expect(bare.stdout()).toContain(GLOBAL_USAGE_HEADER);
	});

	it("leaves the lite namespace on its own usage renderer", async () => {
		const io = captureStdio();
		expect(await main(["lite", "--help"])).toBe(0);
		expect(io.stdout()).toContain("Usage: autorag lite <subcommand>");
		expect(io.stdout()).not.toContain(GLOBAL_USAGE_HEADER);
	});
});

describe("two-phase thinking flags", () => {
	it("rejects the removed --single-phase flag", () => {
		const parsed = parseArgs(["search", "q", "--single-phase"]);
		expect(parsed).toEqual({ error: "Unknown flag: --single-phase" });
	});

	it("accepts --fast-thinking and --final-thinking as value flags", () => {
		const parsed = parseArgs(["search", "q", "--fast-thinking", "low", "--final-thinking", "max"]);
		if ("error" in parsed) throw new Error(parsed.error);
		expect(parsed.flags["fast-thinking"]).toBe("low");
		expect(parsed.flags["final-thinking"]).toBe("max");
	});

	it("accepts the two-phase flags for the tui command", () => {
		const parsed = parseArgs(["tui", "--fast-thinking=high"]);
		if ("error" in parsed) throw new Error(parsed.error);
		expect(parsed.flags["fast-thinking"]).toBe("high");
	});

	it("accepts --telegram as a boolean flag on the tui command", () => {
		const parsed = parseArgs(["tui", "--telegram", "--fast-thinking", "low"]);
		if ("error" in parsed) throw new Error(parsed.error);
		expect(parsed.flags.telegram).toBe(true);
		expect(parsed.flags["fast-thinking"]).toBe("low");
	});

	it("routes the thinking flags past argument parsing in main", async () => {
		const io = captureStdio();
		// No config is present, so the command body fails later; what matters is
		// that the flag itself is not rejected as unknown.
		await main(["tui", "--fast-thinking", "low", "--help"]);
		expect(io.stderr()).not.toContain("Unknown flag");
	});
});
