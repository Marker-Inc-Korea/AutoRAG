import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { type RetroDeps, runRetro } from "../../src/cli/commands/retro.ts";
import type { CommandContext } from "../../src/cli/commands/types.ts";
import type { CliConfig } from "../../src/cli/config.ts";
import { parseArgs } from "../../src/cli/index.ts";
import type { RetrievalOptions } from "../../src/retrieval/types.ts";

let root: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-retro-"));
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

const local = (year: number, month: number, day: number) => new Date(year, month - 1, day).getTime();

function context(
	flags: CommandContext["flags"],
	repeatedFlags?: CommandContext["repeatedFlags"],
): { ctx: CommandContext; stdout: string[]; stderr: string[] } {
	const stdout: string[] = [];
	const stderr: string[] = [];
	return {
		stdout,
		stderr,
		ctx: {
			positionals: [],
			flags,
			...(repeatedFlags === undefined ? {} : { repeatedFlags }),
			json: flags.json === true,
			debug: false,
			cwd: root,
			stdout: (line) => stdout.push(line),
			stderr: (line) => stderr.push(line),
		},
	};
}

function deps(overrides: Partial<RetroDeps> & { queries?: string[]; completerCalls?: string[] } = {}): RetroDeps {
	return {
		openSource: () => ({
			config: { workspacePath: root } as CliConfig,
			retrieve: async (query: string, options: RetrievalOptions) => {
				overrides.queries?.push(query);
				const inWindow =
					local(2026, 1, 10) >= (options.since ?? 0) && local(2026, 1, 10) < (options.until ?? Infinity);
				return {
					results: inWindow
						? [
								{
									id: "c1",
									content: "kickoff notes",
									source: "/docs/kickoff.md",
									score: 1,
									metadata: { method: "minsync", sourceMtimeMs: local(2026, 1, 10) },
								},
							]
						: [],
					diagnostics: [],
					unsearched: [],
				};
			},
		}),
		isIndexReady: () => true,
		createCompleter: async () => async (prompt: string) => {
			overrides.completerCalls?.push(prompt);
			return '{"highlights":[{"text":"Kickoff","evidence":["e1"]}]}';
		},
		...overrides,
	};
}

describe("autorag retro argument parsing", () => {
	it("accepts --by, --evidence-only and repeated --query", () => {
		const parsed = parseArgs(["retro", "--by", "week", "--evidence-only", "--query", "a", "--query", "b"]);
		if ("error" in parsed) throw new Error(parsed.error);
		expect(parsed.positionals).toEqual(["retro"]);
		expect(parsed.flags.by).toBe("week");
		expect(parsed.flags["evidence-only"]).toBe(true);
		expect(parsed.repeatedFlags?.query).toEqual(["a", "b"]);
	});
});

describe("runRetro", () => {
	it("exits 2 when --since or --until is missing", async () => {
		const { ctx } = context({ since: "2026-01-01" });
		expect(await runRetro(ctx, deps())).toBe(2);
	});

	it("exits 2 for an invalid --by value", async () => {
		const { ctx } = context({ since: "2026-01-01", until: "2026-03-01", by: "day" });
		expect(await runRetro(ctx, deps())).toBe(2);
	});

	it("exits 2 when the index has not been refreshed", async () => {
		const { ctx } = context({ since: "2026-01-01", until: "2026-03-01" });
		expect(await runRetro(ctx, deps({ isIndexReady: () => false }))).toBe(2);
	});

	it("uses the given probes and never calls the model with --evidence-only", async () => {
		const queries: string[] = [];
		const completerCalls: string[] = [];
		const { ctx, stdout } = context(
			{ since: "2026-01-01", until: "2026-03-01", "evidence-only": true, json: true },
			{ query: ["kickoff"] },
		);
		expect(await runRetro(ctx, deps({ queries, completerCalls }))).toBe(0);
		expect(queries).toEqual(["kickoff", "kickoff"]);
		expect(completerCalls).toEqual([]);
		const report = JSON.parse(stdout.join("\n"));
		expect(report.summarized).toBe(false);
		expect(report.periods.map((period: { label: string }) => period.label)).toEqual(["2026-01", "2026-02"]);
		expect(
			report.periods[0].evidence.map((item: { ref: string; source: string }) => [item.ref, item.source]),
		).toEqual([["e1", "/docs/kickoff.md"]]);
	});

	it("summarizes only periods with evidence and returns cited highlights", async () => {
		const completerCalls: string[] = [];
		const { ctx, stdout } = context({ since: "2026-01-01", until: "2026-03-01", json: true });
		expect(await runRetro(ctx, deps({ completerCalls }))).toBe(0);
		expect(completerCalls).toHaveLength(1);
		const report = JSON.parse(stdout.join("\n"));
		expect(report.summarized).toBe(true);
		expect(report.periods[0].highlights).toEqual([{ text: "Kickoff", citations: ["e1"] }]);
		expect(report.periods[1].highlights).toEqual([]);
	});

	it("exits 1 with the model error when summarizing fails", async () => {
		const { ctx, stderr } = context({ since: "2026-01-01", until: "2026-02-01" });
		const failing = deps({
			createCompleter: async () => async () => {
				throw new Error("OpenAI API error (401)");
			},
		});
		expect(await runRetro(ctx, failing)).toBe(1);
		expect(stderr.join("\n")).toContain("OpenAI API error (401)");
	});

	it("writes --output and refuses to overwrite it without --force", async () => {
		const output = join(root, "out", "retro.md");
		const first = context({ since: "2026-01-01", until: "2026-02-01", output });
		expect(await runRetro(first.ctx, deps())).toBe(0);
		expect(existsSync(output)).toBe(true);

		writeFileSync(output, "keep", "utf8");
		const second = context({ since: "2026-01-01", until: "2026-02-01", output });
		expect(await runRetro(second.ctx, deps())).toBe(2);
		expect(readFileSync(output, "utf8")).toBe("keep");

		const forced = context({ since: "2026-01-01", until: "2026-02-01", output, force: true });
		expect(await runRetro(forced.ctx, deps())).toBe(0);
		expect(readFileSync(output, "utf8")).not.toBe("keep");
	});
});
