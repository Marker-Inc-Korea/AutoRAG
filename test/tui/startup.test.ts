import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MANAGE_INDEXING_TOOL_NAME } from "../../src/agent/indexing-tool.ts";
import { createTuiAgent, overrideInteractiveMode } from "../../src/cli/commands/tui.ts";
import { parseArgs } from "../../src/cli/index.ts";
import { rewriteExitLine, splitSearchPaths, terminalTitle } from "../../src/tui/startup.ts";

const SESSION = "01a2b732-da78-73dd-ab63-25415b1e9aac";
const EXIT_LINE = `\u001b[2mTo resume this session:\u001b[22m\npi --session-dir '/tmp/a b/sessions' --session ${SESSION}\n`;

let root: string;

beforeEach(() => {
	root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-tui-startup-")));
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

describe("search folders at startup", () => {
	it("separates folders that cannot be searched now", () => {
		const docs = join(root, "문서");
		const file = join(root, "file.txt");
		mkdirSync(docs);
		writeFileSync(file, "x");
		expect(splitSearchPaths([docs, join(root, "gone"), file])).toEqual({
			available: [docs],
			missing: [join(root, "gone"), file],
		});
	});

	async function openWithScope(searchPaths: string[], excludePaths: string[]) {
		const config = join(root, "config.json");
		writeFileSync(
			config,
			JSON.stringify({
				searchPaths,
				excludePaths,
				workspacePath: join(root, "workspace"),
				memoryPath: join(root, "memory.json"),
				lightfind: false,
				filee: { enabled: false },
			}),
		);
		const agent = await createTuiAgent({
			positionals: [],
			flags: { config },
			json: false,
			debug: false,
			cwd: root,
			stdout: () => undefined,
			stderr: () => undefined,
		});
		const { tools } = agent as unknown as { tools: readonly AgentTool[] };
		const manage = tools.find((tool) => tool.name === MANAGE_INDEXING_TOOL_NAME);
		return {
			agent,
			update: async (patch: object) => {
				await manage?.execute("call", { action: "update", ...patch });
				const saved = JSON.parse(readFileSync(config, "utf8"));
				return { searchPaths: saved.searchPaths, excludePaths: saved.excludePaths ?? [] };
			},
		};
	}

	it("starts without a missing folder, keeps it in the config and refuses to refresh", async () => {
		const [docs, extra, gone] = ["docs", "extra", "gone"].map((name) => join(root, name)) as [string, string, string];
		for (const dir of [docs, extra]) mkdirSync(dir);
		const { agent, update } = await openWithScope([docs, gone], []);
		expect((await update({ add_roots: [extra] })).searchPaths).toEqual([docs, extra, gone]);
		await expect(agent.refresh()).rejects.toThrow(gone);
	});

	it("keeps exclusions under a missing folder until the user drops them", async () => {
		const [docs, other, gone] = ["docs", "other", "gone"].map((name) => join(root, name)) as [string, string, string];
		for (const dir of [docs, other]) mkdirSync(dir);
		const hidden = join(gone, "private");
		const { agent, update } = await openWithScope([docs, other, gone], [hidden, join(other, "tmp")]);
		expect(await update({ remove_roots: [other] })).toEqual({ searchPaths: [docs, gone], excludePaths: [hidden] });
		await expect(update({ remove_roots: [docs] })).rejects.toThrow();
		expect(await update({ include: [hidden] })).toEqual({ searchPaths: [docs, gone], excludePaths: [] });
		expect(await update({ remove_roots: [gone] })).toEqual({ searchPaths: [docs], excludePaths: [] });
		expect((agent as unknown as { searchPaths: string[] }).searchPaths).toEqual([docs]);
	});
});

describe("exit line", () => {
	it("names the autorag command and drops pi's", () => {
		const rewritten = rewriteExitLine(EXIT_LINE, SESSION);
		expect(rewritten.split("\n").at(-2)).toBe(`autorag tui --resume ${SESSION}`);
		expect(rewritten).not.toContain("--session");
	});

	it("leaves every other output alone", () => {
		for (const chunk of [
			"",
			"plain\n",
			`\u001b[2J pi --session ${SESSION}\nmore\nrows\n`,
			`x\npi --session other\n`,
			`--session ${SESSION} later\n`,
		])
			expect(rewriteExitLine(chunk, SESSION)).toBe(chunk);
	});
});

describe("terminal title", () => {
	it("prefers the session name and marks a running search", () => {
		expect(terminalTitle("계약 질문", "contracts", false)).toContain("계약 질문");
		expect(terminalTitle(undefined, "contracts", false)).toContain("contracts");
		expect(terminalTitle("q", "c", true)).not.toBe(terminalTitle("q", "c", false));
		expect(terminalTitle("a\u0007b\nc", "c", false)).not.toMatch(/\p{Cc}/u);
	});
});

describe("interactive mode overrides", () => {
	it("rewrites only what pi prints while it shuts down", async () => {
		const written: string[] = [];
		const output = { write: (chunk: unknown) => written.push(String(chunk)) > 0 };
		const original = output.write;
		const mode = {
			async shutdown(this: unknown, options?: { fromSignal?: boolean }) {
				expect(this).toBe(mode);
				if (options?.fromSignal === true) return;
				output.write("frame");
				await Promise.resolve();
				output.write(EXIT_LINE);
			},
			updateTerminalTitle: () => undefined,
		};
		const refreshTitle = vi.fn();
		overrideInteractiveMode(mode, { refreshTitle, sessionId: () => SESSION, output });
		await Promise.all([mode.shutdown(), mode.shutdown({ fromSignal: true })]);
		mode.updateTerminalTitle();
		expect(written).toEqual(["frame", rewriteExitLine(EXIT_LINE, SESSION)]);
		expect(output.write).toBe(original);
		expect(refreshTitle).toHaveBeenCalledOnce();
	});

	it("does nothing when pi no longer has the methods", () => {
		const mode = {};
		overrideInteractiveMode(mode, { refreshTitle: () => undefined, sessionId: () => SESSION });
		expect(mode).toEqual({});
	});
});

describe("resume flags", () => {
	it("parses --resume with an id and --continue without a value", () => {
		expect(parseArgs(["tui", "--resume", SESSION])).toMatchObject({ flags: { resume: SESSION } });
		expect(parseArgs(["tui", "--continue"])).toMatchObject({ flags: { continue: true } });
		expect(parseArgs(["tui", "--resume"])).toHaveProperty("error");
	});
});
