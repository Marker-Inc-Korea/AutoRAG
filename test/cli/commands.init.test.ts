import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { runInit } from "../../src/cli/commands/init.ts";
import type { CommandContext } from "../../src/cli/commands/types.ts";
import { buildAgentOptions, resolveConfig } from "../../src/cli/config.ts";

let root: string;
let previousHome: string | undefined;
let previousAutoRagHome: string | undefined;
let previousAutoRagConfig: string | undefined;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-cli-init-"));
	previousHome = process.env.HOME;
	previousAutoRagHome = process.env.AUTORAG_HOME;
	previousAutoRagConfig = process.env.AUTORAG_CONFIG;
	process.env.HOME = join(root, "home");
	process.env.AUTORAG_HOME = join(root, "home", ".autorag");
	delete process.env.AUTORAG_CONFIG;
});

afterEach(() => {
	if (previousHome === undefined) delete process.env.HOME;
	else process.env.HOME = previousHome;
	if (previousAutoRagHome === undefined) delete process.env.AUTORAG_HOME;
	else process.env.AUTORAG_HOME = previousAutoRagHome;
	if (previousAutoRagConfig === undefined) delete process.env.AUTORAG_CONFIG;
	else process.env.AUTORAG_CONFIG = previousAutoRagConfig;
	rmSync(root, { recursive: true, force: true });
});

function homeConfigPath(): string {
	return join(process.env.HOME as string, ".autorag", "config.json");
}

function makeCtx(overrides: Partial<CommandContext> = {}): CommandContext {
	return {
		positionals: [],
		flags: {},
		json: false,
		debug: false,
		cwd: root,
		stdout: () => {},
		stderr: () => {},
		...overrides,
	};
}

describe("runInit", () => {
	it("writes one model setting", async () => {
		const code = await runInit(
			makeCtx({
				flags: {
					"model-provider": "test-provider",
					"model-id": "single-agent",
				},
			}),
		);
		expect(code).toBe(0);
		const config = JSON.parse(readFileSync(homeConfigPath(), "utf8"));
		expect(config.model).toEqual({ provider: "test-provider", id: "single-agent" });
	});

	it("writes privacy.pii from --redact-pii and rejects an unknown rule id", async () => {
		expect(await runInit(makeCtx({ flags: { "redact-pii": "kr-rrn, email" } }))).toBe(0);
		expect(JSON.parse(readFileSync(homeConfigPath(), "utf8")).privacy).toEqual({ pii: ["kr-rrn", "email"] });
		expect(await runInit(makeCtx({ flags: { "redact-pii": "all", config: homeConfigPath(), force: true } }))).toBe(0);
		expect(JSON.parse(readFileSync(homeConfigPath(), "utf8")).privacy).toEqual({ pii: true });
		expect(
			await runInit(makeCtx({ flags: { "redact-pii": "passport", config: homeConfigPath(), force: true } })),
		).toBe(2);
		expect(JSON.parse(readFileSync(homeConfigPath(), "utf8")).privacy).toEqual({ pii: true });
	});

	it("does not write private model defaults without model flags", async () => {
		const code = await runInit(makeCtx());

		expect(code).toBe(0);
		const config = JSON.parse(readFileSync(homeConfigPath(), "utf8"));
		expect(config.model).toBeUndefined();
		expect(config.jikji).toBeUndefined();
		expect(config.excludeExactDuplicates).toBe(true);
		expect(config.excludePaths).toBeUndefined();
	});

	it("resolves exclusions against the invocation cwd and keeps them stable across reloads", async () => {
		const initCwd = join(root, "project");
		const workspace = join(root, "workspace");
		const expected = [join(initCwd, "docs", "private, notes"), join(root, "generated")];
		const code = await runInit(
			makeCtx({
				cwd: initCwd,
				flags: { workspace, exclude: expected[1] },
				repeatedFlags: { exclude: [join("docs", "private, notes"), expected[1]] },
			}),
		);
		expect(code).toBe(0);
		expect(JSON.parse(readFileSync(homeConfigPath(), "utf8")).excludePaths).toEqual(expected);
		const resolved = resolveConfig({
			flags: { config: homeConfigPath() },
			env: { HOME: process.env.HOME },
			cwd: join(root, "other"),
		});
		expect(resolved.excludePaths).toEqual(expected);
		expect(buildAgentOptions(resolved).excludePaths).toEqual(expected);
	});

	it("accepts a single exclusion from a direct command context", async () => {
		expect(await runInit(makeCtx({ flags: { exclude: "private notes" } }))).toBe(0);
		expect(JSON.parse(readFileSync(homeConfigPath(), "utf8")).excludePaths).toEqual([join(root, "private notes")]);
	});

	it("writes a glob exclusion as given instead of resolving it against the cwd, and keeps it through a reload", async () => {
		const code = await runInit(
			makeCtx({ repeatedFlags: { exclude: ["**/node_modules/**", "/Users/me/Downloads/**", "private notes"] } }),
		);
		expect(code).toBe(0);
		const expected = ["**/node_modules/**", "/Users/me/Downloads/**", join(root, "private notes")];
		expect(JSON.parse(readFileSync(homeConfigPath(), "utf8")).excludePaths).toEqual(expected);
		const resolved = resolveConfig({
			flags: { config: homeConfigPath() },
			env: { HOME: process.env.HOME },
			cwd: join(root, "other"),
		});
		expect(resolved.excludePaths).toEqual(expected);
		expect(buildAgentOptions(resolved).excludePaths).toEqual(expected);
	});

	it.each(["", "   ", true])("rejects an empty exclusion without writing config: %j", async (exclude) => {
		const stderr: string[] = [];
		expect(await runInit(makeCtx({ flags: { exclude }, stderr: (line) => stderr.push(line) }))).toBe(2);
		expect(stderr.join("\n")).toContain("--exclude");
		expect(existsSync(homeConfigPath())).toBe(false);
	});

	it("preserves a migrated legacy model unless explicitly overridden", async () => {
		writeFileSync(
			join(root, "autorag.config.json"),
			JSON.stringify({
				model: { provider: "legacy-provider", id: "legacy-model" },
			}),
			"utf8",
		);

		const code = await runInit(
			makeCtx({
				flags: {
					"model-provider": "override-provider",
					"model-id": "override-model",
				},
			}),
		);

		expect(code).toBe(0);
		const config = JSON.parse(readFileSync(homeConfigPath(), "utf8"));
		expect(config.model).toEqual({ provider: "override-provider", id: "override-model" });
	});

	it("writes the default config under ~/.autorag and reports its absolute path", async () => {
		const home = join(root, "home");
		const stdout: string[] = [];
		const code = await runInit(makeCtx({ json: true, stdout: (line) => stdout.push(line) }));
		expect(code).toBe(0);
		const configPath = join(home, ".autorag", "config.json");
		expect(existsSync(configPath)).toBe(true);
		expect(JSON.parse(stdout[0])).toEqual({ ok: true, wrote: [configPath] });
	});

	it("keeps init-approved search roots stable when the library resolves config from another cwd", async () => {
		const initCwd = join(root, "project");
		const otherCwd = join(root, "other");
		const approvedRoot = join(initCwd, "docs");
		mkdirSync(approvedRoot, { recursive: true });
		mkdirSync(otherCwd, { recursive: true });

		const code = await runInit(
			makeCtx({
				cwd: initCwd,
				flags: { "search-paths": "docs" },
			}),
		);
		const persisted = JSON.parse(readFileSync(homeConfigPath(), "utf8"));
		const resolved = resolveConfig({
			flags: {},
			env: { HOME: process.env.HOME },
			cwd: otherCwd,
		});

		expect(code).toBe(0);
		expect(persisted.searchPaths).toEqual([approvedRoot]);
		expect(resolved.searchPaths).toEqual([approvedRoot]);
		expect(buildAgentOptions(resolved).searchPaths).toEqual([approvedRoot]);
	});

	it("matches automatic legacy migration when the legacy workspace differs from ctx.cwd", async () => {
		const legacyCwd = join(root, "legacy-cwd");
		const automaticHome = join(root, "automatic-home");
		const expectedWorkspace = join(legacyCwd, "workspace");
		const expectedSearch = join(expectedWorkspace, "docs");
		const expectedMemory = join(expectedWorkspace, "memory.json");
		const expectedExclusion = join(expectedWorkspace, "docs", "private.txt");
		mkdirSync(legacyCwd, { recursive: true });
		writeFileSync(
			join(legacyCwd, "autorag.config.json"),
			JSON.stringify({
				workspacePath: "workspace",
				searchPaths: ["docs"],
				memoryPath: "memory.json",
				excludePaths: ["docs/private.txt"],
			}),
			"utf8",
		);

		const initCode = await runInit(makeCtx({ cwd: legacyCwd }));
		const initPersisted = JSON.parse(readFileSync(homeConfigPath(), "utf8"));
		const automaticResolved = resolveConfig({ flags: {}, env: { HOME: automaticHome }, cwd: legacyCwd });
		const automaticPersisted = JSON.parse(readFileSync(join(automaticHome, ".autorag", "config.json"), "utf8"));
		const expected = {
			workspacePath: expectedWorkspace,
			searchPaths: [expectedSearch],
			memoryPath: expectedMemory,
			excludePaths: [expectedExclusion],
		};

		expect(initCode).toBe(0);
		expect(initPersisted).toMatchObject(expected);
		expect(automaticResolved).toMatchObject(expected);
		expect(automaticPersisted).toMatchObject(expected);
	});

	it("keeps explicit init path flags over inherited legacy paths", async () => {
		const legacyCwd = join(root, "legacy-cwd");
		const explicitWorkspace = join(root, "explicit-workspace");
		const explicitSearch = join(root, "explicit-docs");
		const explicitMemory = join(root, "explicit-memory.json");
		const explicitExclusion = join(root, "explicit-private.txt");
		mkdirSync(legacyCwd, { recursive: true });
		writeFileSync(
			join(legacyCwd, "autorag.config.json"),
			JSON.stringify({
				workspacePath: "workspace",
				searchPaths: ["docs"],
				memoryPath: "memory.json",
				excludePaths: ["docs/private.txt"],
			}),
			"utf8",
		);

		const code = await runInit(
			makeCtx({
				cwd: legacyCwd,
				flags: {
					workspace: explicitWorkspace,
					"search-paths": explicitSearch,
					"memory-path": explicitMemory,
					exclude: explicitExclusion,
				},
			}),
		);

		expect(code).toBe(0);
		expect(JSON.parse(readFileSync(homeConfigPath(), "utf8"))).toMatchObject({
			workspacePath: explicitWorkspace,
			searchPaths: [explicitSearch],
			memoryPath: explicitMemory,
			excludePaths: [explicitExclusion],
		});
	});

	it("keeps inherited exclusions anchored to the legacy workspace when init overrides workspace", async () => {
		const legacyCwd = join(root, "legacy-cwd");
		const workspace = join(root, "new-workspace");
		mkdirSync(legacyCwd, { recursive: true });
		writeFileSync(
			join(legacyCwd, "autorag.config.json"),
			JSON.stringify({ workspacePath: "old-workspace", excludePaths: ["private.txt"] }),
		);

		expect(await runInit(makeCtx({ cwd: legacyCwd, flags: { workspace } }))).toBe(0);
		expect(JSON.parse(readFileSync(homeConfigPath(), "utf8"))).toMatchObject({
			workspacePath: workspace,
			excludePaths: [join(legacyCwd, "old-workspace", "private.txt")],
		});
	});

	it("rejects empty inherited exclusions before writing a migrated config", async () => {
		writeFileSync(join(root, "autorag.config.json"), JSON.stringify({ excludePaths: [""] }));
		const stderr: string[] = [];
		expect(await runInit(makeCtx({ stderr: (line) => stderr.push(line) }))).toBe(2);
		expect(stderr.join("\n")).toContain("excludePaths");
		expect(existsSync(homeConfigPath())).toBe(false);
	});

	it.each([false, true])("validates legacy exclusions before normalization (readOnly=%s)", (readOnly) => {
		const configHome = join(root, "config-home");
		const legacyPath = join(root, "autorag.config.json");
		const legacyBytes = JSON.stringify({ excludePaths: [""] });
		writeFileSync(legacyPath, legacyBytes);
		expect(() => resolveConfig({ flags: {}, env: { HOME: configHome }, cwd: root, readOnly })).toThrow(
			"excludePaths",
		);
		expect(readFileSync(legacyPath, "utf8")).toBe(legacyBytes);
		expect(existsSync(join(configHome, ".autorag", "config.json"))).toBe(false);
	});

	it("writes autorag.config.json with the provided keys folded in", async () => {
		const stdout: string[] = [];
		const code = await runInit(
			makeCtx({
				flags: {
					"search-paths": "docs, notes",
					workspace: root,
					"memory-path": join(root, "memory.json"),
					"model-provider": "openai",
					"model-id": "gpt-6-luna",
					languages: "ja,en",
				},
				stdout: (line) => stdout.push(line),
			}),
		);

		expect(code).toBe(0);
		const file = homeConfigPath();
		expect(existsSync(file)).toBe(true);

		const config = JSON.parse(readFileSync(file, "utf-8"));
		expect(config.searchPaths).toEqual([join(root, "docs"), join(root, "notes")]);
		expect(config.workspacePath).toBe(root);
		expect(config.memoryPath).toBe(join(root, "memory.json"));
		expect(config.model).toEqual({ provider: "openai", id: "gpt-6-luna" });
		expect(config.languages).toEqual(["ja", "en"]);
	});

	it("writes env languages unless a flag overrides them", async () => {
		const previous = process.env.AUTORAG_LANGUAGES;
		try {
			process.env.AUTORAG_LANGUAGES = "vi,fr";
			expect(await runInit(makeCtx())).toBe(0);
			expect(JSON.parse(readFileSync(homeConfigPath(), "utf8")).languages).toEqual(["vi", "fr"]);
			process.env.AUTORAG_LANGUAGES = "de";
			expect(
				await runInit(makeCtx({ flags: { languages: " ja , EN ", force: true, config: homeConfigPath() } })),
			).toBe(0);
			expect(JSON.parse(readFileSync(homeConfigPath(), "utf8")).languages).toEqual(["ja", "en"]);
		} finally {
			if (previous === undefined) delete process.env.AUTORAG_LANGUAGES;
			else process.env.AUTORAG_LANGUAGES = previous;
		}
	});

	it("rejects invalid language flags without writing a config", async () => {
		const stderr: string[] = [];
		const code = await runInit(makeCtx({ flags: { languages: "kr" }, stderr: (line) => stderr.push(line) }));
		expect(code).toBe(2);
		expect(stderr.join("\n")).toContain("Unsupported language");
		expect(existsSync(homeConfigPath())).toBe(false);
	});

	it("returns 2 and writes an error when the config already exists without --force", async () => {
		mkdirSync(join(process.env.HOME as string, ".autorag"), { recursive: true });
		writeFileSync(homeConfigPath(), `${JSON.stringify({ existing: true })}\n`);

		const stderr: string[] = [];
		const code = await runInit(
			makeCtx({
				flags: { "search-paths": "docs" },
				stderr: (line) => stderr.push(line),
			}),
		);

		expect(code).toBe(2);
		expect(stderr.length).toBeGreaterThan(0);
		// The pre-existing file must be untouched.
		const config = JSON.parse(readFileSync(homeConfigPath(), "utf-8"));
		expect(config.existing).toBe(true);
	});

	it("refuses implicit --force and preserves existing datasources bytes", async () => {
		mkdirSync(join(process.env.HOME as string, ".autorag"), { recursive: true });
		const existing = {
			datasources: { notion: { enabled: true } },
			workspacePath: "/keep/me",
		};
		const originalBytes = `${JSON.stringify(existing, null, 2)}\n`;
		writeFileSync(homeConfigPath(), originalBytes);

		const stderr: string[] = [];
		const code = await runInit(
			makeCtx({
				flags: { "search-paths": "new", force: true },
				stderr: (line) => stderr.push(line),
			}),
		);

		expect(code).toBe(2);
		expect(stderr.join("\n")).toMatch(/explicit config path/i);
		expect(readFileSync(homeConfigPath(), "utf8")).toBe(originalBytes);
	});

	it("does not treat AUTORAG_HOME as an explicit path for implicit --force", async () => {
		mkdirSync(join(process.env.HOME as string, ".autorag"), { recursive: true });
		const originalBytes = `${JSON.stringify({ old: true })}\n`;
		writeFileSync(homeConfigPath(), originalBytes);
		const previous = process.env.AUTORAG_HOME;
		try {
			process.env.AUTORAG_HOME = join(process.env.HOME as string, ".autorag");
			const stderr: string[] = [];
			const code = await runInit(
				makeCtx({
					flags: { "search-paths": "new", force: true },
					stderr: (line) => stderr.push(line),
				}),
			);

			expect(code).toBe(2);
			expect(stderr.join("\n")).toMatch(/explicit config path/i);
			expect(readFileSync(homeConfigPath(), "utf8")).toBe(originalBytes);
		} finally {
			if (previous === undefined) delete process.env.AUTORAG_HOME;
			else process.env.AUTORAG_HOME = previous;
		}
	});

	it("allows --force on a first-time implicit init", async () => {
		expect(existsSync(homeConfigPath())).toBe(false);

		const code = await runInit(makeCtx({ flags: { force: true } }));

		expect(code).toBe(0);
		expect(existsSync(homeConfigPath())).toBe(true);
	});

	it("replaces an existing config with --force when --config is explicit", async () => {
		mkdirSync(join(process.env.HOME as string, ".autorag"), { recursive: true });
		writeFileSync(homeConfigPath(), `${JSON.stringify({ old: true })}\n`);

		const code = await runInit(
			makeCtx({
				flags: { "search-paths": "new", force: true, config: homeConfigPath() },
			}),
		);

		expect(code).toBe(0);
		const config = JSON.parse(readFileSync(homeConfigPath(), "utf-8"));
		expect(config.searchPaths).toEqual([join(root, "new")]);
		expect(config.old).toBeUndefined();
	});

	it("replaces an existing config with --force when AUTORAG_CONFIG is explicit", async () => {
		mkdirSync(join(process.env.HOME as string, ".autorag"), { recursive: true });
		writeFileSync(homeConfigPath(), `${JSON.stringify({ old: true })}\n`);
		const previous = process.env.AUTORAG_CONFIG;
		try {
			process.env.AUTORAG_CONFIG = homeConfigPath();

			const code = await runInit(makeCtx({ flags: { "search-paths": "new", force: true } }));

			expect(code).toBe(0);
			const config = JSON.parse(readFileSync(homeConfigPath(), "utf-8"));
			expect(config.searchPaths).toEqual([join(root, "new")]);
			expect(config.old).toBeUndefined();
		} finally {
			if (previous === undefined) delete process.env.AUTORAG_CONFIG;
			else process.env.AUTORAG_CONFIG = previous;
		}
	});

	it("emits a JSON envelope with the written filename in --json mode", async () => {
		const stdout: string[] = [];
		const code = await runInit(
			makeCtx({
				flags: { "search-paths": "docs" },
				json: true,
				stdout: (line) => stdout.push(line),
			}),
		);

		expect(code).toBe(0);
		expect(stdout).toHaveLength(1);
		const envelope = JSON.parse(stdout[0]);
		expect(envelope.ok).toBe(true);
		expect(envelope.wrote).toEqual([homeConfigPath()]);
	});

	it("emits a human line in non-json mode", async () => {
		const stdout: string[] = [];
		const code = await runInit(
			makeCtx({
				flags: { "search-paths": "docs" },
				stdout: (line) => stdout.push(line),
			}),
		);

		expect(code).toBe(0);
		expect(stdout).toHaveLength(1);
		expect(stdout[0]).toContain(homeConfigPath());
		expect(stdout[0]).not.toContain("{");
	});
});

describe("runInit embedder flags", () => {
	it("writes embedder fields into minSync.embedder from flags", async () => {
		const code = await runInit(
			makeCtx({
				flags: {
					"search-paths": "docs",
					"embedder-id": "voyageai/voyage-4-lite",
					"embedder-base-url": "https://openrouter.ai/api/v1",
					"embedder-api-key-env": "OPENROUTER_API_KEY",
					"embedder-dimension": "1024",
					"embedder-query-prefix": "",
					"embedder-passage-prefix": "passage: ",
					"embedder-timeout-ms": "30000",
					"embedder-batch-size": "64",
				},
			}),
		);
		expect(code).toBe(0);
		const config = JSON.parse(readFileSync(homeConfigPath(), "utf8"));
		expect(config.minSync).toBeDefined();
		expect(config.minSync.enabled).toBe(true);
		expect(config.minSync.autoInstall).toBe(true);
		expect(config.minSync.embedder).toEqual({
			id: "voyageai/voyage-4-lite",
			baseUrl: "https://openrouter.ai/api/v1",
			apiKeyEnv: "OPENROUTER_API_KEY",
			dimension: 1024,
			queryPrefix: "",
			passagePrefix: "passage: ",
			timeoutMs: 30000,
			batchSize: 64,
		});
	});

	it("writes only provided embedder fields", async () => {
		const code = await runInit(
			makeCtx({
				flags: {
					"search-paths": "docs",
					"embedder-id": "voyageai/voyage-4",
					"embedder-dimension": "1024",
				},
			}),
		);
		expect(code).toBe(0);
		const config = JSON.parse(readFileSync(homeConfigPath(), "utf8"));
		expect(config.minSync.embedder).toEqual({
			id: "voyageai/voyage-4",
			dimension: 1024,
		});
	});

	it("writes the MinSync chunk size into method config", async () => {
		const code = await runInit(makeCtx({ flags: { "search-paths": "docs", "minsync-max-chunk-size": "1000" } }));
		expect(code).toBe(0);
		const config = JSON.parse(readFileSync(homeConfigPath(), "utf8"));
		expect(config.minSync.maxChunkSize).toBe(1000);
		expect(config.minSync.autoInstall).toBe(true);
	});

	it("does not write minSync.embedder when no embedder flags are given", async () => {
		const code = await runInit(
			makeCtx({
				flags: { "search-paths": "docs" },
			}),
		);
		expect(code).toBe(0);
		const config = JSON.parse(readFileSync(homeConfigPath(), "utf8"));
		// minSync is present (default ON) but no embedder key.
		expect(config.minSync).toBeDefined();
		expect(config.minSync.embedder).toBeUndefined();
	});

	it("rejects a non-positive embedder dimension", async () => {
		const stderr: string[] = [];
		const code = await runInit(
			makeCtx({
				flags: { "search-paths": "docs", "embedder-dimension": "0" },
				stderr: (line) => stderr.push(line),
			}),
		);
		expect(code).toBe(2);
		expect(stderr.join("\n")).toContain("positive integer");
	});

	it("returns a config error for an invalid MinSync chunk size", async () => {
		const stderr: string[] = [];
		const code = await runInit(
			makeCtx({
				flags: { "search-paths": "docs", "minsync-max-chunk-size": "0" },
				stderr: (line) => stderr.push(line),
			}),
		);
		expect(code).toBe(2);
		expect(stderr.join("\n")).toContain("positive integer");
		expect(existsSync(homeConfigPath())).toBe(false);
	});

	it("defaults bm25 and minSync enabled when no method flags are given", async () => {
		const code = await runInit(makeCtx({ flags: { "search-paths": "docs" } }));
		expect(code).toBe(0);
		const config = JSON.parse(readFileSync(homeConfigPath(), "utf8"));
		expect(config.minSync).toBeDefined();
		expect(config.minSync?.enabled).toBe(true);
		expect(config.minSync).toBeDefined();
		expect(config.minSync.enabled).toBe(true);
		expect(config.minSync.autoInstall).toBe(true);
	});
});
