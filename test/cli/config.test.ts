import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
	buildAgentOptions,
	type CliConfig,
	ConfigError,
	defaultJevBackend,
	normalizeEmbedder,
	normalizeIndexingConfig,
	resolveAgentModel,
	resolveConfig,
	resolveTuiAgentModel,
	writeDefaultConfig,
} from "../../src/cli/config.ts";
import { buildStoreEntry, mapServerModels } from "../../src/cloud/models.ts";
import { DEFAULT_LANGUAGES } from "../../src/language.ts";
import { type FakeServer, startFakeServer } from "../cloud/helpers/fake-server.ts";

let root: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-config-"));
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

describe("single-model CLI config", () => {
	it("resolves model flags and ordinary feature settings", () => {
		const config = resolveConfig({
			flags: {
				"model-provider": "openai",
				"model-id": "gpt-6-luna",
				"search-paths": "docs,notes",
				workspace: root,
				"memory-path": join(root, "memory.json"),
			},
			env: { HOME: root },
			cwd: root,
		});
		expect(config.model).toEqual({ provider: "openai", id: "gpt-6-luna" });
		expect(config.searchPaths).toEqual(["docs", "notes"]);
		expect(config.minSync?.enabled).toBe(true);
		expect(config.minSync?.autoInstall).toBe(true);
		expect(config.excludeExactDuplicates).toBe(true);
	});

	it("reads and normalizes languages from config.json", () => {
		const path = join(root, "config.json");
		writeFileSync(path, JSON.stringify({ languages: [" KO ", "en", "ko"] }), "utf8");

		const config = resolveConfig({
			flags: { config: path },
			env: { HOME: root },
			cwd: root,
		});

		expect(config.languages).toEqual(["ko", "en"]);
	});

	it("keeps a glob excludePaths entry as written instead of resolving it against the workspace", () => {
		const path = join(root, "config.json");
		writeFileSync(
			path,
			JSON.stringify({
				workspacePath: join(root, "ws"),
				excludePaths: ["**/node_modules/**", "**/*.log", "private"],
			}),
			"utf8",
		);

		const config = resolveConfig({ flags: { config: path }, env: { HOME: root }, cwd: root });

		expect(config.excludePaths).toEqual(["**/node_modules/**", "**/*.log", join(root, "ws", "private")]);
	});

	it("rejects model.apiKeyEnv for the dazzi provider: it uses the /login credential", () => {
		const path = join(root, "config.json");
		writeFileSync(
			path,
			JSON.stringify({
				model: { provider: "dazzi", id: "anthropic/claude-haiku-5.5", apiKeyEnv: "AUTORAG_API_KEY" },
			}),
			"utf8",
		);

		expect(() => resolveConfig({ flags: { config: path }, env: { HOME: root }, cwd: root })).toThrow(
			/model\.apiKeyEnv is not supported for provider "dazzi"/,
		);
	});

	it("resolves languages in flag, env, config, default precedence order", () => {
		const path = join(root, "config.json");
		writeFileSync(path, JSON.stringify({ languages: ["de", "fr"] }), "utf8");

		expect(
			resolveConfig({
				flags: { config: path },
				env: { HOME: root },
				cwd: root,
			}).languages,
		).toEqual(["de", "fr"]);
		expect(
			resolveConfig({
				flags: { config: path },
				env: { HOME: root, AUTORAG_LANGUAGES: "en,vi" },
				cwd: root,
			}).languages,
		).toEqual(["en", "vi"]);
		expect(
			resolveConfig({
				flags: { config: path, languages: "ja,ko" },
				env: { HOME: root, AUTORAG_LANGUAGES: "en,vi" },
				cwd: root,
			}).languages,
		).toEqual(["ja", "ko"]);
		const noLanguagesPath = join(root, "default-config.json");
		writeFileSync(noLanguagesPath, JSON.stringify({}), "utf8");
		expect(
			resolveConfig({
				flags: { config: noLanguagesPath },
				env: { HOME: root },
				cwd: root,
			}).languages,
		).toEqual(DEFAULT_LANGUAGES);
	});

	it("rejects an unsupported config language as ConfigError", () => {
		const path = join(root, "config.json");
		writeFileSync(path, JSON.stringify({ languages: ["ko", "kr"] }), "utf8");

		expect(() =>
			resolveConfig({
				flags: { config: path },
				env: { HOME: root },
				cwd: root,
			}),
		).toThrow(ConfigError);
		expect(() =>
			resolveConfig({
				flags: { config: path },
				env: { HOME: root },
				cwd: root,
			}),
		).toThrow(/Unsupported language/);
	});

	it("rejects partial model flags", () => {
		expect(() => resolveConfig({ flags: { "model-provider": "openai" }, env: {}, cwd: root })).toThrow(
			/model requires both provider and id/i,
		);
	});

	it("writes and reads a config with retrieval options", () => {
		const path = join(root, "config.json");
		writeDefaultConfig(
			path,
			{
				searchPaths: ["docs"],
				workspacePath: root,
				memoryPath: join(root, "memory.json"),
				model: { provider: "openai", id: "gpt-6-luna" },
				minSync: { autoInstall: false },
			},
			{ cwd: root },
		);
		const written = JSON.parse(readFileSync(path, "utf8")) as CliConfig;
		expect(written.model).toEqual({ provider: "openai", id: "gpt-6-luna" });
		expect(written.minSync?.enabled).toBe(true);
		expect(written.minSync?.autoInstall).toBe(false);
		expect(JSON.stringify(written)).not.toMatch(/explorer|orchestrator/i);
	});

	it("builds agent options for all non-model features", () => {
		const opts = buildAgentOptions({
			searchPaths: ["."],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			minSync: { autoInstall: false },
			parserOptions: { pdf: true },
			dupey: { enabled: false },
			excludeExactDuplicates: false,
		});
		expect(opts.minSync).toEqual({ autoInstall: false });
		expect(opts.parserOptions).toEqual({ pdf: true });
		expect(opts.dupey).toBe(false);
		expect(opts.excludeExactDuplicates).toBe(false);
	});

	it("passes rankingLog: false to the agent and leaves the log on by default", () => {
		const base = { searchPaths: ["."], workspacePath: root, memoryPath: join(root, "memory.json") };
		expect(buildAgentOptions({ ...base }).rankingLog).toBeUndefined();
		expect(buildAgentOptions({ ...base, rankingLog: false }).rankingLog).toBe(false);
	});

	it("maps the filee config to agent options, and disables conversion with enabled:false", () => {
		const base = { searchPaths: ["."], workspacePath: root, memoryPath: join(root, "memory.json") };
		expect(buildAgentOptions({ ...base }).filee).toEqual({});
		expect(buildAgentOptions({ ...base, filee: { autoInstall: false } }).filee).toEqual({ autoInstall: false });
		expect(
			buildAgentOptions({
				...base,
				filee: { binaryPath: "/opt/filee", timeoutMs: 5000, dataDir: join(root, "filee-data") },
			}).filee,
		).toEqual({ executable: "/opt/filee", timeoutMs: 5000, dataDir: join(root, "filee-data") });
		expect(buildAgentOptions({ ...base, filee: { enabled: false } }).filee).toBe(false);
	});

	it("rejects a non-object filee field in config.json", () => {
		const path = join(root, "config.json");
		writeFileSync(path, JSON.stringify({ searchPaths: ["."], filee: true }));
		expect(() => resolveConfig({ flags: { config: path }, env: { HOME: root }, cwd: root })).toThrow(
			"'filee' must be an object",
		);
	});

	it("includes resolved languages in agent options", () => {
		const opts = buildAgentOptions({
			searchPaths: ["."],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
			languages: ["ja", "en"],
		});

		expect(opts.languages).toEqual(["ja", "en"]);
	});

	it("resolves a configured catalog model without local runtime config", async () => {
		const resolved = await resolveAgentModel(
			{
				searchPaths: ["."],
				workspacePath: root,
				memoryPath: join(root, "memory.json"),
				model: { provider: "openai", id: "gpt-6-luna" },
			},
			{ configPath: join(root, "missing.toml"), agentDir: join(root, "agent") },
		);
		expect(resolved.model).toMatchObject({ provider: "openai", id: "gpt-6-luna" });
	});

	it("uses stored pi credentials for a catalog model", async () => {
		const agentDir = join(root, "agent");
		mkdirSync(agentDir, { recursive: true });
		writeFileSync(join(agentDir, "auth.json"), JSON.stringify({ openai: { type: "api_key", key: "sk-stored" } }));
		const resolved = await resolveAgentModel(
			{
				searchPaths: ["."],
				workspacePath: root,
				memoryPath: join(root, "memory.json"),
				model: { provider: "openai", id: "gpt-6-luna" },
			},
			{ configPath: join(root, "missing.toml"), agentDir },
		);
		expect(resolved.model).toMatchObject({ provider: "openai", id: "gpt-6-luna" });
		expect(resolved.apiKey).toBe("sk-stored");
		expect(resolved.providerApiKeys).toEqual({ openai: "sk-stored" });
	});

	it("falls back to the pi settings default model when no model is configured", async () => {
		const agentDir = join(root, "agent");
		mkdirSync(agentDir, { recursive: true });
		writeFileSync(
			join(agentDir, "settings.json"),
			JSON.stringify({ defaultProvider: "openai", defaultModel: "gpt-6-luna" }),
		);
		writeFileSync(join(agentDir, "auth.json"), JSON.stringify({ openai: { type: "api_key", key: "sk-stored" } }));
		const resolved = await resolveAgentModel(
			{ searchPaths: ["."], workspacePath: root, memoryPath: join(root, "memory.json") },
			{ configPath: join(root, "missing.toml"), agentDir, cwd: root },
		);
		expect(resolved.model).toMatchObject({ provider: "openai", id: "gpt-6-luna" });
		expect(resolved.apiKey).toBe("sk-stored");
	});

	describe("no model configured and no usable local Codex runtime", () => {
		const bareConfig = (): CliConfig => ({
			searchPaths: ["."],
			workspacePath: root,
			memoryPath: join(root, "memory.json"),
		});

		it("explains how to pick a model instead of surfacing a bare ENOENT", async () => {
			const error = await resolveAgentModel(bareConfig(), {
				configPath: join(root, "missing.toml"),
				agentDir: join(root, "agent"),
				cwd: root,
				env: {},
			}).catch((caught: unknown) => caught);

			expect(error).toBeInstanceOf(ConfigError);
			const message = (error as Error).message;
			expect(message).toMatch(/^No model configured\./);
			expect(message).toContain("autorag tui");
			expect(message).toContain("/login");
			expect(message).toContain('"model"');
			expect(message).toContain("autorag models list");
			expect(message).toContain("ENOENT");
			expect(message).toContain("missing.toml");
		});

		it("keeps the local runtime's own reason when its config is incomplete", async () => {
			const codexConfig = join(root, "codex.toml");
			writeFileSync(codexConfig, "# No provider configured\n");
			const error = await resolveAgentModel(bareConfig(), {
				configPath: codexConfig,
				agentDir: join(root, "agent"),
				cwd: root,
				env: {},
			}).catch((caught: unknown) => caught);

			expect(error).toBeInstanceOf(ConfigError);
			expect((error as Error).message).toContain(`AutoRAG requires model_provider in ${codexConfig}`);
		});

		it("still resolves a complete local Codex runtime", async () => {
			const codexConfig = join(root, "codex.toml");
			writeFileSync(
				codexConfig,
				[
					'model_provider = "proxy"',
					"[model_providers.proxy]",
					'base_url = "http://127.0.0.1:9/v1"',
					'wire_api = "responses"',
					'env_key = "PROXY_KEY"',
					"",
				].join("\n"),
			);
			const resolved = await resolveAgentModel(bareConfig(), {
				configPath: codexConfig,
				agentDir: join(root, "agent"),
				cwd: root,
				env: { PROXY_KEY: "sk-local" },
			});

			expect(resolved.model).toMatchObject({ provider: "proxy", baseUrl: "http://127.0.0.1:9/v1" });
			expect(resolved.apiKey).toBe("sk-local");
		});
	});

	describe("catalog model with a configured endpoint (#1757)", () => {
		const base = () => ({ searchPaths: ["."], workspacePath: root, memoryPath: join(root, "memory.json") });
		const catalogRef = { provider: "openrouter", id: "deepseek/deepseek-v4.1-flash" };
		const resolveWith = (model: CliConfig["model"], env: NodeJS.ProcessEnv = {}) =>
			resolveAgentModel(
				{ ...base(), model },
				{ configPath: join(root, "missing.toml"), agentDir: join(root, "agent"), env },
			);

		it("keeps catalog reasoning, compat, and limits when baseUrl/api restate the catalog endpoint", async () => {
			const catalogOnly = (await resolveWith(catalogRef)).model;
			const withEndpoint = (
				await resolveWith({
					...catalogRef,
					baseUrl: "https://openrouter.ai/api/v1",
					api: "openai-completions",
					apiKeyEnv: "OPENROUTER_API_KEY",
				})
			).model;
			expect(catalogOnly.reasoning).toBe(true);
			expect(catalogOnly.compat).toBeDefined();
			expect(withEndpoint).toEqual(catalogOnly);
		});

		it("overrides only the explicitly configured fields on top of the catalog entry", async () => {
			const catalogOnly = (await resolveWith(catalogRef)).model;
			const overridden = (
				await resolveWith({
					...catalogRef,
					name: "Proxy Flash",
					baseUrl: "https://proxy.example.test/v1",
					api: "openai-responses",
					reasoning: false,
					input: ["text"],
					contextWindow: 64_000,
					maxTokens: 8_000,
				})
			).model;
			expect(overridden).toEqual({
				...catalogOnly,
				name: "Proxy Flash",
				baseUrl: "https://proxy.example.test/v1",
				api: "openai-responses",
				reasoning: false,
				input: ["text"],
				contextWindow: 64_000,
				maxTokens: 8_000,
			});
		});

		it("still passes the configured apiKeyEnv secret for a catalog model with baseUrl", async () => {
			const resolved = await resolveWith(
				{ ...catalogRef, baseUrl: "https://openrouter.ai/api/v1", apiKeyEnv: "MY_ROUTER_KEY" },
				{ MY_ROUTER_KEY: "sk-test" },
			);
			expect(resolved.apiKey).toBe("sk-test");
			expect(resolved.providerApiKeys).toEqual({ openrouter: "sk-test" });
		});

		it("builds a generic model when the catalog has no entry for the configured endpoint", async () => {
			const model = (
				await resolveWith({
					provider: "openrouter",
					id: "private/not-in-catalog",
					baseUrl: "https://openrouter.ai/api/v1",
				})
			).model;
			expect(model).toMatchObject({
				id: "private/not-in-catalog",
				api: "openai-completions",
				reasoning: false,
				input: ["text"],
				contextWindow: 128_000,
				maxTokens: 16_384,
			});
			expect(model.compat).toBeUndefined();
		});
	});

	describe("hosted dazzi provider", () => {
		const MODEL_ID = "z-ai/glm-5.3-flash";
		const base = () => ({ searchPaths: ["."], workspacePath: root, memoryPath: join(root, "memory.json") });
		const options = (agentDir: string, env: NodeJS.ProcessEnv = {}) => ({
			configPath: join(root, "missing.toml"),
			agentDir,
			env,
		});

		/** Persist a catalog snapshot the way a prior /v1/models refresh would. */
		function seedSnapshot(agentDir: string, ids: readonly string[] = [MODEL_ID]): void {
			mkdirSync(agentDir, { recursive: true });
			const models = mapServerModels({
				object: "list",
				data: ids.map((id) => ({
					id,
					name: id,
					context_window: 200_000,
					max_output_tokens: 8_192,
					input_modalities: ["text", "image"],
					reasoning: true,
					pricing: { input: 1, output: 2 },
				})),
			});
			writeFileSync(
				join(agentDir, "models-store.json"),
				JSON.stringify({ dazzi: buildStoreEntry(models, "dazzi", "https://api.dazziapp.com/v1") }),
			);
		}

		const signIn = (agentDir: string) =>
			writeFileSync(
				join(agentDir, "auth.json"),
				JSON.stringify({
					dazzi: { type: "oauth", access: "dz_stored", refresh: "", expires: Number.MAX_SAFE_INTEGER },
				}),
			);

		it("uses the hosted catalog's default chat model when signed in and no model is configured", async () => {
			const agentDir = join(root, "agent");
			seedSnapshot(agentDir);
			signIn(agentDir);

			const resolved = await resolveAgentModel(base(), options(agentDir));

			expect(resolved.model).toMatchObject({ provider: "dazzi", id: MODEL_ID });
			expect(resolved.apiKey).toBe("dz_stored");
		});

		it("defaults to glm-5.3-flash even when the catalog lists other models first", async () => {
			const agentDir = join(root, "agent");
			seedSnapshot(agentDir, ["anthropic/claude-haiku-5.5", MODEL_ID]);
			signIn(agentDir);

			const resolved = await resolveAgentModel(base(), options(agentDir));

			expect(resolved.model).toMatchObject({ provider: "dazzi", id: MODEL_ID });
		});

		it("TUI: picks the dazzi default when signed in and no model is configured", async () => {
			const agentDir = join(root, "agent");
			seedSnapshot(agentDir);
			signIn(agentDir);

			const resolved = await resolveTuiAgentModel(base(), options(agentDir));

			expect(resolved?.model).toMatchObject({ provider: "dazzi", id: MODEL_ID });
		});

		it("TUI: leaves the model unset when signed out so pi shows nothing", async () => {
			const agentDir = join(root, "agent");
			seedSnapshot(agentDir);

			expect(await resolveTuiAgentModel(base(), options(agentDir))).toBeUndefined();
		});

		it("TUI: resolves the configured model when one is set", async () => {
			const agentDir = join(root, "agent");
			seedSnapshot(agentDir);
			signIn(agentDir);

			const resolved = await resolveTuiAgentModel(
				{ ...base(), model: { provider: "dazzi", id: MODEL_ID } },
				options(agentDir),
			);

			expect(resolved?.model).toMatchObject({ provider: "dazzi", id: MODEL_ID });
		});

		it("does not pick a Dazzi model when signed out", async () => {
			const agentDir = join(root, "agent");
			seedSnapshot(agentDir);

			const error = await resolveAgentModel(base(), options(agentDir)).catch((caught: unknown) => caught);

			expect(error).toBeInstanceOf(ConfigError);
			expect((error as Error).message).toContain("No model configured");
		});

		it("lets an explicit model win over the signed-in default", async () => {
			const agentDir = join(root, "agent");
			seedSnapshot(agentDir);
			signIn(agentDir);

			const resolved = await resolveAgentModel(
				{ ...base(), model: { provider: "dazzi", id: MODEL_ID, baseUrl: "https://staging.example.com/v1" } },
				options(agentDir),
			);

			expect(resolved.model.baseUrl).toBe("https://staging.example.com/v1");
		});

		it("resolves the model from the persisted catalog with a stored OAuth credential", async () => {
			const agentDir = join(root, "agent");
			seedSnapshot(agentDir);
			writeFileSync(
				join(agentDir, "auth.json"),
				JSON.stringify({
					dazzi: { type: "oauth", access: "dz_stored", refresh: "", expires: Number.MAX_SAFE_INTEGER },
				}),
			);

			const resolved = await resolveAgentModel(
				{ ...base(), model: { provider: "dazzi", id: MODEL_ID } },
				options(agentDir),
			);

			expect(resolved.model).toMatchObject({
				provider: "dazzi",
				id: MODEL_ID,
				api: "openai-responses",
			});
			expect(resolved.apiKey).toBe("dz_stored");
			expect(resolved.providerApiKeys).toEqual({ dazzi: "dz_stored" });
		});

		it("does not authenticate from AUTORAG_API_KEY: only the stored login counts", async () => {
			const agentDir = join(root, "agent");
			seedSnapshot(agentDir);
			const previous = process.env.AUTORAG_API_KEY;
			process.env.AUTORAG_API_KEY = "dz_env_key";
			try {
				const resolved = await resolveAgentModel(
					{ ...base(), model: { provider: "dazzi", id: MODEL_ID } },
					options(agentDir, { AUTORAG_API_KEY: "dz_env_key" }),
				);
				expect(resolved.model).toMatchObject({ provider: "dazzi", id: MODEL_ID });
				expect(resolved.apiKey).toBeUndefined();
				expect(resolved.providerApiKeys).toBeUndefined();
			} finally {
				if (previous === undefined) delete process.env.AUTORAG_API_KEY;
				else process.env.AUTORAG_API_KEY = previous;
			}
		});

		it("keeps an explicit configured endpoint resolving, authenticated by the stored login", async () => {
			const agentDir = join(root, "agent");
			mkdirSync(agentDir, { recursive: true });
			writeFileSync(
				join(agentDir, "auth.json"),
				JSON.stringify({
					dazzi: { type: "oauth", access: "dz_stored", refresh: "", expires: Number.MAX_SAFE_INTEGER },
				}),
			);
			const resolved = await resolveAgentModel(
				{
					...base(),
					model: {
						provider: "dazzi",
						id: MODEL_ID,
						baseUrl: "https://api.dazziapp.com/v1",
						api: "openai-responses",
					},
				},
				options(agentDir),
			);

			expect(resolved.model).toMatchObject({
				provider: "dazzi",
				id: MODEL_ID,
				api: "openai-responses",
				baseUrl: "https://api.dazziapp.com/v1",
			});
			expect(resolved.apiKey).toBe("dz_stored");
		});

		it("keeps the explicit baseUrl when a catalog snapshot also knows the model", async () => {
			const agentDir = join(root, "agent");
			seedSnapshot(agentDir);
			const resolved = await resolveAgentModel(
				{
					...base(),
					model: {
						provider: "dazzi",
						id: MODEL_ID,
						baseUrl: "https://staging.example.com/v1",
					},
				},
				options(agentDir),
			);

			expect(resolved.model.baseUrl).toBe("https://staging.example.com/v1");
			expect(resolved.model.contextWindow).toBe(200_000);
		});

		it("reports no credential for the explicit-endpoint shape when not signed in, ignoring AUTORAG_API_KEY", async () => {
			const agentDir = join(root, "fresh-agent");
			const resolved = await resolveAgentModel(
				{
					...base(),
					model: {
						provider: "dazzi",
						id: MODEL_ID,
						baseUrl: "https://api.dazziapp.com/v1",
						api: "openai-responses",
					},
				},
				options(agentDir, { AUTORAG_API_KEY: "dz_fresh" }),
			);

			expect(resolved.model).toMatchObject({
				provider: "dazzi",
				id: MODEL_ID,
				baseUrl: "https://api.dazziapp.com/v1",
			});
			expect(resolved.apiKey).toBeUndefined();
		});

		it("fails clearly when the plan is unknown (not signed in, no catalog snapshot)", async () => {
			const agentDir = join(root, "agent");
			const error = await resolveAgentModel(
				{ ...base(), model: { provider: "dazzi", id: MODEL_ID } },
				options(agentDir),
			).catch((caught: unknown) => caught);

			expect(error).toBeInstanceOf(ConfigError);
			expect((error as Error).message).toContain(`Unknown configured model: dazzi/${MODEL_ID}`);
		});

		describe("a configured model the cached snapshot does not list", () => {
			const NEW_ID = "qwen/qwen3.8-flash";
			let plan: FakeServer | undefined;
			const savedBaseUrl = process.env.AUTORAG_BASE_URL;

			afterEach(async () => {
				await plan?.close();
				plan = undefined;
				if (savedBaseUrl === undefined) delete process.env.AUTORAG_BASE_URL;
				else process.env.AUTORAG_BASE_URL = savedBaseUrl;
			});

			async function serve(ids: readonly string[]): Promise<FakeServer> {
				plan = await startFakeServer((request) =>
					request.url === "/v1/models"
						? {
								body: {
									object: "list",
									data: ids.map((id) => ({
										id,
										name: id,
										context_window: 200_000,
										max_output_tokens: 8_192,
										input_modalities: ["text", "image"],
										reasoning: true,
										pricing: { input: 1, output: 2 },
									})),
								},
							}
						: { status: 404 },
				);
				process.env.AUTORAG_BASE_URL = plan.url;
				return plan;
			}

			it("resolves once the server lists it: a model added after sign-in needs no re-login", async () => {
				const agentDir = join(root, "agent");
				seedSnapshot(agentDir);
				signIn(agentDir);
				const server = await serve([MODEL_ID, NEW_ID]);

				const resolved = await resolveAgentModel(
					{ ...base(), model: { provider: "dazzi", id: NEW_ID } },
					options(agentDir),
				);

				expect(resolved.model).toMatchObject({ provider: "dazzi", id: NEW_ID });
				expect(resolved.apiKey).toBe("dz_stored");
				expect(server.requests).toHaveLength(1);
			});

			it("still reports an unknown model when the server does not serve it either", async () => {
				const agentDir = join(root, "agent");
				seedSnapshot(agentDir);
				signIn(agentDir);
				const server = await serve([MODEL_ID]);

				const error = await resolveAgentModel(
					{ ...base(), model: { provider: "dazzi", id: NEW_ID } },
					options(agentDir),
				).catch((caught: unknown) => caught);

				expect(error).toBeInstanceOf(ConfigError);
				expect((error as Error).message).toContain(`Unknown configured model: dazzi/${NEW_ID}`);
				expect(server.requests).toHaveLength(1);
			});

			it("does not ask the server for a model the snapshot already lists", async () => {
				const agentDir = join(root, "agent");
				seedSnapshot(agentDir);
				signIn(agentDir);
				const server = await serve([MODEL_ID, NEW_ID]);

				await resolveAgentModel({ ...base(), model: { provider: "dazzi", id: MODEL_ID } }, options(agentDir));

				expect(server.requests).toHaveLength(0);
			});

			it("does not ask the server when signed out", async () => {
				const agentDir = join(root, "agent");
				seedSnapshot(agentDir);
				const server = await serve([MODEL_ID, NEW_ID]);

				const error = await resolveAgentModel(
					{ ...base(), model: { provider: "dazzi", id: NEW_ID } },
					options(agentDir),
				).catch((caught: unknown) => caught);

				expect(error).toBeInstanceOf(ConfigError);
				expect(server.requests).toHaveLength(0);
			});
		});
	});

	it("validates MinSync embedder boundaries", () => {
		expect(normalizeEmbedder({ id: "embed", dimension: 3 }, "minSync.embedder")).toEqual({
			id: "embed",
			dimension: 3,
		});
		expect(() => normalizeEmbedder({ dimension: 0 }, "minSync.embedder")).toThrow(ConfigError);
	});

	it("reads a config written for the removed llama-server runtime without failing, keeping what still applies", () => {
		// `autorag setup --profile` used to write `{ id: <gguf file>, profile, dimension, prefixes }`. The profile
		// and the GGUF id name a runtime that no longer exists; dropping them lets the embedder fall back to
		// MinSync's own Qwen3, while the dimension and prefixes the operator may have tuned are preserved.
		expect(
			normalizeEmbedder(
				{
					id: "Qwen3-Embedding-0.6B-Q8_0.gguf",
					profile: "qwen3-embedding-0.6b",
					dimension: 1024,
					queryPrefix: "q:",
					passagePrefix: "p:",
				},
				"minSync.embedder",
			),
		).toEqual({ dimension: 1024, queryPrefix: "q:", passagePrefix: "p:" });
	});

	it("keeps rejecting an unknown embedder field", () => {
		expect(() => normalizeEmbedder({ extraArgs: ["--x"] }, "minSync.embedder")).toThrow(ConfigError);
	});

	it("validates the MinSync chunk size", () => {
		expect(normalizeIndexingConfig({ minSync: { maxChunkSize: 1000 } }).minSync.maxChunkSize).toBe(1000);
		expect(() => normalizeIndexingConfig({ minSync: { maxChunkSize: 0 } })).toThrow(ConfigError);
	});

	it("ignores a legacy minSync.binaryPath instead of rejecting the config", () => {
		// Configs written before MinSync moved to PATH resolution still carry this
		// key; rejecting it would break every command for existing installs.
		const config = normalizeIndexingConfig({
			minSync: { enabled: true, binaryPath: "/usr/local/bin/minsync" } as never,
		}).minSync;
		expect(config.enabled).toBe(true);
		expect(config).not.toHaveProperty("binaryPath");
		expect(() => normalizeIndexingConfig({ minSync: { nope: true } as never })).toThrow(ConfigError);
	});

	it("rejects malformed JSON config", () => {
		const path = join(root, "bad.json");
		mkdirSync(root, { recursive: true });
		writeFileSync(path, "{");
		expect(() => resolveConfig({ flags: { config: path }, cwd: root })).toThrow(ConfigError);
	});
});

describe("ltr config", () => {
	const write = (ltr: unknown): string => {
		const path = join(root, "ltr-config.json");
		writeFileSync(
			path,
			JSON.stringify({ searchPaths: ["."], workspacePath: root, memoryPath: join(root, "memory.json"), ltr }),
		);
		return path;
	};
	const read = (ltr: unknown) => resolveConfig({ flags: { config: write(ltr) }, env: { HOME: root }, cwd: root });

	it("is off with no ltr block: serving stays disabled and nothing is pinned", () => {
		const config = resolveConfig({ flags: { config: write(undefined) }, env: { HOME: root }, cwd: root });
		expect(config.ltr).toBeUndefined();
		expect(buildAgentOptions(config).ltr).toMatchObject({ enabled: false });
		expect(buildAgentOptions(config).ltr?.model).toBeUndefined();
		expect(buildAgentOptions(config).ltr?.autoTrain).toBeUndefined();
	});

	it("reads enabled, model and autoTrain", () => {
		const config = read({ enabled: true, model: "xgb-1", autoTrain: { enabled: true, minNewRuns: 200 } });
		expect(config.ltr).toEqual({ enabled: true, model: "xgb-1", autoTrain: { enabled: true, minNewRuns: 200 } });
		expect(buildAgentOptions(config).ltr).toMatchObject({
			enabled: true,
			model: "xgb-1",
			autoTrain: { enabled: true, minNewRuns: 200 },
		});
	});

	it("defaults to disabled, `latest` and no auto-training for a bare block", () => {
		const config = read({});
		expect(buildAgentOptions(config).ltr).toMatchObject({ enabled: false });
		expect(config.ltr?.autoTrain).toBeUndefined();
	});

	it("saves a change made by the agent into the ltr block only, and only when the config file exists", () => {
		const path = write({ enabled: false });
		const raw = JSON.parse(readFileSync(path, "utf-8")) as Record<string, unknown>;
		writeFileSync(path, JSON.stringify({ ...raw, rerank: { model: "keep-me" } }));
		const config = resolveConfig({ flags: { config: path }, env: { HOME: root }, cwd: root });
		const persist = buildAgentOptions(config).ltr?.persist;
		expect(persist).toBeDefined();
		persist?.({ enabled: true, model: "xgb-2" });
		const after = JSON.parse(readFileSync(path, "utf-8")) as Record<string, unknown>;
		expect(after.ltr).toEqual({ enabled: true, model: "xgb-2" });
		expect(after.rerank).toEqual({ model: "keep-me" });

		const missing = buildAgentOptions({ ...config, configPath: join(root, "absent.json") }).ltr?.persist;
		expect(missing).toBeUndefined();
	});

	it("rejects unknown fields and wrong types with the field path", () => {
		expect(() => read({ enabled: "yes" })).toThrow(/ltr\.enabled must be a boolean/u);
		expect(() => read({ model: "" })).toThrow(/ltr\.model must be a non-empty string/u);
		expect(() => read({ model: "../escape" })).toThrow(/ltr\.model/u);
		expect(() => read({ autoTrain: { minNewRuns: 0 } })).toThrow(
			/ltr\.autoTrain\.minNewRuns must be a positive integer/u,
		);
		expect(() => read({ nope: 1 })).toThrow(/ltr\.nope is not a recognized field/u);
		expect(() => read(true)).toThrow(/ltr must be an object/u);
	});
});

describe("writeDefaultConfig session-model decision defaults", () => {
	const alibabaModel = { provider: "alibaba", id: "qwen4-max" } as const;

	function writeWith(partial: Partial<CliConfig>): CliConfig {
		const path = join(root, "config.json");
		writeDefaultConfig(
			path,
			{ searchPaths: ["docs"], workspacePath: root, memoryPath: join(root, "memory.json"), ...partial },
			{ cwd: root },
		);
		return JSON.parse(readFileSync(path, "utf8")) as CliConfig;
	}

	it("routes jev and query decomposition to the session model for a provider without decision models", () => {
		const written = writeWith({ model: alibabaModel });
		expect(written.jev).toEqual({ backend: "sllm", sllm: { model: alibabaModel } });
		expect(written.queryDecomposition).toEqual({ model: alibabaModel });
	});

	it("keeps the existing jev default for a provider with decision models", () => {
		const written = writeWith({ model: { provider: "openai", id: "gpt-6-luna" } });
		expect(written.jev).toEqual({ backend: "openrouter" });
		expect(written.queryDecomposition).toEqual({ model: { provider: "openrouter", id: "qwen/qwen3.7-flash" } });
	});

	it("respects explicit jev and queryDecomposition over the session-model default", () => {
		const written = writeWith({
			model: alibabaModel,
			jev: { backend: "openrouter" },
			queryDecomposition: false,
		});
		expect(written.jev).toEqual({ backend: "openrouter" });
		expect(written.queryDecomposition).toBe(false);
	});

	it("keeps the existing defaults when no model is configured", () => {
		const written = writeWith({});
		expect(written.jev).toEqual({ backend: "openrouter" });
		expect(written.queryDecomposition).toEqual({ model: { provider: "openrouter", id: "qwen/qwen3.7-flash" } });
	});

	it("keeps the existing jev default for a dazzi session model", () => {
		const written = writeWith({ model: { provider: "dazzi", id: "qwen/qwen4-max" } });
		expect(written.jev).toEqual({ backend: "openrouter" });
		expect(written.queryDecomposition).toEqual({ model: { provider: "openrouter", id: "qwen/qwen3.7-flash" } });
	});

	it("keeps the dazzi jev default for a signed-in user with a provider without decision models", () => {
		const agentDir = join(root, "agent");
		mkdirSync(agentDir, { recursive: true });
		writeFileSync(
			join(agentDir, "auth.json"),
			JSON.stringify({
				dazzi: { type: "oauth", access: "dz_login", refresh: "", expires: Number.MAX_SAFE_INTEGER },
			}),
		);
		const previousAgentDir = process.env.PI_CODING_AGENT_DIR;
		process.env.PI_CODING_AGENT_DIR = agentDir;
		try {
			expect(defaultJevBackend()).toBe("dazzi");
			const written = writeWith({ model: alibabaModel });
			expect(written.jev).toEqual({ backend: "dazzi" });
		} finally {
			if (previousAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
			else process.env.PI_CODING_AGENT_DIR = previousAgentDir;
		}
	});
});
