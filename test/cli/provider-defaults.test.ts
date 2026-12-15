import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ModelRuntime } from "@earendil-works/pi-coding-agent";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { resolveAudioParserOptions } from "../../src/agent/audio-parse-runtime.ts";
import { createDecisionModels } from "../../src/agent/decision-model-check.ts";
import {
	buildAgentOptions,
	type CliConfig,
	defaultJevBackend,
	resolveAgentModel,
	resolveQueryDecompositionModel,
	resolveSllmDecisionModel,
	resolveTuiAgentModel,
	writeDefaultConfig,
} from "../../src/cli/config.ts";

let root: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-provider-defaults-"));
});

afterEach(() => {
	vi.unstubAllEnvs();
	rmSync(root, { recursive: true, force: true });
});

function baseConfig(overrides: Partial<CliConfig> = {}): CliConfig {
	return {
		searchPaths: ["."],
		workspacePath: root,
		memoryPath: join(root, "memory.json"),
		minSync: { autoInstall: false },
		...overrides,
	};
}

async function isolatedRuntime(agentDir: string): Promise<ModelRuntime> {
	return ModelRuntime.create({
		authPath: join(agentDir, "auth.json"),
		modelsPath: join(agentDir, "models.json"),
		allowModelNetwork: false,
	});
}

describe("provider-adaptive universal defaults", () => {
	it("auto-selects OpenAI decision backend, chat model, decomposition, and sLLM for OPENAI_API_KEY-only users", async () => {
		const agentDir = join(root, "agent");
		const env = { OPENAI_API_KEY: "sk-openai-only" };
		const opts = {
			runtime: await isolatedRuntime(agentDir),
			agentDir,
			env,
			configPath: join(root, "missing.toml"),
		};

		expect(defaultJevBackend(agentDir, env)).toBe("openai");
		expect(buildAgentOptions(baseConfig(), agentDir, env).jev).toEqual({ backend: "openai" });

		const chat = await resolveAgentModel(baseConfig(), opts);
		expect(chat.model.provider).toBe("openai");
		expect(chat.apiKey).toBe("sk-openai-only");

		const decompose = await resolveQueryDecompositionModel(baseConfig(), opts);
		expect(decompose?.model.provider).toBe("openai");
		expect(decompose?.apiKey).toBe("sk-openai-only");

		const sllm = await resolveSllmDecisionModel(baseConfig(), opts);
		expect(sllm?.model.provider).toBe("openai");
		expect(sllm?.apiKey).toBe("sk-openai-only");
	});

	it("routes Anthropic-only users to an Anthropic chat model and Anthropic fast sLLM/decomposition fallback", async () => {
		const agentDir = join(root, "agent");
		const env = { ANTHROPIC_API_KEY: "sk-ant-only" };
		const opts = {
			runtime: await isolatedRuntime(agentDir),
			agentDir,
			env,
			configPath: join(root, "missing.toml"),
		};

		expect(buildAgentOptions(baseConfig(), agentDir, env).jev).toEqual({ backend: "openrouter" });

		const chat = await resolveAgentModel(baseConfig(), opts);
		expect(chat.model.provider).toBe("anthropic");
		expect(chat.apiKey).toBe("sk-ant-only");

		const decompose = await resolveQueryDecompositionModel(baseConfig(), opts);
		expect(decompose?.model.provider).toBe("anthropic");
		expect(decompose?.apiKey).toBe("sk-ant-only");

		const sllm = await resolveSllmDecisionModel(baseConfig(), opts);
		expect(sllm?.model.provider).toBe("anthropic");
		expect(sllm?.apiKey).toBe("sk-ant-only");
	});

	it("routes Gemini-only users to Google chat, fast decomposition, and fast sLLM fallback", async () => {
		const agentDir = join(root, "agent");
		const env = { GEMINI_API_KEY: "gem-only-key" };
		const opts = {
			runtime: await isolatedRuntime(agentDir),
			agentDir,
			env,
			configPath: join(root, "missing.toml"),
		};

		const chat = await resolveAgentModel(baseConfig(), opts);
		expect(chat.model.provider).toBe("google");
		expect(chat.apiKey).toBe("gem-only-key");

		const decompose = await resolveQueryDecompositionModel(baseConfig(), opts);
		expect(decompose?.model.provider).toBe("google");
		expect(decompose?.apiKey).toBe("gem-only-key");

		const sllm = await resolveSllmDecisionModel(baseConfig(), opts);
		expect(sllm?.model.provider).toBe("google");
		expect(sllm?.apiKey).toBe("gem-only-key");
	});

	it("keeps OpenRouter defaults when OPENROUTER_API_KEY is present and respects preferred decision provider", async () => {
		const agentDir = join(root, "agent");
		const openrouterEnv = { OPENROUTER_API_KEY: "sk-or-only" };
		const opts = {
			runtime: await isolatedRuntime(agentDir),
			agentDir,
			env: openrouterEnv,
			configPath: join(root, "missing.toml"),
		};

		expect(buildAgentOptions(baseConfig(), agentDir, openrouterEnv).jev).toEqual({ backend: "openrouter" });
		const decompose = await resolveQueryDecompositionModel(baseConfig(), opts);
		expect(`${decompose?.model.provider}/${decompose?.model.id}`).toBe("openrouter/qwen/qwen3.7-flash");

		const sllm = await resolveSllmDecisionModel(baseConfig(), opts);
		expect(`${sllm?.model.provider}/${sllm?.model.id}`).toBe("openrouter/qwen/qwen3.7-flash");

		const bothEnv = { OPENROUTER_API_KEY: "sk-or", OPENAI_API_KEY: "sk-oai" };
		expect(
			buildAgentOptions(baseConfig({ model: { provider: "openai", id: "gpt-5-mini" } }), agentDir, bothEnv).jev,
		).toEqual({ backend: "openai" });
	});

	it("supports custom OpenAI-compatible local endpoints (Ollama/vLLM) with no API key for sLLM and decomposition", async () => {
		const agentDir = join(root, "agent");
		const ollamaConfig = baseConfig({
			model: {
				provider: "ollama",
				id: "qwen3:8b",
				api: "openai-completions",
				baseUrl: "http://127.0.0.1:11434/v1",
			},
		});
		const opts = {
			runtime: await isolatedRuntime(agentDir),
			agentDir,
			env: {},
			configPath: join(root, "missing.toml"),
		};

		const decompose = await resolveQueryDecompositionModel(ollamaConfig, opts);
		expect(decompose).toBeUndefined();

		const sllm = await resolveSllmDecisionModel(ollamaConfig, opts);
		expect(sllm?.model).toMatchObject({
			provider: "ollama",
			id: "qwen3:8b",
			baseUrl: "http://127.0.0.1:11434/v1",
		});
	});

	it("detects stored Pi auth.json credentials when env is empty and ignores them in environment-only mode", async () => {
		const agentDir = join(root, "agent");
		mkdirSync(agentDir, { recursive: true });
		writeFileSync(
			join(agentDir, "auth.json"),
			JSON.stringify({ anthropic: { type: "api_key", key: "sk-ant-stored" } }),
		);
		const runtime = await isolatedRuntime(agentDir);
		const opts = { runtime, agentDir, env: {}, configPath: join(root, "missing.toml") };

		const chat = await resolveAgentModel(baseConfig(), opts);
		expect(chat.model.provider).toBe("anthropic");
		expect(chat.apiKey).toBe("sk-ant-stored");

		const sllm = await resolveSllmDecisionModel(baseConfig(), opts);
		expect(sllm?.model.provider).toBe("anthropic");
		expect(sllm?.apiKey).toBe("sk-ant-stored");

		vi.stubEnv("AUTORAG_AUTH_MODE", "environment");
		const envOnlyOpts = {
			runtime: await isolatedRuntime(agentDir),
			agentDir,
			env: { AUTORAG_AUTH_MODE: "environment", OPENAI_API_KEY: "sk-oai-env" },
			configPath: join(root, "missing.toml"),
		};
		expect(defaultJevBackend(agentDir, envOnlyOpts.env)).toBe("openai");
		const envOnlySllm = await resolveSllmDecisionModel(baseConfig(), envOnlyOpts);
		expect(envOnlySllm?.model.provider).toBe("openai");
	});

	it("does not bake hardcoded OpenRouter jev or queryDecomposition into newly written default configs", () => {
		const path = join(root, "config.json");
		writeDefaultConfig(path, { workspacePath: root }, { cwd: root, env: {} });
		const written = JSON.parse(readFileSync(path, "utf8")) as Record<string, unknown>;
		expect(written).not.toHaveProperty("jev");
		expect(written).not.toHaveProperty("queryDecomposition");
	});

	it("accepts GOOGLE_API_KEY alias for Gemini-only users and auto-selects TUI model only when credentials exist", async () => {
		const agentDir = join(root, "agent");
		const runtime = await isolatedRuntime(agentDir);
		const emptyTui = await resolveTuiAgentModel(baseConfig(), {
			runtime,
			agentDir,
			env: {},
			configPath: join(root, "missing.toml"),
		});
		expect(emptyTui).toBeUndefined();

		const googleEnv = { GOOGLE_API_KEY: "goog-alias-key" };
		const tui = await resolveTuiAgentModel(baseConfig(), {
			runtime,
			agentDir,
			env: googleEnv,
			configPath: join(root, "missing.toml"),
		});
		expect(tui?.model.provider).toBe("google");
		expect(tui?.apiKey).toBe("goog-alias-key");
	});

	it("adapts remote audioParse provider selection to available API keys instead of requiring OpenRouter", () => {
		const agentDir = join(root, "agent");
		const openaiAudio = resolveAudioParserOptions({
			audioParse: { enabled: true },
			agentDir,
			env: { OPENAI_API_KEY: "sk-oai-audio" },
		});
		expect(openaiAudio?.model).toBe("gpt-4o-mini-transcribe");

		const groqAudio = resolveAudioParserOptions({
			audioParse: { enabled: true },
			agentDir,
			env: { GROQ_API_KEY: "gsk-audio" },
		});
		expect(groqAudio?.model).toBe("whisper-large-v3-turbo");
	});

	it("falls back to provider-adapted sLLM with fallbackFrom warning when primary decision backend has no credentials", async () => {
		const agentDir = join(root, "agent");
		const env = { ANTHROPIC_API_KEY: "sk-ant-only" };
		const opts = {
			runtime: await isolatedRuntime(agentDir),
			agentDir,
			env,
			configPath: join(root, "missing.toml"),
		};
		const sllm = await resolveSllmDecisionModel(baseConfig(), opts);
		expect(sllm?.model.provider).toBe("anthropic");
		const models = createDecisionModels({
			backend: {
				name: "openrouter",
				async judge() {
					throw new Error("no jev credentials");
				},
			},
			sllm: {
				name: "sllm",
				async judge() {
					return {
						answers: [{ answer: 0.9 }, { answer: "decision_model", confidence: 0.9 }],
						model: `${sllm!.model.provider}/${sllm!.model.id}`,
						latencyMs: 1,
					};
				},
			},
		});
		const status = await models.check();
		expect(status.backend).toBe("sllm");
		expect(status.model).toBe(`${sllm!.model.provider}/${sllm!.model.id}`);
		expect(status.fallbackFrom?.reason).toBe("missing-credential");
	});
});
