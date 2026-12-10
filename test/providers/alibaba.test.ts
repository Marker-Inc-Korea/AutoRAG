import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ModelRuntime } from "@earendil-works/pi-coding-agent";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { resolveAgentModel } from "../../src/cli/config.ts";
import {
	ALIBABA_API_KEY_ENV,
	ALIBABA_BASE_URL_ENV,
	ALIBABA_DEFAULT_BASE_URL,
	ALIBABA_PROVIDER_ID,
	createAlibabaProviderConfig,
	DASHSCOPE_API_KEY_ENV,
	registerAlibabaProvider,
	resolveAlibabaBaseUrl,
} from "../../src/providers/alibaba.ts";

let root: string;
let agentDir: string;
const envNames = [ALIBABA_API_KEY_ENV, DASHSCOPE_API_KEY_ENV, ALIBABA_BASE_URL_ENV] as const;
const savedEnv = new Map<string, string | undefined>();

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-alibaba-provider-"));
	agentDir = join(root, "agent");
	mkdirSync(agentDir, { recursive: true });
	for (const name of envNames) {
		savedEnv.set(name, process.env[name]);
		delete process.env[name];
	}
});

afterEach(() => {
	for (const name of envNames) {
		const saved = savedEnv.get(name);
		if (saved === undefined) delete process.env[name];
		else process.env[name] = saved;
	}
	savedEnv.clear();
	rmSync(root, { recursive: true, force: true });
});

async function createRuntime(): Promise<ModelRuntime> {
	return ModelRuntime.create({
		authPath: join(agentDir, "auth.json"),
		modelsPath: join(agentDir, "models.json"),
		allowModelNetwork: false,
	});
}

describe("registerAlibabaProvider", () => {
	it("registers Alibaba Cloud Model Studio with the qwen4-max chat model", async () => {
		const runtime = await createRuntime();
		await registerAlibabaProvider(runtime, {});

		const provider = runtime.getProvider(ALIBABA_PROVIDER_ID);
		expect(provider).toBeDefined();
		expect(provider?.name).toBe("Alibaba Cloud Model Studio");
		expect(provider?.baseUrl).toBe(ALIBABA_DEFAULT_BASE_URL);

		const model = runtime.getModel(ALIBABA_PROVIDER_ID, "qwen4-max");
		expect(model).toBeDefined();
		expect(model?.input).toContain("image");
		expect(model?.cost).toEqual({ input: 1.5, output: 4.5, cacheRead: 0.075, cacheWrite: 1.875 });
	});

	it("keeps a user-configured alibaba provider from models.json intact", async () => {
		writeFileSync(
			join(agentDir, "models.json"),
			JSON.stringify({
				providers: {
					alibaba: {
						name: "Corporate Alibaba Gateway",
						baseUrl: "https://gateway.example.test/v1",
						api: "openai-completions",
						apiKey: "user-gateway-key",
						models: [
							{ id: "qwen4-max", name: "Qwen4 Max (gateway)" },
							{ id: "qwen-extra", name: "Qwen Extra" },
						],
					},
				},
			}),
		);
		const runtime = await createRuntime();
		await registerAlibabaProvider(runtime, {
			ALIBABA_API_KEY: "env-key",
			ALIBABA_BASE_URL: "https://env.example.test/v1",
		});

		expect(runtime.getProvider(ALIBABA_PROVIDER_ID)?.baseUrl).toBe("https://gateway.example.test/v1");
		expect(runtime.getModel(ALIBABA_PROVIDER_ID, "qwen-extra")?.baseUrl).toBe("https://gateway.example.test/v1");
		expect(runtime.getModel(ALIBABA_PROVIDER_ID, "qwen4-max")?.name).toBe("Qwen4 Max (gateway)");
		const auth = await runtime.getAuth(ALIBABA_PROVIDER_ID);
		expect(auth?.auth.apiKey).toBe("user-gateway-key");
	});

	it("prefers ALIBABA_API_KEY over DASHSCOPE_API_KEY", async () => {
		process.env[ALIBABA_API_KEY_ENV] = "al_key_123";
		process.env[DASHSCOPE_API_KEY_ENV] = "ds_key_456";
		const runtime = await createRuntime();
		await registerAlibabaProvider(runtime, process.env);

		const auth = await runtime.getAuth(ALIBABA_PROVIDER_ID);
		expect(auth?.auth.apiKey).toBe("al_key_123");
		expect(runtime.hasConfiguredAuth(ALIBABA_PROVIDER_ID)).toBe(true);
	});

	it("authenticates from DASHSCOPE_API_KEY when ALIBABA_API_KEY is absent", async () => {
		process.env[DASHSCOPE_API_KEY_ENV] = "ds_key_456";
		const runtime = await createRuntime();
		await registerAlibabaProvider(runtime, process.env);

		const auth = await runtime.getAuth(ALIBABA_PROVIDER_ID);
		expect(auth?.auth.apiKey).toBe("ds_key_456");
		expect(runtime.hasConfiguredAuth(ALIBABA_PROVIDER_ID)).toBe(true);
	});

	it("keeps the $ALIBABA_API_KEY placeholder when neither key is set", () => {
		expect(createAlibabaProviderConfig({}).apiKey).toBe("$ALIBABA_API_KEY");
	});
});

describe("resolveAlibabaBaseUrl", () => {
	it("uses ALIBABA_BASE_URL and trims trailing slashes", () => {
		expect(resolveAlibabaBaseUrl({ ALIBABA_BASE_URL: "https://example.test/v1///" })).toBe("https://example.test/v1");
		expect(createAlibabaProviderConfig({ ALIBABA_BASE_URL: "https://example.test/v1/" }).baseUrl).toBe(
			"https://example.test/v1",
		);
	});

	it("falls back to the default base URL when unset or blank", () => {
		expect(resolveAlibabaBaseUrl({})).toBe(ALIBABA_DEFAULT_BASE_URL);
		expect(resolveAlibabaBaseUrl({ ALIBABA_BASE_URL: "  " })).toBe(ALIBABA_DEFAULT_BASE_URL);
	});
});

describe("resolveAgentModel with alibaba", () => {
	it("resolves alibaba/qwen4-max with image input support", async () => {
		process.env[ALIBABA_API_KEY_ENV] = "al_resolve_test_key";
		const resolved = await resolveAgentModel(
			{
				searchPaths: [],
				workspacePath: root,
				memoryPath: join(root, "memory.json"),
				model: { provider: ALIBABA_PROVIDER_ID, id: "qwen4-max" },
			},
			{ agentDir, env: process.env },
		);
		expect(resolved.model.provider).toBe(ALIBABA_PROVIDER_ID);
		expect(resolved.model.id).toBe("qwen4-max");
		expect(resolved.model.baseUrl).toBe(ALIBABA_DEFAULT_BASE_URL);
		expect(resolved.model.input).toContain("image");
		expect(resolved.apiKey).toBe("al_resolve_test_key");
	});
});
