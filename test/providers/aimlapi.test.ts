import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ModelRuntime } from "@earendil-works/pi-coding-agent";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { resolveAgentModel } from "../../src/cli/config.ts";
import {
	AIMLAPI_API_KEY_ENV,
	AIMLAPI_BASE_URL_ENV,
	AIMLAPI_BUILTIN_MODELS,
	AIMLAPI_DEFAULT_BASE_URL,
	AIMLAPI_PROVIDER_ID,
	registerAimlapiProvider,
} from "../../src/providers/aimlapi.ts";
import { type FakeServer, startFakeServer } from "../cloud/helpers/fake-server.ts";

let root: string;
let agentDir: string;
let server: FakeServer | undefined;
const savedKey = process.env[AIMLAPI_API_KEY_ENV];
const savedBaseUrl = process.env[AIMLAPI_BASE_URL_ENV];

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-aimlapi-provider-"));
	agentDir = join(root, "agent");
	mkdirSync(agentDir, { recursive: true });
	delete process.env[AIMLAPI_API_KEY_ENV];
	delete process.env[AIMLAPI_BASE_URL_ENV];
});

afterEach(async () => {
	await server?.close();
	server = undefined;
	if (savedKey === undefined) delete process.env[AIMLAPI_API_KEY_ENV];
	else process.env[AIMLAPI_API_KEY_ENV] = savedKey;
	if (savedBaseUrl === undefined) delete process.env[AIMLAPI_BASE_URL_ENV];
	else process.env[AIMLAPI_BASE_URL_ENV] = savedBaseUrl;
	rmSync(root, { recursive: true, force: true });
});

async function createRuntime(): Promise<ModelRuntime> {
	return ModelRuntime.create({
		authPath: join(agentDir, "auth.json"),
		modelsPath: join(agentDir, "models.json"),
		allowModelNetwork: false,
	});
}

describe("registerAimlapiProvider", () => {
	it("registers the official AI/ML API provider with built-in chat models and API key login", async () => {
		const runtime = await createRuntime();
		await registerAimlapiProvider(runtime, {});

		const provider = runtime.getProvider(AIMLAPI_PROVIDER_ID);
		expect(provider).toBeDefined();
		expect(provider?.name).toBe("AI/ML API");
		expect(provider?.baseUrl).toBe(AIMLAPI_DEFAULT_BASE_URL);
		expect(provider?.auth.apiKey?.login).toBeTypeOf("function");

		const ids = runtime.getModels(AIMLAPI_PROVIDER_ID).map((model) => model.id);
		for (const model of AIMLAPI_BUILTIN_MODELS) expect(ids).toContain(model.id);
		expect(runtime.getModel(AIMLAPI_PROVIDER_ID, "openai/gpt-4o-mini")?.api).toBe("openai-completions");
	});

	it("authenticates from AIMLAPI_API_KEY environment variable", async () => {
		process.env[AIMLAPI_API_KEY_ENV] = "aiml_test_key_123";
		const runtime = await createRuntime();
		await registerAimlapiProvider(runtime, process.env);

		const auth = await runtime.getAuth(AIMLAPI_PROVIDER_ID);
		expect(auth?.auth.apiKey).toBe("aiml_test_key_123");
		expect(runtime.hasConfiguredAuth(AIMLAPI_PROVIDER_ID)).toBe(true);
	});

	it("overrides the base URL with AIMLAPI_BASE_URL", async () => {
		const runtime = await createRuntime();
		await registerAimlapiProvider(runtime, { [AIMLAPI_BASE_URL_ENV]: "https://proxy.example/v1///" });

		expect(runtime.getProvider(AIMLAPI_PROVIDER_ID)?.baseUrl).toBe("https://proxy.example/v1");
		expect(runtime.getModel(AIMLAPI_PROVIDER_ID, "openai/gpt-4o-mini")?.baseUrl).toBe("https://proxy.example/v1");
	});

	it("discovers additional chat models from /v1/models while keeping built-ins", async () => {
		process.env[AIMLAPI_API_KEY_ENV] = "aiml_live_key";
		let receivedAuth: string | undefined;
		server = await startFakeServer((request) => {
			if (request.url === "/v1/models") {
				receivedAuth = request.headers.authorization;
				return {
					body: {
						object: "list",
						data: [
							{
								id: "openai/gpt-4o-mini",
								type: "openai/chat-completions",
								info: { name: "GPT-4o Mini", contextLength: 128_000 },
							},
							{
								id: "openai/gpt-4o-mini",
								type: "anthropic/messages",
								info: { name: "GPT-4o Mini" },
							},
							{
								id: "acme/reasoner",
								type: "openai/chat-completions",
								info: { name: "Acme Reasoner", contextLength: 256_000, outputMax: 32_000 },
							},
							{ id: "acme/chat-no-type", info: { name: "Acme Chat" } },
							{ id: "acme/embedding", info: { name: "Acme Embedding" } },
							{ id: "acme/image-gen", type: "openai/image-generations", info: { name: "Acme Image" } },
							{ id: "text-embedding-3-small", type: "openai/embeddings" },
						],
					},
				};
			}
			return { status: 404 };
		});

		const runtime = await createRuntime();
		await registerAimlapiProvider(runtime, {
			...process.env,
			[AIMLAPI_BASE_URL_ENV]: `${server.url}/v1`,
		});
		await runtime.refresh({ allowNetwork: true, providers: [AIMLAPI_PROVIDER_ID], force: true });

		expect(receivedAuth).toBe("Bearer aiml_live_key");
		const ids = runtime.getModels(AIMLAPI_PROVIDER_ID).map((model) => model.id);
		expect(ids).toContain("openai/gpt-4o-mini");
		expect(ids).toContain("anthropic/claude-sonnet-4-6");
		expect(ids).toContain("acme/reasoner");
		expect(ids).toContain("acme/chat-no-type");
		expect(ids).not.toContain("acme/embedding");
		expect(ids).not.toContain("acme/image-gen");
		expect(ids).not.toContain("text-embedding-3-small");

		const dynamic = runtime.getModel(AIMLAPI_PROVIDER_ID, "acme/reasoner");
		expect(dynamic?.name).toBe("Acme Reasoner");
		expect(dynamic?.contextWindow).toBe(256_000);
		expect(dynamic?.maxTokens).toBe(32_000);
		expect(dynamic?.baseUrl).toBe(`${server.url}/v1`);
	});

	it("keeps built-in models when /v1/models fails or returns 401", async () => {
		process.env[AIMLAPI_API_KEY_ENV] = "aiml_bad_key";
		server = await startFakeServer(() => ({ status: 401, body: { error: { message: "invalid_api_key" } } }));

		const runtime = await createRuntime();
		await registerAimlapiProvider(runtime, {
			...process.env,
			[AIMLAPI_BASE_URL_ENV]: `${server.url}/v1`,
		});
		await runtime.refresh({ allowNetwork: true, providers: [AIMLAPI_PROVIDER_ID], force: true });

		const ids = runtime.getModels(AIMLAPI_PROVIDER_ID).map((model) => model.id);
		for (const model of AIMLAPI_BUILTIN_MODELS) expect(ids).toContain(model.id);
	});

	it("keeps built-in models when /v1/models returns malformed or empty payloads", async () => {
		process.env[AIMLAPI_API_KEY_ENV] = "aiml_live_key";
		let payload: unknown = { object: "list", data: "invalid" };
		server = await startFakeServer(() => ({ body: payload }));
		const runtime = await createRuntime();
		await registerAimlapiProvider(runtime, {
			...process.env,
			[AIMLAPI_BASE_URL_ENV]: `${server.url}/v1`,
		});
		await runtime.refresh({ allowNetwork: true, providers: [AIMLAPI_PROVIDER_ID], force: true });
		let ids = runtime.getModels(AIMLAPI_PROVIDER_ID).map((model) => model.id);
		for (const model of AIMLAPI_BUILTIN_MODELS) expect(ids).toContain(model.id);

		payload = { object: "list", data: [] };
		await runtime.refresh({ allowNetwork: true, providers: [AIMLAPI_PROVIDER_ID], force: true });
		ids = runtime.getModels(AIMLAPI_PROVIDER_ID).map((model) => model.id);
		for (const model of AIMLAPI_BUILTIN_MODELS) expect(ids).toContain(model.id);
	});

	it("does not call the model endpoint without a key", async () => {
		let calls = 0;
		const fetchImpl = (async () => {
			calls += 1;
			throw new Error("unexpected model listing request");
		}) as unknown as typeof fetch;

		const runtime = await createRuntime();
		await registerAimlapiProvider(runtime, {}, fetchImpl);
		await runtime.refresh({ allowNetwork: true, providers: [AIMLAPI_PROVIDER_ID], force: true });

		expect(calls).toBe(0);
		const ids = runtime.getModels(AIMLAPI_PROVIDER_ID).map((model) => model.id);
		for (const model of AIMLAPI_BUILTIN_MODELS) expect(ids).toContain(model.id);
	});

	it("resolves aimlapi/openai/gpt-4.1-mini through resolveAgentModel with AIMLAPI_API_KEY", async () => {
		process.env[AIMLAPI_API_KEY_ENV] = "aiml_resolve_test_key";
		const resolved = await resolveAgentModel(
			{
				searchPaths: [],
				workspacePath: root,
				memoryPath: join(root, "memory.json"),
				model: { provider: AIMLAPI_PROVIDER_ID, id: "openai/gpt-4.1-mini" },
			},
			{ agentDir, env: process.env },
		);
		expect(resolved.model.provider).toBe(AIMLAPI_PROVIDER_ID);
		expect(resolved.model.id).toBe("openai/gpt-4.1-mini");
		expect(resolved.model.baseUrl).toBe(AIMLAPI_DEFAULT_BASE_URL);
		expect(resolved.apiKey).toBe("aiml_resolve_test_key");
	});

	it("resolves a stored auth.json credential when AIMLAPI_API_KEY is unset", async () => {
		writeFileSync(
			join(agentDir, "auth.json"),
			JSON.stringify({ aimlapi: { type: "api_key", key: "aimlapi_stored_key" } }),
		);
		const resolved = await resolveAgentModel(
			{
				searchPaths: [],
				workspacePath: root,
				memoryPath: join(root, "memory.json"),
				model: { provider: AIMLAPI_PROVIDER_ID, id: "openai/gpt-4o-mini" },
			},
			{ agentDir, env: {} },
		);
		expect(resolved.model.provider).toBe(AIMLAPI_PROVIDER_ID);
		expect(resolved.apiKey).toBe("aimlapi_stored_key");
	});
});
