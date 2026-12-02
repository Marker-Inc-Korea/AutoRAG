import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ModelRuntime } from "@earendil-works/pi-coding-agent";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { resolveAgentModel } from "../../src/cli/config.ts";
import {
	registerUpstageProvider,
	UPSTAGE_API_KEY_ENV,
	UPSTAGE_BUILTIN_MODELS,
	UPSTAGE_DEFAULT_BASE_URL,
	UPSTAGE_PROVIDER_ID,
} from "../../src/providers/upstage.ts";
import { type FakeServer, startFakeServer } from "../cloud/helpers/fake-server.ts";

let root: string;
let agentDir: string;
let server: FakeServer | undefined;
const savedUpstageKey = process.env[UPSTAGE_API_KEY_ENV];

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-upstage-provider-"));
	agentDir = join(root, "agent");
	mkdirSync(agentDir, { recursive: true });
	delete process.env[UPSTAGE_API_KEY_ENV];
});

afterEach(async () => {
	await server?.close();
	server = undefined;
	if (savedUpstageKey === undefined) delete process.env[UPSTAGE_API_KEY_ENV];
	else process.env[UPSTAGE_API_KEY_ENV] = savedUpstageKey;
	rmSync(root, { recursive: true, force: true });
});

describe("registerUpstageProvider", () => {
	it("registers the official Upstage provider with Solar chat models and API key login", async () => {
		const runtime = await ModelRuntime.create({
			authPath: join(agentDir, "auth.json"),
			modelsPath: join(agentDir, "models.json"),
			allowModelNetwork: false,
		});
		await registerUpstageProvider(runtime, {});

		const provider = runtime.getProvider(UPSTAGE_PROVIDER_ID);
		expect(provider).toBeDefined();
		expect(provider?.name).toBe("Upstage");
		expect(provider?.baseUrl).toBe(UPSTAGE_DEFAULT_BASE_URL);
		expect(provider?.auth.apiKey?.login).toBeTypeOf("function");

		const ids = runtime.getModels(UPSTAGE_PROVIDER_ID).map((m) => m.id);
		expect(ids).toContain("solar-pro-4");
		expect(ids).toContain("solar-mini-4");
		expect(ids).toContain("solar-mini-4-5-preview");
		expect(ids.length).toBeGreaterThanOrEqual(UPSTAGE_BUILTIN_MODELS.length);
	});

	it("authenticates from UPSTAGE_API_KEY environment variable", async () => {
		process.env[UPSTAGE_API_KEY_ENV] = "up_test_key_123";
		const runtime = await ModelRuntime.create({
			authPath: join(agentDir, "auth.json"),
			modelsPath: join(agentDir, "models.json"),
			allowModelNetwork: false,
		});
		await registerUpstageProvider(runtime, process.env);

		const auth = await runtime.getAuth(UPSTAGE_PROVIDER_ID);
		expect(auth?.auth.apiKey).toBe("up_test_key_123");
		expect(runtime.hasConfiguredAuth(UPSTAGE_PROVIDER_ID)).toBe(true);
	});

	it("discovers additional chat models from /v1/models when authenticated while keeping built-ins", async () => {
		process.env[UPSTAGE_API_KEY_ENV] = "up_live_key";
		let receivedAuth: string | undefined;
		server = await startFakeServer((req) => {
			if (req.url === "/v1/models") {
				receivedAuth = req.headers.authorization;
				return {
					body: {
						object: "list",
						data: [
							{ id: "solar-pro-4", object: "model" },
							{ id: "solar-pro-5-preview", object: "model" },
							{ id: "embedding-query", object: "model" },
							{ id: "document-parse", object: "model" },
						],
					},
				};
			}
			return { status: 404 };
		});

		const runtime = await ModelRuntime.create({
			authPath: join(agentDir, "auth.json"),
			modelsPath: join(agentDir, "models.json"),
			allowModelNetwork: false,
		});
		await registerUpstageProvider(runtime, { ...process.env, UPSTAGE_BASE_URL: `${server.url}/v1` });
		await runtime.refresh({ allowNetwork: true, providers: [UPSTAGE_PROVIDER_ID], force: true });

		expect(receivedAuth).toBe("Bearer up_live_key");
		const ids = runtime.getModels(UPSTAGE_PROVIDER_ID).map((m) => m.id);
		expect(ids).toContain("solar-pro-4");
		expect(ids).toContain("solar-mini-4-5-preview");
		expect(ids).toContain("solar-pro-5-preview");
		expect(ids).not.toContain("embedding-query");
		expect(ids).not.toContain("document-parse");
	});

	it("keeps built-in models when /v1/models fails or returns 401", async () => {
		process.env[UPSTAGE_API_KEY_ENV] = "up_bad_key";
		server = await startFakeServer(() => ({ status: 401, body: { error: { message: "invalid_api_key" } } }));

		const runtime = await ModelRuntime.create({
			authPath: join(agentDir, "auth.json"),
			modelsPath: join(agentDir, "models.json"),
			allowModelNetwork: false,
		});
		await registerUpstageProvider(runtime, { ...process.env, UPSTAGE_BASE_URL: `${server.url}/v1` });
		await runtime.refresh({ allowNetwork: true, providers: [UPSTAGE_PROVIDER_ID], force: true });

		const ids = runtime.getModels(UPSTAGE_PROVIDER_ID).map((m) => m.id);
		expect(ids).toContain("solar-pro-4");
		expect(ids).toContain("solar-mini-4-5-preview");
	});

	it("resolves upstage/solar-mini-4-5-preview through resolveAgentModel", async () => {
		process.env[UPSTAGE_API_KEY_ENV] = "up_resolve_test_key";
		const resolved = await resolveAgentModel(
			{
				searchPaths: [],
				workspacePath: root,
				memoryPath: join(root, "memory.json"),
				model: { provider: UPSTAGE_PROVIDER_ID, id: "solar-mini-4-5-preview" },
			},
			{ agentDir, env: process.env },
		);
		expect(resolved.model.provider).toBe(UPSTAGE_PROVIDER_ID);
		expect(resolved.model.id).toBe("solar-mini-4-5-preview");
		expect(resolved.model.baseUrl).toBe(UPSTAGE_DEFAULT_BASE_URL);
		expect(resolved.apiKey).toBe("up_resolve_test_key");
	});
});
