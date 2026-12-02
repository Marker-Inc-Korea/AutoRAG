import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createServer, type Server } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ModelRuntime } from "@earendil-works/pi-coding-agent";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
	fetchOpenRouterModels,
	mapOpenRouterModel,
	OPENROUTER_PROVIDER_ID,
	refreshOpenRouterCatalog,
	registerOpenRouterDynamicCatalog,
} from "../../src/providers/openrouter-catalog.ts";
import { type FakeServer, startFakeServer } from "../cloud/helpers/fake-server.ts";

let root: string;
let agentDir: string;
let server: FakeServer | undefined;
let hanging: Server | undefined;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-openrouter-catalog-"));
	agentDir = join(root, "agent");
	mkdirSync(agentDir, { recursive: true });
});

afterEach(async () => {
	await server?.close();
	server = undefined;
	await new Promise<void>((resolve) => {
		if (hanging === undefined) return resolve();
		hanging.closeAllConnections();
		hanging.close(() => resolve());
		hanging = undefined;
	});
	rmSync(root, { recursive: true, force: true });
});

const liveModelEntry = (id: string, name = id): Record<string, unknown> => ({
	id,
	name,
	context_length: 524_288,
	top_provider: {
		context_length: 524_288,
		max_completion_tokens: 131_072,
	},
	architecture: {
		modality: "text->text",
		input_modalities: ["text"],
		output_modalities: ["text"],
	},
	pricing: {
		prompt: "0.00000001",
		completion: "0.00000004",
		input_cache_read: "0.000000001",
	},
	supported_parameters: ["tools", "reasoning", "reasoning_effort"],
});

describe("mapOpenRouterModel", () => {
	it("maps an OpenRouter /models entry into a Pi chat model config with $/1M pricing and capabilities", () => {
		const mapped = mapOpenRouterModel(
			liveModelEntry("upstage/solar-mini-4-5", "Upstage: Solar Mini 4.5 (Preview)"),
			"https://openrouter.ai/api/v1",
		);
		expect(mapped).toEqual({
			type: "chat",
			id: "upstage/solar-mini-4-5",
			name: "Upstage: Solar Mini 4.5 (Preview)",
			api: "openai-completions",
			baseUrl: "https://openrouter.ai/api/v1",
			input: ["text"],
			reasoning: true,
			contextWindow: 524_288,
			maxTokens: 131_072,
			cost: {
				input: 0.01,
				output: 0.04,
				cacheRead: 0.001,
				cacheWrite: 0,
			},
		});
	});

	it("detects multimodal image input and skips non-text-output models", () => {
		const vision = mapOpenRouterModel(
			{
				...liveModelEntry("vendor/vision-1", "Vision 1"),
				architecture: {
					modality: "text+image->text",
					input_modalities: ["text", "image"],
					output_modalities: ["text"],
				},
			},
			"https://openrouter.ai/api/v1",
		);
		expect(vision?.input).toEqual(["text", "image"]);

		const imageOnly = mapOpenRouterModel(
			{
				id: "vendor/image-gen-1",
				name: "Image Gen",
				architecture: {
					modality: "text->image",
					input_modalities: ["text"],
					output_modalities: ["image"],
				},
			},
			"https://openrouter.ai/api/v1",
		);
		expect(imageOnly).toBeUndefined();
	});

	it("clamps negative router pricing (e.g. -1) to 0", () => {
		const router = mapOpenRouterModel(
			{
				...liveModelEntry("openrouter/auto", "Auto Router"),
				pricing: { prompt: "-1", completion: "-1" },
			},
			"https://openrouter.ai/api/v1",
		);
		expect(router?.cost).toEqual({ input: 0, output: 0, cacheRead: 0, cacheWrite: 0 });
	});
});

describe("fetchOpenRouterModels", () => {
	it("fetches GET /models without requiring an API key", async () => {
		server = await startFakeServer((req) =>
			req.url === "/api/v1/models"
				? {
						body: {
							data: [liveModelEntry("vendor/brand-new-model", "Brand New Model")],
						},
					}
				: { status: 404 },
		);
		const models = await fetchOpenRouterModels({ baseUrl: `${server.url}/api/v1` });
		expect(models.map((m) => m.id)).toEqual(["vendor/brand-new-model"]);
	});
});

describe("registerOpenRouterDynamicCatalog & refreshOpenRouterCatalog", () => {
	// pi only refreshes a provider that has a credential, so without OPENROUTER_API_KEY in the
	// environment these tests never reach the fake /models endpoint. Pin a fake key rather than
	// depend on the developer's shell.
	const savedKey = process.env.OPENROUTER_API_KEY;
	beforeEach(() => {
		process.env.OPENROUTER_API_KEY = "sk-or-test-key";
	});
	afterEach(() => {
		if (savedKey === undefined) delete process.env.OPENROUTER_API_KEY;
		else process.env.OPENROUTER_API_KEY = savedKey;
	});

	async function openRuntime(baseUrl: string): Promise<ModelRuntime> {
		const runtime = await ModelRuntime.create({
			authPath: join(agentDir, "auth.json"),
			modelsPath: join(agentDir, "models.json"),
			allowModelNetwork: false,
		});
		await registerOpenRouterDynamicCatalog(runtime, { baseUrl });
		return runtime;
	}

	it("discovers new models from /models while preserving built-in chat, image, and classifier models", async () => {
		server = await startFakeServer((req) =>
			req.url === "/api/v1/models"
				? {
						body: {
							data: [
								liveModelEntry("vendor/brand-new-solar-99", "Vendor: Brand New Solar 99"),
								liveModelEntry("upstage/solar-mini-4-5", "Upstage: Solar Mini 4.5 (Preview)"),
							],
						},
					}
				: { status: 404 },
		);

		const runtime = await openRuntime(`${server.url}/api/v1`);
		const classifiersBefore = runtime.getModelsOfType("classifier", OPENROUTER_PROVIDER_ID).map((m) => m.id);
		expect(classifiersBefore.length).toBeGreaterThan(0);
		expect(runtime.getModel(OPENROUTER_PROVIDER_ID, "vendor/brand-new-solar-99")).toBeUndefined();

		await refreshOpenRouterCatalog(runtime);

		const added = runtime.getModel(OPENROUTER_PROVIDER_ID, "vendor/brand-new-solar-99");
		expect(added).toBeDefined();
		expect(added?.name).toBe("Vendor: Brand New Solar 99");
		expect(added?.contextWindow).toBe(524_288);
		expect(runtime.getModelsOfType("classifier", OPENROUTER_PROVIDER_ID).map((m) => m.id)).toEqual(classifiersBefore);
		expect(runtime.getModels(OPENROUTER_PROVIDER_ID).length).toBeGreaterThan(100);
	});

	it("persists discovered models so a subsequent offline runtime restores them without network", async () => {
		server = await startFakeServer((req) =>
			req.url === "/api/v1/models"
				? { body: { data: [liveModelEntry("vendor/persisted-model", "Persisted Model")] } }
				: { status: 404 },
		);
		const first = await openRuntime(`${server.url}/api/v1`);
		await refreshOpenRouterCatalog(first);
		expect(first.getModel(OPENROUTER_PROVIDER_ID, "vendor/persisted-model")).toBeDefined();

		await server.close();
		server = undefined;

		const offline = await openRuntime("http://127.0.0.1:1/api/v1");
		expect(offline.getModel(OPENROUTER_PROVIDER_ID, "vendor/persisted-model")).toBeDefined();
	});

	it("throttles repeated refreshes on one runtime unless force is true", async () => {
		let hits = 0;
		server = await startFakeServer((req) => {
			if (req.url === "/api/v1/models") {
				hits += 1;
				return { body: { data: [liveModelEntry(`vendor/model-v${hits}`)] } };
			}
			return { status: 404 };
		});
		let nowMs = 1_000;
		const runtime = await openRuntime(`${server.url}/api/v1`);
		const opts = { minIntervalMs: 10_000, now: () => nowMs };

		await refreshOpenRouterCatalog(runtime, opts);
		await refreshOpenRouterCatalog(runtime, opts);
		expect(hits).toBe(1);

		await refreshOpenRouterCatalog(runtime, { ...opts, force: true });
		expect(hits).toBe(2);

		nowMs += 15_000;
		await refreshOpenRouterCatalog(runtime, opts);
		expect(hits).toBe(3);
	});

	it("keeps built-in models and never throws when the server hangs or returns 500", async () => {
		hanging = createServer(() => undefined);
		await new Promise<void>((resolve) => hanging?.listen(0, "127.0.0.1", () => resolve()));
		const addr = hanging.address();
		const port = typeof addr === "object" && addr !== null ? addr.port : 0;

		const runtime = await openRuntime(`http://127.0.0.1:${port}/api/v1`);
		const beforeCount = runtime.getModels(OPENROUTER_PROVIDER_ID).length;
		await expect(refreshOpenRouterCatalog(runtime, { timeoutMs: 80 })).resolves.toBeUndefined();
		expect(runtime.getModels(OPENROUTER_PROVIDER_ID).length).toBe(beforeCount);
	});

	it("honors models.json baseUrl override for openrouter", async () => {
		server = await startFakeServer((req) =>
			req.url === "/custom-or/models"
				? { body: { data: [liveModelEntry("vendor/proxy-only-model")] } }
				: { status: 404 },
		);
		writeFileSync(
			join(agentDir, "models.json"),
			JSON.stringify({ providers: { openrouter: { baseUrl: `${server.url}/custom-or` } } }),
		);
		const runtime = await ModelRuntime.create({
			authPath: join(agentDir, "auth.json"),
			modelsPath: join(agentDir, "models.json"),
			allowModelNetwork: false,
		});
		await registerOpenRouterDynamicCatalog(runtime);
		await refreshOpenRouterCatalog(runtime);
		expect(runtime.getModel(OPENROUTER_PROVIDER_ID, "vendor/proxy-only-model")).toBeDefined();
	});
});
