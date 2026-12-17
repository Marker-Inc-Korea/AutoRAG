import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
	createGenerateImageTool,
	DEFAULT_OPENAI_IMAGE_MODEL_ID,
	DEFAULT_OPENROUTER_IMAGE_MODEL_ID,
	GENERATE_IMAGE_TOOL_NAME,
	generateImage,
	type ImageGenerationProgressEvent,
	resolveImageGenerationBackend,
} from "../../src/agent/image-generation-tool.ts";
import { normalizeImageGenerationConfig } from "../../src/cli/config.ts";
import { DAZZI_IMAGE_MODEL_IDS, DEFAULT_DAZZI_IMAGE_MODEL_ID } from "../../src/cloud/config.ts";
import {
	discoverImageModels,
	fetchDazziImageModels,
	fetchOpenRouterImageModels,
	staticImageModelsForProvider,
} from "../../src/providers/image-catalog.ts";

const ONE_PIXEL_PNG_B64 =
	"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

const tempDirs: string[] = [];

function makeTempDir(): string {
	const dir = mkdtempSync(join(tmpdir(), "autorag-imggen-"));
	tempDirs.push(dir);
	return dir;
}

function makeSseResponse(events: readonly string[]): Response {
	const encoder = new TextEncoder();
	const stream = new ReadableStream<Uint8Array>({
		start(controller) {
			for (const chunk of events) controller.enqueue(encoder.encode(chunk));
			controller.close();
		},
	});
	return new Response(stream, {
		status: 200,
		headers: { "content-type": "text/event-stream; charset=utf-8" },
	});
}

afterEach(() => {
	vi.restoreAllMocks();
	while (tempDirs.length > 0) {
		const dir = tempDirs.pop();
		if (dir) rmSync(dir, { recursive: true, force: true });
	}
});

describe("normalizeImageGenerationConfig", () => {
	it("accepts provider, model, quality, size, and false", () => {
		expect(
			normalizeImageGenerationConfig({
				provider: "dazzi",
				model: "gpt-image-2.6-flare",
				quality: "high",
				size: "1536x1024",
			}),
		).toEqual({
			provider: "dazzi",
			model: "gpt-image-2.6-flare",
			quality: "high",
			size: "1536x1024",
		});
		expect(normalizeImageGenerationConfig(false)).toBe(false);
	});

	it("rejects invalid quality or non-object values", () => {
		expect(() => normalizeImageGenerationConfig("invalid")).toThrow();
		expect(() => normalizeImageGenerationConfig({ quality: "ultra-mega" })).toThrow();
	});
});

describe("resolveImageGenerationBackend", () => {
	it("exposes google/gemini-nano-banana-3 as Dazzi and OpenRouter default and gpt-image-2.6-flare as OpenAI default", () => {
		expect(DEFAULT_DAZZI_IMAGE_MODEL_ID).toBe("google/gemini-nano-banana-3");
		expect(DEFAULT_OPENROUTER_IMAGE_MODEL_ID).toBe("google/gemini-nano-banana-3");
		expect(DEFAULT_OPENAI_IMAGE_MODEL_ID).toBe("gpt-image-2.6-flare");
		expect(DAZZI_IMAGE_MODEL_IDS).toEqual([
			"google/gemini-nano-banana-3",
			"google/gemini-3.1-flash-lite-image",
			"black-forest-labs/flux-3-image-klein",
			"black-forest-labs/flux-3-1-image",
			"bytedance-seed/seedream-5-0-flash",
			"bytedance-seed/seedream-5-5",
			"qwen/qwen-image-2.1-turbo",
			"gpt-image-2.6-flare",
			"gpt-image-2.6-sunburst",
			"gpt-image-2.5-flare",
			"gpt-image-2.5-sunburst",
		]);
	});

	it("prefers Dazzi with DEFAULT_DAZZI_IMAGE_MODEL_ID when signed in", () => {
		const backend = resolveImageGenerationBackend({
			env: { AUTORAG_BASE_URL: "https://api.example.test" },
			readDazziToken: () => "dz_token_123",
			readProviderToken: () => undefined,
		});
		expect(backend).toEqual({
			provider: "dazzi",
			protocol: "openai-images",
			model: "google/gemini-nano-banana-3",
			baseUrl: "https://api.example.test/v1",
			apiKey: "dz_token_123",
		});
	});

	it("falls back to OpenRouter and OpenAI env keys with provider-appropriate defaults when Dazzi is signed out", () => {
		const orBackend = resolveImageGenerationBackend({
			env: { OPENROUTER_API_KEY: "sk-or-test" },
			readDazziToken: () => undefined,
			readProviderToken: () => undefined,
		});
		expect(orBackend).toEqual({
			provider: "openrouter",
			protocol: "openrouter-images",
			model: "google/gemini-nano-banana-3",
			baseUrl: "https://openrouter.ai/api/v1",
			apiKey: "sk-or-test",
		});

		const oaBackend = resolveImageGenerationBackend({
			env: { OPENAI_API_KEY: "sk-test-openai" },
			readDazziToken: () => undefined,
			readProviderToken: () => undefined,
		});
		expect(oaBackend).toEqual({
			provider: "openai",
			protocol: "openai-images",
			model: DEFAULT_OPENAI_IMAGE_MODEL_ID,
			baseUrl: "https://api.openai.com/v1",
			apiKey: "sk-test-openai",
		});

		const explicitOpenAi = resolveImageGenerationBackend({
			config: { provider: "openai" },
			env: { OPENAI_API_KEY: "sk-test-openai" },
			readDazziToken: () => "dz_token_123",
			readProviderToken: () => undefined,
		});
		expect(explicitOpenAi).toEqual({
			provider: "openai",
			protocol: "openai-images",
			model: "gpt-image-2.6-flare",
			baseUrl: "https://api.openai.com/v1",
			apiKey: "sk-test-openai",
		});
	});

	it("resolves openai-codex subscription and google gemini backends", () => {
		const fakeJwt = `eyJhbGciOiJub25lIn0.${Buffer.from(
			JSON.stringify({ "https://api.openai.com/auth": { chatgpt_account_id: "acct_test_1" } }),
		).toString("base64url")}.sig`;
		const codex = resolveImageGenerationBackend({
			config: { provider: "openai-codex", model: "gpt-image-codex" },
			env: {},
			readDazziToken: () => undefined,
			readProviderToken: (p) => (p === "openai-codex" ? fakeJwt : undefined),
		});
		expect(codex).toEqual({
			provider: "openai-codex",
			protocol: "openai-codex-responses",
			model: "gpt-image-codex",
			baseUrl: "https://chatgpt.com/backend-api",
			apiKey: fakeJwt,
			accountId: "acct_test_1",
		});

		const google = resolveImageGenerationBackend({
			config: { provider: "google", model: "gemini-2.5-flash-image" },
			env: { GEMINI_API_KEY: "AIza-test" },
			readDazziToken: () => undefined,
			readProviderToken: () => undefined,
		});
		expect(google).toEqual({
			provider: "google",
			protocol: "google-gemini-image",
			model: "gemini-2.5-flash-image",
			baseUrl: "https://generativelanguage.googleapis.com/v1beta",
			apiKey: "AIza-test",
		});
	});

	it("respects explicit provider and model config", () => {
		const backend = resolveImageGenerationBackend({
			config: { provider: "dazzi", model: "gpt-image-2.6-flare" },
			env: {},
			readDazziToken: () => "dz_token_456",
		});
		expect(backend.provider).toBe("dazzi");
		expect(backend.model).toBe("gpt-image-2.6-flare");
		expect(backend.apiKey).toBe("dz_token_456");
	});
});

describe("generateImage & createGenerateImageTool", () => {
	it("streams partial_images from /v1/images/generations and writes final PNG to disk", async () => {
		const dir = makeTempDir();
		const outPath = join(dir, "out.png");
		const events: ImageGenerationProgressEvent[] = [];

		const fetchMock = vi.fn(async (url: string | URL, init?: RequestInit) => {
			expect(String(url)).toBe("https://api.example.test/v1/images/generations");
			const parsedBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
			expect(parsedBody.model).toBe("gpt-image-2.6-sunburst");
			expect(parsedBody.stream).toBe(true);
			expect(parsedBody.partial_images).toBe(3);
			return makeSseResponse([
				`event: image_generation.partial_image\ndata: ${JSON.stringify({ type: "image_generation.partial_image", b64_json: ONE_PIXEL_PNG_B64, partial_image_index: 0 })}\n\n`,
				`event: image_generation.partial_image\ndata: ${JSON.stringify({ type: "image_generation.partial_image", b64_json: ONE_PIXEL_PNG_B64, partial_image_index: 1 })}\n\n`,
				`event: image_generation.completed\ndata: ${JSON.stringify({ type: "image_generation.completed", b64_json: ONE_PIXEL_PNG_B64 })}\n\n`,
			]);
		});

		const result = await generateImage({
			prompt: "A golden retriever on a beach",
			outputPath: outPath,
			backend: {
				provider: "dazzi",
				model: "gpt-image-2.6-sunburst",
				baseUrl: "https://api.example.test/v1",
				apiKey: "dz_test",
			},
			fetchImpl: fetchMock as unknown as typeof fetch,
			onProgress: (ev) => events.push(ev),
		});

		expect(result.outputPath).toBe(outPath);
		expect(result.model).toBe("gpt-image-2.6-sunburst");
		expect(readFileSync(outPath).equals(Buffer.from(ONE_PIXEL_PNG_B64, "base64"))).toBe(true);
		expect(events.map((e) => e.stage)).toEqual(["starting", "partial", "partial", "completed"]);
		expect(events[1]?.partialIndex).toBe(0);
		expect(events[2]?.partialIndex).toBe(1);
		expect(events[1]?.previewDataUrl).toMatch(/^data:image\/png;base64,/);
		expect(events[3]?.outputPath).toBe(outPath);
	});

	it("sends reference_images as data URLs to /v1/images/edits and streams image_edit events", async () => {
		const dir = makeTempDir();
		const refPath = join(dir, "ref.png");
		writeFileSync(refPath, Buffer.from(ONE_PIXEL_PNG_B64, "base64"));
		const outPath = join(dir, "edited.png");
		const events: ImageGenerationProgressEvent[] = [];

		const fetchMock = vi.fn(async (url: string | URL, init?: RequestInit) => {
			expect(String(url)).toBe("https://api.example.test/v1/images/edits");
			const parsedBody = JSON.parse(String(init?.body)) as {
				images: Array<{ image_url: string }>;
				model: string;
				stream: boolean;
			};
			expect(parsedBody.model).toBe("gpt-image-2.6-sunburst");
			expect(parsedBody.stream).toBe(true);
			expect(parsedBody.images).toHaveLength(1);
			expect(parsedBody.images[0]?.image_url).toBe(`data:image/png;base64,${ONE_PIXEL_PNG_B64}`);
			return makeSseResponse([
				`event: image_edit.partial_image\ndata: ${JSON.stringify({ type: "image_edit.partial_image", b64_json: ONE_PIXEL_PNG_B64, partial_image_index: 0 })}\n\n`,
				`event: image_edit.completed\ndata: ${JSON.stringify({ type: "image_edit.completed", b64_json: ONE_PIXEL_PNG_B64 })}\n\n`,
			]);
		});

		const tool = createGenerateImageTool({
			outputDir: dir,
			resolveBackend: () => ({
				provider: "dazzi",
				model: "gpt-image-2.6-sunburst",
				baseUrl: "https://api.example.test/v1",
				apiKey: "dz_test",
			}),
			fetchImpl: fetchMock as unknown as typeof fetch,
			onProgress: (ev) => events.push(ev),
		});

		expect(tool.name).toBe(GENERATE_IMAGE_TOOL_NAME);
		const res = await tool.execute("tc-1", {
			prompt: "Change background to starry night",
			reference_images: [refPath],
			output_path: outPath,
		});

		expect(res.details.outputPath).toBe(outPath);
		expect(res.details.referenceCount).toBe(1);
		expect(res.details.model).toBe("gpt-image-2.6-sunburst");
		expect(events.map((e) => e.stage)).toEqual(["starting", "partial", "completed"]);
		expect(readFileSync(outPath).equals(Buffer.from(ONE_PIXEL_PNG_B64, "base64"))).toBe(true);
	});

	it("supports OpenRouter /api/v1/images with input_references and SSE streaming", async () => {
		const dir = makeTempDir();
		const refPath = join(dir, "ref.png");
		writeFileSync(refPath, Buffer.from(ONE_PIXEL_PNG_B64, "base64"));
		const outPath = join(dir, "or-out.png");
		const events: ImageGenerationProgressEvent[] = [];

		const fetchMock = vi.fn(async (url: string | URL, init?: RequestInit) => {
			expect(String(url)).toBe("https://openrouter.ai/api/v1/images");
			const body = JSON.parse(String(init?.body)) as {
				model: string;
				stream: boolean;
				input_references: Array<{ type: string; image_url: { url: string } }>;
			};
			expect(body.model).toBe("openai/gpt-image-2.6-flare");
			expect(body.stream).toBe(true);
			expect(body.input_references).toEqual([
				{ type: "image_url", image_url: { url: `data:image/png;base64,${ONE_PIXEL_PNG_B64}` } },
			]);
			return makeSseResponse([
				`data: ${JSON.stringify({ type: "image_generation.partial_image", partial_image_index: 0, b64_json: ONE_PIXEL_PNG_B64 })}\n\n`,
				`data: ${JSON.stringify({ type: "image_generation.completed", b64_json: ONE_PIXEL_PNG_B64, media_type: "image/png" })}\n\n`,
				"data: [DONE]\n\n",
			]);
		});

		const result = await generateImage({
			prompt: "Turn into watercolor",
			referenceImages: [refPath],
			outputPath: outPath,
			backend: {
				provider: "openrouter",
				protocol: "openrouter-images",
				model: "openai/gpt-image-2.6-flare",
				baseUrl: "https://openrouter.ai/api/v1",
				apiKey: "sk-or-test",
			},
			fetchImpl: fetchMock as unknown as typeof fetch,
			onProgress: (ev) => events.push(ev),
		});

		expect(result.outputPath).toBe(outPath);
		expect(events.map((e) => e.stage)).toEqual(["starting", "partial", "completed"]);
		expect(readFileSync(outPath).equals(Buffer.from(ONE_PIXEL_PNG_B64, "base64"))).toBe(true);
	});

	it("supports OpenRouter /api/v1/images JSON response for google/gemini-nano-banana-3", async () => {
		const dir = makeTempDir();
		const outPath = join(dir, "or-nano-banana-3.png");
		const events: ImageGenerationProgressEvent[] = [];

		const fetchMock = vi.fn(async (url: string | URL, init?: RequestInit) => {
			expect(String(url)).toBe("https://openrouter.ai/api/v1/images");
			const body = JSON.parse(String(init?.body)) as {
				model: string;
				prompt: string;
				output_format: string;
				stream: boolean;
			};
			expect(body.model).toBe("google/gemini-nano-banana-3");
			expect(body.prompt).toBe("A futuristic botanical greenhouse");
			expect(body.output_format).toBe("png");
			expect(body.stream).toBe(true);
			return new Response(
				JSON.stringify({
					data: [{ b64_json: ONE_PIXEL_PNG_B64 }],
				}),
				{ status: 200, headers: { "content-type": "application/json" } },
			);
		});

		const result = await generateImage({
			prompt: "A futuristic botanical greenhouse",
			outputPath: outPath,
			backend: {
				provider: "openrouter",
				protocol: "openrouter-images",
				model: DEFAULT_OPENROUTER_IMAGE_MODEL_ID,
				baseUrl: "https://openrouter.ai/api/v1",
				apiKey: "sk-or-test",
			},
			fetchImpl: fetchMock as unknown as typeof fetch,
			onProgress: (ev) => events.push(ev),
		});

		expect(result.outputPath).toBe(outPath);
		expect(result.model).toBe("google/gemini-nano-banana-3");
		expect(events.map((e) => e.stage)).toEqual(["starting", "completed"]);
		expect(readFileSync(outPath).equals(Buffer.from(ONE_PIXEL_PNG_B64, "base64"))).toBe(true);
	});

	it("supports OpenAI Codex subscription via /codex/responses image_generation SSE streaming", async () => {
		const dir = makeTempDir();
		const refPath = join(dir, "ref.png");
		writeFileSync(refPath, Buffer.from(ONE_PIXEL_PNG_B64, "base64"));
		const outPath = join(dir, "codex-out.png");
		const events: ImageGenerationProgressEvent[] = [];

		const fetchMock = vi.fn(async (url: string | URL, init?: RequestInit) => {
			expect(String(url)).toBe("https://chatgpt.com/backend-api/codex/responses");
			const headers = init?.headers as Record<string, string>;
			expect(headers["chatgpt-account-id"]).toBe("acct_test_1");
			const body = JSON.parse(String(init?.body)) as {
				tools: Array<{ type: string; partial_images?: number }>;
				input: Array<{ content: Array<{ type: string }> }>;
				stream: boolean;
			};
			expect(body.stream).toBe(true);
			expect(body.tools[0]?.type).toBe("image_generation");
			expect(body.input[0]?.content.some((c) => c.type === "input_image")).toBe(true);
			return makeSseResponse([
				`data: ${JSON.stringify({ type: "response.image_generation_call.partial_image", partial_image_index: 0, partial_image_b64: ONE_PIXEL_PNG_B64 })}\n\n`,
				`data: ${JSON.stringify({ type: "response.completed", response: { output: [{ type: "image_generation_call", result: ONE_PIXEL_PNG_B64 }] } })}\n\n`,
			]);
		});

		const result = await generateImage({
			prompt: "Make it golden hour",
			referenceImages: [refPath],
			outputPath: outPath,
			backend: {
				provider: "openai-codex",
				protocol: "openai-codex-responses",
				model: "gpt-image-codex",
				baseUrl: "https://chatgpt.com/backend-api",
				apiKey: "codex_jwt",
				accountId: "acct_test_1",
			},
			fetchImpl: fetchMock as unknown as typeof fetch,
			onProgress: (ev) => events.push(ev),
		});

		expect(result.outputPath).toBe(outPath);
		expect(events.map((e) => e.stage)).toEqual(["starting", "partial", "completed"]);
		expect(readFileSync(outPath).equals(Buffer.from(ONE_PIXEL_PNG_B64, "base64"))).toBe(true);
	});

	it("supports Google Gemini generateContent with responseModalities IMAGE", async () => {
		const dir = makeTempDir();
		const outPath = join(dir, "gemini-out.png");
		const fetchMock = vi.fn(async (url: string | URL) => {
			expect(String(url)).toContain("/models/gemini-2.5-flash-image:generateContent");
			return new Response(
				JSON.stringify({
					candidates: [
						{
							content: {
								parts: [{ inlineData: { mimeType: "image/png", data: ONE_PIXEL_PNG_B64 } }],
							},
						},
					],
				}),
				{ status: 200, headers: { "content-type": "application/json" } },
			);
		});

		const result = await generateImage({
			prompt: "A minimal logo",
			outputPath: outPath,
			backend: {
				provider: "google",
				protocol: "google-gemini-image",
				model: "gemini-2.5-flash-image",
				baseUrl: "https://generativelanguage.googleapis.com/v1beta",
				apiKey: "AIza-test",
			},
			fetchImpl: fetchMock as unknown as typeof fetch,
		});
		expect(result.outputPath).toBe(outPath);
		expect(readFileSync(outPath).equals(Buffer.from(ONE_PIXEL_PNG_B64, "base64"))).toBe(true);
	});
});

describe("ImageModelCatalog discovery", () => {
	it("fetches OpenRouter /api/v1/images/models and aggregates connected providers", async () => {
		const fetchMock = vi.fn(async (url: string | URL) => {
			if (String(url).endsWith("/images/models")) {
				return new Response(
					JSON.stringify({
						data: [
							{
								id: "openai/gpt-image-2.6-sunburst",
								name: "OpenAI: GPT Image 2.6 Sunburst",
								supports_streaming: true,
								supported_parameters: { input_references: { type: "range", min: 0, max: 16 } },
							},
							{
								id: "google/gemini-nano-banana-2.1",
								name: "Google: Nano Banana 2.1",
								supports_streaming: false,
								supported_parameters: { input_references: { type: "range", min: 0, max: 14 } },
							},
						],
					}),
					{ status: 200, headers: { "content-type": "application/json" } },
				);
			}
			return new Response("not found", { status: 404 });
		});

		const orModels = await fetchOpenRouterImageModels({ fetchImpl: fetchMock as unknown as typeof fetch });
		expect(orModels).toHaveLength(2);
		expect(orModels[0]).toMatchObject({
			provider: "openrouter",
			id: "openai/gpt-image-2.6-sunburst",
			protocol: "openrouter-images",
			supportsStreaming: true,
			supportsReferences: true,
			maxReferences: 16,
		});

		const discovered = await discoverImageModels({
			providers: ["openrouter", "openai-codex", "google"],
			fetchImpl: fetchMock as unknown as typeof fetch,
		});
		expect(discovered.some((m) => m.provider === "openrouter" && m.id === "google/gemini-nano-banana-2.1")).toBe(
			true,
		);
		expect(discovered.some((m) => m.provider === "openai-codex" && m.protocol === "openai-codex-responses")).toBe(
			true,
		);
		expect(discovered.some((m) => m.provider === "google" && m.protocol === "google-gemini-image")).toBe(true);
		expect(staticImageModelsForProvider("openai-codex")[0]?.protocol).toBe("openai-codex-responses");
	});

	it("registers the full ordered Dazzi image model lineup in static catalog and fallback", async () => {
		const staticDazzi = staticImageModelsForProvider("dazzi");
		expect(staticDazzi.map((m) => m.id)).toEqual([...DAZZI_IMAGE_MODEL_IDS]);
		expect(staticDazzi[0]).toMatchObject({
			provider: "dazzi",
			id: "google/gemini-nano-banana-3",
			protocol: "openai-images",
			supportsReferences: true,
			supportsStreaming: false,
		});

		const fallbackDazzi = await fetchDazziImageModels();
		expect(fallbackDazzi.map((m) => m.id)).toEqual([...DAZZI_IMAGE_MODEL_IDS]);

		const staticOpenRouter = staticImageModelsForProvider("openrouter");
		expect(staticOpenRouter[0]?.id).toBe("google/gemini-nano-banana-3");

		const staticOpenAi = staticImageModelsForProvider("openai");
		expect(staticOpenAi.map((m) => m.id)).toEqual([
			"gpt-image-2.6-flare",
			"gpt-image-2.6-sunburst",
			"gpt-image-2.5-flare",
			"gpt-image-2.5-sunburst",
		]);
	});
});
