import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
	createGenerateImageTool,
	GENERATE_IMAGE_TOOL_NAME,
	generateImage,
	type ImageGenerationProgressEvent,
	resolveImageGenerationBackend,
} from "../../src/agent/image-generation-tool.ts";
import { normalizeImageGenerationConfig } from "../../src/cli/config.ts";
import { DEFAULT_DAZZI_IMAGE_MODEL_ID } from "../../src/cloud/config.ts";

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
	it("prefers Dazzi with DEFAULT_DAZZI_IMAGE_MODEL_ID when signed in", () => {
		const backend = resolveImageGenerationBackend({
			env: { AUTORAG_BASE_URL: "https://api.example.test" },
			readDazziToken: () => "dz_token_123",
		});
		expect(backend).toEqual({
			provider: "dazzi",
			model: DEFAULT_DAZZI_IMAGE_MODEL_ID,
			baseUrl: "https://api.example.test/v1",
			apiKey: "dz_token_123",
		});
	});

	it("falls back to OpenAI env key when Dazzi is signed out", () => {
		const backend = resolveImageGenerationBackend({
			env: { OPENAI_API_KEY: "sk-test-openai" },
			readDazziToken: () => undefined,
		});
		expect(backend).toEqual({
			provider: "openai",
			model: DEFAULT_DAZZI_IMAGE_MODEL_ID,
			baseUrl: "https://api.openai.com/v1",
			apiKey: "sk-test-openai",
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
});
