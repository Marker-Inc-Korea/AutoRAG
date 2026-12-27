import type { Api, AssistantMessage, Model } from "@earendil-works/pi-ai";
import { describe, expect, it, vi } from "vitest";
import { createOcrVisualPageExtractor, createVlmVisualPageExtractor } from "../../src/parser/visual-extractor.ts";
import { useSecretRedaction } from "../helpers/secret-redaction.ts";

function fakeVisionChatModel(): Model<Api> {
	return {
		id: "google/gemini-3.5-flash-lite",
		name: "Gemini 3.5 Flash Lite",
		api: "openai-completions",
		provider: "openrouter",
		baseUrl: "https://openrouter.ai/api/v1",
		reasoning: false,
		input: ["text", "image"],
		cost: { input: 0.3, output: 1.2, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 128000,
		maxTokens: 8192,
	};
}

useSecretRedaction();

describe("visual page extractors (VLM & OCR)", () => {
	const samplePng = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

	it("VLM extractor sends the page image and extracted-text context and returns markdown", async () => {
		const complete = vi.fn(
			async (
				model: Model<Api>,
				context: { systemPrompt?: string; messages: Array<{ role: string; content: unknown }> },
			): Promise<AssistantMessage> => {
				expect(model.id).toBe("google/gemini-3.5-flash-lite");
				const userMessage = context.messages[0];
				expect(Array.isArray(userMessage?.content)).toBe(true);
				const blocks = userMessage?.content as Array<{
					type: string;
					mimeType?: string;
					data?: string;
					text?: string;
				}>;
				expect(blocks.some((b) => b.type === "image" && b.mimeType === "image/png")).toBe(true);
				expect(blocks.some((b) => b.type === "text" && b.text?.includes("Figure 2"))).toBe(true);
				return {
					role: "assistant",
					content: [{ type: "text", text: "| Quarter | Revenue |\n| --- | --- |\n| Q1 | 12M |\n| Q4 | 31M |" }],
					api: model.api,
					provider: model.provider,
					model: model.id,
					usage: {
						input: 500,
						output: 40,
						cacheRead: 0,
						cacheWrite: 0,
						totalTokens: 540,
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
					},
					stopReason: "stop",
					timestamp: Date.now(),
				};
			},
		);

		const extractor = createVlmVisualPageExtractor({
			model: fakeVisionChatModel(),
			apiKey: "test-key",
			complete,
		});
		const result = await extractor.extract({
			virtualPath: "/docs/report.pdf",
			page: 4,
			image: { data: samplePng, mimeType: "image/png" },
			extractedText: "Figure 2: Annual Revenue",
		});

		expect(result.extractorKind).toBe("vlm");
		expect(result.extractorModel).toBe("openrouter/google/gemini-3.5-flash-lite");
		expect(result.markdown).toContain("| Q4 | 31M |");
		expect(extractor.fingerprint).toContain("vlm");
		expect(extractor.fingerprint).toContain("google/gemini-3.5-flash-lite");
	});

	it("redacts secrets in the base-parser text before it reaches the VLM", async () => {
		const token = `ghp_${"a1B2c3D4e5F6g7H8i9J0kLmNoPqRsTuVwXyZ"}`;
		const sent: string[] = [];
		const complete = vi.fn(
			async (model: Model<Api>, context: { messages: Array<{ content: unknown }> }): Promise<AssistantMessage> => {
				for (const block of (context.messages[0]?.content ?? []) as Array<{ type: string; text?: string }>) {
					if (block.type === "text" && block.text !== undefined) sent.push(block.text);
				}
				return {
					role: "assistant",
					content: [{ type: "text", text: "ok" }],
					api: model.api,
					provider: model.provider,
					model: model.id,
					usage: {
						input: 1,
						output: 1,
						cacheRead: 0,
						cacheWrite: 0,
						totalTokens: 2,
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
					},
					stopReason: "stop",
					timestamp: Date.now(),
				};
			},
		);
		const extractor = createVlmVisualPageExtractor({ model: fakeVisionChatModel(), apiKey: "k", complete });
		await extractor.extract({
			virtualPath: "/docs/ops.pdf",
			page: 1,
			image: { data: samplePng, mimeType: "image/png" },
			extractedText: `GITHUB_TOKEN=${token}\nYour verification code is 482916\nFigure 2: Revenue, tokenizer: cl100k_base`,
		});
		const wire = sent.join("\n");
		expect(wire).not.toContain(token);
		expect(wire).not.toContain("482916");
		expect(wire).toContain("[REDACTED:");
		expect(wire).toContain("Figure 2: Revenue");
		expect(wire).toContain("tokenizer: cl100k_base");
	});

	it("sends one stable sessionId on every page call, as OpenCode-routed models require", async () => {
		const sessionIds: Array<string | undefined> = [];
		const complete = vi.fn(
			async (model: Model<Api>, _context: unknown, options?: { sessionId?: string }): Promise<AssistantMessage> => {
				sessionIds.push(options?.sessionId);
				return {
					role: "assistant",
					content: [{ type: "text", text: "ok" }],
					api: model.api,
					provider: model.provider,
					model: model.id,
					usage: {
						input: 1,
						output: 1,
						cacheRead: 0,
						cacheWrite: 0,
						totalTokens: 2,
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
					},
					stopReason: "stop",
					timestamp: Date.now(),
				};
			},
		);
		const extractor = createVlmVisualPageExtractor({ model: fakeVisionChatModel(), apiKey: "k", complete });
		const image = { data: samplePng, mimeType: "image/png" as const };
		await extractor.extract({ virtualPath: "/docs/a.pdf", page: 1, image });
		await extractor.extract({ virtualPath: "/docs/a.pdf", page: 2, image });
		expect(sessionIds[0]).toMatch(/^autorag-visual-/u);
		expect(sessionIds[1]).toBe(sessionIds[0]);
	});

	it("asks reasoning models for minimal reasoning and leaves other models' options alone", async () => {
		const seen: Array<{ model: string; reasoning?: string }> = [];
		const complete = vi.fn(
			async (
				model: Model<Api>,
				_context: unknown,
				options?: { reasoning?: "minimal" },
			): Promise<AssistantMessage> => {
				seen.push({
					model: model.id,
					...(options?.reasoning !== undefined ? { reasoning: options.reasoning } : {}),
				});
				return {
					role: "assistant",
					content: [{ type: "text", text: "ok" }],
					api: model.api,
					provider: model.provider,
					model: model.id,
					usage: {
						input: 1,
						output: 1,
						cacheRead: 0,
						cacheWrite: 0,
						totalTokens: 2,
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
					},
					stopReason: "stop",
					timestamp: Date.now(),
				};
			},
		);
		const image = { data: samplePng, mimeType: "image/png" as const };
		const reasoner = { ...fakeVisionChatModel(), id: "reasoner", reasoning: true };
		const plain = { ...fakeVisionChatModel(), id: "plain", reasoning: false };
		await createVlmVisualPageExtractor({ model: reasoner, apiKey: "k", complete }).extract({
			virtualPath: "/docs/a.pdf",
			page: 1,
			image,
		});
		await createVlmVisualPageExtractor({ model: plain, apiKey: "k", complete }).extract({
			virtualPath: "/docs/a.pdf",
			page: 1,
			image,
		});
		expect(seen).toEqual([{ model: "reasoner", reasoning: "minimal" }, { model: "plain" }]);
	});

	it("fails aborted and empty length-capped replies, and keeps partial or plainly empty ones", async () => {
		const reply = (
			stopReason: AssistantMessage["stopReason"],
			content: AssistantMessage["content"],
			errorMessage?: string,
		) =>
			vi.fn(
				async (model: Model<Api>): Promise<AssistantMessage> => ({
					role: "assistant",
					content,
					api: model.api,
					provider: model.provider,
					model: model.id,
					usage: {
						input: 1,
						output: 1,
						cacheRead: 0,
						cacheWrite: 0,
						totalTokens: 2,
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
					},
					stopReason,
					...(errorMessage === undefined ? {} : { errorMessage }),
					timestamp: Date.now(),
				}),
			);
		const extract = (complete: ReturnType<typeof reply>) =>
			createVlmVisualPageExtractor({ model: fakeVisionChatModel(), apiKey: "k", maxRetries: 2, complete }).extract({
				virtualPath: "/docs/a.pptx",
				page: 2,
				image: { data: samplePng, mimeType: "image/png" },
			});
		const thinkingOnly = [{ type: "thinking" as const, thinking: "planning the transcription" }];

		const timedOut = reply("aborted", thinkingOnly, "VLM visual extraction timed out after 60000ms");
		await expect(extract(timedOut)).rejects.toThrow("timed out after 60000ms");
		expect(timedOut).toHaveBeenCalledTimes(1);
		await expect(extract(reply("aborted", []))).rejects.toThrow(Error);
		await expect(extract(reply("length", thinkingOnly))).rejects.toThrow(Error);
		await expect(
			extract(reply("length", [...thinkingOnly, { type: "text", text: "Partial table" }])),
		).resolves.toMatchObject({ markdown: "Partial table" });
		await expect(extract(reply("stop", []))).resolves.toMatchObject({ markdown: "" });
	});

	it("rejects a non-vision chat model for VLM extraction", () => {
		const textOnlyModel: Model<Api> = { ...fakeVisionChatModel(), input: ["text"] };
		expect(() => createVlmVisualPageExtractor({ model: textOnlyModel, apiKey: "k" })).toThrow(/image|vision/i);
	});

	it("retries transient 429/5xx VLM errors with exponential backoff before succeeding", async () => {
		let calls = 0;
		const delays: number[] = [];
		const complete = vi.fn(async (model: Model<Api>): Promise<AssistantMessage> => {
			calls += 1;
			if (calls === 1) throw new Error("HTTP 429 Too Many Requests: rate limit exceeded");
			if (calls === 2) throw new Error("HTTP 503 Service Unavailable");
			return {
				role: "assistant",
				content: [{ type: "text", text: "Recovered chart data: 123" }],
				api: model.api,
				provider: model.provider,
				model: model.id,
				usage: {
					input: 200,
					output: 12,
					cacheRead: 0,
					cacheWrite: 0,
					totalTokens: 212,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
				},
				stopReason: "stop",
				timestamp: Date.now(),
			};
		});

		const extractor = createVlmVisualPageExtractor({
			model: fakeVisionChatModel(),
			apiKey: "test-key",
			maxRetries: 2,
			retryBaseMs: 100,
			sleep: async (ms) => {
				delays.push(ms);
			},
			complete,
		});
		const result = await extractor.extract({
			virtualPath: "/docs/rate-limit.pdf",
			page: 1,
			image: { data: samplePng, mimeType: "image/png" },
		});

		expect(result.markdown).toBe("Recovered chart data: 123");
		expect(complete).toHaveBeenCalledTimes(3);
		expect(delays).toEqual([100, 200]);
	});

	it("does not retry non-retryable 400/401 VLM errors", async () => {
		const complete = vi.fn(async (): Promise<AssistantMessage> => {
			throw new Error("HTTP 401 Unauthorized: invalid API key");
		});
		const sleep = vi.fn(async () => {});
		const extractor = createVlmVisualPageExtractor({
			model: fakeVisionChatModel(),
			apiKey: "bad-key",
			maxRetries: 2,
			sleep,
			complete,
		});
		await expect(
			extractor.extract({
				virtualPath: "/docs/bad-auth.pdf",
				page: 1,
				image: { data: samplePng, mimeType: "image/png" },
			}),
		).rejects.toThrow(/401/);
		expect(complete).toHaveBeenCalledTimes(1);
		expect(sleep).not.toHaveBeenCalled();
	});

	it("OCR extractor delegates to the configured OCR provider and normalizes output", async () => {
		const ocrProvider = vi.fn(async (_bytes: Uint8Array, pageNumber: number, mimeType: string) => {
			expect(pageNumber).toBe(2);
			expect(mimeType).toBe("image/png");
			return "Scanned Chart Label\r\nTotal: 420 USD  ";
		});

		const extractor = createOcrVisualPageExtractor({
			languages: ["en", "ko"],
			ocrProvider,
		});
		const result = await extractor.extract({
			virtualPath: "/docs/scan.pdf",
			page: 2,
			image: { data: samplePng, mimeType: "image/png" },
		});

		expect(result.extractorKind).toBe("ocr");
		expect(result.markdown).toBe("Scanned Chart Label\nTotal: 420 USD");
		expect(extractor.fingerprint).toContain("ocr");
		expect(ocrProvider).toHaveBeenCalledTimes(1);
	});

	it("supports remote vision-model OCR mode (`mode: 'ocr'`) and local engine selection (`kordoc` vs `tesseract` vs `auto`)", async () => {
		const complete = vi.fn(
			async (model: Model<Api>, context: { systemPrompt?: string }): Promise<AssistantMessage> => {
				expect(context.systemPrompt).toContain("document OCR engine");
				return {
					role: "assistant",
					content: [{ type: "text", text: "Handwritten memo: Call Kim at 3pm" }],
					api: model.api,
					provider: model.provider,
					model: model.id,
					usage: {
						input: 300,
						output: 15,
						cacheRead: 0,
						cacheWrite: 0,
						totalTokens: 315,
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
					},
					stopReason: "stop",
					timestamp: Date.now(),
				};
			},
		);

		const remoteOcr = createVlmVisualPageExtractor({
			model: fakeVisionChatModel(),
			mode: "ocr",
			apiKey: "test-key",
			complete,
		});
		expect(remoteOcr.kind).toBe("ocr");
		expect(remoteOcr.remote).toBe(true);
		expect(remoteOcr.fingerprint).toContain("ocr:v1-ocr:");
		const out = await remoteOcr.extract({
			virtualPath: "/docs/handwriting.pdf",
			page: 1,
			image: { data: samplePng, mimeType: "image/png" },
		});
		expect(out.extractorKind).toBe("ocr");
		expect(out.markdown).toBe("Handwritten memo: Call Kim at 3pm");

		const autoKoEn = createOcrVisualPageExtractor({ engine: "auto", languages: ["ko", "en"] });
		expect(autoKoEn.modelId).toBe("kordoc:pp-ocrv5:en+ko");
		const autoJa = createOcrVisualPageExtractor({ engine: "auto", languages: ["ja", "en"] });
		expect(autoJa.modelId).toBe("tesseract:en+ja");
		const forcedTesseract = createOcrVisualPageExtractor({ engine: "tesseract", languages: ["ko", "en"] });
		expect(forcedTesseract.modelId).toBe("tesseract:en+ko");
		const forcedKordoc = createOcrVisualPageExtractor({ engine: "kordoc", languages: ["ko", "en"] });
		expect(forcedKordoc.modelId).toBe("kordoc:pp-ocrv5:en+ko");
	});
});
