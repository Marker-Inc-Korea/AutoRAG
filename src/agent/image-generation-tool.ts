import { randomUUID } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, extname, join, resolve } from "node:path";
import type { AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import { getAgentDir, readStoredCredential } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { API_PATH, DEFAULT_DAZZI_IMAGE_MODEL_ID, PROVIDER_ID, resolveBaseUrl } from "../cloud/config.ts";
import { readDazziLoginToken } from "../cloud/credential.ts";
import { resolveCredentialKey } from "../cloud/models.ts";
import { type ImageGenerationProtocol, protocolForImageProvider } from "../providers/image-catalog.ts";
import { OPENROUTER_DEFAULT_BASE_URL, OPENROUTER_PROVIDER_ID } from "../providers/openrouter-catalog.ts";

export const GENERATE_IMAGE_TOOL_NAME = "generate_image";

export const IMAGE_GENERATION_QUALITIES = ["auto", "low", "medium", "high", "xhigh", "max"] as const;
export type ImageGenerationQuality = (typeof IMAGE_GENERATION_QUALITIES)[number];

export const IMAGE_GENERATION_FORMATS = ["png", "jpeg", "webp"] as const;
export type ImageGenerationFormat = (typeof IMAGE_GENERATION_FORMATS)[number];

export const IMAGE_GENERATION_BACKGROUNDS = ["auto", "transparent", "opaque"] as const;
export type ImageGenerationBackground = (typeof IMAGE_GENERATION_BACKGROUNDS)[number];

export const DEFAULT_OPENROUTER_IMAGE_MODEL_ID = "google/gemini-nano-banana-3";
export const DEFAULT_OPENAI_IMAGE_MODEL_ID = "gpt-image-2.6-flare";
export const DEFAULT_CODEX_IMAGE_MODEL_ID = "gpt-image-codex";
export const DEFAULT_GOOGLE_IMAGE_MODEL_ID = "gemini-2.5-flash-image";
const CODEX_RESPONSES_MODEL = "gpt-5.4";
const CODEX_DEFAULT_BASE_URL = "https://chatgpt.com/backend-api";
const GOOGLE_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta";

export interface ImageGenerationConfig {
	readonly provider?: string;
	readonly model?: string;
	readonly quality?: ImageGenerationQuality;
	readonly size?: string;
	readonly baseUrl?: string;
}

export interface ImageGenerationBackend {
	readonly provider: string;
	readonly protocol?: ImageGenerationProtocol;
	readonly model: string;
	readonly baseUrl: string;
	readonly apiKey: string;
	readonly accountId?: string;
}

export interface ImageGenerationProgressEvent {
	readonly generationId: string;
	readonly stage: "starting" | "partial" | "completed" | "error";
	readonly prompt: string;
	readonly model: string;
	readonly provider: string;
	readonly partialIndex?: number;
	readonly totalPartials: number;
	readonly previewDataUrl?: string;
	readonly outputPath?: string;
	readonly error?: string;
}

export interface GenerateImageOptions {
	readonly prompt: string;
	readonly referenceImages?: readonly string[];
	readonly referenceDataUrls?: readonly string[];
	readonly outputPath?: string;
	readonly outputDir?: string;
	readonly size?: string;
	readonly quality?: ImageGenerationQuality;
	readonly background?: ImageGenerationBackground;
	readonly outputFormat?: ImageGenerationFormat;
	readonly partialImages?: number;
	readonly backend: ImageGenerationBackend;
	readonly signal?: AbortSignal;
	readonly fetchImpl?: typeof fetch;
	readonly onProgress?: (event: ImageGenerationProgressEvent) => void;
	readonly generationId?: string;
}

export interface ImageGenerationResult {
	readonly generationId: string;
	readonly outputPath: string;
	readonly b64Json: string;
	readonly mimeType: string;
	readonly outputFormat: ImageGenerationFormat;
	readonly model: string;
	readonly provider: string;
	readonly referenceCount: number;
	readonly bytes: number;
}

export interface GenerateImageDetails {
	readonly method: typeof GENERATE_IMAGE_TOOL_NAME;
	readonly generationId: string;
	readonly outputPath: string;
	readonly model: string;
	readonly provider: string;
	readonly outputFormat: ImageGenerationFormat;
	readonly referenceCount: number;
	readonly bytes: number;
}

export interface ResolveImageBackendInput {
	readonly config?: ImageGenerationConfig;
	readonly env?: Record<string, string | undefined>;
	readonly agentDir?: string;
	readonly readDazziToken?: () => string | undefined;
	readonly readProviderToken?: (providerId: string) => string | undefined;
}

export interface GenerateImageToolOptions {
	readonly config?: ImageGenerationConfig;
	readonly outputDir: string;
	readonly agentDir?: string;
	readonly env?: Record<string, string | undefined>;
	readonly resolveBackend?: () => ImageGenerationBackend;
	readonly fetchImpl?: typeof fetch;
	readonly onProgress?: (event: ImageGenerationProgressEvent) => void;
}

const MIME_BY_EXT: Readonly<Record<string, string>> = {
	".png": "image/png",
	".jpg": "image/jpeg",
	".jpeg": "image/jpeg",
	".webp": "image/webp",
	".gif": "image/gif",
};

function mimeForFormat(format: ImageGenerationFormat): string {
	if (format === "jpeg") return "image/jpeg";
	if (format === "webp") return "image/webp";
	return "image/png";
}

function extractChatGptAccountId(jwt: string): string | undefined {
	const parts = jwt.split(".");
	if (parts.length < 2 || !parts[1]) return undefined;
	try {
		const decoded = JSON.parse(Buffer.from(parts[1], "base64url").toString("utf8")) as Record<string, unknown>;
		const authClaim = decoded["https://api.openai.com/auth"] as { chatgpt_account_id?: string } | undefined;
		return typeof authClaim?.chatgpt_account_id === "string" && authClaim.chatgpt_account_id.trim() !== ""
			? authClaim.chatgpt_account_id.trim()
			: undefined;
	} catch {
		return undefined;
	}
}

function readCodexCliAuth(env: Record<string, string | undefined>): { token: string; accountId?: string } | undefined {
	if (env.AUTORAG_AUTH_MODE === "environment") return undefined;
	const codexHome = env.CODEX_HOME?.trim() || join(homedir(), ".codex");
	const authFile = join(codexHome, "auth.json");
	if (!existsSync(authFile)) return undefined;
	try {
		const parsed = JSON.parse(readFileSync(authFile, "utf8")) as {
			tokens?: { access_token?: string; account_id?: string };
		};
		const token = parsed.tokens?.access_token?.trim();
		if (!token) return undefined;
		const accountId = parsed.tokens?.account_id?.trim() || extractChatGptAccountId(token);
		return accountId ? { token, accountId } : { token };
	} catch {
		return undefined;
	}
}

function defaultReadProviderToken(providerId: string, agentDir: string): string | undefined {
	if (process.env.AUTORAG_AUTH_MODE === "environment") return undefined;
	return resolveCredentialKey(readStoredCredential(providerId, join(agentDir, "auth.json")));
}

export function resolveImageGenerationBackend(input: ResolveImageBackendInput = {}): ImageGenerationBackend {
	const env = input.env ?? process.env;
	const agentDir = input.agentDir ?? getAgentDir();
	const readDazzi = input.readDazziToken ?? (() => readDazziLoginToken(agentDir));
	const readProvider = input.readProviderToken ?? ((id: string) => defaultReadProviderToken(id, agentDir));
	const configuredProvider = input.config?.provider?.trim();
	const configuredModel = input.config?.model?.trim();

	const dazziToken = readDazzi();
	const openRouterKey = env.OPENROUTER_API_KEY?.trim() || readProvider(OPENROUTER_PROVIDER_ID);
	const openAiKey = env.OPENAI_API_KEY?.trim() || readProvider("openai");
	const codexStoredToken = readProvider("openai-codex");
	const codexCli = codexStoredToken ? undefined : input.readProviderToken ? undefined : readCodexCliAuth(env);
	const codexToken = codexStoredToken || codexCli?.token;
	const codexAccountId = codexCli?.accountId || (codexToken ? extractChatGptAccountId(codexToken) : undefined);
	const googleKey = env.GEMINI_API_KEY?.trim() || env.GOOGLE_API_KEY?.trim() || readProvider("google");

	if (configuredProvider === PROVIDER_ID) {
		if (!dazziToken) {
			throw new Error(
				"Dazzi Models sign-in is required for image generation. Sign in to Dazzi Models or choose another provider in Settings.",
			);
		}
		return {
			provider: PROVIDER_ID,
			protocol: "openai-images",
			model: configuredModel || DEFAULT_DAZZI_IMAGE_MODEL_ID,
			baseUrl: `${resolveBaseUrl(env)}${API_PATH}`,
			apiKey: dazziToken,
		};
	}

	if (configuredProvider === OPENROUTER_PROVIDER_ID) {
		if (!openRouterKey) {
			throw new Error(
				"OpenRouter API key is required for image generation. Set OPENROUTER_API_KEY or connect OpenRouter in Settings.",
			);
		}
		const baseUrl = (
			input.config?.baseUrl?.trim() ||
			env.OPENROUTER_BASE_URL?.trim() ||
			OPENROUTER_DEFAULT_BASE_URL
		).replace(/\/+$/u, "");
		return {
			provider: OPENROUTER_PROVIDER_ID,
			protocol: "openrouter-images",
			model: configuredModel || DEFAULT_OPENROUTER_IMAGE_MODEL_ID,
			baseUrl,
			apiKey: openRouterKey,
		};
	}

	if (configuredProvider === "openai-codex") {
		if (!codexToken) {
			throw new Error(
				"OpenAI Codex subscription login is required for image generation. Connect OpenAI Codex in Settings or run `codex login`.",
			);
		}
		const baseUrl = (input.config?.baseUrl?.trim() || CODEX_DEFAULT_BASE_URL).replace(/\/+$/u, "");
		return {
			provider: "openai-codex",
			protocol: "openai-codex-responses",
			model: configuredModel || DEFAULT_CODEX_IMAGE_MODEL_ID,
			baseUrl,
			apiKey: codexToken,
			...(codexAccountId ? { accountId: codexAccountId } : {}),
		};
	}

	if (configuredProvider === "openai") {
		if (!openAiKey) {
			throw new Error(
				"OpenAI API key is required for image generation. Set OPENAI_API_KEY or connect OpenAI in Settings.",
			);
		}
		const baseUrl = (
			input.config?.baseUrl?.trim() ||
			env.OPENAI_BASE_URL?.trim() ||
			"https://api.openai.com/v1"
		).replace(/\/+$/u, "");
		return {
			provider: "openai",
			protocol: "openai-images",
			model: configuredModel || DEFAULT_OPENAI_IMAGE_MODEL_ID,
			baseUrl,
			apiKey: openAiKey,
		};
	}

	if (configuredProvider === "google") {
		if (!googleKey) {
			throw new Error(
				"Google Gemini API key is required for image generation. Set GEMINI_API_KEY or connect Google in Settings.",
			);
		}
		const baseUrl = (input.config?.baseUrl?.trim() || GOOGLE_DEFAULT_BASE_URL).replace(/\/+$/u, "");
		return {
			provider: "google",
			protocol: "google-gemini-image",
			model: configuredModel || DEFAULT_GOOGLE_IMAGE_MODEL_ID,
			baseUrl,
			apiKey: googleKey,
		};
	}

	if (configuredProvider) {
		const customKey =
			readProvider(configuredProvider) ??
			env[`${configuredProvider.toUpperCase().replace(/[^A-Z0-9]/g, "_")}_API_KEY`]?.trim();
		const baseUrl = input.config?.baseUrl?.trim();
		if (!customKey || !baseUrl) {
			throw new Error(`Image generation provider '${configuredProvider}' requires both a baseUrl and an API key.`);
		}
		return {
			provider: configuredProvider,
			protocol: protocolForImageProvider(configuredProvider),
			model: configuredModel || DEFAULT_OPENAI_IMAGE_MODEL_ID,
			baseUrl: baseUrl.replace(/\/+$/u, ""),
			apiKey: customKey,
		};
	}

	if (dazziToken) {
		return {
			provider: PROVIDER_ID,
			protocol: "openai-images",
			model: configuredModel || DEFAULT_DAZZI_IMAGE_MODEL_ID,
			baseUrl: `${resolveBaseUrl(env)}${API_PATH}`,
			apiKey: dazziToken,
		};
	}

	if (openRouterKey) {
		const baseUrl = (
			input.config?.baseUrl?.trim() ||
			env.OPENROUTER_BASE_URL?.trim() ||
			OPENROUTER_DEFAULT_BASE_URL
		).replace(/\/+$/u, "");
		return {
			provider: OPENROUTER_PROVIDER_ID,
			protocol: "openrouter-images",
			model: configuredModel || DEFAULT_OPENROUTER_IMAGE_MODEL_ID,
			baseUrl,
			apiKey: openRouterKey,
		};
	}

	if (codexToken) {
		return {
			provider: "openai-codex",
			protocol: "openai-codex-responses",
			model: configuredModel || DEFAULT_CODEX_IMAGE_MODEL_ID,
			baseUrl: CODEX_DEFAULT_BASE_URL,
			apiKey: codexToken,
			...(codexAccountId ? { accountId: codexAccountId } : {}),
		};
	}

	if (openAiKey) {
		const baseUrl = (
			input.config?.baseUrl?.trim() ||
			env.OPENAI_BASE_URL?.trim() ||
			"https://api.openai.com/v1"
		).replace(/\/+$/u, "");
		return {
			provider: "openai",
			protocol: "openai-images",
			model: configuredModel || DEFAULT_OPENAI_IMAGE_MODEL_ID,
			baseUrl,
			apiKey: openAiKey,
		};
	}

	if (googleKey) {
		return {
			provider: "google",
			protocol: "google-gemini-image",
			model: configuredModel || DEFAULT_GOOGLE_IMAGE_MODEL_ID,
			baseUrl: GOOGLE_DEFAULT_BASE_URL,
			apiKey: googleKey,
		};
	}

	throw new Error(
		"No image generation backend is configured. Sign in to Dazzi Models, connect OpenRouter or OpenAI Codex, or set OPENAI_API_KEY / GEMINI_API_KEY in Settings.",
	);
}

function encodeReferenceFile(filePath: string): string {
	const resolvedPath = resolve(filePath);
	const ext = extname(resolvedPath).toLowerCase();
	const mime = MIME_BY_EXT[ext];
	if (!mime) {
		throw new Error(
			`Unsupported reference image format '${ext || "(none)"}' for ${filePath}. Supported: png, jpg, jpeg, webp.`,
		);
	}
	const bytes = readFileSync(resolvedPath);
	return `data:${mime};base64,${bytes.toString("base64")}`;
}

function parseDataUrl(dataUrl: string): { mimeType: string; data: string } | null {
	const match = /^data:([^;]+);base64,(.+)$/u.exec(dataUrl);
	if (!match?.[1] || !match[2]) return null;
	return { mimeType: match[1], data: match[2] };
}

async function consumeSseStream(body: ReadableStream<Uint8Array>, onData: (data: string) => void): Promise<void> {
	const reader = body.getReader();
	const decoder = new TextDecoder();
	let buffer = "";
	try {
		while (true) {
			const { done, value } = await reader.read();
			if (done) break;
			buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
			let boundary = buffer.indexOf("\n\n");
			while (boundary !== -1) {
				const rawEvent = buffer.slice(0, boundary);
				buffer = buffer.slice(boundary + 2);
				const dataLines: string[] = [];
				for (const line of rawEvent.split("\n")) {
					if (line.startsWith("data:")) {
						dataLines.push(line.slice(5).trimStart());
					}
				}
				if (dataLines.length > 0) {
					onData(dataLines.join("\n"));
				}
				boundary = buffer.indexOf("\n\n");
			}
		}
		if (buffer.trim().length > 0) {
			const dataLines: string[] = [];
			for (const line of buffer.split("\n")) {
				if (line.startsWith("data:")) {
					dataLines.push(line.slice(5).trimStart());
				}
			}
			if (dataLines.length > 0) {
				onData(dataLines.join("\n"));
			}
		}
	} finally {
		reader.releaseLock();
	}
}

async function parseErrorResponse(response: Response): Promise<string> {
	const text = await response.text().catch(() => "");
	const trimmed = text.trim();
	const contentType = response.headers.get("content-type") ?? "";
	if (contentType.includes("text/html") || /^<!doctype\s+html|^<html\b/iu.test(trimmed)) {
		let host = "";
		try {
			host = response.url ? ` on ${new URL(response.url).host}` : "";
		} catch {
			host = "";
		}
		if (response.status === 404) {
			return `Image generation endpoint is not available yet${host} (HTTP 404). Select another connected provider (e.g. OpenRouter, OpenAI, Codex, or Google) in Settings → AI Models → Image generation model.`;
		}
		return `Image generation endpoint returned an HTML error page${host} (HTTP ${response.status}).`;
	}
	let message = `Image generation failed (${response.status})`;
	try {
		const parsed = JSON.parse(trimmed) as { error?: { message?: string }; detail?: { message?: string } | string };
		if (parsed.error?.message) message = parsed.error.message;
		else if (typeof parsed.detail === "string") message = parsed.detail;
		else if (parsed.detail?.message) message = parsed.detail.message;
	} catch {
		if (trimmed) message = trimmed.slice(0, 400);
	}
	return message;
}

async function downloadUrlToBase64(url: string, fetchImpl: typeof fetch, signal?: AbortSignal): Promise<string> {
	const parsed = parseDataUrl(url);
	if (parsed) return parsed.data;
	const res = await fetchImpl(url, { ...(signal ? { signal } : {}) });
	if (!res.ok) throw new Error(`Failed to download generated image (${res.status})`);
	return Buffer.from(await res.arrayBuffer()).toString("base64");
}

async function runOpenAiOrOpenRouter(
	protocol: "openai-images" | "openrouter-images",
	options: GenerateImageOptions,
	generationId: string,
	prompt: string,
	referenceUrls: readonly string[],
	outputFormat: ImageGenerationFormat,
	mimeType: string,
	totalPartials: number,
	fetchImpl: typeof fetch,
): Promise<string> {
	const baseUrl = options.backend.baseUrl.replace(/\/+$/u, "");
	const isEdit = referenceUrls.length > 0;
	const endpoint =
		protocol === "openrouter-images"
			? `${baseUrl}/images`
			: `${baseUrl}${isEdit ? "/images/edits" : "/images/generations"}`;

	const requestBody: Record<string, unknown> =
		protocol === "openrouter-images"
			? {
					model: options.backend.model,
					prompt,
					stream: true,
					output_format: outputFormat,
					...(options.size ? { size: options.size } : {}),
					...(options.quality ? { quality: options.quality } : {}),
					...(options.background ? { background: options.background } : {}),
					...(isEdit
						? {
								input_references: referenceUrls.map((url) => ({
									type: "image_url",
									image_url: { url },
								})),
							}
						: {}),
				}
			: {
					model: options.backend.model,
					prompt,
					stream: true,
					partial_images: totalPartials,
					output_format: outputFormat,
					...(options.size ? { size: options.size } : {}),
					...(options.quality ? { quality: options.quality } : {}),
					...(options.background ? { background: options.background } : {}),
					...(isEdit ? { images: referenceUrls.map((image_url) => ({ image_url })) } : {}),
				};

	const response = await fetchImpl(endpoint, {
		method: "POST",
		headers: {
			Authorization: `Bearer ${options.backend.apiKey}`,
			"Content-Type": "application/json",
		},
		body: JSON.stringify(requestBody),
		...(options.signal ? { signal: options.signal } : {}),
	});

	if (!response.ok) {
		throw new Error(await parseErrorResponse(response));
	}

	let finalB64 = "";
	const contentType = response.headers.get("content-type") ?? "";
	if (contentType.includes("text/event-stream") && response.body) {
		let streamError: string | undefined;
		await consumeSseStream(response.body, (data) => {
			if (data === "[DONE]") return;
			let parsed: Record<string, unknown>;
			try {
				parsed = JSON.parse(data) as Record<string, unknown>;
			} catch {
				return;
			}
			const type = typeof parsed.type === "string" ? parsed.type : "";
			if (type === "image_generation.partial_image" || type === "image_edit.partial_image") {
				const b64 = typeof parsed.b64_json === "string" ? parsed.b64_json : "";
				const partialIndex = typeof parsed.partial_image_index === "number" ? parsed.partial_image_index : 0;
				if (b64) {
					options.onProgress?.({
						generationId,
						stage: "partial",
						prompt,
						model: options.backend.model,
						provider: options.backend.provider,
						partialIndex,
						totalPartials,
						previewDataUrl: `data:${mimeType};base64,${b64}`,
					});
				}
			} else if (type === "image_generation.completed" || type === "image_edit.completed") {
				const b64 = typeof parsed.b64_json === "string" ? parsed.b64_json : "";
				if (b64) finalB64 = b64;
			} else if (type === "error") {
				const errObj = parsed.error as { message?: string } | undefined;
				streamError =
					errObj?.message ?? (typeof parsed.message === "string" ? parsed.message : "Image stream error");
			}
		});
		if (streamError && !finalB64) {
			throw new Error(streamError);
		}
	} else {
		const json = (await response.json()) as { data?: Array<{ b64_json?: string; url?: string }> };
		const first = json.data?.[0];
		if (first?.b64_json) {
			finalB64 = first.b64_json;
		} else if (first?.url) {
			finalB64 = await downloadUrlToBase64(first.url, fetchImpl, options.signal);
		}
	}
	return finalB64;
}

async function runCodexResponses(
	options: GenerateImageOptions,
	generationId: string,
	prompt: string,
	referenceUrls: readonly string[],
	outputFormat: ImageGenerationFormat,
	mimeType: string,
	totalPartials: number,
	fetchImpl: typeof fetch,
): Promise<string> {
	const baseUrl = options.backend.baseUrl.replace(/\/+$/u, "");
	const endpoint = `${baseUrl}/codex/responses`;
	const accountId = options.backend.accountId || extractChatGptAccountId(options.backend.apiKey);

	const contentParts: Array<Record<string, unknown>> = [{ type: "input_text", text: prompt }];
	for (const url of referenceUrls.slice(0, 5)) {
		contentParts.push({ type: "input_image", image_url: url });
	}

	const toolDef: Record<string, unknown> = {
		type: "image_generation",
		output_format: outputFormat === "jpeg" ? "jpeg" : outputFormat === "webp" ? "webp" : "png",
		partial_images: totalPartials,
		...(options.size ? { size: options.size } : {}),
		...(options.quality ? { quality: options.quality } : {}),
		...(options.background && options.background !== "transparent" ? { background: options.background } : {}),
	};

	const headers: Record<string, string> = {
		Authorization: `Bearer ${options.backend.apiKey}`,
		"OpenAI-Beta": "responses=experimental",
		originator: "codex_cli_rs",
		"Content-Type": "application/json",
		Accept: "text/event-stream",
		...(accountId ? { "chatgpt-account-id": accountId } : {}),
	};

	const response = await fetchImpl(endpoint, {
		method: "POST",
		headers,
		body: JSON.stringify({
			model: CODEX_RESPONSES_MODEL,
			instructions: "Generate or edit the requested image using the image_generation tool.",
			input: [{ type: "message", role: "user", content: contentParts }],
			tools: [toolDef],
			tool_choice: { type: "image_generation" },
			store: false,
			stream: true,
		}),
		...(options.signal ? { signal: options.signal } : {}),
	});

	if (!response.ok) {
		throw new Error(await parseErrorResponse(response));
	}

	let finalB64 = "";
	if (response.body) {
		let streamError: string | undefined;
		await consumeSseStream(response.body, (data) => {
			if (data === "[DONE]") return;
			let parsed: Record<string, unknown>;
			try {
				parsed = JSON.parse(data) as Record<string, unknown>;
			} catch {
				return;
			}
			const type = typeof parsed.type === "string" ? parsed.type : "";
			if (type === "response.image_generation_call.partial_image") {
				const b64 = typeof parsed.partial_image_b64 === "string" ? parsed.partial_image_b64 : "";
				const partialIndex = typeof parsed.partial_image_index === "number" ? parsed.partial_image_index : 0;
				if (b64) {
					options.onProgress?.({
						generationId,
						stage: "partial",
						prompt,
						model: options.backend.model,
						provider: options.backend.provider,
						partialIndex,
						totalPartials,
						previewDataUrl: `data:${mimeType};base64,${b64}`,
					});
				}
			} else if (type === "response.completed") {
				const resp = parsed.response as { output?: Array<{ type?: string; result?: string }> } | undefined;
				const call = resp?.output?.find(
					(item) => item.type === "image_generation_call" && typeof item.result === "string",
				);
				if (call?.result) finalB64 = call.result;
			} else if (type === "response.output_item.done") {
				const item = parsed.item as { type?: string; result?: string } | undefined;
				if (item?.type === "image_generation_call" && typeof item.result === "string" && item.result) {
					finalB64 = item.result;
				}
			} else if (type === "error" || type === "response.failed") {
				const errObj = (parsed.error ?? (parsed.response as { error?: { message?: string } } | undefined)?.error) as
					| { message?: string }
					| undefined;
				streamError = errObj?.message ?? "Codex image generation failed";
			}
		});
		if (streamError && !finalB64) {
			throw new Error(streamError);
		}
	}
	return finalB64;
}

async function runGoogleGeminiImage(
	options: GenerateImageOptions,
	prompt: string,
	referenceUrls: readonly string[],
	fetchImpl: typeof fetch,
): Promise<string> {
	const baseUrl = options.backend.baseUrl.replace(/\/+$/u, "");
	const endpoint = `${baseUrl}/models/${encodeURIComponent(options.backend.model)}:generateContent?key=${encodeURIComponent(options.backend.apiKey)}`;
	const parts: Array<Record<string, unknown>> = [{ text: prompt }];
	for (const url of referenceUrls) {
		const parsed = parseDataUrl(url);
		if (parsed) {
			parts.push({ inlineData: { mimeType: parsed.mimeType, data: parsed.data } });
		}
	}
	const response = await fetchImpl(endpoint, {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify({
			contents: [{ role: "user", parts }],
			generationConfig: { responseModalities: ["IMAGE", "TEXT"] },
		}),
		...(options.signal ? { signal: options.signal } : {}),
	});
	if (!response.ok) {
		throw new Error(await parseErrorResponse(response));
	}
	const json = (await response.json()) as {
		candidates?: Array<{
			content?: {
				parts?: Array<{ inlineData?: { data?: string; mimeType?: string } }>;
			};
		}>;
	};
	for (const part of json.candidates?.[0]?.content?.parts ?? []) {
		if (typeof part.inlineData?.data === "string" && part.inlineData.data.length > 0) {
			return part.inlineData.data;
		}
	}
	return "";
}

export async function generateImage(options: GenerateImageOptions): Promise<ImageGenerationResult> {
	const prompt = options.prompt.trim();
	if (prompt.length === 0) {
		throw new Error("Image generation prompt cannot be empty.");
	}
	const generationId = options.generationId ?? `imggen_${randomUUID().slice(0, 12)}`;
	const outputFormat: ImageGenerationFormat = options.outputFormat ?? "png";
	const mimeType = mimeForFormat(outputFormat);
	const totalPartials = Math.max(0, Math.min(3, options.partialImages ?? 3));
	const fetchImpl = options.fetchImpl ?? fetch;
	const protocol = options.backend.protocol ?? protocolForImageProvider(options.backend.provider);

	const referenceUrls: string[] = [];
	for (const refPath of options.referenceImages ?? []) {
		referenceUrls.push(encodeReferenceFile(refPath));
	}
	for (const dataUrl of options.referenceDataUrls ?? []) {
		if (dataUrl.trim().length > 0) referenceUrls.push(dataUrl.trim());
	}

	options.onProgress?.({
		generationId,
		stage: "starting",
		prompt,
		model: options.backend.model,
		provider: options.backend.provider,
		totalPartials,
	});

	try {
		let finalB64 = "";
		if (protocol === "openai-codex-responses") {
			finalB64 = await runCodexResponses(
				options,
				generationId,
				prompt,
				referenceUrls,
				outputFormat,
				mimeType,
				totalPartials,
				fetchImpl,
			);
		} else if (protocol === "google-gemini-image") {
			finalB64 = await runGoogleGeminiImage(options, prompt, referenceUrls, fetchImpl);
		} else {
			finalB64 = await runOpenAiOrOpenRouter(
				protocol,
				options,
				generationId,
				prompt,
				referenceUrls,
				outputFormat,
				mimeType,
				totalPartials,
				fetchImpl,
			);
		}

		if (!finalB64) {
			throw new Error("Image generation completed without returning image data.");
		}

		const bytes = Buffer.from(finalB64, "base64");
		const outputPath =
			options.outputPath !== undefined
				? resolve(options.outputPath)
				: join(
						options.outputDir ?? process.cwd(),
						`generated-${Date.now()}-${generationId.slice(-6)}.${outputFormat}`,
					);

		mkdirSync(dirname(outputPath), { recursive: true });
		writeFileSync(outputPath, bytes);

		options.onProgress?.({
			generationId,
			stage: "completed",
			prompt,
			model: options.backend.model,
			provider: options.backend.provider,
			totalPartials,
			previewDataUrl: `data:${mimeType};base64,${finalB64}`,
			outputPath,
		});

		return {
			generationId,
			outputPath,
			b64Json: finalB64,
			mimeType,
			outputFormat,
			model: options.backend.model,
			provider: options.backend.provider,
			referenceCount: referenceUrls.length,
			bytes: bytes.byteLength,
		};
	} catch (error) {
		const message = error instanceof Error ? error.message : String(error);
		options.onProgress?.({
			generationId,
			stage: "error",
			prompt,
			model: options.backend.model,
			provider: options.backend.provider,
			totalPartials,
			error: message,
		});
		throw error;
	}
}

const generateImageSchema = Type.Object({
	prompt: Type.String({
		description:
			"Detailed visual description of the image to generate, or edit instructions when reference_images are provided.",
	}),
	reference_images: Type.Optional(
		Type.Array(
			Type.String({
				description: "Absolute or workspace-relative path to a local PNG, JPEG, or WebP reference image.",
			}),
			{
				description:
					"Optional local image files to use as visual references or source images for editing (up to 16).",
			},
		),
	),
	output_path: Type.Optional(
		Type.String({
			description: "Optional destination file path for the generated image. Defaults to an auto-named file.",
		}),
	),
	size: Type.Optional(
		Type.String({
			description: "Image dimensions such as 'auto', '1024x1024', '1536x1024', or '1024x1536'.",
		}),
	),
	quality: Type.Optional(
		Type.Union(
			IMAGE_GENERATION_QUALITIES.map((q) => Type.Literal(q)),
			{ description: "Rendering quality: auto, low, medium, high, xhigh, or max." },
		),
	),
	background: Type.Optional(
		Type.Union(
			IMAGE_GENERATION_BACKGROUNDS.map((b) => Type.Literal(b)),
			{ description: "Background style: auto, transparent, or opaque." },
		),
	),
	output_format: Type.Optional(
		Type.Union(
			IMAGE_GENERATION_FORMATS.map((f) => Type.Literal(f)),
			{ description: "Output format: png, jpeg, or webp." },
		),
	),
});

export function createGenerateImageTool(
	options: GenerateImageToolOptions,
): AgentTool<typeof generateImageSchema, GenerateImageDetails> {
	return {
		name: GENERATE_IMAGE_TOOL_NAME,
		label: "Generate Image",
		description:
			"Generates a new image from a text prompt or edits/combines existing local reference images (PNG, JPEG, WebP). Supports Dazzi Models, OpenRouter, OpenAI, OpenAI Codex subscription, and Google Gemini. Streams progressive partial previews while rendering and saves the final image to disk. Include the returned outputPath in your answer so the user can view the image.",
		parameters: generateImageSchema,
		async execute(_toolCallId, params, signal): Promise<AgentToolResult<GenerateImageDetails>> {
			const backend =
				options.resolveBackend !== undefined
					? options.resolveBackend()
					: resolveImageGenerationBackend({
							config: options.config,
							env: options.env,
							agentDir: options.agentDir,
						});
			const result = await generateImage({
				prompt: params.prompt,
				referenceImages: params.reference_images,
				outputPath: params.output_path,
				outputDir: options.outputDir,
				size: params.size ?? options.config?.size,
				quality: params.quality ?? options.config?.quality,
				background: params.background,
				outputFormat: params.output_format,
				backend,
				signal,
				fetchImpl: options.fetchImpl,
				onProgress: options.onProgress,
			});

			return {
				content: [
					{
						type: "text",
						text: JSON.stringify(
							{
								ok: true,
								outputPath: result.outputPath,
								model: result.model,
								provider: result.provider,
								outputFormat: result.outputFormat,
								referenceCount: result.referenceCount,
								bytes: result.bytes,
							},
							null,
							2,
						),
					},
				],
				details: {
					method: GENERATE_IMAGE_TOOL_NAME,
					generationId: result.generationId,
					outputPath: result.outputPath,
					model: result.model,
					provider: result.provider,
					outputFormat: result.outputFormat,
					referenceCount: result.referenceCount,
					bytes: result.bytes,
				},
			};
		},
	};
}
