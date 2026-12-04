import { randomUUID } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, extname, join, resolve } from "node:path";
import type { AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import { getAgentDir, readStoredCredential } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { API_PATH, DEFAULT_DAZZI_IMAGE_MODEL_ID, PROVIDER_ID, resolveBaseUrl } from "../cloud/config.ts";
import { readDazziLoginToken } from "../cloud/credential.ts";
import { resolveCredentialKey } from "../cloud/models.ts";

export const GENERATE_IMAGE_TOOL_NAME = "generate_image";

export const IMAGE_GENERATION_QUALITIES = ["auto", "low", "medium", "high", "xhigh", "max"] as const;
export type ImageGenerationQuality = (typeof IMAGE_GENERATION_QUALITIES)[number];

export const IMAGE_GENERATION_FORMATS = ["png", "jpeg", "webp"] as const;
export type ImageGenerationFormat = (typeof IMAGE_GENERATION_FORMATS)[number];

export const IMAGE_GENERATION_BACKGROUNDS = ["auto", "transparent", "opaque"] as const;
export type ImageGenerationBackground = (typeof IMAGE_GENERATION_BACKGROUNDS)[number];

export interface ImageGenerationConfig {
	readonly provider?: string;
	readonly model?: string;
	readonly quality?: ImageGenerationQuality;
	readonly size?: string;
	readonly baseUrl?: string;
}

export interface ImageGenerationBackend {
	readonly provider: string;
	readonly model: string;
	readonly baseUrl: string;
	readonly apiKey: string;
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
	const model = input.config?.model?.trim() || DEFAULT_DAZZI_IMAGE_MODEL_ID;

	const dazziToken = readDazzi();
	const openAiKey = env.OPENAI_API_KEY?.trim() || readProvider("openai");

	if (configuredProvider === PROVIDER_ID) {
		if (!dazziToken) {
			throw new Error(
				"Dazzi Models sign-in is required for image generation. Sign in to Dazzi Models or choose another provider in Settings.",
			);
		}
		return {
			provider: PROVIDER_ID,
			model,
			baseUrl: `${resolveBaseUrl(env)}${API_PATH}`,
			apiKey: dazziToken,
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
		).replace(/\/+$/, "");
		return {
			provider: "openai",
			model,
			baseUrl,
			apiKey: openAiKey,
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
			model,
			baseUrl: baseUrl.replace(/\/+$/, ""),
			apiKey: customKey,
		};
	}

	if (dazziToken) {
		return {
			provider: PROVIDER_ID,
			model,
			baseUrl: `${resolveBaseUrl(env)}${API_PATH}`,
			apiKey: dazziToken,
		};
	}

	if (openAiKey) {
		const baseUrl = (
			input.config?.baseUrl?.trim() ||
			env.OPENAI_BASE_URL?.trim() ||
			"https://api.openai.com/v1"
		).replace(/\/+$/, "");
		return {
			provider: "openai",
			model,
			baseUrl,
			apiKey: openAiKey,
		};
	}

	throw new Error(
		"No image generation backend is configured. Sign in to Dazzi Models or set OPENAI_API_KEY and select an image generation model in Settings.",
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

	const referenceUrls: string[] = [];
	for (const refPath of options.referenceImages ?? []) {
		referenceUrls.push(encodeReferenceFile(refPath));
	}
	for (const dataUrl of options.referenceDataUrls ?? []) {
		if (dataUrl.trim().length > 0) referenceUrls.push(dataUrl.trim());
	}

	const isEdit = referenceUrls.length > 0;
	const endpoint = `${options.backend.baseUrl.replace(/\/+$/, "")}${isEdit ? "/images/edits" : "/images/generations"}`;

	options.onProgress?.({
		generationId,
		stage: "starting",
		prompt,
		model: options.backend.model,
		provider: options.backend.provider,
		totalPartials,
	});

	const requestBody: Record<string, unknown> = {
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

	let finalB64 = "";
	try {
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
			const text = await response.text().catch(() => "");
			let message = `Image generation failed (${response.status})`;
			try {
				const parsed = JSON.parse(text) as { error?: { message?: string } };
				if (parsed.error?.message) message = parsed.error.message;
			} catch {
				if (text.trim()) message = text.trim().slice(0, 400);
			}
			throw new Error(message);
		}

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
			const json = (await response.json()) as { data?: Array<{ b64_json?: string }> };
			finalB64 = json.data?.[0]?.b64_json ?? "";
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
			"Generates a new image from a text prompt or edits/combines existing local reference images (PNG, JPEG, WebP). Streams progressive partial previews while rendering and saves the final image to disk. Include the returned outputPath in your answer so the user can view the image.",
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
