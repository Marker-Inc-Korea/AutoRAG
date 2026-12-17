import { API_PATH, DAZZI_IMAGE_MODEL_IDS, PROVIDER_ID as DAZZI_PROVIDER_ID, resolveBaseUrl } from "../cloud/config.ts";
import { OPENROUTER_DEFAULT_BASE_URL, OPENROUTER_PROVIDER_ID } from "./openrouter-catalog.ts";

export type ImageGenerationProtocol =
	| "openai-images"
	| "openrouter-images"
	| "openai-codex-responses"
	| "google-gemini-image";

export interface ImageModelEntry {
	readonly provider: string;
	readonly id: string;
	readonly name: string;
	readonly protocol: ImageGenerationProtocol;
	readonly supportsReferences: boolean;
	readonly maxReferences: number;
	readonly supportsStreaming: boolean;
}

const GPT_IMAGE_MODELS = [
	{ id: "gpt-image-2.6-flare", name: "GPT-Image-2.6 Flare" },
	{ id: "gpt-image-2.6-sunburst", name: "GPT-Image-2.6 Sunburst" },
	{ id: "gpt-image-2.5-flare", name: "GPT-Image-2.5 Flare" },
	{ id: "gpt-image-2.5-sunburst", name: "GPT-Image-2.5 Sunburst" },
] as const;

const DAZZI_IMAGE_MODEL_METADATA: Readonly<
	Record<
		(typeof DAZZI_IMAGE_MODEL_IDS)[number],
		{
			readonly name: string;
			readonly supportsReferences: boolean;
			readonly maxReferences: number;
			readonly supportsStreaming: boolean;
		}
	>
> = {
	"google/gemini-nano-banana-3": {
		name: "Google: Nano Banana 3",
		supportsReferences: true,
		maxReferences: 14,
		supportsStreaming: false,
	},
	"google/gemini-3.1-flash-lite-image": {
		name: "Google: Gemini 3.1 Flash Lite Image",
		supportsReferences: true,
		maxReferences: 14,
		supportsStreaming: false,
	},
	"black-forest-labs/flux-3-image-klein": {
		name: "Black Forest Labs: FLUX 3 Image Klein",
		supportsReferences: true,
		maxReferences: 10,
		supportsStreaming: false,
	},
	"black-forest-labs/flux-3-1-image": {
		name: "Black Forest Labs: FLUX 3.1 Image",
		supportsReferences: true,
		maxReferences: 10,
		supportsStreaming: false,
	},
	"bytedance-seed/seedream-5-0-flash": {
		name: "ByteDance Seed: Seedream 5.0 Flash",
		supportsReferences: true,
		maxReferences: 10,
		supportsStreaming: false,
	},
	"bytedance-seed/seedream-5-5": {
		name: "ByteDance Seed: Seedream 5.5",
		supportsReferences: true,
		maxReferences: 10,
		supportsStreaming: false,
	},
	"qwen/qwen-image-2.1-turbo": {
		name: "Qwen: Qwen Image 2.1 Turbo",
		supportsReferences: true,
		maxReferences: 10,
		supportsStreaming: false,
	},
	"gpt-image-2.6-flare": {
		name: "GPT-Image-2.6 Flare",
		supportsReferences: true,
		maxReferences: 16,
		supportsStreaming: true,
	},
	"gpt-image-2.6-sunburst": {
		name: "GPT-Image-2.6 Sunburst",
		supportsReferences: true,
		maxReferences: 16,
		supportsStreaming: true,
	},
	"gpt-image-2.5-flare": {
		name: "GPT-Image-2.5 Flare",
		supportsReferences: true,
		maxReferences: 16,
		supportsStreaming: true,
	},
	"gpt-image-2.5-sunburst": {
		name: "GPT-Image-2.5 Sunburst",
		supportsReferences: true,
		maxReferences: 16,
		supportsStreaming: true,
	},
};

const STATIC_IMAGE_MODELS: Readonly<Record<string, readonly ImageModelEntry[]>> = {
	[DAZZI_PROVIDER_ID]: DAZZI_IMAGE_MODEL_IDS.map((id) => ({
		provider: DAZZI_PROVIDER_ID,
		id,
		protocol: "openai-images" as const,
		...DAZZI_IMAGE_MODEL_METADATA[id],
	})),
	openai: GPT_IMAGE_MODELS.map((m) => ({
		provider: "openai",
		id: m.id,
		name: m.name,
		protocol: "openai-images",
		supportsReferences: true,
		maxReferences: 16,
		supportsStreaming: true,
	})),
	"openai-codex": [
		{
			provider: "openai-codex",
			id: "gpt-image-codex",
			name: "ChatGPT / Codex Image Generation",
			protocol: "openai-codex-responses",
			supportsReferences: true,
			maxReferences: 5,
			supportsStreaming: true,
		},
	],
	[OPENROUTER_PROVIDER_ID]: [
		{
			provider: OPENROUTER_PROVIDER_ID,
			id: "google/gemini-nano-banana-3",
			name: "Google: Nano Banana 3",
			protocol: "openrouter-images",
			supportsReferences: true,
			maxReferences: 14,
			supportsStreaming: false,
		},
		{
			provider: OPENROUTER_PROVIDER_ID,
			id: "google/gemini-3.1-flash-lite-image",
			name: "Google: Gemini 3.1 Flash Lite Image",
			protocol: "openrouter-images",
			supportsReferences: true,
			maxReferences: 14,
			supportsStreaming: false,
		},
		{
			provider: OPENROUTER_PROVIDER_ID,
			id: "black-forest-labs/flux-3-image-klein",
			name: "Black Forest Labs: FLUX 3 Image Klein",
			protocol: "openrouter-images",
			supportsReferences: true,
			maxReferences: 10,
			supportsStreaming: false,
		},
		{
			provider: OPENROUTER_PROVIDER_ID,
			id: "black-forest-labs/flux-3-1-image",
			name: "Black Forest Labs: FLUX 3.1 Image",
			protocol: "openrouter-images",
			supportsReferences: true,
			maxReferences: 10,
			supportsStreaming: false,
		},
		{
			provider: OPENROUTER_PROVIDER_ID,
			id: "bytedance-seed/seedream-5-0-flash",
			name: "ByteDance Seed: Seedream 5.0 Flash",
			protocol: "openrouter-images",
			supportsReferences: true,
			maxReferences: 10,
			supportsStreaming: false,
		},
		{
			provider: OPENROUTER_PROVIDER_ID,
			id: "bytedance-seed/seedream-5-5",
			name: "ByteDance Seed: Seedream 5.5",
			protocol: "openrouter-images",
			supportsReferences: true,
			maxReferences: 10,
			supportsStreaming: false,
		},
		{
			provider: OPENROUTER_PROVIDER_ID,
			id: "qwen/qwen-image-2.1-turbo",
			name: "Qwen: Qwen Image 2.1 Turbo",
			protocol: "openrouter-images",
			supportsReferences: true,
			maxReferences: 10,
			supportsStreaming: false,
		},
		{
			provider: OPENROUTER_PROVIDER_ID,
			id: "openai/gpt-image-2.6-flare",
			name: "OpenAI: GPT Image 2.6 Flare",
			protocol: "openrouter-images",
			supportsReferences: true,
			maxReferences: 16,
			supportsStreaming: true,
		},
		{
			provider: OPENROUTER_PROVIDER_ID,
			id: "openai/gpt-image-2.6-sunburst",
			name: "OpenAI: GPT Image 2.6 Sunburst",
			protocol: "openrouter-images",
			supportsReferences: true,
			maxReferences: 16,
			supportsStreaming: true,
		},
	],
	google: [
		{
			provider: "google",
			id: "gemini-2.5-flash-image",
			name: "Gemini 2.5 Flash Image",
			protocol: "google-gemini-image",
			supportsReferences: true,
			maxReferences: 14,
			supportsStreaming: false,
		},
		{
			provider: "google",
			id: "gemini-3-pro-image-preview",
			name: "Gemini 3 Pro Image",
			protocol: "google-gemini-image",
			supportsReferences: true,
			maxReferences: 14,
			supportsStreaming: false,
		},
	],
};

export function staticImageModelsForProvider(providerId: string): readonly ImageModelEntry[] {
	return STATIC_IMAGE_MODELS[providerId] ?? [];
}

export function protocolForImageProvider(providerId: string): ImageGenerationProtocol {
	if (providerId === OPENROUTER_PROVIDER_ID) return "openrouter-images";
	if (providerId === "openai-codex") return "openai-codex-responses";
	if (providerId === "google") return "google-gemini-image";
	return "openai-images";
}

export interface FetchImageModelsOptions {
	readonly baseUrl?: string;
	readonly apiKey?: string;
	readonly signal?: AbortSignal;
	readonly fetchImpl?: typeof fetch;
}

export async function fetchOpenRouterImageModels(
	options: FetchImageModelsOptions = {},
): Promise<readonly ImageModelEntry[]> {
	const baseUrl = (options.baseUrl ?? OPENROUTER_DEFAULT_BASE_URL).replace(/\/+$/u, "");
	const fetchImpl = options.fetchImpl ?? fetch;
	const headers: Record<string, string> = {};
	if (options.apiKey) headers.Authorization = `Bearer ${options.apiKey}`;
	const response = await fetchImpl(`${baseUrl}/images/models`, {
		headers,
		...(options.signal ? { signal: options.signal } : {}),
	});
	if (!response.ok) {
		throw new Error(`OpenRouter image models fetch failed (${response.status})`);
	}
	const payload = (await response.json()) as {
		data?: Array<{
			id?: string;
			name?: string;
			supports_streaming?: boolean;
			supported_parameters?: {
				input_references?: { max?: number } | null;
			};
		}>;
	};
	const models: ImageModelEntry[] = [];
	const seen = new Set<string>();
	for (const item of payload.data ?? []) {
		const id = typeof item.id === "string" ? item.id.trim() : "";
		if (!id || seen.has(id)) continue;
		seen.add(id);
		const refSpec = item.supported_parameters?.input_references;
		const maxReferences =
			refSpec && typeof refSpec.max === "number" && Number.isFinite(refSpec.max) && refSpec.max > 0
				? refSpec.max
				: 0;
		models.push({
			provider: OPENROUTER_PROVIDER_ID,
			id,
			name: typeof item.name === "string" && item.name.trim() !== "" ? item.name.trim() : id,
			protocol: "openrouter-images",
			supportsReferences: maxReferences > 0,
			maxReferences,
			supportsStreaming: item.supports_streaming === true,
		});
	}
	return models;
}

export async function fetchDazziImageModels(
	options: FetchImageModelsOptions = {},
): Promise<readonly ImageModelEntry[]> {
	const baseUrl = (options.baseUrl ?? `${resolveBaseUrl(process.env)}${API_PATH}`).replace(/\/+$/u, "");
	if (!options.apiKey) return staticImageModelsForProvider(DAZZI_PROVIDER_ID);
	const fetchImpl = options.fetchImpl ?? fetch;
	const response = await fetchImpl(`${baseUrl}/models?operation=image`, {
		headers: { Authorization: `Bearer ${options.apiKey}` },
		...(options.signal ? { signal: options.signal } : {}),
	});
	if (!response.ok) {
		throw new Error(`Dazzi image models fetch failed (${response.status})`);
	}
	const payload = (await response.json()) as {
		data?: Array<{ id?: string; name?: string; supports_streaming?: boolean }>;
	};
	const models: ImageModelEntry[] = [];
	for (const item of payload.data ?? []) {
		const id = typeof item.id === "string" ? item.id.trim() : "";
		if (!id) continue;
		const metadata = Object.hasOwn(DAZZI_IMAGE_MODEL_METADATA, id)
			? DAZZI_IMAGE_MODEL_METADATA[id as (typeof DAZZI_IMAGE_MODEL_IDS)[number]]
			: undefined;
		models.push({
			provider: DAZZI_PROVIDER_ID,
			id,
			name: typeof item.name === "string" && item.name.trim() !== "" ? item.name.trim() : (metadata?.name ?? id),
			protocol: "openai-images",
			supportsReferences: metadata?.supportsReferences ?? true,
			maxReferences: metadata?.maxReferences ?? 16,
			supportsStreaming:
				typeof item.supports_streaming === "boolean"
					? item.supports_streaming
					: (metadata?.supportsStreaming ?? true),
		});
	}
	return models.length > 0 ? models : staticImageModelsForProvider(DAZZI_PROVIDER_ID);
}

export interface DiscoverImageModelsOptions {
	readonly providers: readonly string[];
	readonly dazziApiKey?: string;
	readonly dazziBaseUrl?: string;
	readonly openRouterApiKey?: string;
	readonly openRouterBaseUrl?: string;
	readonly fetchImpl?: typeof fetch;
	readonly signal?: AbortSignal;
}

export async function discoverImageModels(options: DiscoverImageModelsOptions): Promise<readonly ImageModelEntry[]> {
	const uniqueProviders = [...new Set(options.providers)];
	const perProvider = await Promise.all(
		uniqueProviders.map(async (providerId): Promise<readonly ImageModelEntry[]> => {
			if (providerId === OPENROUTER_PROVIDER_ID) {
				try {
					const live = await fetchOpenRouterImageModels({
						...(options.openRouterBaseUrl ? { baseUrl: options.openRouterBaseUrl } : {}),
						...(options.openRouterApiKey ? { apiKey: options.openRouterApiKey } : {}),
						...(options.fetchImpl ? { fetchImpl: options.fetchImpl } : {}),
						...(options.signal ? { signal: options.signal } : {}),
					});
					return live.length > 0 ? live : staticImageModelsForProvider(OPENROUTER_PROVIDER_ID);
				} catch {
					return staticImageModelsForProvider(OPENROUTER_PROVIDER_ID);
				}
			}
			if (providerId === DAZZI_PROVIDER_ID) {
				try {
					return await fetchDazziImageModels({
						...(options.dazziBaseUrl ? { baseUrl: options.dazziBaseUrl } : {}),
						...(options.dazziApiKey ? { apiKey: options.dazziApiKey } : {}),
						...(options.fetchImpl ? { fetchImpl: options.fetchImpl } : {}),
						...(options.signal ? { signal: options.signal } : {}),
					});
				} catch {
					return staticImageModelsForProvider(DAZZI_PROVIDER_ID);
				}
			}
			return staticImageModelsForProvider(providerId);
		}),
	);
	return perProvider.flat();
}
