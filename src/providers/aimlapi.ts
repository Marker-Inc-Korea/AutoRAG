import type { AnyModel, ModelsStoreEntry, RefreshModelsContext } from "@earendil-works/pi-ai";
import type { ModelRuntime, ProviderConfig, ProviderModelConfig } from "@earendil-works/pi-coding-agent";
import { resolveCredentialKey } from "../cloud/models.ts";
import type { ProviderChatModelConfig } from "./openrouter-catalog.ts";

export const AIMLAPI_PROVIDER_ID = "aimlapi";
export const AIMLAPI_PROVIDER_NAME = "AI/ML API";
export const AIMLAPI_DEFAULT_BASE_URL = "https://api.aimlapi.com/v1";
export const AIMLAPI_API_KEY_ENV = "AIMLAPI_API_KEY";
export const AIMLAPI_BASE_URL_ENV = "AIMLAPI_BASE_URL";

const DEFAULT_CONTEXT_WINDOW = 128_000;
const DEFAULT_MAX_TOKENS = 16_384;

const NON_CHAT_MODEL_PATTERN =
	/(?:^|[-_/])(embed|embedding|whisper|tts|audio|speech|transcribe|image|video|ocr|rerank|moderation|realtime)(?:$|[-_/])/iu;

export type AimlapiEnv = Record<string, string | undefined>;

export const AIMLAPI_BUILTIN_MODELS: readonly ProviderChatModelConfig[] = [
	{
		type: "chat",
		id: "openai/gpt-4o-mini",
		name: "GPT-4o Mini",
		api: "openai-completions",
		input: ["text"],
		reasoning: false,
		contextWindow: 128_000,
		maxTokens: 16_384,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	},
	{
		type: "chat",
		id: "openai/gpt-4.1-mini",
		name: "GPT-4.1 Mini",
		api: "openai-completions",
		input: ["text"],
		reasoning: false,
		contextWindow: 1_000_000,
		maxTokens: 32_768,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	},
	{
		type: "chat",
		id: "anthropic/claude-sonnet-4-6",
		name: "Claude 4.6 Sonnet",
		api: "openai-completions",
		input: ["text"],
		reasoning: false,
		contextWindow: 200_000,
		maxTokens: 64_000,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	},
	{
		type: "chat",
		id: "google/gemini-2.5-flash",
		name: "Gemini 2.5 Flash",
		api: "openai-completions",
		input: ["text"],
		reasoning: false,
		contextWindow: 1_000_000,
		maxTokens: 65_536,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	},
	{
		type: "chat",
		id: "deepseek/deepseek-chat",
		name: "DeepSeek Chat (V4.1 Flash)",
		api: "openai-completions",
		input: ["text"],
		reasoning: false,
		contextWindow: 1_048_576,
		maxTokens: 384_000,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	},
];

function trimTrailingSlashes(url: string): string {
	return url.replace(/\/+$/u, "");
}

export function resolveAimlapiBaseUrl(env: AimlapiEnv = process.env): string {
	const raw = env[AIMLAPI_BASE_URL_ENV]?.trim();
	return raw && raw.length > 0 ? trimTrailingSlashes(raw) : AIMLAPI_DEFAULT_BASE_URL;
}

function positiveInteger(value: unknown): number | undefined {
	return typeof value === "number" && Number.isFinite(value) && value > 0 ? Math.trunc(value) : undefined;
}

function isChatEntry(record: Record<string, unknown>, id: string): boolean {
	const type = typeof record.type === "string" ? record.type.trim() : "";
	if (type.length > 0) return type === "openai/chat-completions";
	return !NON_CHAT_MODEL_PATTERN.test(id);
}

function buildStoreEntry(models: readonly ProviderChatModelConfig[], baseUrl: string): ModelsStoreEntry {
	const stored: AnyModel[] = models.map((model) => ({
		type: "chat",
		id: model.id,
		name: model.name,
		api: model.api ?? "openai-completions",
		provider: AIMLAPI_PROVIDER_ID,
		baseUrl: model.baseUrl ?? baseUrl,
		input: [...model.input],
		cost: model.cost,
		reasoning: model.reasoning,
		contextWindow: model.contextWindow,
		maxTokens: model.maxTokens,
	}));
	return { models: stored, checkedAt: Date.now() };
}

function chatModelsFromStore(stored: ModelsStoreEntry | undefined): ProviderChatModelConfig[] {
	if (stored === undefined) return [];
	const out: ProviderChatModelConfig[] = [];
	for (const entry of stored.models) {
		if (entry.type === "image" || entry.type === "classifier") continue;
		out.push({
			type: "chat",
			id: entry.id,
			name: entry.name,
			api: entry.api,
			baseUrl: entry.baseUrl,
			input: [...entry.input],
			cost: entry.cost,
			reasoning: entry.reasoning,
			contextWindow: entry.contextWindow,
			maxTokens: entry.maxTokens,
		});
	}
	return out;
}

function mergeAimlapiModels(
	baseModels: readonly ProviderChatModelConfig[],
	extraModels: readonly ProviderChatModelConfig[],
): ProviderChatModelConfig[] {
	const seen = new Set(baseModels.map((model) => model.id));
	const merged = [...baseModels];
	for (const model of extraModels) {
		if (seen.has(model.id)) continue;
		seen.add(model.id);
		merged.push(model);
	}
	return merged;
}

async function fetchAimlapiModels(
	baseUrl: string,
	apiKey: string,
	signal: AbortSignal | undefined,
	fetchImpl: typeof fetch,
): Promise<ProviderChatModelConfig[]> {
	const response = await fetchImpl(`${trimTrailingSlashes(baseUrl)}/models`, {
		headers: { authorization: `Bearer ${apiKey}`, accept: "application/json" },
		signal,
	});
	if (!response.ok) {
		throw new Error(`AI/ML API model listing failed (HTTP ${response.status})`);
	}
	const payload: unknown = await response.json();
	if (typeof payload !== "object" || payload === null) return [];
	const data = (payload as Record<string, unknown>).data;
	if (!Array.isArray(data)) return [];
	const out: ProviderChatModelConfig[] = [];
	const seen = new Set<string>();
	for (const item of data) {
		if (typeof item !== "object" || item === null) continue;
		const record = item as Record<string, unknown>;
		const id = typeof record.id === "string" ? record.id.trim() : "";
		if (id.length === 0 || seen.has(id) || !isChatEntry(record, id)) continue;
		const info =
			typeof record.info === "object" && record.info !== null ? (record.info as Record<string, unknown>) : undefined;
		const infoName = info?.name;
		const topName = record.name;
		const rawName = typeof infoName === "string" && infoName.trim().length > 0 ? infoName : topName;
		const name = typeof rawName === "string" && rawName.trim().length > 0 ? rawName.trim() : id;
		const contextWindow = positiveInteger(info?.contextLength) ?? DEFAULT_CONTEXT_WINDOW;
		const maxTokens = positiveInteger(info?.outputMax) ?? DEFAULT_MAX_TOKENS;
		seen.add(id);
		out.push({
			type: "chat",
			id,
			name,
			api: "openai-completions",
			baseUrl: trimTrailingSlashes(baseUrl),
			input: ["text"],
			reasoning: false,
			contextWindow,
			maxTokens,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		});
	}
	return out;
}

export function createAimlapiProviderConfig(
	env: AimlapiEnv = process.env,
	fetchImpl: typeof fetch = fetch,
): ProviderConfig {
	const baseUrl = resolveAimlapiBaseUrl(env);
	const builtins = AIMLAPI_BUILTIN_MODELS.map((model) => ({ ...model, baseUrl }));
	const builtinIds = new Set(builtins.map((model) => model.id));

	const refreshModels = async (context: RefreshModelsContext): Promise<ProviderModelConfig[]> => {
		const stored = chatModelsFromStore(context.stored);
		const apiKey = resolveCredentialKey(context.credential) ?? env[AIMLAPI_API_KEY_ENV]?.trim();
		if (!context.allowNetwork || !apiKey) {
			return mergeAimlapiModels(builtins, stored);
		}
		const effectiveBaseUrl = trimTrailingSlashes(context.baseUrl ?? baseUrl);
		let liveModels: ProviderChatModelConfig[];
		try {
			liveModels = await fetchAimlapiModels(effectiveBaseUrl, apiKey, context.signal, fetchImpl);
		} catch {
			return mergeAimlapiModels(builtins, stored);
		}
		if (liveModels.length === 0) {
			return mergeAimlapiModels(builtins, stored);
		}
		const dynamicOnly = liveModels.filter((model) => !builtinIds.has(model.id));
		try {
			await context.publish({ persist: buildStoreEntry(dynamicOnly, effectiveBaseUrl) });
		} catch {
			undefined;
		}
		return mergeAimlapiModels(builtins, liveModels);
	};

	return {
		name: AIMLAPI_PROVIDER_NAME,
		baseUrl,
		api: "openai-completions",
		apiKey: `$${AIMLAPI_API_KEY_ENV}`,
		models: builtins,
		refreshModels,
	};
}

export async function registerAimlapiProvider(
	runtime: ModelRuntime,
	env: AimlapiEnv = process.env,
	fetchImpl: typeof fetch = fetch,
): Promise<void> {
	runtime.registerProvider(AIMLAPI_PROVIDER_ID, createAimlapiProviderConfig(env, fetchImpl));
	await runtime.refresh({ allowNetwork: false, providers: [AIMLAPI_PROVIDER_ID] });
}
