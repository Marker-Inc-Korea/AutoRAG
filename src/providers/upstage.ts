import type { AnyModel, ModelsStoreEntry, RefreshModelsContext } from "@earendil-works/pi-ai";
import type { ModelRuntime, ProviderConfig, ProviderModelConfig } from "@earendil-works/pi-coding-agent";
import { resolveCredentialKey } from "../cloud/models.ts";
import type { ProviderChatModelConfig } from "./openrouter-catalog.ts";

export const UPSTAGE_PROVIDER_ID = "upstage";
export const UPSTAGE_PROVIDER_NAME = "Upstage";
export const UPSTAGE_DEFAULT_BASE_URL = "https://api.upstage.ai/v1";
export const UPSTAGE_API_KEY_ENV = "UPSTAGE_API_KEY";
export const UPSTAGE_BASE_URL_ENV = "UPSTAGE_BASE_URL";

const DEFAULT_CONTEXT_WINDOW = 524_288;
const DEFAULT_MAX_TOKENS = 131_072;

const NON_CHAT_MODEL_PATTERN =
	/(?:^|[-_/])(embed|embedding|document-parse|ocr|information-extract|classify|docvision)/iu;

export type UpstageEnv = Record<string, string | undefined>;

export const UPSTAGE_BUILTIN_MODELS: readonly ProviderChatModelConfig[] = [
	{
		type: "chat",
		id: "solar-pro-4",
		name: "Solar Pro 4",
		api: "openai-completions",
		input: ["text"],
		reasoning: true,
		contextWindow: 524_288,
		maxTokens: 131_072,
		cost: { input: 0.15, output: 0.6, cacheRead: 0.03, cacheWrite: 0 },
	},
	{
		type: "chat",
		id: "solar-pro-4-contributor",
		name: "Solar Pro 4 Contributor",
		api: "openai-completions",
		input: ["text"],
		reasoning: true,
		contextWindow: 524_288,
		maxTokens: 131_072,
		cost: { input: 0.09, output: 0.36, cacheRead: 0.018, cacheWrite: 0 },
	},
	{
		type: "chat",
		id: "solar-mini-4",
		name: "Solar Mini 4",
		api: "openai-completions",
		input: ["text"],
		reasoning: true,
		contextWindow: 524_288,
		maxTokens: 131_072,
		cost: { input: 0.05, output: 0.2, cacheRead: 0.005, cacheWrite: 0 },
	},
	{
		type: "chat",
		id: "solar-mini-4-5-preview",
		name: "Solar Mini 4.5 (Preview)",
		api: "openai-completions",
		input: ["text"],
		reasoning: true,
		contextWindow: 524_288,
		maxTokens: 131_072,
		cost: { input: 0.01, output: 0.04, cacheRead: 0.001, cacheWrite: 0 },
	},
	{
		type: "chat",
		id: "syn-pro",
		name: "Syn Pro",
		api: "openai-completions",
		input: ["text"],
		reasoning: false,
		contextWindow: 131_072,
		maxTokens: 16_384,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	},
];

function trimTrailingSlashes(url: string): string {
	return url.replace(/\/+$/u, "");
}

export function resolveUpstageBaseUrl(env: UpstageEnv = process.env): string {
	const raw = env[UPSTAGE_BASE_URL_ENV]?.trim();
	return raw && raw.length > 0 ? trimTrailingSlashes(raw) : UPSTAGE_DEFAULT_BASE_URL;
}

function isChatModelId(id: string): boolean {
	return !NON_CHAT_MODEL_PATTERN.test(id);
}

function buildStoreEntry(models: readonly ProviderChatModelConfig[], baseUrl: string): ModelsStoreEntry {
	const stored: AnyModel[] = models.map((model) => ({
		type: "chat",
		id: model.id,
		name: model.name,
		api: model.api ?? "openai-completions",
		provider: UPSTAGE_PROVIDER_ID,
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

function mergeUpstageModels(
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

async function fetchUpstageModels(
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
		throw new Error(`Upstage model listing failed (HTTP ${response.status})`);
	}
	const payload: unknown = await response.json();
	if (typeof payload !== "object" || payload === null) return [];
	const data = (payload as Record<string, unknown>).data;
	if (!Array.isArray(data)) return [];
	const out: ProviderChatModelConfig[] = [];
	for (const item of data) {
		if (typeof item !== "object" || item === null) continue;
		const record = item as Record<string, unknown>;
		const id = typeof record.id === "string" ? record.id.trim() : "";
		if (id.length === 0 || !isChatModelId(id)) continue;
		const name = typeof record.name === "string" && record.name.trim().length > 0 ? record.name.trim() : id;
		out.push({
			type: "chat",
			id,
			name,
			api: "openai-completions",
			baseUrl: trimTrailingSlashes(baseUrl),
			input: ["text"],
			reasoning: id.startsWith("solar-"),
			contextWindow: DEFAULT_CONTEXT_WINDOW,
			maxTokens: DEFAULT_MAX_TOKENS,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		});
	}
	return out;
}

export function createUpstageProviderConfig(
	env: UpstageEnv = process.env,
	fetchImpl: typeof fetch = fetch,
): ProviderConfig {
	const baseUrl = resolveUpstageBaseUrl(env);
	const builtins = UPSTAGE_BUILTIN_MODELS.map((model) => ({ ...model, baseUrl }));
	const builtinIds = new Set(builtins.map((model) => model.id));

	const refreshModels = async (context: RefreshModelsContext): Promise<ProviderModelConfig[]> => {
		const stored = chatModelsFromStore(context.stored);
		const apiKey = resolveCredentialKey(context.credential) ?? env[UPSTAGE_API_KEY_ENV]?.trim();
		if (!context.allowNetwork || !apiKey) {
			return mergeUpstageModels(builtins, stored);
		}
		const effectiveBaseUrl = trimTrailingSlashes(context.baseUrl ?? baseUrl);
		let liveModels: ProviderChatModelConfig[];
		try {
			liveModels = await fetchUpstageModels(effectiveBaseUrl, apiKey, context.signal, fetchImpl);
		} catch {
			return mergeUpstageModels(builtins, stored);
		}
		if (liveModels.length === 0) {
			return mergeUpstageModels(builtins, stored);
		}
		const dynamicOnly = liveModels.filter((model) => !builtinIds.has(model.id));
		try {
			await context.publish({ persist: buildStoreEntry(dynamicOnly, effectiveBaseUrl) });
		} catch {
			undefined;
		}
		return mergeUpstageModels(builtins, liveModels);
	};

	return {
		name: UPSTAGE_PROVIDER_NAME,
		baseUrl,
		api: "openai-completions",
		apiKey: `$${UPSTAGE_API_KEY_ENV}`,
		models: builtins,
		refreshModels,
	};
}

export async function registerUpstageProvider(
	runtime: ModelRuntime,
	env: UpstageEnv = process.env,
	fetchImpl: typeof fetch = fetch,
): Promise<void> {
	runtime.registerProvider(UPSTAGE_PROVIDER_ID, createUpstageProviderConfig(env, fetchImpl));
	await runtime.refresh({ allowNetwork: false, providers: [UPSTAGE_PROVIDER_ID] });
}
