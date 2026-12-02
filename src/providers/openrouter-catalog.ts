import type { AnyModel, ModelCost, ModelsStoreEntry, RefreshModelsContext } from "@earendil-works/pi-ai";
import type { ModelRuntime, ProviderModelConfig } from "@earendil-works/pi-coding-agent";

export type ProviderChatModelConfig = Extract<ProviderModelConfig, { type?: "chat" }>;

import { resolveCredentialKey } from "../cloud/models.ts";

export const OPENROUTER_PROVIDER_ID = "openrouter";
export const OPENROUTER_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1";
export const OPENROUTER_CATALOG_MIN_INTERVAL_MS = 60_000;
export const OPENROUTER_CATALOG_TIMEOUT_MS = 5_000;

const DEFAULT_CONTEXT_WINDOW = 128_000;
const DEFAULT_MAX_TOKENS = 16_384;

export interface FetchOpenRouterModelsOptions {
	readonly baseUrl?: string;
	readonly apiKey?: string;
	readonly signal?: AbortSignal;
	readonly fetchImpl?: typeof fetch;
}

export interface RegisterOpenRouterDynamicCatalogOptions {
	readonly baseUrl?: string;
	readonly fetchImpl?: typeof fetch;
}

export interface OpenRouterCatalogRefreshOptions {
	readonly force?: boolean;
	readonly minIntervalMs?: number;
	readonly timeoutMs?: number;
	readonly now?: () => number;
}

type CatalogRuntime = Pick<ModelRuntime, "refresh">;

interface RefreshState {
	lastAttemptAt: number | undefined;
	inFlight: Promise<void> | undefined;
}

const refreshStates = new WeakMap<object, RefreshState>();

function stateOf(runtime: CatalogRuntime): RefreshState {
	let state = refreshStates.get(runtime);
	if (state === undefined) {
		state = { lastAttemptAt: undefined, inFlight: undefined };
		refreshStates.set(runtime, state);
	}
	return state;
}

function trimTrailingSlashes(url: string): string {
	return url.replace(/\/+$/u, "");
}

function readString(value: unknown): string | undefined {
	return typeof value === "string" && value.trim() !== "" ? value.trim() : undefined;
}

function readPositiveNumber(value: unknown): number | undefined {
	return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : undefined;
}

function perMillion(value: unknown): number {
	const parsed = typeof value === "number" ? value : typeof value === "string" ? Number.parseFloat(value) : Number.NaN;
	return Number.isFinite(parsed) && parsed >= 0 ? Number((parsed * 1_000_000).toFixed(6)) : 0;
}

function parseCost(value: unknown): ModelCost {
	const pricing = typeof value === "object" && value !== null ? (value as Record<string, unknown>) : {};
	return {
		input: perMillion(pricing.prompt),
		output: perMillion(pricing.completion),
		cacheRead: perMillion(pricing.input_cache_read),
		cacheWrite: perMillion(pricing.input_cache_write),
	};
}

function supportsTextOutput(architecture: Record<string, unknown> | undefined): boolean {
	if (architecture === undefined) return true;
	if (Array.isArray(architecture.output_modalities)) {
		return architecture.output_modalities.includes("text");
	}
	if (typeof architecture.modality === "string") {
		const parts = architecture.modality.split("->");
		if (parts.length === 2) return parts[1]?.toLowerCase().includes("text") ?? false;
	}
	return true;
}

function parseInputModalities(architecture: Record<string, unknown> | undefined): ("text" | "image")[] {
	if (architecture === undefined) return ["text"];
	if (Array.isArray(architecture.input_modalities)) {
		const hasImage = architecture.input_modalities.includes("image");
		return hasImage ? ["text", "image"] : ["text"];
	}
	if (typeof architecture.modality === "string") {
		const inputSide = architecture.modality.split("->")[0]?.toLowerCase() ?? "";
		return inputSide.includes("image") ? ["text", "image"] : ["text"];
	}
	return ["text"];
}

function supportsReasoning(entry: Record<string, unknown>): boolean {
	if (Array.isArray(entry.supported_parameters)) {
		if (
			entry.supported_parameters.includes("reasoning") ||
			entry.supported_parameters.includes("include_reasoning")
		) {
			return true;
		}
	}
	return typeof entry.reasoning === "object" && entry.reasoning !== null;
}

export function mapOpenRouterModel(
	entry: Record<string, unknown>,
	baseUrl = OPENROUTER_DEFAULT_BASE_URL,
): ProviderChatModelConfig | undefined {
	const id = readString(entry.id);
	if (id === undefined) return undefined;
	const architecture =
		typeof entry.architecture === "object" && entry.architecture !== null
			? (entry.architecture as Record<string, unknown>)
			: undefined;
	if (!supportsTextOutput(architecture)) return undefined;

	const topProvider =
		typeof entry.top_provider === "object" && entry.top_provider !== null
			? (entry.top_provider as Record<string, unknown>)
			: undefined;

	const contextWindow =
		readPositiveNumber(topProvider?.context_length) ??
		readPositiveNumber(entry.context_length) ??
		DEFAULT_CONTEXT_WINDOW;
	const maxTokens = readPositiveNumber(topProvider?.max_completion_tokens) ?? DEFAULT_MAX_TOKENS;

	return {
		type: "chat",
		id,
		name: readString(entry.name) ?? id,
		api: "openai-completions",
		baseUrl: trimTrailingSlashes(baseUrl),
		input: parseInputModalities(architecture),
		reasoning: supportsReasoning(entry),
		contextWindow,
		maxTokens,
		cost: parseCost(entry.pricing),
	};
}

export async function fetchOpenRouterModels(
	options: FetchOpenRouterModelsOptions = {},
): Promise<ProviderChatModelConfig[]> {
	const doFetch = options.fetchImpl ?? fetch;
	const baseUrl = trimTrailingSlashes(options.baseUrl ?? OPENROUTER_DEFAULT_BASE_URL);
	const headers: Record<string, string> = { accept: "application/json" };
	if (typeof options.apiKey === "string" && options.apiKey.length > 0) {
		headers.authorization = `Bearer ${options.apiKey}`;
	}
	const response = await doFetch(`${baseUrl}/models`, { headers, signal: options.signal });
	if (!response.ok) {
		throw new Error(`OpenRouter model listing failed (HTTP ${response.status})`);
	}
	const payload: unknown = await response.json();
	if (typeof payload !== "object" || payload === null) return [];
	const data = (payload as Record<string, unknown>).data;
	if (!Array.isArray(data)) return [];
	const models: ProviderChatModelConfig[] = [];
	for (const entry of data) {
		if (typeof entry !== "object" || entry === null) continue;
		const mapped = mapOpenRouterModel(entry as Record<string, unknown>, baseUrl);
		if (mapped !== undefined) models.push(mapped);
	}
	return models;
}

function toProviderModelConfig(model: AnyModel): ProviderModelConfig {
	if (model.type === "image") {
		return {
			type: "image",
			id: model.id,
			name: model.name,
			api: model.api,
			baseUrl: model.baseUrl,
			input: [...model.input],
			output: [...model.output],
			cost: model.cost,
			...(model.inputLimits !== undefined ? { inputLimits: model.inputLimits } : {}),
			...(model.headers !== undefined ? { headers: model.headers } : {}),
		};
	}
	if (model.type === "classifier") {
		return {
			type: "classifier",
			id: model.id,
			name: model.name,
			api: model.api,
			baseUrl: model.baseUrl,
			input: [...model.input],
			cost: model.cost,
			contextWindow: model.contextWindow,
			...(model.inputLimits !== undefined ? { inputLimits: model.inputLimits } : {}),
			...(model.headers !== undefined ? { headers: model.headers } : {}),
		};
	}
	return {
		type: "chat",
		id: model.id,
		name: model.name,
		api: model.api,
		baseUrl: model.baseUrl,
		input: [...model.input],
		cost: model.cost,
		reasoning: model.reasoning,
		contextWindow: model.contextWindow,
		maxTokens: model.maxTokens,
		...(model.thinkingLevelMap !== undefined ? { thinkingLevelMap: model.thinkingLevelMap } : {}),
		...(model.promptCache !== undefined ? { promptCache: model.promptCache } : {}),
		...(model.samplingParams !== undefined ? { samplingParams: model.samplingParams } : {}),
		...(model.compat !== undefined ? { compat: model.compat } : {}),
		...(model.inputLimits !== undefined ? { inputLimits: model.inputLimits } : {}),
		...(model.headers !== undefined ? { headers: model.headers } : {}),
	};
}

function buildStoreEntry(models: readonly ProviderChatModelConfig[], baseUrl: string): ModelsStoreEntry {
	const stored: AnyModel[] = models.map((model) => ({
		type: "chat",
		id: model.id,
		name: model.name,
		api: model.api ?? "openai-completions",
		provider: OPENROUTER_PROVIDER_ID,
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
	const models: ProviderChatModelConfig[] = [];
	for (const entry of stored.models) {
		if (entry.type === "image" || entry.type === "classifier") continue;
		models.push({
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
	return models;
}

function mergeOpenRouterModels(
	baseModels: readonly ProviderModelConfig[],
	dynamicChatModels: readonly ProviderChatModelConfig[],
): ProviderModelConfig[] {
	const existingChatIds = new Set<string>();
	for (const model of baseModels) {
		if (model.type === undefined || model.type === "chat") existingChatIds.add(model.id);
	}
	const added: ProviderChatModelConfig[] = [];
	const seenDynamic = new Set<string>();
	for (const model of dynamicChatModels) {
		if (existingChatIds.has(model.id) || seenDynamic.has(model.id)) continue;
		seenDynamic.add(model.id);
		added.push(model);
	}
	return [...baseModels, ...added];
}

export async function registerOpenRouterDynamicCatalog(
	runtime: ModelRuntime,
	options: RegisterOpenRouterDynamicCatalogOptions = {},
): Promise<void> {
	if (runtime.getProvider(OPENROUTER_PROVIDER_ID) === undefined) return;
	const baseModels = runtime.getAllModels(OPENROUTER_PROVIDER_ID).map(toProviderModelConfig);
	const baseChatIds = new Set<string>();
	for (const model of baseModels) {
		if (model.type === undefined || model.type === "chat") baseChatIds.add(model.id);
	}

	const refreshModels = async (context: RefreshModelsContext): Promise<ProviderModelConfig[]> => {
		const storedDynamic = chatModelsFromStore(context.stored);
		if (!context.allowNetwork) {
			return mergeOpenRouterModels(baseModels, storedDynamic);
		}
		const effectiveBaseUrl = trimTrailingSlashes(options.baseUrl ?? context.baseUrl ?? OPENROUTER_DEFAULT_BASE_URL);
		const apiKey = resolveCredentialKey(context.credential);
		let liveModels: ProviderChatModelConfig[];
		try {
			liveModels = await fetchOpenRouterModels({
				baseUrl: effectiveBaseUrl,
				...(apiKey !== undefined ? { apiKey } : {}),
				signal: context.signal,
				...(options.fetchImpl !== undefined ? { fetchImpl: options.fetchImpl } : {}),
			});
		} catch {
			return mergeOpenRouterModels(baseModels, storedDynamic);
		}
		if (liveModels.length === 0) {
			return mergeOpenRouterModels(baseModels, storedDynamic);
		}
		const dynamicOnly = liveModels.filter((model) => !baseChatIds.has(model.id));
		try {
			await context.publish({ persist: buildStoreEntry(dynamicOnly, effectiveBaseUrl) });
		} catch {
			undefined;
		}
		return mergeOpenRouterModels(baseModels, liveModels);
	};

	runtime.registerProvider(OPENROUTER_PROVIDER_ID, {
		...(options.baseUrl !== undefined ? { baseUrl: trimTrailingSlashes(options.baseUrl) } : {}),
		refreshModels,
	});
	await runtime.refresh({ allowNetwork: false, providers: [OPENROUTER_PROVIDER_ID] });
}

export async function refreshOpenRouterCatalog(
	runtime: CatalogRuntime,
	options: OpenRouterCatalogRefreshOptions = {},
): Promise<void> {
	const state = stateOf(runtime);
	if (state.inFlight !== undefined) return state.inFlight;

	const now = options.now ?? Date.now;
	const minIntervalMs = options.minIntervalMs ?? OPENROUTER_CATALOG_MIN_INTERVAL_MS;
	if (options.force !== true && state.lastAttemptAt !== undefined && now() - state.lastAttemptAt < minIntervalMs) {
		return;
	}
	state.lastAttemptAt = now();

	const timeoutMs = options.timeoutMs ?? OPENROUTER_CATALOG_TIMEOUT_MS;
	const request = (async (): Promise<void> => {
		try {
			await runtime.refresh({
				allowNetwork: true,
				providers: [OPENROUTER_PROVIDER_ID],
				force: true,
				signal: AbortSignal.timeout(timeoutMs),
			});
		} catch {
			undefined;
		}
	})();
	state.inFlight = request;
	void request.finally(() => {
		if (state.inFlight === request) state.inFlight = undefined;
	});
	return request;
}
