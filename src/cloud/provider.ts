import type { RefreshModelsContext } from "@earendil-works/pi-ai";
import type { ModelRuntime, ProviderConfig, ProviderModelConfig } from "@earendil-works/pi-coding-agent";
import { API_PATH, PROVIDER_ID, PROVIDER_NAME, resolveBaseUrl } from "./config.ts";
import { streamDazziSimple } from "./context-overflow.ts";
import { buildStoreEntry, fetchModels, modelsFromStore, resolveCredentialKey } from "./models.ts";
import { loginDazzi, refreshDazziCredentials } from "./oauth-login.ts";

export type DazziEnv = Record<string, string | undefined>;

interface Endpoints {
	baseUrl: string;
	apiBaseUrl: string;
}

export async function refreshDazziModels(
	context: RefreshModelsContext,
	endpoints: Endpoints,
): Promise<ProviderModelConfig[]> {
	const stored = modelsFromStore(context.stored);
	const apiKey = resolveCredentialKey(context.credential);
	if (!context.allowNetwork || apiKey === undefined) return stored;

	let models: ProviderModelConfig[];
	try {
		models = await fetchModels({ baseUrl: endpoints.baseUrl, apiKey, signal: context.signal });
	} catch {
		return stored;
	}

	if (models.length === 0) return stored;
	try {
		await context.publish({ persist: buildStoreEntry(models, PROVIDER_ID, endpoints.apiBaseUrl) });
	} catch {}
	return models;
}

export function createDazziProviderConfig(env: DazziEnv = process.env): ProviderConfig {
	const baseUrl = resolveBaseUrl(env);
	const endpoints: Endpoints = { baseUrl, apiBaseUrl: `${baseUrl}${API_PATH}` };
	return {
		name: PROVIDER_NAME,
		baseUrl: endpoints.apiBaseUrl,
		api: "openai-responses",
		streamSimple: streamDazziSimple,
		oauth: {
			name: PROVIDER_NAME,
			login: (callbacks) => loginDazzi(callbacks, { baseUrl }),
			refreshToken: async (credentials) => refreshDazziCredentials(credentials),
			getApiKey: (credentials) => credentials.access,
		},
		refreshModels: (context) => refreshDazziModels(context, endpoints),
	};
}

export async function registerDazziProvider(runtime: ModelRuntime, env: DazziEnv = process.env): Promise<void> {
	runtime.registerProvider(PROVIDER_ID, createDazziProviderConfig(env));
	await runtime.refresh({ allowNetwork: false, providers: [PROVIDER_ID] });
}
