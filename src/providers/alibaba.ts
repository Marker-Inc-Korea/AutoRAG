import type { ModelRuntime, ProviderConfig } from "@earendil-works/pi-coding-agent";
import type { ProviderChatModelConfig } from "./openrouter-catalog.ts";

export const ALIBABA_PROVIDER_ID = "alibaba";
export const ALIBABA_PROVIDER_NAME = "Alibaba Cloud Model Studio";
export const ALIBABA_DEFAULT_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1";
export const ALIBABA_API_KEY_ENV = "ALIBABA_API_KEY";
export const DASHSCOPE_API_KEY_ENV = "DASHSCOPE_API_KEY";
export const ALIBABA_BASE_URL_ENV = "ALIBABA_BASE_URL";

export type AlibabaEnv = Record<string, string | undefined>;

export const ALIBABA_BUILTIN_MODELS: readonly ProviderChatModelConfig[] = [
	{
		type: "chat",
		id: "qwen4-max",
		name: "Qwen4 Max",
		api: "openai-completions",
		input: ["text", "image"],
		reasoning: true,
		contextWindow: 1_000_000,
		maxTokens: 131_072,
		cost: { input: 1.5, output: 4.5, cacheRead: 0.075, cacheWrite: 1.875 },
	},
];

function trimTrailingSlashes(url: string): string {
	return url.replace(/\/+$/u, "");
}

export function resolveAlibabaBaseUrl(env: AlibabaEnv = process.env): string {
	const raw = env[ALIBABA_BASE_URL_ENV]?.trim();
	return raw && raw.length > 0 ? trimTrailingSlashes(raw) : ALIBABA_DEFAULT_BASE_URL;
}

function resolveAlibabaApiKey(env: AlibabaEnv): string {
	for (const name of [ALIBABA_API_KEY_ENV, DASHSCOPE_API_KEY_ENV]) {
		const value = env[name]?.trim();
		if (value && value.length > 0) return value;
	}
	return `$${ALIBABA_API_KEY_ENV}`;
}

export function createAlibabaProviderConfig(env: AlibabaEnv = process.env): ProviderConfig {
	const baseUrl = resolveAlibabaBaseUrl(env);
	return {
		name: ALIBABA_PROVIDER_NAME,
		baseUrl,
		api: "openai-completions",
		apiKey: resolveAlibabaApiKey(env),
		models: ALIBABA_BUILTIN_MODELS.map((model) => ({ ...model, baseUrl })),
	};
}

export async function registerAlibabaProvider(runtime: ModelRuntime, env: AlibabaEnv = process.env): Promise<void> {
	if (runtime.getProvider(ALIBABA_PROVIDER_ID) !== undefined) return;
	runtime.registerProvider(ALIBABA_PROVIDER_ID, createAlibabaProviderConfig(env));
	await runtime.refresh({ allowNetwork: false, providers: [ALIBABA_PROVIDER_ID] });
}
