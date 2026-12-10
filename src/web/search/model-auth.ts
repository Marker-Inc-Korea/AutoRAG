import { ALIBABA_API_KEY_ENV, DASHSCOPE_API_KEY_ENV } from "../../providers/alibaba.ts";
import { envCredential } from "./credentials.ts";

export interface ModelNativeSearchAuth {
	readonly provider: string;
	readonly apiKey: string;
	readonly baseUrl?: string;
	readonly modelId?: string;
}

export interface ModelNativeCredential {
	readonly apiKey: string;
	readonly baseUrl?: string;
	readonly modelId?: string;
	readonly source: "injected" | "env";
}

export type ModelNativeSearchProviderId = "gemini" | "anthropic" | "codex" | "xai" | "alibaba";

const MODEL_PROVIDER_ALIASES: Record<ModelNativeSearchProviderId, readonly string[]> = {
	gemini: ["google", "gemini", "google-gemini-cli"],
	anthropic: ["anthropic"],
	codex: ["openai", "openai-codex"],
	xai: ["xai", "x-ai"],
	alibaba: ["alibaba", "dashscope"],
};

const MODEL_ENV_KEYS: Record<ModelNativeSearchProviderId, readonly string[]> = {
	gemini: ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
	anthropic: ["ANTHROPIC_API_KEY"],
	codex: ["OPENAI_API_KEY"],
	xai: ["XAI_API_KEY"],
	alibaba: [ALIBABA_API_KEY_ENV, DASHSCOPE_API_KEY_ENV],
};

export function resolveModelNativeCredential(
	searchProvider: ModelNativeSearchProviderId,
	auth?: ModelNativeSearchAuth,
): ModelNativeCredential | undefined {
	if (auth && MODEL_PROVIDER_ALIASES[searchProvider].includes(auth.provider)) {
		return {
			apiKey: auth.apiKey,
			...(auth.baseUrl !== undefined ? { baseUrl: auth.baseUrl } : {}),
			...(auth.modelId !== undefined ? { modelId: auth.modelId } : {}),
			source: "injected",
		};
	}
	const envKey = envCredential(...MODEL_ENV_KEYS[searchProvider]);
	if (envKey) return { apiKey: envKey, source: "env" };
	return undefined;
}

export function modelNativeAuthFromAgentModel(resolved: {
	readonly provider: string;
	readonly apiKey?: string;
	readonly baseUrl?: string;
	readonly modelId?: string;
}): ModelNativeSearchAuth | undefined {
	if (!resolved.apiKey) return undefined;
	const isNative = Object.values(MODEL_PROVIDER_ALIASES).some((aliases) => aliases.includes(resolved.provider));
	if (!isNative) return undefined;
	return {
		provider: resolved.provider,
		apiKey: resolved.apiKey,
		...(resolved.baseUrl !== undefined ? { baseUrl: resolved.baseUrl } : {}),
		...(resolved.modelId !== undefined ? { modelId: resolved.modelId } : {}),
	};
}
