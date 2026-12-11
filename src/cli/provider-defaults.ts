import { join } from "node:path";
import type { Api, Model } from "@earendil-works/pi-ai";
import { ANTHROPIC_AUTH_TOKEN_ENV, findEnvKeys } from "@earendil-works/pi-ai/compat";
import { getAgentDir, type ModelRuntime, readStoredCredential } from "@earendil-works/pi-coding-agent";
import { BIVIA_API_KEY_ENV_VARS, BIVIA_PROVIDER_ID, DECISION_PROVIDER_ORDER } from "../agent/decision-backends.ts";
import { PROVIDER_ID as DAZZI_PROVIDER_ID } from "../cloud/config.ts";
import { isDazziSignedIn } from "../cloud/credential.ts";

export type ProviderModelRole = "chat" | "fast";

export interface ProviderEnvCredential {
	readonly apiKey: string;
	readonly envName: string;
}

const ALL_ENV_KEYS_PROBE: Record<string, string> = new Proxy(
	{},
	{
		get: () => "1",
	},
);

const PROVIDER_EXTRA_ENV_KEYS: Readonly<Record<string, readonly string[]>> = {
	google: ["GOOGLE_API_KEY"],
};

const PREFERRED_CHAT_PROVIDERS: readonly string[] = [
	"anthropic",
	"openai",
	"google",
	"openrouter",
	"openai-codex",
	"xai",
	"deepseek",
	"mistral",
	"groq",
	"together",
	"fireworks",
];

const NON_CHAT_MODEL_ID =
	/(?:^|[-/:])(deep-research|computer-use|multi-agent|embedding|embed|rerank|moderation|whisper|tts|dall-e|sora|realtime|audio|transcribe|image|decisions|decider|jev|guard|shield|safeguard)(?:$|[-/:])/i;

const PREVIEW_MODEL_ID = /(?:^|[-/:])(preview|beta|alpha|exp|experimental|\d{4}-\d{2}-\d{2}|\d{8}|\d{4})(?:$|[-/:])/i;

const ROUTER_VARIANT_SUFFIX = /:(free|tee|nitro|floor|exacto|beta|extended)$/i;

const DECISION_ONLY_APIS = new Set<string>(["openai-decisions", "system-one"]);

export function isEnvironmentOnlyAuth(env?: NodeJS.ProcessEnv): boolean {
	return env?.AUTORAG_AUTH_MODE === "environment" || process.env.AUTORAG_AUTH_MODE === "environment";
}

function nonEmptyEnvValue(env: NodeJS.ProcessEnv, key: string): string | undefined {
	const value = env[key];
	return typeof value === "string" && value.trim().length > 0 ? value.trim() : undefined;
}

export function getProviderEnvKeys(provider: string): string[] {
	if (provider === DAZZI_PROVIDER_ID) return [];
	if (provider === BIVIA_PROVIDER_ID) return [...BIVIA_API_KEY_ENV_VARS];
	const discovered = findEnvKeys(provider, ALL_ENV_KEYS_PROBE) ?? [];
	const ordered =
		provider === "anthropic"
			? [
					...discovered.filter((key) => key !== ANTHROPIC_AUTH_TOKEN_ENV),
					...discovered.filter((key) => key === ANTHROPIC_AUTH_TOKEN_ENV),
				]
			: [...discovered];
	for (const extra of PROVIDER_EXTRA_ENV_KEYS[provider] ?? []) {
		if (!ordered.includes(extra)) ordered.push(extra);
	}
	if (ordered.length > 0) return ordered;
	return [`${provider.replace(/[^A-Za-z0-9_]/g, "_").toUpperCase()}_API_KEY`];
}

export function resolveProviderEnvCredential(
	provider: string,
	env: NodeJS.ProcessEnv,
	fallbackToProcessEnv = false,
): ProviderEnvCredential | undefined {
	const keys = getProviderEnvKeys(provider);
	for (const key of keys) {
		const value = nonEmptyEnvValue(env, key);
		if (value !== undefined) return { apiKey: value, envName: key };
	}
	if (fallbackToProcessEnv) {
		for (const key of keys) {
			const value = nonEmptyEnvValue(process.env, key);
			if (value !== undefined) return { apiKey: value, envName: key };
		}
	}
	return undefined;
}

export function hasEnvCredentialForProvider(provider: string, env: NodeJS.ProcessEnv): boolean {
	return resolveProviderEnvCredential(provider, env, false) !== undefined;
}

export function hasStoredCredentialForProvider(provider: string, agentDir: string, env?: NodeJS.ProcessEnv): boolean {
	if (isEnvironmentOnlyAuth(env)) return false;
	if (provider === DAZZI_PROVIDER_ID) return isDazziSignedIn(agentDir);
	try {
		return readStoredCredential(provider, join(agentDir, "auth.json")) !== undefined;
	} catch {
		return false;
	}
}

export function hasProviderCredentialSync(
	provider: string,
	env: NodeJS.ProcessEnv,
	agentDir: string = getAgentDir(),
): boolean {
	if (provider === DAZZI_PROVIDER_ID) return hasStoredCredentialForProvider(provider, agentDir, env);
	return hasEnvCredentialForProvider(provider, env) || hasStoredCredentialForProvider(provider, agentDir, env);
}

export async function hasProviderCredentialAsync(
	provider: string,
	runtime: ModelRuntime,
	env: NodeJS.ProcessEnv,
	agentDir: string,
	strictEnv: boolean,
): Promise<boolean> {
	if (provider === DAZZI_PROVIDER_ID) return hasStoredCredentialForProvider(provider, agentDir, env);
	if (hasEnvCredentialForProvider(provider, env)) return true;
	if (!isEnvironmentOnlyAuth(env)) {
		if (hasStoredCredentialForProvider(provider, agentDir, env)) return true;
		if (!strictEnv) {
			try {
				if ((await runtime.checkAuth(provider)) !== undefined) return true;
			} catch {
				return false;
			}
		}
	}
	return false;
}

export function selectDefaultDecisionBackend(
	agentDir: string = getAgentDir(),
	env: NodeJS.ProcessEnv = process.env,
	preferredProvider?: string,
): string {
	if (hasStoredCredentialForProvider(DAZZI_PROVIDER_ID, agentDir, env)) return DAZZI_PROVIDER_ID;
	if (
		preferredProvider !== undefined &&
		DECISION_PROVIDER_ORDER.includes(preferredProvider) &&
		hasProviderCredentialSync(preferredProvider, env, agentDir)
	) {
		return preferredProvider;
	}
	for (const provider of DECISION_PROVIDER_ORDER) {
		if (hasProviderCredentialSync(provider, env, agentDir)) return provider;
	}
	return "openrouter";
}

function isEligibleChatModel(model: Model<Api>): boolean {
	if (!model.input.includes("text")) return false;
	if (DECISION_ONLY_APIS.has(model.api)) return false;
	if (NON_CHAT_MODEL_ID.test(model.id)) return false;
	if (ROUTER_VARIANT_SUFFIX.test(model.id)) return false;
	return true;
}

export function selectProviderCatalogModel(
	runtime: ModelRuntime,
	provider: string,
	role: ProviderModelRole,
): Model<Api> | undefined {
	const models = (runtime.getModels(provider) as readonly Model<Api>[]).filter(isEligibleChatModel);
	if (models.length === 0) return undefined;
	const minContext = role === "chat" ? 128_000 : 64_000;
	const roomy = models.filter((model) => model.contextWindow >= minContext);
	const pool = roomy.length > 0 ? roomy : models;
	const paid = pool.filter((model) => (model.cost?.input ?? 0) > 0);
	const candidates = paid.length > 0 ? paid : pool;

	if (role === "fast") {
		return [...candidates].sort((a, b) => {
			const previewA = PREVIEW_MODEL_ID.test(a.id) ? 1 : 0;
			const previewB = PREVIEW_MODEL_ID.test(b.id) ? 1 : 0;
			if (previewA !== previewB) return previewA - previewB;
			const costA = a.cost?.input ?? Number.POSITIVE_INFINITY;
			const costB = b.cost?.input ?? Number.POSITIVE_INFINITY;
			if (costA !== costB) return costA - costB;
			return b.contextWindow - a.contextWindow;
		})[0];
	}

	const midTier = candidates.filter((model) => {
		const cost = model.cost?.input ?? 0;
		return cost >= 0.25 && cost <= 5;
	});
	const chatPool = midTier.length > 0 ? midTier : candidates;
	return [...chatPool].sort((a, b) => {
		const previewA = PREVIEW_MODEL_ID.test(a.id) ? 1 : 0;
		const previewB = PREVIEW_MODEL_ID.test(b.id) ? 1 : 0;
		if (previewA !== previewB) return previewA - previewB;
		if (a.reasoning !== b.reasoning) return a.reasoning ? -1 : 1;
		if (b.contextWindow !== a.contextWindow) return b.contextWindow - a.contextWindow;
		const costA = a.cost?.input ?? 0;
		const costB = b.cost?.input ?? 0;
		if (costB !== costA) return costB - costA;
		return b.id.localeCompare(a.id);
	})[0];
}

export async function selectAvailableProviderChatModel(
	runtime: ModelRuntime,
	env: NodeJS.ProcessEnv,
	agentDir: string,
	strictEnv: boolean,
): Promise<Model<Api> | undefined> {
	const catalogProviders = new Set<string>();
	for (const model of runtime.getModels() as readonly Model<Api>[]) {
		if (model.provider !== DAZZI_PROVIDER_ID && isEligibleChatModel(model)) {
			catalogProviders.add(model.provider);
		}
	}
	const orderedProviders: string[] = [];
	for (const provider of PREFERRED_CHAT_PROVIDERS) {
		if (catalogProviders.delete(provider)) orderedProviders.push(provider);
	}
	for (const provider of [...catalogProviders].sort()) {
		orderedProviders.push(provider);
	}
	for (const provider of orderedProviders) {
		if (!(await hasProviderCredentialAsync(provider, runtime, env, agentDir, strictEnv))) continue;
		const model = selectProviderCatalogModel(runtime, provider, "chat");
		if (model !== undefined) return model;
	}
	return undefined;
}
