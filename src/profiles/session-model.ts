import { join } from "node:path";
import { getModel } from "@earendil-works/pi-ai/compat";
import { ModelRuntime } from "@earendil-works/pi-coding-agent";
import { type CliConfig, resolveAgentModel, resolveConfigReadOnly } from "../cli/config.ts";
import { PROVIDER_ID as DAZZI_PROVIDER_ID } from "../cloud/config.ts";
import { registerDazziProvider } from "../cloud/provider.ts";
import {
	registerAlibabaProvider,
	registerOpenRouterDynamicCatalog,
	registerUpstageProvider,
} from "../providers/index.ts";
import type { ProfileModel } from "./agent-factory.ts";

export interface PlanRuntime {
	getModel(provider: string, id: string): unknown;
	refresh(options: {
		readonly allowNetwork: boolean;
		readonly providers: readonly string[];
		readonly force: boolean;
	}): Promise<unknown>;
}

export interface SessionModelAuth {
	readonly model: { readonly provider: string; readonly id: string };
	readonly apiKey?: string;
	readonly providerApiKeys?: Readonly<Record<string, string>>;
}

export async function openPlanRuntime(agentDir: string, env: NodeJS.ProcessEnv): Promise<ModelRuntime> {
	const runtime = await ModelRuntime.create({
		authPath: join(agentDir, "auth.json"),
		modelsPath: join(agentDir, "models.json"),
		allowModelNetwork: false,
	});
	await registerDazziProvider(runtime, env);
	await registerOpenRouterDynamicCatalog(runtime);
	await registerUpstageProvider(runtime, env);
	await registerAlibabaProvider(runtime, env);
	return runtime;
}

async function planModelListed(runtime: PlanRuntime, model: SessionModelAuth["model"]): Promise<boolean> {
	if (runtime.getModel(model.provider, model.id) !== undefined) return true;
	await runtime.refresh({ allowNetwork: true, providers: [DAZZI_PROVIDER_ID], force: true });
	return runtime.getModel(model.provider, model.id) !== undefined;
}

export async function preferPlanOAuth<T extends SessionModelAuth>(
	resolved: T,
	openRuntime: () => Promise<PlanRuntime>,
): Promise<T> {
	if (resolved.model.provider !== DAZZI_PROVIDER_ID) return resolved;
	const hasPlanKey = resolved.apiKey !== undefined || resolved.providerApiKeys?.[DAZZI_PROVIDER_ID] !== undefined;
	if (!hasPlanKey) return resolved;
	try {
		if (!(await planModelListed(await openRuntime(), resolved.model))) return resolved;
	} catch {
		return resolved;
	}
	const { apiKey: _apiKey, providerApiKeys, ...rest } = resolved;
	const { [DAZZI_PROVIDER_ID]: _planKey, ...otherKeys } = providerApiKeys ?? {};
	return { ...rest, ...(Object.keys(otherKeys).length > 0 ? { providerApiKeys: otherKeys } : {}) } as T;
}

/**
 * The Dazzi `/v1/models` catalog omits `thinkingLevelMap` for its OpenRouter-backed
 * model ids (e.g. `z-ai/glm-5.3-flash`, `anthropic/claude-haiku-5.5`). Without it,
 * Pi's `clampThinkingLevel(model, "off")` keeps `"off"` and `openai-responses`
 * sends `reasoning: { effort: "none" }`, which mandatory-reasoning endpoints
 * reject with HTTP 400 (`Reasoning is mandatory for this endpoint and cannot be
 * disabled`). Inherit the upstream OpenRouter `thinkingLevelMap` when present so
 * `"off"` clamps to `"low"` for those models.
 */
export function applyDazziThinkingLevels<
	T extends { readonly provider: string; readonly id: string; readonly thinkingLevelMap?: unknown },
>(model: T): T {
	if (model.provider !== DAZZI_PROVIDER_ID || model.thinkingLevelMap !== undefined) return model;
	const upstream = getModel("openrouter", model.id as never);
	if (upstream?.thinkingLevelMap === undefined) return model;
	return { ...model, thinkingLevelMap: upstream.thinkingLevelMap };
}

export async function resolveSessionModel(
	config: CliConfig,
	env: NodeJS.ProcessEnv,
	cwd: string,
	agentDir: string,
): Promise<ProfileModel> {
	const resolved = await preferPlanOAuth(await resolveAgentModel(config, { env, cwd }), () =>
		openPlanRuntime(agentDir, env),
	);
	return { ...resolved, model: applyDazziThinkingLevels(resolved.model) };
}

export function resolveConfiguredSessionModel(
	env: NodeJS.ProcessEnv,
	cwd: string,
	agentDir: string,
): Promise<ProfileModel> {
	return resolveSessionModel(resolveConfigReadOnly({ flags: {}, env, cwd }), env, cwd, agentDir);
}
