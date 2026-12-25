import type { Api, Model } from "@earendil-works/pi-ai";
import { streamSimple } from "@earendil-works/pi-ai/compat";
import {
	type AgentSession,
	type CreateAgentSessionOptions,
	createAgentSessionFromServices,
	createAgentSessionServices,
	type ModelRuntime,
	SessionManager,
	SettingsManager,
	type ToolDefinition,
} from "@earendil-works/pi-coding-agent";
import type { OfficePersonaId } from "../agent/persona.ts";
import { openPlanRuntime } from "./session-model.ts";

export type ProfileThinking = NonNullable<CreateAgentSessionOptions["thinkingLevel"]>;

export interface ProfileContext {
	readonly projectFiles?: boolean;
	readonly skills?: boolean;
	readonly extensions?: boolean;
}

export interface AgentProfile {
	readonly id: string;
	readonly persona?: OfficePersonaId;
	readonly systemPrompt: string;
	readonly tools: readonly string[];
	readonly customTools?: readonly ToolDefinition[];
	readonly thinking: ProfileThinking;
	readonly context?: ProfileContext;
}

export interface ProfileModel {
	readonly model: Model<Api>;
	readonly apiKey?: string;
	readonly providerApiKeys?: Readonly<Record<string, string>>;
}

export interface ProfileSessionOptions {
	readonly profile: AgentProfile;
	readonly cwd: string;
	readonly agentDir: string;
	readonly env: NodeJS.ProcessEnv;
	readonly model: ProfileModel;
}

const EMBEDDED_AUTH_MARKER = "<autorag-embedded-model>";

function registerUnlistedModel(runtime: ModelRuntime, { model, apiKey, providerApiKeys }: ProfileModel): void {
	if (runtime.getModel(model.provider, model.id) !== undefined) return;
	const configuredKey = apiKey ?? providerApiKeys?.[model.provider];
	runtime.registerProvider(model.provider, {
		baseUrl: model.baseUrl,
		api: model.api,
		apiKey: configuredKey ?? EMBEDDED_AUTH_MARKER,
		authHeader: false,
		streamSimple: (requestModel, context, options) => {
			if (configuredKey !== undefined) return streamSimple(requestModel, context, options);
			const { apiKey: _marker, ...withoutKey } = options ?? {};
			return streamSimple(requestModel, context, withoutKey);
		},
		models: [
			{
				id: model.id,
				name: model.name,
				reasoning: model.reasoning,
				input: [...model.input],
				cost: model.cost,
				contextWindow: model.contextWindow,
				maxTokens: model.maxTokens,
				...(model.inputLimits === undefined ? {} : { inputLimits: model.inputLimits }),
				...(model.thinkingLevelMap === undefined ? {} : { thinkingLevelMap: model.thinkingLevelMap }),
			},
		],
	});
}

async function applyRuntimeKeys(
	runtime: ModelRuntime,
	{ model, apiKey, providerApiKeys }: ProfileModel,
): Promise<void> {
	const keys = new Map<string, string>();
	if (apiKey !== undefined) keys.set(model.provider, apiKey);
	for (const [provider, key] of Object.entries(providerApiKeys ?? {})) keys.set(provider, key);
	for (const [provider, key] of keys) await runtime.setRuntimeApiKey(provider, key);
}

export async function createProfileSession(options: ProfileSessionOptions): Promise<AgentSession> {
	const { profile, cwd, agentDir, env, model } = options;
	const runtime = await openPlanRuntime(agentDir, env);
	registerUnlistedModel(runtime, model);
	await applyRuntimeKeys(runtime, model);
	const context = profile.context ?? {};
	const services = await createAgentSessionServices({
		cwd,
		agentDir,
		modelRuntime: runtime,
		settingsManager: SettingsManager.inMemory(),
		resourceLoaderOptions: {
			noContextFiles: context.projectFiles !== true,
			noSkills: context.skills !== true,
			noExtensions: context.extensions !== true,
			noPromptTemplates: true,
			noThemes: true,
			systemPromptOverride: () => profile.systemPrompt,
			appendSystemPromptOverride: () => [],
		},
	});
	const customTools = [...(profile.customTools ?? [])];
	const { session } = await createAgentSessionFromServices({
		services,
		sessionManager: SessionManager.inMemory(cwd),
		model: model.model,
		thinkingLevel: profile.thinking,
		tools: [...profile.tools, ...customTools.map((tool) => tool.name)],
		customTools,
	});
	return session;
}
