import { join } from "node:path";
import type { AgentMessage, AgentTool } from "@earendil-works/pi-agent-core";
import type { Api, ImageContent, Model } from "@earendil-works/pi-ai";
import { streamSimple as compatStreamSimple } from "@earendil-works/pi-ai/compat";
import {
	type AgentSession,
	type AgentSessionRuntime,
	type CreateAgentSessionRuntimeFactory,
	createAgentSession,
	createAgentSessionFromServices,
	createAgentSessionRuntime,
	createAgentSessionServices,
	DefaultResourceLoader,
	type ExtensionAPI,
	type ExtensionFactory,
	getAgentDir,
	ModelRuntime,
	SessionManager,
	SettingsManager,
	type ToolDefinition,
	type TuiMode,
} from "@earendil-works/pi-coding-agent";
import { getKeybindings, type KeyId, matchesKey } from "@earendil-works/pi-tui";
import type { TSchema } from "typebox";
import { PROVIDER_ID as DAZZI_PROVIDER_ID } from "../cloud/config.ts";
import { registerDazziProvider } from "../cloud/provider.ts";
import { redactMessages, redactSecrets, secretRedactionEnabled } from "../privacy/index.ts";
import { registerOpenRouterDynamicCatalog, registerUpstageProvider } from "../providers/index.ts";
import { createContextTokenGuardedTransform } from "./context-token-guard.ts";
import { runtimeContextAddendum } from "./environment-prompt.ts";
import { registerIntentTracing } from "./intent-tracing.ts";
import { createAutoRAGMcpClient, mcpPromptAddendum } from "./mcp-client.ts";
import { fitRequestLimits } from "./request-limits.ts";
import { ALL_PI_BUILTIN_TOOL_NAMES, resolveBuiltinToolNames } from "./shell-tools.ts";
import { estimateTextTokens, estimateTextTokensUpperBound } from "./token-count.ts";
import { createWelcomeHeader } from "./welcome-header.ts";

export { ALL_PI_BUILTIN_TOOL_NAMES, resolveBuiltinToolNames };
export const PI_BUILTIN_TOOL_NAMES: readonly string[] = resolveBuiltinToolNames();

export function resolveInteractiveTuiMode(settingsManager: SettingsManager): TuiMode {
	const saved = settingsManager.getProjectSettings().tuiMode ?? settingsManager.getGlobalSettings().tuiMode;
	return saved ?? "regular";
}

export interface AutoRAGPiSessionOptions {
	readonly cwd: string;
	readonly agentDir?: string;
	readonly sessionDir?: string;
	readonly sessionPath?: string;
	readonly persistSession?: boolean;
	readonly model: Model<Api>;
	readonly apiKey?: string;
	readonly providerApiKeys?: Readonly<Record<string, string>>;
	readonly getSystemPrompt: () => string;
	readonly customTools: readonly AgentTool[];
	readonly extensionFactories?: readonly ExtensionFactory[];
	readonly extensionPaths?: readonly string[];
	readonly extensionFlags?: Readonly<Record<string, string | boolean>>;
	readonly extensionToolNames?: readonly string[];
	readonly builtinToolNames?: readonly string[];
	readonly contextTransform?: (messages: AgentMessage[]) => Promise<AgentMessage[]>;
}
export type AutoRAGInputDisposition = { readonly kind: "handled" } | { readonly kind: "steer"; readonly text: string };

export interface AutoRAGInteractiveInput {
	readonly text: string;
	readonly images: readonly ImageContent[] | undefined;
	readonly streamingBehavior: "steer" | "followUp" | undefined;
}

export type AutoRAGInteractiveKey = "interrupt" | "followUp";

export interface AutoRAGPiInteractiveRuntimeOptions extends Omit<AutoRAGPiSessionOptions, "model"> {
	readonly model?: Model<Api>;
	readonly inactiveToolNames?: readonly string[];
	readonly onInput: (input: AutoRAGInteractiveInput, pi: ExtensionAPI) => AutoRAGInputDisposition;
	readonly isSearchRunning?: () => boolean;
	readonly onKey?: (key: AutoRAGInteractiveKey) => boolean;
	readonly updateNotice?: () => Promise<string | undefined>;
	readonly welcomeVersion?: string;
}

export interface AutoRAGPiSession {
	readonly session: AgentSession;
	readonly baseToolNames: readonly string[];
	readonly sessionFile: string | undefined;
	readonly dispose: () => Promise<void>;
}

export type TerminalTool<TParameters extends TSchema = TSchema, TDetails = any> = AgentTool<TParameters, TDetails> &
	Partial<Pick<ToolDefinition<TParameters, TDetails>, "renderCall" | "renderResult">>;

export function toToolDefinition<TParameters extends TSchema, TDetails>(
	tool: TerminalTool<TParameters, TDetails>,
): ToolDefinition;
export function toToolDefinition(tool: AgentTool<any, any>): ToolDefinition;
export function toToolDefinition<TParameters extends TSchema, TDetails>(
	tool: TerminalTool<TParameters, TDetails>,
): ToolDefinition {
	const adapted: ToolDefinition<TParameters, TDetails> = {
		name: tool.name,
		label: tool.label,
		description: tool.description,
		parameters: tool.parameters,
		...(tool.executionMode === undefined ? {} : { executionMode: tool.executionMode }),
		...(tool.outputSchema === undefined
			? {}
			: { outputSchema: tool.outputSchema as ToolDefinition<TParameters, TDetails>["outputSchema"] }),
		...(tool.constrainedSampling === undefined ? {} : { constrainedSampling: tool.constrainedSampling }),
		...(tool.prepareArguments === undefined
			? {}
			: { prepareArguments: tool.prepareArguments as ToolDefinition<TParameters, TDetails>["prepareArguments"] }),
		...(tool.renderCall === undefined ? {} : { renderCall: tool.renderCall }),
		...(tool.renderResult === undefined ? {} : { renderResult: tool.renderResult }),
		execute: async (toolCallId, params, signal, onUpdate) =>
			tool.execute(toolCallId, params as Parameters<typeof tool.execute>[1], signal, onUpdate),
	};
	return adapted as unknown as ToolDefinition;
}

const EMBEDDED_AUTH_MARKER = "<autorag-embedded-model>";

function modelConfig(model: Model<Api>, configuredApiKey?: string): Parameters<ModelRuntime["registerProvider"]>[1] {
	return {
		baseUrl: model.baseUrl,
		api: model.api,
		...(configuredApiKey === undefined ? {} : { apiKey: configuredApiKey }),
		authHeader: false,
		streamSimple: (requestModel, context, options) =>
			compatStreamSimple(requestModel, context, {
				...options,
				...(configuredApiKey === EMBEDDED_AUTH_MARKER ? { apiKey: undefined } : {}),
			}),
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
	};
}

async function configureModelRuntime(
	modelRuntime: ModelRuntime,
	model: Model<Api> | undefined,
	apiKey: string | undefined,
	providerApiKeys: Readonly<Record<string, string>> | undefined,
): Promise<void> {
	if (model !== undefined) {
		const configuredKey = apiKey ?? providerApiKeys?.[model.provider];
		if (modelRuntime.getModel(model.provider, model.id) === undefined) {
			modelRuntime.registerProvider(model.provider, modelConfig(model, configuredKey ?? EMBEDDED_AUTH_MARKER));
		}
	}
	const keys = new Map<string, string>();
	if (model !== undefined && apiKey !== undefined) keys.set(model.provider, apiKey);
	for (const [provider, key] of Object.entries(providerApiKeys ?? {})) keys.set(provider, key);
	keys.delete(DAZZI_PROVIDER_ID);
	for (const [provider, key] of keys) await modelRuntime.setRuntimeApiKey(provider, key);
}

function enforceRequestLimits(pi: ExtensionAPI): void {
	pi.on("context", (event, ctx) => {
		const messages = fitRequestLimits(event.messages, ctx.model?.inputLimits);
		return messages === undefined ? undefined : { messages };
	});
}

function guardContext(
	pi: ExtensionAPI,
	contextTransform: ((messages: AgentMessage[]) => Promise<AgentMessage[]>) | undefined,
): void {
	pi.on("context", async (event, ctx) => {
		const activeTools = new Set(pi.getActiveTools());
		const toolDeclarations = pi
			.getAllTools()
			.filter((tool) => activeTools.has(tool.name))
			.map(({ name, description, parameters }) => ({ name, description, parameters }));
		const systemPrompt = ctx.getSystemPrompt();
		const toolDeclarationsJson = JSON.stringify(toolDeclarations);
		let cachedExactOverhead: number | undefined;
		const fixedOverhead = {
			upperBound: () =>
				estimateTextTokensUpperBound(systemPrompt) + estimateTextTokensUpperBound(toolDeclarationsJson),
			exact: () => {
				cachedExactOverhead ??= estimateTextTokens(systemPrompt) + estimateTextTokens(toolDeclarationsJson);
				return cachedExactOverhead;
			},
		};
		const guarded = await createContextTokenGuardedTransform(
			ctx.model,
			contextTransform,
			fixedOverhead,
		)(event.messages);
		return { messages: redactMessages(guarded) };
	});
}

function createAutoRAGExtension(
	cwd: string,
	getSystemPrompt: () => string,
	contextTransform: ((messages: AgentMessage[]) => Promise<AgentMessage[]>) | undefined,
): ExtensionFactory {
	return (pi) => {
		pi.on("before_agent_start", (event) => ({
			systemPrompt: (secretRedactionEnabled() ? redactSecrets : (s: string) => s)(
				getSystemPrompt() + mcpPromptAddendum(event.systemPromptOptions.sections) + runtimeContextAddendum(cwd),
			),
		}));
		guardContext(pi, contextTransform);
		enforceRequestLimits(pi);
		registerIntentTracing(pi);
	};
}
function interactiveKeyOf(data: string): AutoRAGInteractiveKey | undefined {
	const bindings = getKeybindings();
	const keysOf = (action: "app.interrupt" | "app.message.followUp", fallback: KeyId): readonly KeyId[] => {
		const keys = bindings.getKeys(action);
		return keys.length > 0 ? keys : [fallback];
	};
	const windows =
		process.platform === "win32" ||
		(process.platform === "linux" && Boolean(process.env.WSL_DISTRO_NAME || process.env.WSL_INTEROP));
	if (keysOf("app.interrupt", "escape").some((key) => matchesKey(data, key))) return "interrupt";
	if (keysOf("app.message.followUp", windows ? "ctrl+q" : "alt+enter").some((key) => matchesKey(data, key)))
		return "followUp";
	return undefined;
}

export const TELEGRAM_INPUT_PREFIX = "[telegram]";

export const WHATSAPP_INPUT_PREFIX = "Message from ";

export function stripTelegramEnvelope(text: string): string {
	return text
		.replace(/^\s*\[telegram\]\s?/u, "")
		.replace(/\n*\[time\][^\n]*/gu, "")
		.trim();
}

function userInputText(event: { readonly source: string; readonly text: string }): string | undefined {
	if (event.source === "interactive") return event.text.trim();
	if (event.source === "extension" && event.text.trimStart().startsWith(TELEGRAM_INPUT_PREFIX)) {
		return stripTelegramEnvelope(event.text);
	}
	if (event.source === "extension" && event.text.trimStart().startsWith(WHATSAPP_INPUT_PREFIX)) {
		return event.text.trim();
	}
	return undefined;
}

function createAutoRAGInteractiveExtension(
	cwd: string,
	getSystemPrompt: () => string,
	contextTransform: ((messages: AgentMessage[]) => Promise<AgentMessage[]>) | undefined,
	options: Pick<AutoRAGPiInteractiveRuntimeOptions, "onInput" | "isSearchRunning" | "onKey">,
	updateNotice: (() => Promise<string | undefined>) | undefined,
): ExtensionFactory {
	return (pi) => {
		pi.on("before_agent_start", (event) => ({
			systemPrompt: (secretRedactionEnabled() ? redactSecrets : (s: string) => s)(
				getSystemPrompt() + mcpPromptAddendum(event.systemPromptOptions.sections) + runtimeContextAddendum(cwd),
			),
		}));
		guardContext(pi, contextTransform);
		enforceRequestLimits(pi);
		registerIntentTracing(pi);
		if (updateNotice !== undefined) {
			pi.on("session_start", () => {
				void updateNotice()
					.then((text) => {
						if (text === undefined) return;
						pi.sendMessage({
							customType: "autorag.update",
							content: [{ type: "text", text }],
							display: true,
						});
					})
					.catch(() => undefined);
			});
		}
		const { onInput, isSearchRunning, onKey } = options;
		if (onKey !== undefined) {
			pi.on("session_start", (_event, ctx) => {
				ctx.ui.onTerminalInput((data) => {
					const key = interactiveKeyOf(data);
					return key !== undefined && onKey(key) ? { consume: true } : undefined;
				});
			});
		}
		pi.on("input", (event) => {
			const text = userInputText(event);
			if (text === undefined || text.length === 0) return undefined;
			if (text.startsWith("/") && isSearchRunning?.() !== true) return undefined;
			let disposition: AutoRAGInputDisposition;
			try {
				disposition = onInput({ text, images: event.images, streamingBehavior: event.streamingBehavior }, pi);
			} catch (error) {
				pi.sendMessage(
					{
						customType: "autorag.error",
						content: [{ type: "text", text: error instanceof Error ? error.message : String(error) }],
						display: true,
					},
					{ triggerTurn: false },
				);
				return { action: "handled" };
			}
			return disposition.kind === "steer"
				? {
						action: "transform",
						text: disposition.text,
						...(event.images === undefined ? {} : { images: event.images }),
					}
				: { action: "handled" };
		});
	};
}

export async function createAutoRAGPiSession(options: AutoRAGPiSessionOptions): Promise<AutoRAGPiSession> {
	const agentDir = options.agentDir ?? getAgentDir();
	const builtinToolNames = options.builtinToolNames ?? PI_BUILTIN_TOOL_NAMES;
	const settingsManager = SettingsManager.create(options.cwd, agentDir);
	if (settingsManager.getDefaultTools() === undefined) {
		settingsManager.applyOverrides({ defaultTools: [...builtinToolNames] });
	}
	const modelRuntime = await ModelRuntime.create({
		authPath: join(agentDir, "auth.json"),
		modelsPath: join(agentDir, "models.json"),
	});
	await registerDazziProvider(modelRuntime);
	await registerOpenRouterDynamicCatalog(modelRuntime);
	await registerUpstageProvider(modelRuntime);
	await configureModelRuntime(modelRuntime, options.model, options.apiKey, options.providerApiKeys);
	const customTools = [...options.customTools];
	const extensionToolNames = [...(options.extensionToolNames ?? [])];
	const mcp = createAutoRAGMcpClient(agentDir);
	const resourceLoader = new DefaultResourceLoader({
		cwd: options.cwd,
		agentDir,
		settingsManager,
		extensionFactories: [
			...(mcp?.extensionFactories ?? []),
			createAutoRAGExtension(options.cwd, options.getSystemPrompt, options.contextTransform),
			...(options.extensionFactories ?? []),
		],
		systemPromptOverride: () => options.getSystemPrompt(),
		appendSystemPromptOverride: () => [],
	});
	await resourceLoader.reload();
	const sessionManager = options.sessionPath
		? SessionManager.open(options.sessionPath, options.sessionDir, options.cwd)
		: options.persistSession
			? SessionManager.create(options.cwd, options.sessionDir)
			: SessionManager.inMemory(options.cwd);
	const customToolNames = customTools.map((tool) => tool.name);
	const customToolDefinitions = customTools.map(toToolDefinition);
	const { session } = await createAgentSession({
		cwd: options.cwd,
		agentDir,
		modelRuntime,
		settingsManager,
		resourceLoader,
		sessionManager,
		model: options.model,
		customTools: customToolDefinitions,
		tools: [...builtinToolNames, ...customToolNames, ...extensionToolNames, ...(mcp?.toolNames ?? [])],
		thinkingLevel: "off",
	});
	const initialToolNames = [...new Set([...session.getActiveToolNames(), ...customToolNames, ...extensionToolNames])];
	session.setActiveToolsByName(initialToolNames);
	if (mcp !== undefined) await session.bindExtensions({});
	return {
		session,
		baseToolNames: initialToolNames,
		sessionFile: session.sessionFile,
		dispose: async () => {
			try {
				await session.extensionRunner.emit({ type: "session_shutdown", reason: "quit" });
			} finally {
				session.dispose();
			}
		},
	};
}

export interface AutoRAGPiInteractiveRuntime {
	readonly runtime: AgentSessionRuntime;
	readonly dispose: () => Promise<void>;
}

export async function createAutoRAGPiInteractiveRuntime(
	options: AutoRAGPiInteractiveRuntimeOptions,
): Promise<AutoRAGPiInteractiveRuntime> {
	const agentDir = options.agentDir ?? getAgentDir();
	const builtinToolNames = options.builtinToolNames ?? PI_BUILTIN_TOOL_NAMES;
	const settingsManager = SettingsManager.create(options.cwd, agentDir);
	if (settingsManager.getDefaultTools() === undefined) {
		settingsManager.applyOverrides({ defaultTools: [...builtinToolNames] });
	}
	const modelRuntime = await ModelRuntime.create({
		authPath: join(agentDir, "auth.json"),
		modelsPath: join(agentDir, "models.json"),
	});
	await registerDazziProvider(modelRuntime);
	await registerOpenRouterDynamicCatalog(modelRuntime);
	await registerUpstageProvider(modelRuntime);
	await configureModelRuntime(modelRuntime, options.model, options.apiKey, options.providerApiKeys);
	const sessionManager = options.sessionPath
		? SessionManager.open(options.sessionPath, options.sessionDir, options.cwd)
		: SessionManager.create(options.cwd, options.sessionDir);
	const createRuntime: CreateAgentSessionRuntimeFactory = async ({
		cwd,
		agentDir: runtimeAgentDir,
		sessionManager: runtimeSessionManager,
		sessionStartEvent,
	}) => {
		const mcp = createAutoRAGMcpClient(runtimeAgentDir);
		const services = await createAgentSessionServices({
			cwd,
			agentDir: runtimeAgentDir,
			modelRuntime,
			settingsManager,
			...(options.extensionFlags === undefined
				? {}
				: { extensionFlagValues: new Map(Object.entries(options.extensionFlags)) }),
			resourceLoaderOptions: {
				...(options.extensionPaths === undefined ? {} : { additionalExtensionPaths: [...options.extensionPaths] }),
				extensionFactories: [
					...(mcp?.extensionFactories ?? []),
					...(options.welcomeVersion === undefined
						? []
						: [createWelcomeHeader({ version: options.welcomeVersion, settings: settingsManager })]),
					createAutoRAGInteractiveExtension(
						options.cwd,
						options.getSystemPrompt,
						options.contextTransform,
						{ onInput: options.onInput, isSearchRunning: options.isSearchRunning, onKey: options.onKey },
						options.updateNotice,
					),
					...(options.extensionFactories ?? []),
				],
				systemPrompt: options.getSystemPrompt(),
				appendSystemPrompt: [],
			},
		});
		const result = await createAgentSessionFromServices({
			services,
			sessionManager: runtimeSessionManager,
			sessionStartEvent,
			model: options.model,
			customTools: options.customTools.map(toToolDefinition),
			tools: [
				...builtinToolNames,
				...options.customTools.map((tool) => tool.name),
				...(options.extensionToolNames ?? []),
				...(mcp?.toolNames ?? []),
			],
		});
		if (options.inactiveToolNames !== undefined && options.inactiveToolNames.length > 0) {
			const inactive = new Set(options.inactiveToolNames);
			result.session.setActiveToolsByName(result.session.getActiveToolNames().filter((name) => !inactive.has(name)));
		}
		return { ...result, services, diagnostics: services.diagnostics };
	};
	const runtime = await createAgentSessionRuntime(createRuntime, {
		cwd: options.cwd,
		agentDir,
		sessionManager,
	});
	return { runtime, dispose: () => runtime.dispose() };
}
