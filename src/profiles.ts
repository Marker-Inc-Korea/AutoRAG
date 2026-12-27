export {
	buildOfficePersonaPrompt,
	DEFAULT_OFFICE_PERSONA_ID,
	getOfficePersona,
	listOfficePersonas,
	OFFICE_PERSONA_IDS,
	type OfficePersonaDefinition,
	type OfficePersonaId,
} from "./agent/persona.ts";
export {
	ALL_PI_BUILTIN_TOOL_NAMES,
	type AvailableShells,
	detectAvailableShells,
	replaceBashWithPlatformShells,
	resolveBuiltinToolNames,
	resolveShellToolNames,
	type ShellDetectionOptions,
	type ShellToolName,
} from "./agent/shell-tools.ts";
export type { WebFetchToolOptions } from "./agent/web-fetch-tool.ts";
export type { WebSearchToolOptions } from "./agent/web-search-tool.ts";
export {
	type AgentProfile,
	createProfileSession,
	type ProfileContext,
	type ProfileModel,
	type ProfileSessionOptions,
	type ProfileThinking,
} from "./profiles/agent-factory.ts";
export {
	type AutomationProfileDefinition,
	type AutomationProfileInput,
	getAutomationProfile,
	listAutomationProfiles,
	registerAutomationProfile,
} from "./profiles/automation-profiles.ts";
export { includedExtensions, type LoopGuardRule, loopGuardPrompt } from "./profiles/loop-guard.ts";
export {
	createRetrievalToolkit,
	hasRetrievalTools,
	type RetrievalToolkit,
	type RetrievalToolOptions,
} from "./profiles/retrieval-tools.ts";
export {
	applyDazziThinkingLevels,
	openPlanRuntime,
	type PlanRuntime,
	preferPlanOAuth,
	resolveConfiguredSessionModel,
	resolveSessionModel,
	type SessionModelAuth,
} from "./profiles/session-model.ts";
export {
	createWebTools,
	type WebToolsOptions,
} from "./profiles/web-tools.ts";
