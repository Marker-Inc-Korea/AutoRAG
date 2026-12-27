export {
	defaultWombatAgentCandidatePaths,
	detectLocalWombatAgents,
	normalizeWombatAgentId,
	validateWombatAgents,
	WOMBAT_AGENT_SPECS,
	WOMBAT_AGENTS,
	type WombatAgentSpec,
	type WombatDetectedAgent,
	wombatMirrorDir,
} from "./agents.ts";
export { findWombatBinary } from "./binary.ts";
export { WombatClient, type WombatSearchClient, type WombatSyncClient } from "./client.ts";
export { WOMBAT_MODES, WombatMethod } from "./methods.ts";
export { applyWombatQueryPrefix } from "./query-prefix.ts";
export { validateWombatInstanceId, WombatSkill, type WombatSkillOptions } from "./skill.ts";
export type {
	WombatDoctorInfo,
	WombatDoctorResult,
	WombatFailure,
	WombatFailureReason,
	WombatOptions,
	WombatSearchHit,
	WombatSearchMode,
	WombatSearchOptions,
	WombatSearchResult,
	WombatSessionDetail,
	WombatSessionTurn,
	WombatShowOptions,
	WombatShowResult,
	WombatSyncInfo,
	WombatSyncResult,
} from "./types.ts";
export { isSupportedWombatVersion, parseWombatVersion, WOMBAT_MIN_VERSION } from "./version.ts";
