import { AutoRAGAgent, type AutoRAGAgentOptions, type AutoRAGThinkingLevel } from "../../agent/agent.ts";
import type { Revision } from "../../agent/answer-revision.ts";
import { DecisionModelUnavailableError } from "../../agent/decision-model-check.ts";
import type { DecompositionModel } from "../../agent/query-decomposition.ts";
import type { QueryRoute } from "../../agent/query-routing.ts";
import { parseRouteMode, ROUTE_MODES, routeOverrideForMode } from "../../agent/route-mode.ts";
import type { SearchDocumentsResponse } from "../../agent/search-documents.ts";
import type { SllmDecisionModel } from "../../agent/sllm-decision.ts";
import { releaseEmbedders } from "../../embedding/index.ts";
import { createTerminalSendApprover, type SendApprover } from "../../messaging/index.ts";
import {
	buildAgentOptions,
	type CliConfig,
	ConfigError,
	type ResolveAgentModelOptions,
	type ResolvedAgentModel,
	resolveAgentModel,
	resolveConfig,
	resolveQueryDecompositionModel,
	resolveSllmDecisionModel,
} from "../config.ts";
import { renderError, renderPreliminary, renderRevision, renderSearch } from "../output.ts";
import type { CommandContext } from "./types.ts";

export const DECISION_MODEL_UNAVAILABLE_EXIT_CODE = 3;

export interface SearchHealthHint {
	command: "autorag health";
	reason: "model_resolution" | "auth_missing" | "provider_unreachable" | "timeout";
	message: string;
}

const HEALTH_HINT_MESSAGE = "Run autorag health to diagnose model/provider setup.";

const AUTH_PATTERNS: readonly string[] = [
	"api key",
	"apikey",
	"401",
	"403",
	"unauthorized",
	"forbidden",
	"authentication",
];

const PROVIDER_PATTERNS: readonly string[] = [
	"enotfound",
	"econnrefused",
	"etimedout",
	"provider unreachable",
	"unreachable",
	"network",
	"socket hang up",
];

export function classifySearchHealthHint(error: unknown): SearchHealthHint | undefined {
	const message = (error instanceof Error ? error.message : String(error)).toLowerCase();
	const name = error instanceof Error ? error.name : "";

	if (error instanceof ConfigError || name === "ConfigError") {
		return { command: "autorag health", reason: "model_resolution", message: HEALTH_HINT_MESSAGE };
	}
	if (message.includes("unknown configured") || message.includes("no model configured")) {
		return { command: "autorag health", reason: "model_resolution", message: HEALTH_HINT_MESSAGE };
	}

	for (const pattern of AUTH_PATTERNS) {
		if (message.includes(pattern)) {
			return { command: "autorag health", reason: "auth_missing", message: HEALTH_HINT_MESSAGE };
		}
	}

	if (typeof error === "object" && error !== null && "code" in error) {
		const code = (error as { code?: unknown }).code;
		if (code === "ENOTFOUND" || code === "ECONNREFUSED" || code === "ETIMEDOUT") {
			return { command: "autorag health", reason: "provider_unreachable", message: HEALTH_HINT_MESSAGE };
		}
	}
	for (const pattern of PROVIDER_PATTERNS) {
		if (message.includes(pattern)) {
			return { command: "autorag health", reason: "provider_unreachable", message: HEALTH_HINT_MESSAGE };
		}
	}

	if (
		name === "AbortError" ||
		message.includes("abort") ||
		message.includes("timeout") ||
		message.includes("timed out")
	) {
		return { command: "autorag health", reason: "timeout", message: HEALTH_HINT_MESSAGE };
	}

	return undefined;
}

function sendApproval(deps: SearchDeps): { approveSend?: SendApprover } {
	const interactive = deps.isInteractive ?? (() => process.stdin.isTTY === true && process.stderr.isTTY === true);
	return interactive()
		? { approveSend: createTerminalSendApprover({ input: process.stdin, output: process.stderr }) }
		: {};
}

export interface SearchDeps {
	isInteractive?: () => boolean;
	agentFactory?: (opts: AutoRAGAgentOptions) => Pick<AutoRAGAgent, "searchDocumentsStream">;
	modelResolver?: (
		config: CliConfig,
		options?: ResolveAgentModelOptions,
	) => ResolvedAgentModel | Promise<ResolvedAgentModel>;
	releaseEmbedders?: () => Promise<void>;
}

interface SearchOptions {
	topK?: number;
	scope?: string;
	routeOverride?: QueryRoute;
}

const THINKING_LEVELS: readonly AutoRAGThinkingLevel[] = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];

function parseThinkingLevel(value: string | boolean | undefined): AutoRAGThinkingLevel | undefined {
	if (typeof value !== "string" || value.trim() === "") return undefined;
	return (THINKING_LEVELS as readonly string[]).includes(value) ? (value as AutoRAGThinkingLevel) : undefined;
}

function buildThinkingFlags(flags: CommandContext["flags"]): AutoRAGAgentOptions["thinking"] | undefined {
	const fastProvided = flags["fast-thinking"] !== undefined;
	const finalProvided = flags["final-thinking"] !== undefined;
	const fast = parseThinkingLevel(flags["fast-thinking"]);
	const final = parseThinkingLevel(flags["final-thinking"]);
	if ((fastProvided && fast === undefined) || (finalProvided && final === undefined)) {
		throw new Error(
			`Invalid thinking level. Use one of: ${THINKING_LEVELS.join(", ")} (--fast-thinking/--final-thinking).`,
		);
	}
	if (fast === undefined && final === undefined) return undefined;
	return { ...(fast !== undefined ? { fast } : {}), ...(final !== undefined ? { final } : {}) };
}

function parseIntOptional(value: string | boolean | undefined): number | undefined {
	if (typeof value !== "string" || value.trim() === "") return undefined;
	const parsed = Number(value);
	if (!Number.isFinite(parsed)) return undefined;
	return Math.trunc(parsed);
}

function buildSearchOptions(flags: CommandContext["flags"]): SearchOptions {
	const options: SearchOptions = {};
	const topK = parseIntOptional(flags["top-k"]);
	if (topK !== undefined) options.topK = topK;
	if (typeof flags.scope === "string" && flags.scope.trim() !== "") options.scope = flags.scope;
	if (flags.mode !== undefined) {
		const mode = parseRouteMode(flags.mode);
		if (mode === undefined) {
			throw new Error(`Invalid route mode "${String(flags.mode)}". Use one of: ${ROUTE_MODES.join(", ")}.`);
		}
		const routeOverride = routeOverrideForMode(mode);
		if (routeOverride !== undefined) options.routeOverride = routeOverride;
	}
	return options;
}

export interface ResolvedCliComplete {
	readonly response: SearchDocumentsResponse;
	readonly verificationNote?: string;
}

export function resolveCliCompleteEvent(
	preliminary: SearchDocumentsResponse | undefined,
	revisions: readonly Revision[],
	complete: SearchDocumentsResponse,
	confirmedPreliminary: boolean,
): ResolvedCliComplete {
	if (preliminary === undefined || !confirmedPreliminary) {
		return { response: complete };
	}
	if (revisions.some((revision) => revision.op !== "confirm")) {
		return { response: complete };
	}
	const note = complete.answer.trim();
	const verificationNote = note !== "" && note !== preliminary.answer.trim() ? note : undefined;
	const warnings = [...new Set([...preliminary.warnings, ...complete.warnings])];
	const seenDiagnostics = new Set<string>();
	const diagnostics = [...(preliminary.diagnostics ?? []), ...(complete.diagnostics ?? [])].filter((diagnostic) => {
		const key = `${diagnostic.code}\u0000${diagnostic.source ?? ""}\u0000${diagnostic.message}`;
		if (seenDiagnostics.has(key)) return false;
		seenDiagnostics.add(key);
		return true;
	});
	return {
		response: {
			...preliminary,
			sessionId: complete.sessionId || preliminary.sessionId,
			query: complete.query || preliminary.query,
			searched: Math.max(preliminary.searched, complete.searched),
			warnings,
			...(diagnostics.length > 0 ? { diagnostics } : {}),
		},
		...(verificationNote === undefined ? {} : { verificationNote }),
	};
}

export async function runSearch(ctx: CommandContext, deps: SearchDeps = {}): Promise<number> {
	const query = ctx.positionals.join(" ").trim();
	if (query.length === 0) {
		ctx.stderr(
			renderError(
				new Error(
					"Usage: autorag search <query> [--top-k N] [--scope SCOPE] [--mode auto|local|organize|extra|config]",
				),
				{
					json: ctx.json,
					debug: ctx.debug,
				},
			),
		);
		return 2;
	}

	let config: CliConfig;
	try {
		config = resolveConfig({ flags: ctx.flags, cwd: ctx.cwd });
	} catch (error) {
		ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
		return 2;
	}

	let agent: Pick<AutoRAGAgent, "searchDocumentsStream">;
	let thinking: AutoRAGAgentOptions["thinking"] | undefined;
	let options: SearchOptions;
	try {
		thinking = buildThinkingFlags(ctx.flags);
		options = buildSearchOptions(ctx.flags);
	} catch (error) {
		ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
		return 2;
	}
	if (deps.agentFactory && deps.modelResolver === undefined) {
		agent = deps.agentFactory({
			...buildAgentOptions(config),
			hostContext: { surface: "cli" },
			...(thinking !== undefined ? { thinking } : {}),
			...sendApproval(deps),
		});
	} else {
		let resolvedModel: ResolvedAgentModel;
		let decompositionModel: DecompositionModel | undefined;
		let decisionSllm: SllmDecisionModel | undefined;
		try {
			resolvedModel = await (deps.modelResolver ?? resolveAgentModel)(config);
			decompositionModel = await resolveQueryDecompositionModel(config);
			decisionSllm = await resolveSllmDecisionModel(config);
		} catch (error) {
			const hint = classifySearchHealthHint(error);
			ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug, hint }));
			return 2;
		}
		const baseOptions = buildAgentOptions(config);
		const agentOptions: AutoRAGAgentOptions = {
			...baseOptions,
			hostContext: { surface: "cli" },
			model: resolvedModel.model,
			...(resolvedModel.apiKey !== undefined ? { apiKey: resolvedModel.apiKey } : {}),
			...(resolvedModel.providerApiKeys !== undefined ? { providerApiKeys: resolvedModel.providerApiKeys } : {}),
			...(decompositionModel !== undefined ? { queryDecomposition: decompositionModel } : {}),
			...(decisionSllm !== undefined ? { jev: { ...baseOptions.jev, sllm: decisionSllm } } : {}),
			...(thinking !== undefined ? { thinking } : {}),
			...sendApproval(deps),
		};
		agent = deps.agentFactory ? deps.agentFactory(agentOptions) : new AutoRAGAgent(agentOptions);
	}

	const release = deps.releaseEmbedders ?? releaseEmbedders;
	try {
		let preliminary: SearchDocumentsResponse | undefined;
		const revisions: Revision[] = [];
		for await (const event of agent.searchDocumentsStream(query, options)) {
			switch (event.type) {
				case "progress":
					if (event.text.trim() === "") break;
					ctx.stdout(ctx.json ? JSON.stringify({ type: "progress", text: event.text }) : event.text);
					break;
				case "preliminary":
					preliminary = event.response;
					ctx.stdout(renderPreliminary(event.response, { json: ctx.json, debug: ctx.debug }));
					break;
				case "revision":
					revisions.push(event.revision);
					ctx.stdout(renderRevision(event.revision, { json: ctx.json, debug: ctx.debug }));
					break;
				case "complete": {
					const resolved = resolveCliCompleteEvent(
						preliminary,
						revisions,
						event.response,
						event.confirmedPreliminary === true,
					);
					ctx.stdout(
						renderSearch(resolved.response, {
							json: ctx.json,
							debug: ctx.debug,
							...(resolved.verificationNote === undefined
								? {}
								: { verificationNote: resolved.verificationNote }),
							...(revisions.length > 0 ? { revisions } : {}),
						}),
					);
					break;
				}
			}
		}
		return 0;
	} catch (error) {
		if (error instanceof DecisionModelUnavailableError) {
			ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
			return DECISION_MODEL_UNAVAILABLE_EXIT_CODE;
		}
		const hint = classifySearchHealthHint(error);
		ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug, hint }));
		return 1;
	} finally {
		await release();
	}
}
