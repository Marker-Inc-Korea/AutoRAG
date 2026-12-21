import type { AgentMessage, AgentTool } from "@earendil-works/pi-agent-core";
import type { Api, Model } from "@earendil-works/pi-ai";
import { clampThinkingLevel } from "@earendil-works/pi-ai/compat";
import type { ExtensionAPI, ExtensionContext, ExtensionFactory } from "@earendil-works/pi-coding-agent";
import { type Static, Type } from "typebox";
import { createPermissionGate, describeReadOnlyBlock, PermissionController } from "./permission-gate.ts";
import { createAutoRAGPiSession, toToolDefinition } from "./pi-session.ts";
import { createReadOnlySandbox } from "./readonly-sandbox.ts";
import type { SubagentDefinition } from "./subagents.ts";

export const ULTRACAREFUL_STATUS_KEY = "autorag-ultracareful";
export const ULTRACAREFUL_COMMAND_NAME = "ultracareful";
export const CROSS_VALIDATE_TOOL_NAME = "cross_validate";
export const CROSS_VALIDATOR_SUBAGENT_NAME = "cross-validator";
export const MAX_CROSS_VALIDATION_OUTPUT_CHARS = 32_000;
export const ULTRACAREFUL_MAX_PREMUTATION_BLOCKS_PER_TURN = 2;

export const CROSS_VALIDATOR_READONLY_BUILTINS = ["read", "bash", "grep", "find", "ls"] as const;

const EXCLUDED_VERIFIER_TOOL_NAMES = new Set<string>([
	"write",
	"edit",
	"send_message",
	"manage_automations",
	"manage_ltr",
	"manage_indexing",
	"manage_wombat",
	"finder_tags_assign",
	"convert_files",
	"generate_image",
	"revise_answer",
	"subagent",
	CROSS_VALIDATE_TOOL_NAME,
]);

const TRUE_VALUES = new Set(["true", "1", "on", "yes", "enable", "enabled"]);
const FALSE_VALUES = new Set(["false", "0", "off", "no", "disable", "disabled"]);

const LEADING_TRIGGER_PATTERNS: readonly RegExp[] = [
	/^\[(?:ultracareful|ulc)\]\s*/iu,
	/^(?:ultracareful|ulc)\s*:\s*/iu,
	/^(?:ultracareful|ulc)\s+/iu,
];

const INLINE_TRIGGER_PATTERN = /(?:^|[\s(])ultracareful(?=$|[\s),.!?:;])/iu;

export type CrossValidationVerdict = "PASS" | "REVISE" | "ERROR";

export interface CrossValidationInput {
	readonly request: string;
	readonly proposal: string;
	readonly files?: readonly string[];
	readonly evidence?: string;
}

export interface CrossValidationUsage {
	readonly input: number;
	readonly output: number;
	readonly cacheRead: number;
	readonly cacheWrite: number;
	readonly cost: number;
}

export interface CrossValidationResult {
	readonly verdict: CrossValidationVerdict;
	readonly output: string;
	readonly usage?: CrossValidationUsage;
}

export interface CrossValidatorRunContext {
	readonly signal?: AbortSignal;
	readonly onUpdate?: (text: string) => void;
}

export type CrossValidatorRunner = (
	input: CrossValidationInput,
	context: CrossValidatorRunContext,
) => Promise<CrossValidationResult>;

export interface CrossValidationDetails {
	readonly verdict: CrossValidationVerdict;
	readonly output: string;
	readonly usage?: CrossValidationUsage;
}

export interface UltraCarefulTriggerParseResult {
	readonly triggered: boolean;
	readonly query: string;
}

export function parseUltraCarefulSetting(value: unknown): boolean | undefined {
	if (typeof value === "boolean") return value;
	if (typeof value !== "string") return undefined;
	const normalized = value.trim().toLowerCase();
	if (TRUE_VALUES.has(normalized)) return true;
	if (FALSE_VALUES.has(normalized)) return false;
	return undefined;
}

export function parseUltraCarefulTrigger(query: string): UltraCarefulTriggerParseResult {
	const trimmed = query.trim();
	if (trimmed === "") return { triggered: false, query: trimmed };
	for (const pattern of LEADING_TRIGGER_PATTERNS) {
		const match = pattern.exec(trimmed);
		if (match !== null) {
			const stripped = trimmed.slice(match[0].length).trim();
			return { triggered: true, query: stripped.length > 0 ? stripped : trimmed };
		}
	}
	if (INLINE_TRIGGER_PATTERN.test(trimmed)) {
		return { triggered: true, query: trimmed };
	}
	return { triggered: false, query: trimmed };
}

export function ultraCarefulStatusLabel(enabled: boolean): string | undefined {
	return enabled ? "ultracareful: on" : undefined;
}

type UltraCarefulListener = (enabled: boolean) => void;

export class UltraCarefulController {
	private current: boolean;
	private readonly listeners = new Set<UltraCarefulListener>();

	constructor(enabled = false) {
		this.current = enabled;
	}

	get enabled(): boolean {
		return this.current;
	}

	set(enabled: boolean): void {
		if (enabled === this.current) return;
		this.current = enabled;
		for (const listener of [...this.listeners]) listener(enabled);
	}

	toggle(): boolean {
		this.set(!this.current);
		return this.current;
	}

	subscribe(listener: UltraCarefulListener): () => void {
		this.listeners.add(listener);
		return () => this.listeners.delete(listener);
	}
}

export function filterReadOnlyVerifierTools(tools: readonly AgentTool[]): AgentTool[] {
	return tools.filter((tool) => !EXCLUDED_VERIFIER_TOOL_NAMES.has(tool.name));
}

export function extractCrossValidationVerdict(output: string): CrossValidationVerdict {
	const trimmed = output.trim();
	if (trimmed === "") return "ERROR";
	const verdictMatch = /(?:^|\n)\s*(?:\*{0,2})verdict(?:\*{0,2})\s*:\s*(?:\*{0,2})(pass|revise)(?:\*{0,2})\b/iu.exec(
		trimmed,
	);
	if (verdictMatch !== null) {
		return verdictMatch[1]?.toUpperCase() === "PASS" ? "PASS" : "REVISE";
	}
	return "REVISE";
}

function clipOutput(text: string): string {
	if (text.length <= MAX_CROSS_VALIDATION_OUTPUT_CHARS) return text;
	return `${text.slice(0, MAX_CROSS_VALIDATION_OUTPUT_CHARS)}\n…(output truncated)`;
}

function extractLastAssistantText(messages: readonly AgentMessage[]): string {
	for (let index = messages.length - 1; index >= 0; index -= 1) {
		const message = messages[index];
		if (message === undefined || message.role !== "assistant") continue;
		const content = message.content;
		if (!Array.isArray(content)) continue;
		const text = content
			.filter(
				(part): part is { type: "text"; text: string } => part.type === "text" && typeof part.text === "string",
			)
			.map((part) => part.text)
			.join("\n")
			.trim();
		if (text.length > 0) return text;
	}
	return "";
}

export function buildCrossValidatorSystemPrompt(): string {
	return [
		"You are an independent, fresh-context, read-only cross-validator.",
		"You have no prior conversation history and must verify every proposed action, mutation, output, or answer from primary sources and actual workspace state.",
		"You cannot modify files or external state. Use your read-only tools to inspect target files, existing records, and external sources when needed.",
		"",
		"Audit the proposal against these four checks:",
		"1. Scope and minimalism: flag any unrequested edits, overwrites of existing records or fields, or speculative changes outside the user request.",
		"2. Completeness and state-vs-prose parity: verify every requested requirement is concretely satisfied in the proposed or actual target state (files, databases, structured outputs), not merely claimed in text.",
		"3. Precedent and convention consistency: inspect existing examples or records in the same target location or schema and confirm formatting, structure, naming, units, and sign/direction conventions match.",
		"4. Freshness and evidence grounding: independently check critical numbers, identifiers, dates, and constraints against primary sources. When a claim relies on time-sensitive external rules, rates, policies, versions, or schedules and local sources predate the current date, verify against current external sources if available rather than assuming local silence means no change. Never recommend reversing conclusions already supported by primary evidence based on vague speculation.",
		"",
		"Start your reply with a single line: `VERDICT: PASS` or `VERDICT: REVISE`.",
		"Follow with concise, evidence-cited findings (exact paths, records, values) and concrete required fixes for every issue when returning REVISE.",
	].join("\n");
}

export function buildCrossValidationTaskPrompt(input: CrossValidationInput): string {
	const sections = [
		"## Original User Request",
		input.request.trim(),
		"",
		"## Proposed Action, Changes, or Output",
		input.proposal.trim(),
	];
	if (input.files !== undefined && input.files.length > 0) {
		sections.push("", "## Relevant Files to Inspect", ...input.files.map((file) => `- ${file}`));
	}
	if (input.evidence !== undefined && input.evidence.trim() !== "") {
		sections.push("", "## Supporting Evidence Claimed", input.evidence.trim());
	}
	sections.push(
		"",
		"Independently verify this proposal against primary files, existing precedents, and current facts, then return `VERDICT: PASS` or `VERDICT: REVISE` with concrete findings.",
	);
	return sections.join("\n");
}

export function buildUltraCarefulPromptAddendum(): string {
	return [
		"Ultracareful mode is active.",
		`Before committing or finalizing any impactful mutation or deliverable (writing or editing files, updating databases or structured records, running mutating commands, sending messages, or delivering a high-stakes final output), you MUST cross-validate your work in a fresh context using the \`${CROSS_VALIDATE_TOOL_NAME}\` tool.`,
		"Follow this workflow strictly:",
		"1. Inspect 1-2 existing precedents or records in the same target location or schema before drafting new or modified structured entries.",
		`2. Pass the original user request, your exact proposed changes or draft output, relevant file paths, and supporting primary evidence to \`${CROSS_VALIDATE_TOOL_NAME}\`.`,
		`3. If \`${CROSS_VALIDATE_TOOL_NAME}\` returns \`VERDICT: REVISE\`, resolve every valid finding and call \`${CROSS_VALIDATE_TOOL_NAME}\` again until it returns \`VERDICT: PASS\`.`,
		"4. Verify time-sensitive external facts against current sources whenever local documents predate today; do not assume local silence means no change.",
		"5. Anchor decisions to primary evidence; never discard evidence-backed conclusions due to vague speculation, and verify final target state matches what you report.",
	].join("\n");
}

function aggregateVerifierUsage(messages: readonly AgentMessage[]): CrossValidationUsage | undefined {
	let input = 0;
	let output = 0;
	let cacheRead = 0;
	let cacheWrite = 0;
	let cost = 0;
	let seen = false;
	for (const message of messages) {
		if (message.role !== "assistant") continue;
		const usage = (message as { usage?: unknown }).usage;
		if (typeof usage !== "object" || usage === null) continue;
		const record = usage as {
			input?: unknown;
			output?: unknown;
			cacheRead?: unknown;
			cacheWrite?: unknown;
			cost?: { total?: unknown };
		};
		if (typeof record.input === "number") {
			input += record.input;
			seen = true;
		}
		if (typeof record.output === "number") {
			output += record.output;
			seen = true;
		}
		if (typeof record.cacheRead === "number") {
			cacheRead += record.cacheRead;
			seen = true;
		}
		if (typeof record.cacheWrite === "number") {
			cacheWrite += record.cacheWrite;
			seen = true;
		}
		if (typeof record.cost?.total === "number") {
			cost += record.cost.total;
			seen = true;
		}
	}
	return seen ? { input, output, cacheRead, cacheWrite, cost } : undefined;
}

function resolveVerifierPermissionMode(allowUnsandboxedReadOnlyBash: boolean): "readonly" | "full" {
	if (!allowUnsandboxedReadOnlyBash) return "readonly";
	const probe = createReadOnlySandbox();
	try {
		return probe.backend === "unavailable" ? "full" : "readonly";
	} finally {
		probe.dispose();
	}
}

export interface FreshContextCrossValidatorOptions {
	readonly cwd: string;
	readonly agentDir?: string;
	readonly resolveModel: () => Promise<{
		readonly model: Model<Api>;
		readonly apiKey?: string;
		readonly providerApiKeys?: Readonly<Record<string, string>>;
	}>;
	readonly getReadOnlyTools: () => readonly AgentTool[];
	readonly getThinkingLevel?: () => "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max";
	readonly allowUnsandboxedReadOnlyBash?: () => boolean;
	readonly extensionFactories?: readonly ExtensionFactory[];
	readonly extensionToolNames?: readonly string[];
}

export function createFreshContextCrossValidator(options: FreshContextCrossValidatorOptions): CrossValidatorRunner {
	return async (input, context) => {
		if (context.signal?.aborted) {
			return { verdict: "ERROR", output: "Cancelled." };
		}
		const resolved = await options.resolveModel();
		const readOnlyTools = filterReadOnlyVerifierTools(options.getReadOnlyTools());
		const verifierPermissionMode = resolveVerifierPermissionMode(options.allowUnsandboxedReadOnlyBash?.() === true);
		const readOnlyPermissionGate = createPermissionGate({
			controller: new PermissionController(verifierPermissionMode),
		});
		const verifierSession = await createAutoRAGPiSession({
			cwd: options.cwd,
			...(options.agentDir === undefined ? {} : { agentDir: options.agentDir }),
			persistSession: false,
			model: resolved.model,
			...(resolved.apiKey === undefined ? {} : { apiKey: resolved.apiKey }),
			...(resolved.providerApiKeys === undefined ? {} : { providerApiKeys: resolved.providerApiKeys }),
			getSystemPrompt: buildCrossValidatorSystemPrompt,
			builtinTools: CROSS_VALIDATOR_READONLY_BUILTINS,
			includeMcp: false,
			customTools: readOnlyTools,
			extensionFactories: [readOnlyPermissionGate, ...(options.extensionFactories ?? [])],
			extensionToolNames: [...(options.extensionToolNames ?? [])],
		});
		const onAbort = (): void => {
			void verifierSession.session.abort();
		};
		context.signal?.addEventListener("abort", onAbort, { once: true });
		try {
			const thinkingLevel = options.getThinkingLevel?.() ?? "high";
			verifierSession.session.setThinkingLevel(clampThinkingLevel(resolved.model, thinkingLevel));
			context.onUpdate?.("Running independent fresh-context cross-validation…");
			await verifierSession.session.prompt(buildCrossValidationTaskPrompt(input), { source: "extension" });
			const usage = aggregateVerifierUsage(verifierSession.session.messages);
			if (context.signal?.aborted) {
				return { verdict: "ERROR", output: "Cancelled.", ...(usage === undefined ? {} : { usage }) };
			}
			const rawOutput = extractLastAssistantText(verifierSession.session.messages);
			if (rawOutput === "") {
				return {
					verdict: "ERROR",
					output: "Cross-validator returned no response.",
					...(usage === undefined ? {} : { usage }),
				};
			}
			const clipped = clipOutput(rawOutput);
			return {
				verdict: extractCrossValidationVerdict(clipped),
				output: clipped,
				...(usage === undefined ? {} : { usage }),
			};
		} finally {
			context.signal?.removeEventListener("abort", onAbort);
			await verifierSession.dispose();
		}
	};
}

const crossValidateParameters = Type.Object({
	request: Type.String({
		minLength: 1,
		description: "The original user request or objective being satisfied.",
	}),
	proposal: Type.String({
		minLength: 1,
		description: "The exact proposed plan, file/database edits, diff, message, or draft output to cross-validate.",
	}),
	files: Type.Optional(
		Type.Array(Type.String({ minLength: 1 }), {
			description: "Absolute or workspace paths of source, precedent, or target files for the verifier to inspect.",
		}),
	),
	evidence: Type.Optional(
		Type.String({
			description: "Summary of primary sources, records, or checks already gathered.",
		}),
	),
});

type CrossValidateParams = Static<typeof crossValidateParameters>;

export function createCrossValidateTool(
	runner: CrossValidatorRunner,
	onVerdict?: (verdict: CrossValidationVerdict) => void,
): AgentTool<typeof crossValidateParameters, CrossValidationDetails> {
	return {
		name: CROSS_VALIDATE_TOOL_NAME,
		label: "Cross-Validate",
		description:
			"Hand a proposed mutation, database update, file edit, message, or final deliverable to an independent, fresh-context read-only verifier for cross-validation before committing or finalizing.",
		parameters: crossValidateParameters,
		async execute(_toolCallId: string, params: CrossValidateParams, signal, onUpdate) {
			if (signal?.aborted) {
				const details: CrossValidationDetails = { verdict: "ERROR", output: "Cancelled." };
				onVerdict?.("ERROR");
				return { content: [{ type: "text", text: "Cancelled." }], details };
			}
			try {
				const result = await runner(
					{
						request: params.request,
						proposal: params.proposal,
						...(params.files === undefined ? {} : { files: params.files }),
						...(params.evidence === undefined ? {} : { evidence: params.evidence }),
					},
					{
						...(signal === undefined ? {} : { signal }),
						onUpdate: (text) =>
							onUpdate?.({
								content: [{ type: "text", text }],
								details: { verdict: "REVISE", output: text },
							}),
					},
				);
				const output = clipOutput(result.output);
				onVerdict?.(result.verdict);
				return {
					content: [{ type: "text", text: output }],
					details: {
						verdict: result.verdict,
						output,
						...(result.usage === undefined ? {} : { usage: result.usage }),
					},
				};
			} catch (error) {
				const message = error instanceof Error ? error.message : String(error);
				const output = `VERDICT: ERROR\nCross-validator failed: ${message}`;
				onVerdict?.("ERROR");
				return {
					content: [{ type: "text", text: output }],
					details: { verdict: "ERROR", output },
				};
			}
		},
	};
}

export function createCrossValidatorSubagent(runner: CrossValidatorRunner): SubagentDefinition {
	return {
		name: CROSS_VALIDATOR_SUBAGENT_NAME,
		description:
			"Independent, fresh-context read-only cross-validator that audits proposed changes, database updates, deliverables, or answers against primary sources before committing.",
		guidance:
			"Pass the original user request, the exact proposed change or output, and relevant file paths in `files` before mutating files, updating databases, or finalizing deliverables.",
		mutatesFiles: false,
		async run(input, context) {
			const result = await runner(
				{
					request: input.task,
					proposal: input.task,
					files: input.files,
				},
				{
					signal: context.signal,
					onUpdate: context.onUpdate,
				},
			);
			return {
				output: result.output,
				changedFiles: [],
			};
		},
	};
}

function syncActiveCrossValidateTool(pi: ExtensionAPI, active: boolean): void {
	if (typeof pi.getActiveTools !== "function" || typeof pi.setActiveTools !== "function") return;
	const current = pi.getActiveTools();
	const hasTool = current.includes(CROSS_VALIDATE_TOOL_NAME);
	if (active && !hasTool) {
		pi.setActiveTools([...current, CROSS_VALIDATE_TOOL_NAME]);
	} else if (!active && hasTool) {
		pi.setActiveTools(current.filter((name) => name !== CROSS_VALIDATE_TOOL_NAME));
	}
}

export function describePreMutationGateAction(
	toolName: string,
	input: Readonly<Record<string, unknown>>,
	cwd: string,
	mutatingSubagents: ReadonlySet<string> = new Set(),
): string | undefined {
	if (toolName === "send_message") return "send_message";
	return describeReadOnlyBlock(toolName, input, cwd, new Set(), undefined, mutatingSubagents);
}

export interface UltraCarefulControlsOptions {
	readonly controller: UltraCarefulController;
	readonly runner: CrossValidatorRunner;
	readonly isActive?: () => boolean;
	readonly mutatingSubagents?: ReadonlySet<string>;
}

export function createUltraCarefulControls(options: UltraCarefulControlsOptions): ExtensionFactory {
	const { controller, runner } = options;
	const isActive = options.isActive ?? (() => controller.enabled);
	const mutatingSubagents = options.mutatingSubagents ?? new Set<string>();

	return (pi: ExtensionAPI) => {
		let boundUi: ExtensionContext["ui"] | undefined;
		let unsubscribeMode: (() => void) | undefined;
		let validatedThisTurn = false;
		let blocksThisTurn = 0;

		if (typeof pi.registerTool === "function") {
			pi.registerTool(
				toToolDefinition(
					createCrossValidateTool(runner, (verdict) => {
						if (verdict === "PASS" || verdict === "ERROR") {
							validatedThisTurn = true;
						}
					}),
				),
			);
		}

		const showStatus = (ui: ExtensionContext["ui"], enabled: boolean): void => {
			const label = ultraCarefulStatusLabel(enabled);
			ui.setStatus(
				ULTRACAREFUL_STATUS_KEY,
				label === undefined ? undefined : ui.theme?.fg ? ui.theme.fg("warning", label) : label,
			);
		};

		const bindUi = (ui: ExtensionContext["ui"]): void => {
			showStatus(ui, controller.enabled);
			if (boundUi === ui) return;
			unsubscribeMode?.();
			boundUi = ui;
			unsubscribeMode = controller.subscribe((enabled) => {
				showStatus(ui, enabled);
				syncActiveCrossValidateTool(pi, enabled || isActive());
			});
		};

		pi.on("session_start", (_event, ctx) => {
			if (ctx.hasUI) bindUi(ctx.ui);
			syncActiveCrossValidateTool(pi, isActive());
		});

		pi.on("session_shutdown", () => {
			unsubscribeMode?.();
			unsubscribeMode = undefined;
			boundUi = undefined;
		});

		pi.registerCommand(ULTRACAREFUL_COMMAND_NAME, {
			description: "Toggle ultracareful mode: fresh-context cross-validation before mutating or finalizing",
			getArgumentCompletions: (prefix) => {
				const normalized = prefix.trim().toLowerCase();
				const candidates = [
					{ value: "on", label: "on", description: "enable ultracareful fresh-context cross-validation" },
					{ value: "off", label: "off", description: "disable ultracareful mode" },
					{ value: "status", label: "status", description: "show current ultracareful state" },
				];
				const filtered = candidates.filter((item) => item.value.startsWith(normalized));
				return filtered.length > 0 ? filtered : null;
			},
			handler: async (args, ctx) => {
				const trimmed = args.trim().toLowerCase();
				if (trimmed === "status") {
					ctx.ui.notify(`Ultracareful mode: ${controller.enabled ? "on" : "off"}`, "info");
					return;
				}
				if (trimmed === "" || trimmed === "toggle") {
					const enabled = controller.toggle();
					syncActiveCrossValidateTool(pi, enabled || isActive());
					ctx.ui.notify(
						`Ultracareful mode: ${enabled ? "on (fresh-context cross-validation active)" : "off"}`,
						"info",
					);
					return;
				}
				const parsed = parseUltraCarefulSetting(trimmed);
				if (parsed === undefined) {
					ctx.ui.notify(
						`Unknown ultracareful setting "${args.trim()}". Use: on, off, toggle, or status.`,
						"warning",
					);
					return;
				}
				controller.set(parsed);
				syncActiveCrossValidateTool(pi, parsed || isActive());
				ctx.ui.notify(
					`Ultracareful mode: ${parsed ? "on (fresh-context cross-validation active)" : "off"}`,
					"info",
				);
			},
		});

		pi.on("before_agent_start", (event) => {
			validatedThisTurn = false;
			blocksThisTurn = 0;
			const active = isActive();
			syncActiveCrossValidateTool(pi, active);
			if (!active) return undefined;
			return {
				systemPrompt: `${event.systemPrompt}\n\n${buildUltraCarefulPromptAddendum()}`,
			};
		});

		pi.on("tool_call", (event, ctx) => {
			if (!isActive() || validatedThisTurn) return undefined;
			if (blocksThisTurn >= ULTRACAREFUL_MAX_PREMUTATION_BLOCKS_PER_TURN) return undefined;
			const input = event.input as Record<string, unknown>;
			const mutatingAction = describePreMutationGateAction(event.toolName, input, ctx.cwd, mutatingSubagents);
			if (mutatingAction === undefined) return undefined;
			blocksThisTurn += 1;
			return {
				block: true,
				reason: `Ultracareful mode requires calling \`${CROSS_VALIDATE_TOOL_NAME}\` with the user request, your exact proposed change, relevant file paths, and supporting evidence before executing ${mutatingAction}.`,
			};
		});
	};
}
