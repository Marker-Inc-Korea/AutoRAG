import { randomUUID } from "node:crypto";
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import {
	type FauxProviderRegistration,
	type FauxResponseStep,
	fauxAssistantMessage,
	fauxToolCall,
} from "@earendil-works/pi-ai";
import { registerFauxProvider } from "@earendil-works/pi-ai/compat";
import type { ExtensionAPI, ExtensionContext, ToolDefinition } from "@earendil-works/pi-coding-agent";
import type { JevBackend } from "jev-use";
import { Type } from "typebox";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { DECOMPOSE_QUESTION_ID, QUERY_ROUTE_QUESTION_ID } from "../../src/agent/query-routing.ts";
import {
	CROSS_VALIDATE_TOOL_NAME,
	CROSS_VALIDATOR_READONLY_BUILTINS,
	CROSS_VALIDATOR_SUBAGENT_NAME,
	type CrossValidationInput,
	type CrossValidationResult,
	createCrossValidateTool,
	createCrossValidatorSubagent,
	createFreshContextCrossValidator,
	createUltraCarefulControls,
	extractCrossValidationVerdict,
	filterReadOnlyVerifierTools,
	MAX_CROSS_VALIDATION_OUTPUT_CHARS,
	parseUltraCarefulSetting,
	parseUltraCarefulTrigger,
	resolveVerifierThinkingLevel,
	ULTRACAREFUL_COMMAND_NAME,
	ULTRACAREFUL_MAX_PREMUTATION_BLOCKS_PER_TURN,
	ULTRACAREFUL_STATUS_KEY,
	UltraCarefulController,
	ultraCarefulStatusLabel,
} from "../../src/agent/ultracareful.ts";
import { buildAgentOptions, ConfigError, resolveConfig } from "../../src/cli/config.ts";
import { baselineJev } from "../helpers/baseline-jev.ts";

type EventHandler = (event: Record<string, unknown>, ctx: ExtensionContext) => unknown;

interface CommandReg {
	handler: (args: string, ctx: ExtensionContext) => Promise<void>;
	getArgumentCompletions?: (prefix: string) => { value: string; label: string; description?: string }[] | null;
}

function dummyTool(name: string): AgentTool {
	return {
		name,
		label: name,
		description: name,
		parameters: Type.Object({}),
		async execute() {
			return { content: [{ type: "text", text: "ok" }], details: {} };
		},
	};
}

function declaredToolNames(messages: readonly unknown[]): string[] {
	const names = new Set<string>();
	for (const message of messages) {
		if (typeof message !== "object" || message === null || !("role" in message) || message.role !== "system") {
			continue;
		}
		const added = "toolsAdded" in message && Array.isArray(message.toolsAdded) ? message.toolsAdded : [];
		for (const tool of added) {
			if (typeof tool === "object" && tool !== null && "name" in tool && typeof tool.name === "string") {
				names.add(tool.name);
			}
		}
	}
	return [...names];
}

function createControlsHarness(
	options: { enabled?: boolean; verdicts?: CrossValidationResult[]; mutatingSubagents?: ReadonlySet<string> } = {},
) {
	const handlers = new Map<string, EventHandler[]>();
	const commands = new Map<string, CommandReg>();
	const registeredTools = new Map<string, ToolDefinition>();
	const controller = new UltraCarefulController(options.enabled ?? false);
	let activeTools = ["read", "bash", "write", "edit"];
	const calls: CrossValidationInput[] = [];
	const verdicts = [...(options.verdicts ?? [{ verdict: "PASS", output: "VERDICT: PASS\nVerified." }])];

	const pi = {
		on: (event: string, handler: EventHandler) => {
			handlers.set(event, [...(handlers.get(event) ?? []), handler]);
			return () => undefined;
		},
		registerCommand: (name: string, reg: CommandReg) => {
			commands.set(name, reg);
		},
		registerTool: (tool: ToolDefinition) => {
			registeredTools.set(tool.name, tool);
		},
		getActiveTools: () => [...activeTools],
		setActiveTools: (next: string[]) => {
			activeTools = [...next];
		},
	} as unknown as ExtensionAPI;

	const statuses: { key: string; text: string | undefined }[] = [];
	const notices: { message: string; level?: string }[] = [];
	const ctx = {
		cwd: "/tmp/workspace",
		hasUI: true,
		ui: {
			notify: (message: string, level?: string) => void notices.push({ message, level }),
			setStatus: (key: string, text: string | undefined) => void statuses.push({ key, text }),
			theme: { fg: (_color: string, text: string) => text },
		},
	} as unknown as ExtensionContext;

	createUltraCarefulControls({
		controller,
		mutatingSubagents: options.mutatingSubagents,
		runner: async (input) => {
			calls.push(input);
			return verdicts.shift() ?? { verdict: "PASS", output: "VERDICT: PASS\nOk." };
		},
	})(pi);

	const fire = (event: string, payload: Record<string, unknown> = {}) => {
		let last: unknown;
		for (const handler of handlers.get(event) ?? []) {
			last = handler(payload, ctx);
		}
		return last;
	};

	const runCommand = async (args: string) => {
		const cmd = commands.get(ULTRACAREFUL_COMMAND_NAME);
		if (cmd === undefined) throw new Error("ultracareful command was not registered");
		await cmd.handler(args, ctx);
	};

	const complete = (prefix: string) =>
		commands.get(ULTRACAREFUL_COMMAND_NAME)?.getArgumentCompletions?.(prefix) ?? null;

	const callCrossValidate = async (params: Record<string, unknown>) => {
		const tool = registeredTools.get(CROSS_VALIDATE_TOOL_NAME);
		if (tool === undefined) throw new Error("cross_validate tool was not registered");
		return tool.execute("cv-1", params as never, undefined, undefined, ctx as never);
	};

	return {
		controller,
		calls,
		statuses,
		notices,
		fire,
		runCommand,
		complete,
		callCrossValidate,
		getActiveTools: () => [...activeTools],
		hasTool: (name: string) => registeredTools.has(name),
	};
}

describe("ultracareful parsing and controller", () => {
	it("parses boolean and string settings and rejects unknown values", () => {
		expect(parseUltraCarefulSetting(true)).toBe(true);
		expect(parseUltraCarefulSetting(false)).toBe(false);
		expect(parseUltraCarefulSetting("1")).toBe(true);
		expect(parseUltraCarefulSetting("on")).toBe(true);
		expect(parseUltraCarefulSetting("YES")).toBe(true);
		expect(parseUltraCarefulSetting("enabled")).toBe(true);
		expect(parseUltraCarefulSetting("0")).toBe(false);
		expect(parseUltraCarefulSetting("off")).toBe(false);
		expect(parseUltraCarefulSetting("No")).toBe(false);
		expect(parseUltraCarefulSetting("disabled")).toBe(false);
		expect(parseUltraCarefulSetting("")).toBeUndefined();
		expect(parseUltraCarefulSetting("maybe")).toBeUndefined();
		expect(parseUltraCarefulSetting(123)).toBeUndefined();
	});

	it("detects leading and inline ultracareful triggers without substring false positives", () => {
		expect(parseUltraCarefulTrigger("ultracareful update the ledger")).toEqual({
			triggered: true,
			query: "update the ledger",
		});
		expect(parseUltraCarefulTrigger("ultracareful: verify entries")).toEqual({
			triggered: true,
			query: "verify entries",
		});
		expect(parseUltraCarefulTrigger("ULC: check records")).toEqual({
			triggered: true,
			query: "check records",
		});
		expect(parseUltraCarefulTrigger("[ultracareful] export summary")).toEqual({
			triggered: true,
			query: "export summary",
		});
		expect(parseUltraCarefulTrigger("Please be ultracareful with this migration")).toEqual({
			triggered: true,
			query: "Please be ultracareful with this migration",
		});
		expect(parseUltraCarefulTrigger("ultracareful")).toEqual({
			triggered: true,
			query: "ultracareful",
		});
		expect(parseUltraCarefulTrigger("ultrasonic sensor check")).toEqual({
			triggered: false,
			query: "ultrasonic sensor check",
		});
		expect(parseUltraCarefulTrigger("find culprit in faculty list")).toEqual({
			triggered: false,
			query: "find culprit in faculty list",
		});
		expect(parseUltraCarefulTrigger("   ")).toEqual({
			triggered: false,
			query: "",
		});
	});

	it("manages state transitions and subscriber notifications", () => {
		const controller = new UltraCarefulController();
		const events: boolean[] = [];
		const unsubscribe = controller.subscribe((enabled) => events.push(enabled));

		expect(controller.enabled).toBe(false);
		expect(ultraCarefulStatusLabel(false)).toBeUndefined();
		expect(ultraCarefulStatusLabel(true)).toBe("ultracareful: on");

		controller.set(false);
		expect(events).toEqual([]);

		controller.set(true);
		controller.set(true);
		expect(controller.enabled).toBe(true);
		expect(events).toEqual([true]);

		expect(controller.toggle()).toBe(false);
		expect(events).toEqual([true, false]);

		unsubscribe();
		controller.set(true);
		expect(events).toEqual([true, false]);
	});

	it("extracts PASS/REVISE/ERROR verdicts and filters mutating tools for the verifier", () => {
		expect(extractCrossValidationVerdict("VERDICT: PASS\nAll checks passed.")).toBe("PASS");
		expect(extractCrossValidationVerdict("**VERDICT: PASS**\nOk")).toBe("PASS");
		expect(extractCrossValidationVerdict("VERDICT: REVISE\nMissing row.")).toBe("REVISE");
		expect(extractCrossValidationVerdict("Looks mostly okay")).toBe("REVISE");
		expect(extractCrossValidationVerdict("   ")).toBe("ERROR");

		const filtered = filterReadOnlyVerifierTools([
			dummyTool("search_all_documents"),
			dummyTool("calculator"),
			dummyTool("web_search"),
			dummyTool("send_message"),
			dummyTool("manage_automations"),
			dummyTool("convert_files"),
			dummyTool("subagent"),
			dummyTool(CROSS_VALIDATE_TOOL_NAME),
		]);
		expect(filtered.map((tool) => tool.name)).toEqual(["search_all_documents", "calculator", "web_search"]);

		expect(resolveVerifierThinkingLevel("xhigh", "full")).toBe("high");
		expect(resolveVerifierThinkingLevel("max", "full")).toBe("high");
		expect(resolveVerifierThinkingLevel("medium", "full")).toBe("medium");
		expect(resolveVerifierThinkingLevel("xhigh", "delta")).toBe("medium");
		expect(resolveVerifierThinkingLevel("high", "delta")).toBe("medium");
		expect(resolveVerifierThinkingLevel("low", "delta")).toBe("low");
	});
});

describe("cross_validate tool and subagent wrapper", () => {
	it("passes structured fields including proposalFile and scope to runner, validates inputs, handles abort/errors, and clips oversized output", async () => {
		const seen: CrossValidationInput[] = [];
		const tool = createCrossValidateTool(async (input) => {
			seen.push(input);
			return { verdict: "PASS", output: "VERDICT: PASS\nMatches source." };
		});

		const missingBoth = await tool.execute("call-0", { request: "update config" });
		expect(missingBoth.details.verdict).toBe("ERROR");
		expect(seen).toHaveLength(0);

		const res = await tool.execute("call-1", {
			request: "update config",
			proposal: "set port=8080",
			files: ["/tmp/config.json"],
			evidence: "checked template",
		});
		const fileRes = await tool.execute("call-1b", {
			request: "update config",
			proposalFile: "/tmp/plan.md",
			scope: "delta",
		});
		expect(seen).toEqual([
			{
				request: "update config",
				proposal: "set port=8080",
				files: ["/tmp/config.json"],
				evidence: "checked template",
			},
			{
				request: "update config",
				proposalFile: "/tmp/plan.md",
				scope: "delta",
			},
		]);
		expect(res.details.verdict).toBe("PASS");
		expect(fileRes.details.verdict).toBe("PASS");

		const abort = new AbortController();
		abort.abort();
		const aborted = await tool.execute("call-2", { request: "r", proposal: "p" }, abort.signal);
		expect(aborted.details.verdict).toBe("ERROR");

		const failing = createCrossValidateTool(async () => {
			throw new Error("boom");
		});
		const failed = await failing.execute("call-3", { request: "r", proposal: "p" });
		expect(failed.details.verdict).toBe("ERROR");

		const verbose = createCrossValidateTool(async () => ({
			verdict: "REVISE",
			output: "x".repeat(MAX_CROSS_VALIDATION_OUTPUT_CHARS + 100),
		}));
		const clipped = await verbose.execute("call-4", { request: "r", proposal: "p" });
		expect(clipped.details.output.endsWith("…(output truncated)")).toBe(true);

		const subagent = createCrossValidatorSubagent(async () => ({
			verdict: "PASS",
			output: "VERDICT: PASS",
		}));
		expect(subagent.name).toBe(CROSS_VALIDATOR_SUBAGENT_NAME);
		expect(subagent.mutatesFiles).toBe(false);
		const subRes = await subagent.run({ task: "verify change", files: ["/tmp/a.txt"] }, {});
		expect(subRes.changedFiles).toEqual([]);
		expect(subRes.output).toBe("VERDICT: PASS");
	});
});

describe("createUltraCarefulControls extension", () => {
	it("registers /ultracareful, updates status pill, and toggles active cross_validate tool", async () => {
		const h = createControlsHarness();
		expect(h.hasTool(CROSS_VALIDATE_TOOL_NAME)).toBe(true);

		h.fire("session_start");
		expect(h.statuses.at(-1)).toEqual({ key: ULTRACAREFUL_STATUS_KEY, text: undefined });
		expect(h.getActiveTools()).not.toContain(CROSS_VALIDATE_TOOL_NAME);

		expect(h.complete("")?.map((item) => item.value)).toEqual(["on", "off", "status"]);
		expect(h.complete("st")?.map((item) => item.value)).toEqual(["status"]);
		expect(h.complete("zzz")).toBeNull();

		await h.runCommand("on");
		expect(h.controller.enabled).toBe(true);
		expect(h.statuses.at(-1)).toEqual({ key: ULTRACAREFUL_STATUS_KEY, text: "ultracareful: on" });
		expect(h.getActiveTools()).toContain(CROSS_VALIDATE_TOOL_NAME);

		await h.runCommand("status");
		expect(h.controller.enabled).toBe(true);

		await h.runCommand("bogus");
		expect(h.controller.enabled).toBe(true);
		expect(h.notices.at(-1)?.level).toBe("warning");

		await h.runCommand("");
		expect(h.controller.enabled).toBe(false);
		expect(h.statuses.at(-1)).toEqual({ key: ULTRACAREFUL_STATUS_KEY, text: undefined });
		expect(h.getActiveTools()).not.toContain(CROSS_VALIDATE_TOOL_NAME);

		h.fire("session_shutdown");
	});

	it("enforces pre-mutation cross_validate gate only when active and unlocks on PASS", async () => {
		const h = createControlsHarness({
			enabled: false,
			verdicts: [
				{ verdict: "REVISE", output: "VERDICT: REVISE\nFix field." },
				{ verdict: "PASS", output: "VERDICT: PASS\nApproved." },
			],
		});

		expect(h.fire("before_agent_start", { systemPrompt: "BASE" })).toBeUndefined();
		expect(h.fire("tool_call", { toolName: "write", input: { path: "out.txt" } })).toBeUndefined();

		h.controller.set(true);
		const injected = h.fire("before_agent_start", { systemPrompt: "BASE" }) as { systemPrompt: string };
		expect(injected.systemPrompt).toContain(CROSS_VALIDATE_TOOL_NAME);

		expect(h.fire("tool_call", { toolName: "read", input: { path: "in.txt" } })).toBeUndefined();
		expect(h.fire("tool_call", { toolName: "bash", input: { command: "ls" } })).toBeUndefined();

		const firstBlock = h.fire("tool_call", { toolName: "write", input: { path: "out.txt" } }) as {
			block?: boolean;
			reason?: string;
		};
		expect(firstBlock?.block).toBe(true);
		expect(firstBlock?.reason).toContain(CROSS_VALIDATE_TOOL_NAME);

		await h.callCrossValidate({ request: "write file", proposal: "draft v1" });
		const secondBlock = h.fire("tool_call", { toolName: "send_message", input: { channel: "mail" } }) as {
			block?: boolean;
		};
		expect(secondBlock?.block).toBe(true);

		await h.callCrossValidate({ request: "write file", proposal: "draft v2" });
		expect(h.fire("tool_call", { toolName: "write", input: { path: "out.txt" } })).toBeUndefined();
		expect(h.calls).toHaveLength(2);
	});

	it("caps pre-mutation gate blocks per turn so a session cannot deadlock", () => {
		const h = createControlsHarness({ enabled: true });
		h.fire("before_agent_start", { systemPrompt: "BASE" });
		for (let i = 0; i < ULTRACAREFUL_MAX_PREMUTATION_BLOCKS_PER_TURN; i += 1) {
			const res = h.fire("tool_call", { toolName: "write", input: { path: "out.txt" } }) as { block?: boolean };
			expect(res?.block).toBe(true);
		}
		expect(h.fire("tool_call", { toolName: "write", input: { path: "out.txt" } })).toBeUndefined();
	});
});

describe("fresh-context cross-validator and AutoRAGAgent integration", () => {
	let root: string;
	let docs: string;
	let registrations: FauxProviderRegistration[];

	beforeEach(() => {
		root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-ultracareful-")));
		docs = join(root, "docs");
		mkdirSync(docs, { recursive: true });
		writeFileSync(join(docs, "source.txt"), "Approved budget: 4200\n", "utf8");
		registrations = [];
	});

	afterEach(() => {
		for (const reg of registrations) reg.unregister();
		rmSync(root, { recursive: true, force: true });
	});

	function fauxModel(...steps: FauxResponseStep[]) {
		const reg = registerFauxProvider({ api: `faux-uc-${randomUUID()}`, models: [{ id: "uc-model" }] });
		reg.setResponses(steps);
		registrations.push(reg);
		return reg.getModel();
	}

	it("runs createFreshContextCrossValidator in an isolated read-only Pi session with no mutating tools", async () => {
		const verifierDeclared: string[][] = [];
		const verifierMessageCounts: number[] = [];
		const model = fauxModel((context) => {
			verifierDeclared.push(declaredToolNames(context.messages));
			verifierMessageCounts.push(context.messages.filter((m) => m.role === "user").length);
			return fauxAssistantMessage("VERDICT: PASS\nVerified against source.txt.", { stopReason: "stop" });
		});

		const runner = createFreshContextCrossValidator({
			cwd: root,
			agentDir: join(root, "agent"),
			resolveModel: async () => ({ model }),
			getReadOnlyTools: () => [dummyTool("calculator"), dummyTool("send_message"), dummyTool("subagent")],
		});

		const result = await runner(
			{
				request: "Check approved budget",
				proposal: "Report 4200",
				files: [join(docs, "source.txt")],
			},
			{},
		);

		expect(result.verdict).toBe("PASS");
		expect(verifierMessageCounts).toEqual([1]);
		expect(verifierDeclared[0]).toEqual(expect.arrayContaining([...CROSS_VALIDATOR_READONLY_BUILTINS, "calculator"]));
		expect(verifierDeclared[0]).not.toContain("write");
		expect(verifierDeclared[0]).not.toContain("edit");
		expect(verifierDeclared[0]).not.toContain("send_message");
		expect(verifierDeclared[0]).not.toContain("subagent");
		expect(verifierDeclared[0]).not.toContain(CROSS_VALIDATE_TOOL_NAME);
	});

	it("keeps cross_validate inactive when ultracareful is off and enforces it before writes when on", async () => {
		const declaredOff: string[][] = [];
		const modelOff = fauxModel((context) => {
			declaredOff.push(declaredToolNames(context.messages));
			return fauxAssistantMessage("plain answer", { stopReason: "stop" });
		});
		const plainAgent = new AutoRAGAgent({
			model: modelOff,
			searchPaths: [docs],
			workspacePath: join(root, "ws-off"),
			memoryPath: join(root, "mem-off.json"),
			minSync: { autoInstall: false },
			webSearch: false,
			jev: baselineJev(),
		});
		await plainAgent.searchDocuments("summarize docs", { routeOverride: "extra" });
		expect(declaredOff[0]).not.toContain(CROSS_VALIDATE_TOOL_NAME);

		const targetFile = join(root, "out.txt");
		const verifierInputs: CrossValidationInput[] = [];
		const declaredOn: string[][] = [];
		const modelOn = fauxModel(
			(context) => {
				declaredOn.push(declaredToolNames(context.messages));
				return fauxAssistantMessage([fauxToolCall("write", { path: targetFile, content: "budget=4200" })], {
					stopReason: "toolUse",
				});
			},
			fauxAssistantMessage(
				[
					fauxToolCall(CROSS_VALIDATE_TOOL_NAME, {
						request: "write budget",
						proposal: "write budget=4200 to out.txt",
						files: [join(docs, "source.txt")],
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage([fauxToolCall("write", { path: targetFile, content: "budget=4200" })], {
				stopReason: "toolUse",
			}),
			fauxAssistantMessage("Wrote out.txt after cross-validation.", { stopReason: "stop" }),
		);

		const carefulAgent = new AutoRAGAgent({
			model: modelOn,
			searchPaths: [docs],
			workspacePath: join(root, "ws-on"),
			memoryPath: join(root, "mem-on.json"),
			minSync: { autoInstall: false },
			webSearch: false,
			permissionMode: "full",
			ultracareful: true,
			jev: baselineJev(),
			crossValidatorRunner: async (input) => {
				verifierInputs.push(input);
				return { verdict: "PASS", output: "VERDICT: PASS\nMatches source.txt." };
			},
		});

		await carefulAgent.searchDocuments("write budget", { routeOverride: "extra" });
		expect(declaredOn[0]).toContain(CROSS_VALIDATE_TOOL_NAME);
		expect(verifierInputs).toHaveLength(1);
		expect(verifierInputs[0]?.files).toEqual([join(docs, "source.txt")]);
		expect(readFileSync(targetFile, "utf8")).toBe("budget=4200");
	});

	it("activates ultracareful for one turn via inline keyword without toggling the persistent controller", async () => {
		const declaredPerRun: string[][] = [];
		const model = fauxModel(
			(context) => {
				declaredPerRun.push(declaredToolNames(context.messages));
				return fauxAssistantMessage("turn 1 done", { stopReason: "stop" });
			},
			(context) => {
				declaredPerRun.push(declaredToolNames(context.messages));
				return fauxAssistantMessage("turn 2 done", { stopReason: "stop" });
			},
		);

		const agent = new AutoRAGAgent({
			model,
			searchPaths: [docs],
			workspacePath: join(root, "ws-trigger"),
			memoryPath: join(root, "mem-trigger.json"),
			minSync: { autoInstall: false },
			webSearch: false,
			jev: baselineJev(),
		});

		expect(agent.ultraCarefulControl.enabled).toBe(false);
		await agent.searchDocuments("ultracareful: check budget", { routeOverride: "extra" });
		expect(declaredPerRun[0]).toContain(CROSS_VALIDATE_TOOL_NAME);
		expect(agent.ultraCarefulControl.enabled).toBe(false);

		await agent.searchDocuments("check budget", { routeOverride: "extra" });
		expect(declaredPerRun[1]).not.toContain(CROSS_VALIDATE_TOOL_NAME);
	});

	it("forces the verification phase on local searches when ultracareful is enabled", async () => {
		const seenPrompts: number[] = [];
		const model = fauxModel(
			(context) => {
				seenPrompts.push(context.messages.length);
				return fauxAssistantMessage("fast answer", { stopReason: "stop" });
			},
			(context) => {
				seenPrompts.push(context.messages.length);
				return fauxAssistantMessage("verified final answer", { stopReason: "stop" });
			},
		);

		const skipFollowUpBackend: JevBackend = {
			name: "skip-followup",
			async judge(request) {
				return {
					answers: request.questions.map((question) => {
						if (question.id === QUERY_ROUTE_QUESTION_ID) {
							return { answer: "local", distribution: { local: 0.99, organize: 0.005, extra: 0.005 } };
						}
						if (question.id === DECOMPOSE_QUESTION_ID) {
							return { answer: 0.05 };
						}
						return { answer: 0.01 };
					}),
				};
			},
		};

		const agent = new AutoRAGAgent({
			model,
			searchPaths: [docs],
			workspacePath: join(root, "ws-local"),
			memoryPath: join(root, "mem-local.json"),
			minSync: { autoInstall: false },
			webSearch: false,
			parallelFastPhase: false,
			ultracareful: true,
			jev: { backend: skipFollowUpBackend },
		});

		const response = await agent.searchDocuments("what is the approved budget?");
		expect(seenPrompts).toHaveLength(2);
		expect(response.answer).toBe("verified final answer");
	});
});

describe("CLI config ultracareful resolution", () => {
	let dir: string;

	beforeEach(() => {
		dir = realpathSync(mkdtempSync(join(tmpdir(), "autorag-uc-cfg-")));
	});

	afterEach(() => {
		rmSync(dir, { recursive: true, force: true });
	});

	it("resolves flag > env > config file precedence and forwards to buildAgentOptions", () => {
		const configPath = join(dir, "config.json");
		writeFileSync(configPath, JSON.stringify({ searchPaths: [dir], workspacePath: dir, ultracareful: true }), "utf8");

		const fromFile = resolveConfig({ flags: { config: configPath }, env: {}, cwd: dir, readOnly: true });
		expect(fromFile.ultracareful).toBe(true);
		expect(buildAgentOptions(fromFile).ultracareful).toBe(true);

		const envOverridesFile = resolveConfig({
			flags: { config: configPath },
			env: { AUTORAG_ULTRACAREFUL: "0" },
			cwd: dir,
			readOnly: true,
		});
		expect(envOverridesFile.ultracareful).toBe(false);

		const flagOverridesEnv = resolveConfig({
			flags: { config: configPath, ultracareful: true },
			env: { AUTORAG_ULTRACAREFUL: "0" },
			cwd: dir,
			readOnly: true,
		});
		expect(flagOverridesEnv.ultracareful).toBe(true);
	});

	it("rejects invalid AUTORAG_ULTRACAREFUL env and non-boolean config field", () => {
		const configPath = join(dir, "config.json");
		writeFileSync(configPath, JSON.stringify({ searchPaths: [dir], workspacePath: dir }), "utf8");

		expect(() =>
			resolveConfig({
				flags: { config: configPath },
				env: { AUTORAG_ULTRACAREFUL: "sometimes" },
				cwd: dir,
				readOnly: true,
			}),
		).toThrow(ConfigError);

		writeFileSync(
			configPath,
			JSON.stringify({ searchPaths: [dir], workspacePath: dir, ultracareful: "yes" }),
			"utf8",
		);
		expect(() => resolveConfig({ flags: { config: configPath }, env: {}, cwd: dir, readOnly: true })).toThrow(
			ConfigError,
		);
	});
});
