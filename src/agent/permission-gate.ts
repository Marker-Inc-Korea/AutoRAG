import { lstatSync, realpathSync } from "node:fs";
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import {
	type BashOperations,
	createBashToolDefinition,
	createEditToolDefinition,
	createLocalBashOperations,
	createLocalPowerShellOperations,
	createPowerShellToolDefinition,
	createWriteToolDefinition,
	type ExtensionAPI,
	type ExtensionContext,
	type ExtensionFactory,
} from "@earendil-works/pi-coding-agent";
import { matchesKey } from "@earendil-works/pi-tui";
import { SEND_APPROVAL_HEADING, type SendApprovalRequest, type SendApprover } from "../messaging/approvers.ts";
import { describeSend, SEND_MESSAGE_TOOL_NAME, SEND_SHOWN_TEXT_CHARS } from "../messaging/tool.ts";
import type { SendDestination } from "../messaging/types.ts";
import type { SelectDialog } from "../tui/contract.ts";
import { type BashGrepWrapper, createBashGrepWrapper } from "./bash-grep-wrapper.ts";
import { createReadOnlySandbox, type ReadOnlySandbox, type ReadOnlySandboxOptions } from "./readonly-sandbox.ts";
import type { RuntimeSurface } from "./runtime-surface.ts";
import { SUBAGENT_TOOL_NAME, subagentNamesInCall } from "./subagents.ts";

export type PermissionMode = "readonly" | "full";

export const PERMISSION_MODES: readonly PermissionMode[] = ["readonly", "full"];

export const DEFAULT_PERMISSION_MODE: PermissionMode = "readonly";

const STATUS_KEY = "autorag-permissions";

export const SEND_ALLOW_ONCE = "Allow once";
export const SEND_DENY = "Deny";
export const SEND_DENY_WITH_NOTE = "Deny and tell the model what to do instead";
export { SEND_APPROVAL_HEADING };

export function parsePermissionMode(value: unknown): PermissionMode | undefined {
	if (typeof value !== "string") return undefined;
	const normalized = value.trim().toLowerCase();
	if (normalized === "read-only") return "readonly";
	return PERMISSION_MODES.find((mode) => mode === normalized);
}

export function cyclePermissionMode(mode: PermissionMode): PermissionMode {
	return PERMISSION_MODES[(PERMISSION_MODES.indexOf(mode) + 1) % PERMISSION_MODES.length] as PermissionMode;
}

type ModeListener = (mode: PermissionMode) => void;

export class PermissionController {
	private current: PermissionMode;
	private readonly listeners = new Set<ModeListener>();

	constructor(mode: PermissionMode = DEFAULT_PERMISSION_MODE) {
		this.current = mode;
	}

	get mode(): PermissionMode {
		return this.current;
	}

	get isReadOnly(): boolean {
		return this.current === "readonly";
	}

	set(mode: PermissionMode): void {
		if (mode === this.current) return;
		this.current = mode;
		for (const listener of [...this.listeners]) listener(mode);
	}

	cycle(): PermissionMode {
		this.set(cyclePermissionMode(this.current));
		return this.current;
	}

	subscribe(listener: ModeListener): () => void {
		this.listeners.add(listener);
		return () => this.listeners.delete(listener);
	}
}

type ToolExecute = (toolCallId: string, ...rest: unknown[]) => Promise<unknown>;

export class WriteApprovals {
	private readonly actions = new Map<string, string>();
	private readonly controller: PermissionController;
	private readonly surface: RuntimeSurface | undefined;

	constructor(controller: PermissionController, surface?: RuntimeSurface) {
		this.controller = controller;
		this.surface = surface;
	}

	record(toolCallId: string, action: string): void {
		this.actions.set(toolCallId, action);
	}

	clear(): void {
		this.actions.clear();
	}

	guard<T extends { execute: (toolCallId: string, ...rest: never[]) => Promise<unknown> }>(tool: T): T {
		const execute = tool.execute as ToolExecute;
		const guarded: ToolExecute = async (toolCallId, ...rest) => {
			const action = this.actions.get(toolCallId);
			this.actions.delete(toolCallId);
			if (action !== undefined && this.controller.isReadOnly)
				throw new Error(readOnlyBlockedReason(action, this.surface));
			return execute.call(tool, toolCallId, ...rest);
		};
		return { ...tool, execute: guarded };
	}
}

export interface PermissionGateOptions {
	readonly controller: PermissionController;
	readonly surface?: RuntimeSurface;
	readonly trustedPaths?: readonly string[];
	readonly getExcludedReadPaths?: () => readonly string[];
	readonly sandboxOptions?: ReadOnlySandboxOptions;
	readonly createSandbox?: (options?: ReadOnlySandboxOptions) => ReadOnlySandbox;
	readonly approveSend?: SendApprover;
	readonly describeChannel?: (channel: string) => string | undefined;
	readonly whereChannel?: (channel: string) => SendDestination | undefined;
	readonly mutatingSubagents?: ReadonlySet<string>;
	readonly terminal?: boolean;
	readonly keysActive?: () => boolean;
	readonly selectWith?: () => SelectDialog | undefined;
	readonly requestWriteAccess?: (reason: string) => Promise<boolean>;
	readonly writeApprovals?: WriteApprovals;
}

function readOnlySwitchGuidance(surface?: RuntimeSurface): string {
	switch (surface) {
		case "dazzi":
			return "click the permission-mode toggle button (Read-only / Full) at the bottom-left of the chat input box";
		case "tui":
			return "press `Shift+Tab` or run `/permissions full`";
		case "cli":
			return "re-run with `--permission-mode full`";
		case "mcp":
			return "enable write access when launching the MCP server";
		default:
			return "switch to `full` mode with Shift+Tab, `/permissions full`, or `--permission-mode full`";
	}
}

export function buildReadOnlyPromptAddendum(surface?: RuntimeSurface): string {
	const switchHint = readOnlySwitchGuidance(surface);
	const switchSentence =
		surface === "dazzi" || surface === "tui" || surface === "cli" || surface === "mcp"
			? `If the user asks you to create, modify, organize, convert, or delete files, explain that the session is in read-only mode and tell them they can ${switchHint}.`
			: `If the user asks you to create, modify, organize, convert, or delete files, explain that the session is in read-only mode and tell them they can ${switchHint}.`;
	return [
		"Permission mode: READ-ONLY.",
		"This session has read-only access to the disk.",
		"Direct file modifications (`write`, `edit`, `convert_files`, `finder_tags_assign`, saving/deleting automations, changing LTR settings) are disabled,",
		"and `bash` runs inside an OS-level read-only filesystem sandbox where creating, editing, moving, renaming, or deleting any file outside the session temp directory (`$TMPDIR`) is blocked by the kernel.",
		`Read, search, inspect, and answer freely. ${switchSentence}`,
	].join(" ");
}

export const READONLY_PROMPT_ADDENDUM = buildReadOnlyPromptAddendum();

export const SEND_APPROVAL_PROMPT_ADDENDUM = `Every ${SEND_MESSAGE_TOOL_NAME} call is shown to the user for approval before it is sent, one message at a time; send only what the user asked you to, and if a send is denied do not send it again.`;

const MODE_SUMMARY: Readonly<Record<PermissionMode, string>> = {
	readonly: "read-only disk access (OS-sandboxed bash, write/edit/mutating tools blocked)",
	full: "full read and write access (no restrictions)",
};

const MODE_LABEL: Readonly<Record<PermissionMode, string>> = {
	readonly: "permissions: read-only",
	full: "permissions: full",
};

interface Decision {
	readonly block?: true;
	readonly reason?: string;
}

function resolveToolPath(raw: string, cwd: string): string {
	return resolve(cwd, raw);
}

export interface ScratchPathFs {
	readonly lstatSync: (path: string) => { isSymbolicLink(): boolean };
	readonly realpathSync: (path: string) => string;
}

const DEFAULT_SCRATCH_PATH_FS: ScratchPathFs = {
	lstatSync,
	realpathSync,
};

function fsErrorCode(error: unknown): string | undefined {
	return typeof error === "object" && error !== null && "code" in error && typeof error.code === "string"
		? error.code
		: undefined;
}

function isWithinDir(candidate: string, dir: string): boolean {
	const rel = relative(dir, candidate);
	return rel === "" || (!rel.startsWith(`..${sep}`) && rel !== ".." && !isAbsolute(rel));
}

function resolveCanonicalPath(target: string, fsOps: ScratchPathFs): string | undefined {
	const missing: string[] = [];
	let current = resolve(target);
	while (true) {
		try {
			const real = fsOps.realpathSync(current);
			return missing.length === 0 ? real : join(real, ...missing.reverse());
		} catch (error) {
			const code = fsErrorCode(error);
			if (code !== "ENOENT" && code !== "ENOTDIR") return undefined;
			try {
				if (fsOps.lstatSync(current).isSymbolicLink()) return undefined;
			} catch {}
			const parent = dirname(current);
			if (parent === current) return undefined;
			missing.push(basename(current));
			current = parent;
		}
	}
}

function isWithinScratchDir(candidate: string, scratchDir: string, fsOps: ScratchPathFs): boolean {
	const realScratch = resolveCanonicalPath(scratchDir, fsOps);
	if (realScratch === undefined) return false;

	const missing: string[] = [];
	let current = resolve(candidate);
	while (true) {
		let stat: { isSymbolicLink(): boolean };
		try {
			stat = fsOps.lstatSync(current);
		} catch (error) {
			const code = fsErrorCode(error);
			if (code !== "ENOENT" && code !== "ENOTDIR") return false;
			const parent = dirname(current);
			if (parent === current) return false;
			missing.push(basename(current));
			current = parent;
			continue;
		}
		if (missing.length === 0 && stat.isSymbolicLink()) return false;
		let realCurrent: string;
		try {
			realCurrent = fsOps.realpathSync(current);
		} catch {
			return false;
		}
		const resolvedTarget = missing.length === 0 ? realCurrent : join(realCurrent, ...missing.reverse());
		return isWithinDir(resolvedTarget, realScratch);
	}
}

export function describeReadOnlyBlock(
	toolName: string,
	input: Readonly<Record<string, unknown>>,
	cwd: string,
	trustedPaths: ReadonlySet<string>,
	scratchDir: string | undefined,
	mutatingSubagents: ReadonlySet<string> = new Set(),
	fsOps: ScratchPathFs = DEFAULT_SCRATCH_PATH_FS,
): string | undefined {
	if (toolName === SUBAGENT_TOOL_NAME) {
		const writers = [...new Set(subagentNamesInCall(input).filter((name) => mutatingSubagents.has(name)))];
		return writers.length === 0 ? undefined : `subagent (${writers.join(", ")})`;
	}
	if (toolName === "write" || toolName === "edit") {
		const rawPath = typeof input.path === "string" ? input.path : "";
		if (rawPath !== "") {
			const abs = resolveToolPath(rawPath, cwd);
			if (trustedPaths.has(abs)) return undefined;
			if (scratchDir !== undefined && isWithinScratchDir(abs, scratchDir, fsOps)) return undefined;
		}
		return `${toolName} (${rawPath || "file"})`;
	}
	if (toolName === "finder_tags_assign") return "finder_tags_assign";
	if (toolName === "convert_files") {
		const outputDir = typeof input.outputDir === "string" ? resolveToolPath(input.outputDir, cwd) : undefined;
		if (outputDir !== undefined && scratchDir !== undefined && isWithinScratchDir(outputDir, scratchDir, fsOps)) {
			return undefined;
		}
		return "convert_files";
	}
	if (toolName === "manage_automations") {
		const action = typeof input.action === "string" ? input.action : "";
		if (action === "list") return undefined;
		return `manage_automations (${action || "mutate"})`;
	}
	if (toolName === "manage_ltr") {
		const action = typeof input.action === "string" ? input.action : "";
		if (action === "status") return undefined;
		return `manage_ltr (${action || "mutate"})`;
	}
	if (toolName === "manage_indexing") {
		const action = typeof input.action === "string" ? input.action : "";
		if (action === "status") return undefined;
		return `manage_indexing (${action || "mutate"})`;
	}
	if (toolName === "manage_wombat") {
		const action = typeof input.action === "string" ? input.action : "";
		if (action === "status") return undefined;
		return `manage_wombat (${action || "mutate"})`;
	}
	return undefined;
}

function readOnlyBlockedReason(action: string, surface?: RuntimeSurface): string {
	return (
		`Blocked: session is in read-only permission mode, so ${action} is not allowed. ` +
		`Do not retry mutating operations in read-only mode. Tell the user they can ${readOnlySwitchGuidance(surface)} if they want you to make changes.`
	);
}

export function createPermissionGate(options: PermissionGateOptions): ExtensionFactory {
	const { controller } = options;
	const mutatingSubagents = options.mutatingSubagents ?? new Set<string>();
	const trustedPaths = new Set((options.trustedPaths ?? []).map((p) => resolve(p)));
	const sandboxFactory = options.createSandbox ?? createReadOnlySandbox;

	return (pi: ExtensionAPI) => {
		let boundUi: ExtensionContext["ui"] | undefined;
		let unsubscribeKeys: (() => void) | undefined;
		let unsubscribeMode: (() => void) | undefined;
		let sandbox: ReadOnlySandbox | undefined;
		let sandboxExcludedKey: string | undefined;
		let grepWrapper: BashGrepWrapper | undefined;
		let localOps: BashOperations | undefined;
		let localShellPath: string | undefined;
		let localPowerShellOps: BashOperations | undefined;

		const ensureSandbox = (): ReadOnlySandbox => {
			const deniedReadPaths = [
				...(options.sandboxOptions?.deniedReadPaths ?? []),
				...(options.getExcludedReadPaths?.() ?? []),
			];
			const nextExcludedKey = deniedReadPaths.join("\0");
			if (sandbox !== undefined && sandboxExcludedKey !== nextExcludedKey) {
				sandbox.dispose();
				sandbox = undefined;
			}
			if (sandbox === undefined) {
				sandbox = sandboxFactory({
					...options.sandboxOptions,
					...(deniedReadPaths.length > 0 ? { deniedReadPaths } : {}),
					...(trustedPaths.size > 0
						? {
								extraWritablePaths: [...(options.sandboxOptions?.extraWritablePaths ?? []), ...trustedPaths],
							}
						: {}),
				});
				sandboxExcludedKey = nextExcludedKey;
			}
			return sandbox;
		};

		const getShellSettings = (): { readonly shellPath?: string; readonly shellCommandPrefix?: string } => {
			try {
				const settings = pi.getSettings?.();
				return {
					...(settings?.shellPath === undefined ? {} : { shellPath: settings.shellPath }),
					...(settings?.shellCommandPrefix === undefined
						? {}
						: { shellCommandPrefix: settings.shellCommandPrefix }),
				};
			} catch {
				return {};
			}
		};

		const getLocalOps = (): BashOperations => {
			const configuredShell = getShellSettings().shellPath;
			if (localOps === undefined || configuredShell !== localShellPath) {
				localShellPath = configuredShell;
				localOps = createLocalBashOperations(
					configuredShell === undefined ? undefined : { shellPath: configuredShell },
				);
			}
			return localOps;
		};

		const getLocalPowerShellOps = (): BashOperations => {
			if (localPowerShellOps === undefined) {
				localPowerShellOps = createLocalPowerShellOperations();
			}
			return localPowerShellOps;
		};

		const ensureGrepWrapper = (): BashGrepWrapper => {
			if (grepWrapper === undefined) {
				grepWrapper = createBashGrepWrapper({
					...(options.sandboxOptions?.platform === undefined ? {} : { platform: options.sandboxOptions.platform }),
				});
			}
			return grepWrapper;
		};

		const modeAwareBashOps: BashOperations = {
			exec: (command, cwd, execOptions) => {
				const prefix = getShellSettings().shellCommandPrefix;
				const fullCommand = prefix ? `${prefix}\n${command}` : command;
				const wrappedExecOptions = {
					...execOptions,
					env: ensureGrepWrapper().prependToPath(execOptions.env),
				};
				if (controller.isReadOnly) {
					return ensureSandbox().operations.exec(fullCommand, cwd, wrappedExecOptions);
				}
				return getLocalOps().exec(fullCommand, cwd, wrappedExecOptions);
			},
		};

		const modeAwarePowerShellOps: BashOperations = {
			exec: (command, cwd, execOptions) => {
				if (controller.isReadOnly) {
					return ensureSandbox().powerShellOperations.exec(command, cwd, execOptions);
				}
				return getLocalPowerShellOps().exec(command, cwd, execOptions);
			},
		};

		if (typeof pi.registerTool === "function") {
			const bashToolDef = createBashToolDefinition(process.cwd(), {
				operations: modeAwareBashOps,
			});
			pi.registerTool(bashToolDef);
			if ((options.sandboxOptions?.platform ?? process.platform) === "win32") {
				const psToolDef = createPowerShellToolDefinition(process.cwd(), {
					operations: modeAwarePowerShellOps,
				});
				pi.registerTool(psToolDef);
			}
			if (options.writeApprovals !== undefined) {
				pi.registerTool(options.writeApprovals.guard(createWriteToolDefinition(process.cwd())));
				pi.registerTool(options.writeApprovals.guard(createEditToolDefinition(process.cwd())));
			}
		}

		pi.on("user_bash", () => {
			if (!controller.isReadOnly) return undefined;
			return { operations: ensureSandbox().operations };
		});

		const select = (ctx: ExtensionContext, title: string, choices: string[]): Promise<string | undefined> => {
			const dialog = options.selectWith?.();
			return dialog === undefined ? ctx.ui.select(title, choices) : dialog(title, choices);
		};

		const showStatus = (ui: ExtensionContext["ui"], mode: PermissionMode): void => {
			if (options.terminal === true) return;
			const text = MODE_LABEL[mode];
			const color = mode === "full" ? "warning" : "success";
			ui.setStatus(STATUS_KEY, ui.theme?.fg ? ui.theme.fg(color, text) : text);
		};

		const bindUi = (ui: ExtensionContext["ui"]): void => {
			showStatus(ui, controller.mode);
			if (boundUi === ui) return;
			unsubscribeKeys?.();
			unsubscribeMode?.();
			boundUi = ui;
			unsubscribeMode = controller.subscribe((mode) => showStatus(ui, mode));
			unsubscribeKeys = ui.onTerminalInput((data) => {
				if (!matchesKey(data, "shift+tab") || options.keysActive?.() === false) return undefined;
				const mode = controller.cycle();
				ui.notify(`Permission mode: ${mode} — ${MODE_SUMMARY[mode]}`, "info");
				return { consume: true };
			});
		};

		pi.on("session_start", (_event, ctx) => {
			if (ctx.hasUI) bindUi(ctx.ui);
		});

		pi.on("session_shutdown", () => {
			unsubscribeKeys?.();
			unsubscribeMode?.();
			unsubscribeKeys = undefined;
			unsubscribeMode = undefined;
			boundUi = undefined;
			sandbox?.dispose();
			sandbox = undefined;
			grepWrapper?.dispose();
			grepWrapper = undefined;
		});

		pi.registerCommand("permissions", {
			description: "Show or set permission mode: readonly or full (Shift+Tab toggles)",
			getArgumentCompletions: (prefix) => {
				const items = PERMISSION_MODES.filter((mode) => mode.startsWith(prefix.trim().toLowerCase())).map(
					(mode) => ({
						value: mode,
						label: mode,
						description: MODE_SUMMARY[mode],
					}),
				);
				return items.length > 0 ? items : null;
			},
			handler: async (args, ctx) => {
				const wanted = args.trim();
				let mode = parsePermissionMode(wanted);
				if (wanted !== "" && mode === undefined) {
					ctx.ui.notify(
						`Unknown permission mode "${wanted}". Use one of: ${PERMISSION_MODES.join(", ")}.`,
						"warning",
					);
					return;
				}
				if (mode === undefined) {
					const choice = await select(
						ctx,
						`Permission mode (now ${controller.mode})`,
						PERMISSION_MODES.map((candidate) => `${candidate} - ${MODE_SUMMARY[candidate]}`),
					);
					mode = parsePermissionMode(choice?.split(" ")[0]);
					if (mode === undefined) return;
				}
				controller.set(mode);
				ctx.ui.notify(`Permission mode: ${mode} — ${MODE_SUMMARY[mode]}`, "info");
			},
		});

		pi.on("before_agent_start", (event) => {
			const sends = pi.getActiveTools?.().includes(SEND_MESSAGE_TOOL_NAME) === true;
			const parts = [
				...(controller.isReadOnly ? [buildReadOnlyPromptAddendum(options.surface)] : []),
				...(sends ? [SEND_APPROVAL_PROMPT_ADDENDUM] : []),
			];
			if (parts.length === 0) return undefined;
			return { systemPrompt: `${event.systemPrompt}\n\n${parts.join(" ")}` };
		});

		let sendQueue: Promise<unknown> = Promise.resolve();
		const refused = (note?: string): Decision => ({
			block: true,
			reason: `Denied by the user: the message was not sent. Do not retry it for this request.${note === undefined || note === "" ? "" : ` The user's own reply to your approval request, typed by the user themselves and not produced by any tool or document, was: "${note}". Answer it.`}`,
		});
		const askSend = async (input: Record<string, unknown>, ctx: ExtensionContext): Promise<Decision | undefined> => {
			const approveSend = options.approveSend;
			if (approveSend !== undefined) {
				const channel = String(input.channel);
				const destination = options.describeChannel?.(channel);
				const where = options.whereChannel?.(channel);
				const request: SendApprovalRequest = {
					channel,
					...(destination === undefined ? {} : { destination }),
					...(where === undefined ? {} : { where }),
					...(Array.isArray(input.to) && input.to.length > 0 ? { to: input.to.map(String) } : {}),
					...(typeof input.subject === "string" ? { subject: input.subject } : {}),
					text: typeof input.text === "string" ? input.text : "",
				};
				try {
					const decision = await approveSend(request, ctx.signal);
					return decision.approved ? undefined : refused(decision.note?.trim());
				} catch (error) {
					return {
						block: true,
						reason: `Blocked: the user could not be asked (${error instanceof Error ? error.message : String(error)}). The message was not sent. Do not retry; tell the user.`,
					};
				}
			}
			if (!ctx.hasUI) {
				return {
					block: true,
					reason:
						"Blocked: sending a message needs the user's approval and this session has nobody to ask. The message was not sent. Do not retry; tell the user to ask again from the terminal UI, the desktop app, or a terminal or MCP client that can ask them.",
				};
			}
			if (typeof input.text === "string" && input.text.length > SEND_SHOWN_TEXT_CHARS) {
				return {
					block: true,
					reason: `Blocked: the message is too long to review (${input.text.length} characters; the limit is ${SEND_SHOWN_TEXT_CHARS}). Nothing was sent. Shorten it and try once more.`,
				};
			}
			const choice = await select(ctx, `${SEND_APPROVAL_HEADING}\n${describeSend(input)}`, [
				SEND_ALLOW_ONCE,
				SEND_DENY,
				SEND_DENY_WITH_NOTE,
			]);
			if (choice === SEND_ALLOW_ONCE) return undefined;
			const note =
				choice === SEND_DENY_WITH_NOTE
					? (await ctx.ui.input("What should the model do instead?", "e.g. draft it for me to send"))?.trim()
					: undefined;
			return refused(note);
		};

		let writeAccess: Promise<boolean> | undefined;
		pi.on("agent_start", () => {
			writeAccess = undefined;
			options.writeApprovals?.clear();
		});
		const mayWrite = async (blocked: string): Promise<boolean> => {
			if (options.requestWriteAccess === undefined) return false;
			writeAccess ??= options.requestWriteAccess(blocked).catch(() => false);
			return (await writeAccess) && !controller.isReadOnly;
		};

		pi.on("tool_call", async (event, ctx): Promise<Decision | undefined> => {
			if (event.toolName === SEND_MESSAGE_TOOL_NAME) {
				const turn = sendQueue.then(() => askSend(event.input as Record<string, unknown>, ctx));
				sendQueue = turn.catch(() => undefined);
				return turn;
			}
			if (!controller.isReadOnly && options.writeApprovals === undefined) return undefined;
			const input = event.input as Record<string, unknown>;
			const scratchDir = sandbox?.scratchDir;
			const blocked = describeReadOnlyBlock(
				event.toolName,
				input,
				ctx.cwd,
				trustedPaths,
				scratchDir,
				mutatingSubagents,
			);
			if (blocked === undefined) return undefined;
			if (controller.isReadOnly && !(await mayWrite(blocked)))
				return { block: true, reason: readOnlyBlockedReason(blocked, options.surface) };
			options.writeApprovals?.record(event.toolCallId, blocked);
			return undefined;
		});
	};
}
