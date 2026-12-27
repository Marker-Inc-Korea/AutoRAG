import { InteractiveMode } from "@earendil-works/pi-coding-agent";
import { TuiAltScreen } from "@earendil-works/pi-tui";
import { AutoRAGAgent, type AutoRAGAgentOptions, type AutoRAGThinkingLevel } from "../../agent/agent.ts";
import { resolveInteractiveTuiMode } from "../../agent/pi-session.ts";
import { parseRouteMode, ROUTE_MODES, type RouteMode } from "../../agent/route-mode.ts";
import { warmFileeBinary } from "../../convert/index.ts";
import type { TerminalUi } from "../../tui/contract.ts";
import { createTerminalUi } from "../../tui/index.ts";
import { rewriteExitLine, splitSearchPaths } from "../../tui/startup.ts";
import {
	buildAgentOptions,
	resolveConfig,
	resolveQueryDecompositionModel,
	resolveSllmDecisionModel,
	resolveTuiAgentModel,
} from "../config.ts";
import { openCitationTarget } from "../open-target.ts";
import { renderError } from "../output.ts";
import { checkAutoRAGUpdate, renderAutoRAGUpdateNotice } from "../update-check.ts";
import { readPackageVersion } from "../version.ts";
import { resolveWhatsAppExtension } from "../whatsapp-extension.ts";
import type { CommandContext } from "./types.ts";

const THINKING_LEVELS: readonly AutoRAGThinkingLevel[] = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];

function parseThinkingFlags(flags: CommandContext["flags"]): AutoRAGAgentOptions["thinking"] | undefined {
	const parse = (value: string | boolean | undefined): AutoRAGThinkingLevel | undefined =>
		typeof value === "string" && THINKING_LEVELS.includes(value as AutoRAGThinkingLevel)
			? (value as AutoRAGThinkingLevel)
			: undefined;
	const fast = parse(flags["fast-thinking"]);
	const final = parse(flags["final-thinking"]);
	if (flags["fast-thinking"] !== undefined && fast === undefined) {
		throw new Error(`Invalid fast thinking level. Use one of: ${THINKING_LEVELS.join(", ")}.`);
	}
	if (flags["final-thinking"] !== undefined && final === undefined) {
		throw new Error(`Invalid final thinking level. Use one of: ${THINKING_LEVELS.join(", ")}.`);
	}
	if (fast === undefined && final === undefined) return undefined;
	return { ...(fast !== undefined ? { fast } : {}), ...(final !== undefined ? { final } : {}) };
}

function parseRouteModeFlag(flags: CommandContext["flags"]): RouteMode | undefined {
	if (flags.mode === undefined) return undefined;
	const mode = parseRouteMode(flags.mode);
	if (mode === undefined) {
		throw new Error(`Invalid route mode "${String(flags.mode)}". Use one of: ${ROUTE_MODES.join(", ")}.`);
	}
	return mode;
}

function withoutMissingFolders(options: AutoRAGAgentOptions): AutoRAGAgentOptions {
	const { available, missing } = splitSearchPaths(options.searchPaths);
	return missing.length === 0 ? options : { ...options, searchPaths: available, unavailableSearchPaths: missing };
}

interface TextOutput {
	write: (...args: never[]) => boolean;
}

export interface InteractiveOverrides {
	readonly refreshTitle: () => void;
	readonly sessionId: () => string;
	readonly output?: TextOutput;
}

type ShutdownOptions = { readonly fromSignal?: boolean };

export function overrideInteractiveMode(
	mode: object,
	{ refreshTitle, sessionId, output = process.stdout }: InteractiveOverrides,
): void {
	const target = mode as {
		shutdown?: (options?: ShutdownOptions) => Promise<void>;
		updateTerminalTitle?: () => void;
	};
	if (typeof target.updateTerminalTitle === "function") target.updateTerminalTitle = refreshTitle;
	const shutdown = target.shutdown;
	if (typeof shutdown !== "function") return;
	let rewriting = false;
	target.shutdown = async (options) => {
		if (rewriting || options?.fromSignal === true) return shutdown.call(mode, options);
		rewriting = true;
		const { write } = output as { write: (...args: unknown[]) => boolean };
		output.write = (...[chunk, ...rest]: unknown[]) =>
			write.call(output, typeof chunk === "string" ? rewriteExitLine(chunk, sessionId()) : chunk, ...rest);
		try {
			await shutdown.call(mode, options);
		} finally {
			output.write = write;
			rewriting = false;
		}
	};
}

export async function createTuiAgent(ctx: CommandContext): Promise<AutoRAGAgent> {
	const config = resolveConfig({
		flags: ctx.flags,
		cwd: ctx.cwd,
	});
	const options: AutoRAGAgentOptions = {
		...withoutMissingFolders(buildAgentOptions(config)),
		hostContext: { surface: "tui" },
	};
	options.updateNotice = async () =>
		renderAutoRAGUpdateNotice(await checkAutoRAGUpdate({ currentVersion: readPackageVersion() }));
	options.welcomeVersion = readPackageVersion();
	if (ctx.flags.telegram === true) options.telegram = true;
	if (ctx.flags.discord === true) options.discordRemote = true;
	const thinking = parseThinkingFlags(ctx.flags);
	if (thinking !== undefined) options.thinking = thinking;
	const routeMode = parseRouteModeFlag(ctx.flags);
	if (routeMode !== undefined) options.routeMode = routeMode;
	const resolved = await resolveTuiAgentModel(config);
	if (resolved !== undefined) {
		options.model = resolved.model;
		if (resolved.apiKey !== undefined) options.apiKey = resolved.apiKey;
		if (resolved.providerApiKeys !== undefined) options.providerApiKeys = resolved.providerApiKeys;
	}
	const whatsapp = await resolveWhatsAppExtension({ flags: ctx.flags, cwd: ctx.cwd });
	if (whatsapp !== undefined) {
		options.piExtensionPaths = whatsapp.paths;
		options.piExtensionFlags = whatsapp.flags;
	}
	const decompositionModel = await resolveQueryDecompositionModel(config);
	if (decompositionModel !== undefined) options.queryDecomposition = decompositionModel;
	const sllm = await resolveSllmDecisionModel(config);
	if (sllm !== undefined) options.jev = { ...options.jev, sllm };
	if (options.filee !== undefined) void warmFileeBinary(options.filee);
	return new AutoRAGAgent(options);
}

export async function runTui(ctx: CommandContext): Promise<number> {
	try {
		const agent = await createTuiAgent(ctx);
		const { resume } = ctx.flags;
		let ui: TerminalUi | undefined;
		const hosted = await agent.createPiInteractiveRuntime({
			terminal: (host) => {
				ui = createTerminalUi(host);
				return ui;
			},
			openTarget: openCitationTarget,
			...(typeof resume === "string" ? { sessionPath: await agent.interactiveSessionPath(resume) } : {}),
			...(ctx.flags.continue === true ? { continueRecent: true } : {}),
		});
		try {
			const interactive = new InteractiveMode(hosted.runtime, {
				verbose: ctx.debug,
				tuiMode: resolveInteractiveTuiMode(hosted.runtime.session.settingsManager),
			});
			overrideInteractiveMode(interactive, {
				sessionId: () => hosted.runtime.session.sessionId,
				refreshTitle: () => ui?.refreshTitle(),
			});
			interactive.showNewVersionNotification = () => undefined;
			interactive.showPackageUpdateNotification = () => undefined;
			const altScreen = TuiAltScreen.prototype as unknown as {
				handleSelectionMouseEvent(this: { openUrl?: (url: string) => void }, event: unknown): void;
			};
			const handleMouse = altScreen.handleSelectionMouseEvent;
			altScreen.handleSelectionMouseEvent = function (event) {
				this.openUrl = openCitationTarget;
				handleMouse.call(this, event);
			};
			await interactive.init();
			await interactive.run();
			return 0;
		} finally {
			await hosted.dispose().catch(() => undefined);
		}
	} catch (error) {
		ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
		return 1;
	}
}
