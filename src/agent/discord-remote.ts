import { createRequire } from "node:module";
import type { ExtensionAPI, ExtensionCommandContext, ExtensionFactory } from "@earendil-works/pi-coding-agent";
import type { REST as DiscordRest } from "discord.js";
import type { Revision } from "./answer-revision.ts";
import { REVISE_ANSWER_TOOL_NAME, type ReviseAnswerDetails } from "./revise-answer-tool.ts";

interface DiscordRemoteDeps {
	readonly REST: typeof import("discord.js").REST;
	readonly Routes: typeof import("discord.js").Routes;
	readonly installDiscordRemote: (pi: ExtensionAPI) => void;
	readonly loadConfig: () => Promise<{ readonly token: string } | null>;
	readonly splitMessage: (text: string) => readonly string[];
}

let cachedDiscordRemoteDeps: DiscordRemoteDeps | undefined;

function loadDiscordRemoteDeps(): DiscordRemoteDeps {
	if (cachedDiscordRemoteDeps === undefined) {
		const req = createRequire(import.meta.url);
		const discord = req("discord.js") as typeof import("discord.js");
		const remoteMod = req("pi-discord-remote") as
			| { readonly default?: (pi: ExtensionAPI) => void }
			| ((pi: ExtensionAPI) => void);
		const installDiscordRemote = typeof remoteMod === "function" ? remoteMod : remoteMod.default;
		if (typeof installDiscordRemote !== "function") {
			throw new Error("pi-discord-remote default export is unavailable");
		}
		const { loadConfig } = req("pi-discord-remote/dist/config.js") as {
			readonly loadConfig: () => Promise<{ readonly token: string } | null>;
		};
		const { splitMessage } = req("pi-discord-remote/dist/helpers.js") as {
			readonly splitMessage: (text: string) => readonly string[];
		};
		cachedDiscordRemoteDeps = {
			REST: discord.REST,
			Routes: discord.Routes,
			installDiscordRemote,
			loadConfig,
			splitMessage,
		};
	}
	return cachedDiscordRemoteDeps;
}

export const DISCORD_REMOTE_TOOL_NAMES = ["discord_ask_user_question", "discord_send_image"] as const;

const DISCORD_COMMAND = "pi-discord-remote";

export interface DiscordRemoteHooks {
	readonly submit: (text: string, pi: ExtensionAPI) => void;
	readonly onRunSettled: (callback: () => void) => void;
	readonly isRunning: () => boolean;
}

type Handler = (event: unknown, ctx: unknown) => unknown;
type AgentEndHandler = Handler;

const CHANNEL_ID_HINT = /Active Discord session channel ID: (\d+)/;
type CommandHandler = (args: string, ctx: ExtensionCommandContext) => Promise<void>;

export function createDiscordRemoteExtension(hooks: DiscordRemoteHooks): ExtensionFactory {
	return (pi) => {
		const { REST, Routes, installDiscordRemote, loadConfig, splitMessage } = loadDiscordRemoteDeps();
		let command: CommandHandler | undefined;
		let heldAgentEnd: (() => unknown) | undefined;
		let channelId: string | undefined;
		let discordRun = false;
		let phaseTexts: string[] = [];
		let rest: DiscordRest | undefined;
		const postEarlierPhase = async (text: string, notify: (message: string) => void): Promise<void> => {
			try {
				const config = await loadConfig();
				if (config === null || channelId === undefined) return;
				rest ??= new REST({ version: "10" }).setToken(config.token);
				for (const chunk of splitMessage(text)) {
					await rest.post(Routes.channelMessages(channelId), { body: { content: chunk } });
				}
			} catch (error) {
				notify(`Discord remote: could not post the fast answer: ${error instanceof Error ? error.message : error}`);
			}
		};
		const guarded = new Proxy(pi, {
			get(target, property) {
				if (property === "sendUserMessage") {
					return (content: unknown) => {
						discordRun = true;
						phaseTexts = [];
						hooks.submit(typeof content === "string" ? content : textOfContent(content), target);
					};
				}
				if (property === "registerCommand") {
					return (name: string, options: { handler: CommandHandler }) => {
						if (name === DISCORD_COMMAND) command = options.handler;
						return target.registerCommand(name, options as never);
					};
				}
				if (property === "on") {
					return (event: string, handler: AgentEndHandler) => {
						const on = target.on as unknown as (e: string, h: AgentEndHandler) => unknown;
						if (event === "before_agent_start") {
							return on.call(target, event, async (hint: unknown, ctx: unknown) => {
								const result = await handler(hint, ctx);
								const match = CHANNEL_ID_HINT.exec(
									(result as { systemPrompt?: string } | undefined)?.systemPrompt ?? "",
								);
								if (match?.[1] !== undefined) channelId = match[1];
								return result;
							});
						}
						if (event !== "agent_end") return on.call(target, event, handler);
						return on.call(target, "agent_end", (agentEnd: unknown, ctx: unknown) => {
							if (!hooks.isRunning()) return handler(agentEnd, ctx);
							const first = heldAgentEnd === undefined;
							heldAgentEnd = () => handler(agentEnd, ctx);
							if (first) {
								hooks.onRunSettled(() => {
									const run = heldAgentEnd;
									heldAgentEnd = undefined;
									discordRun = false;
									void run?.();
								});
							}
							return undefined;
						});
					};
				}
				const value = Reflect.get(target, property);
				return typeof value === "function" ? value.bind(target) : value;
			},
		});
		installDiscordRemote(guarded);
		pi.on("message_end", (event) => {
			const message = event.message as { role?: string; content?: { type: string; text?: string }[] };
			if (!discordRun || message.role !== "assistant") return;
			const text = (message.content ?? []).map((part) => (part.type === "text" ? (part.text ?? "") : "")).join("");
			if (text.trim() !== "") phaseTexts.push(text);
		});
		pi.on("tool_execution_end", async (event, ctx) => {
			if (!discordRun || event.toolName !== REVISE_ANSWER_TOOL_NAME || event.isError) return;
			const details: ReviseAnswerDetails | undefined = event.result?.details;
			if (details?.revision === undefined) return;
			await postEarlierPhase(formatRevisionForDiscord(details.revision), (message) =>
				ctx.ui.notify(message, "warning"),
			);
		});
		pi.on("agent_start", async (_event, ctx) => {
			if (!discordRun || phaseTexts.length === 0) return;
			const text = phaseTexts.join("\n\n").trim();
			phaseTexts = [];
			await postEarlierPhase(text, (message) => ctx.ui.notify(message, "warning"));
		});
		pi.on("session_start", async (event, ctx) => {
			if (event.reason === "reload" || command === undefined) return;
			await command("start", ctx as unknown as ExtensionCommandContext);
		});
	};
}

function formatRevisionForDiscord(revision: Revision): string {
	const subject = revision.claimId === undefined ? "" : ` ${revision.claimId}`;
	if (revision.op === "confirm") return `✓ Checked${subject} — ${revision.reason}`;
	const headline = { replace: "Corrected", retract: "Retracted", add: "Added" }[revision.op];
	const each = (text: string, mark: string): string[] =>
		text
			.split("\n")
			.filter((line) => line.trim() !== "")
			.map((line) => `${mark}${line}${mark}`);
	return [
		`✎ ${headline}${subject} — ${revision.reason}`,
		...(revision.original === undefined ? [] : each(revision.original, "~~")),
		...(revision.replacement === undefined ? [] : each(revision.replacement, "**")),
	].join("\n");
}
function textOfContent(content: unknown): string {
	if (!Array.isArray(content)) return "";
	return content
		.map((part: { type?: string; text?: string }) => (part.type === "text" ? (part.text ?? "") : ""))
		.join("\n");
}
