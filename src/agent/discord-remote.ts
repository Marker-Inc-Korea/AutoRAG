import { createRequire } from "node:module";
import type { ExtensionAPI, ExtensionCommandContext, ExtensionFactory } from "@earendil-works/pi-coding-agent";

interface DiscordRemoteDeps {
	readonly installDiscordRemote: (pi: ExtensionAPI) => void;
}

let cachedDiscordRemoteDeps: DiscordRemoteDeps | undefined;

function loadDiscordRemoteDeps(): DiscordRemoteDeps {
	if (cachedDiscordRemoteDeps === undefined) {
		const req = createRequire(import.meta.url);
		const remoteMod = req("pi-discord-remote") as
			| { readonly default?: (pi: ExtensionAPI) => void }
			| ((pi: ExtensionAPI) => void);
		const installDiscordRemote = typeof remoteMod === "function" ? remoteMod : remoteMod.default;
		if (typeof installDiscordRemote !== "function") {
			throw new Error("pi-discord-remote default export is unavailable");
		}
		cachedDiscordRemoteDeps = { installDiscordRemote };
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
type CommandHandler = (args: string, ctx: ExtensionCommandContext) => Promise<void>;

export function createDiscordRemoteExtension(hooks: DiscordRemoteHooks): ExtensionFactory {
	return (pi) => {
		const { installDiscordRemote } = loadDiscordRemoteDeps();
		let command: CommandHandler | undefined;
		let heldAgentEnd: (() => unknown) | undefined;
		const guarded = new Proxy(pi, {
			get(target, property) {
				if (property === "sendUserMessage") {
					return (content: unknown) => {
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
						if (event !== "agent_end") return on.call(target, event, handler);
						return on.call(target, "agent_end", (agentEnd: unknown, ctx: unknown) => {
							if (!hooks.isRunning()) return handler(agentEnd, ctx);
							const first = heldAgentEnd === undefined;
							heldAgentEnd = () => handler(agentEnd, ctx);
							if (first) {
								hooks.onRunSettled(() => {
									const run = heldAgentEnd;
									heldAgentEnd = undefined;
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
		pi.on("session_start", async (event, ctx) => {
			if (event.reason === "reload" || command === undefined) return;
			await command("start", ctx as unknown as ExtensionCommandContext);
		});
	};
}

function textOfContent(content: unknown): string {
	if (!Array.isArray(content)) return "";
	return content
		.map((part: { type?: string; text?: string }) => (part.type === "text" ? (part.text ?? "") : ""))
		.join("\n");
}
