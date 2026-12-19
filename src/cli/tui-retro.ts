import type { ExtensionAPI, ExtensionContext, ExtensionFactory } from "@earendil-works/pi-coding-agent";
import { localDateLabel } from "../retro/periods.ts";
import { createModelRetroCompleter, type RetroDeps, runRetro } from "./commands/retro.ts";
import type { CommandContext } from "./commands/types.ts";
import { parseArgs } from "./index.ts";

export const RETRO_COMMAND_NAME = "retro";
export const RETRO_STATUS_KEY = "autorag-retro";
export const RETRO_MESSAGE_TYPE = "autorag.retro";

export const RETRO_SHORTHANDS = ["yesterday", "today", "week", "month"] as const;
type RetroShorthand = (typeof RETRO_SHORTHANDS)[number];

const RETRO_FLAGS = new Set([
	"since",
	"until",
	"last",
	"by",
	"lang",
	"query",
	"top-k",
	"scope",
	"output",
	"output-dir",
	"force",
	"evidence-only",
	"publish",
	"public",
	"yes",
	"topics",
	"extra-query",
	"no-git-topics",
	"publish-file",
	"today",
]);

const PROGRESS_LINE = /^retro: (collecting|summarizing) /u;

export const RETRO_COMMAND_USAGE =
	"/retro [yesterday|today|week|month] [--since ISO --until ISO] [--by month|week|day] [--query TEXT] [--evidence-only] [--output FILE]";

export class RetroCommandError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "RetroCommandError";
	}
}

export function splitCommandArgs(text: string): string[] {
	const tokens: string[] = [];
	let current = "";
	let quote: string | undefined;
	let started = false;
	for (const char of text) {
		if (quote !== undefined) {
			if (char === quote) quote = undefined;
			else current += char;
		} else if (char === '"' || char === "'") {
			quote = char;
			started = true;
		} else if (/\s/u.test(char)) {
			if (started) tokens.push(current);
			current = "";
			started = false;
		} else {
			current += char;
			started = true;
		}
	}
	if (quote !== undefined) throw new RetroCommandError(`Unclosed ${quote} quote in /retro arguments.`);
	if (started) tokens.push(current);
	return tokens;
}

function dayStart(nowMs: number, offsetDays: number): number {
	const now = new Date(nowMs);
	return new Date(now.getFullYear(), now.getMonth(), now.getDate() + offsetDays).getTime();
}

function shorthandFlags(shorthand: RetroShorthand, nowMs: number): Record<string, string> {
	switch (shorthand) {
		case "yesterday":
			return { since: localDateLabel(dayStart(nowMs, -1)), until: localDateLabel(dayStart(nowMs, 0)) };
		case "today":
			return { since: localDateLabel(dayStart(nowMs, 0)), until: localDateLabel(dayStart(nowMs, 1)) };
		case "week":
		case "month":
			return { last: shorthand };
	}
}

export interface RetroCommandArgs {
	readonly flags: Record<string, string | boolean>;
	readonly repeatedFlags?: Readonly<Record<string, readonly string[]>>;
}

export function parseRetroCommandArgs(text: string, nowMs: number): RetroCommandArgs {
	const parsed = parseArgs(splitCommandArgs(text));
	if ("error" in parsed) throw new RetroCommandError(`${parsed.error}\n${RETRO_COMMAND_USAGE}`);
	const foreign = Object.keys(parsed.flags).filter((key) => !RETRO_FLAGS.has(key));
	if (foreign.length > 0) {
		throw new RetroCommandError(`/retro does not take --${foreign[0]}.\n${RETRO_COMMAND_USAGE}`);
	}
	if (parsed.positionals.length > 1) {
		throw new RetroCommandError(`Give at most one period word.\n${RETRO_COMMAND_USAGE}`);
	}
	const word = parsed.positionals[0]?.toLowerCase();
	const shorthand = RETRO_SHORTHANDS.find((candidate) => candidate === word);
	if (word !== undefined && shorthand === undefined) {
		throw new RetroCommandError(`Unknown period "${word}".\n${RETRO_COMMAND_USAGE}`);
	}
	const explicitRange =
		parsed.flags.since !== undefined || parsed.flags.until !== undefined || parsed.flags.last !== undefined;
	if (shorthand !== undefined && explicitRange) {
		throw new RetroCommandError(`Give a period word or --since/--until/--last, not both.\n${RETRO_COMMAND_USAGE}`);
	}
	const range = explicitRange ? {} : shorthandFlags(shorthand ?? "yesterday", nowMs);
	return {
		flags: { ...range, ...parsed.flags },
		...(parsed.repeatedFlags === undefined ? {} : { repeatedFlags: parsed.repeatedFlags }),
	};
}

export interface RetroCommandOptions {
	readonly flags: CommandContext["flags"];
	readonly cwd: string;
	readonly now?: () => number;
	readonly run?: (ctx: CommandContext, deps: RetroDeps) => Promise<number>;
}

function sessionCompleter(ctx: ExtensionContext): RetroDeps["createCompleter"] {
	const model = ctx.model;
	if (model === undefined) return undefined;
	return async () => {
		const auth = await ctx.modelRegistry.getApiKeyAndHeaders(model);
		if (!auth.ok) throw new Error(auth.error);
		return createModelRetroCompleter({
			model,
			...(auth.apiKey === undefined ? {} : { apiKey: auth.apiKey }),
			...(auth.headers === undefined ? {} : { headers: auth.headers }),
		});
	};
}

function baseFlags(flags: CommandContext["flags"]): CommandContext["flags"] {
	return Object.fromEntries(Object.entries(flags).filter(([key]) => !RETRO_FLAGS.has(key) && key !== "json"));
}

export function createRetroCommand(options: RetroCommandOptions): ExtensionFactory {
	const now = options.now ?? Date.now;
	const run = options.run ?? runRetro;
	return (pi: ExtensionAPI) => {
		let busy = false;

		pi.registerCommand(RETRO_COMMAND_NAME, {
			description:
				"Dated retrospective of your indexed records: /retro [yesterday|today|week|month] or autorag retro flags",
			getArgumentCompletions: (prefix) => {
				const normalized = prefix.trim().toLowerCase();
				const matches = RETRO_SHORTHANDS.filter((name) => name.startsWith(normalized));
				return matches.length === 0 ? null : matches.map((name) => ({ value: name, label: name }));
			},
			handler: async (args, ctx) => {
				if (busy) {
					ctx.ui.notify("A /retro run is already in progress.", "warning");
					return;
				}
				let parsed: RetroCommandArgs;
				try {
					parsed = parseRetroCommandArgs(args, now());
				} catch (error) {
					ctx.ui.notify(error instanceof Error ? error.message : String(error), "warning");
					return;
				}
				busy = true;
				const stdout: string[] = [];
				const errors: string[] = [];
				const command: CommandContext = {
					positionals: [],
					flags: { ...baseFlags(options.flags), ...parsed.flags },
					...(parsed.repeatedFlags === undefined ? {} : { repeatedFlags: parsed.repeatedFlags }),
					json: false,
					debug: false,
					cwd: options.cwd,
					stdout: (line) => stdout.push(line),
					stderr: (line) => {
						if (PROGRESS_LINE.test(line)) ctx.ui.setStatus(RETRO_STATUS_KEY, line);
						else errors.push(line);
					},
					promptYesNo: (question, detail) => ctx.ui.confirm(question, detail ?? ""),
					promptSelect: (question, options) => ctx.ui.select(question, [...options]),
					promptText: (question, placeholder) => ctx.ui.input(question, placeholder),
				};
				const createCompleter = sessionCompleter(ctx);
				ctx.ui.setStatus(RETRO_STATUS_KEY, "retro: starting");
				try {
					const code = await run(command, {
						isInteractive: () => true,
						...(createCompleter === undefined ? {} : { createCompleter }),
					});
					if (code !== 0) {
						ctx.ui.notify(errors.join("\n") || `retro exited with code ${code}`, "error");
						return;
					}
					const text = stdout.join("\n").trim();
					if (text === "") return;
					pi.sendMessage(
						{ customType: RETRO_MESSAGE_TYPE, content: [{ type: "text", text }], display: true },
						{ triggerTurn: false },
					);
				} catch (error) {
					ctx.ui.notify(error instanceof Error ? error.message : String(error), "error");
				} finally {
					busy = false;
					ctx.ui.setStatus(RETRO_STATUS_KEY, undefined);
				}
			},
		});
	};
}
