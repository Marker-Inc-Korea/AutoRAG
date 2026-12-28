import { existsSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { type ExtensionAPI, keyText } from "@earendil-works/pi-coding-agent";
import type { Keybinding } from "@earendil-works/pi-tui";
import type { IndexLine, TerminalHost } from "./contract.ts";
import { showDuplicatesPanel } from "./duplicates-panel.ts";
import { showFindPanel } from "./find-panel.ts";
import { helpBody } from "./help-panel.ts";
import { showPanel } from "./panel.ts";
import { type SourceRef, shortPath } from "./source-ref.ts";
import type { SourcesStore } from "./sources-block.ts";
import { showSourcesPanel } from "./sources-panel.ts";
import { showStatusPanel } from "./status-panel.ts";

export interface CommandDeps {
	readonly host: TerminalHost;
	readonly store: SourcesStore;
	readonly refOf: (source: string) => SourceRef;
	readonly indexLine: () => IndexLine;
	readonly startRefresh: () => string;
	readonly stopRefresh: () => string;
}

const PI_COMMANDS: readonly string[] = [
	"settings",
	"model",
	"tree",
	"thinking",
	"scoped-models",
	"export",
	"import",
	"share",
	"bug",
	"copy",
	"name",
	"session",
	"changelog",
	"hotkeys",
	"fork",
	"clone",
	"trust",
	"login",
	"logout",
	"new",
	"compact",
	"resume",
	"reload",
	"quit",
	"debug",
];

export function isUnknownCommand(text: string, known: readonly string[]): boolean {
	const name = /^\s*\/([a-z][\w:-]*)(?=\s|$)/iu.exec(text)?.[1];
	return name !== undefined && !known.includes(name) && !existsSync(`/${name}`);
}

function sourceNumber(args: string): number | undefined {
	const argument = args.trim();
	if (argument === "") return undefined;
	const digits = /^\[?(\d+)\]?$/u.exec(argument)?.[1];
	return digits === undefined ? Number.NaN : Number(digits);
}

export function registerCommands(pi: ExtensionAPI, deps: CommandDeps): void {
	const { host, store, refOf } = deps;

	pi.registerCommand("help", {
		description: "Commands and keys",
		handler: async (_args, ctx) => {
			const key = (action: string): string => keyText(action as Keybinding);
			await showPanel(ctx, (width) => ({
				title: "Help",
				body: helpBody(width, key, ctx.ui.theme),
				hint: "↑↓ scroll · esc close",
			}));
		},
	});

	pi.registerCommand("status", {
		description: "Model, folders, index",
		handler: async (_args, ctx) => showStatusPanel(ctx, host, deps.indexLine),
	});

	pi.registerCommand("sources", {
		description: "Open a source of an answer",
		getArgumentCompletions: (prefix) => {
			const items = (store.latest()?.cited ?? [])
				.map((item) => ({
					value: String(item.number),
					label: `[${item.number}]`,
					description: refOf(item.source).title,
				}))
				.filter((item) => item.value.startsWith(prefix.trim()));
			return items.length > 0 ? items : null;
		},
		handler: async (args, ctx) => showSourcesPanel(ctx, store, refOf, host, sourceNumber(args)),
	});

	pi.registerCommand("find", {
		description: "Find passages without asking the model",
		handler: async (args, ctx) => {
			const query = args.trim();
			if (query === "") ctx.ui.notify("Type what to find, such as /find lease end date.", "warning");
			else await showFindPanel(ctx, host, refOf, query);
		},
	});

	pi.registerCommand("duplicates", {
		description: "List identical and similar documents",
		handler: async (_args, ctx) => showDuplicatesPanel(ctx, host, refOf),
	});

	pi.registerCommand("config", {
		description: "Open the AutoRAG config file",
		handler: async (_args, ctx) => {
			const { configPath } = host;
			if (configPath === undefined || !existsSync(configPath)) {
				ctx.ui.notify("There is no config file yet. Run autorag setup in a shell.", "warning");
				return;
			}
			host.openTarget(pathToFileURL(configPath).href);
			ctx.ui.notify(`Opening ${shortPath(configPath)}. Start AutoRAG again to use your changes.`, "info");
		},
	});

	pi.registerCommand("refresh", {
		description: "Update the index, or stop with /refresh stop",
		getArgumentCompletions: (prefix) => {
			const typed = prefix.trim();
			return typed !== "" && "stop".startsWith(typed)
				? [{ value: "stop", label: "stop", description: "Stop the running update" }]
				: null;
		},
		handler: async (args, ctx) => {
			const argument = args.trim();
			if (argument === "") ctx.ui.notify(deps.startRefresh(), "info");
			else if (argument === "stop") ctx.ui.notify(deps.stopRefresh(), "info");
			else ctx.ui.notify("Use /refresh or /refresh stop.", "warning");
		},
	});

	pi.registerCommand("clear", {
		description: "Start a new chat",
		handler: async (_args, ctx) => {
			await ctx.newSession();
		},
	});

	pi.registerCommand("exit", {
		description: "Quit",
		handler: async (_args, ctx) => ctx.shutdown(),
	});

	pi.on("input", (event, ctx) => {
		if (event.source !== "interactive") return undefined;
		const known = [...PI_COMMANDS, ...pi.getCommands().map((command) => command.name)];
		if (!isUnknownCommand(event.text, known)) return undefined;
		const name = event.text.trim().split(/\s/u, 1)[0] ?? "";
		ctx.ui.notify(`Unknown command ${name}. Run /help to see the commands.`, "warning");
		return { action: "handled" };
	});
}
