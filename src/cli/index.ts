#!/usr/bin/env node
import { realpathSync } from "node:fs";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import { releaseEmbedders } from "../embedding/index.ts";
import { commandUsage } from "./command-help.ts";
import { runAutomate } from "./commands/automate.ts";
import type { CommandContext } from "./commands/types.ts";
import { renderError } from "./output.ts";
import { readPackageVersion } from "./version.ts";

const DEPRECATED_FLAG_ALIASES: Readonly<Record<string, string>> = { "sync-hister": "sync-nogon" };

const BOOLEAN_FLAGS = new Set([
	"json",
	"debug",
	"help",
	"version",
	"force",
	"yes",
	"once",
	"immediate",
	"skip-probes",
	"full",
	"retry-failed",
	"strict",
	"refresh",
	"available",
	"decision",
	"whatsapp",
	"telegram",
	"discord",
	"sync-nogon",
	"draft",
	"logout",
	"no-browser",
	"sync-hister",
	"evidence-only",
	"public",
	"no-git-topics",
	"today",
	"no-progressive",
	"background-upgrade",
	"mirrors",
	"raw",
	"images-only",
]);
const VALUE_FLAGS = new Set([
	"config",
	"search-paths",
	"exclude",
	"languages",
	"workspace",
	"memory-path",
	"output",
	"valid-fraction",
	"min-new-runs",
	"model-provider",
	"model-id",
	"top-k",
	"scope",
	"since",
	"until",
	"groups",
	"query",
	"result",
	"debounce-ms",
	"power",
	"window",
	"days",
	"method",
	"embedder-id",
	"embedder-base-url",
	"embedder-api-key-env",
	"embedder-dimension",
	"embedder-query-prefix",
	"embedder-passage-prefix",
	"embedder-timeout-ms",
	"embedder-batch-size",
	"minsync-max-chunk-size",
	"timeout-ms",
	"port",
	"input",
	"profile",
	"format",
	"provider",
	"search",
	"fast-thinking",
	"final-thinking",
	"permission-mode",
	"mode",
	"whatsapp-group",
	"event",
	"connection",
	"email",
	"client-json",
	"by",
	"last",
	"output-dir",
	"lang",
	"publish",
	"publish-file",
	"topics",
	"extra-query",
	"tier",
]);

const COMMANDS = [
	"init",
	"setup",
	"refresh",
	"status",
	"search",
	"evidence",
	"memory",
	"ltr",
	"index",
	"watch",
	"health",
	"duplicates",
	"retro",
	"tui",
	"lite",
	"models",
	"update-check",
	"automate",
	"attachments",
	"connect",
] as const;
type CommandName = (typeof COMMANDS)[number];

export type { CommandName };

interface ParsedArgs {
	positionals: string[];
	flags: Record<string, string | boolean>;
	repeatedFlags?: Readonly<Record<string, readonly string[]>>;
}

const USAGE = `autorag - self-evolving librarian CLI

Usage: autorag <command> [args] [flags]

Commands:
  init                 Write ~/.autorag/config.json for a local collection
  setup                Probe and configure local runtime and datasources
                       (--search-paths a,b  --workspace DIR  --profile ID  --format json)
  refresh              Refresh every configured index; --method narrows the run
  watch                Watch configured roots (or --once for cron/poll tick)
  status               Show corpus freshness and index health
  search <query>       Search and curate documents (requires a configured model)
  evidence <session>   Show persisted source/chunk evidence (--result N)
  memory inspect       Inspect the retrieval memory snapshot
  memory export-ltr    Export the learning-to-rank log as LightGBM files (--output)
  ltr status|list|train  Learning-to-rank: train a ranking model from the search log
  ltr enable|disable|use Serve a trained model after the reranker (opt-in); auto-train on|off
  index reset          Remove parsed/minsync indexes (--method)
  index rebuild        Reset then re-run a refresh (--method minsync|all)
  health               Check model/provider auth and completion access (no index check)
  lite init|refresh|watch|status|index|duplicates|health
                       Model-free setup, indexing, status, and datasource lifecycle
                       (lite refresh: --full --force --retry-failed --method --tier --no-progressive --background-upgrade; watch: --once)
  lite retrieve <query>
                       Retrieve documents without model curation
                       (--top-k N  --scope SCOPE  --since ISO  --until ISO  --json  --debug)
  lite report <query>   Persist a structured report (--input FILE)
  duplicates [DIR]     Scan exact/near duplicate document families; never deletes files
  retro                Build a dated retrospective timeline from the indexed corpus
                       (--since ISO --until ISO | --last week|month  --by month|week
                        --output FILE | --output-dir DIR  --evidence-only)
  attachments [status|download]
                       Show or fill the Discord attachments folder (--connection NAME)
  connect gmail        Log in to Gmail with Google in your browser; the agent can then send mail (--email ADDRESS)
  tui                  Open an interactive Pi-powered librarian terminal UI
                       (--whatsapp [--whatsapp-group JID]: also take questions from WhatsApp)
  models list          List chat models from the pi runtime (--provider ID --available)
  update-check         Compare the running autorag against the published npm version
  automate <subcmd>    File-triggered automations (daemon|install|uninstall|status|run)

Setup:
  autorag init --search-paths /path/to/docs,/path/to/notes   # choose folders
  autorag refresh                                            # parsed + MinSync + datasources + name search
  autorag watch --once                                       # single index refresh tick (cron)
  autorag search "your question"                             # curated answer

Global flags:
  --json               Emit machine-readable JSON
  --debug              Reveal opaque internal diagnostics (never filesystem paths)
  --config <path>      Use a specific config file
  --search-paths <csv> Folders to index/search (also AUTORAG_SEARCH_PATHS)
  --languages <csv>    OCR/parser languages (also AUTORAG_LANGUAGES)
  --model-provider <name>  Override the model provider
  --model-id <id>          Override the model
  --permission-mode <m>    Disk permission mode for the agent: readonly (default; OS-level read-only), full
  --once               For watch: run one refresh tick and exit (for cron)
  --immediate          For watch: refresh once before reading fs events (default true)
  --debounce-ms <n>    For watch: debounce milliseconds for fs events (default 1500)
  --power <any|ac>     For watch: with ac, index only while plugged in (overrides refresh.schedule.power)
  --window <HH:MM-HH:MM>    For watch: index only inside this local-time window (repeatable)
  --days <csv>         For watch: index only on these weekdays (mon,tue,...)
  --method <csv>       For refresh/index: minsync,parsed,datasources,lightfind,all
  --skip-probes        For health: skip the network completion probe (auth checks still run)
  --timeout-ms <n>     For health: per-probe timeout in ms (default 10000)
  --version, -V        Print the package version
  --help, -h           Show this help

Run: autorag <command> --help   for command-specific usage.
`;

export function parseArgs(argv: readonly string[]): ParsedArgs | { error: string } {
	const positionals: string[] = [];
	const flags: Record<string, string | boolean> = {};
	const repeatedFlags: Record<string, string[]> = {};
	for (let i = 0; i < argv.length; i++) {
		const token = argv[i];
		if (token === "-h") {
			flags.help = true;
			continue;
		}
		if (token === "-V") {
			flags.version = true;
			continue;
		}
		if (!token.startsWith("--")) {
			positionals.push(token);
			continue;
		}
		const body = token.slice(2);
		const eq = body.indexOf("=");
		const key = eq === -1 ? body : body.slice(0, eq);
		if (!BOOLEAN_FLAGS.has(key) && !VALUE_FLAGS.has(key)) {
			return { error: `Unknown flag: --${key}` };
		}
		if (eq === -1 && BOOLEAN_FLAGS.has(key)) {
			flags[DEPRECATED_FLAG_ALIASES[key] ?? key] = true;
			continue;
		}
		const value = eq === -1 ? argv[++i] : body.slice(eq + 1);
		if (value === undefined || (eq === -1 && value.startsWith("--"))) {
			return { error: `Flag --${key} requires a value` };
		}
		if (key === "exclude" || key === "event" || key === "window") {
			if (value.trim().length === 0) return { error: `Flag --${key} requires a non-empty value` };
			repeatedFlags[key] ??= [];
			repeatedFlags[key].push(value);
		}
		if (key === "query" || key === "extra-query") {
			repeatedFlags[key] ??= [];
			repeatedFlags[key].push(value);
		}
		flags[key] = value;
	}
	return {
		positionals,
		flags,
		...(Object.keys(repeatedFlags).length > 0 ? { repeatedFlags } : {}),
	};
}

function promptYesNo(question: string, detail?: string): Promise<boolean> {
	if (detail !== undefined) process.stderr.write(`${detail}\n`);
	const rl = createInterface({ input: process.stdin, output: process.stdout });
	return new Promise((resolve) => {
		rl.question(`${question} [y/N] `, (answer) => {
			rl.close();
			resolve(/^y(es)?$/i.test(answer.trim()));
		});
	});
}

function promptText(question: string, placeholder?: string): Promise<string | undefined> {
	const rl = createInterface({ input: process.stdin, output: process.stdout });
	return new Promise((resolve) => {
		rl.question(placeholder === undefined ? `${question}: ` : `${question} [${placeholder}]: `, (answer) => {
			rl.close();
			const trimmed = answer.trim();
			resolve(trimmed === "" ? placeholder : trimmed);
		});
	});
}

async function promptSelect(question: string, options: readonly string[]): Promise<string | undefined> {
	process.stdout.write(`${question}\n${options.map((option, index) => `  ${index + 1}) ${option}`).join("\n")}\n`);
	const answer = await promptText("Number");
	const index = answer === undefined ? Number.NaN : Number(answer) - 1;
	return Number.isInteger(index) ? options[index] : undefined;
}

async function dispatch(command: CommandName, ctx: CommandContext): Promise<number> {
	switch (command) {
		case "init": {
			const { runInit } = await import("./commands/init.ts");
			return runInit(ctx);
		}
		case "setup": {
			const { runSetupCommand } = await import("./commands/setup.ts");
			return runSetupCommand(ctx);
		}
		case "refresh": {
			const { runRefresh } = await import("./commands/refresh.ts");
			return runRefresh(ctx);
		}
		case "status": {
			const { runStatus } = await import("./commands/status.ts");
			return runStatus(ctx);
		}
		case "search": {
			const { runSearch } = await import("./commands/search.ts");
			return runSearch(ctx);
		}
		case "evidence": {
			const { runEvidence } = await import("./commands/evidence.ts");
			return runEvidence(ctx);
		}
		case "memory": {
			const { runMemory } = await import("./commands/memory.ts");
			return runMemory(ctx);
		}
		case "ltr": {
			const { runLtr } = await import("./commands/ltr.ts");
			return runLtr(ctx);
		}
		case "index": {
			const { runIndex } = await import("./commands/index.ts");
			return runIndex(ctx);
		}
		case "watch": {
			const { runWatch } = await import("./commands/watch.ts");
			return runWatch(ctx);
		}
		case "health": {
			const { runHealth } = await import("./commands/health.ts");
			return runHealth(ctx);
		}
		case "duplicates": {
			const { runDuplicates } = await import("./commands/duplicates.ts");
			return runDuplicates(ctx);
		}
		case "retro": {
			const { runRetro } = await import("./commands/retro.ts");
			return runRetro(ctx);
		}
		case "tui": {
			const { runTui } = await import("./commands/tui.ts");
			return runTui(ctx);
		}
		case "lite": {
			return dispatchLite(ctx);
		}
		case "models": {
			const { runModels } = await import("./commands/models.ts");
			return runModels(ctx);
		}
		case "update-check": {
			const { runUpdateCheck } = await import("./commands/update-check.ts");
			return runUpdateCheck(ctx);
		}
		case "automate": {
			return runAutomate(ctx);
		}
		case "connect": {
			const { runConnect } = await import("./commands/connect.ts");
			return runConnect(ctx);
		}
		case "attachments": {
			const { runAttachments } = await import("./commands/attachments.ts");
			return runAttachments(ctx);
		}
	}
}

export async function main(argv: readonly string[]): Promise<number> {
	const parsed = parseArgs(argv);
	if ("error" in parsed) {
		process.stderr.write(`${parsed.error}\n`);
		return 2;
	}
	const { positionals, flags } = parsed;
	const command = positionals[0];
	const json = flags.json === true;
	const debug = flags.debug === true;

	if (flags.version === true || command === "version") {
		process.stdout.write(`${readPackageVersion()}\n`);
		return 0;
	}
	if (flags.help === true || command === undefined || command === "help") {
		if (command === "lite") {
		} else {
			process.stdout.write(commandUsage(command) ?? USAGE);
			return 0;
		}
	}
	if (!(COMMANDS as readonly string[]).includes(command)) {
		process.stderr.write(`Unknown command: ${command}\n\n${USAGE}`);
		return 2;
	}

	const ctx: CommandContext = {
		positionals: positionals.slice(1),
		flags,
		...(parsed.repeatedFlags === undefined ? {} : { repeatedFlags: parsed.repeatedFlags }),
		json,
		debug,
		cwd: process.cwd(),
		stdout: (line: string) => process.stdout.write(`${line}\n`),
		stderr: (line: string) => process.stderr.write(`${line}\n`),
		promptYesNo,
		promptSelect,
		promptText,
	};

	try {
		return await dispatch(command as CommandName, ctx);
	} catch (error) {
		process.stderr.write(`${renderError(error, { json, debug })}\n`);
		return 1;
	} finally {
		await releaseEmbedders();
	}
}

function isInvokedDirectly(): boolean {
	const entry = process.argv[1];
	if (entry === undefined) return false;
	try {
		return realpathSync(entry) === realpathSync(fileURLToPath(import.meta.url));
	} catch {
		return false;
	}
}

async function dispatchLite(ctx: CommandContext): Promise<number> {
	const { runLite } = await import("./commands/lite.ts");
	return runLite(ctx);
}

if (isInvokedDirectly()) {
	main(process.argv.slice(2)).then(
		(code) => {
			process.exitCode = code;
		},
		(error) => {
			process.stderr.write(`${renderError(error, { json: false, debug: false })}\n`);
			process.exitCode = 1;
		},
	);
}
