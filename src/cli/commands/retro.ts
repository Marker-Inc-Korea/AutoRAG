import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import type { AssistantMessage } from "@earendil-works/pi-ai";
import { completeSimple } from "@earendil-works/pi-ai/compat";
import type { DecompositionModel } from "../../agent/query-decomposition.ts";
import { createAutoRAGLite } from "../../core.ts";
import { isParsedRefreshComplete } from "../../mirror/paths.ts";
import { redactSecrets, secretRedactionEnabled } from "../../privacy/index.ts";
import { parseTimeWindow, TimeWindowError } from "../../retrieval/time-window.ts";
import {
	buildRetroReport,
	collectRetroEvidence,
	DEFAULT_RETRO_PROBE_TOP_K,
	DEFAULT_RETRO_PROBES,
	parseRetroGranularity,
	type RetroCompleter,
	RetroPeriodError,
	type RetroPeriodSummary,
	type RetroRetriever,
	renderRetroMarkdown,
	splitRetroPeriods,
	summarizeRetroPeriod,
} from "../../retro/index.ts";
import { type CliConfig, ConfigError, resolveAgentModel } from "../config.ts";
import { renderError } from "../output.ts";
import type { CommandContext } from "./types.ts";

export const RETRO_USAGE = "Usage: autorag retro --since ISO --until ISO [--by month|week] [--output FILE]";

const RETRO_SUMMARY_MAX_TOKENS = 2048;

export interface RetroSource {
	readonly config: CliConfig;
	readonly retrieve: RetroRetriever;
}

export interface RetroDeps {
	readonly openSource?: (ctx: CommandContext) => RetroSource;
	readonly isIndexReady?: (workspacePath: string) => boolean;
	readonly createCompleter?: (config: CliConfig) => Promise<RetroCompleter>;
}

class RetroUsageError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "RetroUsageError";
	}
}

function defaultOpenSource(ctx: CommandContext): RetroSource {
	const lite = createAutoRAGLite({ flags: ctx.flags, cwd: ctx.cwd, readOnly: true });
	return { config: lite.config, retrieve: (query, options) => lite.retrieve(query, options) };
}

export function createModelRetroCompleter(target: DecompositionModel, signal?: AbortSignal): RetroCompleter {
	return async (prompt) => {
		const result: AssistantMessage = await completeSimple(
			target.model,
			{
				messages: [
					{
						role: "user",
						content: secretRedactionEnabled() ? redactSecrets(prompt) : prompt,
						timestamp: Date.now(),
					},
				],
			},
			{
				...(target.apiKey !== undefined ? { apiKey: target.apiKey } : {}),
				...(signal !== undefined ? { signal } : {}),
				reasoning: "minimal",
				maxTokens: RETRO_SUMMARY_MAX_TOKENS,
			},
		);
		if (result.stopReason === "error" || result.stopReason === "aborted") {
			throw new Error(result.errorMessage ?? `retrospective summary ${result.stopReason}`);
		}
		return result.content
			.filter((part): part is Extract<(typeof result.content)[number], { type: "text" }> => part.type === "text")
			.map((part) => part.text)
			.join("");
	};
}

async function defaultCreateCompleter(config: CliConfig): Promise<RetroCompleter> {
	const resolved = await resolveAgentModel(config);
	const apiKey = resolved.apiKey ?? resolved.providerApiKeys?.[resolved.model.provider];
	return createModelRetroCompleter({ model: resolved.model, ...(apiKey !== undefined ? { apiKey } : {}) });
}

function stringFlag(value: string | boolean | undefined): string | undefined {
	return typeof value === "string" && value.trim() !== "" ? value : undefined;
}

function parseRange(ctx: CommandContext): { since: number; until: number } {
	const window = parseTimeWindow({ since: stringFlag(ctx.flags.since), until: stringFlag(ctx.flags.until) });
	if (window?.since === undefined || window.until === undefined) {
		throw new RetroUsageError(
			`Both --since and --until are required, e.g. --since 2026-01-01 --until 2027-01-01.\n${RETRO_USAGE}`,
		);
	}
	return { since: window.since, until: window.until };
}

function parseProbeTopK(value: string | boolean | undefined): number {
	if (value === undefined) return DEFAULT_RETRO_PROBE_TOP_K;
	const parsed = Number(value);
	if (typeof value !== "string" || !Number.isInteger(parsed) || parsed < 1) {
		throw new RetroUsageError(`Invalid --top-k value: "${String(value)}". Must be a positive integer.`);
	}
	return parsed;
}

function parseProbes(ctx: CommandContext): readonly string[] {
	const raw = ctx.repeatedFlags?.query ?? (typeof ctx.flags.query === "string" ? [ctx.flags.query] : []);
	const probes = raw.map((probe) => probe.trim()).filter((probe) => probe.length > 0);
	return probes.length > 0 ? probes : DEFAULT_RETRO_PROBES;
}

function outputTarget(ctx: CommandContext): string | undefined {
	const output = stringFlag(ctx.flags.output);
	if (output === undefined) return undefined;
	const target = resolve(ctx.cwd, output);
	if (existsSync(target) && ctx.flags.force !== true) {
		throw new RetroUsageError(`Refusing to overwrite ${target}; pass --force to replace it.`);
	}
	return target;
}

function isUsageError(error: unknown): boolean {
	return (
		error instanceof RetroUsageError ||
		error instanceof RetroPeriodError ||
		error instanceof TimeWindowError ||
		error instanceof ConfigError
	);
}

export async function runRetro(ctx: CommandContext, deps: RetroDeps = {}): Promise<number> {
	const fail = (error: unknown): number => {
		ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
		return isUsageError(error) ? 2 : 1;
	};

	let range: { since: number; until: number };
	let granularity: ReturnType<typeof parseRetroGranularity>;
	let probeTopK: number;
	let target: string | undefined;
	let source: RetroSource;
	try {
		range = parseRange(ctx);
		granularity = parseRetroGranularity(ctx.flags.by);
		probeTopK = parseProbeTopK(ctx.flags["top-k"]);
		target = outputTarget(ctx);
		source = (deps.openSource ?? defaultOpenSource)(ctx);
	} catch (error) {
		return fail(error);
	}

	let periods: ReturnType<typeof splitRetroPeriods>;
	try {
		periods = splitRetroPeriods(range.since, range.until, granularity);
	} catch (error) {
		return fail(error);
	}

	if (!(deps.isIndexReady ?? isParsedRefreshComplete)(source.config.workspacePath)) {
		return fail(
			new RetroUsageError("Index has not been refreshed. Run `autorag refresh` before building a retrospective."),
		);
	}

	const evidenceOnly = ctx.flags["evidence-only"] === true;
	const probes = parseProbes(ctx);
	const progress = (line: string) => {
		if (!ctx.json) ctx.stderr(line);
	};

	try {
		const completer = evidenceOnly
			? undefined
			: await (deps.createCompleter ?? defaultCreateCompleter)(source.config);
		const scope = stringFlag(ctx.flags.scope);
		const collection = await collectRetroEvidence({
			retrieve: source.retrieve,
			periods,
			probes,
			probeTopK,
			...(scope === undefined ? {} : { scope }),
			onPeriod: (period, index) => progress(`retro: collecting ${period.label} (${index + 1}/${periods.length})`),
		});

		let summaries: Map<string, RetroPeriodSummary> | undefined;
		if (completer !== undefined) {
			summaries = new Map();
			for (const [index, entry] of collection.periods.entries()) {
				progress(`retro: summarizing ${entry.period.label} (${index + 1}/${collection.periods.length})`);
				summaries.set(entry.period.label, await summarizeRetroPeriod(completer, entry.period, entry.evidence));
			}
		}

		const report = buildRetroReport({
			since: range.since,
			until: range.until,
			granularity,
			probes,
			collection,
			...(summaries === undefined ? {} : { summaries }),
		});
		const markdown = renderRetroMarkdown(report);

		if (target !== undefined) {
			mkdirSync(dirname(target), { recursive: true });
			writeFileSync(target, markdown, "utf8");
		}
		if (ctx.json) {
			ctx.stdout(JSON.stringify({ ...report, ...(target === undefined ? {} : { output: target }) }, null, 2));
		} else if (target !== undefined) {
			ctx.stdout(`retro: wrote ${target}`);
		} else {
			ctx.stdout(markdown.trimEnd());
		}
		return 0;
	} catch (error) {
		return fail(error);
	}
}
