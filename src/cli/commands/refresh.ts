import { AutoRAGAgent, type RefreshMethod } from "../../agent/agent.ts";
import { buildAgentOptions, ConfigError, resolveConfig } from "../config.ts";
import { renderError, renderRefresh } from "../output.ts";
import { abortOnSignal, SIGNAL_EXIT_CODES } from "../signal-abort.ts";
import type { CommandContext } from "./types.ts";

export async function runRefresh(ctx: CommandContext): Promise<number> {
	const stop = abortOnSignal();
	try {
		const config = resolveConfig({ flags: ctx.flags, cwd: ctx.cwd });
		const agent = new AutoRAGAgent(buildAgentOptions(config));
		const methods = parseMethodFlag(ctx.flags.method);
		const options = {
			...(methods ? { methods } : {}),
			...(ctx.flags["retry-failed"] === true ? { retrySkipped: true } : {}),
			signal: stop.signal,
		};
		const result = await agent.refresh(ctx.flags.force === true, options);
		ctx.stdout(renderRefresh(result, { json: ctx.json, debug: ctx.debug }));
		return 0;
	} catch (error) {
		ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
		if (stop.received !== undefined) return SIGNAL_EXIT_CODES[stop.received];
		return error instanceof ConfigError ? 2 : 1;
	} finally {
		stop.dispose();
	}
}

const ALL_METHOD_NAMES = [
	"all",
	"minsync",
	"multivector",
	"parsed",
	"visual",
	"audio",
	"datasources",
	"everything",
	"fsearch",
] as const;

export function parseMethodFlag(flag: string | boolean | undefined): readonly RefreshMethod[] | undefined {
	if (flag === undefined || flag === true || flag === false) return undefined;
	const raw = flag as string;
	const entries = raw
		.split(",")
		.map((entry) => entry.trim().toLowerCase())
		.filter((entry) => entry.length > 0);
	if (entries.length === 0) return undefined;
	const valid = new Set<string>(ALL_METHOD_NAMES);
	for (const entry of entries) {
		if (!valid.has(entry)) {
			throw new Error(`Unknown --method value: ${entry}. Valid: ${ALL_METHOD_NAMES.join(", ")}`);
		}
	}
	if (entries.includes("all")) {
		return ["parsed", "minsync", "datasources", "everything", "fsearch"] as const;
	}
	const order: readonly RefreshMethod[] = [
		"parsed",
		"visual",
		"audio",
		"minsync",
		"multivector",
		"datasources",
		"everything",
		"fsearch",
	];
	const seen = new Set<RefreshMethod>();
	for (const m of order) {
		if (entries.includes(m)) seen.add(m);
	}
	return [...seen];
}
