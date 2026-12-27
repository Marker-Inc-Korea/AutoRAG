import { spawn } from "node:child_process";
import { closeSync, mkdirSync, openSync } from "node:fs";
import { join } from "node:path";
import {
	AutoRAGAgent,
	type AutoRAGRefreshOptions,
	type AutoRAGRefreshStage1Info,
	type RefreshMethod,
} from "../../agent/agent.ts";
import type { MinSyncIndexingTier } from "../../minsync/index.ts";
import { buildAgentOptions, ConfigError, resolveConfig } from "../config.ts";
import { renderError, renderRefresh } from "../output.ts";
import { abortOnSignal, SIGNAL_EXIT_CODES } from "../signal-abort.ts";
import type { CommandContext } from "./types.ts";

const VALID_TIERS: ReadonlySet<string> = new Set(["bm25-only", "sparse+bm25", "full"]);

export function parseTierFlag(flag: string | boolean | undefined): MinSyncIndexingTier | undefined {
	if (flag === undefined || flag === false) return undefined;
	if (flag === true || typeof flag !== "string") {
		throw new Error("Invalid --tier value. Valid: bm25-only, sparse+bm25, full");
	}
	const normalized = flag.trim().toLowerCase();
	if (!VALID_TIERS.has(normalized)) {
		throw new Error(`Unknown --tier value: ${flag}. Valid: bm25-only, sparse+bm25, full`);
	}
	return normalized as MinSyncIndexingTier;
}

export function buildProgressiveRefreshOptions(
	ctx: CommandContext,
	signal: AbortSignal,
	methods?: readonly RefreshMethod[],
): {
	readonly options: AutoRAGRefreshOptions;
	readonly backgroundUpgrade: boolean;
} {
	const tierOverride = parseTierFlag(ctx.flags.tier);
	const backgroundUpgrade = ctx.flags["background-upgrade"] === true;
	const progressive = ctx.flags["no-progressive"] !== true && tierOverride === undefined;
	const onStage1Ready = (info: AutoRAGRefreshStage1Info): void => {
		if (ctx.json) return;
		const next = backgroundUpgrade
			? `starting background upgrade to ${info.targetTier}`
			: `upgrading index to ${info.targetTier} without re-parsing`;
		ctx.stderr(`[autorag] stage 1 ready (bm25-only, ${info.written} docs indexed — searchable now); ${next}...`);
	};
	return {
		backgroundUpgrade,
		options: {
			...(methods ? { methods } : {}),
			...(ctx.flags["retry-failed"] === true ? { retrySkipped: true } : {}),
			...(tierOverride === undefined ? {} : { tierOverride }),
			...(progressive ? { progressive: true } : { progressive: false }),
			...(backgroundUpgrade ? { stage1Only: true } : {}),
			onStage1Ready,
			signal,
		},
	};
}

export function spawnBackgroundMinSyncUpgrade(
	ctx: CommandContext,
	workspacePath: string,
	options: { readonly lite?: boolean } = {},
): boolean {
	if (process.env.AUTORAG_DISABLE_BACKGROUND_UPGRADE === "1") return false;
	const entry = process.argv[1];
	if (!entry) return false;
	const autoragDir = join(workspacePath, ".autorag");
	mkdirSync(autoragDir, { recursive: true });
	const logPath = join(autoragDir, "upgrade.log");
	const args: string[] = [entry];
	if (options.lite === true) args.push("lite");
	args.push("refresh", "--method", "minsync", "--no-progressive");
	for (const key of ["config", "workspace", "search-paths", "memory-path"] as const) {
		const value = ctx.flags[key];
		if (typeof value === "string" && value.length > 0) {
			args.push(`--${key}`, value);
		}
	}
	const outFd = openSync(logPath, "a");
	try {
		const child = spawn(process.execPath, args, {
			cwd: ctx.cwd,
			env: { ...process.env, AUTORAG_STAGE2_UPGRADE: "1" },
			detached: true,
			stdio: ["ignore", outFd, outFd],
			windowsHide: true,
		});
		child.unref();
		return true;
	} finally {
		closeSync(outFd);
	}
}

export async function runRefresh(ctx: CommandContext): Promise<number> {
	const stop = abortOnSignal();
	try {
		const config = resolveConfig({ flags: ctx.flags, cwd: ctx.cwd });
		const agent = new AutoRAGAgent(buildAgentOptions(config));
		const methods = parseMethodFlag(ctx.flags.method);
		const { options, backgroundUpgrade } = buildProgressiveRefreshOptions(ctx, stop.signal, methods);
		let result = await agent.refresh(ctx.flags.force === true, options);
		if (
			process.env.AUTORAG_STAGE2_UPGRADE === "1" &&
			result.minsync?.ok === false &&
			result.tier === "full" &&
			result.minsync.diagnostics?.some((d) => d.code === "embedder-unavailable")
		) {
			result = await agent.refresh(false, {
				methods: ["minsync"],
				tierOverride: "sparse+bm25",
				progressive: false,
				signal: stop.signal,
			});
		}
		if (backgroundUpgrade && result.pendingUpgradeTier !== undefined) {
			spawnBackgroundMinSyncUpgrade(ctx, config.workspacePath);
		}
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

const ALL_METHOD_NAMES = ["all", "minsync", "parsed", "visual", "audio", "datasources", "lightfind", "dupey"] as const;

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
		return ["parsed", "minsync", "datasources", "lightfind"] as const;
	}
	const order: readonly RefreshMethod[] = [
		"parsed",
		"visual",
		"audio",
		"minsync",
		"datasources",
		"lightfind",
		"dupey",
	];
	const seen = new Set<RefreshMethod>();
	for (const m of order) {
		if (entries.includes(m)) seen.add(m);
	}
	return [...seen];
}
