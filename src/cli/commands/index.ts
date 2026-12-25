import { existsSync, lstatSync, rmSync } from "node:fs";
import { join, resolve, sep } from "node:path";
import { AutoRAGAgent, type AutoRAGRefreshResult, type RefreshMethod } from "../../agent/agent.ts";
import { removeRefreshProgress } from "../../agent/refresh-progress.ts";
import { MINSYNC_SUBDIR } from "../../minsync/paths.ts";
import { PARSED_MIRROR_SUBDIR, refreshReadinessPath } from "../../mirror/paths.ts";
import { buildAgentOptions, type CliConfig, resolveConfig } from "../config.ts";
import { renderError, renderIndex } from "../output.ts";
import { abortOnSignal, SIGNAL_EXIT_CODES } from "../signal-abort.ts";
import { buildProgressiveRefreshOptions, parseMethodFlag, spawnBackgroundMinSyncUpgrade } from "./refresh.ts";
import type { CommandContext } from "./types.ts";

const ALL_RESET_TARGETS = [PARSED_MIRROR_SUBDIR, MINSYNC_SUBDIR] as const;
const ALL_RESET_TARGET_NAMES = ["parsed", "minsync"] as const;

export async function runIndex(ctx: CommandContext): Promise<number> {
	const sub = ctx.positionals[0];
	if (sub !== "reset" && sub !== "rebuild") {
		ctx.stderr(renderError(new Error("Usage: autorag index <reset|rebuild> [--yes] [--method]"), { json: ctx.json }));
		return 2;
	}

	let config: CliConfig;
	try {
		config = resolveConfig({ flags: ctx.flags, cwd: ctx.cwd });
	} catch (error) {
		ctx.stderr(renderError(error, { json: ctx.json }));
		return 2;
	}

	const methods = parseMethodFlag(ctx.flags.method);
	const { targetNames, targetSubdirs, refreshMethods } = resolveResetScope(methods);

	const autoragDir = resolve(config.workspacePath, ".autorag");
	const targets = targetSubdirs.map((subdir) => resolve(config.workspacePath, subdir));

	for (const dir of [autoragDir, ...targets]) {
		if (existsSync(dir) && lstatSync(dir).isSymbolicLink()) {
			ctx.stderr(
				renderError(new Error("Refusing to reset: an index path is a symlink, not a real directory."), {
					json: ctx.json,
				}),
			);
			return 1;
		}
	}

	for (const target of targets) {
		if (!isWithin(target, autoragDir)) {
			ctx.stderr(renderError(new Error(`Refusing to reset target outside .autorag: ${target}`), { json: ctx.json }));
			return 1;
		}
	}

	if (!ctx.flags.yes) {
		if (ctx.promptYesNo) {
			const ok = await ctx.promptYesNo(
				`Reset the ${targetNames.join(", ")} indexes under ${join(config.workspacePath, ".autorag")}?`,
			);
			if (!ok) {
				ctx.stderr(renderError(new Error("Reset declined."), { json: ctx.json }));
				return 2;
			}
		} else {
			ctx.stderr(
				renderError(new Error("Reset requires --yes or an interactive terminal (declined)."), { json: ctx.json }),
			);
			return 2;
		}
	}

	const resetIndexes = () => {
		for (const target of targets) {
			rmSync(target, { recursive: true, force: true });
		}
		if (sub === "reset" || targetSubdirs.includes(PARSED_MIRROR_SUBDIR) || targetSubdirs.includes(MINSYNC_SUBDIR)) {
			rmSync(refreshReadinessPath(config.workspacePath), { force: true });
			removeRefreshProgress(config.workspacePath);
		}
	};

	if (sub === "reset") {
		resetIndexes();
		ctx.stdout(renderIndex({ action: "reset", removed: [...targetNames] }, { json: ctx.json }));
		return 0;
	}

	const stop = abortOnSignal();
	let rebuilt: AutoRAGRefreshResult;
	try {
		const { options, backgroundUpgrade } = buildProgressiveRefreshOptions(ctx, stop.signal, refreshMethods);
		const agent = new AutoRAGAgent(buildAgentOptions(config));
		resetIndexes();
		rebuilt = await agent.refresh(true, options);
		if (backgroundUpgrade && rebuilt.pendingUpgradeTier !== undefined) {
			spawnBackgroundMinSyncUpgrade(ctx, config.workspacePath);
		}
	} catch (error) {
		ctx.stderr(renderError(error, { json: ctx.json }));
		return stop.received === undefined ? 1 : SIGNAL_EXIT_CODES[stop.received];
	} finally {
		stop.dispose();
	}

	ctx.stdout(renderIndex({ action: "rebuild", removed: [...targetNames], rebuilt }, { json: ctx.json }));
	return 0;
}

function resolveResetScope(methods: readonly RefreshMethod[] | undefined): {
	targetNames: readonly string[];
	targetSubdirs: readonly string[];
	refreshMethods: readonly RefreshMethod[] | undefined;
} {
	if (methods === undefined) {
		return {
			targetNames: ALL_RESET_TARGET_NAMES,
			targetSubdirs: ALL_RESET_TARGETS,
			refreshMethods: undefined,
		};
	}
	const subdirs: string[] = [];
	const names: string[] = [];
	const refresh: RefreshMethod[] = [];
	const addTarget = (name: string, subdir: string): void => {
		if (names.includes(name)) return;
		names.push(name);
		subdirs.push(subdir);
	};
	for (const m of methods) {
		refresh.push(m);
		if (m === "parsed") {
			addTarget("parsed", PARSED_MIRROR_SUBDIR);
		} else if (m === "minsync") {
			addTarget("minsync", MINSYNC_SUBDIR);
		}
	}
	return {
		targetNames: names,
		targetSubdirs: subdirs,
		refreshMethods: refresh,
	};
}

function isWithin(target: string, base: string): boolean {
	const prefix = base.endsWith(sep) ? base : `${base}${sep}`;
	return target === base || target.startsWith(prefix);
}
