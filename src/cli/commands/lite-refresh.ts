import { createAutoRAGLite } from "../../core.ts";
import { ConfigError } from "../config.ts";
import { refreshOk, renderError, renderRefresh } from "../output.ts";
import { abortOnSignal, SIGNAL_EXIT_CODES } from "../signal-abort.ts";
import { buildProgressiveRefreshOptions, parseMethodFlag, spawnBackgroundMinSyncUpgrade } from "./refresh.ts";
import type { CommandContext } from "./types.ts";

export async function runLiteRefresh(ctx: CommandContext): Promise<number> {
	const stop = abortOnSignal();
	try {
		const lite = createAutoRAGLite({ flags: ctx.flags, cwd: ctx.cwd });
		const methods = parseMethodFlag(ctx.flags.method);
		const force = ctx.flags.force === true || ctx.flags.full === true;
		const { options, backgroundUpgrade } = buildProgressiveRefreshOptions(ctx, stop.signal, methods);
		let result = await lite.refresh(force, options);
		if (
			process.env.AUTORAG_STAGE2_UPGRADE === "1" &&
			result.minsync?.ok === false &&
			result.tier === "full" &&
			result.minsync.diagnostics?.some((d) => d.code === "embedder-unavailable")
		) {
			result = await lite.refresh(false, {
				methods: ["minsync"],
				tierOverride: "sparse+bm25",
				progressive: false,
				signal: stop.signal,
			});
		}
		if (backgroundUpgrade && result.pendingUpgradeTier !== undefined) {
			spawnBackgroundMinSyncUpgrade(ctx, lite.config.workspacePath, { lite: true });
		}
		ctx.stdout(renderRefresh(result, { json: ctx.json, debug: ctx.debug }));
		return refreshOk(result) ? 0 : 1;
	} catch (error) {
		ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
		if (stop.received !== undefined) return SIGNAL_EXIT_CODES[stop.received];
		return error instanceof ConfigError ? 2 : 1;
	} finally {
		stop.dispose();
	}
}
