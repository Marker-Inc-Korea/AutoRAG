import type { AutoRAGRefreshResult } from "../../agent/agent.ts";
import { windowNotice } from "../../agent/time-window-tool.ts";
import { createAutoRAGLite } from "../../core.ts";
import { isParsedRefreshComplete } from "../../mirror/paths.ts";
import { parseTimeWindow, TimeWindowError } from "../../retrieval/time-window.ts";
import type { RetrievalUnsearchedSurface, RetrievalWindowReport } from "../../retrieval/types.ts";
import { renderError } from "../output.ts";
import type { CommandContext } from "./types.ts";

export interface LiteRetrieveEnvelope {
	readonly ok: true;
	readonly query: string;
	readonly stale: boolean;
	readonly results: readonly LiteRetrieveResultItem[];
	readonly unsearched: readonly LiteRetrieveUnsearched[];
	readonly window?: LiteRetrieveWindow;

	readonly diagnostics: readonly LiteRetrieveDiagnostic[];
}

export interface LiteRetrieveWindow {
	readonly since?: string;
	readonly until?: string;
	readonly examined: number;
	readonly matched: number;
	readonly untimed: number;
	readonly ceilingHit: boolean;
	readonly fetchDepth: number;
}

export interface LiteRetrieveUnsearched {
	readonly surface: string;
	readonly methods: readonly string[];
	readonly reason: string;
}

export interface LiteRetrieveResultItem {
	readonly number: number;
	readonly source: string;
	readonly method: string;
	readonly score: number;
	readonly metadata: Record<string, unknown>;
	readonly content: string;
}

export interface LiteRetrieveDiagnostic {
	readonly code: string;
	readonly severity: string;
	readonly message: string;
	readonly source?: string;
	readonly reason?: string;
	readonly action?: string;
}

interface IndexNotReadyEnvelope {
	readonly ok: false;
	readonly query: string;
	readonly diagnostics: readonly {
		readonly code: "index-not-ready";
		readonly severity: "error";
		readonly message: string;
		readonly source?: string;
		readonly reason?: string;
		readonly action?: string;
	}[];
}

interface RejectionEnvelope {
	readonly ok: false;
	readonly error: string;
}

interface LiteRetrieveOptions {
	topK?: number;
	scope?: string;
	since?: number;
	until?: number;
}

function parseIntOptional(value: string | boolean | undefined): number | undefined {
	if (typeof value !== "string" || value.trim() === "") return undefined;
	const parsed = Number(value);
	if (!Number.isFinite(parsed)) return undefined;
	return Math.trunc(parsed);
}

function buildRetrieveOptions(flags: CommandContext["flags"]): LiteRetrieveOptions {
	const options: LiteRetrieveOptions = {};
	const topK = parseIntOptional(flags["top-k"]);
	if (topK !== undefined) options.topK = topK;
	if (typeof flags.scope === "string" && flags.scope.trim() !== "") options.scope = flags.scope;
	return options;
}

function parseTopK(
	value: string | boolean | undefined,
): { readonly kind: "ok"; readonly value: number | undefined } | { readonly kind: "reject"; readonly error: string } {
	if (value === undefined || value === true || value === false) return { kind: "ok", value: undefined };
	const parsed = Number(value);
	if (!Number.isFinite(parsed) || !Number.isInteger(parsed)) {
		return { kind: "reject", error: `Invalid --top-k value: "${String(value)}". Must be a positive integer.` };
	}
	if (parsed < 1) {
		return { kind: "reject", error: `Invalid --top-k value: ${parsed}. Must be a positive integer.` };
	}
	return { kind: "ok", value: parsed };
}

function diagnosticProjection(d: {
	readonly code: string;
	readonly severity: string;
	readonly message: string;
	readonly source?: string;
	readonly reason?: string;
	readonly action?: string;
}): LiteRetrieveDiagnostic {
	const out: LiteRetrieveDiagnostic = {
		code: d.code,
		severity: d.severity,
		message: d.message,
	};
	if (d.source !== undefined) {
		(out as { source: string }).source = d.source;
	}
	if (d.reason !== undefined) {
		(out as { reason: string }).reason = d.reason;
	}
	if (d.action !== undefined) {
		(out as { action: string }).action = d.action;
	}
	return out;
}

function windowProjection(report: RetrievalWindowReport): LiteRetrieveWindow {
	return {
		...(report.since === undefined ? {} : { since: new Date(report.since).toISOString() }),
		...(report.until === undefined ? {} : { until: new Date(report.until).toISOString() }),
		examined: report.examined,
		matched: report.matched,
		untimed: report.untimed,
		ceilingHit: report.ceilingHit,
		fetchDepth: report.fetchDepth,
	};
}

function unsearchedProjection(entry: RetrievalUnsearchedSurface): LiteRetrieveUnsearched {
	return { surface: entry.surface, methods: [...entry.methods], reason: entry.reason };
}

function renderLiteRetrieveJson(envelope: LiteRetrieveEnvelope | IndexNotReadyEnvelope | RejectionEnvelope): string {
	return JSON.stringify(envelope, null, 2);
}

function renderLiteRetrieveHuman(envelope: LiteRetrieveEnvelope | IndexNotReadyEnvelope, debug: boolean): string {
	const lines: string[] = [];
	if (!envelope.ok) {
		lines.push(`error: index not ready`);
		for (const d of envelope.diagnostics) {
			lines.push(`  diagnostic: [${d.severity}] ${d.code}: ${d.message}`);
		}
		return lines.join("\n");
	}
	const okEnvelope = envelope;
	if (okEnvelope.stale) {
		lines.push("warning: index may be stale; run `autorag lite refresh` or pass --refresh to rebuild it");
	}
	for (const entry of okEnvelope.unsearched) {
		lines.push(`warning: not searched: ${entry.surface} (${entry.methods.join(", ")}): ${entry.reason}`);
	}
	if (okEnvelope.window !== undefined) {
		const { since, until, ...counts } = okEnvelope.window;
		lines.push(
			windowNotice(
				{
					...(since === undefined ? {} : { since: Date.parse(since) }),
					...(until === undefined ? {} : { until: Date.parse(until) }),
					...counts,
				},
				okEnvelope.results.length,
			) ?? "",
		);
	}
	if (okEnvelope.results.length === 0) {
		lines.push("retrieve: no results");
	} else {
		lines.push("results:");
		for (const r of okEnvelope.results) {
			lines.push(`  ${r.number}. source: ${r.source} | method: ${r.method} | score: ${r.score}`);
			if (r.content.length > 0) {
				lines.push(`     ${r.content.slice(0, 200)}`);
			}
			if (debug) {
				lines.push(`     metadata: ${JSON.stringify(r.metadata)}`);
			}
		}
	}
	if (debug && okEnvelope.diagnostics.length > 0) {
		for (const d of okEnvelope.diagnostics) {
			lines.push(`  diagnostic: [${d.severity}] ${d.code}: ${d.message}`);
		}
	}
	return lines.join("\n");
}
function staleSourceDiagnostics(
	stale: readonly { readonly source: string; readonly reason?: string }[],
): LiteRetrieveDiagnostic[] {
	return stale.map((entry) => ({
		code: "stale-index",
		severity: "warning",
		message: `Index may be stale because source "${entry.source}" ${(entry.reason ?? "source-changed").replaceAll("-", " ")} since the last refresh. Run \`autorag lite refresh\` or pass --refresh to rebuild it.`,
		source: entry.source,
		reason: entry.reason ?? "source-changed",
		action: "refresh",
	}));
}

function refreshFailureDiagnostic(result: AutoRAGRefreshResult): LiteRetrieveDiagnostic | undefined {
	if (result.minsync === undefined || result.minsync.ok !== false) return undefined;
	const reason = result.minsync.reason;
	const lockHeld = result.minsync.diagnostics?.find((diagnostic) => diagnostic.code === "minsync-lock-held");
	if (lockHeld !== undefined) {
		return {
			code: "minsync-lock-held",
			severity: "warning",
			message: `MinSync was not refreshed during this run: ${lockHeld.message}`,
			...(reason === undefined ? {} : { reason }),
		};
	}
	return {
		code: "minsync-sync-failed",
		severity: "warning",
		message:
			reason === undefined
				? "MinSync was not refreshed during this run."
				: `MinSync was not refreshed during this run: ${reason}`,
		...(reason === undefined ? {} : { reason }),
	};
}

export async function runLiteRetrieve(ctx: CommandContext): Promise<number> {
	const query = ctx.positionals.join(" ").trim();
	if (query.length === 0) {
		ctx.stderr(
			renderError(
				new Error("Usage: autorag lite retrieve <query> [--top-k N] [--scope SCOPE] [--since ISO] [--until ISO]"),
				{
					json: ctx.json,
					debug: ctx.debug,
				},
			),
		);
		return 2;
	}

	const topKResult = parseTopK(ctx.flags["top-k"]);
	if (topKResult.kind === "reject") {
		const envelope: RejectionEnvelope = { ok: false, error: topKResult.error };
		ctx.stderr(renderLiteRetrieveJson(envelope));
		return 2;
	}

	let window: { readonly since?: number; readonly until?: number };
	try {
		window =
			parseTimeWindow({
				since: typeof ctx.flags.since === "string" ? ctx.flags.since : undefined,
				until: typeof ctx.flags.until === "string" ? ctx.flags.until : undefined,
			}) ?? {};
	} catch (error) {
		if (!(error instanceof TimeWindowError)) throw error;
		ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
		return 2;
	}
	if (
		(ctx.flags.since === true || ctx.flags.until === true) &&
		window.since === undefined &&
		window.until === undefined
	) {
		ctx.stderr(
			renderError(new Error("--since and --until need an ISO-8601 value, e.g. --since 2026-09-01."), {
				json: ctx.json,
				debug: ctx.debug,
			}),
		);
		return 2;
	}

	let lite: ReturnType<typeof createAutoRAGLite>;
	try {
		lite = createAutoRAGLite({ flags: ctx.flags, cwd: ctx.cwd });
	} catch (error) {
		ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
		return 2;
	}

	const workspacePath = lite.config.workspacePath;
	const parsedReady = isParsedRefreshComplete(workspacePath);
	if (!parsedReady) {
		const envelope: IndexNotReadyEnvelope = {
			ok: false,
			query,
			diagnostics: [
				{
					code: "index-not-ready",
					severity: "error",
					message:
						"Index has not been refreshed. Run `autorag lite refresh` or `autorag refresh` before retrieving.",
				},
			],
		};
		ctx.stdout(renderLiteRetrieveJson(envelope));
		return 2;
	}

	let refreshFailure: LiteRetrieveDiagnostic | undefined;
	if (ctx.flags.refresh === true) {
		try {
			refreshFailure = refreshFailureDiagnostic(await lite.refresh(false));
		} catch (error) {
			ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
			return 1;
		}
	}

	const statusPromise = lite.getRefreshStatus();
	const options = buildRetrieveOptions(ctx.flags);
	const startRetrieve = () =>
		lite
			.retrieve(query, {
				topK: topKResult.value ?? options.topK,
				scope: options.scope,
				...window,
			})
			.then(
				(retrieved) => ({ ok: true as const, retrieved }),
				(error: unknown) => ({ ok: false as const, error }),
			);
	const outcome = ctx.flags.strict === true ? undefined : startRetrieve();
	const refreshStatus = await statusPromise;
	const protocolFailure = refreshStatus.diagnostics.find((diagnostic) => diagnostic.reason === "unsupported_protocol");
	if (protocolFailure !== undefined) {
		ctx.stderr(renderError(new Error(protocolFailure.message), { json: ctx.json, debug: ctx.debug }));
		return 1;
	}
	const staleDiagnostics = refreshStatus.diagnostics.flatMap((diagnostic) =>
		diagnostic.code === "stale-index" && diagnostic.source !== undefined
			? [{ source: diagnostic.source, reason: diagnostic.reason }]
			: [],
	);
	if (staleDiagnostics.length > 0 && ctx.flags.strict === true) {
		const envelope: IndexNotReadyEnvelope = {
			ok: false,
			query,
			diagnostics: staleDiagnostics.map((stale) => ({
				code: "index-not-ready" as const,
				severity: "error" as const,
				message: `Index is stale because source "${stale.source}" ${stale.reason?.replaceAll("-", " ") ?? "changed"}. Run \`autorag lite refresh\` or \`autorag refresh\` to rebuild it.`,
				source: stale.source,
				reason: stale.reason ?? "source-changed",
				action: "refresh",
			})),
		};
		ctx.stdout(renderLiteRetrieveJson(envelope));
		return 2;
	}

	const settled = await (outcome ?? startRetrieve());
	if (!settled.ok) {
		ctx.stderr(renderError(settled.error, { json: ctx.json, debug: ctx.debug }));
		return 1;
	}
	const retrievalResult = settled.retrieved;

	const staleEnvelopeDiagnostics = staleSourceDiagnostics(staleDiagnostics);
	const diagnostics = [
		...(refreshFailure ? [refreshFailure] : []),
		...staleEnvelopeDiagnostics,
		...(retrievalResult.diagnostics ?? []).map(diagnosticProjection),
	];
	const results: LiteRetrieveResultItem[] = retrievalResult.results.map((r, i) => ({
		number: i + 1,
		source: r.source,
		method: typeof r.metadata.method === "string" ? r.metadata.method : "unknown",
		score: r.score,
		metadata: r.metadata,
		content: r.content,
	}));

	const envelope: LiteRetrieveEnvelope = {
		ok: true,
		query,
		stale: refreshStatus.stale,
		results,
		unsearched: retrievalResult.unsearched.map(unsearchedProjection),
		...(retrievalResult.window === undefined ? {} : { window: windowProjection(retrievalResult.window) }),
		diagnostics,
	};

	if (ctx.json) {
		ctx.stdout(renderLiteRetrieveJson(envelope));
	} else {
		ctx.stdout(renderLiteRetrieveHuman(envelope, ctx.debug));
	}
	return 0;
}
