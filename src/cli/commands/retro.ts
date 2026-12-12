import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import type { Api, AssistantMessage, Model, ProviderHeaders } from "@earendil-works/pi-ai";
import { completeSimple } from "@earendil-works/pi-ai/compat";
import { getAgentDir } from "@earendil-works/pi-coding-agent";
import { createAutoRAGLite } from "../../core.ts";
import { isParsedRefreshComplete } from "../../mirror/paths.ts";
import { redactSecrets, secretRedactionEnabled } from "../../privacy/index.ts";
import { parseTimeWindow, TimeWindowError } from "../../retrieval/time-window.ts";
import {
	buildRetroReport,
	collectRetroEvidence,
	DEFAULT_RETRO_PROBE_TOP_K,
	DEFAULT_RETRO_PROBES,
	type GitHubPreflight,
	type GitHubPublishRequest,
	type GitHubPublishResult,
	type GitHubTarget,
	lastCompletedRange,
	parseGitHubRepo,
	parseRetroGranularity,
	parseRetroLanguage,
	preflightGitHub,
	publishGitHubFile,
	publishVelogPost,
	type RetroCompleter,
	type RetroGranularity,
	RetroLanguageError,
	type RetroLanguageOption,
	RetroPeriodError,
	type RetroPeriodSummary,
	type RetroReport,
	type RetroRetriever,
	renderRetroMarkdown,
	resolveRetroLanguage,
	retroFileName,
	retroPost,
	retroRepoFile,
	splitRetroPeriods,
	summarizeRetroPeriod,
	todayRange,
	type VelogPostRequest,
	type VelogPostResult,
} from "../../retro/index.ts";
import {
	type CliConfig,
	ConfigError,
	DEFAULT_GITHUB_TOKEN_ENV,
	DEFAULT_VELOG_ACCESS_TOKEN_ENV,
	DEFAULT_VELOG_REFRESH_TOKEN_ENV,
	type ResolvedAgentModelDetailed,
	resolveAgentModelDetailed,
} from "../config.ts";
import { renderError } from "../output.ts";
import type { CommandContext } from "./types.ts";

export const RETRO_USAGE =
	"Usage: autorag retro (--since ISO --until ISO | --today | --last day|week|month) [--by month|week|day] [--lang auto|ko|en] [--output FILE | --output-dir DIR] [--publish velog|github [--public]]";

const RETRO_SUMMARY_MAX_TOKENS = 2048;

export interface RetroSource {
	readonly config: CliConfig;
	readonly retrieve: RetroRetriever;
}

export interface RetroDeps {
	readonly openSource?: (ctx: CommandContext) => RetroSource;
	readonly isIndexReady?: (workspacePath: string) => boolean;
	readonly createCompleter?: (config: CliConfig) => Promise<RetroCompleter>;
	readonly now?: () => number;
	readonly env?: NodeJS.ProcessEnv;
	readonly publishVelog?: (request: VelogPostRequest) => Promise<VelogPostResult>;
	readonly publishGitHub?: (request: GitHubPublishRequest) => Promise<GitHubPublishResult>;
	readonly preflightGitHub?: (target: GitHubTarget) => Promise<GitHubPreflight>;
	readonly isInteractive?: () => boolean;
	readonly ghAuthToken?: (hostname: string) => string | undefined;
}

export const RETRO_PUBLISH_TARGETS = ["velog", "github"] as const;

type RetroPublishPlan =
	| ({ readonly target: "velog" } & Omit<VelogPostRequest, "title" | "body" | "tags" | "urlSlug">)
	| ({ readonly target: "github" } & Omit<GitHubPublishRequest, "path" | "content" | "message">);

type RetroPublished =
	| ({ readonly target: "velog" } & VelogPostResult)
	| ({ readonly target: "github" } & GitHubPublishResult);

interface RetroRange {
	readonly since: number;
	readonly until: number;
	readonly granularity: RetroGranularity;
}

type RetroOutputPlan =
	| { readonly kind: "stdout" }
	| { readonly kind: "file"; readonly path: string }
	| { readonly kind: "skip"; readonly path: string };

class RetroUsageError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "RetroUsageError";
	}
}

export interface RetroModelTarget {
	readonly model: Model<Api>;
	readonly apiKey?: string;
	readonly headers?: ProviderHeaders;
}

export class RetroCredentialError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "RetroCredentialError";
	}
}

function defaultOpenSource(ctx: CommandContext): RetroSource {
	const lite = createAutoRAGLite({ flags: ctx.flags, cwd: ctx.cwd, readOnly: true });
	return { config: lite.config, retrieve: (query, options) => lite.retrieve(query, options) };
}

export function createModelRetroCompleter(target: RetroModelTarget, signal?: AbortSignal): RetroCompleter {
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
				...(target.headers !== undefined ? { headers: target.headers } : {}),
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

export function missingRetroCredentialMessage(
	resolved: ResolvedAgentModelDetailed,
	authPath: string = join(getAgentDir(), "auth.json"),
): string {
	const { model, role } = resolved;
	const checked = [`no stored credential for provider "${model.provider}" in ${authPath}`];
	if (role.auth.envName !== undefined) checked.push(`${role.auth.envName} is not set`);
	const lines = [`Retro summary model ${model.provider}/${model.id} has no credential: ${checked.join(", ")}.`];
	if (resolved.storedAuthError !== undefined) {
		lines.push(`Stored credential lookup failed: ${resolved.storedAuthError}`);
	}
	lines.push("Sign in again, set the key, or pass --evidence-only to skip summaries.");
	return lines.join("\n");
}

export function retroModelTarget(resolved: ResolvedAgentModelDetailed): RetroModelTarget {
	if (!resolved.role.auth.present) throw new RetroCredentialError(missingRetroCredentialMessage(resolved));
	const apiKey = resolved.apiKey ?? resolved.providerApiKeys?.[resolved.model.provider];
	return {
		model: resolved.model,
		...(apiKey !== undefined ? { apiKey } : {}),
		...(resolved.headers !== undefined ? { headers: resolved.headers } : {}),
	};
}

async function defaultCreateCompleter(config: CliConfig): Promise<RetroCompleter> {
	return createModelRetroCompleter(retroModelTarget(await resolveAgentModelDetailed(config)));
}

function stringFlag(value: string | boolean | undefined): string | undefined {
	return typeof value === "string" && value.trim() !== "" ? value : undefined;
}

function parseRange(ctx: CommandContext, nowMs: number): RetroRange {
	if (ctx.flags.today === true) {
		if (ctx.flags.since !== undefined || ctx.flags.until !== undefined || ctx.flags.last !== undefined) {
			throw new RetroUsageError(`--today cannot be combined with --since, --until, or --last.\n${RETRO_USAGE}`);
		}
		const granularity = ctx.flags.by === undefined ? "day" : parseRetroGranularity(ctx.flags.by);
		return { ...todayRange(nowMs), granularity };
	}
	const last = ctx.flags.last;
	if (last !== undefined) {
		if (ctx.flags.since !== undefined || ctx.flags.until !== undefined) {
			throw new RetroUsageError(`--last cannot be combined with --since or --until.\n${RETRO_USAGE}`);
		}
		const lastGranularity = parseRetroGranularity(last, "--last");
		const granularity = ctx.flags.by === undefined ? lastGranularity : parseRetroGranularity(ctx.flags.by);
		return { ...lastCompletedRange(lastGranularity, nowMs), granularity };
	}
	const window = parseTimeWindow({ since: stringFlag(ctx.flags.since), until: stringFlag(ctx.flags.until) });
	if (window?.since === undefined || window.until === undefined) {
		throw new RetroUsageError(
			`Give --since and --until (e.g. --since 2026-01-01 --until 2027-01-01), --today, or --last day|week|month.\n${RETRO_USAGE}`,
		);
	}
	return { since: window.since, until: window.until, granularity: parseRetroGranularity(ctx.flags.by) };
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

function planOutput(ctx: CommandContext, range: RetroRange): RetroOutputPlan {
	const output = stringFlag(ctx.flags.output);
	const outputDir = stringFlag(ctx.flags["output-dir"]);
	if (output !== undefined && outputDir !== undefined) {
		throw new RetroUsageError("Give --output or --output-dir, not both.");
	}
	const force = ctx.flags.force === true;
	if (outputDir !== undefined) {
		const path = resolve(ctx.cwd, outputDir, retroFileName(range.since, range.until));
		return existsSync(path) && !force ? { kind: "skip", path } : { kind: "file", path };
	}
	if (output === undefined) return { kind: "stdout" };
	const path = resolve(ctx.cwd, output);
	if (existsSync(path) && !force) {
		throw new RetroUsageError(`Refusing to overwrite ${path}; pass --force to replace it.`);
	}
	return { kind: "file", path };
}

function velogOptInMessage(): string {
	return [
		"--publish velog sends the retrospective (without the source list) to velog.io, so it needs an explicit opt-in.",
		'Add "publish": { "velog": {} } to config.json, then export the velog login cookies:',
		`  ${DEFAULT_VELOG_ACCESS_TOKEN_ENV} (cookie access_token) and ${DEFAULT_VELOG_REFRESH_TOKEN_ENV} (cookie refresh_token).`,
	].join("\n");
}

function githubOptInMessage(): string {
	return [
		"--publish github writes the retrospective (without the source list) to a GitHub repository, so it needs an explicit opt-in.",
		'Add "publish": { "github": { "repo": "owner/name" } } to config.json. The token comes from',
		`  ${DEFAULT_GITHUB_TOKEN_ENV}, or from \`gh auth token\` when ${DEFAULT_GITHUB_TOKEN_ENV} is not set.`,
	].join("\n");
}

export const GH_AUTH_TOKEN_TIMEOUT_MS = 5_000;

export function githubHostname(apiBase: string): string {
	const host = new URL(apiBase).hostname;
	return host === "api.github.com" ? "github.com" : host;
}

function defaultGhAuthToken(hostname: string): string | undefined {
	try {
		const token = execFileSync("gh", ["auth", "token", "--hostname", hostname], {
			encoding: "utf8",
			stdio: ["ignore", "pipe", "ignore"],
			timeout: GH_AUTH_TOKEN_TIMEOUT_MS,
		}).trim();
		return token === "" ? undefined : token;
	} catch {
		return undefined;
	}
}

function githubToken(
	env: NodeJS.ProcessEnv,
	github: { readonly tokenEnv: string; readonly apiBase: string; readonly repo: string },
	deps: RetroDeps,
): string {
	const fromEnv = env[github.tokenEnv]?.trim();
	if (fromEnv !== undefined && fromEnv !== "") return fromEnv;
	const hostname = githubHostname(github.apiBase);
	const fromGh = (deps.ghAuthToken ?? defaultGhAuthToken)(hostname);
	if (fromGh !== undefined) return fromGh;
	throw new RetroCredentialError(
		`${github.tokenEnv} is not set and \`gh auth token --hostname ${hostname}\` returned no token. ` +
			`Run \`gh auth login\`, or export a token with contents write access to ${github.repo} in ${github.tokenEnv}.`,
	);
}

function requiredEnv(env: NodeJS.ProcessEnv, name: string, hint: string): string {
	const value = env[name]?.trim();
	if (value === undefined || value === "") throw new RetroCredentialError(`${name} is not set. ${hint}`);
	return value;
}

function planPublish(
	ctx: CommandContext,
	config: CliConfig,
	env: NodeJS.ProcessEnv,
	deps: RetroDeps,
): RetroPublishPlan | undefined {
	const target = ctx.flags.publish;
	const makePublic = ctx.flags.public === true;
	if (target === undefined) {
		if (makePublic) throw new RetroUsageError("--public only applies with --publish velog|github.");
		return undefined;
	}
	if (target === "velog") {
		const velog = config.publish?.velog;
		if (velog === undefined) throw new RetroUsageError(velogOptInMessage());
		const accessToken = requiredEnv(
			env,
			velog.accessTokenEnv,
			"Copy the access_token cookie from a logged-in velog.io browser session into it.",
		);
		const refreshToken = env[velog.refreshTokenEnv]?.trim();
		return {
			target,
			endpoint: velog.endpoint,
			credentials: { accessToken, ...(refreshToken ? { refreshToken } : {}) },
			isPrivate: !makePublic,
		};
	}
	if (target === "github") {
		const github = config.publish?.github;
		const repo = github === undefined ? undefined : parseGitHubRepo(github.repo);
		if (github === undefined || repo === undefined) throw new RetroUsageError(githubOptInMessage());
		const token = githubToken(env, github, deps);
		return {
			target,
			apiBase: github.apiBase,
			token,
			repo,
			...(github.branch === undefined ? {} : { branch: github.branch }),
			folder: github.folder,
			allowPublicRepo: makePublic || github.allowPublicRepo,
			overwrite: ctx.flags.force === true,
		};
	}
	throw new RetroUsageError(
		`Invalid --publish value: "${String(target)}". Use one of: ${RETRO_PUBLISH_TARGETS.join(", ")}.`,
	);
}

function folderConfirmer(
	ctx: CommandContext,
	deps: RetroDeps,
): ((folder: string, repo: string, branch: string) => Promise<boolean>) | undefined {
	const prompt = ctx.promptYesNo;
	const interactive = (deps.isInteractive ?? (() => process.stdin.isTTY === true))();
	if (prompt === undefined || ctx.json || !interactive) return undefined;
	return (folder, repo, branch) =>
		prompt(`${repo} (${branch}) has no folder "${folder}". Create it and put the retrospective there?`);
}

function githubTarget(
	plan: RetroPublishPlan & { target: "github" },
	ctx: CommandContext,
	deps: RetroDeps,
): GitHubTarget {
	const { target: _target, ...request } = plan;
	const confirmCreateFolder = folderConfirmer(ctx, deps);
	return { ...request, ...(confirmCreateFolder === undefined ? {} : { confirmCreateFolder }) };
}

async function runPublish(
	plan: RetroPublishPlan,
	report: RetroReport,
	ctx: CommandContext,
	deps: RetroDeps,
	preflight: GitHubPreflight | undefined,
): Promise<RetroPublished> {
	if (plan.target === "velog") {
		const { target, ...request } = plan;
		return { target, ...(await (deps.publishVelog ?? publishVelogPost)({ ...request, ...retroPost(report) })) };
	}
	const request = githubTarget(plan, ctx, deps);
	return {
		target: plan.target,
		...(await (deps.publishGitHub ?? publishGitHubFile)({
			...request,
			...retroRepoFile(report, request.folder),
			...(preflight === undefined ? {} : { preflight }),
		})),
	};
}

function publishedLine(published: RetroPublished): string {
	return `retro: published to ${published.target} (${published.isPrivate ? "private" : "public"}) ${published.url}`;
}

function isUsageError(error: unknown): boolean {
	return (
		error instanceof RetroUsageError ||
		error instanceof RetroPeriodError ||
		error instanceof RetroLanguageError ||
		error instanceof TimeWindowError ||
		error instanceof ConfigError
	);
}

export async function runRetro(ctx: CommandContext, deps: RetroDeps = {}): Promise<number> {
	const fail = (error: unknown): number => {
		ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
		return isUsageError(error) ? 2 : 1;
	};

	let range: RetroRange;
	let probeTopK: number;
	let plan: RetroOutputPlan;
	try {
		range = parseRange(ctx, (deps.now ?? Date.now)());
		probeTopK = parseProbeTopK(ctx.flags["top-k"]);
		plan = planOutput(ctx, range);
	} catch (error) {
		return fail(error);
	}

	if (plan.kind === "skip") {
		ctx.stdout(
			ctx.json
				? JSON.stringify({ ok: true, skipped: true, output: plan.path })
				: `retro: ${plan.path} already exists; skipped (pass --force to replace it)`,
		);
		return 0;
	}
	const target = plan.kind === "file" ? plan.path : undefined;
	const granularity = range.granularity;

	let source: RetroSource;
	try {
		source = (deps.openSource ?? defaultOpenSource)(ctx);
	} catch (error) {
		return fail(error);
	}

	let periods: ReturnType<typeof splitRetroPeriods>;
	let languageOption: RetroLanguageOption;
	let publish: RetroPublishPlan | undefined;
	try {
		languageOption = parseRetroLanguage(ctx.flags.lang);
		publish = planPublish(ctx, source.config, deps.env ?? process.env, deps);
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
		let preflight: GitHubPreflight | undefined;
		if (publish?.target === "github") {
			progress(`retro: checking github ${publish.repo.owner}/${publish.repo.name}`);
			preflight = await (deps.preflightGitHub ?? preflightGitHub)(githubTarget(publish, ctx, deps));
		}
		const scope = stringFlag(ctx.flags.scope);
		const collection = await collectRetroEvidence({
			retrieve: source.retrieve,
			periods,
			probes,
			probeTopK,
			...(scope === undefined ? {} : { scope }),
			onPeriod: (period, index) => progress(`retro: collecting ${period.label} (${index + 1}/${periods.length})`),
		});

		const language = resolveRetroLanguage(
			languageOption,
			collection.periods.flatMap((entry) => entry.evidence.map((item) => item.content)),
		);
		let summaries: Map<string, RetroPeriodSummary> | undefined;
		if (completer !== undefined) {
			summaries = new Map();
			for (const [index, entry] of collection.periods.entries()) {
				progress(`retro: summarizing ${entry.period.label} (${index + 1}/${collection.periods.length})`);
				summaries.set(
					entry.period.label,
					await summarizeRetroPeriod(completer, entry.period, entry.evidence, language),
				);
			}
		}

		const report = buildRetroReport({
			since: range.since,
			until: range.until,
			granularity,
			language,
			probes,
			collection,
			...(summaries === undefined ? {} : { summaries }),
		});
		const markdown = renderRetroMarkdown(report);

		if (target !== undefined) {
			mkdirSync(dirname(target), { recursive: true });
			writeFileSync(target, markdown, "utf8");
		}
		let published: RetroPublished | undefined;
		if (publish !== undefined) {
			progress(`retro: publishing to ${publish.target}`);
			published = await runPublish(publish, report, ctx, deps, preflight);
		}
		if (ctx.json) {
			ctx.stdout(
				JSON.stringify(
					{
						...report,
						...(target === undefined ? {} : { output: target }),
						...(published === undefined ? {} : { published }),
					},
					null,
					2,
				),
			);
		} else {
			if (target !== undefined) ctx.stdout(`retro: wrote ${target}`);
			else ctx.stdout(markdown.trimEnd());
			if (published !== undefined) {
				const line = publishedLine(published);
				if (target === undefined) ctx.stderr(line);
				else ctx.stdout(line);
			}
		}
		return 0;
	} catch (error) {
		return fail(error);
	}
}
