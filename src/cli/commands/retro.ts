import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import type { Api, AssistantMessage, Model, ProviderHeaders } from "@earendil-works/pi-ai";
import { completeSimple } from "@earendil-works/pi-ai/compat";
import { getAgentDir } from "@earendil-works/pi-coding-agent";
import { createAutoRAGLite } from "../../core.ts";
import { createPathExclusionMatcher } from "../../filesystem/path-exclusions.ts";
import { isParsedRefreshComplete } from "../../mirror/paths.ts";
import { redactSecrets, secretRedactionEnabled } from "../../privacy/index.ts";
import { parseTimeWindow, TimeWindowError } from "../../retrieval/time-window.ts";
import {
	buildRetroReport,
	collectRetroEvidence,
	createPrivateRepo,
	DEFAULT_RETRO_PROBE_TOP_K,
	defaultRetroProbes,
	extractGitKeywords,
	findGitRepos,
	findPublishRisks,
	type GitHubAuth,
	type GitHubFetch,
	type GitHubPreflight,
	type GitHubPublishRequest,
	type GitHubPublishResult,
	type GitHubRepoRef,
	type GitHubTarget,
	gitActivity,
	githubLogin,
	githubRepoVisibility,
	keywordProbes,
	lastCompletedRange,
	listPrivateRepos,
	parseGitHubRepo,
	parseRetroGranularity,
	parseRetroLanguage,
	parseRetroTopics,
	preflightGitHub,
	publishGitHubFile,
	type RetroCompleter,
	type RetroGranularity,
	RetroLanguageError,
	type RetroLanguageOption,
	RetroPeriodError,
	type RetroPeriodSummary,
	type RetroPublishFinding,
	type RetroRepoFile,
	type RetroRetriever,
	type RetroTopics,
	RetroTopicsError,
	renderRetroMarkdown,
	resolveRetroLanguage,
	retroFileName,
	retroRepoFile,
	splitRetroPeriods,
	summarizeRetroPeriod,
	todayRange,
} from "../../retro/index.ts";
import {
	type CliConfig,
	ConfigError,
	DEFAULT_GITHUB_API_BASE,
	DEFAULT_GITHUB_RETRO_FOLDER,
	DEFAULT_GITHUB_TOKEN_ENV,
	type ResolvedAgentModelDetailed,
	readRawConfigObject,
	resolveAgentModelDetailed,
	writeConfigObject,
} from "../config.ts";
import { renderError } from "../output.ts";
import type { CommandContext } from "./types.ts";

export const RETRO_USAGE =
	"Usage: autorag retro (--since ISO --until ISO | --today | --last day|week|month) [--by month|week|day] [--lang auto|ko|en] [--output FILE | --output-dir DIR] [--publish github [--public] [--yes] [--publish-file FILE]]";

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
	readonly publishGitHub?: (request: GitHubPublishRequest) => Promise<GitHubPublishResult>;
	readonly preflightGitHub?: (target: GitHubTarget) => Promise<GitHubPreflight>;
	readonly isInteractive?: () => boolean;
	readonly ghAuthToken?: (hostname: string) => string | undefined;
	readonly githubFetch?: GitHubFetch;
	readonly gitKeywords?: (config: CliConfig, since: number, until: number) => Promise<string[]>;
}

export const RETRO_PUBLISH_TARGETS = ["github"] as const;

type RetroPublishPlan = { readonly target: "github"; readonly confirmed: boolean } & Omit<
	GitHubPublishRequest,
	"path" | "content" | "message"
>;

type RetroPublished = { readonly target: "github" } & GitHubPublishResult;

interface RetroRange {
	readonly since: number;
	readonly until: number;
	readonly granularity: RetroGranularity;
}

type RetroOutputPlan =
	| { readonly kind: "stdout" }
	| { readonly kind: "file"; readonly path: string }
	| { readonly kind: "skip"; readonly path: string };

class RetroPublishDeclinedError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "RetroPublishDeclinedError";
	}
}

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

function repeated(ctx: CommandContext, key: string): string[] {
	const raw = ctx.repeatedFlags?.[key] ?? (typeof ctx.flags[key] === "string" ? [ctx.flags[key] as string] : []);
	return raw.map((value) => value.trim()).filter((value) => value.length > 0);
}

async function defaultGitKeywords(config: CliConfig, since: number, until: number): Promise<string[]> {
	const isExcluded = createPathExclusionMatcher(config.excludePaths ?? []);
	const repos = findGitRepos(config.searchPaths ?? [], isExcluded);
	return extractGitKeywords(await gitActivity(repos, since, until));
}

async function resolveProbes(
	ctx: CommandContext,
	config: CliConfig,
	topics: RetroTopics,
	range: RetroRange,
	deps: RetroDeps,
): Promise<readonly string[]> {
	const explicit = repeated(ctx, "query");
	if (explicit.length > 0) return explicit;
	const extra = [...(config.retro?.extraQueries ?? []), ...repeated(ctx, "extra-query")];
	const useGit = topics === "work" && config.retro?.gitTopics !== false && ctx.flags["no-git-topics"] !== true;
	const keywords = useGit ? await (deps.gitKeywords ?? defaultGitKeywords)(config, range.since, range.until) : [];
	return [...new Set([...defaultRetroProbes(topics), ...extra, ...keywordProbes(keywords)])];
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

function githubOptInMessage(): string {
	return [
		"--publish github writes the retrospective (without the source list) to a GitHub repository, so it needs an explicit opt-in.",
		"Run it in a terminal to pick one of your private repositories or create one, or",
		'add "publish": { "github": { "repo": "owner/name" } } to config.json. The token comes from',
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

export const NEW_REPO_CHOICE = "+ Create a new private repository";

function interactivePrompts(ctx: CommandContext, deps: RetroDeps) {
	const confirm = promptFor(ctx, deps);
	if (confirm === undefined || ctx.promptSelect === undefined || ctx.promptText === undefined) return undefined;
	return { select: ctx.promptSelect, input: ctx.promptText };
}

function saveRetroRepo(ctx: CommandContext, config: CliConfig, repo: string): void {
	const hint = `add "publish": { "github": { "repo": "${repo}" } } to your config to skip this question next time`;
	const path = config.configPath;
	if (path === undefined) {
		ctx.stderr(`retro: ${hint}`);
		return;
	}
	try {
		const raw = readRawConfigObject(path);
		const publish =
			typeof raw.publish === "object" && raw.publish !== null ? (raw.publish as Record<string, unknown>) : {};
		const github =
			typeof publish.github === "object" && publish.github !== null
				? (publish.github as Record<string, unknown>)
				: {};
		writeConfigObject(path, { ...raw, publish: { ...publish, github: { ...github, repo } } });
		ctx.stderr(`retro: saved publish.github.repo = ${repo} in ${path}`);
	} catch (error) {
		ctx.stderr(
			`retro: could not save the repository (${error instanceof Error ? error.message : String(error)}); ${hint}`,
		);
	}
}

async function chooseRepo(
	ctx: CommandContext,
	config: CliConfig,
	auth: GitHubAuth,
	allowPublic: boolean,
	deps: RetroDeps,
): Promise<GitHubRepoRef> {
	const prompts = interactivePrompts(ctx, deps);
	if (prompts === undefined) throw new RetroUsageError(githubOptInMessage());
	const fetchImpl = deps.githubFetch ?? fetch;
	const login = await githubLogin(auth, fetchImpl);
	const repos = await listPrivateRepos(auth, fetchImpl);
	let chosen: string | undefined;
	if (repos.length > 0) {
		const pick = await prompts.select("Which private GitHub repository should keep your retrospectives?", [
			...repos,
			NEW_REPO_CHOICE,
		]);
		if (pick === undefined) throw new RetroUsageError("Not publishing: no repository was chosen.");
		if (pick !== NEW_REPO_CHOICE) chosen = pick;
	}
	if (chosen === undefined) {
		const name = (await prompts.input("Name for a new private repository (name or owner/name)", "retro"))?.trim();
		if (name === undefined || name === "") throw new RetroUsageError("Not publishing: no repository name was given.");
		const ref = parseGitHubRepo(name.includes("/") ? name : `${login}/${name}`);
		if (ref === undefined) throw new RetroUsageError(`"${name}" is not a valid GitHub repository name.`);
		const visibility = await githubRepoVisibility(auth, ref, fetchImpl);
		if (visibility === "public" && !allowPublic) {
			throw new RetroUsageError(`${ref.owner}/${ref.name} already exists and is public; choose another name.`);
		}
		chosen =
			visibility === "missing" ? await createPrivateRepo(auth, ref, login, fetchImpl) : `${ref.owner}/${ref.name}`;
		if (visibility === "missing") ctx.stderr(`retro: created private repository ${chosen}`);
	}
	const ref = parseGitHubRepo(chosen);
	if (ref === undefined) throw new RetroUsageError(`"${chosen}" is not a valid GitHub repository name.`);
	saveRetroRepo(ctx, config, chosen);
	return ref;
}

async function planPublish(
	ctx: CommandContext,
	config: CliConfig,
	env: NodeJS.ProcessEnv,
	deps: RetroDeps,
): Promise<RetroPublishPlan | undefined> {
	const target = ctx.flags.publish;
	const makePublic = ctx.flags.public === true;
	if (target === undefined) {
		if (makePublic) throw new RetroUsageError("--public only applies with --publish github.");
		return undefined;
	}
	if (target === "github") {
		const github = config.publish?.github;
		if (github === undefined && interactivePrompts(ctx, deps) === undefined) {
			throw new RetroUsageError(githubOptInMessage());
		}
		const confirmed = ctx.flags.yes === true;
		if (!confirmed && promptFor(ctx, deps) === undefined) {
			throw new RetroUsageError(
				"--publish github shows what it will commit and asks before committing, so it needs a terminal. " +
					"Pass --yes for unattended runs (automation, --json); the check for local paths and personal data still blocks the commit.",
			);
		}
		const apiBase = github?.apiBase ?? DEFAULT_GITHUB_API_BASE;
		const allowPublicRepo = makePublic || github?.allowPublicRepo === true;
		const token = githubToken(
			env,
			{ tokenEnv: github?.tokenEnv ?? DEFAULT_GITHUB_TOKEN_ENV, apiBase, repo: github?.repo ?? "the repository" },
			deps,
		);
		const repo =
			(github === undefined ? undefined : parseGitHubRepo(github.repo)) ??
			(await chooseRepo(ctx, config, { apiBase, token }, allowPublicRepo, deps));
		return {
			target,
			confirmed,
			apiBase,
			token,
			repo,
			...(github?.branch === undefined ? {} : { branch: github.branch }),
			folder: github?.folder ?? DEFAULT_GITHUB_RETRO_FOLDER,
			allowPublicRepo,
			overwrite: ctx.flags.force === true,
		};
	}
	throw new RetroUsageError(
		`Invalid --publish value: "${String(target)}". Use one of: ${RETRO_PUBLISH_TARGETS.join(", ")}.`,
	);
}

function promptFor(
	ctx: CommandContext,
	deps: RetroDeps,
): ((question: string, detail?: string) => Promise<boolean>) | undefined {
	const prompt = ctx.promptYesNo;
	const interactive = (deps.isInteractive ?? (() => process.stdin.isTTY === true))();
	return prompt === undefined || ctx.json || !interactive ? undefined : prompt;
}

function folderConfirmer(
	ctx: CommandContext,
	deps: RetroDeps,
): ((folder: string, repo: string, branch: string) => Promise<boolean>) | undefined {
	const prompt = promptFor(ctx, deps);
	if (prompt === undefined) return undefined;
	return (folder, repo, branch) =>
		prompt(`${repo} (${branch}) has no folder "${folder}". Create it and put the retrospective there?`);
}

function githubTarget(plan: RetroPublishPlan, ctx: CommandContext, deps: RetroDeps): GitHubTarget {
	const { target: _target, confirmed: _confirmed, ...request } = plan;
	const confirmCreateFolder = folderConfirmer(ctx, deps);
	return { ...request, ...(confirmCreateFolder === undefined ? {} : { confirmCreateFolder }) };
}

function findingLines(findings: readonly RetroPublishFinding[]): string[] {
	return findings.map((finding) => `  line ${finding.line}: ${finding.label}`);
}

async function confirmPublish(
	plan: RetroPublishPlan,
	file: RetroRepoFile,
	findings: readonly RetroPublishFinding[],
	preflight: GitHubPreflight,
	ctx: CommandContext,
	deps: RetroDeps,
): Promise<boolean> {
	const destination = `${preflight.repo} (${preflight.isPrivate ? "private" : "public"}) ${file.path}`;
	if (plan.confirmed) {
		if (findings.length === 0) return true;
		throw new RetroPublishDeclinedError(
			[
				`Not publishing to ${destination}: the text may contain local paths or personal data.`,
				...findingLines(findings),
				"Run it in a terminal to review and decide, or remove these lines and publish the file with --publish-file.",
			].join("\n"),
		);
	}
	const prompt = promptFor(ctx, deps);
	if (prompt === undefined) throw new RetroUsageError("--publish github needs a terminal to confirm, or --yes.");
	const detail = [
		`This is what will be committed to ${destination}:`,
		"-----",
		file.content.trimEnd(),
		"-----",
		...(findings.length > 0
			? ["These lines may contain local paths or personal data:", ...findingLines(findings)]
			: []),
	].join("\n");
	const question =
		findings.length > 0 ? `Publish it to ${preflight.repo} anyway?` : `Publish it to ${preflight.repo}?`;
	if (await prompt(question, detail)) return true;
	ctx.stderr(
		`retro: not published to ${preflight.repo}. To edit it first, save it to a file, change it, and run: autorag retro --publish github --publish-file FILE`,
	);
	return false;
}

async function runPublish(
	plan: RetroPublishPlan,
	file: RetroRepoFile,
	ctx: CommandContext,
	deps: RetroDeps,
	preflight: GitHubPreflight | undefined,
): Promise<RetroPublished | undefined> {
	const request = githubTarget(plan, ctx, deps);
	const checked = preflight ?? (await (deps.preflightGitHub ?? preflightGitHub)(request));
	if (!(await confirmPublish(plan, file, findPublishRisks(file.content), checked, ctx, deps))) return undefined;
	return {
		target: plan.target,
		...(await (deps.publishGitHub ?? publishGitHubFile)({ ...request, ...file, preflight: checked })),
	};
}

function reviewedRepoFile(path: string, folder: string): RetroRepoFile {
	const content = readFileSync(path, "utf8");
	const heading = /^#\s+(.+)$/mu.exec(content)?.[1]?.trim();
	const name = basename(path);
	return { path: `${folder}/${name}`, content, message: `retro: ${heading ?? name}` };
}

async function runPublishFile(ctx: CommandContext, deps: RetroDeps, file: string): Promise<number> {
	const fail = (error: unknown): number => {
		ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
		return isUsageError(error) ? 2 : 1;
	};
	let plan: RetroPublishPlan | undefined;
	let repoFile: RetroRepoFile;
	try {
		const path = resolve(ctx.cwd, file);
		if (!existsSync(path)) throw new RetroUsageError(`--publish-file ${path} does not exist.`);
		const source = (deps.openSource ?? defaultOpenSource)(ctx);
		plan = await planPublish(ctx, source.config, deps.env ?? process.env, deps);
		if (plan === undefined) throw new RetroUsageError("--publish-file needs --publish github.");
		repoFile = reviewedRepoFile(path, plan.folder);
	} catch (error) {
		return fail(error);
	}
	try {
		const published = await runPublish(plan, repoFile, ctx, deps, undefined);
		if (ctx.json)
			ctx.stdout(JSON.stringify({ ok: true, ...(published === undefined ? {} : { published }) }, null, 2));
		else if (published !== undefined) ctx.stdout(publishedLine(published));
		return 0;
	} catch (error) {
		return fail(error);
	}
}

function publishedLine(published: RetroPublished): string {
	return `retro: published to ${published.target} (${published.isPrivate ? "private" : "public"}) ${published.url}`;
}

function isUsageError(error: unknown): boolean {
	return (
		error instanceof RetroUsageError ||
		error instanceof RetroPeriodError ||
		error instanceof RetroLanguageError ||
		error instanceof RetroTopicsError ||
		error instanceof TimeWindowError ||
		error instanceof ConfigError
	);
}

export async function runRetro(ctx: CommandContext, deps: RetroDeps = {}): Promise<number> {
	const publishFile = stringFlag(ctx.flags["publish-file"]);
	if (publishFile !== undefined) return runPublishFile(ctx, deps, publishFile);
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
	let topics: RetroTopics;
	let publish: RetroPublishPlan | undefined;
	try {
		languageOption = parseRetroLanguage(ctx.flags.lang);
		topics = parseRetroTopics(ctx.flags.topics);
		publish = await planPublish(ctx, source.config, deps.env ?? process.env, deps);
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
		const probes = await resolveProbes(ctx, source.config, topics, range, deps);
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
					await summarizeRetroPeriod(completer, entry.period, entry.evidence, language, topics),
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
			published = await runPublish(publish, retroRepoFile(report, publish.folder), ctx, deps, preflight);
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
