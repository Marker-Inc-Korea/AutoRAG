import { execFile, execFileSync } from "node:child_process";
import { randomUUID } from "node:crypto";
import { copyFileSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve, sep } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs, promisify } from "node:util";
import { planSourceRoots, sourceIdentifier } from "../../src/filesystem/source-paths.ts";
import { createRelationsRepository } from "../../src/project-relations/repository.ts";
import type { ProjectDraft } from "../../src/project-relations/types.ts";
import { createContentVersion } from "../../src/project-relations/versions.ts";
import { BASELINE_SHA, evaluateBaselineAutoRag } from "./baseline-autorag.ts";
import { type EvaluationSource, evaluateRules } from "./baseline-rules.ts";
import { improvedAdapter } from "./cli-adapter.ts";
import {
	type Arm,
	consistency,
	type EvaluationIssue,
	type Expectation,
	type ExpectedCitation,
	type Fixture,
	type RunObservation,
	scoreCase,
	summarizeCases,
} from "./metrics.ts";
import { comparableQuestion, type SearchTruth } from "./search-evaluation.ts";

export interface EvaluationCase {
	caseId: string;
	split: "development" | "final";
	category: string;
	question: string;
	anchor: { fixtureId: string; sourceLocation: ExpectedCitation };
	project: ProjectDraft;
	fixtures: Fixture[];
	expectations: Expectation[];
	correctionFixtureId: string;
	searchTruth: SearchTruth;
}

const corpusRoot = dirname(fileURLToPath(import.meta.url));
const exec = promisify(execFile);

export function loadEvaluationCorpus() {
	const groundBytes = readFileSync(join(corpusRoot, "ground-truth.json"));
	const { schemaVersion, cases } = JSON.parse(groundBytes.toString("utf8")) as {
		schemaVersion: number;
		cases: Omit<EvaluationCase, "searchTruth">[];
	};
	if (schemaVersion !== 1) throw new Error("Unsupported ground-truth schema version");
	const searchBytes = readFileSync(join(corpusRoot, "search-expectations.json"));
	type SearchCase = Omit<SearchTruth, "anchorFixtureId" | "mixedChat"> & {
		caseId: string;
		mixedChat?: Omit<NonNullable<SearchTruth["mixedChat"]>, "lines">;
	};
	const searchData = JSON.parse(searchBytes.toString("utf8")) as {
		schemaVersion: number;
		retrievalSha: string;
		coreSha: string;
		datasetVersion: string;
		groundTruthVersion: string;
		questions: SearchCase[];
	};
	const questions = new Map(searchData.questions.map((item) => [item.caseId, item]));
	if (
		searchData.schemaVersion !== 1 ||
		questions.size !== cases.length ||
		searchData.questions.length !== cases.length
	) {
		throw new Error("Search expectations must map uniquely to the frozen cases");
	}
	const evaluationCases = cases.map((scenario): EvaluationCase => {
		const search = questions.get(scenario.caseId);
		if (search === undefined) throw new Error(`Missing search expectations for ${scenario.caseId}`);
		const labels = [...search.expectedSearchFixtureIds, ...search.excludedSearchFixtureIds];
		if (
			new Set(labels).size !== labels.length ||
			labels.length === 0 ||
			labels.some(
				(id) => id === scenario.anchor.fixtureId || !scenario.fixtures.some((fixture) => fixture.fixtureId === id),
			)
		) {
			throw new Error(`Invalid search fixture labels for ${scenario.caseId}`);
		}
		const { mixedChat } = search;
		const anchor = scenario.fixtures.find((fixture) => fixture.fixtureId === scenario.anchor.fixtureId);
		if (anchor === undefined || (anchor.sourceKind === "kakao_txt") !== (mixedChat !== undefined)) {
			throw new Error(`Invalid anchor or mixed-chat expectations for ${scenario.caseId}`);
		}
		const lines =
			mixedChat === undefined
				? undefined
				: readFileSync(join(corpusRoot, anchor.relativePath), "utf8")
						.replace(/^\uFEFF/u, "")
						.replace(/\r\n?/gu, "\n")
						.split("\n");
		if (
			mixedChat !== undefined &&
			(mixedChat.fixtureId !== anchor.fixtureId ||
				mixedChat.viewId !== scenario.anchor.sourceLocation.location.viewId ||
				[...mixedChat.allowed, ...mixedChat.prohibited].some(
					({ startLine, endLine }) =>
						!Number.isSafeInteger(startLine) ||
						!Number.isSafeInteger(endLine) ||
						startLine < 1 ||
						endLine < startLine ||
						endLine > (lines?.length ?? 0),
				))
		) {
			throw new Error(`Invalid mixed-chat ranges for ${scenario.caseId}`);
		}
		return {
			...scenario,
			searchTruth: {
				expectedSearchFixtureIds: search.expectedSearchFixtureIds,
				excludedSearchFixtureIds: search.excludedSearchFixtureIds,
				anchorFixtureId: anchor.fixtureId,
				...(mixedChat === undefined || lines === undefined ? {} : { mixedChat: { ...mixedChat, lines } }),
			},
		};
	});
	const sourceHashes = cases.flatMap((scenario) =>
		scenario.fixtures.map((fixture) => [
			fixture.fixtureId,
			fixture.relativePath,
			createContentVersion(readFileSync(join(corpusRoot, fixture.relativePath))),
		]),
	);
	return {
		cases: evaluationCases,
		pinnedDatasetVersion: searchData.datasetVersion,
		pinnedGroundTruthVersion: searchData.groundTruthVersion,
		verifiedRetrievalSha: searchData.retrievalSha,
		reviewedCoreSha: searchData.coreSha,
		searchTruthVersion: createContentVersion(searchBytes),
		groundTruthVersion: createContentVersion(groundBytes),
		datasetVersion: createContentVersion(Buffer.from(JSON.stringify(sourceHashes))),
	};
}

interface RuntimeConfig {
	checkout: string;
	config: string;
	bun: string;
	successSha: string;
	modelLabel?: string;
	credentialNames: readonly string[];
}

class CliFailure extends Error {
	readonly kind: EvaluationIssue["kind"];
	readonly code: unknown;

	constructor(kind: EvaluationIssue["kind"], message: string, code: unknown) {
		super(message);
		this.kind = kind;
		this.code = code;
	}
}

interface CliExecution {
	command: string[];
	pid: number | null;
	exitCode?: number | string | null;
	durationMs?: number;
}

function makeRuntime(
	settings: RuntimeConfig,
	arm: Exclude<Arm, "rules">,
	caseRoot: string,
	workspacePath: string,
	corpus: string,
	executions: CliExecution[],
) {
	const cleanConfig = join(caseRoot, "config.json");
	const sourceConfig = readFileSync(settings.config);
	const template = sourceConfig
		.toString("utf8")
		.replaceAll("__EVAL_WORKSPACE__", workspacePath.replaceAll("\\", "/"))
		.replaceAll("__EVAL_CORPUS__", corpus.replaceAll("\\", "/"))
		.replaceAll("__EVAL_HOME__", join(caseRoot, "home").replaceAll("\\", "/"));
	const parsed: unknown = JSON.parse(template, (key, value) => {
		if (/^(?:apiKey|token|accessToken|refreshToken|password|secret|authorization)$/iu.test(key)) {
			throw new Error("Evaluation config must use environment references for credentials");
		}
		return value;
	});
	if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed))
		throw new Error("Expected a JSON config object");
	const { minSync, ...config } = parsed as Record<string, unknown>;
	const effective = {
		...config,
		workspacePath,
		memoryPath: join(workspacePath, ".autorag", "memory.json"),
		searchPaths: [corpus],
		datasources: {},
		webSearch: { enabled: false },
		messaging: undefined,
		permissionMode: "readonly",
		minSync: {
			...(typeof minSync === "object" && minSync !== null ? minSync : {}),
			workspacePath: join(workspacePath, ".autorag", "minsync"),
			autoInstall: false,
		},
	};
	writeFileSync(cleanConfig, JSON.stringify(effective), { mode: 0o600 });

	const passthrough = [
		"PATH",
		"Path",
		"SystemRoot",
		"WINDIR",
		"ComSpec",
		"PATHEXT",
		"SystemDrive",
		"LANG",
		"QWEN_BASE_URL",
		"QWEN_MODEL",
	];
	const env: NodeJS.ProcessEnv = Object.fromEntries(passthrough.map((name) => [name, process.env[name]]));
	for (const name of settings.credentialNames) {
		const value = process.env[name];
		if (!value)
			throw new CliFailure("environment_unconfigured", `Required environment variable ${name} is absent`, undefined);
		env[name] = value;
	}
	if (arm === "improved") env.AUTORAG_RELATIONS_ALLOW_REMOTE = "1";
	const substitutions = {
		AUTORAG_HOME: join(caseRoot, "home"),
		AUTORAG_CONFIG: cleanConfig,
		AUTORAG_WORKSPACE: workspacePath,
		AUTORAG_SEARCH_PATHS: corpus,
		AUTORAG_NO_UPDATE_CHECK: "1",
		PI_CODING_AGENT_DIR: join(caseRoot, "pi"),
		HOME: join(caseRoot, "host-home"),
		USERPROFILE: join(caseRoot, "host-home"),
		APPDATA: join(caseRoot, "appdata"),
		LOCALAPPDATA: join(caseRoot, "local-appdata"),
		XDG_CACHE_HOME: join(caseRoot, "cache"),
		XDG_CONFIG_HOME: join(caseRoot, "xdg-config"),
		XDG_DATA_HOME: join(caseRoot, "xdg-data"),
		TEMP: join(caseRoot, "tmp"),
		TMP: join(caseRoot, "tmp"),
		TMPDIR: join(caseRoot, "tmp"),
	};
	for (const directory of new Set(
		Object.values(substitutions).filter((value) => value.startsWith(caseRoot) && value !== cleanConfig),
	)) {
		mkdirSync(directory, { recursive: true });
	}
	Object.assign(env, substitutions);
	const secrets = settings.credentialNames
		.flatMap((name) => {
			const value = env[name];
			return value === undefined ? [] : [value, JSON.stringify(value).slice(1, -1)];
		})
		.sort((a, b) => b.length - a.length);
	const redact = (value: string) => secrets.reduce((text, secret) => text.replaceAll(secret, "[redacted]"), value);
	const invoke = async (args: readonly string[]) => {
		const started = performance.now();
		const trace: CliExecution = {
			command: args.slice(
				0,
				args.findIndex((arg) => arg.startsWith("--")),
			),
			pid: null,
		};
		executions.push(trace);
		try {
			const running = exec(
				settings.bun,
				[
					"run",
					join(settings.checkout, "src", "cli", "index.ts"),
					...args,
					"--workspace",
					workspacePath,
					"--config",
					cleanConfig,
					"--search-paths",
					corpus,
				],
				{ cwd: settings.checkout, env, timeout: 180_000, maxBuffer: 16 * 1024 * 1024, windowsHide: true },
			);
			trace.pid = running.child.pid ?? null;
			const { stdout } = await running;
			trace.exitCode = 0;
			return redact(stdout);
		} catch (error) {
			const failure = error as Error & { code?: unknown; stderr?: string };
			trace.exitCode = typeof failure.code === "number" || typeof failure.code === "string" ? failure.code : null;
			const stderr = failure.stderr?.trim();
			const kind =
				failure.code === 3 ||
				(stderr !== undefined && /model.*(?:fail|unavailable)|provider|HTTP [45]\d\d/iu.test(stderr))
					? "model_failure"
					: "execution_failure";
			throw new CliFailure(kind, redact(stderr || failure.message), failure.code);
		} finally {
			trace.durationMs = performance.now() - started;
		}
	};
	return { invoke };
}

function verifiedCheckout(checkout: string) {
	const output = (args: string[]) => execFileSync("git", args, { cwd: checkout, encoding: "utf8" }).trim();
	if (output(["status", "--porcelain", "--untracked-files=no"]))
		throw new Error(`Evaluation checkout contains tracked changes: ${checkout}`);
	return output(["rev-parse", "HEAD"]);
}

function configured(
	arm: Exclude<Arm, "rules">,
	values: Record<string, string | boolean | string[] | undefined>,
): RuntimeConfig | undefined {
	const checkout = values[arm === "improved" ? "improved-checkout" : "baseline-checkout"];
	const config = values[arm === "improved" ? "improved-config" : "baseline-config"];
	const bun = values.bun;
	if (checkout === undefined && config === undefined) return undefined;
	if (
		!values["allow-synthetic-remote"] ||
		typeof checkout !== "string" ||
		typeof config !== "string" ||
		typeof bun !== "string"
	) {
		throw new Error(
			"A real evaluation requires explicit synthetic-remote opt-in, the checkout, an evaluation config template, and a Bun executable",
		);
	}
	const successSha = verifiedCheckout(resolve(checkout));
	if (arm === "baseline-autorag" && successSha !== BASELINE_SHA) {
		throw new Error(`Baseline checkout must match ${BASELINE_SHA}; found ${successSha}`);
	}
	const modelLabel = values[arm === "improved" ? "improved-model" : "baseline-model"];
	return {
		checkout: resolve(checkout),
		config: resolve(config),
		bun: resolve(bun),
		successSha,
		...(typeof modelLabel === "string" ? { modelLabel } : {}),
		credentialNames: [
			...new Set([
				...((values["credential-env"] ?? []) as string[]),
				...(arm === "improved" ? ["QWEN_API_KEY"] : []),
			]),
		],
	};
}

export function prepareCorpus(scenario: EvaluationCase, corpus: string): EvaluationSource[] {
	const sources = scenario.fixtures.map((fixture) => {
		const name = basename(fixture.relativePath);
		const source = resolve(corpusRoot, fixture.relativePath);
		const expectedRoot = resolve(corpusRoot, "fixtures");
		if (!source.startsWith(expectedRoot + sep)) throw new Error(`Unexpected index input: ${fixture.relativePath}`);
		return { fixtureId: fixture.fixtureId, path: join(corpus, name), sourceKind: fixture.sourceKind, source };
	});
	if (
		new Set(sources.map((item) => basename(item.path).toLowerCase())).size !== sources.length ||
		readdirSync(corpus).length > 0
	) {
		throw new Error("Corpus requires an empty directory and unique fixture file names");
	}
	for (const item of sources) copyFileSync(item.source, item.path);
	const entries = readdirSync(corpus, { withFileTypes: true });
	if (
		entries.length !== sources.length ||
		entries.some((item) => !item.isFile() || !sources.some((source) => basename(source.path) === item.name))
	) {
		throw new Error("Unexpected file in isolated corpus directory");
	}
	return sources.map(({ fixtureId, path, sourceKind }) => ({ fixtureId, path, sourceKind }));
}

export async function runLocalCase(
	scenario: EvaluationCase,
	arm: Arm,
	scratch: string,
	settings?: RuntimeConfig,
): Promise<RunObservation> {
	if (arm !== "rules" && settings === undefined) {
		return {
			status: "not_run",
			issues: [{ kind: "environment_unconfigured", detail: "No isolated evaluation checkout and config supplied" }],
		};
	}
	const started = performance.now();
	const caseRoot = mkdtempSync(join(scratch, `${scenario.caseId}-`));
	const corpus = join(caseRoot, "corpus");
	const workspace = join(caseRoot, "workspace");
	mkdirSync(corpus);
	mkdirSync(workspace);
	const sources = prepareCorpus(scenario, corpus);
	const anchor = sources.find((source) => source.fixtureId === scenario.anchor.fixtureId);
	if (anchor === undefined) throw new Error(`Missing anchor fixture for ${scenario.caseId}`);
	const anchorSelection = scenario.anchor.sourceLocation;
	const draft: ProjectDraft = {
		...scenario.project,
		anchors: [
			{
				sourceKind: anchor.sourceKind,
				locator: anchor.path,
				...(anchor.sourceKind === "kakao_txt" && anchorSelection.status === "confirmed"
					? { selection: anchorSelection.location }
					: {}),
			},
		],
	};
	if (arm === "rules") return { ...evaluateRules(draft, sources, anchor), candidateSource: "rules" };
	const input = comparableQuestion(scenario.question, draft, {
		name: basename(anchor.path),
		quote: anchorSelection.quote,
		selection: draft.anchors[0]?.selection,
	});
	if (arm === "improved" && anchor.sourceKind === "kakao_txt" && anchorSelection.status !== "confirmed") {
		return {
			status: "not_run",
			issues: [
				{
					kind: "evaluation_data_unavailable",
					detail: "Mixed conversation anchor selection needs confirmation against the integrated readable view",
				},
			],
		};
	}
	if (settings === undefined) throw new Error("Missing runtime settings");
	let stage: "index" | "evaluate" = "index";
	let indexing: unknown;
	const executions: CliExecution[] = [];
	const isolatedCli = { processModel: "new process per CLI command", workspace, executions };
	try {
		const { invoke } = makeRuntime(settings, arm, caseRoot, workspace, corpus, executions);
		indexing = JSON.parse(await invoke(["refresh", "--method", "parsed,minsync", "--json"]));
		if (typeof indexing !== "object" || indexing === null || !("ok" in indexing) || indexing.ok !== true) {
			throw new CliFailure("execution_failure", "Unexpected refresh result", undefined);
		}
		stage = "evaluate";
		const root = planSourceRoots([corpus])[0]!;
		const map = new Map(
			sources.flatMap((source) => [
				[source.path, source.fixtureId],
				[sourceIdentifier(root, source.path), source.fixtureId],
			]),
		);
		const fixtureOf = (path: string) => map.get(path);
		const evaluationStarted = performance.now();
		const result =
			arm === "baseline-autorag"
				? await evaluateBaselineAutoRag(input.query, invoke, fixtureOf)
				: await improvedAdapter({
						invoke,
						fixtureOf,
						writeDraft: (input) => {
							const file = join(caseRoot, "project.json");
							writeFileSync(file, JSON.stringify(input), { mode: 0o600 });
							return file;
						},
						readRegistered: async (id) => {
							const repository = createRelationsRepository({ workspacePath: workspace });
							const { overrides } = await repository.readProjectSnapshot(id);
							return { resources: await repository.listResources(), overrides };
						},
					})(draft, input.query, scenario.correctionFixtureId);
		return {
			...result,
			details: {
				input,
				isolatedCli,
				indexInputs: sources.map(({ fixtureId, path }) => ({ fixtureId, fileName: basename(path) })),
				indexing,
				evaluation: result.details,
			},
			durationMs: result.stats?.durationMs ?? performance.now() - evaluationStarted,
		};
	} catch (error) {
		const kind =
			error instanceof CliFailure
				? error.kind
				: error instanceof SyntaxError || (error instanceof Error && error.name === "ZodError")
					? "response_parse_failure"
					: "execution_failure";
		return {
			status: "failed",
			issues: [{ kind, detail: String(error) }],
			details: {
				input,
				stage,
				indexing,
				isolatedCli,
				...(error instanceof CliFailure ? { exitCode: error.code } : {}),
			},
			durationMs: performance.now() - started,
		};
	}
}

async function main() {
	const { values } = parseArgs({
		options: {
			output: { type: "string" },
			scratch: { type: "string" },
			split: { type: "string", default: "development" },
			case: { type: "string" },
			"retrieval-sha": { type: "string" },
			"core-sha": { type: "string" },
			repeats: { type: "string", default: "2" },
			"allow-synthetic-remote": { type: "boolean" },
			bun: { type: "string" },
			"baseline-checkout": { type: "string" },
			"baseline-config": { type: "string" },
			"baseline-model": { type: "string" },
			"improved-checkout": { type: "string" },
			"improved-config": { type: "string" },
			"improved-model": { type: "string" },
			"credential-env": { type: "string", multiple: true },
		},
		strict: true,
	});
	if (values.output === undefined) throw new Error("Provide --output FILE");
	const repeats = Number(values.repeats);
	if (!Number.isSafeInteger(repeats) || repeats < 1) throw new Error("Expected a positive integer for --repeats");
	if (!["development", "final", "all"].includes(values.split))
		throw new Error("Expected development, final, or all for --split");
	const settings = {
		rules: undefined,
		"baseline-autorag": configured("baseline-autorag", values),
		improved: configured("improved", values),
	};
	const currentSha = verifiedCheckout(resolve(corpusRoot, "..", ".."));
	const data = loadEvaluationCorpus();
	const start = new Date().toISOString();
	const runId = randomUUID();
	const scratch = resolve(values.scratch ?? join(tmpdir(), "autorag-relations-eval"));
	mkdirSync(scratch, { recursive: true });
	const cases = data.cases.filter(
		(scenario) =>
			(values.split === "all" || scenario.split === values.split) &&
			(values.case === undefined || values.case === scenario.caseId),
	);
	if (cases.length === 0) throw new Error("No evaluation cases match the requested split and case");
	const retrievalSha = values["retrieval-sha"] ?? data.verifiedRetrievalSha;
	const coreSha = values["core-sha"] ?? data.reviewedCoreSha;
	if (![retrievalSha, coreSha].every((sha) => /^[a-f0-9]{40}$/u.test(sha)))
		throw new Error("Supply full retrieval and core commit IDs");
	if (
		(settings.improved !== undefined || settings["baseline-autorag"] !== undefined) &&
		(data.datasetVersion !== data.pinnedDatasetVersion || data.groundTruthVersion !== data.pinnedGroundTruthVersion)
	) {
		throw new Error("Evaluation fixture bytes differ from the frozen hashes");
	}
	const commitRelation = (sha: string) => {
		if (settings.improved === undefined) return null;
		try {
			execFileSync("git", ["merge-base", "--is-ancestor", sha, settings.improved.successSha], {
				cwd: settings.improved.checkout,
				stdio: "ignore",
			});
			return "ancestor";
		} catch (error) {
			return error instanceof Error && "status" in error && error.status === 1 ? "not_ancestor" : "unavailable";
		}
	};
	const provenance = {
		retrievalSha,
		coreSha,
		evaluatorSha: currentSha,
		integratedCliSha: settings.improved?.successSha ?? null,
		verifiedFixtureViewSha: data.verifiedRetrievalSha,
		integrationAncestry: { retrieval: commitRelation(retrievalSha), core: commitRelation(coreSha) },
	};
	const comparisons = [];
	for (const arm of ["rules", "baseline-autorag", "improved"] as const) {
		const results: {
			caseId: string;
			split: EvaluationCase["split"];
			question: string;
			runs: { repetition: number; observation: RunObservation; score: ReturnType<typeof scoreCase> }[];
			consistency: ReturnType<typeof consistency>;
		}[] = [];
		for (const scenario of cases) {
			const observations = [];
			for (let index = 0; index < repeats; index++)
				observations.push(await runLocalCase(scenario, arm, scratch, settings[arm]));
			const runs = observations.map((observation, index) => ({
				repetition: index + 1,
				observation,
				score: scoreCase(scenario.expectations, observation, scenario.searchTruth),
			}));
			results.push({
				caseId: scenario.caseId,
				split: scenario.split,
				question: scenario.question,
				runs,
				consistency: consistency(observations),
			});
		}
		comparisons.push({
			arm,
			commitSha: arm === "rules" ? currentSha : (settings[arm]?.successSha ?? null),
			expectedBaselineSha: arm === "baseline-autorag" ? BASELINE_SHA : undefined,
			model: settings[arm]?.modelLabel ?? null,
			searchSettings:
				settings[arm] === undefined
					? null
					: {
							configTemplateSha256: createContentVersion(readFileSync(settings[arm].config)),
							refreshMethods: ["parsed", "minsync"],
							searchMode: arm === "improved" ? "relations.show --query" : "search --json --debug",
							scope: "separate allowlisted synthetic corpus, workspace, config, index and cache per run",
						},
			aggregate: summarizeCases(results),
			bySplit: Object.fromEntries(
				(["development", "final"] as const).flatMap((split) => {
					const matching = results.filter((result) => result.split === split);
					return matching.length === 0 ? [] : [[split, summarizeCases(matching)]];
				}),
			),
			results,
		});
	}
	const output = resolve(values.output);
	mkdirSync(dirname(output), { recursive: true });
	writeFileSync(
		output,
		`${JSON.stringify(
			{
				schemaVersion: 2,
				runId,
				startedAt: start,
				finishedAt: new Date().toISOString(),
				runnerCommitSha: currentSha,
				datasetVersion: data.datasetVersion,
				groundTruthVersion: data.groundTruthVersion,
				searchTruthVersion: data.searchTruthVersion,
				frozenBytesMatch:
					data.datasetVersion === data.pinnedDatasetVersion &&
					data.groundTruthVersion === data.pinnedGroundTruthVersion,
				provenance,
				comparisonInputs: {
					query: "Both executable arms receive the exact same question, profile and selected anchor information",
					improvedOnly: "Native structured project and anchor registration",
					baselineAnchorHandling:
						"Context is embedded in question text, with the same raw file available to its index",
				},
				exclusionPolicy:
					"Anchor returns, outside-label IDs and unmapped results are counted separately outside recall and false-link denominators. Mixed chat is scored independently.",
				split: values.split,
				repeats,

				comparisons,
			},
			null,
			2,
		)}\n`,
		{ mode: 0o600, flag: "wx" },
	);
	process.stdout.write(`${output}\n`);
}

if (process.argv[1] !== undefined && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
	main().catch((error: unknown) => {
		process.stderr.write(`${String(error)}\n`);
		process.exitCode = 1;
	});
}
