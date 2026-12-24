import { check, pick, type Question, type Verdict } from "jev-use";
import type { JevJudge } from "./jev-extension.ts";

export type QueryRoute = "local" | "organize" | "extra" | "config";

export const QUERY_ROUTE_QUESTION_ID = "route";
export const DECOMPOSE_QUESTION_ID = "decompose";
export const FOLLOW_UP_QUESTION_ID = "follow_up";

export const FALLBACK_QUERY_ROUTE: QueryRoute = "local";

export const DECOMPOSE_PROBABILITY_THRESHOLD = 0.5;

export const FOLLOW_UP_PROBABILITY_THRESHOLD = 0.5;

export const NON_LOCAL_ROUTE_PROBABILITY_THRESHOLD = 0.75;

export const DATASOURCE_PROBABILITY_THRESHOLD = 0.5;

export function datasourceQuestionId(datasourceId: string): string {
	return `datasource:${datasourceId}`;
}

export const WEB_DATASOURCE_ID = "web";

const WEB_DATASOURCE_DESCRIPTION =
	"The public internet: current events, recent releases, prices, exchange rates, version numbers, and public facts beyond the assistant's knowledge or likely to have changed since its training. It never holds the user's private records (their files, chats, mail, or notes).";

const FOLLOW_UP_QUESTION = check(
	"Is any part of the user's question left unanswered, uncertain, possibly inaccurate, or asking the user to clarify?",
	{
		true: "Some part is missing, hedged, vague, contradictory, says it was not found or needs verification, or the answer asks the user to clarify.",
		false: "Every part of the question is answered with a concrete, specific, consistent fact (a name, date, number, or definite statement).",
	},
);

export interface FollowUpDecision {
	readonly followUp: boolean;
	readonly probability?: number;
	readonly fallbackReason?: string;
}

export async function needsFollowUp(judge: JevJudge, query: string, answer: string): Promise<FollowUpDecision> {
	let verdicts: readonly Verdict[];
	try {
		verdicts = (
			await judge(`User question: ${query}\n\nFirst answer:\n${answer}`, [
				{ ...FOLLOW_UP_QUESTION, id: FOLLOW_UP_QUESTION_ID },
			])
		).verdicts;
	} catch (error) {
		return { followUp: true, fallbackReason: error instanceof Error ? error.message : String(error) };
	}
	const verdict = verdicts.find((entry) => entry.id === FOLLOW_UP_QUESTION_ID);
	if (typeof verdict?.answer !== "number") {
		return { followUp: true, fallbackReason: verdict?.hint ?? "Jev returned no usable follow-up verdict." };
	}
	return { followUp: verdict.answer >= FOLLOW_UP_PROBABILITY_THRESHOLD, probability: verdict.answer };
}

const BASE_ROUTE_OPTIONS: Record<Exclude<QueryRoute, "config">, string> = {
	local: "Any question seeking information, facts, explanations, definitions, concepts, analysis, comparisons, or summaries — even when the assistant's intrinsic knowledge might seem sufficient, because the user's local library and datasources (files, books, papers, notes, reports, contracts, chats such as Discord, KakaoTalk, Slack, email, calendar, or history) may hold relevant records. Prefer local for every factual, historical, scientific, technical, legal, financial, literary, conceptual, or analytical question, whenever the question refers to the user's own life, situation, plans, or records ('my', 'I', 'we', 'our', a named friend, family member, or colleague, or 'my case/hearing/appointment/routine'), for any fact that may be recent, specific, niche, or changing (current events, recent releases, prices, versions), and for any request to find, locate, open, or look up a document, file, slide deck, presentation, paper, note, or message ('find the slides about X', 'where is the Y presentation', 'Z 관련 자료 찾아줘'). When unsure, always choose local.",
	extra: "None of the other options fits and no search of local records is needed at all: either pure small talk, greetings, or transforming/reformatting text already in the conversation (such as translating, rewriting, or summarizing text the user pasted or the previous reply), OR an action task for the assistant's tools that is not file organization and not AutoRAG configuration: committing code, pushing a branch, opening a pull request, running tests or a build, installing a package, running a script, writing or editing code. Programming work is extra even when the code names the user's files or folders ('write a script that lowercases every PNG', 'add this to my parser'): the assistant is asked to produce or change code, not to look up or organize those files. So is a request to run something (tests, a build, a script, a command) and report the outcome, even when what it runs lives in the user's own repository. Never extra for factual, conceptual, analytical, historical, scientific, technical, legal, financial, or literary questions even if they look like general knowledge; never extra when the request refers to the user's own life, files, records, chats, calendar, or history (e.g. 'my', 'I', 'our', 'my girlfriend', 'my case', 'my routine'); and never extra when the answer depends on facts that may be recent, specific, or changing (current events, recent releases, prices, versions). If any other option fits, do not choose extra.",
	organize:
		"The user asks the assistant to DO something to files or folders instead of finding information: move or copy files into folders, tidy or sort a folder, bulk or pattern rename (for example by date or number), rename files according to what their content says, convert files to another format, create folder structures, group files by type or topic, archive, or move to the trash ('tidy this up', 'move these into folders', 'bulk rename these files', 'rename the files to match their content', 'convert these to PDF', 'sort my Downloads folder'). It is about acting on files and folders, never about looking up what a document says or where something is. A question that only asks to find or read a file's content is local, not organize.",
};

const CONFIG_ROUTE_OPTION =
	"The user asks to view, change, or test the settings of this AutoRAG agent itself: its model, model providers, API-key environment variables, Jev routing, search roots, or datasource setup (config.json). It also covers everything about the assistant's file-triggered automations (automations, folder watching, file-based rules): creating, listing, showing status or the last run of, editing, testing, deleting, or turning on or off the automation rules and the background daemon that run a command or an AutoRAG task by themselves whenever files in a folder are created, changed, or deleted (for example 'when a PDF lands in Downloads, summarize it', 'whenever a new file appears, automatically do ...', 'watch this folder', 'show my automations', 'turn the folder-watch daemon off'). It is about configuring the assistant and its background rules, not about the content of the user's documents.";

const BASE_ROUTE_QUESTION = pick("How must the assistant handle this user question?", BASE_ROUTE_OPTIONS);
const SELF_CONFIG_ROUTE_QUESTION = pick("How must the assistant handle this user question?", {
	...BASE_ROUTE_OPTIONS,
	config: CONFIG_ROUTE_OPTION,
});

const DECOMPOSE_QUESTION = check(
	"Does answering this question need several separate search queries instead of one search for the question as written?",
	{
		true: "It combines several sub-questions, compares items, or needs multiple independent facts confirmed, so one search would miss parts of it.",
		false: "A single search for the question as written would already find the answer.",
	},
);

export interface QueryRouteDecision {
	readonly route: QueryRoute;
	readonly decompose: boolean;
	readonly routeProbability?: number;
	readonly decomposeProbability?: number;
	readonly fallbackReason?: string;
	readonly floorApplied?: boolean;
}

function isQueryRoute(value: unknown, selfConfig: boolean): value is QueryRoute {
	return value === "local" || value === "organize" || value === "extra" || (selfConfig && value === "config");
}

function mostProbableRoute(
	verdict: Verdict | undefined,
	selfConfig: boolean,
): { route: QueryRoute; probability?: number } | undefined {
	if (verdict === undefined) return undefined;
	let best: { route: QueryRoute; probability: number } | undefined;
	for (const [label, probability] of Object.entries(verdict.distribution ?? {})) {
		if (!isQueryRoute(label, selfConfig) || !Number.isFinite(probability)) continue;
		if (best === undefined || probability > best.probability) best = { route: label, probability };
	}
	if (best !== undefined) return best;
	return isQueryRoute(verdict.answer, selfConfig) ? { route: verdict.answer } : undefined;
}

export interface RouteQueryOptions {
	readonly selfConfig?: boolean;
}

export async function routeQuery(
	judge: JevJudge,
	query: string,
	options: RouteQueryOptions = {},
): Promise<QueryRouteDecision> {
	const selfConfig = options.selfConfig === true;
	const questions: Question[] = [
		{ ...(selfConfig ? SELF_CONFIG_ROUTE_QUESTION : BASE_ROUTE_QUESTION), id: QUERY_ROUTE_QUESTION_ID },
		{ ...DECOMPOSE_QUESTION, id: DECOMPOSE_QUESTION_ID },
	];
	let verdicts: readonly Verdict[];
	try {
		verdicts = (await judge(`User question: ${query}`, questions)).verdicts;
	} catch (error) {
		return {
			route: FALLBACK_QUERY_ROUTE,
			decompose: false,
			fallbackReason: error instanceof Error ? error.message : String(error),
		};
	}
	const routeVerdict = verdicts.find((verdict) => verdict.id === QUERY_ROUTE_QUESTION_ID);
	const best = mostProbableRoute(routeVerdict, selfConfig);
	if (best === undefined) {
		return {
			route: FALLBACK_QUERY_ROUTE,
			decompose: false,
			fallbackReason: routeVerdict?.hint ?? "Jev returned no usable route verdict.",
		};
	}
	const decomposeVerdict = verdicts.find((verdict) => verdict.id === DECOMPOSE_QUESTION_ID);
	const decomposeProbability = typeof decomposeVerdict?.answer === "number" ? decomposeVerdict.answer : undefined;
	const decomposeWanted =
		decomposeProbability !== undefined && decomposeProbability >= DECOMPOSE_PROBABILITY_THRESHOLD;
	if (
		best.route !== "local" &&
		(best.probability === undefined || best.probability <= NON_LOCAL_ROUTE_PROBABILITY_THRESHOLD)
	) {
		return {
			route: FALLBACK_QUERY_ROUTE,
			decompose: decomposeWanted,
			floorApplied: true,
			fallbackReason:
				`Jev's ${best.route} route probability (${best.probability ?? "not reported"}) is not above the ` +
				`${NON_LOCAL_ROUTE_PROBABILITY_THRESHOLD} confidence floor; using local search.`,
			...(best.probability !== undefined ? { routeProbability: best.probability } : {}),
			...(decomposeProbability !== undefined ? { decomposeProbability } : {}),
		};
	}
	return {
		route: best.route,
		decompose: best.route === "local" && decomposeWanted,
		...(best.probability !== undefined ? { routeProbability: best.probability } : {}),
		...(decomposeProbability !== undefined ? { decomposeProbability } : {}),
	};
}

export async function shouldDecomposeQuery(
	judge: JevJudge,
	query: string,
): Promise<{ readonly decompose: boolean; readonly decomposeProbability?: number; readonly fallbackReason?: string }> {
	let verdicts: readonly Verdict[];
	try {
		verdicts = (await judge(`User question: ${query}`, [{ ...DECOMPOSE_QUESTION, id: DECOMPOSE_QUESTION_ID }]))
			.verdicts;
	} catch (error) {
		return {
			decompose: false,
			fallbackReason: error instanceof Error ? error.message : String(error),
		};
	}
	const decomposeVerdict = verdicts.find((verdict) => verdict.id === DECOMPOSE_QUESTION_ID);
	const decomposeProbability = typeof decomposeVerdict?.answer === "number" ? decomposeVerdict.answer : undefined;
	return {
		decompose: decomposeProbability !== undefined && decomposeProbability >= DECOMPOSE_PROBABILITY_THRESHOLD,
		...(decomposeProbability !== undefined ? { decomposeProbability } : {}),
	};
}

export interface DatasourceCandidate {
	readonly datasourceId: string;
	readonly type: string;
	readonly description: string;
}

export interface DatasourceSelection {
	readonly selected: readonly string[];
	readonly probabilities: Readonly<Record<string, number>>;
	readonly fallbackReason?: string;
	readonly webIdTaken?: boolean;
}

export interface SelectDatasourcesOptions {
	readonly web?: boolean;
}

export interface PastSearchHint {
	readonly query: string;
	readonly results: readonly { readonly title: string; readonly foundIn: readonly string[] }[];
}

function describeDatasources(
	query: string,
	datasources: readonly DatasourceCandidate[],
	pastSearches: readonly PastSearchHint[],
	webOffered: boolean,
): string {
	const catalog = datasources
		.map((datasource) => `- ${datasource.datasourceId} (${datasource.type}): ${datasource.description}`)
		.join("\n");
	const searched = new Set<string>(["local files", ...datasources.map((datasource) => datasource.datasourceId)]);
	const shown = pastSearches.flatMap((past) => {
		const results = past.results.flatMap((result) => {
			const foundIn = result.foundIn.filter((place) => searched.has(place));
			return foundIn.length === 0 ? [] : [{ title: result.title, foundIn }];
		});
		return results.length === 0 ? [] : [{ query: past.query, results }];
	});
	const history =
		shown.length === 0
			? ""
			: `\n\nSimilar past questions, the results they returned, and where each result came from. A hint, ` +
				`not a rule: the same question can need other datasources this time. A result titled as not ` +
				`found / no result / negative means that datasource was searched and did NOT have the answer.\n${shown
					.map(
						(past) =>
							`- ${JSON.stringify(past.query)}${past.results
								.map((result) => `\n  - ${JSON.stringify(result.title)} [${result.foundIn.join(", ")}]`)
								.join("")}`,
					)
					.join("\n")}`;
	return (
		`An assistant answers the user's question from their local files${
			webOffered ? ", the public web," : ""
		} and a set of registered datasources. ` +
		`Local files are always searched. ` +
		(webOffered ? `The public web is searched only when the question needs current or recent public facts. ` : "") +
		`Each registered datasource is searched only when its content could hold ` +
		`part of the answer.\n\n` +
		`Each description below is only a short summary of what the operator knows is in that datasource, not a ` +
		`complete list: every datasource can also hold other topics, people, and conversations that are not ` +
		`mentioned. Do not rule a datasource out only because its description does not mention the question's ` +
		`topic; judge by what kind of content the datasource holds and what the question asks for.\n\n` +
		`Registered datasources:\n${catalog}${history}\n\nUser question: ${query}`
	);
}

function candidateQuestion(candidate: DatasourceCandidate, webCandidate: boolean): Question {
	const { datasourceId } = candidate;
	const labels = webCandidate
		? {
				true: `Answering needs public facts from the internet that may be recent, or that changed since the assistant's training: current events, recent releases, prices, exchange rates, version numbers, or other public facts the assistant cannot reliably recall.`,
				false: `The question is about the user's own files, records, chats, or other private sources, or it is stable knowledge the assistant already has; the public internet is not needed.`,
			}
		: {
				true: `The "${datasourceId}" datasource's content could contain information that answers some part of the question.`,
				false: `The "${datasourceId}" datasource's content is unrelated to the question, or the question needs no datasource at all.`,
			};
	return {
		...check(`Should the "${datasourceId}" datasource be searched to answer the user question?`, labels),
		id: datasourceQuestionId(datasourceId),
	};
}

export async function selectDatasources(
	judge: JevJudge,
	query: string,
	datasources: readonly DatasourceCandidate[],
	pastSearches: readonly PastSearchHint[] = [],
	options: SelectDatasourcesOptions = {},
): Promise<DatasourceSelection> {
	const webIdTaken = options.web === true && datasources.some((entry) => entry.datasourceId === WEB_DATASOURCE_ID);
	const webOffered = options.web === true && !webIdTaken;
	const candidates: DatasourceCandidate[] = webOffered
		? [...datasources, { datasourceId: WEB_DATASOURCE_ID, type: "web", description: WEB_DATASOURCE_DESCRIPTION }]
		: [...datasources];
	if (candidates.length === 0) return { selected: [], probabilities: {} };
	let verdicts: readonly Verdict[];
	try {
		verdicts = (
			await judge(
				describeDatasources(query, candidates, pastSearches, webOffered),
				candidates.map((candidate) =>
					candidateQuestion(candidate, webOffered && candidate.datasourceId === WEB_DATASOURCE_ID),
				),
			)
		).verdicts;
	} catch (error) {
		return {
			selected: [],
			probabilities: {},
			fallbackReason: error instanceof Error ? error.message : String(error),
		};
	}
	const probabilities: Record<string, number> = {};
	for (const candidate of candidates) {
		const answer = verdicts.find((verdict) => verdict.id === datasourceQuestionId(candidate.datasourceId))?.answer;
		if (typeof answer === "number") probabilities[candidate.datasourceId] = answer;
	}
	if (Object.keys(probabilities).length === 0) {
		return {
			selected: [],
			probabilities,
			fallbackReason:
				verdicts.find((verdict) => verdict.hint !== undefined)?.hint ??
				"Jev returned no usable datasource verdict.",
		};
	}
	return {
		selected: candidates
			.map((candidate) => candidate.datasourceId)
			.filter((datasourceId) => (probabilities[datasourceId] ?? 0) >= DATASOURCE_PROBABILITY_THRESHOLD),
		probabilities,
		...(webIdTaken ? { webIdTaken: true } : {}),
	};
}
