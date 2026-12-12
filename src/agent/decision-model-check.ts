import { check, type Judgment, pick, type Question } from "jev-use";
import { createJevJudge, type JevJudge, type JevJudgeOptions, sllmBackend } from "./jev-extension.ts";
import { SLLM_BACKEND } from "./sllm-decision.ts";

export const DECISION_MODEL_UNAVAILABLE_CODE = "decision-model-unavailable";

export const DECISION_MODEL_PROBE_QUESTION_ID = "decision_model_probe";

export const DECISION_MODEL_CHOICE_PROBE_QUESTION_ID = "decision_model_choice_probe";

export type DecisionModelFailureReason =
	| "disabled"
	| "missing-credential"
	| "unauthorized"
	| "payment-required"
	| "model-not-found"
	| "rate-limited"
	| "unreachable"
	| "unsupported-question"
	| "invalid-response";

const REMEDIES: Readonly<Record<DecisionModelFailureReason, string>> = {
	disabled: "Remove `jev: false`; the decision model cannot be turned off.",
	"missing-credential":
		"Set the backend's API key (OPENROUTER_API_KEY for openrouter, OPENAI_API_KEY for openai, TYPESAFE_API_KEY for typesafe, AI_GATEWAY_API_KEY for vercel-ai-gateway, BIVIA_API_KEY or A8_API_KEY for bivia) or sign in to Dazzi Models with /login, then ask again.",
	unauthorized: "The backend rejected its credential; check or replace the API key, then ask again.",
	"payment-required": "The backend account has no credit left; top it up or switch `jev.backend`, then ask again.",
	"model-not-found": "The backend does not serve this model; set `jev.model` to a live decision model id.",
	"rate-limited": "The backend is rate limiting requests; wait a moment and ask again.",
	unreachable: "The backend could not be reached; check the network connection and ask again.",
	"unsupported-question":
		"This model cannot answer the yes/no and choice questions AutoRAG asks; set `jev.model` to another decision model (`autorag models list --decision`).",
	"invalid-response": "The backend answered without a usable verdict; check `jev.backend` and `jev.model`.",
};

export interface DecisionModelFailure {
	readonly reason: DecisionModelFailureReason;
	readonly detail: string;
	readonly backend?: string;
	readonly model?: string;
}

function describeTarget(failure: DecisionModelFailure): string {
	return [failure.backend, failure.model].filter((part) => part !== undefined).join(" / ");
}

export class DecisionModelUnavailableError extends Error {
	readonly code = DECISION_MODEL_UNAVAILABLE_CODE;
	readonly reason: DecisionModelFailureReason;
	readonly detail: string;
	readonly backend?: string;
	readonly model?: string;
	readonly attempts: readonly DecisionModelFailure[];

	constructor(failure: DecisionModelFailure, fallback?: DecisionModelFailure) {
		const target = describeTarget(failure);
		const fallbackTarget = fallback === undefined ? "" : describeTarget(fallback);
		super(
			`[${DECISION_MODEL_UNAVAILABLE_CODE}] AutoRAG cannot be used: its decision model is unavailable (${failure.reason}). ` +
				`${target === "" ? "" : `${target}: `}${failure.detail} ${REMEDIES[failure.reason]}` +
				(fallback === undefined
					? ""
					: ` The sLLM fallback${fallbackTarget === "" ? "" : ` (${fallbackTarget})`} is unavailable too (${fallback.reason}): ${fallback.detail}`),
		);
		this.name = "DecisionModelUnavailableError";
		this.reason = failure.reason;
		this.detail = failure.detail;
		if (failure.backend !== undefined) this.backend = failure.backend;
		if (failure.model !== undefined) this.model = failure.model;
		this.attempts = fallback === undefined ? [failure] : [failure, fallback];
	}
}

export function classifyDecisionModelFailure(detail: string): DecisionModelFailureReason {
	const text = detail.toLowerCase();
	if (/\b(401|403)\b|unauthori[sz]ed|forbidden/u.test(text)) return "unauthorized";
	if (/\b402\b|insufficient (credit|balance|fund)|payment required/u.test(text)) return "payment-required";
	if (/\b404\b|does not exist|model[^.]* not found|unknown model|no such model/u.test(text)) return "model-not-found";
	if (/\b429\b|rate.?limit/u.test(text)) return "rate-limited";
	if (
		/no jev credentials|has no sllm model|needs [a-z_]+_api_key|needs a sign-in|not signed in|not configured|no api key/u.test(
			text,
		)
	) {
		return "missing-credential";
	}
	if (/timed out|timeout|network error|fetch failed|econn|enotfound|eai_again|\b5\d\d\b|unreachable/u.test(text)) {
		return "unreachable";
	}
	if (/\b(400|422)\b/u.test(text)) return "unsupported-question";
	return "invalid-response";
}

const BACKEND_FAILED_HINT = /^Jev backend failed \((.*)\); answer this yourself\.$/su;

const PROBE_STATE = "AutoRAG starts a session and checks that its decision model answers.";
const PROBE_QUESTIONS: readonly Question[] = [
	{ ...check("Does the state say that AutoRAG checks its decision model?"), id: DECISION_MODEL_PROBE_QUESTION_ID },
	{
		...pick("Which part of AutoRAG does the state say is checked?", {
			decision_model: "its decision model",
			search_index: "its search index",
		}),
		id: DECISION_MODEL_CHOICE_PROBE_QUESTION_ID,
	},
];

export interface DecisionModelStatus {
	readonly backend: string;
	readonly model?: string;
	readonly fallbackFrom?: DecisionModelFailure;
}

export async function checkDecisionModel(judge: JevJudge): Promise<DecisionModelStatus> {
	let judgment: Judgment;
	try {
		judgment = await judge(PROBE_STATE, [...PROBE_QUESTIONS]);
	} catch (error) {
		const detail = error instanceof Error ? error.message : String(error);
		throw new DecisionModelUnavailableError({ reason: classifyDecisionModelFailure(detail), detail });
	}
	const [yesNo, choice] = judgment.verdicts;
	const served = { backend: judgment.backend, ...(judgment.model !== undefined ? { model: judgment.model } : {}) };
	if (typeof yesNo?.answer === "number" && typeof choice?.answer === "string") return served;
	const unanswered = typeof yesNo?.answer === "number" ? choice : yesNo;
	const hint = unanswered?.hint ?? "the decision model returned no verdict";
	const backendFailure = BACKEND_FAILED_HINT.exec(hint)?.[1];
	throw new DecisionModelUnavailableError({
		reason: backendFailure === undefined ? "invalid-response" : classifyDecisionModelFailure(backendFailure),
		detail: backendFailure ?? hint,
		...served,
	});
}

export interface DecisionModels {
	readonly judge: JevJudge;
	readonly fallbackConfigured: boolean;
	check(): Promise<DecisionModelStatus>;
}

export function createDecisionModels(options: JevJudgeOptions): DecisionModels {
	const { sllm, ...primaryOptions } = options;
	const sllmDecides = options.backend === SLLM_BACKEND;
	const primary = createJevJudge(sllmDecides ? options : primaryOptions);
	const secondary =
		sllm === undefined || sllmDecides
			? undefined
			: createJevJudge({
					backend: sllmBackend(sllm),
					...(options.confidenceThreshold !== undefined
						? { confidenceThreshold: options.confidenceThreshold }
						: {}),
				});
	let selected = primary;
	return {
		judge: (state, questions, callOptions) => selected(state, questions, callOptions),
		fallbackConfigured: secondary !== undefined,
		async check() {
			let primaryFailure: DecisionModelUnavailableError;
			try {
				const status = await checkDecisionModel(primary);
				selected = primary;
				return status;
			} catch (error) {
				if (!(error instanceof DecisionModelUnavailableError) || secondary === undefined) throw error;
				primaryFailure = error;
			}
			const [failure] = primaryFailure.attempts;
			if (failure === undefined) throw primaryFailure;
			try {
				const status = await checkDecisionModel(secondary);
				selected = secondary;
				return { ...status, fallbackFrom: failure };
			} catch (error) {
				if (!(error instanceof DecisionModelUnavailableError)) throw error;
				throw new DecisionModelUnavailableError(failure, error.attempts[0]);
			}
		},
	};
}
