import { check, type Judgment, pick, type Question } from "jev-use";
import {
	DECISION_MODEL_UNAVAILABLE_CODE,
	type DecisionModelFailure,
	type DecisionModelFailureReason,
	DecisionModelUnavailableError,
} from "./decision-model-error.ts";
import { createJevJudge, type JevJudge, type JevJudgeOptions, sllmBackend } from "./jev-extension.ts";
import { SLLM_BACKEND } from "./sllm-decision.ts";

export {
	DECISION_MODEL_UNAVAILABLE_CODE,
	type DecisionModelFailure,
	type DecisionModelFailureReason,
	DecisionModelUnavailableError,
};

export const DECISION_MODEL_PROBE_QUESTION_ID = "decision_model_probe";

export const DECISION_MODEL_CHOICE_PROBE_QUESTION_ID = "decision_model_choice_probe";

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
