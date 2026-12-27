export const DECISION_MODEL_UNAVAILABLE_CODE = "decision-model-unavailable";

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
