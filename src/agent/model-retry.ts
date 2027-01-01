import type { AssistantMessage } from "@earendil-works/pi-ai";
import { isContextOverflow, isRetryableAssistantError } from "@earendil-works/pi-ai/compat";
import type { AutoRAGSearchSession } from "./agent.ts";

export interface ModelRetryOptions {
	readonly maxRetries?: number;
	readonly baseDelayMs?: number;
	readonly maxDelayMs?: number;
}

export interface ResolvedModelRetryOptions {
	readonly maxRetries: number;
	readonly baseDelayMs: number;
	readonly maxDelayMs: number;
}

export const DEFAULT_MODEL_MAX_RETRIES = 3;
export const DEFAULT_MODEL_RETRY_BASE_DELAY_MS = 1_000;
export const DEFAULT_MODEL_RETRY_MAX_DELAY_MS = 16_000;

const NON_RETRYABLE_LIMIT_PATTERN = new RegExp(
	[
		"GoUsageLimitError",
		"FreeUsageLimitError",
		"Monthly usage limit reached",
		"available balance",
		"insufficient_quota",
		"out of budget",
		"quota exceeded",
		"billing",
		"subscription_sharing_usage_limit_exceeded",
		"subscription_sharing_workplace_individual_usage_limit_exceeded",
		'"code"\\s*:\\s*"?1308(?![0-9])',
	].join("|"),
	"i",
);

const EXTRA_TRANSIENT_MODEL_ERROR_PATTERN = new RegExp(
	[
		"concurrent.?request.?limit",
		"concurrency.?limit",
		"too many concurrent",
		"concurrent requests?",
		"(?:^|\\b(?:http|status|code|error|err)\\b[^\\n]{0,16}|\\[[^\\]]+\\]\\s*)(?:408|429|500|502|503|504|520|522|524|525|529)(?![0-9])",
		"rate.?limit",
		"overloaded",
		"bad.?gateway",
		"gateway.?timeout",
		"service.?unavailable",
		"temporarily.?unavailable",
		"internal.?server.?error",
		"network.?reset",
		"connection.?reset",
		"econnreset",
		"etimedout",
		"eai_again",
		"enotfound",
		"socket.?hang.?up",
		"fetch.?failed",
		"timed?.?out",
		"timeout",
		"stream.?closed",
		"try again later",
		"retry later",
		"UND_ERR_(?:SOCKET|CONNECT_TIMEOUT|HEADERS_TIMEOUT|BODY_TIMEOUT|CLOSED)",
	].join("|"),
	"i",
);

export function isTransientErrorText(detail: string): boolean {
	if (!detail.trim()) return false;
	if (NON_RETRYABLE_LIMIT_PATTERN.test(detail)) return false;
	return EXTRA_TRANSIENT_MODEL_ERROR_PATTERN.test(detail);
}

export function resolveModelRetryOptions(options?: ModelRetryOptions): ResolvedModelRetryOptions {
	const rawMaxRetries = options?.maxRetries;
	const maxRetries =
		typeof rawMaxRetries === "number" && Number.isFinite(rawMaxRetries)
			? Math.max(0, Math.trunc(rawMaxRetries))
			: DEFAULT_MODEL_MAX_RETRIES;
	const rawBaseDelayMs = options?.baseDelayMs;
	const baseDelayMs =
		typeof rawBaseDelayMs === "number" && Number.isFinite(rawBaseDelayMs)
			? Math.max(0, rawBaseDelayMs)
			: DEFAULT_MODEL_RETRY_BASE_DELAY_MS;
	const rawMaxDelayMs = options?.maxDelayMs;
	const maxDelayMs =
		typeof rawMaxDelayMs === "number" && Number.isFinite(rawMaxDelayMs)
			? Math.max(baseDelayMs, rawMaxDelayMs)
			: Math.max(baseDelayMs, DEFAULT_MODEL_RETRY_MAX_DELAY_MS);
	return { maxRetries, baseDelayMs, maxDelayMs };
}

export function isTransientModelError(message: AssistantMessage, contextWindow?: number): boolean {
	if (message.stopReason !== "error" || !message.errorMessage) return false;
	if (isContextOverflow(message, contextWindow)) return false;
	if (NON_RETRYABLE_LIMIT_PATTERN.test(message.errorMessage)) return false;
	if (isRetryableAssistantError(message)) return true;
	return EXTRA_TRANSIENT_MODEL_ERROR_PATTERN.test(message.errorMessage);
}

export function computeModelRetryDelayMs(attempt: number, options?: ModelRetryOptions): number {
	const resolved = resolveModelRetryOptions(options);
	if (resolved.baseDelayMs === 0) return 0;
	const delay = resolved.baseDelayMs * 2 ** Math.max(0, attempt - 1);
	return Math.min(Number.isSafeInteger(delay) ? delay : resolved.maxDelayMs, resolved.maxDelayMs);
}

export function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<boolean> {
	if (signal?.aborted) return Promise.resolve(false);
	if (ms <= 0) return Promise.resolve(true);
	return new Promise((resolve) => {
		const onAbort = () => {
			clearTimeout(timer);
			resolve(false);
		};
		const timer = setTimeout(() => {
			signal?.removeEventListener("abort", onAbort);
			resolve(true);
		}, ms);
		signal?.addEventListener("abort", onAbort, { once: true });
	});
}

export function omitFailedAssistantMessage(session: AutoRAGSearchSession, failedMessage: AssistantMessage): boolean {
	const piSession = session.piSession;
	if (piSession !== undefined) {
		const branch = piSession.sessionManager.getBranch();
		let targetEntryId: string | undefined;
		for (let i = branch.length - 1; i >= 0; i--) {
			const entry = branch[i];
			if (entry.type === "message" && entry.message === failedMessage) {
				targetEntryId = entry.id;
				break;
			}
		}
		if (targetEntryId === undefined) {
			for (let i = branch.length - 1; i >= 0; i--) {
				const entry = branch[i];
				if (entry.type !== "message") continue;
				if (entry.message.role === "assistant" && entry.message.stopReason === "error") {
					targetEntryId = entry.id;
				}
				break;
			}
		}
		if (targetEntryId !== undefined) {
			piSession.sessionManager.appendContextEdit(targetEntryId, null);
			session.agent.state.messages = piSession.sessionManager.buildSessionProjection().messages;
		}
	}
	const messages = session.agent.state.messages;
	const last = messages.at(-1);
	if (last === failedMessage || (last?.role === "assistant" && last.stopReason === "error")) {
		session.agent.state.messages = messages.slice(0, -1);
	}
	const trailing = session.agent.state.messages.at(-1);
	return trailing !== undefined && trailing.role !== "assistant" && trailing.role !== "system";
}
