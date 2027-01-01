import { randomUUID } from "node:crypto";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
	type FauxProviderRegistration,
	type FauxResponseStep,
	fauxAssistantMessage,
	fauxToolCall,
} from "@earendil-works/pi-ai";
import { registerFauxProvider } from "@earendil-works/pi-ai/compat";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import {
	computeModelRetryDelayMs,
	isTransientModelError,
	type ModelRetryOptions,
} from "../../src/agent/model-retry.ts";
import type { SearchDocumentsResponse } from "../../src/agent/search-documents.ts";
import { renderSearch } from "../../src/cli/output.ts";
import { baselineJev } from "../helpers/baseline-jev.ts";

let root: string;
let docs: string;
let registrations: FauxProviderRegistration[];

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-model-retry-"));
	docs = join(root, "docs");
	registrations = [];
	mkdirSync(docs, { recursive: true });
	writeFileSync(join(docs, "metrics.txt"), "Revenue growth was 42%.\n");
});

afterEach(() => {
	for (const registration of registrations) registration.unregister();
	rmSync(root, { recursive: true, force: true });
});

function createAgent(responses: readonly FauxResponseStep[], modelRetry: ModelRetryOptions): AutoRAGAgent {
	const registration = registerFauxProvider({
		api: `faux-${randomUUID()}`,
		models: [{ id: "retry-model" }],
	});
	registration.setResponses([...responses]);
	registrations.push(registration);
	return new AutoRAGAgent({
		model: registration.getModel(),
		searchPaths: [docs],
		workspacePath: join(root, "ws"),
		memoryPath: join(root, "memory.json"),
		minSync: { autoInstall: false },
		lightfind: false,
		dupey: false,
		filee: false,
		webSearch: false,
		rerank: false,
		persistPiSessions: false,
		cloudProbe: {
			cloudRoots: async () => [],
			datalessAmong: async () => new Set<string>(),
			providerOf: async () => undefined,
			canRelease: () => false,
			evict: async () => ({ ok: true as const }),
		},
		jev: baselineJev(),
		modelRetry,
	});
}

describe("model retry classification and backoff", () => {
	it("classifies transient provider and network errors as retryable", () => {
		const retryableErrors = [
			"429 Too Many Requests",
			"429 concurrent_request_limit",
			"concurrent_request_limit",
			"concurrency_limit exceeded",
			"500 Internal Server Error",
			"502 Bad Gateway",
			"503 Service Unavailable",
			"504 Gateway Timeout",
			"529 Overloaded",
			"read ECONNRESET",
			"socket hang up",
			"network reset",
			"Request timed out",
			"UND_ERR_SOCKET",
		];
		for (const errorMessage of retryableErrors) {
			const message = fauxAssistantMessage([], { stopReason: "error", errorMessage });
			expect(isTransientModelError(message)).toBe(true);
		}
	});

	it("rejects non-transient, quota, overflow, and non-error messages", () => {
		const nonRetryableErrors = [
			"401 Unauthorized: invalid_api_key",
			"403 Forbidden",
			"400 invalid_request_error: bad parameter",
			"404 model_not_found",
			"429 insufficient_quota: billing limit reached",
			"This model's maximum context length is 128000 tokens",
		];
		for (const errorMessage of nonRetryableErrors) {
			const message = fauxAssistantMessage([], { stopReason: "error", errorMessage });
			expect(isTransientModelError(message)).toBe(false);
		}
		expect(isTransientModelError(fauxAssistantMessage("ok", { stopReason: "stop" }))).toBe(false);
		expect(isTransientModelError(fauxAssistantMessage([], { stopReason: "aborted", errorMessage: "429" }))).toBe(
			false,
		);
	});

	it("computes bounded exponential backoff delays", () => {
		expect(computeModelRetryDelayMs(1, { baseDelayMs: 100, maxDelayMs: 500 })).toBe(100);
		expect(computeModelRetryDelayMs(2, { baseDelayMs: 100, maxDelayMs: 500 })).toBe(200);
		expect(computeModelRetryDelayMs(3, { baseDelayMs: 100, maxDelayMs: 500 })).toBe(400);
		expect(computeModelRetryDelayMs(4, { baseDelayMs: 100, maxDelayMs: 500 })).toBe(500);
		expect(computeModelRetryDelayMs(1, { baseDelayMs: 0 })).toBe(0);
	});
});

describe("AutoRAGAgent mid-loop transient error retry", () => {
	it("retries a mid-loop 429 concurrent_request_limit after a tool call and preserves tool results", async () => {
		const metricsPath = join(docs, "metrics.txt");
		let calls = 0;
		let sawToolResultOnRetry = false;
		let sawErrorAssistantOnRetry = false;
		const agent = createAgent(
			[
				() => {
					calls += 1;
					return fauxAssistantMessage([fauxToolCall("read", { path: metricsPath })], { stopReason: "toolUse" });
				},
				() => {
					calls += 1;
					return fauxAssistantMessage([], {
						stopReason: "error",
						errorMessage: "429 concurrent_request_limit",
					});
				},
				(context) => {
					calls += 1;
					sawToolResultOnRetry = context.messages.some((message) => message.role === "toolResult");
					sawErrorAssistantOnRetry = context.messages.some(
						(message) => message.role === "assistant" && message.stopReason === "error",
					);
					return fauxAssistantMessage("42%", { stopReason: "stop" });
				},
			],
			{ maxRetries: 3, baseDelayMs: 1 },
		);

		const response = await agent.searchDocuments("What was revenue growth?");

		expect(calls).toBe(3);
		expect(sawToolResultOnRetry).toBe(true);
		expect(sawErrorAssistantOnRetry).toBe(false);
		expect(response.degraded).toBeUndefined();
		expect(response.answer).toBe("42%");
		expect((response.diagnostics ?? []).map((d) => d.code)).not.toContain("model-request-failed");
		expect((response.diagnostics ?? []).map((d) => d.code)).not.toContain("no-final-answer");
	});

	it("retries bare concurrent_request_limit and 503 errors until success", async () => {
		let calls = 0;
		const agent = createAgent(
			[
				() => {
					calls += 1;
					return fauxAssistantMessage([], { stopReason: "error", errorMessage: "concurrent_request_limit" });
				},
				() => {
					calls += 1;
					return fauxAssistantMessage([], { stopReason: "error", errorMessage: "503 Service Unavailable" });
				},
				() => {
					calls += 1;
					return fauxAssistantMessage("42%", { stopReason: "stop" });
				},
			],
			{ maxRetries: 3, baseDelayMs: 1 },
		);

		const response = await agent.searchDocuments("What was revenue growth?");

		expect(calls).toBe(3);
		expect(response.degraded).toBeUndefined();
		expect(response.answer).toBe("42%");
		expect((response.diagnostics ?? []).map((d) => d.code)).not.toContain("model-request-failed");
	});

	it("does not retry non-transient 401 authentication errors and surfaces the verbatim error", async () => {
		const authError = "401 Unauthorized: invalid_api_key";
		let calls = 0;
		const agent = createAgent(
			Array.from({ length: 4 }, () => () => {
				calls += 1;
				return fauxAssistantMessage([], { stopReason: "error", errorMessage: authError });
			}),
			{ maxRetries: 3, baseDelayMs: 1 },
		);

		const response = await agent.searchDocuments("What was revenue growth?");

		expect(calls).toBe(1);
		expect(response.degraded).toBe(true);
		expect(response.diagnostics).toContainEqual(
			expect.objectContaining({
				code: "model-request-failed",
				severity: "error",
				message: `The model request failed: ${authError}`,
			}),
		);
		expect(response.diagnostics).toContainEqual(expect.objectContaining({ code: "no-final-answer" }));
	});

	it("does not retry permanent quota errors", async () => {
		const quotaError = "429 insufficient_quota: billing limit reached";
		let calls = 0;
		const agent = createAgent(
			Array.from({ length: 4 }, () => () => {
				calls += 1;
				return fauxAssistantMessage([], { stopReason: "error", errorMessage: quotaError });
			}),
			{ maxRetries: 3, baseDelayMs: 1 },
		);

		const response = await agent.searchDocuments("What was revenue growth?");

		expect(calls).toBe(1);
		expect(response.degraded).toBe(true);
		expect(response.diagnostics).toContainEqual(
			expect.objectContaining({
				code: "model-request-failed",
				severity: "error",
				message: `The model request failed: ${quotaError}`,
			}),
		);
	});

	it("stops after maxRetries on persistent 429 and surfaces the verbatim error", async () => {
		const persistentError = "429 concurrent_request_limit: retry budget test";
		let calls = 0;
		const agent = createAgent(
			Array.from({ length: 6 }, () => () => {
				calls += 1;
				return fauxAssistantMessage([], { stopReason: "error", errorMessage: persistentError });
			}),
			{ maxRetries: 2, baseDelayMs: 1 },
		);

		const response = await agent.searchDocuments("What was revenue growth?");

		expect(calls).toBe(3);
		expect(response.degraded).toBe(true);
		expect(response.diagnostics).toContainEqual(
			expect.objectContaining({
				code: "model-request-failed",
				severity: "error",
				message: `The model request failed: ${persistentError}`,
			}),
		);
		expect(response.diagnostics).toContainEqual(expect.objectContaining({ code: "no-final-answer" }));
	});
});

describe("renderSearch machine-readable error and truncation signals", () => {
	it("surfaces degraded and diagnostics in non-debug JSON output on degraded responses", () => {
		const degraded: SearchDocumentsResponse = {
			sessionId: "s-degraded",
			query: "q",
			results: [],
			answer: "fallback",
			searched: 0,
			warnings: [],
			degraded: true,
			diagnostics: [
				{ code: "no-final-answer", severity: "warning", message: "no final answer" },
				{ code: "model-request-failed", severity: "error", message: "429 concurrent_request_limit" },
			],
		};
		const parsed = JSON.parse(renderSearch(degraded, { json: true, debug: false })) as {
			degraded?: boolean;
			diagnostics?: Array<{ code: string; severity: string }>;
		};
		expect(parsed.degraded).toBe(true);
		expect(parsed.diagnostics?.map((d) => d.code)).toEqual(["no-final-answer", "model-request-failed"]);
	});

	it("surfaces answer-truncated diagnostic in non-debug JSON output without marking degraded", () => {
		const truncated: SearchDocumentsResponse = {
			sessionId: "s-trunc",
			query: "q",
			results: [],
			answer: "partial answer",
			searched: 0,
			warnings: [],
			diagnostics: [{ code: "answer-truncated", severity: "warning", message: "truncated" }],
		};
		const parsed = JSON.parse(renderSearch(truncated, { json: true, debug: false })) as {
			degraded?: boolean;
			diagnostics?: Array<{ code: string; severity: string }>;
		};
		expect(parsed.degraded).toBeUndefined();
		expect(parsed.diagnostics?.map((d) => d.code)).toEqual(["answer-truncated"]);
	});
});
