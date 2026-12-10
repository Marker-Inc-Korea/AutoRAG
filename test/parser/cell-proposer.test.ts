import type { Api, AssistantMessage, Model } from "@earendil-works/pi-ai";
import { describe, expect, it } from "vitest";
import { parseCellProposal, proposeCell } from "../../src/parser/cell-proposer.ts";
import type { VlmCompleteFn } from "../../src/parser/visual-extractor.ts";

const CONFIGURED_MODEL: Model<Api> = {
	id: "vision-1",
	name: "vision-1",
	api: "openai-completions",
	provider: "example",
	baseUrl: "http://127.0.0.1:9/v1",
	reasoning: false,
	input: ["text", "image"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 128_000,
	maxTokens: 8_192,
};

const REQUEST = {
	question: "2026년 9월 첫째아 구성비는?",
	image: { data: new Uint8Array([1, 2, 3]), mimeType: "image/png" as const },
};

const ANSWER = '{"found": true, "value": "63.4", "identifiers": ["첫째아"], "periods": ["2026년 9월"]}';

function reply(model: Model<Api>, text: string, stopReason: AssistantMessage["stopReason"] = "stop"): AssistantMessage {
	return {
		role: "assistant",
		content: [{ type: "text", text }],
		api: model.api,
		provider: model.provider,
		model: model.id,
		usage: {
			input: 0,
			output: 0,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 0,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		stopReason,
		timestamp: 0,
	};
}

describe("proposeCell", () => {
	it("sends the question and the page image to the configured model with its credential", async () => {
		const calls: Parameters<VlmCompleteFn>[] = [];
		const result = await proposeCell(REQUEST, {
			model: CONFIGURED_MODEL,
			apiKey: "configured-key",
			complete: async (...call) => {
				calls.push(call);
				return reply(call[0], ANSWER);
			},
		});
		expect(result).toEqual({
			ok: true,
			proposal: { value: "63.4", identifiers: ["첫째아"], periods: ["2026년 9월"] },
		});
		expect(calls).toHaveLength(1);
		const [model, context, options] = calls[0]!;
		expect(model).toBe(CONFIGURED_MODEL);
		expect(options?.apiKey).toBe("configured-key");
		expect(context.messages[0]?.content).toEqual([
			{ type: "text", text: "Question: 2026년 9월 첫째아 구성비는?" },
			{ type: "image", data: "AQID", mimeType: "image/png" },
		]);
	});

	it("retries one transient failure", async () => {
		let calls = 0;
		const result = await proposeCell(REQUEST, {
			model: CONFIGURED_MODEL,
			complete: async (model) => {
				calls++;
				if (calls === 1) throw new Error("503 Service Unavailable");
				return reply(model, ANSWER);
			},
		});
		expect(calls).toBe(2);
		expect(result.ok).toBe(true);
	});

	it("does not retry a rejected credential and reports the provider's message", async () => {
		let calls = 0;
		const result = await proposeCell(REQUEST, {
			model: CONFIGURED_MODEL,
			complete: async () => {
				calls++;
				throw new Error("401 Incorrect API key provided");
			},
		});
		expect(calls).toBe(1);
		expect(result).toEqual({ ok: false, diagnostic: "model-call-failed", detail: "401 Incorrect API key provided" });
	});

	it("stops after the second transient failure", async () => {
		let calls = 0;
		const result = await proposeCell(REQUEST, {
			model: CONFIGURED_MODEL,
			complete: async () => {
				calls++;
				throw new Error("429 Too Many Requests");
			},
		});
		expect(calls).toBe(2);
		expect(result).toEqual({ ok: false, diagnostic: "model-call-failed", detail: "429 Too Many Requests" });
	});

	it("reports an aborted call as a failed call", async () => {
		const result = await proposeCell(REQUEST, {
			model: CONFIGURED_MODEL,
			complete: async (model) => ({ ...reply(model, "", "aborted"), errorMessage: "Request was aborted" }),
		});
		expect(result).toEqual({ ok: false, diagnostic: "model-call-failed", detail: "Request was aborted" });
	});
});

describe("parseCellProposal", () => {
	it("reads the object out of a fenced or prefixed answer", () => {
		const proposal = { value: "63.4", identifiers: ["첫째아"], periods: ["2026년 9월"] };
		expect(parseCellProposal(`\`\`\`json\n${ANSWER}\n\`\`\``)).toEqual({ ok: true, proposal });
		expect(parseCellProposal(`Here is the answer: ${ANSWER}`)).toEqual({ ok: true, proposal });
	});

	it("treats a missing periods field as no period", () => {
		expect(parseCellProposal('{"found": true, "value": "5.9", "identifiers": ["교통"]}')).toEqual({
			ok: true,
			proposal: { value: "5.9", identifiers: ["교통"], periods: [] },
		});
	});

	it("abstains when the model found no single answer", () => {
		expect(parseCellProposal('{"found": false, "value": null, "identifiers": [], "periods": []}')).toEqual({
			ok: false,
			diagnostic: "model-abstained",
		});
	});

	it("abstains on an answer that is not the expected object", () => {
		for (const answer of [
			"The value is 63.4.",
			'{"found": true, "value": 63.4, "identifiers": ["첫째아"], "periods": []}',
			'{"found": true, "value": "63.4", "identifiers": "첫째아", "periods": []}',
			'{"value": "63.4", "identifiers": ["첫째아"], "periods": []}',
			'{"found": true, "value": "63.4"',
		]) {
			expect(parseCellProposal(answer)).toEqual({
				ok: false,
				diagnostic: "model-answer-unreadable",
				detail: answer,
			});
		}
	});
});
