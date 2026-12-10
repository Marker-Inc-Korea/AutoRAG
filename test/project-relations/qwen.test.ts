import { describe, expect, it, vi } from "vitest";
import { createQwenRelationJudge } from "../../src/project-relations/qwen.ts";
import { judgeInput, modelDecisions } from "./contract-examples.ts";

const environment = {
	QWEN_API_KEY: "unit-test-credential",
	QWEN_BASE_URL: "https://qwen.example/compatible-mode/v1",
	QWEN_MODEL: "unit-test-model",
	AUTORAG_RELATIONS_ALLOW_REMOTE: "1",
};

function reply(usage?: unknown): Response {
	return Response.json({
		choices: [{ finish_reason: "stop", message: { content: JSON.stringify({ decisions: modelDecisions }) } }],
		...(usage === undefined ? {} : { usage }),
	});
}

describe("Qwen relation adapter", () => {
	it("does not resolve credentials or call a provider at construction", () => {
		const fetcher = vi.fn<typeof fetch>();
		expect(typeof createQwenRelationJudge({ env: {}, fetch: fetcher })).toBe("function");
		expect(fetcher).not.toHaveBeenCalled();
	});

	it("requires explicit remote opt-in before any network call", async () => {
		const fetcher = vi.fn<typeof fetch>();
		await expect(
			createQwenRelationJudge({
				env: { ...environment, AUTORAG_RELATIONS_ALLOW_REMOTE: undefined },
				fetch: fetcher,
			})(judgeInput),
		).rejects.toThrow();
		expect(fetcher).not.toHaveBeenCalled();
	});

	it("requires an environment credential and base URL when judging", async () => {
		for (const env of [
			{ ...environment, QWEN_API_KEY: undefined },
			{ ...environment, QWEN_BASE_URL: undefined },
		]) {
			const fetcher = vi.fn<typeof fetch>();
			await expect(createQwenRelationJudge({ env, fetch: fetcher })(judgeInput)).rejects.toThrow();
			expect(fetcher).not.toHaveBeenCalled();
		}
	});

	it("sends structured input and maps only supplied usage", async () => {
		const fetcher = vi.fn<typeof fetch>().mockResolvedValue(reply({ prompt_tokens: 100, completion_tokens: 20 }));
		const result = await createQwenRelationJudge({ env: environment, fetch: fetcher })(judgeInput);
		const [url, options] = fetcher.mock.calls[0]!;
		expect(String(url)).toBe("https://qwen.example/compatible-mode/v1/chat/completions");
		expect(new Headers(options?.headers).get("authorization")).toBe(`Bearer ${environment.QWEN_API_KEY}`);
		const request = JSON.parse(String(options?.body));
		expect(request.model).toBe("unit-test-model");
		expect(JSON.parse(request.messages[1].content)).toEqual(judgeInput);
		expect(result.decisions).toEqual(modelDecisions);
		expect(result.usage).toEqual({ inputTokens: 100, outputTokens: 20 });
		expect(result.modelCalls).toBe(1);
		expect(result.durationMs).toBeGreaterThanOrEqual(0);
	});

	it("reads decisions wrapped in a single JSON code fence", async () => {
		const content = `\`\`\`json\n${JSON.stringify({ decisions: modelDecisions })}\n\`\`\``;
		const fetcher = vi
			.fn<typeof fetch>()
			.mockResolvedValue(Response.json({ choices: [{ finish_reason: "stop", message: { content } }] }));
		expect((await createQwenRelationJudge({ env: environment, fetch: fetcher })(judgeInput)).decisions).toEqual(
			modelDecisions,
		);
	});

	it("leaves unreported usage unknown", async () => {
		const fetcher = vi.fn<typeof fetch>().mockResolvedValue(reply());
		expect((await createQwenRelationJudge({ env: environment, fetch: fetcher })(judgeInput)).usage).toBeUndefined();
	});

	it("preserves provider failure while preventing credential reflection", async () => {
		const fetcher = vi
			.fn<typeof fetch>()
			.mockResolvedValue(new Response(`rate-limit:${environment.QWEN_API_KEY}`, { status: 429 }));
		await expect(createQwenRelationJudge({ env: environment, fetch: fetcher })(judgeInput)).rejects.toMatchObject({
			message: "Qwen HTTP 429: rate-limit:[redacted]",
		});
	});

	it.each([
		new Response("invalid-json", { status: 200 }),
		Response.json({ choices: [{ finish_reason: "length", message: { content: "{}" } }] }),
		Response.json({ choices: [{ finish_reason: "stop", message: { content: "invalid-json" } }] }),
		Response.json({ choices: [{ finish_reason: "stop", message: { content: "```json\n{}\n```\nextra" } }] }),
		Response.json({
			choices: [
				{ finish_reason: "stop", message: { content: JSON.stringify({ decisions: [], status: "trusted" }) } },
			],
		}),
	])("rejects malformed or incomplete successful responses", async (response) => {
		const fetcher = vi.fn<typeof fetch>().mockResolvedValue(response);
		await expect(createQwenRelationJudge({ env: environment, fetch: fetcher })(judgeInput)).rejects.toThrow();
	});

	it("honors pre-aborted requests without network access", async () => {
		const controller = new AbortController();
		const reason = new Error("unit-test-cancellation");
		controller.abort(reason);
		const fetcher = vi.fn<typeof fetch>();
		await expect(
			createQwenRelationJudge({ env: environment, fetch: fetcher })(judgeInput, { signal: controller.signal }),
		).rejects.toBe(reason);
		expect(fetcher).not.toHaveBeenCalled();
	});

	it("does not silently truncate oversized input", async () => {
		const fetcher = vi.fn<typeof fetch>();
		await expect(
			createQwenRelationJudge({ env: environment, fetch: fetcher, maxInputCharacters: 1 })(judgeInput),
		).rejects.toThrow();
		expect(fetcher).not.toHaveBeenCalled();
	});
});
