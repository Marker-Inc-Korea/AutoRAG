import type { Api, AssistantMessage, Model } from "@earendil-works/pi-ai";
import { beforeEach, describe, expect, it, vi } from "vitest";

const completeSimple = vi.hoisted(() => vi.fn());
vi.mock("@earendil-works/pi-ai/compat", async (importOriginal) => ({
	...(await importOriginal<typeof import("@earendil-works/pi-ai/compat")>()),
	completeSimple,
}));

import { createModelVersionDiffCompleter } from "../../src/dupey/version-diff.ts";
import { useSecretRedaction } from "../helpers/secret-redaction.ts";

const model = {
	id: "m",
	name: "m",
	api: "openai-completions",
	provider: "openrouter",
	baseUrl: "https://example.invalid/v1",
	reasoning: false,
	input: ["text"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 8000,
	maxTokens: 256,
} satisfies Model<Api>;

useSecretRedaction();

describe("version-diff summary completer", () => {
	beforeEach(() => {
		completeSimple.mockReset();
		completeSimple.mockResolvedValue({
			role: "assistant",
			content: [{ type: "text", text: "summary" }],
			stopReason: "stop",
		} as unknown as AssistantMessage);
	});

	it("redacts secrets in the diff before it reaches the chat model", async () => {
		const token = `ghp_${"a1B2c3D4e5F6g7H8i9J0kLmNoPqRsTuVwXyZ"}`;
		const complete = createModelVersionDiffCompleter({ model });
		await complete({
			systemPrompt: "summarize",
			userPrompt: `v1.docx -> v2.docx (+1/-1)\n- GITHUB_TOKEN=old\n+ GITHUB_TOKEN=${token}\n+ Your verification code is 482916\n+ release 2026-11-30`,
		});
		const context = completeSimple.mock.calls[0]?.[1] as { messages: Array<{ content: string }> };
		const sent = context.messages[0]?.content ?? "";
		expect(sent).not.toContain(token);
		expect(sent).not.toContain("482916");
		expect(sent).toContain("[REDACTED:");
		expect(sent).toContain("release 2026-11-30");
	});
});
