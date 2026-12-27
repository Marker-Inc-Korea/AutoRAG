import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { describe, expect, it } from "vitest";
import { createProgressivePrefetchExtension, ProgressivePrefetchQueue } from "../../src/agent/progressive-prefetch.ts";

describe("ProgressivePrefetchQueue & extension", () => {
	it("drains late-arriving retrieval blocks into tool_result without blocking tool calls", async () => {
		const queue = new ProgressivePrefetchQueue();
		let toolResultHandler:
			| ((event: { toolName: string; content: Array<{ type: string; text?: string }> }) => Promise<unknown>)
			| undefined;
		let toolCallRegistered = false;

		const fakePi = {
			on(eventName: string, handler: (...args: unknown[]) => unknown) {
				if (eventName === "tool_call") toolCallRegistered = true;
				if (eventName === "tool_result") {
					toolResultHandler = handler as typeof toolResultHandler;
				}
			},
		} as unknown as ExtensionAPI;

		createProgressivePrefetchExtension(() => queue)(fakePi);
		expect(toolCallRegistered).toBe(false);
		expect(toolResultHandler).toBeDefined();

		const emptyResult = await toolResultHandler?.({
			toolName: "read",
			content: [{ type: "text", text: "file body" }],
		});
		expect(emptyResult).toBeUndefined();

		queue.enqueue("datasource:slack", "[e9] /slack/ch1\nLate Slack message confirming deadline");
		queue.enqueue("web", "[e10] https://example.com\nPublic rate update");

		const augmented = (await toolResultHandler?.({
			toolName: "read",
			content: [{ type: "text", text: "file body" }],
		})) as { content: Array<{ type: string; text?: string }> } | undefined;

		expect(augmented).toBeDefined();
		expect(augmented?.content).toHaveLength(2);
		expect(augmented?.content[1]?.text).toContain("[e9]");
		expect(augmented?.content[1]?.text).toContain("[e10]");
		expect(augmented?.content[1]?.text).toContain("datasource:slack");

		const secondPass = await toolResultHandler?.({
			toolName: "read",
			content: [{ type: "text", text: "next file" }],
		});
		expect(secondPass).toBeUndefined();
	});

	it("exposes pending blocks for post-turn drain when no tool call occurred", () => {
		const queue = new ProgressivePrefetchQueue();
		queue.enqueue("datasource:mail", "[e12] /mail/1\nLate email");
		expect(queue.hasPending()).toBe(true);
		const drained = queue.drain();
		expect(drained).toHaveLength(1);
		expect(drained[0]?.sourceLabel).toBe("datasource:mail");
		expect(queue.hasPending()).toBe(false);
	});
});
