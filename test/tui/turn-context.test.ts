import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { describe, expect, it } from "vitest";
import { ERROR_TYPE, RERANK_FAILED_TYPE, TURN_CONTEXT_TYPE, UPDATE_TYPE } from "../../src/tui/contract.ts";
import { PendingTurn, terminalContext } from "../../src/tui/turn-context.ts";

function custom(customType: string, text: string, timestamp = 1): AgentMessage {
	return { role: "custom", customType, content: [{ type: "text", text }], display: false, timestamp };
}

describe("terminal turn context", () => {
	it("hands hidden context to the model as user messages in place", () => {
		const question: AgentMessage = { role: "user", content: [{ type: "text", text: "질문" }], timestamp: 1 };
		const out = terminalContext([question, custom(TURN_CONTEXT_TYPE, "generated", 2)]);
		expect(out[0]).toBe(question);
		expect(out[1]).toEqual({ role: "user", content: [{ type: "text", text: "generated" }], timestamp: 2 });
	});

	it("drops notices and keeps messages of other extensions", () => {
		const other = custom("someone-else", "kept");
		const out = terminalContext([
			custom(ERROR_TYPE, "a"),
			custom(UPDATE_TYPE, "b"),
			other,
			custom(RERANK_FAILED_TYPE, "c"),
		]);
		expect(out).toEqual([other]);
	});

	it("gives a pending context once", () => {
		const pending = new PendingTurn();
		expect(pending.take()).toBeUndefined();
		pending.set("first");
		pending.set("second");
		expect(pending.take()).toBe("second");
		expect(pending.take()).toBeUndefined();
	});
});
