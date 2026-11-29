import { PassThrough } from "node:stream";
import { describe, expect, it } from "vitest";
import {
	createElicitationSendApprover,
	createTerminalSendApprover,
	renderDraft,
	type SendApprovalRequest,
} from "../../src/messaging/approvers.ts";

const request: SendApprovalRequest = {
	channel: "mail",
	destination: 'email from your own mailbox (Himalaya account "gmail")',
	to: ["minji@example.com"],
	subject: "Q3 numbers",
	text: "Attached.\n두 번째 줄",
};

describe("renderDraft", () => {
	it("shows the channel, where it goes from, the recipients, the subject, and the whole text", () => {
		const text = renderDraft(request);
		expect(text).toContain("channel: mail");
		expect(text).toContain('Himalaya account "gmail"');
		expect(text).toContain("to: minji@example.com");
		expect(text).toContain("subject: Q3 numbers");
		expect(text).toContain("Attached.\n두 번째 줄");
	});

	it("never cuts the text, however long: the person approves exactly what leaves", () => {
		const long = "x".repeat(50_000);
		expect(renderDraft({ ...request, text: long })).toContain(long);
	});

	it("leaves out what a chat channel does not have", () => {
		const text = renderDraft({ channel: "tg", text: "hi" });
		expect(text).not.toContain("to:");
		expect(text).not.toContain("subject:");
	});
});

function terminal(answer: string | undefined) {
	const input = new PassThrough();
	const output = new PassThrough();
	let shown = "";
	output.on("data", (chunk) => {
		shown += String(chunk);
	});
	const approver = createTerminalSendApprover({ input, output });
	const pending = approver(request);
	// The prompt is written before the answer is read.
	queueMicrotask(() => {
		if (answer === undefined) input.end();
		else input.write(`${answer}\n`);
	});
	return { pending, shown: () => shown };
}

describe("terminal approver (autorag search)", () => {
	it("shows the draft and sends only on a plain yes", async () => {
		for (const yes of ["y", "Y", "yes", " YES "]) {
			const t = terminal(yes);
			expect(await t.pending, yes).toEqual({ approved: true });
			expect(t.shown()).toContain("minji@example.com");
			expect(t.shown()).toContain("Attached.");
		}
	});

	it("does not send on no, on nothing, or on the input closing", async () => {
		for (const answer of ["n", "no", "", undefined]) {
			expect(await terminal(answer).pending, String(answer)).toEqual({ approved: false });
		}
	});

	it("takes any other text as what the assistant should do instead", async () => {
		expect(await terminal("make it shorter first").pending).toEqual({
			approved: false,
			note: "make it shorter first",
		});
	});

	it("never treats a stray 'yes, but ...' as a yes", async () => {
		expect(await terminal("yes but cc my boss").pending).toEqual({ approved: false, note: "yes but cc my boss" });
	});
});

type Elicit = Parameters<typeof createElicitationSendApprover>[0];

function elicitor(result: { action: "accept" | "decline" | "cancel"; content?: Record<string, unknown> }) {
	const seen: { message: string; schema: unknown }[] = [];
	const elicit: NonNullable<Elicit> = async (params) => {
		seen.push({ message: params.message, schema: params.requestedSchema });
		return result;
	};
	return { elicit, seen };
}

describe("elicitation approver (MCP)", () => {
	it("is absent when the client cannot ask the person", () => {
		expect(createElicitationSendApprover(undefined)).toBeUndefined();
	});

	it("asks the person through the client with the whole draft, and sends on an accepted yes", async () => {
		const { elicit, seen } = elicitor({ action: "accept", content: { send: true } });
		const approver = createElicitationSendApprover(elicit);
		expect(await approver?.(request)).toEqual({ approved: true });
		expect(seen).toHaveLength(1);
		expect(seen[0]?.message).toContain("minji@example.com");
		expect(seen[0]?.message).toContain("Attached.\n두 번째 줄");
		expect(JSON.stringify(seen[0]?.schema)).toContain('"send"');
	});

	it("does not send on an accepted no, a decline, or a cancel", async () => {
		for (const result of [
			{ action: "accept", content: { send: false } },
			{ action: "accept", content: {} },
			{ action: "decline" },
			{ action: "cancel" },
		] as const) {
			const approver = createElicitationSendApprover(elicitor(result).elicit);
			expect(await approver?.(request), JSON.stringify(result)).toMatchObject({ approved: false });
		}
	});

	it("passes the person's note on a refusal back to the model", async () => {
		const approver = createElicitationSendApprover(
			elicitor({ action: "accept", content: { send: false, note: "draft it for me instead" } }).elicit,
		);
		expect(await approver?.(request)).toEqual({ approved: false, note: "draft it for me instead" });
	});

	it("treats a client that errors as no approval, never as a yes", async () => {
		const approver = createElicitationSendApprover(async () => {
			throw new Error("client went away");
		});
		expect(await approver?.(request)).toMatchObject({ approved: false });
	});
});
