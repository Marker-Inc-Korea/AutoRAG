import { createInterface } from "node:readline";
import type { Readable, Writable } from "node:stream";
import type { SendDestination } from "./types.ts";

export interface SendApprovalRequest {
	readonly channel: string;
	readonly destination?: string;
	readonly where?: SendDestination;
	readonly to?: readonly string[];
	readonly subject?: string;
	readonly text: string;
}

export type SendApprovalDecision = { readonly approved: true } | { readonly approved: false; readonly note?: string };

export type SendApprover = (request: SendApprovalRequest, signal?: AbortSignal) => Promise<SendApprovalDecision>;

export const SEND_APPROVAL_HEADING = "Send this message? It leaves this machine and cannot be undone.";

export function renderDraft(request: SendApprovalRequest): string {
	return [
		`channel: ${request.channel}${request.destination === undefined ? "" : ` (${request.destination})`}`,
		...(request.to === undefined || request.to.length === 0 ? [] : [`to: ${request.to.join(", ")}`]),
		...(request.subject === undefined ? [] : [`subject: ${request.subject}`]),
		"message:",
		request.text,
	].join("\n");
}

export function createTerminalSendApprover(streams: {
	readonly input: Readable;
	readonly output: Writable;
}): SendApprover {
	return (request) =>
		new Promise((resolve) => {
			const rl = createInterface({ input: streams.input, output: streams.output, terminal: false });
			let answered = false;
			const finish = (decision: SendApprovalDecision): void => {
				if (answered) return;
				answered = true;
				rl.close();
				resolve(decision);
			};
			streams.output.write(
				`\n${SEND_APPROVAL_HEADING}\n${renderDraft(request)}\n\nSend it? [y] yes, send  [n] no  or type what the assistant should do instead: `,
			);
			rl.once("line", (line) => {
				const answer = line.trim();
				if (/^y(es)?$/i.test(answer)) return finish({ approved: true });
				if (answer === "" || /^n(o)?$/i.test(answer)) return finish({ approved: false });
				finish({ approved: false, note: answer });
			});
			rl.once("close", () => finish({ approved: false }));
		});
}

export interface ElicitFormParams {
	readonly message: string;
	readonly requestedSchema: {
		type: "object";
		properties: {
			send: { type: "boolean"; title: string; description: string };
			note: { type: "string"; title: string };
		};
		required: string[];
	};
}

export type ElicitFn = (params: ElicitFormParams) => Promise<{
	readonly action: "accept" | "decline" | "cancel";
	readonly content?: Record<string, unknown> | undefined;
}>;

export function createElicitationSendApprover(elicit: ElicitFn | undefined): SendApprover | undefined {
	if (elicit === undefined) return undefined;
	return async (request) => {
		try {
			const result = await elicit({
				message: `${SEND_APPROVAL_HEADING}\n\n${renderDraft(request)}`,
				requestedSchema: {
					type: "object",
					properties: {
						send: {
							type: "boolean",
							title: "Send this message",
							description: "Yes sends exactly the text above.",
						},
						note: {
							type: "string",
							title: "If not: what should the assistant do instead? (optional)",
						},
					},
					required: ["send"],
				},
			});
			if (result.action !== "accept" || result.content?.send !== true) {
				const note = typeof result.content?.note === "string" ? result.content.note.trim() : "";
				return note === "" ? { approved: false } : { approved: false, note };
			}
			return { approved: true };
		} catch {
			return { approved: false };
		}
	};
}
