import { createInterface } from "node:readline";
import type { Readable, Writable } from "node:stream";
import type { SendDestination } from "./types.ts";

/**
 * How a message is put to the person before it leaves the machine.
 *
 * A send cannot be taken back, so every `send_message` call is shown to the person first, whatever surface the
 * agent runs on. The agent does not know which surface that is: the host hands it a {@link SendApprover} that
 * asks in the way that surface can (a terminal prompt in `autorag search`, an elicitation through an MCP client,
 * a card in the desktop app) and the terminal UI asks through its own dialog. An approver must show the whole
 * `text`, never a cut of it, because the person approves exactly what leaves.
 */
export interface SendApprovalRequest {
	/** The configured channel id the model chose. */
	readonly channel: string;
	/** One line on where this channel goes and from whom, from the channel itself; absent for an unknown channel. */
	readonly destination?: string;
	/** The same place as data, for a host that words it in the person's language; absent for a channel that has none. */
	readonly where?: SendDestination;
	readonly to?: readonly string[];
	readonly subject?: string;
	readonly text: string;
}

export type SendApprovalDecision =
	| { readonly approved: true }
	/** `note` is what the person said the assistant should do instead, passed back to the model. */
	| { readonly approved: false; readonly note?: string };

export type SendApprover = (request: SendApprovalRequest, signal?: AbortSignal) => Promise<SendApprovalDecision>;

export const SEND_APPROVAL_HEADING = "Send this message? It leaves this machine and cannot be undone.";

/** The draft, in full: every approver that renders text uses this, so the person sees the same thing everywhere. */
export function renderDraft(request: SendApprovalRequest): string {
	return [
		`channel: ${request.channel}${request.destination === undefined ? "" : ` (${request.destination})`}`,
		...(request.to === undefined || request.to.length === 0 ? [] : [`to: ${request.to.join(", ")}`]),
		...(request.subject === undefined ? [] : [`subject: ${request.subject}`]),
		"message:",
		request.text,
	].join("\n");
}

/**
 * `autorag search` and other command-line runs: print the draft and read the answer from the terminal. A plain
 * yes sends; no or nothing does not; anything else is what the assistant should do instead.
 */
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

/** The slice of an MCP server this needs: ask the person through the client with a form of yes/no and an optional note. */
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

/**
 * MCP: the client asks the person (elicitation). `undefined` when the client cannot, so the agent is told nobody
 * can be asked instead of being allowed to send on its own say-so.
 */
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
