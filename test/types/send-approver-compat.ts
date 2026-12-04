/**
 * A host that embeds the library (the desktop app) answers a message the agent wants to send with its own approver.
 * This file only has to type-check: it is the contract that the public entry point exports what such a host needs.
 */
import type { AutoRAGAgentOptions, SendApprovalDecision, SendApprovalRequest, SendApprover } from "../../src/index.ts";

const approver: SendApprover = async (request: SendApprovalRequest): Promise<SendApprovalDecision> => {
	const whole: string = request.text;
	const to: readonly string[] | undefined = request.to;
	void whole;
	void to;
	return request.channel === "mail" ? { approved: true } : { approved: false, note: "ask me first" };
};

export const options: Pick<AutoRAGAgentOptions, "approveSend"> = { approveSend: approver };
