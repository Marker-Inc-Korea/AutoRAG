import type { AgentToolResult } from "@earendil-works/pi-agent-core";
import type { Theme } from "@earendil-works/pi-coding-agent";
import { Text } from "@earendil-works/pi-tui";
import { type Static, Type } from "typebox";
import type { AnswerRevisionSession, Revision } from "./answer-revision.ts";
import type { TerminalTool } from "./pi-session.ts";

export const REVISE_ANSWER_TOOL_NAME = "revise_answer";

const reviseAnswerSchema = Type.Object({
	op: Type.Union([Type.Literal("confirm"), Type.Literal("retract"), Type.Literal("replace"), Type.Literal("add")], {
		description:
			"confirm: rarely needed — claims that are already right need no call. retract: the claim is wrong or unsupported; it is struck out. replace: the claim is wrong and this is the corrected claim. add: a new verified finding the first answer does not already state; never a source, date or explanation for a claim it already makes.",
	}),
	claimId: Type.Optional(
		Type.String({
			description: "confirm, retract, replace: the id of the first-answer claim (c1, c2, ...). Not for add.",
		}),
	),
	text: Type.Optional(
		Type.String({
			description:
				"replace, add: the corrected claim or the new finding, written like a first-answer claim and citing the evidence that supports it with its [eN] id. Not for confirm or retract.",
		}),
	),
	reason: Type.String({
		description:
			"One short line, in the user's language, saying why: the user reads it next to the change (for example the newer source that contradicts the claim).",
	}),
});

export type ReviseAnswerParams = Static<typeof reviseAnswerSchema>;

export interface ReviseAnswerDetails {
	readonly revision?: Revision;
}

export type ReviseAnswerTool = TerminalTool<typeof reviseAnswerSchema, ReviseAnswerDetails>;

export interface ReviseAnswerToolOptions {
	readonly session: () => AnswerRevisionSession | undefined;
	readonly announce: (revision: Revision) => void;
	readonly unsupported: (text: string) => Promise<readonly string[]>;
}

export const REVISE_ANSWER_PROMPT_RULE = `Apply corrections to the first answer via ${REVISE_ANSWER_TOOL_NAME} (one claim at a time) rather than rewriting it in your reply: retract or replace only factually wrong, unsupported, or outdated claims, and add only genuinely new verified findings (not extra citations or phrasing tweaks for claims already stated). A claim that is already right needs no call — leave it untouched instead of calling confirm or rephrasing it.`;
function reply(text: string, details: ReviseAnswerDetails, isError = false): AgentToolResult<ReviseAnswerDetails> {
	return { content: [{ type: "text", text }], details, ...(isError ? { isError: true } : {}) };
}

export function createReviseAnswerTool(options: ReviseAnswerToolOptions): ReviseAnswerTool {
	return {
		name: REVISE_ANSWER_TOOL_NAME,
		label: "Revise answer",
		description:
			"Correct the first answer the user has already read, one claim at a time. The first answer is split into claims c1, c2, ...; name the claim you change. The user sees the original struck through, the corrected text, and your reason. Use it only for a claim that is factually wrong, unsupported or outdated, or for a new verified finding the first answer does not already state. Wording, style, number format and translation choices are not a correction: do not use it to rephrase a claim that says the right thing, and do not restate claims that are right.",
		parameters: reviseAnswerSchema,
		executionMode: "sequential",
		renderCall: (args, theme) =>
			new Text(
				`${theme.style(REVISE_ANSWER_TOOL_NAME, { fg: "toolTitle", bold: true })} ${theme.fg("muted", `${args.op ?? ""}${args.claimId === undefined ? "" : ` ${args.claimId}`}`)}`,
				0,
				0,
			),
		renderResult: (result, _options, theme, context) => {
			const revision = result.details?.revision;
			if (context.isError || revision === undefined) {
				const message = result.content.map((part) => (part.type === "text" ? part.text : "")).join("");
				return new Text(theme.fg(context.isError ? "error" : "muted", message), 0, 0);
			}
			return new Text(formatRevision(revision, theme).join("\n"), 0, 0);
		},
		async execute(_toolCallId, params) {
			const session = options.session();
			if (session === undefined) {
				return reply(
					"There is no first answer to revise: none reached the user. Write the complete answer as your reply.",
					{},
					true,
				);
			}
			const request = {
				op: params.op,
				reason: params.reason,
				...(params.claimId === undefined ? {} : { claimId: params.claimId }),
				...(params.text === undefined ? {} : { text: params.text }),
			};
			const checked = session.check(request);
			if (!checked.ok) return reply(checked.message, {}, true);
			if (params.text !== undefined && (params.op === "replace" || params.op === "add")) {
				const unsupported = await options.unsupported(params.text);
				if (unsupported.length > 0) {
					return reply(
						`The cited evidence does not support this text: ${unsupported.join(", ")}. Cite evidence that does, or retract the claim instead.`,
						{},
						true,
					);
				}
			}
			const applied = session.apply(request);
			if (!applied.ok) return reply(applied.message, {}, true);
			options.announce(applied.revision);
			const left = session.unreviewed();
			return reply(
				`Applied (${applied.revision.op}${applied.revision.claimId === undefined ? "" : ` ${applied.revision.claimId}`}). ${
					left.length === 0 ? "Every claim has been reviewed." : `Not yet reviewed: ${left.join(", ")}.`
				}`,
				{ revision: { ...applied.revision, ...applied.written } },
			);
		},
	};
}

function markLines(
	text: string,
	mark: string,
	style: (line: string) => string,
	styleMark: (mark: string) => string,
): string[] {
	return text.split("\n").map((line) => styleMark(mark) + style(line));
}

export function formatRevision(revision: Revision, theme: Theme): string[] {
	const reason = revision.reason === "" ? "" : ` ${theme.fg("muted", `— ${revision.reason}`)}`;
	const subject = revision.claimId === undefined ? "" : ` ${revision.claimId}`;
	if (revision.op === "confirm") return [`${theme.fg("success", `✓ Checked${subject}`)}${reason}`];
	const headline = { replace: "Corrected", retract: "Retracted", add: "Added" }[revision.op];
	const lines = [`${theme.style(`✎ ${headline}${subject}`, { fg: "warning", bold: true })}${reason}`];
	if (revision.original !== undefined) {
		lines.push(
			...markLines(
				revision.original,
				"− ",
				(line) => theme.style(line, { fg: "error", strikethrough: true }),
				(mark) => theme.fg("error", mark),
			),
		);
	}
	if (revision.replacement !== undefined) {
		lines.push(
			...markLines(
				revision.replacement,
				"+ ",
				(line) => theme.fg("success", line),
				(mark) => theme.fg("success", mark),
			),
		);
	}
	return lines;
}
