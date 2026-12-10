import type { AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import { Type } from "typebox";
import { SlipboxError, type SlipboxStore } from "./store.ts";

export const MANAGE_SLIPBOX_MEMO_TOOL_NAME = "manage_slipbox_memo";

export const SLIPBOX_LINK_RULES = [
	"Lines: `linked #N` is confirmed, `candidate #N` is not confirmed yet, `cut #N` was judged irrelevant; each names the other sources and a reason. Lines are hints: use the reason to decide what to open. If a cut reason still applies to this question give that source low priority, but you may read it.",
	"Confirm: never in the first answer that used the sources together. When a later turn continues the same context and the user did not reject that answer, `update` the candidate. `create` makes a confirmed link at once, only when the user asks for it.",
	"`update` replaces the whole link and cannot remove a member: first get the members from `history`, then send every one that has no `cutReason`.",
	"Cut: when the user calls a source irrelevant, `delete` with their words as `reason`. When three or more sources are left and only one is irrelevant, always pass that one as `member`; with two left, or when all are irrelevant, cut the whole link.",
	"Never restore a cut on your own, also after `slipbox-link-suppressed`: show the user its reason and time, ask, and only if they agree `update` that link with `restore: true`.",
].join("\n");

const manageSlipboxMemoSchema = Type.Object({
	action: Type.Union([
		Type.Literal("create"),
		Type.Literal("update"),
		Type.Literal("delete"),
		Type.Literal("history"),
	]),
	id: Type.Optional(Type.Integer({ minimum: 1, description: "update, delete, history: link number from a line." })),
	members: Type.Optional(
		Type.Array(Type.String(), { description: "create, update: every address the link should hold, at least two." }),
	),
	member: Type.Optional(Type.String({ description: "delete: cut only this address and keep the rest of the link." })),
	reason: Type.Optional(
		Type.String({ description: "create, update, delete: required, one line on why the sources belong or do not." }),
	),
	title: Type.Optional(Type.String({ description: "create, update: short name of the link." })),
	restore: Type.Optional(Type.Boolean({ description: "update: revive a cut, only after the user agreed." })),
});

export interface ManageSlipboxMemoDetails {
	readonly action: string;
}

export function createManageSlipboxMemoTool(
	store: () => SlipboxStore | undefined,
): AgentTool<typeof manageSlipboxMemoSchema, ManageSlipboxMemoDetails> {
	return {
		name: MANAGE_SLIPBOX_MEMO_TOOL_NAME,
		label: "Manage Slipbox Links",
		description: [
			"Confirm, edit, cut, or inspect the Slipbox links shown as lines beside search results. Sources cited together become a candidate automatically after the answer.",
			SLIPBOX_LINK_RULES,
			"New page of a file: unless the candidate holds the whole file, only a page an earlier answer cited can be confirmed. Cite it together with the other sources; that answer makes a new candidate, and next turn you `update` that one.",
			"Open an address: `read` a local path with its `#` part or a Slack message; pass a channel or instance address without `#` as a search scope; `web_fetch` a URL.",
		].join("\n"),
		parameters: manageSlipboxMemoSchema,
		async execute(_toolCallId, params): Promise<AgentToolResult<ManageSlipboxMemoDetails>> {
			const slipbox = store();
			if (slipbox === undefined) throw new Error("Slipbox is off in this session.");
			try {
				return {
					content: [{ type: "text", text: JSON.stringify(slipbox.act(params)) }],
					details: { action: params.action },
				};
			} catch (error) {
				if (!(error instanceof SlipboxError)) throw error;
				const link = error.link === undefined ? "" : `\n${JSON.stringify(error.link)}`;
				throw new Error(`${error.code}: ${error.message}${link}`, { cause: error });
			}
		},
	};
}
