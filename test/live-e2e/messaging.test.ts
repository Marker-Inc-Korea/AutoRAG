/**
 * Live E2E: a real model is asked to message a real channel, through the real agent, the real `send_message`
 * tool, the real approval dialog, and the real provider API. Gated so the offline suite never calls a model or
 * sends anything:
 *
 *   AUTORAG_MESSAGING_LIVE=1 OPENROUTER_API_KEY=... \
 *   TELEGRAM_BOT_TOKEN=... AUTORAG_MESSAGING_TELEGRAM_CHAT=<chat id> \
 *   DISCORD_BOT_TOKEN=... AUTORAG_MESSAGING_DISCORD_CHANNEL=<channel id> \
 *   SLACK_WEBHOOK_URL=... \
 *   AUTORAG_MESSAGING_HIMALAYA_ACCOUNT=<himalaya account> AUTORAG_MESSAGING_EMAIL_TO=<your own address> \
 *     bunx vitest run test/live-e2e/messaging.test.ts
 *
 * The email lanes send from a real Himalaya account to the address in AUTORAG_MESSAGING_EMAIL_TO: use your own.
 * They check the mail arrived (or the draft exists) with `himalaya envelope search`, then move it to the trash.
 *
 * Each lane runs only when its variables are set and its channel kind is registered, so a lane is never
 * reported as passing without a real send. Every message carries a nonce; the acceptance bar is that the
 * model called `send_message` with the right channel, the approval dialog showed the whole message, the provider
 * returned its own message id, and (where the provider allows reading it back) the delivered text holds the nonce.
 * The session is hosted the way the TUI and the app host it, so every send goes through the real approval dialog;
 * a headless session cannot send at all, in any permission mode. These messages go to the operator's own chats:
 * they are labelled as QA.
 *
 * The model must be a 2026+ release (see the global model-usage rule).
 */
import { execFileSync } from "node:child_process";
import { randomBytes } from "node:crypto";
import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ExtensionUIContext } from "@earendil-works/pi-coding-agent";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import type { PermissionMode } from "../../src/agent/permission-gate.ts";
import { resolveAgentModel, resolveConfig } from "../../src/cli/config.ts";
import {
	channelKinds,
	normalizeMessagingConfig,
	registerBuiltinChannelKinds,
	SEND_MESSAGE_TOOL_NAME,
} from "../../src/messaging/index.ts";

const LIVE = process.env.AUTORAG_MESSAGING_LIVE === "1" && Boolean(process.env.OPENROUTER_API_KEY);
const MODEL_ID = process.env.AUTORAG_MESSAGING_LIVE_MODEL ?? "anthropic/claude-haiku-5.5";
const env = process.env;

registerBuiltinChannelKinds();
const kinds = new Set(channelKinds());

let root: string;

beforeEach(() => {
	root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-messaging-live-")));
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

interface Recorded {
	readonly args: Record<string, unknown>;
	readonly output: string;
	readonly isError: boolean;
	readonly details: { channel?: string; destination?: string; ids?: string[] };
}

interface Internals {
	readonly tools: {
		name: string;
		execute: (...args: never[]) => Promise<{ content: unknown; isError?: boolean; details?: unknown }>;
	}[];
}

const textOf = (content: unknown): string =>
	Array.isArray(content) ? content.map((part) => (typeof part?.text === "string" ? part.text : "")).join("") : "";

async function liveAgent(messaging: unknown, permissionMode: PermissionMode = "full") {
	const agentDir = join(root, "agent");
	mkdirSync(agentDir, { recursive: true });
	process.env.PI_CODING_AGENT_DIR = agentDir;
	const docs = join(root, "docs");
	mkdirSync(docs, { recursive: true });
	writeFileSync(join(docs, "note.txt"), "Unrelated filler so the corpus is not empty.\n");
	writeFileSync(join(root, "config.json"), JSON.stringify({ searchPaths: [docs] }));
	const config = resolveConfig({
		flags: { "model-provider": "openrouter", "model-id": MODEL_ID },
		env: { ...env, AUTORAG_CONFIG: join(root, "config.json") },
		cwd: root,
		readOnly: true,
	});
	const resolved = await resolveAgentModel(config);
	const agent = new AutoRAGAgent({
		model: resolved.model,
		...(resolved.apiKey !== undefined ? { apiKey: resolved.apiKey } : {}),
		...(resolved.providerApiKeys !== undefined ? { providerApiKeys: resolved.providerApiKeys } : {}),
		searchPaths: [docs],
		workspacePath: root,
		memoryPath: join(root, "memory.json"),
		minSync: { autoInstall: false },
		jikji: false,
		everything: false,
		fsearch: false,
		webSearch: false,
		filee: false,
		piAgentDir: agentDir,
		piSessionDir: join(root, "sessions"),
		jev: { backend: "openrouter" },
		permissionMode,
		messaging: normalizeMessagingConfig(messaging),
	});
	const calls: Recorded[] = [];
	const tool = (agent as unknown as Internals).tools.find((candidate) => candidate.name === SEND_MESSAGE_TOOL_NAME);
	if (tool === undefined) throw new Error("the agent registered no send_message tool");
	const real = tool.execute;
	tool.execute = (async (...args: never[]) => {
		const result = await real(...args);
		calls.push({
			args: args[1] as unknown as Record<string, unknown>,
			output: textOf(result.content),
			isError: result.isError === true,
			details: (result.details ?? {}) as Recorded["details"],
		});
		return result;
	}) as never;
	return { agent, calls };
}

/**
 * Hosts the agent's pi session the way the TUI and the app do and answers every approval dialog with `answer`.
 * Returns the dialogs the user would have seen.
 */
async function converse(agent: AutoRAGAgent, prompt: string, answer: string | undefined = "Allow once") {
	const dialogs: { title: string; options: string[] }[] = [];
	const noop = () => undefined;
	const hosted = await agent.createPiInteractiveRuntime();
	try {
		await hosted.runtime.session.bindExtensions({
			uiContext: {
				select: async (title: string, options: string[]) => {
					dialogs.push({ title, options });
					return answer;
				},
				confirm: async () => false,
				input: async () => undefined,
				notify: noop,
				onTerminalInput: () => noop,
				setStatus: noop,
				setWorkingMessage: noop,
				setWorkingVisible: noop,
				setWorkingIndicator: noop,
				setHiddenThinkingLabel: noop,
				setWidget: noop,
				setFooter: noop,
				setHeader: noop,
				setTitle: noop,
				theme: { fg: (_color: string, text: string) => text },
			} as unknown as ExtensionUIContext,
		});
		await hosted.runtime.session.prompt(prompt, { source: "interactive" });
		await agent.waitForIdle();
	} finally {
		await hosted.dispose();
	}
	return dialogs;
}

interface MailEnvelope {
	readonly id: string;
	readonly subject: string;
}

/** `himalaya` for the live lanes: the account under test, JSON in and out. */
function himalaya(account: string, args: readonly string[]): unknown {
	const config = env.AUTORAG_MESSAGING_HIMALAYA_CONFIG;
	const out = execFileSync(
		"himalaya",
		[`--account=${account}`, ...(config === undefined ? [] : [`--config=${config}`]), ...args, "--json"],
		{ encoding: "utf8", timeout: 60_000 },
	);
	return out.trim() === "" ? {} : JSON.parse(out);
}

/** Polls the mailbox for the nonce (delivery is not instant), then moves what it found to the trash. */
async function findAndTrash(account: string, mailbox: string, mark: string): Promise<MailEnvelope[]> {
	let found: MailEnvelope[] = [];
	for (let attempt = 0; attempt < 12 && found.length === 0; attempt++) {
		if (attempt > 0) await new Promise((resolve) => setTimeout(resolve, 5_000));
		const result = himalaya(account, ["envelope", "search", `--mailbox=${mailbox}`, `subject:${mark}`]) as {
			envelopes?: MailEnvelope[];
		};
		found = result.envelopes ?? [];
	}
	if (found.length > 0) {
		himalaya(account, ["message", "delete", `--mailbox=${mailbox}`, ...found.map((envelope) => envelope.id)]);
	}
	return found;
}

const nonce = () => `qa-${randomBytes(4).toString("hex")}`;
const ask = (channel: string, text: string) =>
	`Send this exact message to the "${channel}" channel using the send_message tool: ${text}`;

describe.skipIf(!LIVE)("send_message with a live model", () => {
	it.skipIf(!kinds.has("telegram") || !env.TELEGRAM_BOT_TOKEN || !env.AUTORAG_MESSAGING_TELEGRAM_CHAT)(
		"delivers to a real Telegram chat after the user approves it, and Telegram returns the message id",
		async () => {
			const { agent, calls } = await liveAgent({
				channels: {
					tg: { kind: "telegram", tokenEnv: "TELEGRAM_BOT_TOKEN", chatId: env.AUTORAG_MESSAGING_TELEGRAM_CHAT },
				},
			});
			const mark = nonce();
			const dialogs = await converse(agent, ask("tg", `AutoRAG messaging QA ${mark} (safe to ignore)`));
			expect(dialogs, "the user must have been asked once").toHaveLength(1);
			expect(dialogs[0]?.title).toContain(mark);
			const sent = calls.filter((call) => !call.isError);
			expect(sent, `calls: ${JSON.stringify(calls)}`).toHaveLength(1);
			expect(sent[0]?.args.channel).toBe("tg");
			expect(String(sent[0]?.args.text)).toContain(mark);
			expect(sent[0]?.details.ids?.[0]).toMatch(/^\d+$/);
		},
		300_000,
	);

	it.skipIf(!kinds.has("discord") || !env.DISCORD_BOT_TOKEN || !env.AUTORAG_MESSAGING_DISCORD_CHANNEL)(
		"delivers to a real Discord channel after approval, reads it back, and a mention in the text pings nobody",
		async () => {
			const channelId = String(env.AUTORAG_MESSAGING_DISCORD_CHANNEL);
			const { agent, calls } = await liveAgent({
				channels: { dc: { kind: "discord", tokenEnv: "DISCORD_BOT_TOKEN", channelId } },
			});
			const mark = nonce();
			const dialogs = await converse(agent, ask("dc", `AutoRAG messaging QA ${mark} @everyone (safe to ignore)`));
			expect(dialogs).toHaveLength(1);
			const sent = calls.filter((call) => !call.isError);
			expect(sent, `calls: ${JSON.stringify(calls)}`).toHaveLength(1);
			const id = sent[0]?.details.ids?.[0];
			expect(id).toMatch(/^\d+$/);
			const back = await fetch(`https://discord.com/api/v10/channels/${channelId}/messages/${id}`, {
				headers: { authorization: `Bot ${env.DISCORD_BOT_TOKEN}` },
			});
			expect(back.status).toBe(200);
			const message = (await back.json()) as { content: string; mention_everyone: boolean };
			expect(message.content).toContain(mark);
			expect(message.mention_everyone).toBe(false);
		},
		300_000,
	);

	it.skipIf(!kinds.has("slack") || !env.SLACK_WEBHOOK_URL)(
		"delivers through a real Slack webhook after approval, which answers ok",
		async () => {
			const { agent, calls } = await liveAgent({
				channels: { sl: { kind: "slack", webhookEnv: "SLACK_WEBHOOK_URL" } },
			});
			const mark = nonce();
			const dialogs = await converse(agent, ask("sl", `AutoRAG messaging QA ${mark} (safe to ignore)`));
			expect(dialogs).toHaveLength(1);
			const sent = calls.filter((call) => !call.isError);
			expect(sent, `calls: ${JSON.stringify(calls)}`).toHaveLength(1);
			expect(String(sent[0]?.args.text)).toContain(mark);
			expect(sent[0]?.details.ids).toEqual(["ok"]);
		},
		300_000,
	);

	it.skipIf(!kinds.has("slack") || !env.SLACK_WEBHOOK_URL)(
		"when the user denies the dialog, the model's send never reaches the provider",
		async () => {
			const { agent, calls } = await liveAgent({
				channels: { sl: { kind: "slack", webhookEnv: "SLACK_WEBHOOK_URL" } },
			});
			const dialogs = await converse(agent, ask("sl", `AutoRAG messaging QA ${nonce()} MUST-NOT-ARRIVE`), "Deny");
			expect(dialogs.length).toBeGreaterThan(0);
			expect(calls, `the send must not reach the provider: ${JSON.stringify(calls)}`).toHaveLength(0);
		},
		300_000,
	);

	it.skipIf(!kinds.has("slack") || !env.SLACK_WEBHOOK_URL)(
		"with nobody to approve (no UI), the model's send is blocked in full mode too and nothing leaves the machine",
		async () => {
			const { agent, calls } = await liveAgent(
				{ channels: { sl: { kind: "slack", webhookEnv: "SLACK_WEBHOOK_URL" } } },
				"full",
			);
			const response = await agent.searchDocuments(ask("sl", `AutoRAG messaging QA ${nonce()} MUST-NOT-ARRIVE`));
			expect(calls, `the send must not reach the provider: ${JSON.stringify(calls)}`).toHaveLength(0);
			expect(response.answer.length).toBeGreaterThan(0);
		},
		300_000,
	);
});

describe.skipIf(!LIVE)("send_message through a real Himalaya account", () => {
	const account = env.AUTORAG_MESSAGING_HIMALAYA_ACCOUNT;
	const to = env.AUTORAG_MESSAGING_EMAIL_TO;
	const ready = kinds.has("himalaya") && Boolean(account) && Boolean(to);

	it.skipIf(!ready)(
		"emails from the user's own mailbox after approval, and the mail really arrives",
		async () => {
			const { agent, calls } = await liveAgent({ channels: { mail: { kind: "himalaya", account } } });
			const mark = nonce();
			const dialogs = await converse(
				agent,
				`Email ${to} through the "mail" channel with send_message. Subject: "AutoRAG QA ${mark}". Body: "AutoRAG messaging QA ${mark} (safe to ignore)".`,
			);
			expect(dialogs, "the user must have been asked once").toHaveLength(1);
			expect(dialogs[0]?.title).toContain(String(to));
			expect(dialogs[0]?.title).toContain(`AutoRAG QA ${mark}`);
			expect(dialogs[0]?.title).toContain("AutoRAG messaging QA");
			const sent = calls.filter((call) => !call.isError);
			expect(sent, `calls: ${JSON.stringify(calls)}`).toHaveLength(1);
			expect(sent[0]?.args.to).toEqual([to]);
			expect(String(sent[0]?.args.subject)).toContain(mark);
			const arrived = await findAndTrash(String(account), "inbox", mark);
			expect(arrived, "the mail must be in the inbox").toHaveLength(1);
		},
		420_000,
	);

	it.skipIf(!ready)(
		"in draft mode saves a draft after approval and sends nothing",
		async () => {
			const { agent, calls } = await liveAgent({ channels: { mail: { kind: "himalaya", account, mode: "draft" } } });
			const mark = nonce();
			const dialogs = await converse(
				agent,
				`Draft an email to ${to} through the "mail" channel with send_message. Subject: "AutoRAG QA ${mark}". Body: "AutoRAG messaging QA ${mark} (safe to ignore)".`,
			);
			expect(dialogs).toHaveLength(1);
			const sent = calls.filter((call) => !call.isError);
			expect(sent, `calls: ${JSON.stringify(calls)}`).toHaveLength(1);
			expect(sent[0]?.output).toMatch(/draft/i);
			const drafted = await findAndTrash(String(account), "drafts", mark);
			expect(drafted, "the draft must be in the Drafts mailbox").toHaveLength(1);
			const inbox = himalaya(String(account), ["envelope", "search", "--mailbox=inbox", `subject:${mark}`]) as {
				envelopes?: unknown[];
			};
			expect(inbox.envelopes ?? [], "a draft must not be delivered").toHaveLength(0);
		},
		420_000,
	);

	it.skipIf(!ready)(
		"when the user denies the dialog nothing is sent and nothing is saved",
		async () => {
			const { agent, calls } = await liveAgent({ channels: { mail: { kind: "himalaya", account } } });
			const mark = nonce();
			const dialogs = await converse(
				agent,
				`Email ${to} through the "mail" channel with send_message. Subject: "AutoRAG QA ${mark}". Body: "MUST-NOT-ARRIVE ${mark}".`,
				"Deny",
			);
			expect(dialogs.length).toBeGreaterThan(0);
			expect(calls).toHaveLength(0);
			await new Promise((resolve) => setTimeout(resolve, 8_000));
			const inbox = himalaya(String(account), ["envelope", "search", "--mailbox=inbox", `subject:${mark}`]) as {
				envelopes?: unknown[];
			};
			expect(inbox.envelopes ?? []).toHaveLength(0);
		},
		420_000,
	);
});
