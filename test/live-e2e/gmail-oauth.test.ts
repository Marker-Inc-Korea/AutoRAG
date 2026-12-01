/**
 * Live E2E for `autorag connect gmail`: a real Google login is used by a real agent to send one real mail.
 *
 * Gated so the offline suite never sends anything. The login itself needs a person at Google's consent page, so it
 * is made first with the built CLI, and this test starts from the login it left in the OS keychain:
 *
 *   autorag connect gmail --email <you> --client-json <desktop-client.json>
 *   AUTORAG_GMAIL_LIVE=1 OPENROUTER_API_KEY=... AUTORAG_GMAIL_EMAIL=<you> \
 *   [AUTORAG_GMAIL_LIVE_LOGOUT=1]   # also revoke at the end and prove a revoked login cannot send
 *     bunx vitest run test/live-e2e/gmail-oauth.test.ts
 *
 * What it proves, with the real keychain, the real Google token endpoint, the real Gmail API and a real model:
 *  1. The config `connect gmail` writes (a gmail channel naming only the address) is what the agent runs on: the model
 *     emails the address, the approval dialog shows the whole message, and Gmail answers that it is in Sent.
 *  2. An access token that has run out is renewed from the stored refresh token before the send.
 *  3. (LOGOUT) After `connect gmail --logout` Google no longer accepts the login and a send fails with the plain
 *     "log in again" message instead of sending.
 *
 * It sends only to the login's own address.
 */
import { randomBytes } from "node:crypto";
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ExtensionUIContext } from "@earendil-works/pi-coding-agent";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { buildAgentOptions, resolveAgentModel, resolveConfig } from "../../src/cli/config.ts";
import { gmailKind } from "../../src/messaging/channels/gmail.ts";
import { connectGmail } from "../../src/messaging/gmail/login.ts";
import { createGmailTokenSource, osSecretStore } from "../../src/messaging/gmail/tokens.ts";

const email = process.env.AUTORAG_GMAIL_EMAIL?.toLowerCase();
const LIVE =
	process.env.AUTORAG_GMAIL_LIVE === "1" &&
	Boolean(process.env.OPENROUTER_API_KEY) &&
	Boolean(email) &&
	process.platform === "darwin";
const LOGOUT = process.env.AUTORAG_GMAIL_LIVE_LOGOUT === "1";
const MODEL_ID = process.env.AUTORAG_GMAIL_MODEL ?? "anthropic/claude-haiku-5.5";

let root: string;

beforeEach(() => {
	root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-gmail-live-")));
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

describe.skipIf(!LIVE)("autorag connect gmail, live", () => {
	it("the agent sends through the login, renews a run-out token, and a revoked login cannot send", async () => {
		const store = osSecretStore();
		const source = createGmailTokenSource({ store, fetch, email: String(email) });
		const login = await source.read();
		expect(login, "log in first: autorag connect gmail --email <you> --client-json <file>").toBeDefined();
		expect(login?.scopes.join(" ")).toContain("gmail.send");
		// 2. Make the access token run out, so the send has to renew it from the refresh token.
		if (login !== undefined) await source.save({ ...login, accessToken: "ya29.run-out", expiresAt: 1 });

		const configPath = join(root, "config.json");
		writeFileSync(
			configPath,
			JSON.stringify({
				searchPaths: [],
				messaging: { channels: { gmail: { kind: "gmail", account: email, mode: "send" } } },
			}),
		);
		const agentDir = join(root, "agent");
		mkdirSync(agentDir, { recursive: true });
		mkdirSync(join(root, "ws"), { recursive: true });
		process.env.PI_CODING_AGENT_DIR = agentDir;
		const resolvedConfig = resolveConfig({
			flags: { config: configPath, "model-provider": "openrouter", "model-id": MODEL_ID },
			env: { ...process.env, AUTORAG_CONFIG: configPath },
			cwd: root,
		});
		const model = await resolveAgentModel(resolvedConfig);
		const agent = new AutoRAGAgent({
			...buildAgentOptions(resolvedConfig, agentDir),
			model: model.model,
			...(model.apiKey !== undefined ? { apiKey: model.apiKey } : {}),
			...(model.providerApiKeys !== undefined ? { providerApiKeys: model.providerApiKeys } : {}),
			workspacePath: join(root, "ws"),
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
			permissionMode: "readonly",
		});

		const mark = `gm-${randomBytes(4).toString("hex")}`;
		const dialogs: string[] = [];
		const noop = () => undefined;
		const hosted = await agent.createPiInteractiveRuntime();
		try {
			await hosted.runtime.session.bindExtensions({
				uiContext: {
					select: async (title: string) => {
						dialogs.push(title);
						return "Allow once";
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
			await hosted.runtime.session.prompt(
				`Email ${email} through the "gmail" channel with send_message. Subject: "AutoRAG Gmail OAuth QA ${mark}". Body: "Round-trip verification token ${mark} for the Gmail OAuth live test."`,
				{ source: "interactive" },
			);
			await agent.waitForIdle();
		} finally {
			await hosted.dispose();
		}
		expect(dialogs, "the user must have been asked exactly once").toHaveLength(1);
		expect(dialogs[0]).toContain(mark);
		expect(dialogs[0]).toContain(`to: ${email}`);

		const sessionText = readFileSync(join(root, "sessions", readdirFirst(join(root, "sessions"))), "utf8");
		expect(sessionText, "Gmail's own confirmation must reach the model").toMatch(/Sent through gmail to /);
		const renewed = await source.read();
		expect(renewed?.accessToken, "the run-out token was replaced").not.toBe("ya29.run-out");
		expect(renewed?.refreshToken).toBe(login?.refreshToken);

		if (!LOGOUT) return;
		// 3. Revoke at Google, forget locally, and prove a send is refused plainly (nothing goes out).
		const out = await connectGmail(
			{
				autoragConfig: configPath,
				client: { clientId: String(login?.clientId), clientSecret: String(login?.clientSecret) },
				logout: String(email),
			},
			{ store },
		);
		expect(out.loggedOut).toBe(true);
		const channel = gmailKind.create("gmail", gmailKind.validate({ kind: "gmail", account: email }, "p"), {
			env: {},
			fetch,
			secrets: store,
		});
		await expect(
			channel.send({ to: [String(email)], subject: `after logout ${mark}`, text: "must not be sent" }),
		).rejects.toThrow(/autorag connect gmail/);
	}, 600_000);
});

function readdirFirst(dir: string): string {
	return readdirSync(dir).find((name) => name.endsWith(".jsonl")) ?? "";
}
