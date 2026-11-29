/**
 * Live E2E for `autorag connect mail`: one real login, then both halves work against a real mailbox.
 *
 * Gated so the offline suite never logs in or sends anything:
 *
 *   AUTORAG_CONNECT_MAIL_LIVE=1 OPENROUTER_API_KEY=... \
 *   AUTORAG_CONNECT_MAIL_EMAIL=<your address> AUTORAG_CONNECT_MAIL_PASSWORD=<its app password> \
 *   [AUTORAG_CONNECT_MAIL_MAILCRAWL=/path/to/mailcrawl] \
 *     bunx vitest run test/live-e2e/connect-mail.test.ts
 *
 * What it proves, in order, with the real keychain, real Himalaya, real mail servers and a real model:
 *  1. `connectMail` logs in: the app password lands in the keychain (not in any file), the Himalaya account is
 *     written and verified over IMAP and SMTP, and both the mailcrawl connection and the send channel are wired.
 *  2. The config it wrote is the config the agent runs on: a real model emails the address through the `mail`
 *     channel, the approval dialog shows the whole message, and the mail arrives.
 *  3. The same login reads: mailcrawl syncs that mail into the pinned archive and a search finds its body.
 *  4. A wrong password fails with the server's own error and leaves nothing behind.
 *
 * Everything is isolated under a temp root (its own Himalaya config, AutoRAG config, and a keychain item with a
 * unique service name) and removed at the end; the QA mail is moved to the trash. It sends only to the login's own
 * address. Reading needs a mailcrawl that understands Himalaya 3 (NomaDamas/mailcrawl#58).
 */
import { execFileSync } from "node:child_process";
import { randomBytes } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ExtensionUIContext } from "@earendil-works/pi-coding-agent";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AutoRAGAgent } from "../../src/agent/agent.ts";
import { buildAgentOptions, resolveAgentModel, resolveConfig } from "../../src/cli/config.ts";
import { buildDatasourceSkills } from "../../src/datasource/skills/factory.ts";
import { connectMail, MailLoginError } from "../../src/datasource/skills/mailcrawl/login.ts";

const email = process.env.AUTORAG_CONNECT_MAIL_EMAIL;
const password = process.env.AUTORAG_CONNECT_MAIL_PASSWORD;
const LIVE =
	process.env.AUTORAG_CONNECT_MAIL_LIVE === "1" &&
	Boolean(process.env.OPENROUTER_API_KEY) &&
	Boolean(email) &&
	Boolean(password) &&
	process.platform === "darwin";
const MODEL_ID = process.env.AUTORAG_CONNECT_MAIL_MODEL ?? "anthropic/claude-haiku-5.5";

let root: string;
let account: string;

beforeEach(() => {
	root = realpathSync(mkdtempSync(join(tmpdir(), "autorag-connect-mail-live-")));
	account = `qa${randomBytes(3).toString("hex")}`;
});

afterEach(() => {
	// The keychain item is the only thing outside `root`.
	if (email !== undefined) {
		try {
			execFileSync("security", ["delete-generic-password", "-a", email, "-s", `autorag-mail-${account}`], {
				stdio: "ignore",
			});
		} catch {
			// Already gone: a failed login rolls it back.
		}
	}
	rmSync(root, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
});

const himalayaConfig = () => join(root, "himalaya.toml");
const autoragConfig = () => join(root, "home", "config.json");

function himalaya(args: readonly string[]): { envelopes?: { id: string }[] } {
	const out = execFileSync("himalaya", [`--config=${himalayaConfig()}`, `--account=${account}`, ...args, "--json"], {
		encoding: "utf8",
		timeout: 60_000,
	});
	return out.trim() === "" ? {} : JSON.parse(out);
}

async function inbox(mark: string): Promise<string[]> {
	for (let attempt = 0; attempt < 12; attempt++) {
		if (attempt > 0) await new Promise((resolve) => setTimeout(resolve, 5_000));
		const ids = (himalaya(["envelope", "search", `subject:${mark}`]).envelopes ?? []).map((e) => e.id);
		if (ids.length > 0) return ids;
	}
	return [];
}

describe.skipIf(!LIVE)("autorag connect mail, live", () => {
	it("logs in once, then the agent sends and mailcrawl reads through the config that login wrote", async () => {
		mkdirSync(join(root, "home"), { recursive: true });
		const mailcrawl = process.env.AUTORAG_CONNECT_MAIL_MAILCRAWL;

		// 1. LOGIN
		const report = await connectMail({
			email: String(email),
			account,
			password: String(password),
			himalayaConfig: himalayaConfig(),
			autoragConfig: autoragConfig(),
			displayName: "AutoRAG QA",
			...(mailcrawl === undefined ? {} : { mailcrawlBinary: mailcrawl }),
		});
		expect(report).toMatchObject({ account, loggedIn: true, verified: true });

		const toml = readFileSync(himalayaConfig(), "utf8");
		const written = readFileSync(autoragConfig(), "utf8");
		for (const [name, text] of [
			["himalaya config", toml],
			["autorag config", written],
		] as const) {
			expect(text, `${name} must not hold the password`).not.toContain(String(password));
		}
		const config = JSON.parse(written);
		expect(config.messaging.channels.mail).toMatchObject({ kind: "himalaya", account, mode: "send" });
		expect(config.datasources.mailcrawl.connector.dataDir).toBe(join(root, "home", "mailcrawl", account));
		if (mailcrawl !== undefined) config.datasources.mailcrawl.connector.binaryPath = mailcrawl;
		config.datasources.mailcrawl.connector.pageSize = 8;
		config.searchPaths = [];
		writeFileSync(autoragConfig(), JSON.stringify(config, null, 2));

		// 2. WRITE: a real model, on the config the login wrote
		const agentDir = join(root, "agent");
		mkdirSync(agentDir, { recursive: true });
		mkdirSync(join(root, "ws"), { recursive: true });
		process.env.PI_CODING_AGENT_DIR = agentDir;
		const resolvedConfig = resolveConfig({
			flags: { config: autoragConfig(), "model-provider": "openrouter", "model-id": MODEL_ID },
			env: { ...process.env, AUTORAG_CONFIG: autoragConfig() },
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

		const mark = `rt-${randomBytes(4).toString("hex")}`;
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
				`Email ${email} through the "mail" channel with send_message. Subject: "AutoRAG connect QA ${mark}". Body: "Round-trip verification token ${mark} for connect-mail QA."`,
				{ source: "interactive" },
			);
			await agent.waitForIdle();
		} finally {
			await hosted.dispose();
		}
		expect(dialogs, "the user must have been asked exactly once").toHaveLength(1);
		expect(dialogs[0]).toContain(mark);
		expect(dialogs[0]).toContain(`to: ${email}`);

		const arrived = await inbox(mark);
		try {
			expect(arrived, "the mail must have arrived").toHaveLength(1);

			// 3. READ: the same login, through the connection the login wrote
			const { skills } = buildDatasourceSkills(resolvedConfigDatasources(), join(root, "ws"));
			const skill = skills[0];
			expect(skill, "a mailcrawl skill is built from the written config").toBeDefined();
			await skill?.index?.();
			const hits = (
				await Promise.all((skill?.retrievalMethods() ?? []).map((method) => method.retrieve(mark, { topK: 5 })))
			).flat();
			expect(
				hits.some((hit) => hit.content.includes(mark)),
				`mailcrawl must find the mail it just read: ${JSON.stringify(hits.map((h) => h.source))}`,
			).toBe(true);
		} finally {
			if (arrived.length > 0) himalaya(["message", "delete", ...arrived]);
		}
	}, 600_000);

	it("a wrong password fails with the server's own error and leaves nothing behind", async () => {
		mkdirSync(join(root, "home"), { recursive: true });
		const attempt = connectMail({
			email: String(email),
			account,
			password: "wrongwrongwrong1",
			himalayaConfig: himalayaConfig(),
			autoragConfig: autoragConfig(),
		});
		await expect(attempt).rejects.toThrow(MailLoginError);
		await expect(attempt).rejects.toThrow(/Invalid credentials|not accepted|AUTHENTICATIONFAILED|535/i);
		expect(existsSync(himalayaConfig())).toBe(false);
		expect(existsSync(autoragConfig())).toBe(false);
		let leftBehind = true;
		try {
			execFileSync("security", ["find-generic-password", "-a", String(email), "-s", `autorag-mail-${account}`], {
				stdio: "ignore",
			});
		} catch {
			leftBehind = false;
		}
		expect(leftBehind, "the keychain item must be rolled back").toBe(false);
	}, 120_000);

	function resolvedConfigDatasources() {
		return resolveConfig({
			flags: { config: autoragConfig() },
			env: { ...process.env, AUTORAG_CONFIG: autoragConfig() },
			cwd: root,
		}).datasources;
	}
});
