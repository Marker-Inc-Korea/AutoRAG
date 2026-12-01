import { describe, expect, it } from "vitest";
import { type ConnectDeps, runConnect } from "../../src/cli/commands/connect.ts";
import { parseArgs } from "../../src/cli/index.ts";
import { type MailConnectReport, MailLoginError } from "../../src/datasource/skills/mailcrawl/login.ts";
import { GmailLoginError } from "../../src/messaging/gmail/login.ts";

const report: MailConnectReport = {
	account: "gmail",
	email: "me@gmail.com",
	loggedIn: true,
	verified: true,
	himalayaConfig: "/h/config.toml",
	datasource: { key: "mailcrawl", created: true },
	channel: { key: "mail", created: true, mode: "send" },
	warnings: [],
	next: ["autorag refresh --method datasources   # index your mail for search"],
};

function harness(
	argv: string[],
	deps: Partial<ConnectDeps> = {},
	connect: ConnectDeps["connect"] = async () => report,
	isTty = false,
) {
	const parsed = parseArgs(argv);
	if ("error" in parsed) throw new Error(parsed.error);
	const out: string[] = [];
	const err: string[] = [];
	const seen: { options?: Parameters<ConnectDeps["connect"]>[0]; password?: string | undefined } = {};
	const ctx = {
		positionals: parsed.positionals.slice(1),
		flags: parsed.flags,
		json: parsed.flags.json === true,
		debug: false,
		cwd: "/work",
		stdout: (line: string) => void out.push(line),
		stderr: (line: string) => void err.push(line),
	};
	const run = runConnect(ctx, {
		connect: async (options) => {
			seen.options = options;
			if (typeof options.password === "function") seen.password = await options.password();
			else seen.password = options.password;
			return connect(options);
		},
		readStdin: async () => "stdin-secret\n",
		promptPassword: async () => "typed-secret",
		isInteractive: () => isTty,
		autoragConfigPath: () => "/cfg/config.json",
		...deps,
	});
	return { run, out, err, seen };
}

describe("autorag connect: flags", () => {
	it("knows the flags", () => {
		const parsed = parseArgs([
			"connect",
			"mail",
			"--email",
			"a@gmail.com",
			"--account=x",
			"--password-stdin",
			"--no-send",
			"--draft",
			"--display-name",
			"A",
			"--imap-server",
			"imaps://h:993",
			"--smtp-server",
			"smtp://h:587",
			"--himalaya-config",
			"/h.toml",
		]);
		expect("error" in parsed).toBe(false);
	});
});

describe("autorag connect mail", () => {
	it("wires an existing account when given nothing, and never asks for a password", async () => {
		const h = harness(["connect", "mail"]);
		expect(await h.run).toBe(0);
		expect(h.seen.options).toMatchObject({ autoragConfig: "/cfg/config.json", send: true, draft: false });
		expect(h.seen.options?.email).toBeUndefined();
	});

	it("passes the login flags through", async () => {
		const h = harness([
			"connect",
			"mail",
			"--email",
			"me@gmail.com",
			"--account",
			"work",
			"--display-name",
			"Me",
			"--imap-server",
			"imaps://h:993",
			"--smtp-server",
			"smtp://h:587",
			"--himalaya-config",
			"/h.toml",
			"--draft",
		]);
		expect(await h.run).toBe(0);
		expect(h.seen.options).toMatchObject({
			email: "me@gmail.com",
			account: "work",
			displayName: "Me",
			imapServer: "imaps://h:993",
			smtpServer: "smtp://h:587",
			himalayaConfig: "/h.toml",
			draft: true,
			send: true,
		});
	});

	it("--no-send wires only the read side", async () => {
		const h = harness(["connect", "mail", "--no-send"]);
		expect(await h.run).toBe(0);
		expect(h.seen.options?.send).toBe(false);
	});

	it("rejects --no-send together with --draft, and an unknown service", async () => {
		const both = harness(["connect", "mail", "--no-send", "--draft"]);
		expect(await both.run).toBe(2);
		expect(both.err.join("\n")).toMatch(/--no-send.*--draft|--draft.*--no-send/);
		const other = harness(["connect", "telegram"]);
		expect(await other.run).toBe(2);
		expect(other.err.join("\n")).toMatch(/Unknown connection: telegram.*mail/s);
		const none = harness(["connect"]);
		expect(await none.run).toBe(2);
	});

	it("reads the password from stdin with --password-stdin, without the trailing newline", async () => {
		const h = harness(["connect", "mail", "--email", "me@gmail.com", "--password-stdin"]);
		expect(await h.run).toBe(0);
		expect(h.seen.password).toBe("stdin-secret");
	});

	it("asks for the password in a terminal, and says nothing in a pipe", async () => {
		const tty = harness(["connect", "mail", "--email", "me@gmail.com"], {}, undefined, true);
		expect(await tty.run).toBe(0);
		expect(tty.seen.password).toBe("typed-secret");
		const pipe = harness(["connect", "mail", "--email", "me@gmail.com"], {}, undefined, false);
		expect(await pipe.run).toBe(0);
		expect(pipe.seen.password).toBeUndefined();
	});

	it("shows what it did and what to run next, and never the password", async () => {
		const h = harness(["connect", "mail", "--email", "me@gmail.com", "--password-stdin"]);
		await h.run;
		const text = h.out.join("\n");
		expect(text).toContain("gmail");
		expect(text).toContain("me@gmail.com");
		expect(text).toContain("autorag refresh --method datasources");
		expect(text).toMatch(/every message is shown|shown to you/i);
		expect(text + h.err.join("\n")).not.toContain("stdin-secret");
	});

	it("prints the report as JSON with --json", async () => {
		const h = harness(["connect", "mail", "--json"]);
		await h.run;
		expect(JSON.parse(h.out.join("\n"))).toMatchObject({
			account: "gmail",
			verified: true,
			channel: { key: "mail" },
		});
	});

	it("reports a failed login on stderr with exit 1", async () => {
		const h = harness(["connect", "mail", "--email", "me@gmail.com", "--password-stdin"], {}, async () => {
			throw new MailLoginError("Himalaya could not log in: imap: AUTHENTICATIONFAILED");
		});
		expect(await h.run).toBe(1);
		expect(h.err.join("\n")).toContain("AUTHENTICATIONFAILED");
	});

	it("prints warnings", async () => {
		const h = harness(["connect", "mail"], {}, async () => ({ ...report, warnings: ["mailcrawl is not installed"] }));
		await h.run;
		expect(h.out.join("\n") + h.err.join("\n")).toContain("mailcrawl is not installed");
	});
});

describe("autorag connect gmail", () => {
	const gmailReport = {
		email: "me@gmail.com",
		channel: { key: "gmail", created: true, mode: "send" as const },
		warnings: [] as string[],
		next: ["Ask the agent to send an email: every message is shown to you, in full, before it goes."],
	};

	function gmailHarness(
		argv: string[],
		connectGmail: NonNullable<ConnectDeps["connectGmail"]> = async () => gmailReport,
	) {
		const parsed = parseArgs(argv);
		if ("error" in parsed) throw new Error(parsed.error);
		const out: string[] = [];
		const err: string[] = [];
		const seen: { options?: Parameters<NonNullable<ConnectDeps["connectGmail"]>>[0] } = {};
		const ctx = {
			positionals: parsed.positionals.slice(1),
			flags: parsed.flags,
			json: parsed.flags.json === true,
			debug: false,
			cwd: "/work",
			stdout: (line: string) => void out.push(line),
			stderr: (line: string) => void err.push(line),
		};
		const run = runConnect(ctx, {
			connectGmail: async (options) => {
				seen.options = options;
				return connectGmail(options);
			},
			autoragConfigPath: () => "/cfg/config.json",
			env: { AUTORAG_GOOGLE_CLIENT_SECRET: "from-env" },
		});
		return { run, out, err, seen };
	}

	it("knows its flags", () => {
		const parsed = parseArgs([
			"connect",
			"gmail",
			"--email",
			"a@gmail.com",
			"--draft",
			"--logout",
			"--client-json",
			"/c.json",
		]);
		expect("error" in parsed).toBe(false);
	});

	it("logs in with the environment's client and wires the config", async () => {
		const h = gmailHarness(["connect", "gmail"]);
		expect(await h.run).toBe(0);
		expect(h.seen.options).toMatchObject({ autoragConfig: "/cfg/config.json", draft: false });
		expect(h.seen.options?.client.clientSecret).toBe("from-env");
		expect(h.seen.options?.email).toBeUndefined();
		const text = h.out.join("\n");
		expect(text).toContain("me@gmail.com");
		expect(text).toMatch(/gmail/);
		expect(text).toMatch(/shown to you/i);
	});

	it("--no-browser keeps the browser closed, for a remote machine or a person who wants the address only", async () => {
		const h = gmailHarness(["connect", "gmail", "--no-browser"]);
		await h.run;
		expect(h.seen.options?.openBrowser).toBe(false);
		const normal = gmailHarness(["connect", "gmail"]);
		await normal.run;
		expect(normal.seen.options?.openBrowser).toBeUndefined();
	});

	it("passes --email and --draft through", async () => {
		const h = gmailHarness(["connect", "gmail", "--email", "me@gmail.com", "--draft"]);
		await h.run;
		expect(h.seen.options).toMatchObject({ email: "me@gmail.com", draft: true });
	});

	it("logs out the address with --logout --email", async () => {
		const h = gmailHarness(["connect", "gmail", "--logout", "--email", "me@gmail.com"], async () => ({
			...gmailReport,
			loggedOut: true as const,
			channel: null,
		}));
		expect(await h.run).toBe(0);
		expect(h.seen.options?.logout).toBe("me@gmail.com");
		expect(h.out.join("\n")).toMatch(/logged out/i);
	});

	it("needs the address to log out", async () => {
		const h = gmailHarness(["connect", "gmail", "--logout"]);
		expect(await h.run).toBe(2);
		expect(h.err.join("\n")).toMatch(/--email/);
	});

	it("refuses --no-send, which has no meaning here", async () => {
		const h = gmailHarness(["connect", "gmail", "--no-send"]);
		expect(await h.run).toBe(2);
	});

	it("says what is missing when there is no client secret, with exit 1", async () => {
		const parsed = parseArgs(["connect", "gmail"]);
		if ("error" in parsed) throw new Error(parsed.error);
		const err: string[] = [];
		const code = await runConnect(
			{
				positionals: ["gmail"],
				flags: parsed.flags,
				json: false,
				debug: false,
				cwd: "/w",
				stdout: () => undefined,
				stderr: (l: string) => void err.push(l),
			},
			{ autoragConfigPath: () => "/cfg/config.json", env: {} },
		);
		expect(code).toBe(1);
		expect(err.join("\n")).toMatch(/AUTORAG_GOOGLE_CLIENT_SECRET/);
	});

	it("reports a failed login on stderr with exit 1, and prints JSON on request", async () => {
		const failed = gmailHarness(["connect", "gmail"], async () => {
			throw new GmailLoginError("You did not allow access, so nothing was connected.");
		});
		expect(await failed.run).toBe(1);
		expect(failed.err.join("\n")).toContain("did not allow");
		const ok = gmailHarness(["connect", "gmail", "--json"]);
		await ok.run;
		expect(JSON.parse(ok.out.join("\n"))).toMatchObject({ email: "me@gmail.com", channel: { key: "gmail" } });
	});

	it("tells the person where the login page is, in case no browser opens", async () => {
		const h = gmailHarness(["connect", "gmail"], async (options) => {
			options.onAuthUrl?.("https://accounts.google.com/o/oauth2/v2/auth?x=1");
			return gmailReport;
		});
		await h.run;
		expect(h.err.join("\n")).toContain("https://accounts.google.com/o/oauth2/v2/auth?x=1");
	});
});
