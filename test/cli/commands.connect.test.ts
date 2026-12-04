import { describe, expect, it } from "vitest";
import { type ConnectDeps, runConnect } from "../../src/cli/commands/connect.ts";
import { parseArgs } from "../../src/cli/index.ts";
import { GmailLoginError } from "../../src/messaging/gmail/login.ts";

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

	it("refuses an unknown service and a missing one with exit 2", async () => {
		const other = gmailHarness(["connect", "mail"]);
		expect(await other.run).toBe(2);
		expect(other.err.join("\n")).toMatch(/Unknown connection: mail.*gmail/s);
		const none = gmailHarness(["connect"]);
		expect(await none.run).toBe(2);
		expect(other.seen.options).toBeUndefined();
	});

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
