import {
	type ConnectMailOptions,
	connectMail,
	type MailConnectReport,
	MailLoginError,
} from "../../datasource/skills/mailcrawl/login.ts";
import {
	type ConnectGmailOptions,
	connectGmail,
	type GmailConnectReport,
	resolveGoogleClient,
} from "../../messaging/gmail/login.ts";
import { ConfigError, resolveConfigPath } from "../config.ts";
import { renderError } from "../output.ts";
import type { CommandContext } from "./types.ts";

export interface ConnectDeps {
	readonly connect: (options: ConnectMailOptions) => Promise<MailConnectReport>;
	readonly connectGmail: (options: ConnectGmailOptions) => Promise<GmailConnectReport>;
	/** The environment the Google client is read from. */
	readonly env: Readonly<Record<string, string | undefined>>;
	/** Everything the process was given on stdin (for `--password-stdin`). */
	readonly readStdin: () => Promise<string>;
	/** Asks for the password with the typing hidden. */
	readonly promptPassword: (question: string) => Promise<string>;
	/** Whether a person is at a terminal who can be asked. */
	readonly isInteractive: () => boolean;
	/** The AutoRAG config file this run wires. */
	readonly autoragConfigPath: (ctx: CommandContext) => string;
}

async function readAllStdin(): Promise<string> {
	const chunks: Buffer[] = [];
	for await (const chunk of process.stdin) chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk)));
	return Buffer.concat(chunks).toString("utf8");
}

/** Reads a line from the terminal without echoing it. */
function promptHidden(question: string): Promise<string> {
	return new Promise((resolve, reject) => {
		const stdin = process.stdin;
		process.stderr.write(question);
		let value = "";
		stdin.setRawMode(true);
		stdin.resume();
		stdin.setEncoding("utf8");
		const finish = (action: () => void): void => {
			stdin.setRawMode(false);
			stdin.pause();
			stdin.removeListener("data", onData);
			process.stderr.write("\n");
			action();
		};
		const onData = (chunk: string): void => {
			for (const char of chunk) {
				if (char === "\r" || char === "\n") {
					finish(() => resolve(value));
					return;
				}
				if (char === "\u0003") {
					finish(() => reject(new MailLoginError("Cancelled.")));
					return;
				}
				if (char === "\u007f" || char === "\b") value = value.slice(0, -1);
				else value += char;
			}
		};
		stdin.on("data", onData);
	});
}

const DEFAULTS: ConnectDeps = {
	connect: (options) => connectMail(options),
	connectGmail: (options) => connectGmail(options),
	env: process.env,
	readStdin: readAllStdin,
	promptPassword: promptHidden,
	isInteractive: () => process.stdin.isTTY === true && process.stderr.isTTY === true,
	autoragConfigPath: (ctx) => resolveConfigPath({ flags: ctx.flags, env: process.env, cwd: ctx.cwd }).configPath,
};

const SERVICES = ["mail", "gmail"] as const;

function flagText(ctx: CommandContext, name: string): string | undefined {
	const value = ctx.flags[name];
	return typeof value === "string" && value.trim() !== "" ? value.trim() : undefined;
}

/**
 * `autorag connect mail` - one login for mail, read and write.
 *
 * Logs in to a mailbox (address + app password, kept in the OS keychain), proves it works, and wires both the
 * mailcrawl connection (search) and the himalaya channel (send) into the AutoRAG config. With no `--email` it wires
 * the Himalaya account that already exists, which needs no password.
 *
 * Exit codes: 0 on success, 2 on a usage error, 1 when the login or the wiring failed.
 */
export async function runConnect(ctx: CommandContext, overrides: Partial<ConnectDeps> = {}): Promise<number> {
	const deps = { ...DEFAULTS, ...overrides };
	const service = ctx.positionals[0];
	if (service === undefined || !(SERVICES as readonly string[]).includes(service)) {
		ctx.stderr(
			service === undefined
				? `Usage: autorag connect mail|gmail [--email you@example.com]. Connections: ${SERVICES.join(", ")}.`
				: `Unknown connection: ${service}. Connections: ${SERVICES.join(", ")}.`,
		);
		return 2;
	}
	if (service === "gmail") return runConnectGmail(ctx, deps);
	if (ctx.flags["no-send"] === true && ctx.flags.draft === true) {
		ctx.stderr("--no-send and --draft cannot be combined: --no-send wires no send channel at all.");
		return 2;
	}

	try {
		const email = flagText(ctx, "email");
		const passwordFromStdin = ctx.flags["password-stdin"] === true;
		const password = async (): Promise<string | undefined> => {
			if (passwordFromStdin) return (await deps.readStdin()).replace(/\r?\n$/, "");
			if (deps.isInteractive()) return deps.promptPassword(`App password for ${email ?? "your mailbox"}: `);
			return undefined;
		};
		const account = flagText(ctx, "account");
		const displayName = flagText(ctx, "display-name");
		const imapServer = flagText(ctx, "imap-server");
		const smtpServer = flagText(ctx, "smtp-server");
		const himalayaConfig = flagText(ctx, "himalaya-config");
		const report = await deps.connect({
			...(email === undefined ? {} : { email }),
			...(account === undefined ? {} : { account }),
			...(displayName === undefined ? {} : { displayName }),
			...(imapServer === undefined ? {} : { imapServer }),
			...(smtpServer === undefined ? {} : { smtpServer }),
			...(himalayaConfig === undefined ? {} : { himalayaConfig }),
			password,
			autoragConfig: deps.autoragConfigPath(ctx),
			send: ctx.flags["no-send"] !== true,
			draft: ctx.flags.draft === true,
		});
		if (ctx.json) {
			ctx.stdout(JSON.stringify(report, null, 2));
		} else {
			ctx.stdout(renderReport(report));
		}
		return 0;
	} catch (error) {
		ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
		return error instanceof ConfigError ? 2 : 1;
	}
}

function renderReport(report: MailConnectReport): string {
	const lines = [
		`${report.loggedIn ? "Logged in" : "Using the existing account"}: ${report.account}${report.email === undefined ? "" : ` (${report.email})`}`,
		"Verified against the mail servers (IMAP and SMTP).",
		`Search: mail connection "${report.datasource.key}" ${report.datasource.created ? "added" : "already there"}.`,
		report.channel === null
			? "Send: not connected (--no-send)."
			: `Send: channel "${report.channel.key}" ${report.channel.created ? "added" : "already there"} (${report.channel.mode === "draft" ? "drafts only, nothing is sent" : "every message is shown to you before it is sent"}).`,
		...report.warnings.map((warning) => `Warning: ${warning}`),
		"",
		"Next:",
		...report.next.map((step) => `  ${step}`),
	];
	return lines.join("\n");
}

/**
 * `autorag connect gmail` - Google's login in the browser (OAuth), then the agent can send from that Gmail after you
 * approve each message. `--logout --email ADDRESS` revokes the login instead.
 *
 * Exit codes: 0 on success, 2 on a usage error, 1 when the login failed.
 */
async function runConnectGmail(ctx: CommandContext, deps: ConnectDeps): Promise<number> {
	if (ctx.flags["no-send"] === true) {
		ctx.stderr("--no-send has no meaning for Gmail: the login exists to send.");
		return 2;
	}
	const email = flagText(ctx, "email");
	const logout = ctx.flags.logout === true;
	if (logout && email === undefined) {
		ctx.stderr("--logout needs --email <address>: say which Gmail login to revoke.");
		return 2;
	}
	try {
		const clientJson = flagText(ctx, "client-json");
		const report = await deps.connectGmail({
			autoragConfig: deps.autoragConfigPath(ctx),
			client: resolveGoogleClient({ env: deps.env, ...(clientJson === undefined ? {} : { clientJson }) }),
			...(email === undefined ? {} : { email }),
			...(logout && email !== undefined ? { logout: email } : {}),
			draft: ctx.flags.draft === true,
			...(ctx.flags["no-browser"] === true ? { openBrowser: false } : {}),
			onAuthUrl: (url) =>
				ctx.stderr(
					ctx.flags["no-browser"] === true
						? `Open this address in a browser to log in with Google:\n${url}`
						: `Opening Google in your browser. If nothing opens, go to:\n${url}`,
				),
		});
		ctx.stdout(ctx.json ? JSON.stringify(report, null, 2) : renderGmailReport(report));
		return 0;
	} catch (error) {
		ctx.stderr(renderError(error, { json: ctx.json, debug: ctx.debug }));
		return error instanceof ConfigError ? 2 : 1;
	}
}

function renderGmailReport(report: GmailConnectReport): string {
	if (report.loggedOut === true) {
		return [`Logged out: ${report.email} (revoked at Google, forgotten here).`, "", ...report.next].join("\n");
	}
	return [
		`Logged in: ${report.email} (Google, in your browser).`,
		report.channel === null
			? "Send: not connected."
			: `Send: channel "${report.channel.key}" ${report.channel.created ? "added" : "already there"} (${report.channel.mode === "draft" ? "drafts only, nothing is sent" : "every message is shown to you before it is sent"}).`,
		...report.warnings.map((warning) => `Warning: ${warning}`),
		"",
		"Next:",
		...report.next.map((step) => `  ${step}`),
	].join("\n");
}
