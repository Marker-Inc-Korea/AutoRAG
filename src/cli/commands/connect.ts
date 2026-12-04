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
	readonly connectGmail: (options: ConnectGmailOptions) => Promise<GmailConnectReport>;
	/** The environment the Google client is read from. */
	readonly env: Readonly<Record<string, string | undefined>>;
	/** The AutoRAG config file this run wires. */
	readonly autoragConfigPath: (ctx: CommandContext) => string;
}

const DEFAULTS: ConnectDeps = {
	connectGmail: (options) => connectGmail(options),
	env: process.env,
	autoragConfigPath: (ctx) => resolveConfigPath({ flags: ctx.flags, env: process.env, cwd: ctx.cwd }).configPath,
};

const SERVICES = ["gmail"] as const;

function flagText(ctx: CommandContext, name: string): string | undefined {
	const value = ctx.flags[name];
	return typeof value === "string" && value.trim() !== "" ? value.trim() : undefined;
}

/**
 * `autorag connect gmail` - Google's login in the browser (OAuth), then the agent can send from that Gmail after you
 * approve each message. `--logout --email ADDRESS` revokes the login instead.
 *
 * Exit codes: 0 on success, 2 on a usage error, 1 when the login failed.
 */
export async function runConnect(ctx: CommandContext, overrides: Partial<ConnectDeps> = {}): Promise<number> {
	const deps = { ...DEFAULTS, ...overrides };
	const service = ctx.positionals[0];
	if (service === undefined || !(SERVICES as readonly string[]).includes(service)) {
		ctx.stderr(
			service === undefined
				? `Usage: autorag connect gmail [--email you@gmail.com]. Connections: ${SERVICES.join(", ")}.`
				: `Unknown connection: ${service}. Connections: ${SERVICES.join(", ")}.`,
		);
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
