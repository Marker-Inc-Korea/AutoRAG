import { existsSync, readFileSync } from "node:fs";
import { readRawConfigObject, writeConfigObject } from "../../cli/config.ts";
import { type LoginRunner, runLoginCommand } from "../../datasource/skills/mailcrawl/login.ts";
import type { SecretStore } from "../types.ts";
import { GMAIL_SEND_SCOPE, type GoogleClient, type GoogleTokens, loginWithBrowser, revokeToken } from "./oauth.ts";
import { createGmailTokenSource, osSecretStore } from "./tokens.ts";

export class GmailLoginError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "GmailLoginError";
	}
}

/** The "Dazzi Desktop (mail)" OAuth client of the Dazzi Google project. An identifier, not a secret. */
export const DEFAULT_GOOGLE_CLIENT_ID = "1030537912084-73cmeviucui4sudu47evbjp0hmdos2bk.apps.googleusercontent.com";

export interface ResolveClientOptions {
	readonly env: Readonly<Record<string, string | undefined>>;
	/** Google's "Download JSON" of a Desktop app client. */
	readonly clientJson?: string;
}

/**
 * Which Google client the login uses: the one in Google's downloaded JSON, else the environment. The secret of a
 * Desktop app client is not confidential to Google, but it is still not shipped in the repository, so a build or a
 * user supplies it.
 */
export function resolveGoogleClient(options: ResolveClientOptions): GoogleClient {
	if (options.clientJson !== undefined) {
		let parsed: { installed?: { client_id?: string; client_secret?: string }; web?: unknown };
		try {
			parsed = JSON.parse(readFileSync(options.clientJson, "utf8"));
		} catch (error) {
			throw new GmailLoginError(
				`Could not read the Google client file: ${error instanceof Error ? error.message : String(error)}`,
			);
		}
		const installed = parsed.installed;
		if (installed?.client_id === undefined || installed.client_secret === undefined) {
			throw new GmailLoginError(
				'That file is not a Desktop app client (it has no "installed" section). In Google Cloud > Auth Platform > Clients, create a client of type "Desktop app" and download its JSON.',
			);
		}
		return { clientId: installed.client_id, clientSecret: installed.client_secret };
	}
	const clientId = options.env.AUTORAG_GOOGLE_CLIENT_ID?.trim() || DEFAULT_GOOGLE_CLIENT_ID;
	const clientSecret = options.env.AUTORAG_GOOGLE_CLIENT_SECRET?.trim();
	if (clientSecret === undefined || clientSecret === "") {
		throw new GmailLoginError(
			"No Google client secret. Set AUTORAG_GOOGLE_CLIENT_SECRET (and AUTORAG_GOOGLE_CLIENT_ID if it is not the default), or pass --client-json <file> with the Desktop app client you downloaded from Google Cloud.",
		);
	}
	return { clientId, clientSecret };
}

export interface ConnectGmailOptions {
	readonly autoragConfig: string;
	readonly client: GoogleClient;
	/** Open Google on this account (a hint); a login that ends on another address is refused. */
	readonly email?: string;
	/** The send channel only saves drafts. */
	readonly draft?: boolean;
	/** Instead of logging in: revoke and forget the login of this address. */
	readonly logout?: string;
	/** `false`: do not launch a browser, only hand the address to `onAuthUrl` (a remote machine, or a QA run). */
	readonly openBrowser?: boolean;
	/** Shows the person the page that is being opened, in case no browser opens by itself. */
	readonly onAuthUrl?: (url: string) => void;
	readonly timeoutMs?: number;
	readonly signal?: AbortSignal;
}

export interface ConnectGmailDeps {
	readonly store?: SecretStore;
	readonly fetch?: typeof fetch;
	readonly login?: typeof loginWithBrowser;
	readonly openUrl?: (url: string) => Promise<void>;
	readonly platform?: NodeJS.Platform;
	/** Runs the program that opens the browser. */
	readonly run?: LoginRunner;
}

export interface GmailConnectReport {
	readonly email: string;
	readonly loggedOut?: true;
	readonly channel: { readonly key: string; readonly created: boolean; readonly mode: "send" | "draft" } | null;
	readonly warnings: readonly string[];
	readonly next: readonly string[];
}

async function openInBrowser(url: string, platform: NodeJS.Platform, run: LoginRunner): Promise<void> {
	const [command, args]: [string, string[]] =
		platform === "darwin"
			? ["open", [url]]
			: platform === "win32"
				? ["cmd", ["/c", "start", "", url.replace(/&/g, "^&")]]
				: ["xdg-open", [url]];
	try {
		await run(command, args, { timeoutMs: 10_000 });
	} catch {
		// The URL is printed as well; the person can open it by hand.
	}
}

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Adds the gmail channel to the AutoRAG config, keeping everything else as it is. */
function wireChannel(path: string, email: string, draft: boolean) {
	const config: Record<string, unknown> = existsSync(path) ? readRawConfigObject(path) : { searchPaths: [] };
	const messaging = isRecord(config.messaging) ? { ...config.messaging } : {};
	const channels = isRecord(messaging.channels) ? { ...messaging.channels } : {};
	const same = Object.entries(channels).find(
		([, value]) => isRecord(value) && value.kind === "gmail" && String(value.account).toLowerCase() === email,
	);
	let channel: { key: string; created: boolean; mode: "send" | "draft" };
	if (same !== undefined) {
		// An existing channel keeps its mode: logging in again must never turn a draft channel into a sending one.
		channel = {
			key: same[0],
			created: false,
			mode: isRecord(same[1]) && same[1].mode === "draft" ? "draft" : "send",
		};
	} else {
		const slug = `gmail-${email.replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "")}`.slice(0, 40);
		const key = channels.gmail === undefined ? "gmail" : slug;
		const mode = draft ? "draft" : "send";
		channels[key] = { kind: "gmail", account: email, mode };
		channel = { key, created: true, mode };
	}
	messaging.channels = channels;
	config.messaging = messaging;
	writeConfigObject(path, config);
	return channel;
}

/** Google's own check of an access token: which account it belongs to and what it may do. */
async function tokenInfo(fetchImpl: typeof fetch, accessToken: string): Promise<{ email?: string; scopes: string[] }> {
	const response = await fetchImpl("https://oauth2.googleapis.com/tokeninfo", {
		method: "POST",
		headers: { "content-type": "application/x-www-form-urlencoded" },
		body: new URLSearchParams({ access_token: accessToken }).toString(),
		signal: AbortSignal.timeout(30_000),
	});
	if (!response.ok) throw new GmailLoginError(`Google did not accept the new login (HTTP ${response.status}).`);
	const info = (await response.json()) as { email?: string; scope?: string };
	return {
		...(info.email === undefined ? {} : { email: info.email.toLowerCase() }),
		scopes: (info.scope ?? "").split(/\s+/),
	};
}

export async function connectGmail(
	options: ConnectGmailOptions,
	deps: ConnectGmailDeps = {},
): Promise<GmailConnectReport> {
	const fetchImpl = deps.fetch ?? globalThis.fetch;
	const store = deps.store ?? osSecretStore();

	if (options.logout !== undefined) {
		const email = options.logout.toLowerCase();
		const source = createGmailTokenSource({ store, fetch: fetchImpl, email });
		const stored = await source.read();
		if (stored === undefined) throw new GmailLoginError(`There is no Gmail login for ${email}.`);
		await revokeToken(fetchImpl, stored.refreshToken);
		await source.forget();
		return {
			email,
			loggedOut: true,
			channel: null,
			warnings: [],
			next: [
				"The send channel stays in your config but cannot send until you log in again (`autorag connect gmail`).",
			],
		};
	}

	const login = deps.login ?? loginWithBrowser;
	const platform = deps.platform ?? process.platform;
	const tokens: GoogleTokens = await login({
		client: options.client,
		fetch: fetchImpl,
		openUrl:
			deps.openUrl ??
			(async (url) => {
				options.onAuthUrl?.(url);
				if (options.openBrowser !== false) await openInBrowser(url, platform, deps.run ?? runLoginCommand);
			}),
		...(options.email === undefined ? {} : { loginHint: options.email }),
		...(options.timeoutMs === undefined ? {} : { timeoutMs: options.timeoutMs }),
		...(options.signal === undefined ? {} : { signal: options.signal }),
	});

	const info = await tokenInfo(fetchImpl, tokens.accessToken).catch(async (error: unknown) => {
		await revokeToken(fetchImpl, tokens.refreshToken);
		throw error;
	});
	const email = (info.email ?? tokens.email)?.toLowerCase();
	const fail = async (message: string): Promise<never> => {
		await revokeToken(fetchImpl, tokens.refreshToken);
		throw new GmailLoginError(message);
	};
	if (email === undefined) return fail("Google did not say which account this is, so nothing was connected.");
	if (options.email !== undefined && options.email.toLowerCase() !== email) {
		return fail(`You logged in as ${email}, but ${options.email} was asked for. Nothing was connected.`);
	}
	if (!info.scopes.includes(GMAIL_SEND_SCOPE)) {
		return fail(
			"Google says this login has no permission to send mail, so nothing was connected. Log in again and keep that box ticked.",
		);
	}

	const source = createGmailTokenSource({ store, fetch: fetchImpl, email });
	await source.save({
		version: 1,
		email,
		clientId: options.client.clientId,
		clientSecret: options.client.clientSecret,
		refreshToken: tokens.refreshToken,
		accessToken: tokens.accessToken,
		expiresAt: tokens.expiresAt,
		scopes: info.scopes,
	});
	let channel: ReturnType<typeof wireChannel>;
	try {
		channel = wireChannel(options.autoragConfig, email, options.draft === true);
	} catch (error) {
		await source.forget();
		throw error;
	}
	return {
		email,
		channel,
		warnings: [],
		next: [
			channel.mode === "draft"
				? "Ask the agent to write an email: it is saved to your Gmail Drafts and nothing is sent."
				: "Ask the agent to send an email: every message is shown to you, in full, before it goes.",
		],
	};
}

/** Whether a login is kept for this address. Never hands out a token. */
export async function gmailLoginStatus(
	email: string,
	deps: { readonly store?: SecretStore; readonly fetch?: typeof fetch } = {},
): Promise<{ email: string; loggedIn: boolean }> {
	const address = email.toLowerCase();
	const source = createGmailTokenSource({
		store: deps.store ?? osSecretStore(),
		fetch: deps.fetch ?? globalThis.fetch,
		email: address,
	});
	return { email: address, loggedIn: (await source.read()) !== undefined };
}
