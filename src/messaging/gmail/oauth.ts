import { createHash, randomBytes } from "node:crypto";
import { createServer, type Server } from "node:http";
import { scrubSecrets } from "../support.ts";
import { MessagingError } from "../types.ts";

/**
 * Google's OAuth for an installed app (RFC 8252): the browser opens Google's own page, the answer comes back on a
 * loopback address, and the code is traded with PKCE. AutoRAG never sees the Google password. The only permission
 * asked for is sending mail; who you are comes from the `openid email` scopes.
 */
export const GOOGLE_AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth";
export const GOOGLE_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token";
export const GOOGLE_REVOKE_ENDPOINT = "https://oauth2.googleapis.com/revoke";
export const GMAIL_SEND_SCOPE = "https://www.googleapis.com/auth/gmail.send";
export const LOGIN_SCOPES: readonly string[] = ["openid", "email", GMAIL_SEND_SCOPE];

/** Scrubs every secret, and the percent-encoded form Google echoes in form errors. */
function scrubSecretsIn(text: string, secrets: readonly string[]): string {
	return scrubSecrets(
		text,
		secrets.flatMap((secret) => (secret === "" ? [] : [secret, encodeURIComponent(secret)])),
	);
}

export interface GoogleClient {
	readonly clientId: string;
	/** Google issues one to a Desktop app too, but does not treat it as a secret; it is still kept out of repos and logs. */
	readonly clientSecret: string;
}

export interface GoogleTokens {
	readonly accessToken: string;
	readonly refreshToken: string;
	/** Epoch milliseconds. */
	readonly expiresAt: number;
	readonly email?: string;
	readonly scopes: readonly string[];
}

export class GoogleOAuthError extends MessagingError {
	/** The stored login is no longer usable: the person has to run `autorag connect gmail` again. */
	readonly needsLogin: boolean;
	constructor(message: string, needsLogin = false) {
		super(message);
		this.name = "GoogleOAuthError";
		this.needsLogin = needsLogin;
	}
}

export const RELOGIN_HINT = "Run `autorag connect gmail` to log in again.";

export function createPkce(): { verifier: string; challenge: string } {
	const verifier = randomBytes(48).toString("base64url");
	return { verifier, challenge: createHash("sha256").update(verifier).digest("base64url") };
}

export function buildAuthUrl(input: {
	readonly client: GoogleClient;
	readonly redirectUri: string;
	readonly state: string;
	readonly challenge: string;
	readonly loginHint?: string;
}): string {
	const url = new URL(GOOGLE_AUTH_ENDPOINT);
	const params = url.searchParams;
	params.set("client_id", input.client.clientId);
	params.set("redirect_uri", input.redirectUri);
	params.set("response_type", "code");
	params.set("scope", LOGIN_SCOPES.join(" "));
	params.set("code_challenge", input.challenge);
	params.set("code_challenge_method", "S256");
	params.set("state", input.state);
	// A refresh token is only issued with offline access, and only on a consent screen the person sees.
	params.set("access_type", "offline");
	params.set("prompt", "consent");
	if (input.loginHint !== undefined) params.set("login_hint", input.loginHint);
	return url.toString();
}

export function emailFromIdToken(idToken: string | undefined): string | undefined {
	if (idToken === undefined) return undefined;
	const payload = idToken.split(".")[1];
	if (payload === undefined) return undefined;
	try {
		const claims = JSON.parse(Buffer.from(payload, "base64url").toString("utf8")) as { email?: unknown };
		return typeof claims.email === "string" && claims.email.includes("@") ? claims.email.toLowerCase() : undefined;
	} catch {
		return undefined;
	}
}

interface TokenReply {
	readonly access_token?: string;
	readonly refresh_token?: string;
	readonly expires_in?: number;
	readonly scope?: string;
	readonly id_token?: string;
	readonly error?: string;
	readonly error_description?: string;
}

const REQUEST_TIMEOUT_MS = 30_000;

async function postForm(
	fetchImpl: typeof fetch,
	url: string,
	form: Record<string, string>,
	secrets: readonly string[],
): Promise<{ status: number; reply: TokenReply }> {
	let response: Response;
	try {
		response = await fetchImpl(url, {
			method: "POST",
			headers: { "content-type": "application/x-www-form-urlencoded" },
			body: new URLSearchParams(form).toString(),
			signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
		});
	} catch (error) {
		throw new GoogleOAuthError(
			`Could not reach Google: ${scrubSecretsIn(error instanceof Error ? error.message : String(error), secrets)}`,
		);
	}
	const raw = await response.text();
	let reply: TokenReply = {};
	try {
		reply = JSON.parse(raw) as TokenReply;
	} catch {
		if (!response.ok) reply = { error: `http_${response.status}`, error_description: raw.slice(0, 200) };
	}
	return { status: response.status, reply };
}

function failure(status: number, reply: TokenReply, secrets: readonly string[]): GoogleOAuthError {
	const code = reply.error ?? `http_${status}`;
	const detail = reply.error_description === undefined ? "" : `: ${scrubSecretsIn(reply.error_description, secrets)}`;
	if (code === "invalid_grant") {
		return new GoogleOAuthError(`Google no longer accepts this login (${code}${detail}). ${RELOGIN_HINT}`, true);
	}
	return new GoogleOAuthError(`Google refused the login (${code}${detail}).`);
}

function toScopes(scope: string | undefined): string[] {
	return (scope ?? "").split(/\s+/).filter((entry) => entry !== "");
}

export async function exchangeCode(
	fetchImpl: typeof fetch,
	client: GoogleClient,
	input: {
		readonly code: string;
		readonly verifier: string;
		readonly redirectUri: string;
		readonly now?: () => number;
	},
): Promise<GoogleTokens> {
	const secrets = [client.clientSecret, input.code, input.verifier];
	const { status, reply } = await postForm(
		fetchImpl,
		GOOGLE_TOKEN_ENDPOINT,
		{
			grant_type: "authorization_code",
			code: input.code,
			code_verifier: input.verifier,
			client_id: client.clientId,
			client_secret: client.clientSecret,
			redirect_uri: input.redirectUri,
		},
		secrets,
	);
	if (status < 200 || status >= 300 || reply.access_token === undefined) throw failure(status, reply, secrets);
	if (reply.refresh_token === undefined) {
		throw new GoogleOAuthError(
			"Google did not return a refresh token, so this login would end within the hour. " +
				"Remove AutoRAG under https://myaccount.google.com/permissions and log in again.",
		);
	}
	const email = emailFromIdToken(reply.id_token);
	return {
		accessToken: reply.access_token,
		refreshToken: reply.refresh_token,
		expiresAt: (input.now ?? Date.now)() + (reply.expires_in ?? 3600) * 1000,
		...(email === undefined ? {} : { email }),
		scopes: toScopes(reply.scope),
	};
}

export async function refreshAccessToken(
	fetchImpl: typeof fetch,
	client: GoogleClient,
	refreshToken: string,
	now: () => number = Date.now,
): Promise<{ accessToken: string; expiresAt: number }> {
	const secrets = [client.clientSecret, refreshToken];
	const { status, reply } = await postForm(
		fetchImpl,
		GOOGLE_TOKEN_ENDPOINT,
		{
			grant_type: "refresh_token",
			refresh_token: refreshToken,
			client_id: client.clientId,
			client_secret: client.clientSecret,
		},
		secrets,
	);
	if (status < 200 || status >= 300 || reply.access_token === undefined) throw failure(status, reply, secrets);
	return { accessToken: reply.access_token, expiresAt: now() + (reply.expires_in ?? 3600) * 1000 };
}

/** Tells Google to drop the grant. Best effort: a token that is already gone is not an error. */
export async function revokeToken(fetchImpl: typeof fetch, token: string): Promise<void> {
	try {
		await postForm(fetchImpl, GOOGLE_REVOKE_ENDPOINT, { token }, [token]);
	} catch {
		// Logging out must work offline too.
	}
}

export interface BrowserLoginOptions {
	readonly client: GoogleClient;
	readonly fetch: typeof fetch;
	/** Opens the authorization page for the person (and may print it). */
	readonly openUrl: (url: string) => Promise<void>;
	readonly loginHint?: string;
	readonly timeoutMs?: number;
	readonly signal?: AbortSignal;
	readonly now?: () => number;
}

const PAGE = (title: string, line: string): string =>
	`<!doctype html><meta charset="utf-8"><title>${title}</title><body style="font:16px system-ui;max-width:32rem;margin:15vh auto;padding:0 1rem"><h1 style="font-size:1.25rem">${title}</h1><p>${line}</p></body>`;

/**
 * The whole browser login. Listens on 127.0.0.1 only, on a free port, answers the first redirect that carries the
 * state this login made (anything else is refused with 400 and ignored), and stops listening when it is done.
 */
export async function loginWithBrowser(options: BrowserLoginOptions): Promise<GoogleTokens> {
	const { client } = options;
	const { verifier, challenge } = createPkce();
	const state = randomBytes(24).toString("base64url");
	const timeoutMs = options.timeoutMs ?? 5 * 60_000;

	let server: Server | undefined;
	let finish: ((outcome: { code: string } | { error: string }) => void) | undefined;
	const outcome = new Promise<{ code: string } | { error: string }>((resolve) => {
		finish = resolve;
	});
	server = createServer((request, response) => {
		const url = new URL(request.url ?? "/", "http://127.0.0.1");
		if (url.pathname !== "/callback") {
			response.writeHead(404).end();
			return;
		}
		if (url.searchParams.get("state") !== state) {
			response.writeHead(400, { "content-type": "text/html; charset=utf-8" });
			response.end(PAGE("Not this login", "This address was opened by something else. Nothing was changed."));
			return;
		}
		const error = url.searchParams.get("error");
		const code = url.searchParams.get("code");
		if (error !== null || code === null) {
			response.writeHead(200, { "content-type": "text/html; charset=utf-8" });
			response.end(PAGE("Not connected", "You can close this tab and go back to the terminal."));
			finish?.({ error: error ?? "no_code" });
			return;
		}
		response.writeHead(200, { "content-type": "text/html; charset=utf-8" });
		response.end(PAGE("Connected to AutoRAG", "You can close this tab and go back to the terminal."));
		finish?.({ code });
	});
	await new Promise<void>((resolve, reject) => {
		server?.once("error", reject);
		server?.listen(0, "127.0.0.1", () => resolve());
	});
	const address = server.address();
	if (address === null || typeof address === "string")
		throw new GoogleOAuthError("Could not open a local port for the login.");
	const redirectUri = `http://127.0.0.1:${address.port}/callback`;

	let timer: ReturnType<typeof setTimeout> | undefined;
	const waited = new Promise<never>((_, reject) => {
		timer = setTimeout(
			() => reject(new GoogleOAuthError(`No answer from the browser: waited ${Math.round(timeoutMs / 1000)}s.`)),
			timeoutMs,
		);
		options.signal?.addEventListener("abort", () => reject(new GoogleOAuthError("The login was cancelled.")), {
			once: true,
		});
	});
	try {
		await options.openUrl(
			buildAuthUrl({
				client,
				redirectUri,
				state,
				challenge,
				...(options.loginHint === undefined ? {} : { loginHint: options.loginHint }),
			}),
		);
		const result = await Promise.race([outcome, waited]);
		if ("error" in result) {
			throw new GoogleOAuthError(
				result.error === "access_denied"
					? "You did not allow access, so nothing was connected."
					: `Google ended the login: ${result.error}.`,
			);
		}
		const tokens = await exchangeCode(options.fetch, client, {
			code: result.code,
			verifier,
			redirectUri,
			...(options.now === undefined ? {} : { now: options.now }),
		});
		if (!tokens.scopes.includes(GMAIL_SEND_SCOPE)) {
			await revokeToken(options.fetch, tokens.refreshToken);
			throw new GoogleOAuthError(
				"The permission to send mail was not granted (its box was left unticked on Google's page), so Gmail cannot be used. Log in again and keep it ticked.",
			);
		}
		return tokens;
	} finally {
		if (timer !== undefined) clearTimeout(timer);
		server.close();
		server.closeAllConnections();
	}
}
