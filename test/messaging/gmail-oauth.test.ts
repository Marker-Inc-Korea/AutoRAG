import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";
import {
	buildAuthUrl,
	createPkce,
	emailFromIdToken,
	exchangeCode,
	GMAIL_SEND_SCOPE,
	GoogleOAuthError,
	loginWithBrowser,
	refreshAccessToken,
} from "../../src/messaging/gmail/oauth.ts";

const client = { clientId: "cid.apps.googleusercontent.com", clientSecret: "csecret-xyz" };

function idToken(claims: Record<string, unknown>): string {
	const part = (value: unknown) => Buffer.from(JSON.stringify(value)).toString("base64url");
	return `${part({ alg: "RS256" })}.${part(claims)}.sig`;
}

function json(body: unknown, status = 200): Response {
	return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
}

describe("PKCE", () => {
	it("makes a verifier of 43+ url-safe characters and an S256 challenge of it", () => {
		const { verifier, challenge } = createPkce();
		expect(verifier).toMatch(/^[A-Za-z0-9_-]{43,128}$/);
		expect(challenge).toBe(createHash("sha256").update(verifier).digest("base64url"));
		expect(createPkce().verifier).not.toBe(verifier);
	});
});

describe("authorization URL", () => {
	it("asks for a refresh token, only the send scope plus who you are, PKCE, and a state", () => {
		const url = new URL(
			buildAuthUrl({
				client,
				redirectUri: "http://127.0.0.1:5555/callback",
				state: "st4te",
				challenge: "chal",
				loginHint: "me@gmail.com",
			}),
		);
		expect(url.origin + url.pathname).toBe("https://accounts.google.com/o/oauth2/v2/auth");
		const p = url.searchParams;
		expect(p.get("client_id")).toBe(client.clientId);
		expect(p.get("redirect_uri")).toBe("http://127.0.0.1:5555/callback");
		expect(p.get("response_type")).toBe("code");
		expect(p.get("code_challenge")).toBe("chal");
		expect(p.get("code_challenge_method")).toBe("S256");
		expect(p.get("state")).toBe("st4te");
		expect(p.get("access_type")).toBe("offline");
		expect(p.get("prompt")).toBe("consent");
		expect(p.get("login_hint")).toBe("me@gmail.com");
		expect(p.get("scope")?.split(" ").sort()).toEqual(["email", "openid", GMAIL_SEND_SCOPE].sort());
		expect(url.toString()).not.toContain(client.clientSecret);
	});
});

describe("token exchange", () => {
	it("posts the code with the verifier and the client, and returns the tokens and the email from the id token", async () => {
		let seen: { url: string; body: URLSearchParams } | undefined;
		const fetchImpl: typeof fetch = async (url, init) => {
			seen = { url: String(url), body: new URLSearchParams(String(init?.body)) };
			return json({
				access_token: "ya29.access",
				refresh_token: "1//refresh",
				expires_in: 3599,
				scope: `openid https://www.googleapis.com/auth/userinfo.email ${GMAIL_SEND_SCOPE}`,
				id_token: idToken({ email: "me@gmail.com", email_verified: true }),
			});
		};
		const tokens = await exchangeCode(fetchImpl, client, {
			code: "4/code",
			verifier: "ver",
			redirectUri: "http://127.0.0.1:1/callback",
			now: () => 1_000_000,
		});
		expect(seen?.url).toBe("https://oauth2.googleapis.com/token");
		expect(Object.fromEntries(seen?.body ?? [])).toMatchObject({
			grant_type: "authorization_code",
			code: "4/code",
			code_verifier: "ver",
			client_id: client.clientId,
			client_secret: client.clientSecret,
			redirect_uri: "http://127.0.0.1:1/callback",
		});
		expect(tokens).toMatchObject({
			accessToken: "ya29.access",
			refreshToken: "1//refresh",
			email: "me@gmail.com",
			expiresAt: 1_000_000 + 3599 * 1000,
		});
		expect(tokens.scopes).toContain(GMAIL_SEND_SCOPE);
	});

	it("explains a missing refresh token instead of storing a login that cannot last", async () => {
		const fetchImpl: typeof fetch = async () =>
			json({
				access_token: "a",
				expires_in: 3600,
				scope: GMAIL_SEND_SCOPE,
				id_token: idToken({ email: "me@gmail.com" }),
			});
		await expect(
			exchangeCode(fetchImpl, client, { code: "c", verifier: "v", redirectUri: "http://127.0.0.1:1/callback" }),
		).rejects.toThrow(/refresh token/i);
	});

	it("reports Google's own error and never echoes the secret or the code", async () => {
		const fetchImpl: typeof fetch = async () =>
			json({ error: "invalid_client", error_description: `bad client csecret-xyz` }, 401);
		const error = await exchangeCode(fetchImpl, client, {
			code: "4/the-code",
			verifier: "v",
			redirectUri: "http://127.0.0.1:1/callback",
		}).catch((e: unknown) => e);
		expect(error).toBeInstanceOf(GoogleOAuthError);
		const text = (error as Error).message;
		expect(text).toMatch(/invalid_client/);
		expect(text).not.toContain("csecret-xyz");
		expect(text).not.toContain("4/the-code");
	});
});

describe("refresh", () => {
	it("trades the refresh token for a new access token", async () => {
		let body: URLSearchParams | undefined;
		const fetchImpl: typeof fetch = async (_url, init) => {
			body = new URLSearchParams(String(init?.body));
			return json({ access_token: "ya29.new", expires_in: 3600, scope: GMAIL_SEND_SCOPE });
		};
		const out = await refreshAccessToken(fetchImpl, client, "1//refresh", () => 5_000);
		expect(Object.fromEntries(body ?? [])).toMatchObject({
			grant_type: "refresh_token",
			refresh_token: "1//refresh",
			client_id: client.clientId,
			client_secret: client.clientSecret,
		});
		expect(out).toEqual({ accessToken: "ya29.new", expiresAt: 5_000 + 3_600_000 });
	});

	it("says to log in again when Google no longer accepts the refresh token", async () => {
		const fetchImpl: typeof fetch = async () =>
			json({ error: "invalid_grant", error_description: "Token has been expired or revoked." }, 400);
		const error = await refreshAccessToken(fetchImpl, client, "1//old").catch((e: unknown) => e);
		expect(error).toBeInstanceOf(GoogleOAuthError);
		expect((error as GoogleOAuthError).needsLogin).toBe(true);
		expect((error as Error).message).toMatch(/autorag connect gmail/);
	});
});

describe("id token", () => {
	it("reads the email claim and ignores a token without one", () => {
		expect(emailFromIdToken(idToken({ email: "A@Gmail.com" }))).toBe("a@gmail.com");
		expect(emailFromIdToken(idToken({ sub: "1" }))).toBeUndefined();
		expect(emailFromIdToken("nonsense")).toBeUndefined();
		expect(emailFromIdToken(undefined)).toBeUndefined();
	});
});

describe("browser login on the loopback", () => {
	const okFetch: typeof fetch = async () =>
		json({
			access_token: "ya29.a",
			refresh_token: "1//r",
			expires_in: 3600,
			scope: `openid email ${GMAIL_SEND_SCOPE}`,
			id_token: idToken({ email: "me@gmail.com" }),
		});

	it("opens the page, accepts the redirect that carries the right state, and trades the code", async () => {
		let authUrl: URL | undefined;
		const tokens = await loginWithBrowser({
			client,
			fetch: okFetch,
			timeoutMs: 5_000,
			openUrl: async (url) => {
				authUrl = new URL(url);
				const redirect = new URL(authUrl.searchParams.get("redirect_uri") as string);
				redirect.searchParams.set("code", "4/abc");
				redirect.searchParams.set("state", authUrl.searchParams.get("state") as string);
				const page = await (await globalThis.fetch(redirect)).text();
				expect(page).toMatch(/close this (tab|window)/i);
			},
		});
		expect(authUrl?.searchParams.get("redirect_uri")).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/callback$/);
		expect(tokens.email).toBe("me@gmail.com");
		expect(tokens.refreshToken).toBe("1//r");
	});

	it("ignores a redirect with the wrong state and still finishes on the right one", async () => {
		const tokens = await loginWithBrowser({
			client,
			fetch: okFetch,
			timeoutMs: 5_000,
			openUrl: async (url) => {
				const authUrl = new URL(url);
				const redirect = new URL(authUrl.searchParams.get("redirect_uri") as string);
				const forged = new URL(redirect);
				forged.searchParams.set("code", "evil");
				forged.searchParams.set("state", "wrong");
				expect((await globalThis.fetch(forged)).status).toBe(400);
				redirect.searchParams.set("code", "4/good");
				redirect.searchParams.set("state", authUrl.searchParams.get("state") as string);
				await globalThis.fetch(redirect);
			},
		});
		expect(tokens.email).toBe("me@gmail.com");
	});

	it("fails with a plain message when the person says no", async () => {
		const error = await loginWithBrowser({
			client,
			fetch: okFetch,
			timeoutMs: 5_000,
			openUrl: async (url) => {
				const authUrl = new URL(url);
				const redirect = new URL(authUrl.searchParams.get("redirect_uri") as string);
				redirect.searchParams.set("error", "access_denied");
				redirect.searchParams.set("state", authUrl.searchParams.get("state") as string);
				await globalThis.fetch(redirect);
			},
		}).catch((e: unknown) => e);
		expect(error).toBeInstanceOf(GoogleOAuthError);
		expect((error as Error).message).toMatch(/not allow|denied|declined/i);
	});

	it("refuses a login that did not grant the send permission (a box left unticked)", async () => {
		const limited: typeof fetch = async () =>
			json({
				access_token: "a",
				refresh_token: "r",
				expires_in: 3600,
				scope: "openid email",
				id_token: idToken({ email: "me@gmail.com" }),
			});
		const error = await loginWithBrowser({
			client,
			fetch: limited,
			timeoutMs: 5_000,
			openUrl: async (url) => {
				const authUrl = new URL(url);
				const redirect = new URL(authUrl.searchParams.get("redirect_uri") as string);
				redirect.searchParams.set("code", "c");
				redirect.searchParams.set("state", authUrl.searchParams.get("state") as string);
				await globalThis.fetch(redirect);
			},
		}).catch((e: unknown) => e);
		expect((error as Error).message).toMatch(/send/i);
		expect((error as Error).message).toMatch(/permission/i);
	});

	it("gives up when nobody answers, and frees the port", async () => {
		const error = await loginWithBrowser({
			client,
			fetch: okFetch,
			timeoutMs: 80,
			openUrl: async () => undefined,
		}).catch((e: unknown) => e);
		expect((error as Error).message).toMatch(/timed out|no answer|waited/i);
	});

	it("stops when told to", async () => {
		const controller = new AbortController();
		const pending = loginWithBrowser({
			client,
			fetch: okFetch,
			timeoutMs: 5_000,
			signal: controller.signal,
			openUrl: async () => undefined,
		}).catch((e: unknown) => e);
		setTimeout(() => controller.abort(), 30);
		expect(await pending).toBeInstanceOf(Error);
	});
});
