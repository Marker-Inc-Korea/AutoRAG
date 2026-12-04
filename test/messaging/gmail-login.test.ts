import { existsSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { connectGmail, GmailLoginError, resolveGoogleClient } from "../../src/messaging/gmail/login.ts";
import { GMAIL_SEND_SCOPE } from "../../src/messaging/gmail/oauth.ts";
import { createGmailTokenSource, memorySecretStore } from "../../src/messaging/gmail/tokens.ts";

const client = { clientId: "cid", clientSecret: "csecret" };

function json(body: unknown, status = 200): Response {
	return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
}

const tokens = {
	accessToken: "ya29.a",
	refreshToken: "1//r",
	expiresAt: 9_999_999,
	email: "me@gmail.com",
	scopes: ["openid", "email", GMAIL_SEND_SCOPE],
};

const goodInfo: typeof fetch = async () =>
	json({ email: "me@gmail.com", scope: `openid email ${GMAIL_SEND_SCOPE}`, expires_in: "3000" });

function tmpConfig(contents?: unknown): string {
	const dir = mkdtempSync(join(tmpdir(), "autorag-gmail-login-"));
	const path = join(dir, "config.json");
	if (contents !== undefined) writeFileSync(path, JSON.stringify(contents));
	return path;
}

describe("google client", () => {
	it("takes the environment first, then Google's downloaded JSON", () => {
		expect(
			resolveGoogleClient({ env: { AUTORAG_GOOGLE_CLIENT_ID: "a", AUTORAG_GOOGLE_CLIENT_SECRET: "b" } }),
		).toEqual({ clientId: "a", clientSecret: "b" });
		const dir = mkdtempSync(join(tmpdir(), "autorag-gmail-client-"));
		const file = join(dir, "client.json");
		writeFileSync(file, JSON.stringify({ installed: { client_id: "jid", client_secret: "jsecret" } }));
		expect(resolveGoogleClient({ env: {}, clientJson: file })).toEqual({ clientId: "jid", clientSecret: "jsecret" });
	});

	it("says what is missing instead of starting a login that cannot work", () => {
		expect(() => resolveGoogleClient({ env: {} })).toThrow(/AUTORAG_GOOGLE_CLIENT_SECRET/);
		const dir = mkdtempSync(join(tmpdir(), "autorag-gmail-client-"));
		const file = join(dir, "web.json");
		writeFileSync(file, JSON.stringify({ web: { client_id: "x", client_secret: "y" } }));
		expect(() => resolveGoogleClient({ env: {}, clientJson: file })).toThrow(/Desktop app/);
	});
});

describe("connect gmail", () => {
	it("logs in, keeps the tokens in the secret store, proves them with Google, and wires the channel", async () => {
		const store = memorySecretStore();
		const config = tmpConfig({ searchPaths: ["/docs"], model: "x" });
		const opened: string[] = [];
		const report = await connectGmail(
			{ autoragConfig: config, client },
			{
				store,
				fetch: goodInfo,
				login: async (options) => {
					opened.push(String(options.loginHint));
					return tokens;
				},
			},
		);
		expect(report).toMatchObject({ email: "me@gmail.com", channel: { key: "gmail", created: true, mode: "send" } });
		const saved = await createGmailTokenSource({ store, fetch, email: "me@gmail.com" }).read();
		expect(saved).toMatchObject({
			refreshToken: "1//r",
			clientId: "cid",
			clientSecret: "csecret",
			email: "me@gmail.com",
		});
		const written = JSON.parse(readFileSync(config, "utf8"));
		expect(written.messaging.channels.gmail).toEqual({ kind: "gmail", account: "me@gmail.com", mode: "send" });
		expect(written.searchPaths).toEqual(["/docs"]);
		expect(readFileSync(config, "utf8")).not.toMatch(/1\/\/r|csecret|ya29/);
	});

	it("--draft wires a channel that only saves drafts, and re-running never turns it back into sending", async () => {
		const config = tmpConfig();
		const deps = { store: memorySecretStore(), fetch: goodInfo, login: async () => tokens };
		const first = await connectGmail({ autoragConfig: config, client, draft: true }, deps);
		expect(first.channel?.mode).toBe("draft");
		const second = await connectGmail({ autoragConfig: config, client }, deps);
		expect(second.channel).toMatchObject({ created: false, mode: "draft" });
	});

	it("keeps every other channel and uses a second key when the name is taken", async () => {
		const config = tmpConfig({ messaging: { channels: { gmail: { kind: "gmail", account: "work@gmail.com" } } } });
		const report = await connectGmail(
			{ autoragConfig: config, client },
			{ store: memorySecretStore(), fetch: goodInfo, login: async () => tokens },
		);
		expect(report.channel?.key).toBe("gmail-me-gmail-com");
		const written = JSON.parse(readFileSync(config, "utf8"));
		expect(written.messaging.channels.gmail).toEqual({ kind: "gmail", account: "work@gmail.com" });
	});

	it("refuses a login for another address than the one asked for, and stores nothing", async () => {
		const store = memorySecretStore();
		const config = tmpConfig();
		const error = await connectGmail(
			{ autoragConfig: config, client, email: "other@gmail.com" },
			{ store, fetch: goodInfo, login: async () => tokens },
		).catch((e: unknown) => e);
		expect(error).toBeInstanceOf(GmailLoginError);
		expect((error as Error).message).toMatch(/other@gmail\.com/);
		expect(await store.get("autorag-gmail-oauth", "me@gmail.com")).toBeUndefined();
		expect(existsSync(config)).toBe(false);
	});

	it("rolls back when Google says the token does not carry the permission", async () => {
		const store = memorySecretStore();
		const config = tmpConfig();
		const weak: typeof fetch = async () => json({ email: "me@gmail.com", scope: "openid email", expires_in: "3000" });
		await expect(
			connectGmail({ autoragConfig: config, client }, { store, fetch: weak, login: async () => tokens }),
		).rejects.toThrow(/permission/i);
		expect(await store.get("autorag-gmail-oauth", "me@gmail.com")).toBeUndefined();
		expect(existsSync(config)).toBe(false);
	});

	it("passes the address as a hint so Google opens the right account", async () => {
		let hint: string | undefined;
		await connectGmail(
			{ autoragConfig: tmpConfig(), client, email: "me@gmail.com" },
			{
				store: memorySecretStore(),
				fetch: goodInfo,
				login: async (o) => {
					hint = o.loginHint;
					return tokens;
				},
			},
		);
		expect(hint).toBe("me@gmail.com");
	});

	it("logs out: revokes at Google, forgets the tokens, and leaves the config's channel alone", async () => {
		const store = memorySecretStore();
		const config = tmpConfig();
		const deps = { store, login: async () => tokens, fetch: goodInfo };
		await connectGmail({ autoragConfig: config, client }, deps);
		const revoked: string[] = [];
		const out = await connectGmail(
			{ autoragConfig: config, client, logout: "me@gmail.com" },
			{
				...deps,
				fetch: async (url, init) => {
					revoked.push(`${String(url)} ${String(init?.body)}`);
					return json({});
				},
			},
		);
		expect(out.loggedOut).toBe(true);
		expect(revoked[0]).toMatch(/oauth2\.googleapis\.com\/revoke/);
		expect(revoked[0]).toContain("1%2F%2Fr");
		expect(await store.get("autorag-gmail-oauth", "me@gmail.com")).toBeUndefined();
	});

	it("opens the person's browser by default, and with openBrowser: false only hands over the address", async () => {
		const opened: string[][] = [];
		const run = async (command: string, args: readonly string[]) => {
			opened.push([command, ...args]);
			return { ok: true, stdout: "", stderr: "", code: 0 };
		};
		const urls: string[] = [];
		const login = async (options: { openUrl: (url: string) => Promise<void> }) => {
			await options.openUrl("https://accounts.google.com/o/oauth2/v2/auth?x=1");
			return tokens;
		};
		await connectGmail(
			{ autoragConfig: tmpConfig(), client, onAuthUrl: (url) => urls.push(url) },
			{ store: memorySecretStore(), fetch: goodInfo, login, run, platform: "darwin" },
		);
		expect(opened).toEqual([["open", "https://accounts.google.com/o/oauth2/v2/auth?x=1"]]);
		expect(urls).toHaveLength(1);

		opened.length = 0;
		urls.length = 0;
		await connectGmail(
			{ autoragConfig: tmpConfig(), client, openBrowser: false, onAuthUrl: (url) => urls.push(url) },
			{ store: memorySecretStore(), fetch: goodInfo, login, run, platform: "darwin" },
		);
		expect(opened).toEqual([]);
		expect(urls).toEqual(["https://accounts.google.com/o/oauth2/v2/auth?x=1"]);
	});
});
