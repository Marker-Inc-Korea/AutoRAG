import { describe, expect, it } from "vitest";
import { GMAIL_SEND_SCOPE, GoogleOAuthError } from "../../src/messaging/gmail/oauth.ts";
import { createGmailTokenSource, memorySecretStore, type StoredGmailLogin } from "../../src/messaging/gmail/tokens.ts";

const login = (extra: Partial<StoredGmailLogin> = {}): StoredGmailLogin => ({
	version: 1,
	email: "me@gmail.com",
	clientId: "cid",
	clientSecret: "csecret",
	refreshToken: "1//refresh",
	accessToken: "ya29.fresh",
	expiresAt: 10_000_000,
	scopes: [GMAIL_SEND_SCOPE],
	...extra,
});

function json(body: unknown, status = 200): Response {
	return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
}

describe("gmail login in the secret store", () => {
	it("round-trips under one service and the email, and forgets on delete", async () => {
		const store = memorySecretStore();
		const source = createGmailTokenSource({ store, fetch, email: "me@gmail.com" });
		expect(await source.read()).toBeUndefined();
		await source.save(login());
		expect(await source.read()).toEqual(login());
		await source.forget();
		expect(await source.read()).toBeUndefined();
	});

	it("treats a damaged entry as no login", async () => {
		const store = memorySecretStore();
		await store.set("autorag-gmail-oauth", "me@gmail.com", "{not json");
		expect(await createGmailTokenSource({ store, fetch, email: "me@gmail.com" }).read()).toBeUndefined();
	});
});

describe("access token", () => {
	it("hands out the stored one while it has more than a minute left", async () => {
		const store = memorySecretStore();
		const source = createGmailTokenSource({
			store,
			email: "me@gmail.com",
			fetch: async () => {
				throw new Error("must not refresh");
			},
			now: () => 10_000_000 - 120_000,
		});
		await source.save(login());
		expect(await source.accessToken()).toBe("ya29.fresh");
	});

	it("refreshes when it is about to end, and keeps the new one for the next call", async () => {
		const store = memorySecretStore();
		let calls = 0;
		const source = createGmailTokenSource({
			store,
			email: "me@gmail.com",
			fetch: async () => {
				calls += 1;
				return json({ access_token: "ya29.second", expires_in: 3600, scope: GMAIL_SEND_SCOPE });
			},
			now: () => 10_000_000 - 30_000,
		});
		await source.save(login());
		expect(await source.accessToken()).toBe("ya29.second");
		expect(await source.accessToken()).toBe("ya29.second");
		expect(calls).toBe(1);
		const saved = await source.read();
		expect(saved?.accessToken).toBe("ya29.second");
		expect(saved?.refreshToken).toBe("1//refresh");
	});

	it("shares one refresh between callers that ask at once", async () => {
		const store = memorySecretStore();
		let calls = 0;
		const source = createGmailTokenSource({
			store,
			email: "me@gmail.com",
			fetch: async () => {
				calls += 1;
				await new Promise((resolve) => setTimeout(resolve, 20));
				return json({ access_token: "ya29.once", expires_in: 3600 });
			},
			now: () => 20_000_000,
		});
		await source.save(login());
		const tokens = await Promise.all([source.accessToken(), source.accessToken(), source.accessToken()]);
		expect(tokens).toEqual(["ya29.once", "ya29.once", "ya29.once"]);
		expect(calls).toBe(1);
	});

	it("forces a refresh after the API said the token is bad", async () => {
		const store = memorySecretStore();
		const source = createGmailTokenSource({
			store,
			email: "me@gmail.com",
			fetch: async () => json({ access_token: "renewed-after-401", expires_in: 3600 }),
			now: () => 5_000_000,
		});
		await source.save(login());
		expect(await source.accessToken()).toBe("ya29.fresh");
		expect(await source.accessToken({ force: true })).toBe("renewed-after-401");
	});

	it("asks the person to log in when there is no login, or Google has revoked it", async () => {
		const empty = createGmailTokenSource({ store: memorySecretStore(), fetch, email: "me@gmail.com" });
		await expect(empty.accessToken()).rejects.toThrow(/autorag connect gmail/);

		const store = memorySecretStore();
		const revoked = createGmailTokenSource({
			store,
			email: "me@gmail.com",
			fetch: async () => json({ error: "invalid_grant" }, 400),
			now: () => 20_000_000,
		});
		await revoked.save(login());
		const error = await revoked.accessToken().catch((e: unknown) => e);
		expect(error).toBeInstanceOf(GoogleOAuthError);
		expect((error as Error).message).toMatch(/autorag connect gmail/);
	});
});
