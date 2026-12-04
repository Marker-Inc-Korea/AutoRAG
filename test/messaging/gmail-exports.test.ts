import { describe, expect, it } from "vitest";
import * as librarian from "../../src/index.ts";
import { gmailLoginStatus } from "../../src/messaging/gmail/login.ts";
import { createGmailTokenSource, memorySecretStore } from "../../src/messaging/gmail/tokens.ts";

describe("the Gmail login is part of the package a host (the desktop app) imports", () => {
	it("exports what a host needs to log in, log out and ask who is logged in", () => {
		for (const name of [
			"connectGmail",
			"resolveGoogleClient",
			"gmailLoginStatus",
			"GmailLoginError",
			"osSecretStore",
		]) {
			expect(typeof (librarian as Record<string, unknown>)[name], name).toBe("function");
		}
	});
});

describe("gmail login status", () => {
	it("says whether a login is kept for an address, without handing out any token", async () => {
		const store = memorySecretStore();
		expect(await gmailLoginStatus("Me@Gmail.com", { store })).toEqual({ email: "me@gmail.com", loggedIn: false });
		await createGmailTokenSource({ store, fetch, email: "me@gmail.com" }).save({
			version: 1,
			email: "me@gmail.com",
			clientId: "cid",
			clientSecret: "csecret",
			refreshToken: "1//r",
			scopes: [],
		});
		const status = await gmailLoginStatus("me@gmail.com", { store });
		expect(status).toEqual({ email: "me@gmail.com", loggedIn: true });
		expect(JSON.stringify(status)).not.toMatch(/1\/\/r|csecret/);
	});
});
