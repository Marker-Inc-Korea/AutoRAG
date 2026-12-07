import { describe, expect, it } from "vitest";
import { gmailKind } from "../../src/messaging/channels/gmail.ts";
import { GMAIL_SEND_SCOPE } from "../../src/messaging/gmail/oauth.ts";
import { createGmailTokenSource, memorySecretStore, type StoredGmailLogin } from "../../src/messaging/gmail/tokens.ts";
import { MAX_RECIPIENTS } from "../../src/messaging/mail-common.ts";
import { MessagingConfigError, MessagingError } from "../../src/messaging/types.ts";

const valid = { kind: "gmail", account: "me@gmail.com" };
const NOW = 5_000_000;

const login = (extra: Partial<StoredGmailLogin> = {}): StoredGmailLogin => ({
	version: 1,
	email: "me@gmail.com",
	clientId: "cid",
	clientSecret: "csecret",
	refreshToken: "1//refresh",
	accessToken: "ya29.live",
	expiresAt: NOW + 3_600_000,
	scopes: [GMAIL_SEND_SCOPE],
	...extra,
});

interface Call {
	readonly url: string;
	readonly method: string;
	readonly auth: string | null;
	readonly body: unknown;
}
type Handler = (call: Call, index: number) => Response | Promise<Response>;

function json(body: unknown, status = 200): Response {
	return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
}

async function setup(
	handler: Handler,
	config: Record<string, unknown> = valid,
	stored: StoredGmailLogin | null = login(),
) {
	const calls: Call[] = [];
	const store = memorySecretStore();
	const fetchImpl: typeof fetch = async (url, init) => {
		const headers = new Headers(init?.headers);
		const raw = typeof init?.body === "string" ? init.body : undefined;
		const body =
			raw === undefined ? undefined : headers.get("content-type")?.includes("json") ? JSON.parse(raw) : raw;
		const call: Call = { url: String(url), method: init?.method ?? "GET", auth: headers.get("authorization"), body };
		calls.push(call);
		return handler(call, calls.length - 1);
	};
	if (stored !== null) await createGmailTokenSource({ store, fetch: fetchImpl, email: "me@gmail.com" }).save(stored);
	const channel = gmailKind.create("gmail", gmailKind.validate(config, "messaging.channels.gmail"), {
		env: {},
		fetch: fetchImpl,
		secrets: store,
		now: () => NOW,
	});
	return { channel, calls, store };
}

const mail = { to: ["minji@example.com"], subject: "Q3 numbers", text: "Attached.\n두 번째 줄" };
const sentReply = () => json({ id: "18f0a", threadId: "18f0a", labelIds: ["SENT"] });

function rawOf(call: Call): string {
	return Buffer.from((call.body as { raw: string }).raw, "base64url").toString("utf8");
}

describe("gmail config", () => {
	it("needs the mailbox address and nothing secret", () => {
		expect(gmailKind.validate(valid, "p")).toEqual({ kind: "gmail", account: "me@gmail.com", mode: "send" });
		expect(gmailKind.validate({ ...valid, mode: "draft" }, "p")).toEqual({
			kind: "gmail",
			account: "me@gmail.com",
			mode: "draft",
		});
	});

	it("rejects a missing or odd account, an unknown mode, and fields that could carry a secret", () => {
		for (const account of [undefined, "", "not an address", "a@b", 7, "x@y.com\n"]) {
			expect(() => gmailKind.validate({ ...valid, account }, "p"), String(account)).toThrow(MessagingConfigError);
		}
		expect(() => gmailKind.validate({ ...valid, mode: "auto" }, "p")).toThrow(/p\.mode/);
		for (const field of ["password", "token", "clientSecret", "refreshToken", "apiKeyEnv"]) {
			expect(() => gmailKind.validate({ ...valid, [field]: "x" }, "p")).toThrow(
				new RegExp(`p\\.${field} is not a recognized field`),
			);
		}
	});
});

describe("gmail channel", () => {
	it("is a recipient channel that says whose mailbox it sends from", async () => {
		const { channel } = await setup(sentReply);
		expect(channel.addressing).toBe("recipient");
		expect(channel.describe()).toMatch(/me@gmail\.com/);
		expect(channel.describe()).toMatch(/"to" and "subject"/);
		expect(channel.whereTo?.()).toBe("your own Gmail (me@gmail.com)");
		expect(channel.whereTo?.()).not.toMatch(/needs|"to"|"subject"/);
		// The structured form a host renders in its own language.
		expect(channel.where?.()).toEqual({ kind: "gmail", account: "me@gmail.com", mode: "send" });
	});

	it("sends through the Gmail API with the access token, and the whole message is what the person saw", async () => {
		const { channel, calls } = await setup(sentReply);
		const receipt = await channel.send(mail);
		expect(calls).toHaveLength(1);
		expect(calls[0]?.url).toBe("https://gmail.googleapis.com/gmail/v1/users/me/messages/send");
		expect(calls[0]?.method).toBe("POST");
		expect(calls[0]?.auth).toBe("Bearer ya29.live");
		const text = rawOf(calls[0] as Call);
		expect(text).toContain("To: minji@example.com");
		expect(text).toContain("Subject: Q3 numbers");
		const body = text.split("\r\n\r\n")[1] ?? "";
		expect(Buffer.from(body.replace(/\r\n/g, ""), "base64").toString("utf8")).toBe("Attached.\r\n두 번째 줄");
		expect(receipt.destination).toBe("minji@example.com");
		expect(receipt.ids).toEqual(["18f0a"]);
	});

	it("does not count a reply without the SENT label as a send", async () => {
		const { channel } = await setup(() => json({ id: "1", threadId: "1", labelIds: ["DRAFT"] }));
		await expect(channel.send(mail)).rejects.toThrow(/not confirmed|did not confirm/i);
	});

	it("saves a draft only in draft mode, and never sends", async () => {
		const { channel, calls } = await setup(() => json({ id: "r-1", message: { id: "m-1" } }), {
			...valid,
			mode: "draft",
		});
		expect(channel.whereTo?.()).toMatch(/draft/i);
		expect(channel.whereTo?.()).toMatch(/not sent/i);
		expect(channel.where?.()).toEqual({ kind: "gmail", account: "me@gmail.com", mode: "draft" });
		const receipt = await channel.send(mail);
		expect(calls).toHaveLength(1);
		expect(calls[0]?.url).toBe("https://gmail.googleapis.com/gmail/v1/users/me/drafts");
		const saved = calls[0]?.body as { message: { raw: string } };
		expect(saved.message.raw).toBeTruthy();
		expect(receipt.destination).toMatch(/draft/i);
		expect(receipt.destination).toMatch(/not sent/i);
	});

	it("refreshes an expired access token before sending", async () => {
		const { channel, calls } = await setup(
			(call) =>
				new URL(call.url).host === "oauth2.googleapis.com"
					? json({ access_token: "ya29.renewed", expires_in: 3600 })
					: sentReply(),
			valid,
			login({ expiresAt: NOW - 1 }),
		);
		await channel.send(mail);
		expect(calls.map((call) => call.url)).toEqual([
			"https://oauth2.googleapis.com/token",
			"https://gmail.googleapis.com/gmail/v1/users/me/messages/send",
		]);
		expect(calls[1]?.auth).toBe("Bearer ya29.renewed");
	});

	it("tries again once with a new token when Gmail says the token is bad, because nothing was sent", async () => {
		const { channel, calls } = await setup((call) => {
			if (new URL(call.url).host === "oauth2.googleapis.com")
				return json({ access_token: "ya29.second", expires_in: 3600 });
			return call.auth === "Bearer ya29.live"
				? json({ error: { code: 401, status: "UNAUTHENTICATED" } }, 401)
				: sentReply();
		});
		const receipt = await channel.send(mail);
		expect(receipt.ids).toEqual(["18f0a"]);
		expect(calls.filter((call) => call.url.endsWith("/messages/send"))).toHaveLength(2);
	});

	it("never retries anything but that: a server error is reported once, and may not have gone out", async () => {
		const { channel, calls } = await setup(() => json({ error: { code: 503, message: "backend error" } }, 503));
		const error = await channel.send(mail).catch((e: unknown) => e);
		expect(error).toBeInstanceOf(MessagingError);
		expect((error as Error).message).toMatch(/503/);
		expect((error as Error).message).toMatch(/may not|check your sent/i);
		expect(calls).toHaveLength(1);
	});

	it("tells the person to log in again when permission is missing", async () => {
		const { channel } = await setup(() =>
			json(
				{
					error: {
						code: 403,
						status: "PERMISSION_DENIED",
						message: "Request had insufficient authentication scopes.",
					},
				},
				403,
			),
		);
		await expect(channel.send(mail)).rejects.toThrow(/autorag connect gmail/);
	});

	it("says what to do when the Gmail API is off in the Google project", async () => {
		const { channel } = await setup(() =>
			json(
				{
					error: {
						code: 403,
						message: "Gmail API has not been used in project 1 before or it is disabled.",
						errors: [{ reason: "accessNotConfigured" }],
					},
				},
				403,
			),
		);
		await expect(channel.send(mail)).rejects.toThrow(/Gmail API/);
	});

	it("asks for a login when there is none stored", async () => {
		const { channel, calls } = await setup(sentReply, valid, null);
		await expect(channel.send(mail)).rejects.toThrow(/autorag connect gmail/);
		expect(calls).toHaveLength(0);
	});

	it("refuses bad input before any request: no recipient, too many, a non-address, no subject, a two-line subject", async () => {
		const { channel, calls } = await setup(sentReply);
		await expect(channel.send({ ...mail, to: [] })).rejects.toThrow(/at least one recipient/);
		await expect(
			channel.send({ ...mail, to: Array.from({ length: MAX_RECIPIENTS + 1 }, (_, i) => `a${i}@x.com`) }),
		).rejects.toThrow(/at most/);
		await expect(channel.send({ ...mail, to: ["Minji <m@x.com>"] })).rejects.toThrow(/not an email address/);
		await expect(channel.send({ ...mail, subject: "  " })).rejects.toThrow(/needs a subject/);
		await expect(channel.send({ ...mail, subject: "a\nBcc: x@y.com" })).rejects.toThrow(/one line/);
		expect(calls).toHaveLength(0);
	});

	it("keeps the tokens out of every error", async () => {
		const { channel } = await setup(() => new Response("bad ya29.live and csecret and 1//refresh", { status: 500 }));
		const message = ((await channel.send(mail).catch((e: unknown) => e)) as Error).message;
		for (const secret of ["ya29.live", "csecret", "1//refresh"]) expect(message).not.toContain(secret);
	});
});
