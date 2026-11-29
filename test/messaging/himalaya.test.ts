import { existsSync, readFileSync, statSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { himalayaKind, MAX_RECIPIENTS } from "../../src/messaging/channels/himalaya.ts";
import { type ChannelRuntime, MessagingConfigError, MessagingError } from "../../src/messaging/types.ts";

const valid = { kind: "himalaya", account: "gmail" };

interface Call {
	readonly command: string;
	readonly args: readonly string[];
	readonly options: { timeoutMs?: number; signal?: AbortSignal };
	/** The body file's content at the moment himalaya ran, and its mode. */
	readonly bodyFile?: { readonly path: string; readonly text: string; readonly mode: number };
}

type Exec = NonNullable<ChannelRuntime["exec"]>;
type Reply = { ok: boolean; stdout: string; stderr: string; code: number | null; timedOut?: boolean };

const sentReceipt = (extra: Record<string, unknown> = {}): Reply => ({
	ok: true,
	stdout: JSON.stringify({ id: null, saved: false, sent: true, queued: false, errors: [], ...extra }),
	stderr: "",
	code: 0,
});
const savedReceipt = (extra: Record<string, unknown> = {}): Reply => ({
	ok: true,
	stdout: JSON.stringify({ id: "42", saved: true, sent: false, queued: false, errors: [], ...extra }),
	stderr: "",
	code: 0,
});

function stub(reply: () => Reply | Promise<Reply> = sentReceipt) {
	const calls: Call[] = [];
	const exec: Exec = async (command, args, options) => {
		const bodyArg = args.find((arg) => arg.startsWith("--body-file="));
		const bodyPath = bodyArg?.slice("--body-file=".length);
		calls.push({
			command,
			args,
			options,
			...(bodyPath === undefined
				? {}
				: {
						bodyFile: {
							path: bodyPath,
							text: readFileSync(bodyPath, "utf8"),
							mode: statSync(bodyPath).mode & 0o777,
						},
					}),
		});
		return reply();
	};
	return { calls, exec };
}

function channel(exec: Exec, config: Record<string, unknown> = valid) {
	return himalayaKind.create("mail", himalayaKind.validate(config, "messaging.channels.mail"), {
		env: {},
		fetch,
		exec,
	});
}

const mail = { to: ["minji@example.com"], subject: "Q3 numbers", text: "Attached.\n두 번째 줄" };

describe("himalaya config", () => {
	it("needs only the account name: the login lives in Himalaya, so there is no secret to name", () => {
		expect(himalayaKind.validate(valid, "p")).toEqual({ kind: "himalaya", account: "gmail", mode: "send" });
		expect(
			himalayaKind.validate(
				{ ...valid, mode: "draft", binaryPath: "/opt/homebrew/bin/himalaya", himalayaConfig: "~/h.toml" },
				"p",
			),
		).toEqual({
			kind: "himalaya",
			account: "gmail",
			mode: "draft",
			binaryPath: "/opt/homebrew/bin/himalaya",
			himalayaConfig: "~/h.toml",
		});
	});

	it("rejects a missing or unsafe account name", () => {
		for (const account of [undefined, "", "has space", "-a", "a/b", "x".repeat(65), 7]) {
			expect(() => himalayaKind.validate({ ...valid, account }, "p"), String(account)).toThrow(/p\.account/);
		}
	});

	it("rejects an unknown mode, a non-string path, and any field that could carry a secret", () => {
		expect(() => himalayaKind.validate({ ...valid, mode: "auto" }, "p")).toThrow(/p\.mode/);
		expect(() => himalayaKind.validate({ ...valid, binaryPath: 3 }, "p")).toThrow(/p\.binaryPath/);
		expect(() => himalayaKind.validate({ ...valid, himalayaConfig: "" }, "p")).toThrow(/p\.himalayaConfig/);
		for (const field of ["password", "apiKeyEnv", "token", "smtp", "from"]) {
			expect(() => himalayaKind.validate({ ...valid, [field]: "x" }, "p")).toThrow(
				new RegExp(`p\\.${field} is not a recognized field`),
			);
		}
		expect(() => himalayaKind.validate({ ...valid, password: "hunter2" }, "p")).not.toThrow(/hunter2/);
	});
});

describe("himalaya channel", () => {
	it("is a recipient channel that says whose mailbox it sends from", () => {
		const ch = channel(stub().exec);
		expect(ch.addressing).toBe("recipient");
		expect(ch.describe()).toMatch(/Himalaya account "gmail"/);
		expect(ch.describe()).toMatch(/your own mailbox/i);
		expect(ch.describe()).toMatch(/"to" and "subject"/);
	});

	it("gives the person a line without the model's usage notes", () => {
		const send = channel(stub().exec);
		expect(send.whereTo?.()).toBe('your own mailbox (Himalaya account "gmail")');
		expect(send.whereTo?.()).not.toMatch(/needs|"to"|"subject"/);
		const draft = channel(stub().exec, { ...valid, mode: "draft" });
		expect(draft.whereTo?.()).toMatch(/a draft in your own mailbox/i);
		expect(draft.whereTo?.()).toMatch(/not sent/i);
		expect(draft.whereTo?.()).not.toMatch(/needs|"to"|"subject"/);
	});

	it("says in draft mode that nothing is sent", () => {
		const ch = channel(stub().exec, { ...valid, mode: "draft" });
		expect(ch.describe()).toMatch(/draft/i);
		expect(ch.describe()).toMatch(/nothing is sent/i);
	});

	it("sends through `himalaya message compose --send`, every value fused to its flag", async () => {
		const { calls, exec } = stub();
		const receipt = await channel(exec).send(mail);
		expect(calls).toHaveLength(1);
		const call = calls[0] as Call;
		expect(call.command).toBe("himalaya");
		expect(call.args.slice(0, 2)).toEqual(["--account=gmail", "message"]);
		expect(call.args).toContain("compose");
		expect(call.args).toContain("--to=minji@example.com");
		expect(call.args).toContain("--subject=Q3 numbers");
		expect(call.args).toContain("--send");
		expect(call.args).toContain("--json");
		expect(call.args).not.toContain("--save");
		expect(receipt.destination).toContain("minji@example.com");
		expect(receipt.ids).toEqual(["sent"]);
	});

	it("passes the body through a private file, never through argv, and removes the file afterwards", async () => {
		const { calls, exec } = stub();
		await channel(exec).send(mail);
		const call = calls[0] as Call;
		expect(call.args.join("\n")).not.toContain("Attached.");
		expect(call.bodyFile?.text).toBe(mail.text);
		expect(call.bodyFile?.mode).toBe(0o600);
		expect(existsSync(call.bodyFile?.path ?? "")).toBe(false);
	});

	it("removes the body file even when himalaya fails", async () => {
		const { calls, exec } = stub(() => ({ ok: false, stdout: "", stderr: "boom", code: 1 }));
		await expect(channel(exec).send(mail)).rejects.toThrow(MessagingError);
		expect(existsSync(calls[0]?.bodyFile?.path ?? "")).toBe(false);
	});

	it("uses the configured binary and Himalaya config file", async () => {
		const { calls, exec } = stub();
		await channel(exec, { ...valid, binaryPath: "/opt/bin/himalaya", himalayaConfig: "/tmp/h.toml" }).send(mail);
		expect(calls[0]?.command).toBe("/opt/bin/himalaya");
		expect(calls[0]?.args).toContain("--config=/tmp/h.toml");
	});

	it("can never be turned into another option: a recipient or subject starting with a dash is refused", async () => {
		const { calls, exec } = stub();
		const ch = channel(exec);
		await expect(ch.send({ ...mail, to: ["--attach=/etc/passwd@evil.test"] })).rejects.toThrow(
			/not an email address/,
		);
		await expect(ch.send({ ...mail, subject: "--send" })).resolves.toBeDefined();
		expect(calls[0]?.args).toContain("--subject=--send");
		expect(calls[0]?.args.filter((arg) => arg === "--send")).toHaveLength(1);
	});

	it("refuses recipients that Himalaya would split or that are not addresses", async () => {
		const ch = channel(stub().exec);
		for (const bad of ["a@b.test,c@d.test", "Name <a@b.test>", "no-at-sign", "a b@c.test", "a@b.test;c@d.test"]) {
			await expect(ch.send({ ...mail, to: [bad] }), bad).rejects.toThrow(/not an email address/);
		}
	});

	it("needs a recipient, a one-line subject, and at most 10 recipients", async () => {
		const { calls, exec } = stub();
		const ch = channel(exec);
		await expect(ch.send({ text: "x", subject: "s" })).rejects.toThrow(/at least one recipient/);
		await expect(ch.send({ ...mail, subject: "" })).rejects.toThrow(/needs a subject/);
		await expect(ch.send({ ...mail, subject: undefined as never })).rejects.toThrow(/needs a subject/);
		await expect(ch.send({ ...mail, subject: "a\nBcc: evil@x.test" })).rejects.toThrow(/one line/);
		const many = Array.from({ length: MAX_RECIPIENTS + 1 }, (_, i) => `u${i}@example.com`);
		await expect(ch.send({ ...mail, to: many })).rejects.toThrow(/at most 10/);
		expect(calls).toHaveLength(0);
	});

	it("reports himalaya's own error text when it exits non-zero", async () => {
		const { exec } = stub(() => ({
			ok: false,
			stdout: "",
			stderr: "Error: cannot authenticate to smtp.gmail.com: 535 5.7.8 Username and Password not accepted",
			code: 1,
		}));
		await expect(channel(exec).send(mail)).rejects.toThrow(/535 5\.7\.8 Username and Password not accepted/);
	});

	it("tells the user how to install Himalaya when the binary is missing", async () => {
		const exec: Exec = async () => {
			throw Object.assign(new Error("spawn himalaya ENOENT"), { code: "ENOENT" });
		};
		await expect(channel(exec).send(mail)).rejects.toThrow(/himalaya.*not installed.*brew install himalaya/is);
	});

	it("does not call a send confirmed unless himalaya says it was sent", async () => {
		for (const [name, reply] of [
			["not sent", sentReceipt({ sent: false })],
			["queued only", sentReceipt({ sent: false, queued: true })],
			["errors listed", sentReceipt({ errors: ["smtp: 550 rejected"] })],
			["not json", { ok: true, stdout: "done", stderr: "", code: 0 }],
			["empty", { ok: true, stdout: "", stderr: "", code: 0 }],
		] as const) {
			await expect(channel(stub(() => reply).exec).send(mail), name).rejects.toThrow(MessagingError);
		}
		await expect(
			channel(stub(() => sentReceipt({ errors: ["smtp: 550 rejected"] })).exec).send(mail),
		).rejects.toThrow(/550 rejected/);
	});

	it("times out and honours an abort signal", async () => {
		const { calls, exec } = stub();
		const controller = new AbortController();
		await channel(exec).send(mail, controller.signal);
		expect(calls[0]?.options.signal).toBe(controller.signal);
		expect(calls[0]?.options.timeoutMs).toBeGreaterThan(0);
		const timedOut = stub(() => ({ ok: false, stdout: "", stderr: "", code: null, timedOut: true }));
		await expect(channel(timedOut.exec).send(mail)).rejects.toThrow(/timed out/);
	});
});

describe("himalaya draft mode", () => {
	const draft = { ...valid, mode: "draft" };

	it("saves to the drafts mailbox and never sends", async () => {
		const { calls, exec } = stub(() => savedReceipt());
		const receipt = await channel(exec, draft).send(mail);
		const args = calls[0]?.args ?? [];
		expect(args).toContain("--save=drafts");
		expect(args).not.toContain("--send");
		expect(receipt.destination).toMatch(/draft/i);
		expect(receipt.destination).toContain("minji@example.com");
		expect(receipt.ids).toEqual(["42"]);
	});

	it("does not call a draft saved unless himalaya says it was saved", async () => {
		await expect(channel(stub(() => savedReceipt({ saved: false })).exec, draft).send(mail)).rejects.toThrow(
			MessagingError,
		);
		await expect(channel(stub(() => savedReceipt({ sent: true })).exec, draft).send(mail)).rejects.toThrow(
			/must not send|sent a message in draft mode/i,
		);
	});
});

describe("himalaya config errors", () => {
	it("is a MessagingConfigError, never echoing the value", () => {
		const attempt = () => himalayaKind.validate({ ...valid, account: "bad name secret" }, "p");
		expect(attempt).toThrow(MessagingConfigError);
		expect(attempt).not.toThrow(/secret/);
	});
});
