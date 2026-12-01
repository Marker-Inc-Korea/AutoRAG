import { describe, expect, it } from "vitest";
import { osSecretStore } from "../../src/messaging/gmail/secret-store.ts";

interface Run {
	command: string;
	args: readonly string[];
	input?: string;
}

function runner(reply: (call: Run) => { ok: boolean; stdout?: string; stderr?: string; code?: number | null }) {
	const calls: Run[] = [];
	const run = async (command: string, args: readonly string[], options: { input?: string } = {}) => {
		const call: Run = { command, args, ...(options.input === undefined ? {} : { input: options.input }) };
		calls.push(call);
		const out = reply(call);
		return { ok: out.ok, stdout: out.stdout ?? "", stderr: out.stderr ?? "", code: out.code ?? (out.ok ? 0 : 1) };
	};
	return { run, calls };
}

describe("macOS keychain", () => {
	it("stores through `security -i` so the secret is not on a command line, as hex", async () => {
		const { run, calls } = runner(() => ({ ok: true }));
		await osSecretStore({ run, platform: "darwin" }).set("svc", "me@gmail.com", '{"a":"b"}');
		expect(calls[0]?.command).toBe("security");
		expect(calls[0]?.args).toEqual(["-i"]);
		expect(calls[0]?.input).toContain(
			`add-generic-password -U -a "me@gmail.com" -s "svc" -X ${Buffer.from('{"a":"b"}').toString("hex")}`,
		);
		expect(JSON.stringify(calls[0]?.args)).not.toContain("a");
	});

	it("reads the value back, and says nothing when there is none", async () => {
		const found = runner(() => ({ ok: true, stdout: '{"a":"b"}\n' }));
		expect(await osSecretStore({ run: found.run, platform: "darwin" }).get("svc", "me@gmail.com")).toBe('{"a":"b"}');
		expect(found.calls[0]?.args).toEqual(["find-generic-password", "-a", "me@gmail.com", "-s", "svc", "-w"]);
		const missing = runner(() => ({
			ok: false,
			code: 44,
			stderr: "The specified item could not be found in the keychain.",
		}));
		expect(await osSecretStore({ run: missing.run, platform: "darwin" }).get("svc", "me@gmail.com")).toBeUndefined();
	});

	it("deletes, and does not fail when it was never there", async () => {
		const { run, calls } = runner(() => ({ ok: false, code: 44 }));
		await osSecretStore({ run, platform: "darwin" }).delete("svc", "me@gmail.com");
		expect(calls[0]?.args).toEqual(["delete-generic-password", "-a", "me@gmail.com", "-s", "svc"]);
	});

	it("reports a keychain that refuses, without the secret", async () => {
		const { run } = runner(() => ({ ok: false, stderr: "User interaction is not allowed." }));
		const error = await osSecretStore({ run, platform: "darwin" })
			.set("svc", "me@gmail.com", "SECRET-VALUE")
			.catch((e: unknown) => e);
		expect((error as Error).message).toMatch(/keychain/i);
		expect((error as Error).message).not.toContain("SECRET-VALUE");
	});
});

describe("Linux keyring", () => {
	it("stores through secret-tool's stdin and reads with lookup", async () => {
		const { run, calls } = runner((call) => (call.args[0] === "lookup" ? { ok: true, stdout: "v" } : { ok: true }));
		const store = osSecretStore({ run, platform: "linux" });
		await store.set("svc", "me@gmail.com", "value");
		expect(calls[0]?.command).toBe("secret-tool");
		expect(calls[0]?.args).toContain("store");
		expect(calls[0]?.input).toBe("value");
		expect(await store.get("svc", "me@gmail.com")).toBe("v");
		expect(calls[1]?.args).toEqual(["lookup", "service", "svc", "account", "me@gmail.com"]);
	});
});

describe("other systems", () => {
	it("say plainly that there is no secure store here", async () => {
		const store = osSecretStore({ run: runner(() => ({ ok: true })).run, platform: "win32" });
		await expect(store.get("svc", "a")).rejects.toThrow(/Windows/);
	});
});
