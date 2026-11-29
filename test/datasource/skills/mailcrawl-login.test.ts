import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
	connectMail,
	defaultHimalayaConfigPath,
	detectMailProvider,
	type LoginRunner,
	MailLoginError,
	renderHimalayaAccount,
} from "../../../src/datasource/skills/mailcrawl/login.ts";

let root: string;

beforeEach(() => {
	root = mkdtempSync(join(tmpdir(), "autorag-mail-login-"));
});

afterEach(() => {
	rmSync(root, { recursive: true, force: true });
});

interface Ran {
	readonly command: string;
	readonly args: readonly string[];
	readonly input?: string;
}

const CHECK_OK = JSON.stringify({
	accounts: [
		{
			account: "x",
			backends: [
				{ backend: "imap", ok: true, error: null },
				{ backend: "smtp", ok: true, error: null },
			],
		},
	],
});
const checkFailing = (backend: "imap" | "smtp", error: string) =>
	JSON.stringify({
		accounts: [
			{
				account: "x",
				backends: [
					{ backend: "imap", ok: backend !== "imap", error: backend === "imap" ? error : null },
					{ backend: "smtp", ok: backend !== "smtp", error: backend === "smtp" ? error : null },
				],
			},
		],
	});

/** A fake machine: himalaya and mailcrawl exist, the keychain stores what it is given, `account check` says what it is told. */
function machine(
	options: { check?: string; checkExit?: number; missing?: readonly string[]; platform?: NodeJS.Platform } = {},
) {
	const ran: Ran[] = [];
	const keychain = new Map<string, string>();
	const run: LoginRunner = async (command, args, runOptions) => {
		ran.push({ command, args, ...(runOptions?.input === undefined ? {} : { input: runOptions.input }) });
		const name = command.split("/").pop() ?? command;
		if (options.missing?.includes(name)) throw Object.assign(new Error(`spawn ${name} ENOENT`), { code: "ENOENT" });
		if (name === "security" && args[0] === "-i") {
			const line = runOptions?.input ?? "";
			const account = /-a "([^"]*)"/.exec(line)?.[1] ?? "";
			const service = /-s "([^"]*)"/.exec(line)?.[1] ?? "";
			const hex = /-X ([0-9a-f]+)/.exec(line)?.[1] ?? "";
			keychain.set(`${service}/${account}`, Buffer.from(hex, "hex").toString("utf8"));
			return { ok: true, stdout: "", stderr: "", code: 0 };
		}
		if (name === "security" && args[0] === "delete-generic-password") {
			const account = args[args.indexOf("-a") + 1] ?? "";
			const service = args[args.indexOf("-s") + 1] ?? "";
			keychain.delete(`${service}/${account}`);
			return { ok: true, stdout: "", stderr: "", code: 0 };
		}
		if (name === "himalaya" && args.includes("check")) {
			return {
				ok: (options.checkExit ?? 0) === 0,
				stdout: options.check ?? CHECK_OK,
				stderr: options.checkExit ? "Error: connection failed" : "",
				code: options.checkExit ?? 0,
			};
		}
		return { ok: true, stdout: "ok", stderr: "", code: 0 };
	};
	return { ran, keychain, run, platform: options.platform ?? ("darwin" as NodeJS.Platform) };
}

function paths() {
	const himalayaConfig = join(root, "himalaya", "config.toml");
	const autoragConfig = join(root, "autorag", "config.json");
	return { himalayaConfig, autoragConfig };
}

const readJson = (path: string) => JSON.parse(readFileSync(path, "utf8")) as Record<string, any>;

describe("mail providers", () => {
	it("knows the servers for the common providers, by the address's domain", () => {
		expect(detectMailProvider("a@gmail.com")?.id).toBe("gmail");
		expect(detectMailProvider("A@GoogleMail.com")?.id).toBe("gmail");
		expect(detectMailProvider("a@icloud.com")?.id).toBe("icloud");
		expect(detectMailProvider("a@naver.com")?.id).toBe("naver");
		expect(detectMailProvider("a@yahoo.com")?.id).toBe("yahoo");
		expect(detectMailProvider("a@example.org")).toBeUndefined();
	});

	it("says where to create the app password", () => {
		expect(detectMailProvider("a@gmail.com")?.appPasswordHelp).toMatch(/apppasswords/);
	});
});

describe("himalaya account block", () => {
	it("renders the same shape a hand-written Himalaya account has, with the password as a keychain command", () => {
		const gmail = detectMailProvider("a@gmail.com");
		const block = renderHimalayaAccount({
			name: "gmail",
			email: "a@gmail.com",
			displayName: 'A "Quoted" Name',
			preset: gmail as NonNullable<typeof gmail>,
			passwordCommand: "security find-generic-password -a a@gmail.com -s autorag-mail-gmail -w",
			makeDefault: true,
		});
		expect(block).toContain("[accounts.gmail]");
		expect(block).toContain('email = "a@gmail.com"');
		expect(block).toContain('display-name = "A \\"Quoted\\" Name"');
		expect(block).toContain("default = true");
		expect(block).toContain("imap.server = 'imaps://imap.gmail.com:993'");
		expect(block).toContain("smtp.server = 'smtp://smtp.gmail.com:587'");
		expect(block).toContain("smtp.starttls = true");
		expect(block).toContain("imap.sasl.plain.password.command = 'security find-generic-password");
		expect(block).toContain("smtp.sasl.plain.password.command = 'security find-generic-password");
		expect(block).toContain("mailbox.alias.sent = '[Gmail]/Sent Mail'");
		expect(block).not.toMatch(/password\.raw|password = /);
	});
});

describe("default Himalaya config path", () => {
	it("follows Himalaya per platform", () => {
		expect(defaultHimalayaConfigPath("darwin", {}, "/Users/a")).toBe(
			"/Users/a/Library/Application Support/himalaya/config.toml",
		);
		expect(defaultHimalayaConfigPath("linux", {}, "/home/a")).toBe("/home/a/.config/himalaya/config.toml");
		expect(defaultHimalayaConfigPath("linux", { XDG_CONFIG_HOME: "/x" }, "/home/a")).toBe("/x/himalaya/config.toml");
		expect(defaultHimalayaConfigPath("win32", { APPDATA: "C:\\Users\\a\\AppData\\Roaming" }, "C:\\Users\\a")).toMatch(
			/himalaya[\\/]config\.toml$/,
		);
	});
});

describe("connectMail: a new login", () => {
	const login = (m: ReturnType<typeof machine>, extra: Record<string, unknown> = {}) => {
		const { himalayaConfig, autoragConfig } = paths();
		return connectMail(
			{ email: "me@gmail.com", password: "abcdabcdabcdabcd", himalayaConfig, autoragConfig, ...extra },
			{ run: m.run, platform: m.platform, env: {}, home: root },
		);
	};

	it("stores the password in the keychain, writes the account, verifies it, and wires read and write", async () => {
		const m = machine();
		const report = await login(m);
		const { himalayaConfig, autoragConfig } = paths();

		expect(m.keychain.get("autorag-mail-gmail/me@gmail.com")).toBe("abcdabcdabcdabcd");
		const toml = readFileSync(himalayaConfig, "utf8");
		expect(toml).toContain("[accounts.gmail]");
		expect(toml).toContain('email = "me@gmail.com"');
		expect(toml).toContain("default = true");
		expect(toml).not.toContain("abcdabcdabcdabcd");
		expect(statSync(himalayaConfig).mode & 0o777).toBe(0o600);

		const config = readJson(autoragConfig);
		expect(config.datasources.mailcrawl).toEqual({
			type: "mailcrawl",
			instanceId: "gmail",
			connector: {
				account: "gmail",
				mailbox: "INBOX",
				dataDir: join(root, "autorag", "mailcrawl", "gmail"),
				himalayaConfig,
			},
		});
		expect(config.messaging.channels.mail).toEqual({
			kind: "himalaya",
			account: "gmail",
			mode: "send",
			himalayaConfig,
		});
		expect(JSON.stringify(config)).not.toContain("abcdabcdabcdabcd");
		expect(config.searchPaths).toEqual([]);

		expect(report).toMatchObject({ account: "gmail", loggedIn: true, verified: true });
		expect(report.datasource).toMatchObject({ key: "mailcrawl", created: true });
		expect(report.channel).toMatchObject({ key: "mail", created: true, mode: "send" });
		expect(report.next.join("\n")).toMatch(/autorag refresh --method datasources/);
	});

	it("never puts the password on a command line: the keychain is fed through stdin", async () => {
		const m = machine();
		await login(m);
		for (const call of m.ran) expect(call.args.join(" ")).not.toContain("abcdabcdabcdabcd");
		const store = m.ran.find((call) => call.command.endsWith("security") && call.args[0] === "-i");
		expect(store?.args).toEqual(["-i"]);
		expect(store?.input).toContain("add-generic-password -U");
		expect(store?.input).not.toContain("abcdabcdabcdabcd");
	});

	it("keeps the user's other Himalaya accounts byte for byte and does not steal the default", async () => {
		const { himalayaConfig } = paths();
		mkdirSync(join(root, "himalaya"), { recursive: true });
		const existing =
			"# mine\n[accounts.work]\nemail = \"w@corp.test\"\ndefault = true\nimap.server = 'imaps://x:993'\n";
		writeFileSync(himalayaConfig, existing);
		await login(machine(), { account: "gmail" });
		const toml = readFileSync(himalayaConfig, "utf8");
		expect(toml.startsWith(existing)).toBe(true);
		expect(toml.slice(existing.length)).not.toContain("default = true");
		expect(existsSync(`${himalayaConfig}.autorag-backup`)).toBe(true);
		expect(readFileSync(`${himalayaConfig}.autorag-backup`, "utf8")).toBe(existing);
	});

	it("rolls everything back when the login does not work, and shows Himalaya's own words", async () => {
		const { himalayaConfig, autoragConfig } = paths();
		mkdirSync(join(root, "himalaya"), { recursive: true });
		const existing = '[accounts.work]\nemail = "w@corp.test"\ndefault = true\n';
		writeFileSync(himalayaConfig, existing);
		const m = machine({ check: checkFailing("imap", "AUTHENTICATIONFAILED Invalid credentials"), checkExit: 1 });
		const attempt = login(m);
		await expect(attempt).rejects.toThrow(MailLoginError);
		await expect(attempt).rejects.toThrow(/AUTHENTICATIONFAILED Invalid credentials/);
		await expect(attempt).rejects.toThrow(/apppasswords/);
		expect(readFileSync(himalayaConfig, "utf8")).toBe(existing);
		expect(m.keychain.size).toBe(0);
		expect(existsSync(autoragConfig)).toBe(false);
	});

	it("fails when only SMTP is rejected, since a login that can read but not send is half a login", async () => {
		const m = machine({ check: checkFailing("smtp", "535 5.7.8 Username and Password not accepted"), checkExit: 1 });
		await expect(login(m)).rejects.toThrow(/535 5\.7\.8/);
		expect(m.keychain.size).toBe(0);
	});

	it("pins the mail archive beside the config, so it never lands in whatever directory a refresh ran from", async () => {
		await login(machine());
		const { dataDir } = readJson(paths().autoragConfig).datasources.mailcrawl.connector;
		expect(dataDir).toBe(join(root, "autorag", "mailcrawl", "gmail"));
		expect(dataDir.startsWith(".")).toBe(false);
	});

	it("with send off only the read side is wired, and the check only needs IMAP", async () => {
		const m = machine({ check: checkFailing("smtp", "no smtp"), checkExit: 1 });
		const report = await login(m, { send: false });
		expect(report.channel).toBeNull();
		const config = readJson(paths().autoragConfig);
		expect(config.messaging).toBeUndefined();
		expect(config.datasources.mailcrawl.connector.account).toBe("gmail");
	});

	it("wires a draft channel when asked for drafts", async () => {
		await login(machine(), { draft: true });
		expect(readJson(paths().autoragConfig).messaging.channels.mail.mode).toBe("draft");
	});

	it("keeps the rest of an existing autorag config and never duplicates the connection", async () => {
		const { autoragConfig } = paths();
		mkdirSync(join(root, "autorag"), { recursive: true });
		writeFileSync(
			autoragConfig,
			JSON.stringify({ searchPaths: ["/docs"], datasources: { slack: { type: "slack" } }, custom: { keep: 1 } }),
		);
		await login(machine());
		const again = await login(machine(), { password: undefined });
		const config = readJson(autoragConfig);
		expect(config.searchPaths).toEqual(["/docs"]);
		expect(config.custom).toEqual({ keep: 1 });
		expect(config.datasources.slack).toEqual({ type: "slack" });
		expect(Object.keys(config.datasources).filter((key) => key.startsWith("mailcrawl"))).toEqual(["mailcrawl"]);
		expect(Object.keys(config.messaging.channels)).toEqual(["mail"]);
		expect(again.datasource).toMatchObject({ created: false });
	});

	it("uses another key when a different account already owns the name", async () => {
		const { autoragConfig } = paths();
		mkdirSync(join(root, "autorag"), { recursive: true });
		writeFileSync(
			autoragConfig,
			JSON.stringify({
				datasources: { mailcrawl: { type: "mailcrawl", connector: { account: "work" } } },
				messaging: { channels: { mail: { kind: "himalaya", account: "work" } } },
			}),
		);
		await login(machine());
		const config = readJson(autoragConfig);
		expect(config.datasources.mailcrawl.connector.account).toBe("work");
		expect(config.datasources["mailcrawl-gmail"].connector.account).toBe("gmail");
		expect(config.messaging.channels.mail.account).toBe("work");
		expect(config.messaging.channels["mail-gmail"].account).toBe("gmail");
	});

	it("asks for the servers when the provider is not one it knows", async () => {
		const { himalayaConfig, autoragConfig } = paths();
		const unknown = (extra = {}) =>
			connectMail(
				{ email: "me@example.org", password: "pw-pw-pw", himalayaConfig, autoragConfig, ...extra },
				{ run: machine().run, platform: "darwin", env: {}, home: root },
			);
		await expect(unknown()).rejects.toThrow(/--imap-server.*--smtp-server/s);
		const report = await unknown({
			imapServer: "imaps://mail.example.org:993",
			smtpServer: "smtp://mail.example.org:587",
		});
		expect(report.account).toBe("me");
		expect(readFileSync(himalayaConfig, "utf8")).toContain("imap.server = 'imaps://mail.example.org:993'");
	});

	it("refuses a password that the keychain could not give back unchanged", async () => {
		for (const bad of ["한글비밀번호", "line\nbreak", "", "   "]) {
			await expect(login(machine(), { password: bad }), JSON.stringify(bad)).rejects.toThrow(MailLoginError);
		}
		expect(existsSync(paths().himalayaConfig)).toBe(false);
	});

	it("asks for the password only when a new login needs it", async () => {
		let asked = 0;
		const ask = async () => {
			asked += 1;
			return "abcdabcdabcdabcd";
		};
		const first = machine();
		await login(first, { password: ask });
		expect(asked).toBe(1);
		expect(first.keychain.get("autorag-mail-gmail/me@gmail.com")).toBe("abcdabcdabcdabcd");
		await login(machine(), { password: ask });
		expect(asked, "logging in again to an account Himalaya has needs no password").toBe(1);
	});

	it("needs a password for a new login", async () => {
		await expect(login(machine(), { password: undefined })).rejects.toThrow(/password/i);
	});

	it("refuses an unsafe account name and a malformed address", async () => {
		await expect(login(machine(), { account: "a b" })).rejects.toThrow(/account name/i);
		await expect(login(machine(), { email: "not-an-address" })).rejects.toThrow(/email address/i);
		await expect(login(machine(), { email: "a b@gmail.com" })).rejects.toThrow(/email address/i);
	});
});

describe("connectMail: an account Himalaya already has", () => {
	const existing = (name: string, email: string) =>
		`[accounts.${name}]\nemail = "${email}"\ndefault = true\nimap.server = 'imaps://imap.gmail.com:993'\nsmtp.server = 'smtp://smtp.gmail.com:587'\n`;

	function seed(content: string) {
		const { himalayaConfig, autoragConfig } = paths();
		mkdirSync(join(root, "himalaya"), { recursive: true });
		writeFileSync(himalayaConfig, content);
		chmodSync(himalayaConfig, 0o600);
		return { himalayaConfig, autoragConfig };
	}

	it("needs no password: it verifies the account and wires read and write, leaving Himalaya's file alone", async () => {
		const files = seed(existing("gmail", "me@gmail.com"));
		const before = readFileSync(files.himalayaConfig, "utf8");
		const m = machine();
		const report = await connectMail(
			{ account: "gmail", himalayaConfig: files.himalayaConfig, autoragConfig: files.autoragConfig },
			{ run: m.run, platform: "darwin", env: {}, home: root },
		);
		expect(readFileSync(files.himalayaConfig, "utf8")).toBe(before);
		expect(m.keychain.size).toBe(0);
		expect(report).toMatchObject({ account: "gmail", loggedIn: false, verified: true });
		expect(readJson(files.autoragConfig).messaging.channels.mail.account).toBe("gmail");
	});

	it("with no arguments uses the default account", async () => {
		const files = seed(existing("personal", "me@gmail.com"));
		const report = await connectMail(
			{ himalayaConfig: files.himalayaConfig, autoragConfig: files.autoragConfig },
			{ run: machine().run, platform: "darwin", env: {}, home: root },
		);
		expect(report.account).toBe("personal");
	});

	it("with no arguments and no account at all, says how to log in", async () => {
		const files = seed("");
		await expect(
			connectMail(
				{ himalayaConfig: files.himalayaConfig, autoragConfig: files.autoragConfig },
				{ run: machine().run, platform: "darwin", env: {}, home: root },
			),
		).rejects.toThrow(/--email/);
	});

	it("recognises the account by its address, so logging in twice does not ask for a password again", async () => {
		const files = seed(existing("personal", "me@gmail.com"));
		const report = await connectMail(
			{ email: "me@gmail.com", himalayaConfig: files.himalayaConfig, autoragConfig: files.autoragConfig },
			{ run: machine().run, platform: "darwin", env: {}, home: root },
		);
		expect(report).toMatchObject({ account: "personal", loggedIn: false });
	});

	it("refuses to overwrite an account of that name that belongs to another address", async () => {
		const files = seed(existing("gmail", "someone-else@gmail.com"));
		await expect(
			connectMail(
				{
					email: "me@gmail.com",
					password: "pw-pw-pw",
					himalayaConfig: files.himalayaConfig,
					autoragConfig: files.autoragConfig,
				},
				{ run: machine().run, platform: "darwin", env: {}, home: root },
			),
		).rejects.toThrow(/already exists.*--account/s);
	});

	it("reports an account that does not verify instead of wiring it", async () => {
		const files = seed(existing("gmail", "me@gmail.com"));
		await expect(
			connectMail(
				{ account: "gmail", himalayaConfig: files.himalayaConfig, autoragConfig: files.autoragConfig },
				{
					run: machine({ check: checkFailing("imap", "AUTHENTICATIONFAILED"), checkExit: 1 }).run,
					platform: "darwin",
					env: {},
					home: root,
				},
			),
		).rejects.toThrow(/AUTHENTICATIONFAILED/);
		expect(existsSync(files.autoragConfig)).toBe(false);
	});
});

describe("connectMail: the machine", () => {
	const base = () => ({ email: "me@gmail.com", password: "pw-pw-pw-pw", ...paths() });

	it("says how to install Himalaya when it is missing", async () => {
		await expect(
			connectMail(base(), { run: machine({ missing: ["himalaya"] }).run, platform: "darwin", env: {}, home: root }),
		).rejects.toThrow(/brew install himalaya/);
	});

	it("still wires the config when mailcrawl is missing, and says how to install it", async () => {
		const report = await connectMail(base(), {
			run: machine({ missing: ["mailcrawl"] }).run,
			platform: "darwin",
			env: {},
			home: root,
		});
		expect(report.warnings.join("\n")).toMatch(/npm install -g @nomadamas\/mailcrawl/);
		expect(readJson(paths().autoragConfig).datasources.mailcrawl).toBeDefined();
	});

	it("treats a mailcrawl that cannot be started like a missing one: a warning, not a failed login", async () => {
		const m = machine();
		const run: LoginRunner = async (command, args, options) => {
			if (command === "mailcrawl") throw Object.assign(new Error("spawn mailcrawl EACCES"), { code: "EACCES" });
			return m.run(command, args, options);
		};
		const report = await connectMail(base(), { run, platform: "darwin", env: {}, home: root });
		expect(report.warnings.join("\n")).toMatch(/mailcrawl could not be started.*EACCES/s);
		expect(readJson(paths().autoragConfig).datasources.mailcrawl).toBeDefined();
	});

	it("explains Windows honestly instead of storing a password anywhere else", async () => {
		await expect(connectMail(base(), { run: machine().run, platform: "win32", env: {}, home: root })).rejects.toThrow(
			/Windows.*not supported yet/is,
		);
		expect(existsSync(paths().himalayaConfig)).toBe(false);
	});

	it("stores the password with secret-tool on Linux, through stdin", async () => {
		const m = machine({ platform: "linux" });
		await connectMail(base(), { run: m.run, platform: "linux", env: {}, home: root });
		const store = m.ran.find((call) => call.command === "secret-tool");
		expect(store?.args[0]).toBe("store");
		expect(store?.input).toBe("pw-pw-pw-pw");
		for (const call of m.ran) expect(call.args.join(" ")).not.toContain("pw-pw-pw-pw");
		expect(readFileSync(paths().himalayaConfig, "utf8")).toContain("secret-tool lookup");
	});
});
